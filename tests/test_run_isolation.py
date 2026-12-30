from pathlib import Path
from types import SimpleNamespace


def test_same_query_repeats_keep_distinct_report_versions(monkeypatch, tmp_path):
    from experiments import runner
    monkeypatch.setattr(runner, "RESULTS_DIR", str(tmp_path))
    text = iter(["# first", "# second"])
    monkeypatch.setattr(runner, "get_llm", lambda **kw: SimpleNamespace(
        invoke=lambda messages: SimpleNamespace(content=next(text))))
    args = ("baseline", {"mode": "single_llm"}, "q", 0)
    a, b = runner.run_single_experiment(*args), runner.run_single_experiment(*args)
    assert a["run_dir"] != b["run_dir"]
    assert (Path(a["run_dir"]) / "final_report.md").read_text(encoding="utf-8") == "# first"
    assert (Path(b["run_dir"]) / "final_report.md").read_text(encoding="utf-8") == "# second"


def test_parallel_experiments_keep_their_own_effective_settings(monkeypatch, tmp_path):
    import config
    from experiments import runner
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    barrier = Barrier(2)
    monkeypatch.setattr(runner, "RESULTS_DIR", str(tmp_path))

    class Model:
        def invoke(self, messages):
            barrier.wait(timeout=5)
            value = config.setting("USE_LOCAL_ANALYSIS")
            directory = Path(config.setting("OUTPUT_DIR"))
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "context.txt").write_text(str(value))
            return SimpleNamespace(content=f"# local={value}")

    monkeypatch.setattr(runner, "get_llm", lambda **kw: Model())
    def run(value):
        return runner.run_single_experiment("baseline", {
            "mode": "single_llm", "use_local_analysis": value}, "q", 0)
    with ThreadPoolExecutor(2) as pool:
        a, b = list(pool.map(run, [False, True]))
    assert a["status"] == b["status"] == "success"
    assert (Path(a["run_dir"]) / "context.txt").read_text() == "False"
    assert (Path(b["run_dir"]) / "context.txt").read_text() == "True"
    assert config.USE_LOCAL_ANALYSIS is True


def test_plan_execute_coroutine_bridge_keeps_run_settings():
    import asyncio
    import config
    from plan_execute.sub_agents import run_coroutine_blocking
    async def read():
        return config.setting("USE_LOCAL_ANALYSIS")
    async def run():
        with config.run_settings({"USE_LOCAL_ANALYSIS": False}):
            return run_coroutine_blocking(read())
    assert asyncio.run(run()) is False


def test_older_finish_cannot_replace_newer_failure(monkeypatch, tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from experiments import runner
    from eval import run_eval
    monkeypatch.setattr(runner, "RESULTS_DIR", str(tmp_path))
    monkeypatch.setattr(run_eval, "EXPERIMENTS_DIR", tmp_path)
    started, release = Event(), Event()

    def slow(messages):
        started.set()
        assert release.wait(10)
        return SimpleNamespace(content="# earlier")

    args = ("baseline", {"mode": "single_llm"}, "q", 0)
    monkeypatch.setattr(runner, "get_llm", lambda **kw: SimpleNamespace(invoke=slow))
    with ThreadPoolExecutor(1) as pool:
        first = pool.submit(runner.run_single_experiment, *args)
        try:
            assert started.wait(5)
            monkeypatch.setattr(runner, "get_llm", lambda **kw: SimpleNamespace(
                invoke=lambda messages: SimpleNamespace(content="")))
            assert runner.run_single_experiment(*args)["status"] == "error"
        finally:
            release.set()
        earlier = first.result()
    assert earlier["status"] == "success"
    assert (Path(earlier["run_dir"]) / "final_report.md").read_text() == "# earlier"
    assert run_eval.load_case_content("baseline", "q", 0) is None


def test_run_records_code_and_data_versions(monkeypatch, tmp_path):
    from experiments import runner
    import config
    monkeypatch.setattr(runner, "RESULTS_DIR", str(tmp_path))
    monkeypatch.setattr(runner, "get_llm", lambda **kw: SimpleNamespace(
        invoke=lambda messages: SimpleNamespace(content="# delivered")))
    data = tmp_path / "areas.xlsx"
    monkeypatch.setattr(config, "HONGKONG_DATA_FILE", str(data))
    args = ("baseline", {"mode": "single_llm"}, "q", 0)
    data.write_bytes(b"first")
    first = runner.run_single_experiment(*args)
    data.write_bytes(b"second")
    second = runner.run_single_experiment(*args)
    assert first["code_version"] and first["code_version"] == second["code_version"]
    assert first["data_version"] != second["data_version"]


def test_generation_model_is_recorded_per_run_without_client_secrets(monkeypatch, tmp_path):
    import json
    import llm
    from experiments import runner

    monkeypatch.setattr(runner, "RESULTS_DIR", str(tmp_path))
    for attr, name in [("model_name", "offline-a"), ("model", "offline-b")]:
        client = SimpleNamespace(**{attr: name}, api_key="not-for-metadata",
                                 invoke=lambda messages: SimpleNamespace(content="# delivered"))
        monkeypatch.setattr(llm, "ChatOpenAI", lambda **kwargs: client)
        run = runner.run_single_experiment("baseline", {"mode": "single_llm"}, "q", 0)
        directory = Path(run["run_dir"])
        for path in (directory / "meta.json", directory.parent.parent / "meta.json"):
            text = path.read_text(encoding="utf-8")
            assert "not-for-metadata" not in text
            assert json.loads(text)["report_model"] == {"llm_type": "default", "model_name": name}
