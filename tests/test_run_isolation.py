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
