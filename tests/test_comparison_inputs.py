from pathlib import Path
from types import SimpleNamespace


def test_comparison_keeps_original_reports_after_same_query_is_rerun(monkeypatch, tmp_path):
    from experiments import runner
    from eval import run_eval
    monkeypatch.setattr(runner, "RESULTS_DIR", str(tmp_path))
    monkeypatch.setattr(run_eval, "EXPERIMENTS_DIR", tmp_path)
    monkeypatch.setattr(runner, "get_llm", lambda **kw: SimpleNamespace(
        invoke=lambda messages: SimpleNamespace(content="# original")))
    for name in ("a", "b"):
        runner.run_single_experiment(name, {"mode": "single_llm"}, "q", 0)
    pair = run_eval.create_comparison("a", "b", "q", 0)
    monkeypatch.setattr(runner, "get_llm", lambda **kw: SimpleNamespace(
        invoke=lambda messages: SimpleNamespace(content="# replacement")))
    runner.run_single_experiment("a", {"mode": "single_llm"}, "q", 0)
    assert run_eval.load_comparison(pair) == ("# original", "# original")
    pair["options"]["A"], pair["options"]["B"] = pair["options"]["B"], pair["options"]["A"]
    assert pair["options"]["A"]["method"] == "b"
    Path(pair["options"]["B"]["path"]).write_text("changed", encoding="utf-8")
    import pytest
    with pytest.raises(ValueError, match="内容"):
        run_eval.load_comparison(pair)


def test_evaluation_checks_each_identity_against_immutable_run(monkeypatch, tmp_path):
    import json
    import pytest
    from experiments import runner
    from eval import run_eval
    monkeypatch.setattr(runner, "RESULTS_DIR", str(tmp_path))
    monkeypatch.setattr(run_eval, "EXPERIMENTS_DIR", tmp_path)
    monkeypatch.setattr(runner, "get_llm", lambda **kw: SimpleNamespace(
        invoke=lambda messages: SimpleNamespace(content="# original")))
    for name in ("a", "b"):
        result = runner.run_single_experiment(name, {"mode": "single_llm"}, "q", 0)
    pointer = Path(result["run_dir"]).parent.parent / "meta.json"
    meta = json.loads(pointer.read_text(encoding="utf-8"))
    for key, invalid in [("query_id", "Q888"), ("exp_name", "a"), ("run_id", "wrong-run")]:
        pointer.write_text(json.dumps({**meta, key: invalid}), encoding="utf-8")
        with pytest.raises(ValueError):
            run_eval.create_comparison("a", "b", "q", 0)
    pointer.write_text(json.dumps(meta), encoding="utf-8")
    original = Path(result["run_dir"]) / "meta.json"
    original.write_text(json.dumps({**meta, "status": "error"}), encoding="utf-8")
    assert run_eval.load_case_content("b", "q", 0) is None
