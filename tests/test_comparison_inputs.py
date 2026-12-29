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
