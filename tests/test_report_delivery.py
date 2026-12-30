"""报告交付通过实验写入与评估读取两个公开入口验收。"""

from pathlib import Path
from types import SimpleNamespace

import asyncio
import pytest


@pytest.mark.parametrize("mode", ["workflow", "plan_execute"])
@pytest.mark.parametrize("outcome", ["exception", "cancelled", "blank", "nontext", "write_error", "success"])
def test_report_generation_propagates_failure(monkeypatch, tmp_path, mode, outcome):
    from agents import report_generator
    from plan_execute import pe_report

    class Model:
        def invoke(self, messages):
            if outcome == "exception":
                raise RuntimeError("controlled generation failure")
            if outcome == "cancelled":
                raise InterruptedError("cancelled by user")
            if outcome == "nontext":
                return SimpleNamespace(content=[{"type": "thinking", "text": "draft reasoning"}])
            return SimpleNamespace(content="   \n" if outcome == "blank" else "# 香港规划报告\n\n有效案例。")

        async def ainvoke(self, messages):
            return self.invoke(messages)

    module = report_generator if mode == "workflow" else pe_report
    monkeypatch.setattr(module, "get_llm", lambda **kw: Model())
    monkeypatch.setattr(module, "OUTPUT_DIR", str(tmp_path))
    if outcome == "write_error":
        import os
        original = os.replace

        def fail_delivery(src, dest):
            if str(dest).endswith(".md"):
                raise PermissionError("controlled report write failure")
            return original(src, dest)

        monkeypatch.setattr(os, "replace", fail_delivery)
    state = {
        "user_query": "香港更新", "target_city": "香港", "local_context": {},
        "core_problems": ["住房", "交通", "社区"], "rewritten_problems": [],
        "case_results": {}, "gap_analysis": {}, "adaptation_plan": "方案", "evaluation_scores": {},
        "plan": [], "completed_results": {}, "evaluation": {},
        "final_report": "上一次报告", "is_complete": True,
    }
    def generate():
        if mode == "workflow":
            return asyncio.run(module.generate_final_report(state))
        else:
            return module.generate_report(state)
    if outcome == "success":
        result = generate()
        assert result["is_complete"]
        assert "有效案例" in result["final_report"]
        assert next(tmp_path.glob("*.md")).read_text(encoding="utf-8") == result["final_report"]
        return
    with pytest.raises((RuntimeError, PermissionError, InterruptedError)):
        generate()
    assert not state["is_complete"]
    assert not state["final_report"]
    assert not list(tmp_path.glob("*.md"))


def test_failed_rerun_is_not_evaluated_as_the_previous_success(monkeypatch, tmp_path):
    from experiments import runner
    from eval import run_eval

    monkeypatch.setattr(runner, "RESULTS_DIR", str(tmp_path))
    monkeypatch.setattr(run_eval, "EXPERIMENTS_DIR", tmp_path)

    class Model:
        fail = False

        def invoke(self, messages):
            if self.fail:
                raise RuntimeError("controlled model failure")
            return SimpleNamespace(content="# 香港规划报告\n\n有效案例研究。")

    model = Model()
    monkeypatch.setattr(runner, "get_llm", lambda **kw: model)
    args = ("baseline", {"mode": "single_llm"}, "香港更新", 0)
    success = runner.run_single_experiment(*args)
    assert success["status"] == "success"
    assert "有效案例研究" in run_eval.load_case_content("baseline", "香港更新", 0)

    model.fail = True
    failure = runner.run_single_experiment(*args)
    assert failure["status"] == "error"
    assert "controlled model failure" in failure["error"]
    assert run_eval.load_case_content("baseline", "香港更新", 0) is None
    # 旧文件保留用于诊断，但不得冒充本次输出。
    assert "有效案例研究" in (Path(success["run_dir"]) / "final_report.md").read_text(encoding="utf-8")


def test_blank_baseline_is_not_a_successful_experiment(monkeypatch, tmp_path):
    from experiments import runner
    from eval import run_eval

    monkeypatch.setattr(runner, "RESULTS_DIR", str(tmp_path))
    monkeypatch.setattr(run_eval, "EXPERIMENTS_DIR", tmp_path)
    monkeypatch.setattr(runner, "get_llm", lambda **kw: SimpleNamespace(
        invoke=lambda messages: SimpleNamespace(content=" \n")))
    result = runner.run_single_experiment("baseline", {"mode": "single_llm"}, "香港更新", 0)
    assert result["status"] == "error"
    assert run_eval.load_case_content("baseline", "香港更新", 0) is None


@pytest.mark.parametrize("outcome", ["running", "cancelled", "write_error", "changed"])
def test_rerun_cannot_reuse_uncommitted_or_changed_report(monkeypatch, tmp_path, outcome):
    from experiments import runner
    from eval import run_eval

    monkeypatch.setattr(runner, "RESULTS_DIR", str(tmp_path))
    monkeypatch.setattr(run_eval, "EXPERIMENTS_DIR", tmp_path)

    class Model:
        rerun = False

        def invoke(self, messages):
            if self.rerun:
                if outcome == "running":
                    assert run_eval.load_case_content("baseline", "香港更新", 0) is None
                elif outcome == "cancelled":
                    raise InterruptedError("cancelled by user")
            return SimpleNamespace(content="# 香港规划报告\n有效案例。")

    model = Model()
    monkeypatch.setattr(runner, "get_llm", lambda **kw: model)
    args = ("baseline", {"mode": "single_llm"}, "香港更新", 0)
    success = runner.run_single_experiment(*args)
    assert success["status"] == "success"
    report_path = Path(success["run_dir"]) / "final_report.md"
    if outcome == "changed":
        report_path.write_text("# unrelated replacement", encoding="utf-8")
        assert run_eval.load_case_content("baseline", "香港更新", 0) is None
        return
    if outcome == "write_error":
        from pathlib import Path as FilePath
        original = FilePath.open

        def fail_report_write(path, mode="r", *a, **kw):
            if "w" in mode and "report" in path.name:
                raise PermissionError("controlled write failure")
            return original(path, mode, *a, **kw)

        monkeypatch.setattr(FilePath, "open", fail_report_write)
    model.rerun = True
    result = runner.run_single_experiment(*args)
    if outcome == "running":
        assert result["status"] == "success"
    else:
        assert result["status"] == ("cancelled" if outcome == "cancelled" else "error")
        assert run_eval.load_case_content("baseline", "香港更新", 0) is None


def test_legacy_success_requires_explicit_import_opt_in(monkeypatch, tmp_path):
    import json
    from eval import run_eval

    monkeypatch.setattr(run_eval, "EXPERIMENTS_DIR", tmp_path)
    directory = tmp_path / "baseline" / "query_1_香港更新"
    directory.mkdir(parents=True)
    (directory / "meta.json").write_text(json.dumps({"status": "success"}), encoding="utf-8")
    (directory / "final_report.md").write_text("# 历史报告", encoding="utf-8")
    assert run_eval.load_case_content("baseline", "香港更新", 0) is None
    assert run_eval.load_case_content("baseline", "香港更新", 0, allow_legacy=True) == "# 历史报告"


def test_failed_experiment_is_skipped_before_contacting_judge(monkeypatch, tmp_path):
    from experiments import runner
    from eval import run_eval

    monkeypatch.setattr(runner, "RESULTS_DIR", str(tmp_path))
    monkeypatch.setattr(run_eval, "EXPERIMENTS_DIR", tmp_path)
    monkeypatch.setattr(run_eval, "EVAL_OUTPUT_DIR", tmp_path / "evaluations")
    query = run_eval.TEST_QUERIES[0]
    monkeypatch.setattr(runner, "get_llm", lambda **kw: SimpleNamespace(
        invoke=lambda messages: SimpleNamespace(content="")))
    assert runner.run_single_experiment("baseline", {"mode": "single_llm"}, query, 0)["status"] == "error"

    class Judge:
        model = "offline-test"

        def evaluate(self, *args, **kwargs):
            pytest.fail("失败报告不得触发付费评委请求")

    monkeypatch.setattr(run_eval, "get_judge", lambda *args: Judge())
    assert run_eval.run_pairwise_evaluation("baseline", "baseline", query_indexes=[0]) == []


def test_experiment_cli_signals_failed_delivery(monkeypatch, tmp_path, capsys):
    import runpy
    import sys
    import experiments
    import llm

    monkeypatch.setattr(experiments, "RESULTS_DIR", str(tmp_path))
    monkeypatch.setattr(llm, "get_llm", lambda **kw: SimpleNamespace(
        invoke=lambda messages: SimpleNamespace(content="")))
    monkeypatch.setattr(sys, "argv", ["experiments.runner", "--exp", "baseline_single_llm", "--query-index", "0"])
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(Path(experiments.__file__).with_name("runner.py")), run_name="__main__")
    assert exc.value.code == 1
    assert "error" in capsys.readouterr().out


def test_baseline_blocks_deliver_plain_text_to_evaluation(monkeypatch, tmp_path):
    from experiments import runner
    from eval import run_eval
    from langchain_core.messages import AIMessage

    monkeypatch.setattr(runner, "RESULTS_DIR", str(tmp_path))
    monkeypatch.setattr(run_eval, "EXPERIMENTS_DIR", tmp_path)
    response = AIMessage(content=[{"type": "text", "text": "住房"}, {"type": "text", "text": "交通"}])
    monkeypatch.setattr(runner, "get_llm", lambda **kw: SimpleNamespace(invoke=lambda messages: response))
    result = runner.run_single_experiment("baseline", {"mode": "single_llm"}, "香港更新", 0)
    assert result["status"] == "success"
    assert run_eval.load_case_content("baseline", "香港更新", 0) == "住房 交通"


@pytest.mark.parametrize("content", [None, [], [{"type": "tool_call", "name": "search"}],
                                     [{"type": "thinking", "text": "internal"}]])
def test_non_text_baseline_cannot_be_published(monkeypatch, tmp_path, content):
    from experiments import runner
    monkeypatch.setattr(runner, "RESULTS_DIR", str(tmp_path))
    monkeypatch.setattr(runner, "get_llm", lambda **kw: SimpleNamespace(
        invoke=lambda messages: SimpleNamespace(content=content)))
    result = runner.run_single_experiment("baseline", {"mode": "single_llm"}, "q", 0)
    assert result["status"] == "error"
    assert not (Path(result["run_dir"]) / "final_report.md").exists()


@pytest.mark.parametrize("mode", ["workflow", "plan_execute"])
def test_experiment_records_original_failure(monkeypatch, tmp_path, mode):
    import json
    import llm
    from agents import scenario_agent
    from experiments import runner

    data = tmp_path / "local.csv"
    data.write_text("area,value\nhk,1\n", encoding="utf-8")
    monkeypatch.setattr(scenario_agent, "HONGKONG_DATA_FILE", str(data))
    # Windows 沙箱内深层的断点目录可能超过传统的 260 字符路径限制。
    import os
    base = str(tmp_path)
    if os.name == "nt" and not base.startswith("\\\\?\\"):
        base = "\\\\?\\" + base
    monkeypatch.setattr(runner, "RESULTS_DIR", base)

    def unavailable(**kwargs):
        raise ValueError("offline client configuration failure")

    monkeypatch.setattr(llm, "ChatOpenAI", unavailable)
    run = runner.run_single_experiment(mode, {"mode": mode}, "q", 0)
    saved = json.loads((Path(run["run_dir"]) / "meta.json").read_text(encoding="utf-8"))
    assert saved["status"] == "error"
    assert "offline client configuration failure" in saved["error"]
    assert "ValueError: offline client configuration failure" in saved["traceback"]
