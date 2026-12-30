"""用真实检查点、工作流与 HTTP 入口验证交付，模型响应为离线替身。"""
import asyncio
from types import SimpleNamespace
import pytest


@pytest.mark.parametrize('entrypoint', ['cli', 'web'])
@pytest.mark.parametrize('failure', [False, True])
def test_resumed_entrypoints_deliver_success_or_report_error(monkeypatch, tmp_path, entrypoint, failure, capsys):
    import checkpoint
    import config
    from agents import report_generator
    from pipeline import case_query_step_ids
    monkeypatch.setattr(checkpoint, 'CHECKPOINT_DIR', str(tmp_path / 'checkpoints'))
    monkeypatch.setattr(report_generator, 'OUTPUT_DIR', str(tmp_path))
    monkeypatch.setattr(config, 'OUTPUT_DIR', str(tmp_path))
    ckpt = checkpoint.CheckpointManager('entrypoint')
    state = {'user_query': '入口恢复测试', 'target_city': '香港', 'local_context': {},
             'core_problems': ['住房', '交通', '社区'], 'rewritten_problems': [],
             'case_results': {}, 'gap_analysis': {}, 'adaptation_plan': '规划方案',
             'evaluation_scores': {}, 'iteration_count': 0, 'is_complete': True, 'final_report': ''}
    for step in ['scenario_deconstruction', *case_query_step_ids(), 'gap_analysis', 'evaluation']:
        ckpt.save(state, step)

    class Model:
        async def ainvoke(self, messages):
            if failure:
                raise RuntimeError('controlled endpoint failure')
            return SimpleNamespace(content='# 已恢复的规划报告\n案例依据明确。')

    monkeypatch.setattr(report_generator, 'get_llm', lambda **kw: Model())
    if entrypoint == 'cli':
        from main import main
        result = asyncio.run(main(state['user_query'], resume_run_id=ckpt.run_id))
        if failure:
            assert result is None
        else:
            assert '已恢复' in result['final_report']
            assert result["final_report"] in capsys.readouterr().out
            assert (tmp_path / "planning_report.md").read_text(encoding="utf-8") == result["final_report"]
    else:
        from fastapi.testclient import TestClient
        from server import app
        with TestClient(app) as client:
            started = client.post('/api/run', json={'query': state['user_query']}).json()
            events = client.get('/api/stream/' + started['task_id']).text
            status = client.get('/api/status/' + started['task_id']).json()
        assert status['status'] == ('error' if failure else 'done')
        assert 'event: done' in events
        if not failure:
            assert '已恢复' in status['result']['final_report']


def test_web_resumes_only_explicit_same_name_checkpoint(monkeypatch, tmp_path):
    import checkpoint
    from agents import report_generator
    from fastapi.testclient import TestClient
    from pipeline import case_query_step_ids
    from server import app

    monkeypatch.setattr(checkpoint, "CHECKPOINT_DIR", str(tmp_path / "ckpt"))
    monkeypatch.setattr(report_generator, "OUTPUT_DIR", str(tmp_path))

    class Model:
        async def ainvoke(self, messages):
            return SimpleNamespace(content="# 已恢复")

    monkeypatch.setattr(report_generator, "get_llm", lambda **kw: Model())
    for name in ("same-01", "same-02"):
        ckpt = checkpoint.CheckpointManager(name)
        state = dict(user_query="同名", target_city="香港", local_context={}, core_problems=[],
                     rewritten_problems=[], case_results={}, gap_analysis={}, adaptation_plan=name,
                     evaluation_scores={}, iteration_count=0, is_complete=True, final_report="")
        for step in ["scenario_deconstruction", *case_query_step_ids(), "gap_analysis", "evaluation"]:
            ckpt.save(state, step)

    with TestClient(app) as client:
        choice = client.post("/api/run", json={"query": "同名"})
        assert choice.status_code == 409
        assert {r["run_id"] for r in choice.json()["runs"]} == {"same-01", "same-02"}
        for query, run_id in [("无关", "same-01"), ("同名", "missing")]:
            assert client.post("/api/run", json={"query": query, "run_id": run_id}).status_code == 404
        started = client.post("/api/run", json={"query": "同名", "run_id": "same-01"}).json()
        client.get("/api/stream/" + started["task_id"])
        status = client.get("/api/status/" + started["task_id"]).json()
        assert status["result"]["adaptation_plan"] == "same-01"
        assert status["run_id"] == "same-01"


def test_cli_failed_resume_exits_nonzero(monkeypatch, tmp_path):
    import runpy
    import sys
    import checkpoint
    from agents import report_generator
    from pipeline import case_query_step_ids
    monkeypatch.setattr(checkpoint, "CHECKPOINT_DIR", str(tmp_path))
    ckpt = checkpoint.CheckpointManager("failed-cli")
    state = dict(user_query="q", local_context={}, core_problems=[], rewritten_problems=[],
                 case_results={}, gap_analysis={}, adaptation_plan="plan", evaluation_scores={},
                 iteration_count=0, is_complete=True, final_report="")
    for step in ["scenario_deconstruction", *case_query_step_ids(), "gap_analysis", "evaluation"]:
        ckpt.save(state, step)

    class Model:
        async def ainvoke(self, messages):
            raise RuntimeError("offline report failure")

    monkeypatch.setattr(report_generator, "get_llm", lambda **kw: Model())
    monkeypatch.setattr(sys, "argv", ["main.py", "--resume", ckpt.run_id])
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_module("main", run_name="__main__")
    assert exit_info.value.code == 1


def test_web_retry_identifies_failed_parallel_problem(monkeypatch, tmp_path):
    import checkpoint
    from agents.case_query_agent import LLMService
    from fastapi.testclient import TestClient
    from server import app
    monkeypatch.setattr(checkpoint, "CHECKPOINT_DIR", str(tmp_path))
    ckpt = checkpoint.CheckpointManager("interrupted")
    ckpt.save(dict(user_query="q", target_city="香港", local_context={"matched_area": "香港"},
                   rewritten_problems=["住房", "交通", "社区"], case_results={}),
              "scenario_deconstruction")

    async def translate(*args, **kwargs):
        if "住房" in kwargs["messages"][-1].content:
            await asyncio.sleep(0.02)
            raise RuntimeError("translation failure")
        await asyncio.sleep(2)
        raise RuntimeError("late failure")

    monkeypatch.setattr(LLMService, "ainvoke", translate)
    with TestClient(app) as client:
        task = client.post("/api/run", json={"query": "q"}).json()["task_id"]
        events = client.get("/api/stream/" + task).text
        status = client.get("/api/status/" + task).json()
    assert status["status"] == "error" and "Traceback" not in events
    assert status["result"]["retry_step"] == "case_query_1"
    assert status["result"]["resume_run_id"] == ckpt.run_id


def test_pending_draft_does_not_block_another_run_for_same_query(monkeypatch, tmp_path):
    import checkpoint
    from agents import report_generator
    from fastapi.testclient import TestClient
    from pipeline import case_query_step_ids
    from server import app

    monkeypatch.setattr(checkpoint, "CHECKPOINT_DIR", str(tmp_path / "checkpoints"))
    monkeypatch.setattr(report_generator, "OUTPUT_DIR", str(tmp_path))

    class Model:
        async def ainvoke(self, messages):
            return SimpleNamespace(content="# 新报告")

    monkeypatch.setattr(report_generator, "get_llm", lambda **kw: Model())
    for name, approved in [("draft", False), ("interrupted", True)]:
        ckpt = checkpoint.CheckpointManager(name)
        state = dict(user_query="同一问题", target_city="香港", local_context={}, core_problems=[],
                     rewritten_problems=[], case_results={}, gap_analysis={}, adaptation_plan=name,
                     evaluation_scores={}, iteration_count=0 if approved else 3,
                     is_complete=approved, final_report="")
        for step in ["scenario_deconstruction", *case_query_step_ids(), "gap_analysis", "evaluation"]:
            ckpt.save(state, step)

    with TestClient(app) as client:
        response = client.post("/api/run", json={"query": "同一问题"})
        assert response.status_code == 200
        assert response.json()["run_id"] == "interrupted"
        client.get("/api/stream/" + response.json()["task_id"])
        assert client.post("/api/run", json={"query": "同一问题", "run_id": "draft"}).status_code == 404
    assert checkpoint.CheckpointManager("draft").load_latest()[1]["adaptation_plan"] == "draft"


def test_resumed_cli_pending_exit_preserves_last_delivery(monkeypatch, tmp_path, capsys):
    import runpy
    import sys
    import checkpoint
    import config
    from pipeline import case_query_step_ids

    monkeypatch.setattr(checkpoint, "CHECKPOINT_DIR", str(tmp_path / "checkpoints"))
    monkeypatch.setattr(config, "OUTPUT_DIR", str(tmp_path))
    last = tmp_path / "planning_report.md"
    last.write_text("previous", encoding="utf-8")
    ckpt = checkpoint.CheckpointManager("pending-cli")
    state = dict(user_query="q", case_results={}, review_status="pending", is_complete=False,
                 iteration_count=3, adaptation_plan="draft", final_report="")
    for step in ["scenario_deconstruction", *case_query_step_ids(), "gap_analysis", "evaluation"]:
        ckpt.save(state, step)
    monkeypatch.setattr(sys, "argv", ["main.py", "--resume", ckpt.run_id])
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_module("main", run_name="__main__")
    assert exit_info.value.code == 2
    assert "待人工复核" in capsys.readouterr().out
    assert last.read_text(encoding="utf-8") == "previous"
