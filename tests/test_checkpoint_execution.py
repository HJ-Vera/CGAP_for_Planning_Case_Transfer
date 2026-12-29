import asyncio
import pytest


def test_parallel_resume_keeps_complete_context_and_only_reruns_missing_branch(monkeypatch, tmp_path):
    import checkpoint
    from workflow import build_workflow
    monkeypatch.setattr(checkpoint, "CHECKPOINT_DIR", str(tmp_path))
    ckpt = checkpoint.CheckpointManager("resume")
    finished = []
    fail = True

    async def context(s):
        return {"local_context": {"matched_area": "香港"}}

    async def cases(s, i):
        await asyncio.sleep(0.04 if i == 1 else 0)
        if i == 1 and fail:
            raise RuntimeError("interrupted branch")
        finished.append(i)
        return [{"title": str(i)}]

    async def gap(s):
        return {"adaptation_plan": "方案"}

    async def review(s):
        return {"is_complete": True}

    async def report(s):
        return {"final_report": s["user_query"] + s["local_context"]["matched_area"]}

    agents = {"scenario_deconstruction": context, "case_query": cases,
              "gap_analysis": gap, "evaluation": review, "generate_report": report}
    with pytest.raises(RuntimeError):
        asyncio.run(build_workflow(ckpt, agents=agents).ainvoke(
            {"user_query": "q", "case_results": {}, "iteration_count": 0}))
    _, state = ckpt.load_latest()
    assert state["user_query"] == "q"
    assert set(state["case_results"]) == {"problem_1", "problem_3"}
    fail = False
    result = asyncio.run(build_workflow(ckpt, agents=agents,
        completed_steps=ckpt.get_completed_steps()).ainvoke(state))
    assert sorted(finished) == [0, 1, 2]
    assert len(result["case_results"]) == 3
    assert result["final_report"] == "q香港"


def test_checkpoints_are_isolated_and_feedback_invalidates_previous_round(monkeypatch, tmp_path):
    import checkpoint
    monkeypatch.setattr(checkpoint, "CHECKPOINT_DIR", str(tmp_path))
    a, b = checkpoint.CheckpointManager(), checkpoint.CheckpointManager()
    assert a.run_id != b.run_id
    old = {"user_query": "q", "case_results": {"problem_1": ["old"]}, "iteration_count": 0}
    a.save(old, "case_query_1")
    a.save({**old, "case_results": {}, "iteration_count": 1}, "feedback_loop")
    _, state = a.load_latest()
    assert not state["case_results"]
    assert "case_query_1" not in a.get_completed_steps()
    assert b.load_latest() == (None, None)
