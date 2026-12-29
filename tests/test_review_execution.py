import asyncio


def test_rejected_plan_is_retrieved_and_analyzed_again():
    from workflow import build_workflow
    seen = []

    async def context(s):
        return {"rewritten_problems": ["old"] * 3, "core_problems": ["q"] * 3}

    async def search(s, i):
        return [{"title": s["rewritten_problems"][i]}]

    async def gap(s):
        return {"adaptation_plan": s["case_results"]["problem_1"][0]["title"]}

    async def review(s):
        seen.append(s["adaptation_plan"])
        return {"is_complete": len(seen) == 2, "iteration_count": len(seen)}

    async def feedback(s):
        return {"rewritten_problems": ["new"] * 3}

    async def report(s):
        return {"final_report": s["adaptation_plan"]}

    graph = build_workflow(agents={"scenario_deconstruction": context, "case_query": search,
        "gap_analysis": gap, "evaluation": review, "feedback_loop": feedback,
        "generate_report": report})
    result = asyncio.run(graph.ainvoke({"case_results": {}, "iteration_count": 0}))
    assert seen == ["old", "new"]
    assert result["final_report"] == "new"


def test_invalid_review_retries_without_consuming_content_iteration(monkeypatch):
    from agents import evaluation_agent as module
    from types import SimpleNamespace
    outputs = iter(["无法打分", "问题匹配度: 90\n信息完整性: 90\n逻辑连贯性: 90\n实施可行性: 90"])

    class Model:
        async def ainvoke(self, messages):
            return SimpleNamespace(content=next(outputs))

    monkeypatch.setattr(module, "get_llm", lambda **kw: Model())
    result = asyncio.run(module.evaluation_agent({"user_query": "q", "local_context": {},
        "core_problems": ["q"], "adaptation_plan": "plan", "iteration_count": 0}))
    assert result["evaluation_scores"]["total_score"] == 360
    assert result["iteration_count"] == 0


def test_exhausted_content_review_never_generates_formal_report():
    from workflow import build_workflow
    async def reject(s):
        return {"is_complete": False, "iteration_count": 3}
    async def forbidden(s):
        raise AssertionError("不得交付未通过评审的报告")
    async def empty(s):
        return {}
    async def cases(s, i):
        return []
    result = asyncio.run(build_workflow(agents={"scenario_deconstruction": empty,
        "case_query": cases, "gap_analysis": empty, "evaluation": reject,
        "generate_report": forbidden}).ainvoke({"case_results": {}, "final_report": ""}))
    assert result["review_status"] == "pending"
    assert not result["final_report"]


def test_resumed_no_gap_review_uses_problem_identity(monkeypatch):
    import config
    from agents import evaluation_agent as module
    from types import SimpleNamespace

    class Reviewer:
        async def ainvoke(self, messages):
            prompt = messages[-1].content
            assert "### 住房\n住房摘要" in prompt and "### 交通\n交通摘要" in prompt
            return SimpleNamespace(content="问题匹配度:90\n信息完整性:90\n逻辑连贯性:90\n实施可行性:90")

    monkeypatch.setattr(module, "get_llm", lambda **kw: Reviewer())
    with config.run_settings({"USE_GAP_ANALYSIS": False}):
        asyncio.run(module.evaluation_agent({
            "user_query": "q", "local_context": {}, "core_problems": ["住房", "交通", "社区"],
            "case_results": {f"problem_{i}": [{"global_summary": title + "摘要"}]
                             for i, title in [(3, "社区"), (1, "住房"), (2, "交通")]},
        }))


def test_out_of_range_fraction_cannot_pass_review(monkeypatch):
    import pytest
    from agents import evaluation_agent as module
    from types import SimpleNamespace

    class Reviewer:
        async def ainvoke(self, messages):
            return SimpleNamespace(content="问题匹配度:100.9/100 - 异常\n信息完整性:90/100\n逻辑连贯性:90\n实施可行性:90")

    monkeypatch.setattr(module, "get_llm", lambda **kw: Reviewer())
    with pytest.raises(RuntimeError, match="评分"):
        asyncio.run(module.evaluation_agent({"user_query": "q", "local_context": {},
                                             "core_problems": ["住房"], "adaptation_plan": "plan"}))
