"""PE 子任务执行：深度研究是协程，同步执行器无论在不在事件循环里都得能跑。"""

import asyncio

import pytest


def _wire_fakes(monkeypatch):
    import plan_execute.sub_agents as sa

    class _Resp:
        content = "ok"

    class _FakeLLM:
        def invoke(self, _msgs):
            return _Resp()

    monkeypatch.setattr(sa, "get_llm", lambda **_k: _FakeLLM())
    monkeypatch.setattr(sa, "load_prompt", lambda *_a, **_k: "p")
    monkeypatch.setattr(sa, "fetch_with_fallback", lambda url, **_k: "x" * 5000)

    seen = {}

    async def fake_deep(**kwargs):
        seen.update(kwargs)
        return {"extraction": {"city": "HK"}, "final_report": "REPORT", "loop_count": 0}

    monkeypatch.setattr(sa, "deep_case_research", fake_deep)
    return sa, seen


TASK = {
    "task_type": "deep_research_case",
    "params": {"title": "T", "url": "http://example.com", "snippet": "s"},
    "dependencies": [],
}
STATE = {"user_query": "q", "target_city": "香港"}


def test_deep_research_task_runs_from_a_plain_sync_context(monkeypatch):
    sa, seen = _wire_fakes(monkeypatch)

    result = sa.execute_task(STATE, TASK)

    assert result["final_report"] == "REPORT"
    assert seen["case"]["title"] == "T"
    assert "fetch_webpage_content" not in seen
    assert "search_serper" not in seen


def test_deep_research_task_runs_even_inside_a_running_loop(monkeypatch):
    sa, _ = _wire_fakes(monkeypatch)

    async def go():
        # 模拟同步节点被放到了事件循环线程上执行
        return sa.execute_task(STATE, TASK)

    assert asyncio.run(go())["final_report"] == "REPORT"


def test_run_coroutine_blocking_returns_result_in_both_contexts():
    from plan_execute.sub_agents import run_coroutine_blocking

    async def coro():
        return 42

    assert run_coroutine_blocking(coro()) == 42
    assert asyncio.run(_call_from_loop()) == 42


async def _call_from_loop():
    from plan_execute.sub_agents import run_coroutine_blocking

    async def coro():
        return 42

    return run_coroutine_blocking(coro())
