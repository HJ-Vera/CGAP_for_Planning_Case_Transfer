"""
路由函数 — 工作流条件判断
"""

from state import AgentState
from pipeline import MAX_REVIEW_ITERATIONS, REVIEW_PASSED, REVIEW_RETRY


def should_continue(state: AgentState) -> str:
    """通过则出报告，未通过则重检；达到上限转人工复核。"""
    if state.get("is_complete", False):
        return REVIEW_PASSED
    if state.get("iteration_count", 0) >= MAX_REVIEW_ITERATIONS:
        return "review_pending"
    return REVIEW_RETRY
