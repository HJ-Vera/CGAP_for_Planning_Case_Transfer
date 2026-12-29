"""
路由函数 — 工作流条件判断
"""

from state import AgentState
from pipeline import MAX_REVIEW_ITERATIONS, REVIEW_PASSED, REVIEW_RETRY


def should_continue(state: AgentState) -> str:
    """评审未通过且未达轮数上限则回到 feedback_loop 再评审，否则出报告。"""
    if state.get("is_complete", False):
        return REVIEW_PASSED
    if state.get("iteration_count", 0) >= MAX_REVIEW_ITERATIONS:
        return "review_pending"
    return REVIEW_RETRY
