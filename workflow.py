"""
工作流构建 — 使用 LangGraph 构建多智能体工作流 (异步版)
三个 case_query 节点现在并行执行（Fan-out → Fan-in）
"""

from langgraph.graph import StateGraph, END

from state import AgentState, case_result_key
from pipeline import STAGES, MAX_REVIEW_ITERATIONS, REVIEW_PASSED, REVIEW_RETRY, case_query_step_ids, ordered_step_ids, edges
from agents.scenario_agent import scenario_deconstruction_agent
from agents.case_query_agent import case_query_agent
from agents.gap_analysis_agent import gap_analysis_agent
from agents.evaluation_agent import evaluation_agent
from agents.feedback import feedback_loop
from agents.report_generator import generate_final_report
from router import should_continue

from checkpoint import CheckpointManager

_module_ckpt_manager: CheckpointManager = None


def set_checkpoint_manager(mgr: CheckpointManager):
    global _module_ckpt_manager
    _module_ckpt_manager = mgr


def _wrap_with_checkpoint(step_name: str, fn, step_runner=None):
    """包装 agent 函数，执行后自动保存 checkpoint（支持 sync/async）"""
    async def wrapped(state):
        result = await step_runner(step_name, fn, state) if step_runner else await fn(state)
        if _module_ckpt_manager:
            _module_ckpt_manager.save(result, step_name)
        return result
    return wrapped


def build_workflow(ckpt: CheckpointManager = None, *, agents=None, step_runner=None):
    """
    构建 LangGraph 工作流。节点、顺序、并行分组、评审循环全部来自 pipeline.STAGES。

    案例查询阶段采用 Fan-out / Fan-in 并行模式：
       scenario_deconstruction
            ├─▶ case_query_1 ─┐
            ├─▶ case_query_2 ─┼─▶ gap_analysis ─▶ evaluation ⇄ feedback_loop ─▶ generate_report
            └─▶ case_query_3 ─┘

    三个节点各自只返回局部状态 {"case_results": {"problem_N": [...]}}，
    由 state.py 中的 merge_case_results reducer 自动合并。
    """
    if ckpt:
        set_checkpoint_manager(ckpt)

    workflow = StateGraph(AgentState)
    agents = agents or {}

    def _case_query_node(i: int):
        async def _cq(s):
            cases = await agents.get("case_query", case_query_agent)(s, i)
            return {"case_results": {case_result_key(i + 1): cases}}
        return _cq

    nodes = {
        "scenario_deconstruction": scenario_deconstruction_agent,
        "gap_analysis": gap_analysis_agent,
        "evaluation": evaluation_agent,
        "feedback_loop": feedback_loop,
        "generate_report": generate_final_report,
    }
    nodes.update({k: v for k, v in agents.items() if k != "case_query"})
    for i, step_id in enumerate(case_query_step_ids()):
        nodes[step_id] = _case_query_node(i)

    for step_id in ordered_step_ids():
        workflow.add_node(step_id, _wrap_with_checkpoint(step_id, nodes[step_id], step_runner))

    entry = STAGES[0].members[0]
    review = next(s for s in STAGES if s.review)
    evaluation_id, feedback_id = review.members
    final = STAGES[-1].members[0]

    workflow.set_entry_point(entry)
    for a, b in edges():
        workflow.add_edge(a, b)
    workflow.add_node("review_pending", lambda s: {"review_status": "pending", "is_complete": False, "final_report": ""})
    workflow.add_edge("review_pending", END)
    workflow.add_conditional_edges(
        evaluation_id, should_continue, {REVIEW_PASSED: final, REVIEW_RETRY: feedback_id, "review_pending": "review_pending"},
    )
    workflow.add_edge(final, END)

    return workflow.compile()


def visualize_workflow(app):
    """可视化工作流图结构（终端文字版）"""
    try:
        mermaid_text = app.get_graph().draw_mermaid()
        print("\n📊 工作流 Mermaid 图:")
        print(mermaid_text)
    except Exception as e:
        print(f"无法可视化图结构: {e}")
        print("\n工作流阶段（来自 pipeline.STAGES）:")
        for i, stage in enumerate(STAGES, 1):
            names = " / ".join(stage.members)
            if stage.review:
                note = f"（评审循环，最多 {MAX_REVIEW_ITERATIONS} 轮）"
            elif len(stage.members) > 1:
                note = "（并行）"
            else:
                note = ""
            print(f"{i}. {names}{note}")
