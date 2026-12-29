"""
状态定义 — 系统全局状态类型
"""

from typing import TypedDict, List, Dict, Annotated

from typing_extensions import NotRequired


class LocalContext(TypedDict):
    """情景建模阶段的产出。Workflow（scenario_agent）与 PE（sub_agents）必须写同一组 key。"""
    matched_area: str
    matched_areas: List[str]
    local_data: Dict
    data_analysis: str
    # 仅 Workflow 模式产出
    matched_rows_data: NotRequired[List[Dict]]
    public_opinion: NotRequired[str]
    context_summary: NotRequired[str]
    full_response: NotRequired[str]
    # 仅 PE 模式产出
    area_column: NotRequired[str]
    all_areas: NotRequired[List[str]]


def case_result_key(n: int) -> str:
    """case_results / gap_analysis 的 key：第 n 个核心问题（1-based）。唯一允许拼 "problem_N" 的地方。"""
    return f"problem_{n}"


def merge_case_results(existing: Dict, update: Dict) -> Dict:
    """
    并行 case_query 节点各自返回局部 {"problem_N": [...]}，这里是唯一的合并规则。
    LangGraph 走 Annotated reducer；main.py / server.py 手动驱动时也调用它。
    """
    return {**existing, **update} if update else {}


class AgentState(TypedDict):
    """系统全局状态"""
    # 输入
    user_query: str
    target_city: str

    # 情景解构阶段
    local_context: LocalContext
    core_problems: List[str]
    rewritten_problems: List[str]

    # 案例查询阶段
    # Annotated + reducer：三个并行节点分别写入 problem_1/2/3，自动合并
    case_results: Annotated[Dict[str, List[Dict]], merge_case_results]

    # 差异分析阶段
    gap_analysis: Dict
    adaptation_plan: str

    # 评估阶段
    evaluation_scores: Dict
    feedback: str
    review_status: NotRequired[str]
    iteration_count: int

    # 最终输出
    final_report: str
    is_complete: bool
