"""
Workflow 流水线的唯一归属：节点、顺序、并行分组、评审循环上限、UI 标签。

workflow.py（LangGraph 装配）、main.py（断点恢复）、server.py（Web 推进）、
router.py / evaluation_agent.py（评审循环上限）都从这里读。
不要在任何调用方手写步骤序列或写死 3 轮。
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple

CASE_QUERY_COUNT = 3          # 每个核心问题一个并行检索节点
MAX_REVIEW_ITERATIONS = 3     # evaluation ⇄ feedback_loop 最多轮数

REVIEW_PASSED = "generate_report"   # should_continue 的两个取值
REVIEW_RETRY = "feedback_loop"


def case_query_step_ids() -> List[str]:
    return [f"case_query_{i}" for i in range(1, CASE_QUERY_COUNT + 1)]


@dataclass(frozen=True)
class Stage:
    members: Tuple[str, ...]   # 多于一个即并行执行
    review: bool = False       # evaluation ⇄ feedback_loop 循环阶段


STAGES: Tuple[Stage, ...] = (
    Stage(("scenario_deconstruction",)),
    Stage(tuple(case_query_step_ids())),
    Stage(("gap_analysis",)),
    Stage(("evaluation", "feedback_loop"), review=True),
    Stage(("generate_report",)),
)

# Web UI 步骤表：(标签, 描述)。feedback_loop 是评审内部循环，不单独展示。
STEP_LABELS: Dict[str, Tuple[str, str]] = {
    "scenario_deconstruction": ("情景解构", "分析本地数据与情境"),
    "case_query_1": ("案例查询 #1", "搜索第一个核心问题的全球案例"),
    "case_query_2": ("案例查询 #2", "搜索第二个核心问题的全球案例"),
    "case_query_3": ("案例查询 #3", "搜索第三个核心问题的全球案例"),
    "gap_analysis": ("差异分析", "对比全球经验与本地情境"),
    "evaluation": ("方案评审", "评估规划方案质量"),
    "generate_report": ("生成报告", "撰写最终规划方案"),
}


def ordered_step_ids() -> List[str]:
    return [m for s in STAGES for m in s.members]


def edges() -> List[Tuple[str, str]]:
    """
    LangGraph 的固定边。评审阶段的出口是条件边（router.should_continue 决定
    generate_report 或 feedback_loop），不在此列；feedback_loop 之后回到 evaluation 再评审。
    """
    result = []
    for prev, cur in zip(STAGES, STAGES[1:]):
        if prev.review:
            continue
        entries = cur.members[:1] if cur.review else cur.members
        for a in prev.members:
            for b in entries:
                result.append((a, b))
    for stage in STAGES:
        if stage.review:
            result.extend((stage.members[1], step) for step in case_query_step_ids())
    return result
