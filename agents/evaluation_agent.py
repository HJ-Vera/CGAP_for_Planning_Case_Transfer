"""
智能体 4: 评审智能体
- 评估方案质量
- 决定是否需要重新搜索
"""

import re

from langchain_core.messages import SystemMessage, HumanMessage

from state import AgentState, case_result_key
from pipeline import MAX_REVIEW_ITERATIONS
import config
from config import TOKEN_LIMITS, PLANNING_KNOWLEDGE_MD
from llm import get_llm
from services.llm_service import extract_content
from prompts import load_prompt
from tools.data_loader import read_md_file


async def evaluation_agent(state: AgentState) -> AgentState:
    """
    评审智能体
    - 评估方案质量
    - 决定是否需要重新搜索
    """
    print("\n" + "="*60)
    print("⚖️ 评审智能体启动")
    print("="*60)

    llm = get_llm(max_tokens=TOKEN_LIMITS["evaluation_agent"])
    # 简化评估prompt
    if not config.setting("USE_GAP_ANALYSIS"):
        print("⚠️ 差异分析已关闭，使用全球案例总结代替")
        summaries = []
        core_problems = state.get("core_problems", [])
        for i, problem_text in enumerate(core_problems, 1):
            cases = state.get("case_results", {}).get(case_result_key(i), [])
            if cases and isinstance(cases, list):
                summary = cases[0].get("global_summary", "")
                if summary:
                    summaries.append(f"### {problem_text}\n{summary}")
        adaptation_plan = "\n\n".join(summaries) if summaries else "无全球案例总结"
    else:
        adaptation_plan = state.get("adaptation_plan", "无改造方案可评审")

    md_content = read_md_file(PLANNING_KNOWLEDGE_MD)    
    prompt = load_prompt(
        "agents/evaluation_agent", "01_evaluation_prompt",
        user_query=state['user_query'],
        matched_area=state['local_context'].get('matched_area', 'Unknown'),
        data_analysis=state['local_context'].get('data_analysis', ''),
        context_summary=state['local_context'].get('context_summary', ''),
        full_response=state['local_context'].get('full_response', ''),
        md_content=md_content,
        core_problems_list=chr(10).join([f"{i+1}. {p}" for i, p in enumerate(state['core_problems'])]),
        adaptation_plan=adaptation_plan,
    )

    messages = [SystemMessage(content="你是评审专家"), HumanMessage(content=prompt)]
    dimensions = {
        "问题匹配度": "problem_matching", "信息完整性": "information_completeness",
        "逻辑连贯性": "logical_coherence", "实施可行性": "implementation_feasibility",
    }
    # 接受整数或模板中的“90/100 - 评语”，不截取小数、百分比或其他分母。
    score_format = r"[：:]\s*(\d{1,3})(?:[ \t]*/[ \t]*100)?[ \t]*(?=$|[-—–])"
    for attempt in range(3):
        response_text = extract_content(await llm.ainvoke(messages)).strip()
        scores = {}
        for label, key in dimensions.items():
            match = re.search(label + r"[ *\t]*" + score_format, response_text, re.MULTILINE)
            if match and 0 <= int(match.group(1)) <= 100:
                scores[key] = int(match.group(1))
        if len(scores) == 4:
            break
    else:
        raise RuntimeError("评审评分缺失或越界，三次尝试后仍无法判定")

    total_score = sum(scores.values())
    all_passed = all(score >= 60 for score in scores.values())
    pass_threshold = all_passed and total_score >= 240

    # 判断是否需要改进
    needs_revision = not pass_threshold

    evaluation = {
        "scores": scores,
        "total_score": total_score,
        "all_passed": all_passed,
        "feedback": response_text,
        "needs_revision": needs_revision,
        "revision_instructions": "请根据评审意见改进" if needs_revision else ""
    }

    state["evaluation_scores"] = evaluation
    state["feedback"] = response_text

    # 打印评估结果
    print("\n📊 评估结果:")
    for dimension, score in scores.items():
        status = "✅" if score >= 60 else "❌"
        print(f"  {status} {dimension}: {score}/100")
    print(f"\n  总分: {total_score}/400")
    print(f"  是否通过: {'✅ 是' if pass_threshold else '❌ 否'}")

    # 决策逻辑
    if pass_threshold:
        state["is_complete"] = True
        print("\n✅ 方案通过评审,准备生成最终报告")
    else:
        state["iteration_count"] = state.get("iteration_count", 0) + 1
        if state["iteration_count"] >= MAX_REVIEW_ITERATIONS:
            state["is_complete"] = False
            state["review_status"] = "pending"
            print("\n⚠️ 已达最大迭代次数，保留方案待人工复核")
        else:
            state["is_complete"] = False
            print(f"\n🔄 需要改进,启动第 {state['iteration_count']} 轮反馈循环")

    return state