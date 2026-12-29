"""
评估运行脚本 — 用新 eval 框架对比两个实验组的输出质量

用法:
    # 所有查询，workflow_full vs baseline_single_llm
    python -m eval.run_eval --exp-a workflow_full --exp-b baseline_single_llm --model glm-5.1 --judge glm --query-index 0
    
    python -m eval.run_eval --exp-a workflow_full --exp-b baseline_single_llm

    # 指定模型和单个查询
    python -m eval.run_eval --exp-a workflow_full --exp-b no_rag --model glm-5.1 --judge glm --query-index 0

    # 只跑前5个查询
    python -m eval.run_eval --exp-a workflow_full --exp-b plan_execute_full --limit 5
"""

import argparse
import json
import os
import re
import sys
import time
import uuid
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from experiments import RESULTS_DIR
from experiments.exp_config import TEST_QUERIES
from report_delivery import report_fingerprint, write_text_atomic

# 实验输出目录：与 experiments/runner.py 的写方共用同一个常量
EXPERIMENTS_DIR = Path(RESULTS_DIR).resolve()
EVAL_OUTPUT_DIR = Path(__file__).resolve().parent / "eval_output"


def create_comparison(exp_a, exp_b, query, query_index, *, allow_legacy=False):
    options = {}
    for side, method in (("A", exp_a), ("B", exp_b)):
        safe = re.sub(r'[\\/:*?"<>|]', '_', query[:20])
        directory = EXPERIMENTS_DIR / method / f"query_{query_index+1}_{safe}"
        meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
        if meta.get("query", query) != query:
            raise ValueError("报告的查询身份不符")
        content = load_case_content(method, query, query_index, allow_legacy=allow_legacy)
        if content is None:
            raise ValueError("报告未交付或内容无效")
        if meta.get("report_file"):
            path = directory / meta["report_file"]
        else:
            candidates = sorted(directory.glob(f"query_{query_index+1}_*.md"))
            path = candidates[0] if candidates else directory / "final_report.md"
        if report_fingerprint(path.read_bytes().decode("utf-8")) != report_fingerprint(content):
            raise ValueError("绑定过程中报告内容发生变化")
        options[side] = {"method": method, "run_id": meta.get("run_id", "legacy"),
                         "path": str(path.resolve()), "sha256": report_fingerprint(content)}
    return {"pair_id": uuid.uuid4().hex, "query_id": f"Q{query_index+1:03d}",
            "query": query, "options": options, "version": 1}


def load_comparison(pair):
    contents = []
    for side in ("A", "B"):
        source = pair["options"][side]
        content = Path(source["path"]).read_bytes().decode("utf-8")
        if not content.strip() or report_fingerprint(content) != source["sha256"]:
            raise ValueError(f"{side} 报告内容与比较清单不符")
        contents.append(content)
    return tuple(contents)


def load_case_content(exp_name: str, query: str, query_index: int, *, allow_legacy: bool = False) -> str | None:
    """加载某个实验组的最终报告（仅最终报告，不含分阶段中间产物）

    文件命名规则（按优先级）:
      1. query_{i}_{suffix}.md   (如 query_1_workflow.md / query_1_baseline.md)
      2. final_report.md         (fallback)
    """
    safe_query = re.sub(r'[\\/:*?"<>|]', '_', query[:20])
    run_dir = EXPERIMENTS_DIR / exp_name / f"query_{query_index + 1}_{safe_query}"

    if not run_dir.exists():
        print(f"  ⚠ 目录不存在: {run_dir}")
        return None

    meta_path = run_dir / "meta.json"
    if not meta_path.exists():
        print(f"  ⚠ 缺少运行状态记录: {run_dir}")
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(meta, dict) or meta.get("status") != "success":
        print(f"  ⚠ 本次运行未成功，跳过: {run_dir}")
        return None
    if not (meta.get("report_file") and meta.get("report_sha256")):
        if not allow_legacy:
            print(f"  ⚠ 历史报告缺少交付凭据，需显式允许导入: {run_dir}")
            return None
        print(f"  ⚠ 正在读取未校验内容指纹的历史报告: {run_dir}")

    # 优先找 query_*_*.md，找不到则 fallback 到 final_report.md
    query_files = sorted(run_dir.glob(f"query_{query_index + 1}_*.md"))
    if meta.get("report_file"):
        # 新运行只读交付记录指定的正文，避免旧 query_*.md 优先命中。
        report_path = (run_dir / meta["report_file"]).resolve()
        if not report_path.is_relative_to(run_dir.resolve()):
            return None
    elif query_files:
        report_path = query_files[0]
    else:
        report_path = run_dir / "final_report.md"

    if not report_path.exists():
        print(f"  ⚠ 未找到报告: {run_dir} (query_*.md 或 final_report.md)")
        return None

    try:
        content = report_path.read_bytes().decode("utf-8")
    except (OSError, UnicodeError):
        return None
    if not content.strip():
        return None
    expected_hash = meta.get("report_sha256")
    if expected_hash and expected_hash != report_fingerprint(content):
        print(f"  ⚠ 报告内容已变化: {report_path}")
        return None
    print(f"  📄 [{exp_name}] {report_path.name} ({len(content)} chars)")
    return content


def get_judge(model: str, judge_type: str):
    """根据类型创建 Judge 实例"""
    if judge_type == "deepseek":
        from eval.judges.deepseek_judge import DeepSeekJudge
        api_key = config.DEEPSEEK_API_KEY
        base_url = config.DEEPSEEK_API_BASE
        return DeepSeekJudge(model=model, api_key=api_key, base_url=base_url)
    elif judge_type == "glm":
        from eval.judges.glm_judge import GLMJudge
        api_key = config.GLM_API_KEY
        base_url = config.GLM_BASE_URL
        return GLMJudge(model=model, api_key=api_key, base_url=base_url)
    else:
        raise ValueError(f"不支持的 judge 类型: {judge_type}")


def run_pairwise_evaluation(
    exp_a: str,
    exp_b: str,
    judge_type: str = "deepseek",
    model: str = "deepseek-chat",
    query_indexes: list[int] | None = None,
    limit: int | None = None,
    allow_legacy: bool = False,
    problem_ids=None,
) -> list[dict]:
    """运行两个实验组的逐对评估"""

    judge = get_judge(model, judge_type)
    from eval.runners.pairwise_runner import PairwiseRunner
    runner = PairwiseRunner(judge)

    comparison_name = f"{exp_a}_VS_{exp_b}"
    batch_id = uuid.uuid4().hex[:12]
    output_dir = EVAL_OUTPUT_DIR / comparison_name / batch_id
    output_dir.mkdir(parents=True, exist_ok=True)

    if query_indexes is None:
        query_indexes = list(range(len(TEST_QUERIES)))
    if limit is not None:
        query_indexes = query_indexes[:limit]

    # 校验 query_index 越界
    max_idx = len(TEST_QUERIES) - 1
    for qi in query_indexes:
        if qi < 0 or qi > max_idx:
            raise ValueError(f"query-index {qi} 越界，有效范围: 0-{max_idx}")

    results = []
    total = len(query_indexes)

    for idx, qi in enumerate(query_indexes):
        query = TEST_QUERIES[qi]
        query_id = f"Q{qi + 1:03d}"

        print(f"\n[{idx + 1}/{total}] {query_id} | {query[:40]}...")

        try:
            pair = create_comparison(exp_a, exp_b, query, qi, allow_legacy=allow_legacy)
            content_a, content_b = load_comparison(pair)
            write_text_atomic(output_dir / f"{query_id}.comparison.json", json.dumps(pair, ensure_ascii=False, indent=2))
        except (OSError, ValueError) as error:
            write_text_atomic(output_dir / f"{query_id}.rejected.json", json.dumps({
                "query_id": query_id, "status": "excluded", "reason": str(error)}, ensure_ascii=False))
            print(f"跳过 {query_id}: {error}")
            continue

        start = time.time()
        try:
            result = runner.run(
                query_id=query_id,
                query=query,
                option_a_content=content_a,
                option_b_content=content_b,
                problem_ids=problem_ids,
            )
            elapsed = time.time() - start

            # result 已是扁平格式，直接追加元数据
            eval_record = {
                "query_id": query_id,
                "pair_id": pair["pair_id"],
                "comparison": pair,
                "batch_id": batch_id,
                "judge": {"model": model, "type": judge_type},
                "query": query,
                "exp_a": exp_a,
                "exp_b": exp_b,
                "scores": result.get("scores", {}),
                "evaluation_unit": result.get("evaluation_unit"),
                "report_coverage": result.get("report_coverage", {}),
                "problem_ids": problem_ids,
                "judge_records": result.get("judge_records", []),
                "model_preferences": result.get("model_preferences", {}),
                "policy_version": result.get("policy_version"),
                "rubric_version": result.get("rubric_version"),
                "veto_triggered": result.get("veto_triggered", False),
                "veto_reason": result.get("veto_reason", ""),
                "reasoning_chain": result.get("reasoning_chain", {}),
                "overall_preference": result.get("overall_preference", "N/A"),
                "reasoning": result.get("reasoning", {}),
                "hong_kong_specific_flags": result.get("hong_kong_specific_flags", []),
                "failure_mode_flags": result.get("failure_mode_flags", []),
                "low_confidence_flags": result.get("low_confidence_flags", []),
                "d8_note": result.get("d8_note"),
                "content_verification": result.get("content_verification", {}),
                "elapsed_seconds": round(elapsed, 1),
            }

            output_path = output_dir / f"{query_id}_OPTION_A_{exp_a}_VS_OPTION_B_{exp_b}.json"
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(eval_record, f, ensure_ascii=False, indent=2)

            results.append(eval_record)

            pref = result.get("overall_preference", "N/A")
            total_a = result.get("scores", {}).get("A", {}).get("total", "?")
            total_b = result.get("scores", {}).get("B", {}).get("total", "?")
            d8_note = result.get("d8_note")
            veto_tag = "🚫VETO" if result.get("veto_triggered") else ""
            print(f"  ✅ 偏好={pref} {veto_tag} | A总分={total_a} B总分={total_b} | {elapsed:.0f}s")
            if d8_note:
                print(f"     d8_note: {d8_note}")

        except Exception as e:
            write_text_atomic(output_dir / f"{query_id}.rejected.json", json.dumps({"query_id": query_id, "pair_id": pair["pair_id"], "status": "invalid", "reason": str(e), "judge_records": runner.judge_records}, ensure_ascii=False))
            elapsed = time.time() - start
            print(f"  ❌ 评估失败 ({elapsed:.0f}s): {e}")
            import traceback
            traceback.print_exc()

    print(f"\n{'═' * 50}")
    print(f"完成: {len(results)}/{total} 个查询评估成功")
    print(f"结果目录: {output_dir}")

    # 统计偏好分布
    if results:
        prefs = [r["overall_preference"] for r in results]
        veto_count = sum(1 for r in results if r.get("d8_note"))
        print(f"偏好分布: A={prefs.count('A')} B={prefs.count('B')} tie={prefs.count('tie')}")
        if veto_count:
            print(f"触发D5否决: {veto_count} 次")

    return results


def main():
    parser = argparse.ArgumentParser(description="评估两个实验组的输出质量")
    parser.add_argument("--exp-a", type=str, required=True, help="实验组 A 名称")
    parser.add_argument("--exp-b", type=str, required=True, help="实验组 B 名称")
    parser.add_argument("--judge", type=str, default="deepseek",
                        choices=["deepseek", "glm"], help="使用的 LLM")
    parser.add_argument("--model", type=str, default="deepseek-chat",
                        help="模型名称 (deepseek-chat / glm-4-flash)")
    parser.add_argument("--query-index", type=int, default=None,
                        help="只评估指定查询 (0-based)")
    parser.add_argument("--limit", type=int, default=None,
                        help="最多评估几个查询")
    parser.add_argument("--allow-legacy-reports", action="store_true",
                        help="显式导入旧版成功记录（无正文指纹，需人工核对）")
    parser.add_argument("--problems-file", help="新版报告量表的问题清单 JSON 数组；应对单一查询指定")
    args = parser.parse_args()
    problem_ids = None
    if args.problems_file:
        if args.query_index is None:
            parser.error("问题清单必须绑定 --query-index")
        problem_ids = json.loads(Path(args.problems_file).read_text(encoding="utf-8"))
        if not isinstance(problem_ids, list) or not all(isinstance(x, str) and x.strip() for x in problem_ids):
            parser.error("问题清单必须是非空字符串数组")

    if args.query_index is not None and args.limit is not None:
        parser.error("--query-index 和 --limit 不能同时使用")

    query_indexes = [args.query_index] if args.query_index is not None else None

    run_pairwise_evaluation(
        exp_a=args.exp_a,
        exp_b=args.exp_b,
        judge_type=args.judge,
        model=args.model,
        query_indexes=query_indexes,
        limit=args.limit,
        allow_legacy=args.allow_legacy_reports,
        problem_ids=problem_ids,
    )


if __name__ == "__main__":
    main()
