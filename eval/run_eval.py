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


def _check_run(meta, expected):
    if not isinstance(meta, dict) or meta.get("status") != "success":
        raise ValueError("运行未成功交付")
    for key, value in expected.items():
        if not value or meta.get(key) != value:
            raise ValueError(f"报告身份或内容不符：{key}")


def _delivery(method, query, index, allow_legacy):
    safe = re.sub(r'[\\/:*?"<>|]', '_', query[:20])
    directory = (EXPERIMENTS_DIR / method / f"query_{index+1}_{safe}").resolve()
    meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
    _check_run(meta, {})
    identity = dict(exp_name=method, query=query, query_id=f"Q{index+1:03d}")
    if meta.get("run_id") or meta.get("report_sha256"):
        run_id = meta.get("run_id")
        if not isinstance(run_id, str) or not re.fullmatch(r"[a-zA-Z0-9_-]+", run_id):
            raise ValueError("运行编号无效")
        expected = dict(identity, run_id=run_id, report_sha256=meta.get("report_sha256"))
        _check_run(meta, expected)
        path = (directory / "runs" / run_id / "final_report.md").resolve()
        if not path.is_relative_to(directory) or (directory / meta.get("report_file", "")).resolve() != path:
            raise ValueError("正文位置与运行编号不符")
        record = json.loads(path.with_name("meta.json").read_text(encoding="utf-8"))
        _check_run(record, dict(expected, report_file=path.name))
    else:
        if not allow_legacy:
            raise ValueError("历史报告需显式允许导入")
        _check_run(meta, {k: v for k, v in identity.items() if k in meta})
        run_id = "legacy"
        candidates = sorted(directory.glob(f"query_{index+1}_*.md"))
        path = candidates[0] if candidates else directory / "final_report.md"
    content = path.read_bytes().decode("utf-8")
    digest = report_fingerprint(content)
    if not content.strip() or meta.get("report_sha256", digest) != digest:
        raise ValueError("报告内容已变化或为空")
    return content, dict(method=method, run_id=run_id, path=str(path), sha256=digest)


def create_comparison(exp_a, exp_b, query, query_index, *, allow_legacy=False):
    options = {}
    for side, method in (("A", exp_a), ("B", exp_b)):
        _, options[side] = _delivery(method, query, query_index, allow_legacy)
    identities = sorted((item["method"], item["run_id"], item["sha256"]) for item in options.values())
    pair_id = report_fingerprint(json.dumps([query, identities], ensure_ascii=False))[:32]
    return {"pair_id": pair_id, "query_id": f"Q{query_index+1:03d}",
            "query": query, "options": options, "version": 1}


def load_comparison(pair, *, allow_legacy=False):
    contents = []
    for side in ("A", "B"):
        source = pair["options"][side]
        path = Path(source["path"]).resolve()
        if source["run_id"] == "legacy":
            if not allow_legacy or path.suffix != ".md":
                raise ValueError("旧报告需显式允许导入")
        else:
            if path.name != "final_report.md" or path.parent.name != source["run_id"]:
                raise ValueError("清单的正文位置与运行编号不符")
            record = json.loads(path.with_name("meta.json").read_text(encoding="utf-8"))
            _check_run(record, dict(query=pair["query"], query_id=pair["query_id"],
                       exp_name=source["method"], run_id=source["run_id"],
                       report_file=path.name, report_sha256=source["sha256"]))
        content = path.read_bytes().decode("utf-8")
        if not content.strip() or report_fingerprint(content) != source["sha256"]:
            raise ValueError(f"{side} 报告内容与比较清单不符")
        contents.append(content)
    return tuple(contents)


def load_case_content(exp_name: str, query: str, query_index: int, *, allow_legacy: bool = False) -> str | None:
    """只读已交付的本次正文。比较入口另行记录具体排除原因。"""
    try:
        return _delivery(exp_name, query, query_index, allow_legacy)[0]
    except (OSError, ValueError, TypeError) as error:
        print(f"跳过 {exp_name}：{error}")
        return None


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
    comparison_file=None,
) -> list[dict]:
    """运行两个实验组的逐对评估"""

    replay = None
    if comparison_file:
        if query_indexes is not None or limit is not None:
            raise ValueError("按清单重评时不能同时指定查询序号或数量")
        replay = json.loads(Path(comparison_file).read_text(encoding="utf-8"))
        exp_a, exp_b = (replay["options"][s]["method"] for s in ("A", "B"))
        if not re.fullmatch(r"Q[0-9]+", replay["query_id"]) or not replay.get("pair_id"):
            raise ValueError("清单缺少有效的查询或比较编号")
        if not all(re.fullmatch(r"[\w-]+", method) for method in (exp_a, exp_b)):
            raise ValueError("清单中的方法名称无效")
    judge = get_judge(model, judge_type)
    from eval.runners.pairwise_runner import PairwiseRunner
    runner = PairwiseRunner(judge)

    comparison_name = f"{exp_a}_VS_{exp_b}"
    batch_id = uuid.uuid4().hex[:12]
    output_dir = EVAL_OUTPUT_DIR / comparison_name / batch_id
    output_dir.mkdir(parents=True, exist_ok=True)

    if replay:
        queries = [(None, replay["query_id"], replay["query"])]
    else:
        indexes = list(range(len(TEST_QUERIES))) if query_indexes is None else query_indexes
        if limit is not None:
            indexes = indexes[:limit]
        if any(i < 0 or i >= len(TEST_QUERIES) for i in indexes):
            raise ValueError("query-index 越界")
        queries = [(i, f"Q{i+1:03d}", TEST_QUERIES[i]) for i in indexes]

    results = []
    total = len(queries)
    for idx, (qi, query_id, query) in enumerate(queries):
        print(f"\n[{idx + 1}/{total}] {query_id} | {query[:40]}...")

        try:
            pair = replay or create_comparison(exp_a, exp_b, query, qi, allow_legacy=allow_legacy)
            content_a, content_b = load_comparison(pair, allow_legacy=allow_legacy)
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
            rejection = {
                "query_id": query_id, "pair_id": pair["pair_id"], "batch_id": batch_id,
                "status": "invalid", "reason": str(e), "judge_records": runner.judge_records,
                "problem_ids": problem_ids, "report_coverage": runner.report_coverage,
            }
            write_text_atomic(output_dir / f"{query_id}.rejected.json",
                              json.dumps(rejection, ensure_ascii=False, indent=2))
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
        veto_count = sum(1 for r in results if r.get("veto_triggered"))
        print(f"偏好分布: A={prefs.count('A')} B={prefs.count('B')} tie={prefs.count('tie')}")
        if veto_count:
            print(f"触发D5否决: {veto_count} 次")

    return results


def recompute_policy(score_file, *, allow_legacy=False):
    """回放已保存的原始评分，重新校验后单独保存规则判定，不重复计入统计。"""
    from eval.runners.pairwise_runner import PairwiseRunner

    path = Path(score_file)
    raw = path.read_text(encoding="utf-8")
    record = json.loads(raw)
    pair = record["comparison"]
    if (record["pair_id"] != pair["pair_id"] or record["query_id"] != pair["query_id"]
            or record.get("content_verification", {}).get("swap_flagged")):
        raise ValueError("比较身份或证据不符，不能重判")
    reports = load_comparison(pair, allow_legacy=allow_legacy)
    valid = [item for item in record["judge_records"] if not item["errors"]]
    if [item["skill"] for item in valid] != ["objective", "subjective"]:
        raise ValueError("缺少完整的两组有效评分")

    class SavedJudge:
        def evaluate(self, prompt, response_schema=None):
            if not valid or report_fingerprint(prompt) != valid[0]["prompt_sha256"]:
                raise ValueError("评分输入或量表已改变，请从比较清单重新评估")
            return valid.pop(0)["raw_output"]

    result = PairwiseRunner(SavedJudge(), verbose=False).run(
        pair["query_id"], pair["query"], *reports, problem_ids=record.get("problem_ids"))
    if result["scores"] != record["scores"] or result["rubric_version"] != record["rubric_version"]:
        raise ValueError("量表或原始分数不一致，不能重判")
    decision = {
        "pair_id": pair["pair_id"], "batch_id": record["batch_id"],
        "source_file": path.name, "source_sha256": report_fingerprint(raw),
        "previous_policy": record["policy_version"], "previous_preference": record["overall_preference"],
        **{key: result[key] for key in ("overall_preference", "policy_version", "veto_triggered",
                                        "veto_reason", "d8_note", "reasoning")},
    }
    output = path.with_name(f"decision-{uuid.uuid4().hex[:12]}.json")
    write_text_atomic(output, json.dumps(decision, ensure_ascii=False, indent=2))
    return output


def main():
    parser = argparse.ArgumentParser(description="评估两个实验组的输出质量")
    parser.add_argument("--exp-a", type=str, help="实验组 A 名称")
    parser.add_argument("--exp-b", type=str, help="实验组 B 名称")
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
    parser.add_argument("--comparison-file", help="按已保存的比较清单重评原报告")
    parser.add_argument("--recompute-policy", help="仅用原始评分重判偏好，不调用模型")
    args = parser.parse_args()
    if args.recompute_policy:
        if (args.comparison_file or args.exp_a or args.exp_b or args.problems_file
                or args.query_index is not None or args.limit is not None):
            parser.error("重判仅使用原评分记录，不能替换输入")
        print(recompute_policy(args.recompute_policy, allow_legacy=args.allow_legacy_reports))
        return
    if args.comparison_file:
        if args.exp_a or args.exp_b or args.query_index is not None or args.limit is not None:
            parser.error("清单已固定报告和方法，不可另外指定实验组、序号或数量")
    elif not (args.exp_a and args.exp_b):
        parser.error("请提供 --exp-a 和 --exp-b 或 --comparison-file")
    problem_ids = None
    if args.problems_file:
        if args.query_index is None and not args.comparison_file:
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
        comparison_file=args.comparison_file,
    )


if __name__ == "__main__":
    main()
