"""
完整评估管线：
  1. 加载人类打分 Excel  →  case | group | dimension | human_score
  2. 加载 LLM eval_output JSON → 提取每组的 D1-D8 分数
  3. 合并 → 计算 diff  →  Spearman / ICC / 方向一致率 / Bootstrap CI
  4. 输出结果 + 图表

用法：
    # 单次运行
    python -m eval.metrics.pipeline \
        --human "data/human_scores.xlsx" \
        --eval-dir "eval/eval_output/workflow_full_VS_baseline_single_llm"

    # 代码调用
    from eval.metrics.pipeline import MetricsPipeline
    pipe = MetricsPipeline()
    pipe.load_human("data/human_scores.xlsx")
    pipe.load_llm("eval/eval_output/workflow_full_VS_baseline_single_llm")
    pipe.run()
    pipe.report()
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from .agreement import compute_diffs, compute_spearman, compute_agreement, compute_icc, compute_per_dimension
from .bootstrap import bootstrap_spearman, bootstrap_agreement, bootstrap_icc
from .correlation import dimension_correlation_table, plot_scatter, plot_radar_comparison


class MetricsPipeline:
    """端到端评估指标管线"""

    def __init__(self, output_dir: str | None = None, *, target_method="workflow", control_method="baseline", n_boot=1000, seed=42):
        self.target_method, self.control_method = target_method, control_method
        self.n_boot, self.seed = n_boot, seed
        self.exclusions = []
        self.human_df: pd.DataFrame | None = None
        self.llm_df: pd.DataFrame | None = None
        self.diff: pd.DataFrame | None = None
        self.results: dict = {}
        self.output_dir = Path(output_dir) if output_dir else None

    # ── 数据加载 ──────────────────────────────────────────────

    def load_human(self, excel_path: str) -> pd.DataFrame:
        """加载人类打分 Excel，格式: case | group | dimension | human_score"""
        self.human_df = pd.read_excel(excel_path)
        if "pair_id" in self.human_df:
            self.human_df["case"] = self.human_df["pair_id"]
        if "method" in self.human_df:
            self.human_df["group"] = self.human_df["method"]

        required = {"case", "group", "dimension", "human_score"}
        missing = required - set(self.human_df.columns)
        if missing:
            raise ValueError(f"Excel 缺少列: {missing}")

        print(f"✅ 加载人类数据: {len(self.human_df)} 行, "
              f"{self.human_df['case'].nunique()} 个 case, "
              f"{self.human_df['dimension'].nunique()} 个维度")
        return self.human_df

    def load_llm(self, eval_dir, *, legacy_methods=None):
        eval_path = Path(eval_dir)
        if not eval_path.exists():
            raise FileNotFoundError(eval_dir)
        rows = []
        dim_keys = ["D1_precision", "D2_scenario", "D3_source", "D4_timeliness",
                    "D5_regulatory", "D6_local", "D7_transfer", "D8_inspiration"]
        for file in sorted(eval_path.rglob("*.json")):
            try:
                data = json.loads(file.read_text(encoding="utf-8-sig"))
                if not isinstance(data, dict):
                    raise ValueError("记录不是对象")
                flagged = (data.get("content_verification") or {}).get("swap_flagged")
                if flagged or file.name.endswith(".rejected.json") or data.get("status") in (
                        "excluded", "invalid", "pending_review"):
                    self.exclusions.append({
                        "file": str(file), "query_id": data.get("query_id"),
                        "pair_id": data.get("pair_id"), "batch_id": data.get("batch_id", file.parent.name),
                        "reason": "A/B 证据疑似混淆，待复核" if flagged else data.get("reason", "未通过评估"),
                    })
                    continue
                if "scores" not in data:
                    continue
                options = data.get("comparison", {}).get("options", {})
                if options:
                    methods = [options[side]["method"] for side in ("A", "B")]
                elif legacy_methods:
                    methods = legacy_methods
                else:
                    raise ValueError("缺少两侧方法身份，旧记录需提供 legacy_methods")
                case = data.get("pair_id") or data["query_id"]
                if len(set(methods)) != 2:
                    raise ValueError("两侧必须是不同方法")
                pending = []
                for method, side in zip(methods, ("A", "B")):
                    scores = data["scores"][side]
                    for i, key in enumerate(dim_keys, 1):
                        score = scores[key]
                        if type(score) not in (int, float) or not np.isfinite(score) or not 1 <= score <= 5:
                            raise ValueError(f"{side}.{key} 分数无效")
                        pending.append({"case": case, "query_id": data["query_id"], "group": method,
                            "dimension": f"D{i}", "llm_score": score,
                            "rubric_version": str(data.get("evaluation_unit", "legacy")) + ":" + str(data.get("rubric_version", "legacy")),
                            "batch_id": data.get("batch_id", "legacy")})
                rows.extend(pending)
            except (OSError, ValueError, KeyError, TypeError) as error:
                self.exclusions.append({"file": str(file), "reason": str(error)})
        self.llm_df = pd.DataFrame(rows, columns=["case", "query_id", "group", "dimension", "llm_score", "rubric_version", "batch_id"])
        return self.llm_df

    # ── 合并 & 计算 diff ─────────────────────────────────────

    def merge_and_compute_diff(self) -> pd.DataFrame:
        """合并人类和 LLM 数据，计算 workflow - baseline 的逐对差异"""
        if self.human_df is None or self.llm_df is None:
            raise ValueError("请先调用 load_human() 和 load_llm()")

        self.diff = compute_diffs(self.human_df, self.llm_df,
            target_method=self.target_method, control_method=self.control_method)
        self.exclusions.extend(self.diff.attrs.get("exclusions", []))
        return self.diff

    # ── 运行全流程 ──────────────────────────────────────────

    def run(self) -> dict:
        """运行完整评估管线"""
        if self.llm_df is not None and self.llm_df.empty:
            self.diff = pd.DataFrame()
        else:
            self.merge_and_compute_diff()
        diff = self.diff
        if diff.empty:
            self.results = {"error": "没有可配对的完整评分", "included": [],
                            "exclusions": self.exclusions, "n_comparisons": 0, "n_differences": 0}
            return self.results

        print("\n" + "=" * 60)
        print("📊 评估指标计算")
        print("=" * 60)

        # 1. Spearman
        spr = compute_spearman(diff)
        print(f"\nSpearman rho = {spr['rho']:.4f} (p = {spr['p_value']:.4f}) {'✅' if spr['significant'] else '❌'}")

        # 2. 方向一致率
        agr = compute_agreement(diff)
        print(f"方向一致率 = {agr['agreement_rate']:.2%} ({agr['n_total']} 样本)")

        # 3. ICC
        icc = compute_icc(diff)
        print(f"ICC(A,k) = {icc['icc']:.4f} (p = {icc['p_value']:.4f})")

        # 4. 按维度
        per_dim = compute_per_dimension(diff)
        print(f"\n--- 按维度 ---")
        for _, row in per_dim.iterrows():
            print(f"  {row['dimension']}: rho={row['spearman_rho']:.3f} (p={row['spearman_p']:.4f}), 一致率={row['agreement_rate']:.2%}")

        # 5. Bootstrap CI
        bs_spr = bootstrap_spearman(diff, self.n_boot, self.seed)
        print(f"\nSpearman Bootstrap: {bs_spr['mean']:.3f} [95% CI: {bs_spr['ci_lower']:.3f}, {bs_spr['ci_upper']:.3f}]")

        bs_agr = bootstrap_agreement(diff, self.n_boot, self.seed)
        print(f"Agreement Bootstrap: {bs_agr['mean']:.2%} [95% CI: {bs_agr['ci_lower']:.2%}, {bs_agr['ci_upper']:.2%}]")

        bs_icc = bootstrap_icc(diff, self.n_boot, self.seed)
        print(f"ICC Bootstrap: {bs_icc['mean']:.3f} [95% CI: {bs_icc['ci_lower']:.3f}, {bs_icc['ci_upper']:.3f}]")

        self.results = {
            "included": diff.to_dict("records"),
            "exclusions": self.exclusions,
            "n_comparisons": int(diff["case"].nunique()),
            "n_differences": len(diff),
            "direction": f"{self.target_method} - {self.control_method}",
            "ties": "双方平局计为一致",
            "n_boot": self.n_boot, "seed": self.seed,
            "spearman": spr,
            "agreement": agr,
            "icc": icc,
            "per_dimension": per_dim.to_dict("records"),
            "bootstrap_spearman": bs_spr,
            "bootstrap_agreement": bs_agr,
            "bootstrap_icc": bs_icc,
        }

        # 生成图表
        if self.output_dir:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            self._save_plots(diff)

        return self.results

    def _save_plots(self, diff: pd.DataFrame):
        """保存可视化图表"""
        try:
            scatter_path = self.output_dir / "scatter_llm_vs_human.png"
            plot_scatter(diff, str(scatter_path))
            print(f"\n📊 散点图: {scatter_path}")
        except Exception as e:
            print(f"  ⚠ 散点图失败: {e}")

    def report(self) -> str:
        """生成文本报告"""
        if not self.results:
            return "请先调用 run()"

        r = self.results
        if "error" in r:
            return r["error"]
        lines = [
            "=" * 50,
            "评估指标报告",
            "=" * 50,
            f"Spearman rho: {r['spearman']['rho']:.4f} (p={r['spearman']['p_value']:.4f}) {'✅显著' if r['spearman']['significant'] else '❌不显著'}",
            f"方向一致率:  {r['agreement']['agreement_rate']:.2%} (n={r['agreement']['n_total']})",
            f"ICC(A,k):     {r['icc']['icc']:.4f} (p={r['icc']['p_value']:.4f})",
            "",
            "Bootstrap 95% CI:",
            f"  Spearman:   {r['bootstrap_spearman']['mean']:.3f} [{r['bootstrap_spearman']['ci_lower']:.3f}, {r['bootstrap_spearman']['ci_upper']:.3f}]",
            f"  Agreement:  {r['bootstrap_agreement']['mean']:.2%} [{r['bootstrap_agreement']['ci_lower']:.2%}, {r['bootstrap_agreement']['ci_upper']:.2%}]",
            f"  ICC:        {r['bootstrap_icc']['mean']:.3f} [{r['bootstrap_icc']['ci_lower']:.3f}, {r['bootstrap_icc']['ci_upper']:.3f}]",
            "",
            "按维度:",
        ]
        for dim_row in r["per_dimension"]:
            lines.append(
                f"  {dim_row['dimension']}: rho={dim_row['spearman_rho']:.3f} "
                f"(p={dim_row['spearman_p']:.4f}), 一致率={dim_row['agreement_rate']:.2%}"
            )
        return "\n".join(lines)

    def save_results(self, path: str | None = None):
        """保存结果 JSON"""
        p = path or (self.output_dir / "metrics_results.json" if self.output_dir else "metrics_results.json")
        Path(p).parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(self.results, f, ensure_ascii=False, indent=2, default=str)
        print(f"💾 结果已保存: {p}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="运行完整评估管线")
    parser.add_argument("--human", type=str, required=True, help="人类打分 Excel 路径")
    parser.add_argument("--eval-dir", type=str, required=True, help="LLM 评估结果目录")
    parser.add_argument("--output-dir", type=str, default="eval/eval_output/metrics", help="输出目录")
    parser.add_argument("--target-method", default="workflow", help="分差中的目标方法名")
    parser.add_argument("--control-method", default="baseline", help="分差中的对照方法名")
    parser.add_argument("--n-boot", type=int, default=1000, help="重采样次数，记录于结果")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow-legacy", action="store_true", help="明确按 A=目标、B=对照导入无方法身份的旧数据")
    args = parser.parse_args()

    pipe = MetricsPipeline(output_dir=args.output_dir, target_method=args.target_method,
                           control_method=args.control_method, n_boot=args.n_boot, seed=args.seed)
    pipe.load_human(args.human)
    pipe.load_llm(args.eval_dir, legacy_methods=(args.target_method, args.control_method) if args.allow_legacy else None)
    pipe.run()
    print("\n" + pipe.report())
    pipe.save_results()
