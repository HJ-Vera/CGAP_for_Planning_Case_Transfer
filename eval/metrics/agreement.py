"""Agreement metrics: Spearman, ICC, and direction agreement between LLM and human scores.

Input data format (Excel/CSV):
    case | group | dimension | human_score

The LLM scores are expected in a similar format or as a parallel DataFrame.
"""

import numpy as np
import pandas as pd
from scipy import stats


def compute_diffs(human_df, llm_df=None, human_score_col="human_score", llm_score_col="llm_score",
                  target_method="workflow", control_method="baseline"):
    keys = ["case", "group", "dimension"]
    if llm_df is None:
        llm_df = human_df[keys + [llm_score_col]].copy()
    for name, frame, score in (("human", human_df, human_score_col), ("llm", llm_df, llm_score_col)):
        if not set(keys + [score]).issubset(frame):
            raise ValueError(f"{name} 缺少身份或分数字段")
        if frame.duplicated(keys).any():
            raise ValueError(f"{name} 存在重复评分；请选择一个评分批次")
        if frame[keys].isna().any().any():
            raise ValueError(f"{name} 存在空身份")
        numeric = pd.to_numeric(frame[score], errors="coerce")
        if numeric.isna().any() or not numeric.between(1, 5).all() or frame[score].map(lambda x: isinstance(x, (bool, np.bool_))).any():
            raise ValueError(f"{name} 分数无效")
    for version in ("rubric_version", "batch_id"):
        if version in human_df or version in llm_df:
            if version not in human_df or version not in llm_df:
                raise ValueError(f"人工与模型记录必须明确同一 {version}")
            for frame in (human_df, llm_df):
                if frame[version].isna().any() or frame[version].astype(str).str.strip().eq("").any():
                    raise ValueError(f"{version} 不能为空")
                if version == "batch_id" and frame.groupby("case")[version].nunique().gt(1).any():
                    raise ValueError("同一比较的八维分数必须来自同一批次")
            a, b = set(human_df[version]), set(llm_df[version])
            if a != b or (version == "rubric_version" and len(a) != 1):
                raise ValueError(f"{version} 不一致，不能混算")
            keys.append(version)
    h = human_df[keys + [human_score_col]].rename(columns={human_score_col: "human_score"})
    l = llm_df[keys + [llm_score_col]].rename(columns={llm_score_col: "llm_score"})
    joined = h.merge(l, on=keys, how="outer", indicator=True, validate="one_to_one")
    rows, exclusions = [], []
    dimensions = {f"D{i}" for i in range(1, 9)}
    for case, frame in joined.groupby("case", sort=True):
        target = frame[frame["group"] == target_method].set_index("dimension")
        control = frame[frame["group"] == control_method].set_index("dimension")
        if (set(frame["group"]) != {target_method, control_method} or
            set(target.index) != dimensions or set(control.index) != dimensions or
            not (frame["_merge"] == "both").all()):
            exclusions.append({"case": case, "reason": "方法、维度或人机身份不完整"})
            continue
        for dim in sorted(dimensions):
            row = {"case": case, "dimension": dim,
                   "human_diff": float(target.loc[dim, "human_score"]) - float(control.loc[dim, "human_score"]),
                   "llm_diff": float(target.loc[dim, "llm_score"]) - float(control.loc[dim, "llm_score"])}
            if "query_id" in llm_df:
                queries = llm_df.loc[llm_df["case"] == case, "query_id"].unique()
                if len(queries) != 1:
                    raise ValueError("同一比较对应多个查询")
                row["query_id"] = queries[0]
            for version in keys[3:]:
                row[version] = target.loc[dim, version]
            rows.append(row)
    result = pd.DataFrame(rows, columns=["case", "dimension", "human_diff", "llm_diff"] + (["query_id"] if "query_id" in llm_df else []) + keys[3:])
    result.attrs["exclusions"] = exclusions
    return result


def compute_spearman(diff: pd.DataFrame) -> dict:
    """Compute Spearman rank correlation between LLM and human differences.

    Args:
        diff: DataFrame from compute_diffs() with llm_diff and human_diff columns.

    Returns:
        dict with keys: rho, p_value, significant
    """
    if len(diff) < 2 or diff["llm_diff"].nunique() < 2 or diff["human_diff"].nunique() < 2:
        return {"rho": float("nan"), "p_value": float("nan"), "significant": False}
    rho, p = stats.spearmanr(diff["llm_diff"], diff["human_diff"])
    return {"rho": float(rho), "p_value": float(p), "significant": bool(p < 0.05)}


def compute_agreement(diff: pd.DataFrame) -> dict:
    """Compute direction agreement rate between LLM and human score differences.

    The agreement rate measures what proportion of cases where LLM and human
    agree on which option scores higher.

    Args:
        diff: DataFrame from compute_diffs()

    Returns:
        dict with keys: agreement_rate, n_total
    """
    sign_llm = np.sign(diff["llm_diff"])
    sign_human = np.sign(diff["human_diff"])
    agreement = (sign_llm == sign_human).mean()
    return {"agreement_rate": float(agreement), "n_total": len(diff)}


def compute_icc(diff: pd.DataFrame) -> dict:
    """Compute Intraclass Correlation Coefficient (ICC(A,k)) between LLM and human differences.

    Args:
        diff: DataFrame from compute_diffs()

    Returns:
        dict with keys: icc, p_value, icc_type
    """
    # 平衡两评委 ANOVA 的绝对一致性、平均测量值公式。
    # 与 Pingouin reliability.py 中的 icc2k / ICC(A,k) 一致。
    # https://pingouin-stats.org/_modules/pingouin/reliability.html
    data = diff[["llm_diff", "human_diff"]].to_numpy(dtype=float)
    n, k = data.shape

    def undefined(reason):
        return {"icc": float("nan"), "p_value": float("nan"),
                "icc_type": "ICC(A,k)", "reason": reason}

    if n < 2 or not np.isfinite(data).all():
        return undefined("样本不足或含非有限值")
    if np.all(np.ptp(data, axis=0) == 0):
        return undefined("两列分差均无样本间变异")
    grand = data.mean()
    row, column = data.mean(axis=1), data.mean(axis=0)
    msr = k * np.sum((row - grand) ** 2) / (n - 1)
    msc = n * np.sum((column - grand) ** 2) / (k - 1)
    residual = data - row[:, None] - column[None, :] + grand
    mse = np.sum(residual ** 2) / ((n - 1) * (k - 1))
    denominator = msr + (msc - mse) / n
    # 评委均值相同（MSC=0）不代表没有样本间变异。保留可估计的负 ICC。
    if denominator <= 0:
        return undefined("ICC(A,k) 分母非正")
    icc = (msr - mse) / denominator
    f = msr / mse if mse > 0 else float("inf") if msr > 0 else float("nan")
    return {"icc": float(icc), "p_value": float(stats.f.sf(f, n - 1, (n - 1) * (k - 1))),
            "icc_type": "ICC(A,k)"}


def compute_per_dimension(diff: pd.DataFrame) -> pd.DataFrame:
    """Compute per-dimension Spearman rho and direction agreement.

    Args:
        diff: DataFrame from compute_diffs()

    Returns:
        DataFrame with columns [dimension, spearman_rho, spearman_p, agreement_rate]
    """
    results = []
    for dim in sorted(diff["dimension"].unique()):
        sub = diff[diff["dimension"] == dim]
        if len(sub) < 3:
            continue
        correlation = compute_spearman(sub)
        rho, p = correlation["rho"], correlation["p_value"]
        sign_llm = np.sign(sub["llm_diff"])
        sign_human = np.sign(sub["human_diff"])
        agree = (sign_llm == sign_human).mean()
        results.append({
            "dimension": dim,
            "spearman_rho": rho,
            "spearman_p": p,
            "agreement_rate": agree,
        })
    return pd.DataFrame(results)
