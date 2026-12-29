"""以完整比较重采样；重复查询按查询分组抽样。"""
import numpy as np
from .agreement import compute_agreement, compute_icc, compute_spearman


def _bootstrap(diff, statistic, n_boot, seed):
    if n_boot <= 0 or diff.empty:
        raise ValueError("需要正数重采样次数和非空样本")
    rng = np.random.default_rng(seed)
    unit = "query_id" if "query_id" in diff else "case" if "case" in diff else None
    groups = [g for _, g in diff.groupby(unit, sort=True)] if unit else [diff.iloc[[i]] for i in range(len(diff))]
    values = []
    import pandas as pd
    for _ in range(n_boot):
        sample = pd.concat([groups[i] for i in rng.integers(0, len(groups), len(groups))], ignore_index=True)
        value = statistic(sample)
        if np.isfinite(value):
            values.append(value)
    return {"mean": float(np.mean(values)) if values else float("nan"),
            "ci_lower": float(np.percentile(values, 2.5)) if values else float("nan"),
            "ci_upper": float(np.percentile(values, 97.5)) if values else float("nan"),
            "n_boot": n_boot, "n_effective": len(values), "seed": seed,
            "resampling_unit": unit or "row"}


def bootstrap_spearman(diff, n_boot=1000, seed=42):
    return _bootstrap(diff, lambda s: compute_spearman(s)["rho"], n_boot, seed)


def bootstrap_agreement(diff, n_boot=1000, seed=42):
    return _bootstrap(diff, lambda s: compute_agreement(s)["agreement_rate"], n_boot, seed)


def bootstrap_icc(diff, n_boot=1000, seed=42):
    return _bootstrap(diff, lambda s: compute_icc(s)["icc"], n_boot, seed)
