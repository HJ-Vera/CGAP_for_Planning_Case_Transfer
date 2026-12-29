"""多案例报告 v2：问题内案例等权，问题之间等权。"""

from collections import defaultdict

VERSION = "report-problem-equal-v2"


def aggregate_cases(rows, problem_ids):
    if not problem_ids or len(set(problem_ids)) != len(problem_ids):
        raise ValueError("必须提供唯一且非空的问题清单")
    groups = defaultdict(list)
    seen = set()
    for row in rows:
        key = (row.get("problem_id"), row.get("case_id"))
        if key in seen or not key[1] or key[0] not in problem_ids:
            raise ValueError("案例编号重复或问题不在清单内")
        seen.add(key)
        if not isinstance(row.get("evidence"), str) or not row["evidence"].strip():
            raise ValueError("案例缺少证据")
        scores = row.get("scores", {})
        if set(scores) != {"D1", "D2", "D3", "D4"} or any(
                type(v) is not int or not 1 <= v <= 5 for v in scores.values()):
            raise ValueError("案例四维评分无效")
        groups[key[0]].append(scores)
    missing = [p for p in problem_ids if p not in groups]
    scores = None if missing else {d: sum(
        sum(row[d] for row in groups[p]) / len(groups[p]) for p in problem_ids) / len(problem_ids)
        for d in ("D1", "D2", "D3", "D4")}
    return {"version": VERSION, "scores": scores,
            "coverage": (len(problem_ids) - len(missing)) / len(problem_ids),
            "missing_problems": missing, "case_count": len(rows)}
