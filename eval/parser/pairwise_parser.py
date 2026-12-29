"""Parser for pairwise (A vs B) evaluation output."""

from typing import Any
from .base_parser import BaseParser


class PairwiseParser(BaseParser):
    """Parses the JSON output from a pairwise skill evaluation into structured data."""

    SCORE_DIMENSIONS = ["D1_precision", "D2_scenario", "D3_source", "D4_timeliness", "D5_regulatory", "D6_local", "D7_transfer", "D8_inspiration"]

    def parse(self, raw_output: str, dimensions=None) -> dict:
        """Parse raw LLM output into a structured pairwise evaluation result.

        Returns a dict with:
            - query_id: str
            - scores: dict with A and B sub-dicts of dimension scores + total
            - reasoning_chain: dict with A and B sub-dicts of per-dimension reasoning
            - overall_preference: "A" | "B" | "tie"
            - reasoning: dict with decisive_factor, strengths/weaknesses
            - flags: hong_kong_specific_flags, failure_mode_flags, low_confidence_flags
            - d8_note: str or None
            - errors: list of validation error messages
        """
        data = self.extract_json(raw_output)
        if not isinstance(data, dict):
            raise ValueError("评分必须是 JSON 对象")
        dimensions = dimensions or self.SCORE_DIMENSIONS
        errors = []

        required_fields = ["query_id", "scores", "reasoning_chain", "overall_preference"]
        for field in required_fields:
            if field not in data:
                errors.append(f"Missing required field: {field}")

        scores = data.get("scores", {})
        if not isinstance(scores, dict):
            raise ValueError("scores 必须是对象")
        for option in ["A", "B"]:
            values = scores.get(option)
            if not isinstance(values, dict):
                errors.append(f"Missing scores: {option}")
                continue
            errors.extend(f"{option}: {e}" for e in self.validate_score_range(values, dimensions))
            unexpected = set(values) - set(dimensions) - {"total"}
            if unexpected:
                errors.append(f"Unexpected dimensions: {sorted(unexpected)}")
            if not errors and "total" in values and values["total"] != sum(values[k] for k in dimensions):
                errors.append(f"{option}: total 不等于分项之和")

        overall = data.get("overall_preference", "")
        if overall not in ("A", "B", "tie"):
            errors.append(f"Invalid overall_preference: {overall}")

        return {
            "query_id": data.get("query_id", ""),
            "scores": scores,
            "reasoning_chain": data.get("reasoning_chain", {}),
            "overall_preference": overall,
            "reasoning": data.get("reasoning", {}),
            "hong_kong_specific_flags": data.get("hong_kong_specific_flags", []),
            "failure_mode_flags": data.get("failure_mode_flags", []),
            "low_confidence_flags": data.get("low_confidence_flags", []),
            "d8_note": data.get("d8_note"),
            "errors": errors,
            "case_scores": data.get("case_scores", {}),
        }

    def extract_scores_for_skill(self, parsed: dict, dim_keys: list[str]) -> dict:
        """Extract only the scores relevant to a specific skill from a parsed result.

        Args:
            parsed: The full parsed result from parse()
            dim_keys: List of dimension score keys (e.g. ["D1_precision", "D2_scenario"])

        Returns dict with A and B sub-dicts containing only the requested dimensions.
        """
        result = {"A": {}, "B": {}}
        scores = parsed.get("scores", {})
        for option in ["A", "B"]:
            if option in scores:
                for key in dim_keys:
                    if key in scores[option]:
                        result[option][key] = scores[option][key]
        return result
