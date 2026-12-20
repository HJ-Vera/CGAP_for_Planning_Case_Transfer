"""AgentState：local_context 的 schema 由 state.py 独占，两套编排写同一组 key。"""

import os
import re
from typing import get_type_hints

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PROBLEM_KEY_LITERAL = re.compile(r"""["']problem_(\{|\d)["']""")


def _pipeline_sources():
    files = [os.path.join(REPO, f) for f in ("workflow.py", "main.py", "server.py")]
    for sub in ("agents", "plan_execute"):
        files += [os.path.join(REPO, sub, f) for f in os.listdir(os.path.join(REPO, sub)) if f.endswith(".py")]
    for path in files:
        with open(path, encoding="utf-8") as f:
            yield os.path.relpath(path, REPO), f.read()


def test_local_context_declares_the_keys_both_modes_write():
    from state import AgentState, LocalContext

    hints = get_type_hints(LocalContext)
    assert get_type_hints(AgentState)["local_context"] is LocalContext
    for key in ("matched_area", "matched_areas", "local_data", "data_analysis"):
        assert key in hints, key
    assert "analysis_text" not in hints


def test_problem_keys_are_built_only_in_state_module():
    from state import case_result_key

    assert case_result_key(1) == "problem_1"
    assert case_result_key(3) == "problem_3"
    for path, src in _pipeline_sources():
        assert not _PROBLEM_KEY_LITERAL.search(src), f"{path} 自己拼了 problem_N，应改用 state.case_result_key"
