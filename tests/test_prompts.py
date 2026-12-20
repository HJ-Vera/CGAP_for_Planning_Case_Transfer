"""prompt 加载：缺变量必须报错；所有调用点都必须把模板变量传齐。"""

import ast
import os
from string import Template

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCAN_DIRS = ("agents", "plan_execute", "tools", "services", "eval", "experiments")
SCAN_FILES = ("main.py", "main_pe.py", "server.py", "workflow.py")


def test_load_prompt_raises_on_missing_variable():
    from prompts import load_prompt

    with pytest.raises(KeyError):
        load_prompt("agents/scenario_agent", "02_area_matching_prompt", user_query="q")


def test_load_prompt_fills_every_variable_when_all_are_supplied():
    from prompts import load_prompt

    out = load_prompt(
        "agents/scenario_agent", "02_area_matching_prompt",
        user_query="q", area_name="a", table_summary="s", all_areas="x, y",
    )
    assert "$" not in out


def _template_identifiers(agent: str, name: str):
    path = os.path.join(REPO, "prompts", agent, f"{name}.txt")
    with open(path, encoding="utf-8-sig") as f:
        return set(Template(f.read()).get_identifiers())


def _iter_calls():
    for root, dirs, files in os.walk(REPO):
        dirs[:] = [d for d in dirs if d not in (".git", "__pycache__", "venv", ".venv", "tests", "output", "models", "web", "skill", "example_output", "data", "images")]
        for fn in files:
            if not fn.endswith(".py"):
                continue
            path = os.path.join(root, fn)
            with open(path, encoding="utf-8") as f:
                try:
                    tree = ast.parse(f.read())
                except SyntaxError:
                    continue
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    func = node.func
                    name = getattr(func, "id", None) or getattr(func, "attr", None)
                    if name == "load_prompt":
                        yield path, node


def test_every_load_prompt_call_supplies_all_template_variables():
    gaps = []
    for path, call in _iter_calls():
        if len(call.args) < 2 or not all(isinstance(a, ast.Constant) for a in call.args[:2]):
            gaps.append((path, call.lineno, "agent/name 不是字面量，无法静态检查"))
            continue
        agent, name = call.args[0].value, call.args[1].value
        supplied = {kw.arg for kw in call.keywords if kw.arg}
        missing = _template_identifiers(agent, name) - supplied
        if missing:
            gaps.append((path, call.lineno, f"{agent}/{name} 缺 {sorted(missing)}"))
    assert not gaps, "\n".join(f"{p}:{ln} {msg}" for p, ln, msg in gaps)
