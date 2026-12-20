"""
Prompt 模板加载与注入工具

使用 string.Template 语法，prompt 文件中用 $variable 占位，
JSON 中的 { } 大括号无需转义。
"""

import os
from pathlib import Path
from string import Template
from typing import Any, Dict


_PROMPT_ROOT = Path(__file__).parent


def load_prompt(agent: str, name: str, **kwargs: Any) -> str:
    """
    加载 prompt 模板并填充变量。

    参数:
        agent: agent 子目录名, 如 "agents/scenario_agent", "plan_execute/sub_agents"
        name:  prompt 文件名 (不含 .txt 后缀), 如 "01_table_understanding_prompt"
        **kwargs: 模板变量

    返回:
        填充后的 prompt 字符串
    """
    filepath = _PROMPT_ROOT / agent / f"{name}.txt"
    if not filepath.exists():
        raise FileNotFoundError(f"Prompt file not found: {filepath}")

    template_text = filepath.read_text(encoding="utf-8").lstrip("\ufeff")

    # 处理 chr(10) 等特殊替换 - 如果原始代码用了 chr(10).join()
    # 这些在传入 kwargs 时就已经是拼接好的字符串，所以直接用 Template

    # 缺变量直接抛 KeyError，不再 safe_substitute 兜底：
    # 兜底会把 "$var" 原样发给模型，只有一行控制台警告，极难发现。
    return Template(template_text).substitute(**kwargs)
