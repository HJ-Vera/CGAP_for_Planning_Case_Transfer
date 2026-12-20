"""LLM 响应正文提取：全仓只有一份实现，能处理字符串 / 内容块列表 / 裸字符串。"""

import os
import re

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class _Block:
    def __init__(self, text):
        self.text = text


class _Msg:
    def __init__(self, content):
        self.content = content


def test_extract_content_handles_every_response_shape():
    from services.llm_service import extract_content

    assert extract_content(_Msg("plain")) == "plain"
    assert extract_content(_Msg([_Block("a"), {"text": "b"}, 7])) == "a b 7"
    assert extract_content(_Msg(123)) == "123"
    assert extract_content("raw string") == "raw string"


def test_extract_content_is_defined_once():
    pattern = re.compile(r"^def _?extract_content\(", re.M)
    defs = []
    for root, dirs, files in os.walk(REPO):
        dirs[:] = [d for d in dirs if d not in (".git", "__pycache__", "tests", "venv", ".venv", "output", "models")]
        for fn in files:
            if fn.endswith(".py"):
                path = os.path.join(root, fn)
                with open(path, encoding="utf-8") as f:
                    n = len(pattern.findall(f.read()))
                if n:
                    defs.append((os.path.relpath(path, REPO), n))
    assert defs == [("services" + os.sep + "llm_service.py", 1)], defs
