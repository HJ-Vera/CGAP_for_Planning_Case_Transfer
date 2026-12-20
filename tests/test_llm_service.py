"""LLM 服务：重试耗尽必须抛异常，不能返回空字符串让流程带病继续。"""

import asyncio
import os
import re

import pytest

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


# ───────────────── 失败路径 ─────────────────

async def _instant_sleep(_s):
    return None


def _patch(monkeypatch, fake_llm):
    import services.llm_service as svc

    monkeypatch.setattr(svc, "get_llm", lambda **_k: fake_llm)
    monkeypatch.setattr(svc.asyncio, "sleep", _instant_sleep)
    return svc


def test_ainvoke_returns_text_on_success(monkeypatch):
    class _Ok:
        async def ainvoke(self, _msgs):
            return _Msg("hello")

    svc = _patch(monkeypatch, _Ok())
    assert asyncio.run(svc.LLMService.ainvoke("default", messages=["m"])) == "hello"


def test_ainvoke_raises_instead_of_returning_empty_after_retries(monkeypatch):
    class _Boom:
        async def ainvoke(self, _msgs):
            raise RuntimeError("rate limited")

    svc = _patch(monkeypatch, _Boom())
    with pytest.raises(svc.LLMCallError) as info:
        asyncio.run(svc.LLMService.ainvoke("default", messages=["m"]))
    assert "rate limited" in str(info.value)
    assert info.value.llm_type == "default"


def test_ainvoke_raises_on_persistent_timeout(monkeypatch):
    class _Hang:
        async def ainvoke(self, _msgs):
            await asyncio.Event().wait()

    svc = _patch(monkeypatch, _Hang())
    with pytest.raises(svc.LLMCallError):
        asyncio.run(svc.LLMService.ainvoke("default", messages=["m"], timeout=0.01))


def test_ainvoke_raw_raises_instead_of_returning_none_after_retries(monkeypatch):
    class _Boom:
        async def ainvoke(self, _msgs):
            raise RuntimeError("bad gateway")

    svc = _patch(monkeypatch, _Boom())
    with pytest.raises(svc.LLMCallError):
        asyncio.run(svc.LLMService.ainvoke_raw("chat", messages=["m"]))


def test_gemini_client_gets_timeout_and_retries_like_the_others(monkeypatch):
    import llm as llm_mod

    monkeypatch.setattr(llm_mod, "GOOGLE_API_KEY", "dummy-key-for-test")
    client = llm_mod.get_llm("Gemini")
    assert client.max_retries == 3
    assert client.timeout == 300
