"""抓取 fallback：主抓取不佳 → 备用抓取 → 仍不佳则回落到给定文本。同步/异步各一份契约。"""

import asyncio
import os
import re

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture
def fetchers(monkeypatch):
    """替身抓取器：记录调用，按预设返回。"""
    import tools.web_fetcher as wf
    import services.fetch_service as fs

    calls = {"primary": 0, "alternative": 0}
    state = {"primary": "", "alternative": "", "primary_raises": None}

    def _primary(url, max_length=20000, **_kw):
        calls["primary"] += 1
        if state["primary_raises"]:
            raise state["primary_raises"]
        return state["primary"]

    async def _aprimary(url, max_length=20000, **_kw):
        return _primary(url, max_length)

    def _alt(url, max_length=10000, **_kw):
        calls["alternative"] += 1
        return state["alternative"]

    async def _aalt(url, max_length=10000, **_kw):
        return _alt(url, max_length)

    monkeypatch.setattr(wf, "fetch_webpage_content", _primary)
    monkeypatch.setattr(wf, "fetch_webpage_content_alternative", _alt)
    monkeypatch.setattr(fs, "async_fetch_webpage_content", _aprimary)
    monkeypatch.setattr(fs, "async_fetch_webpage_content_alternative", _aalt)
    return calls, state


def test_sync_keeps_good_primary(fetchers):
    from tools.web_fetcher import fetch_with_fallback

    calls, state = fetchers
    state["primary"] = "x" * 5000
    assert fetch_with_fallback("u", max_length=30000, min_length=2000, fallback_text="snippet") == "x" * 5000
    assert calls == {"primary": 1, "alternative": 0}


def test_sync_short_primary_falls_to_alternative(fetchers):
    from tools.web_fetcher import fetch_with_fallback

    calls, state = fetchers
    state["primary"] = "short"
    state["alternative"] = "y" * 3000
    assert fetch_with_fallback("u", max_length=30000, min_length=2000, fallback_text="snippet") == "y" * 3000
    assert calls == {"primary": 1, "alternative": 1}


def test_sync_alternative_failure_falls_to_fallback_text(fetchers):
    from tools.web_fetcher import fetch_with_fallback

    _, state = fetchers
    state["primary"] = "内容解析失败: boom"
    state["alternative"] = "网页访问失败: boom"
    assert fetch_with_fallback("u", max_length=30000, min_length=2000, fallback_text="snippet") == "snippet"


def test_sync_primary_exception_falls_to_fallback_text(fetchers):
    from tools.web_fetcher import fetch_with_fallback

    calls, state = fetchers
    state["primary_raises"] = RuntimeError("network down")
    assert fetch_with_fallback("u", max_length=30000, min_length=2000, fallback_text="snippet") == "snippet"
    assert calls["alternative"] == 0


def test_sync_long_failure_string_from_primary_still_tries_alternative(fetchers):
    from tools.web_fetcher import fetch_with_fallback

    calls, state = fetchers
    state["primary"] = "网页访问超时: " + "u" * 3000
    state["alternative"] = "y" * 3000
    assert fetch_with_fallback("u", max_length=30000, min_length=2000, fallback_text="snippet") == "y" * 3000
    assert calls == {"primary": 1, "alternative": 1}


def test_async_keeps_good_primary(fetchers):
    from services.fetch_service import async_fetch_with_fallback

    calls, state = fetchers
    state["primary"] = "x" * 500
    out = asyncio.run(async_fetch_with_fallback("u", max_length=30000, min_length=100, fallback_text="snippet"))
    assert out == "x" * 500
    assert calls == {"primary": 1, "alternative": 0}


def test_async_short_primary_then_failed_alternative_falls_to_fallback_text(fetchers):
    from services.fetch_service import async_fetch_with_fallback

    _, state = fetchers
    state["primary"] = "tiny"
    state["alternative"] = "网页访问超时: u"
    out = asyncio.run(async_fetch_with_fallback("u", max_length=30000, min_length=100, fallback_text="snippet"))
    assert out == "snippet"


def test_async_default_threshold_matches_downstream_minimum(fetchers):
    """两套编排共用同一个默认阈值：不足 2000 字就换备用方法（下游本来就会丢掉 <2000 的案例）。"""
    from services.fetch_service import async_fetch_with_fallback

    calls, state = fetchers
    state["primary"] = "x" * 1500
    state["alternative"] = "y" * 3000
    out = asyncio.run(async_fetch_with_fallback("u", max_length=30000, fallback_text="snippet"))
    assert out == "y" * 3000
    assert calls == {"primary": 1, "alternative": 1}


def test_call_sites_do_not_override_the_fetch_threshold():
    import os
    import re

    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for rel in ("agents/case_query_agent.py", "plan_execute/sub_agents.py"):
        with open(os.path.join(repo, rel), encoding="utf-8") as f:
            src = f.read()
        assert not re.search(r"fetch_with_fallback\([^)]*min_length=", src, re.S), f"{rel} 自己传了阈值"


def _fetch_call_sites():
    files = [os.path.join(REPO, "tools", "deep_research.py")]
    for sub in ("agents", "plan_execute"):
        files += [os.path.join(REPO, sub, f) for f in os.listdir(os.path.join(REPO, sub)) if f.endswith(".py")]
    for path in files:
        with open(path, encoding="utf-8") as f:
            yield os.path.relpath(path, REPO), f.read()


def test_call_sites_do_not_hand_roll_the_fallback():
    """备用抓取函数名和失败字符串只应出现在 fetch 模块内部，调用方一律走 fetch_with_fallback。"""
    for path, src in _fetch_call_sites():
        assert not re.search(r"fetch_webpage_content_alternative", src), f"{path} 直接调用了备用抓取"
        assert "内容解析失败" not in src, f"{path} 自己判断抓取失败字符串"
