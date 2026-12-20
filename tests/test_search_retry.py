"""搜索重试：一次重试不能把上一次已抓到的结果再累加一遍。"""

import asyncio

import pytest


def _page(n_items, prefix="T"):
    return {"organic": [{"title": f"{prefix}{i}", "link": f"u{i}", "snippet": f"s{i}", "position": i}
                        for i in range(n_items)]}


def _fake_aiohttp(monkeypatch, script):
    """按脚本依次响应每次 session.post()：("ok", data) 或 ("timeout",)。"""
    import services.search_service as ss

    state = {"i": 0}

    class _Resp:
        def __init__(self, data):
            self.status, self._data = 200, data

        async def json(self):
            return self._data

        async def text(self):
            return ""

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

    class _Timeout:
        async def __aenter__(self):
            raise asyncio.TimeoutError()

        async def __aexit__(self, *a):
            return False

    class _Session:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        def post(self, *a, **kw):
            kind = script[state["i"]] if state["i"] < len(script) else ("ok", {"organic": []})
            state["i"] += 1
            return _Timeout() if kind[0] == "timeout" else _Resp(kind[1])

    monkeypatch.setattr(ss.aiohttp, "ClientSession", _Session)

    async def _no_sleep(_s):
        return None

    monkeypatch.setattr(ss.asyncio, "sleep", _no_sleep)


def test_serper_retry_does_not_duplicate_results_from_failed_attempt(monkeypatch):
    import services.search_service as ss

    _fake_aiohttp(monkeypatch, [
        ("ok", _page(10)),      # 第 1 次尝试：第 1 页拿到 10 条
        ("timeout",),           #           第 2 页超时 → 整次尝试失败
        ("ok", _page(10)),      # 第 2 次尝试：第 1 页重新拿到同样 10 条
        ("ok", {"organic": []}),  #          第 2 页空 → 正常结束
    ])

    results = asyncio.run(ss.SearchService.search_serper("q", max_results=50))

    assert len(results) == 10
    assert len({r["url"] for r in results}) == 10


def test_scholar_retry_does_not_duplicate_results_from_failed_attempt(monkeypatch):
    import services.search_service as ss

    _fake_aiohttp(monkeypatch, [
        ("ok", _page(10)),
        ("timeout",),
        ("ok", _page(10)),
        ("ok", {"organic": []}),
    ])

    results = asyncio.run(ss.SearchService.search_google_scholar("q", max_results=50))

    assert len(results) == 10
    assert len({r["url"] for r in results}) == 10
