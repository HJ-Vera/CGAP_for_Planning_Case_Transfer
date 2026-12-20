"""搜索响应解析：同步 / 异步两种 HTTP 风味共用同一份纯函数，不再各自解析。"""

import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _src(rel):
    with open(os.path.join(REPO, rel), encoding="utf-8") as f:
        return f.read()


def test_serper_page_count_rounds_up_and_caps():
    from tools.search import serper_page_count

    assert serper_page_count(50, max_pages=10) == 5
    assert serper_page_count(7, max_pages=10) == 1
    assert serper_page_count(200, max_pages=10) == 10
    assert serper_page_count(200, max_pages=5) == 5


def test_parse_serper_page_maps_fields_and_stops_on_short_page():
    from tools.search import parse_serper_page

    data = {"organic": [{"title": "A", "link": "https://a", "snippet": "sa", "position": 1}]}
    items, stop = parse_serper_page(data, have=0, max_results=50)
    assert items == [{"title": "A", "url": "https://a", "snippet": "sa", "position": 1}]
    assert stop is True


def test_parse_serper_page_continues_on_full_page_but_stops_when_enough():
    from tools.search import parse_serper_page

    data = {"organic": [{"title": f"T{i}", "link": f"u{i}", "snippet": "", "position": i} for i in range(10)]}
    assert parse_serper_page(data, have=0, max_results=50) == (_ten_items(), False)
    _, stop = parse_serper_page(data, have=45, max_results=50)
    assert stop is True


def _ten_items():
    return [{"title": f"T{i}", "url": f"u{i}", "snippet": "", "position": i} for i in range(10)]


def test_parse_serper_page_on_empty_response():
    from tools.search import parse_serper_page

    assert parse_serper_page({"organic": []}, have=0, max_results=50) == ([], True)


def test_parse_scholar_page_maps_academic_fields():
    from tools.search import parse_scholar_page

    data = {"organic": [{"title": "P", "link": "https://p", "snippet": "abs"}]}
    items, stop = parse_scholar_page(data, have=0, max_results=50)
    assert items == [{"title": "P", "url": "https://p", "abstract": "abs",
                      "year": "N/A", "citationCount": 0, "source": "Google Scholar"}]
    assert stop is True


def test_parse_semantic_scholar_sorts_by_citations_and_truncates():
    from tools.search import parse_semantic_scholar

    data = {"data": [{"title": "low", "citationCount": 3},
                     {"title": "high", "citationCount": 99},
                     {"title": "mid", "citationCount": 10}]}
    assert [p["title"] for p in parse_semantic_scholar(data, limit=2)] == ["high", "mid"]
    assert parse_semantic_scholar({"data": []}, limit=5) == []


ARXIV_ATOM = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <title> T1 </title>
    <summary> S1 </summary>
    <id>http://arxiv.org/abs/1</id>
    <published>2024-01-02T00:00:00Z</published>
  </entry>
</feed>"""


def test_parse_arxiv_atom_extracts_fields():
    from tools.search import parse_arxiv_atom

    assert parse_arxiv_atom(ARXIV_ATOM) == [{
        "title": "T1", "abstract": "S1", "url": "http://arxiv.org/abs/1",
        "year": "2024", "citationCount": 0, "source": "ArXiv",
    }]


def test_both_http_flavors_use_the_shared_parsers():
    sync_src, async_src = _src("tools/search.py"), _src("services/search_service.py")
    for name in ("parse_serper_page(", "parse_scholar_page(", "parse_semantic_scholar(", "parse_arxiv_atom("):
        assert name in sync_src, name
        assert name in async_src, name
    assert '"organic"' not in async_src
    assert "atom:entry" not in async_src
