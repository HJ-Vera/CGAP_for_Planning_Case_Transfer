"""区域列识别与本地数据提取：Workflow 与 PE 共用，DataFrame 进、dict 出。"""

import pandas as pd

DF = pd.DataFrame({
    "選區": ["深水埗", "長沙灣", "旺角"],
    "人口": [100.0, 300.0, 500.0],
    "類型": ["a", "b", "c"],
})


def test_detect_area_column_prefers_a_district_like_column():
    from tools.data_loader import detect_area_column

    assert detect_area_column(DF) == "選區"


def test_detect_area_column_falls_back_to_first_column():
    from tools.data_loader import detect_area_column

    df = pd.DataFrame({"name": ["x"], "pop": [1]})
    assert detect_area_column(df) == "name"


def test_extract_single_area_exact_match_returns_row_and_records():
    from tools.data_loader import extract_local_data

    info, rows = extract_local_data(DF, "選區", ["旺角"], "旺角")
    assert info == {"選區": "旺角", "人口": 500.0, "類型": "c"}
    assert rows == [info]


def test_extract_single_area_without_exact_match_uses_fuzzy_contains():
    from tools.data_loader import extract_local_data

    info, rows = extract_local_data(DF, "選區", ["水埗"], "水埗")
    assert info["選區"] == "深水埗"
    assert info["人口"] == 100.0
    assert rows == [info]


def test_extract_single_area_with_no_match_returns_placeholder():
    from tools.data_loader import extract_local_data

    info, rows = extract_local_data(DF, "選區", ["不存在"], "不存在")
    assert info == {"選區": "不存在", "备注": "未找到详细数据"}
    assert rows == []


def test_extract_multiple_areas_averages_numeric_and_keeps_display_name():
    from tools.data_loader import extract_local_data

    display = "深水埗、長沙灣"
    info, rows = extract_local_data(DF, "選區", ["深水埗", "長沙灣"], display)
    assert info == {"選區": display, "人口": 200.0, "類型": "a"}
    assert [r["選區"] for r in rows] == ["深水埗", "長沙灣"]
