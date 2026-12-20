"""本地数据加载：文件读不到必须报错，不能拿 3 行假数据让整条流水线继续跑。"""

import pytest


def test_missing_excel_raises_instead_of_returning_fake_rows(tmp_path):
    from tools.data_loader import load_hongkong_data

    with pytest.raises(FileNotFoundError):
        load_hongkong_data(str(tmp_path / "missing.xlsx"))


def test_missing_csv_raises_instead_of_returning_fake_rows(tmp_path):
    from tools.data_loader import load_hongkong_data

    with pytest.raises(FileNotFoundError):
        load_hongkong_data(str(tmp_path / "missing.csv"))


def test_unsupported_extension_raises(tmp_path):
    from tools.data_loader import load_hongkong_data

    with pytest.raises(FileNotFoundError):
        load_hongkong_data(str(tmp_path / "data.parquet"))


def test_real_workbook_still_loads():
    from config import HONGKONG_DATA_FILE
    from tools.data_loader import load_hongkong_data

    df = load_hongkong_data(HONGKONG_DATA_FILE)
    assert len(df) > 3
