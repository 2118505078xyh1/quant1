"""纳指基准来源：格式解析 + 网络失败的显式处理。

模块的关键设计是「只提供一个来源」+「取不到返回 None 而不是空 Series」。
这两点都是因为旧项目用错过基准（``bench/纳指100.parquet`` 是 ETF 513000
的人民币行情，含汇率与折溢价，不是纳指指数）。

网络部分标 ``network`` 跳过；下面的测试用假 akshare 覆盖解析逻辑。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant1.data import index_source as IX


class _FakeAk:
    """最小 akshare 替身。"""

    def __init__(self, frame):
        self._frame = frame

    def index_us_stock_sina(self, symbol: str):  # noqa: ARG002 - 签名对齐
        """返回预设表（或抛异常）。"""
        if isinstance(self._frame, BaseException):
            raise self._frame
        return self._frame


def _daily(n: int = 500, start: str = "2015-01-01") -> pd.DataFrame:
    """构造纳指日线：单调上升 + 少量噪声。"""
    dates = pd.bdate_range(start, periods=n)
    base = 4000.0 * np.cumprod(1.0 + np.full(n, 0.0004))
    return pd.DataFrame({"date": dates, "close": base})


def test_fetch_ndx_daily_parses(monkeypatch) -> None:
    """解析出 ``date`` / ``close`` 并升序排列。"""
    raw = _daily(20).iloc[::-1]  # 故意倒序
    monkeypatch.setattr(IX, "_require_akshare", lambda: _FakeAk(raw))
    got = IX.fetch_ndx_daily()
    assert list(got.columns) == ["date", "close"]
    assert got["date"].is_monotonic_increasing
    assert pd.api.types.is_datetime64_any_dtype(got["date"])


def test_fetch_ndx_daily_drops_non_numeric(monkeypatch) -> None:
    """``close`` 里的非数值被丢掉（接口偶尔返回 ``--``）。"""
    raw = _daily(10)
    raw["close"] = raw["close"].astype(object)
    raw.loc[0, "close"] = "--"
    monkeypatch.setattr(IX, "_require_akshare", lambda: _FakeAk(raw))
    got = IX.fetch_ndx_daily()
    assert len(got) == 9


def test_fetch_ndx_daily_empty_raises(monkeypatch) -> None:
    """空表抛错（而不是返回空表让下游静默得到 0）。"""
    monkeypatch.setattr(IX, "_require_akshare", lambda: _FakeAk(pd.DataFrame()))
    with pytest.raises(RuntimeError, match="空表或字段缺失"):
        IX.fetch_ndx_daily()


def test_fetch_ndx_daily_missing_column_raises(monkeypatch) -> None:
    """缺 ``close`` 列抛错。"""
    monkeypatch.setattr(IX, "_require_akshare", lambda: _FakeAk(pd.DataFrame({"date": [1], "px": [2]})))
    with pytest.raises(RuntimeError, match="空表或字段缺失"):
        IX.fetch_ndx_daily()


def test_ndx_series_returns_none_on_fetch_failure(monkeypatch) -> None:
    """**网络失败返回 ``None``，不抛异常也不返回空 Series。**

    调用方要能区分「网络挂了」和「区间内没数据」—— 前者提示重试，
    后者说明区间写错了。返回空 Series 会让两者混成同一个结果。
    """
    monkeypatch.setattr(IX, "_require_akshare", lambda: _FakeAk(ConnectionError("网络炸了")))
    assert IX.ndx_series("2015-01-01", "2025-12-31") is None


def test_ndx_series_returns_none_when_too_few_points(monkeypatch) -> None:
    """区间内不足 2 点返回 ``None``。"""
    monkeypatch.setattr(IX, "_require_akshare", lambda: _FakeAk(_daily(100)))
    assert IX.ndx_series("2030-01-01", "2030-12-31") is None


def test_ndx_series_index_is_dates(monkeypatch) -> None:
    """返回的时间索引是 ``DatetimeIndex``（年化要用它算天数）。"""
    monkeypatch.setattr(IX, "_require_akshare", lambda: _FakeAk(_daily(300)))
    got = IX.ndx_series("2015-01-01", "2025-12-31")
    assert got is not None
    assert isinstance(got.index, pd.DatetimeIndex)
    assert got.name == "ndx_close"


def test_ndx_cagr_formula(monkeypatch) -> None:
    """年化 = ``(last/first)^(1/年数) − 1``，年数按实际天数 / 365.25。"""
    raw = pd.DataFrame({"date": pd.to_datetime(["2020-01-01", "2021-01-01"]), "close": [100.0, 200.0]})
    monkeypatch.setattr(IX, "_require_akshare", lambda: _FakeAk(raw))
    got = IX.ndx_cagr("2020-01-01", "2021-01-01")
    assert got is not None
    days = (pd.Timestamp("2021-01-01") - pd.Timestamp("2020-01-01")).days
    assert got == pytest.approx(2.0 ** (365.25 / days) - 1.0)


def test_ndx_cagr_none_on_failure(monkeypatch) -> None:
    """取不到时 ``None``。"""
    monkeypatch.setattr(IX, "_require_akshare", lambda: _FakeAk(RuntimeError("接口改版")))
    assert IX.ndx_cagr("2020-01-01", "2021-01-01") is None


def test_ndx_cagr_guards_bad_first(monkeypatch) -> None:
    """首值 <= 0 时返回 ``None``（对数/开方无意义）。"""
    raw = pd.DataFrame({"date": pd.to_datetime(["2020-01-01", "2021-01-01"]), "close": [0.0, 200.0]})
    monkeypatch.setattr(IX, "_require_akshare", lambda: _FakeAk(raw))
    assert IX.ndx_cagr("2020-01-01", "2021-01-01") is None


def test_days_per_year_constant() -> None:
    """365.25 —— 含闰年修正，不用 365（4 年累计差 1 天 → 短区间年化偏差可见）。"""
    assert IX.DAYS_PER_YEAR == 365.25


def test_symbol_is_ndx_not_caret() -> None:
    """新浪符号是 ``.NDX`` 不是 ``^NDX``（写错会静默取到别的序列）。"""
    assert IX.NDX_SYMBOL == ".NDX"


@pytest.mark.network
def test_fetch_ndx_daily_live() -> None:
    """真实网络（默认跳过）：能取到数据且覆盖 2015 起。"""
    got = IX.fetch_ndx_daily()
    assert len(got) > 2000
    assert got["date"].min() <= pd.Timestamp("2016-01-01")
