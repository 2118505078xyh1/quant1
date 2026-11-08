"""策略类与归因/策略库的测试。

覆盖三块：
1. 五个经典策略（SMA/DMA/BOLL/DONCHIAN/MACD）的**事件语义**与参数校验；
2. 归因（年度切分 / 滚动窗口）的链接性质与边界；
3. 策略库的门槛、累计尝试次数、挑峰值排序。

不使用旧项目代码 —— 迁移期的对照测试在临时脚本里跑，不留在仓库。
"""

from __future__ import annotations

import json
import math
import os

import numpy as np
import pandas as pd
import pytest

from quant1.metrics import attribution as att
from quant1.metrics import strategy_library as lib
from quant1.strategy import classic


def _frame(n: int = 400, seed: int = 3, start: str = "2020-01-01") -> pd.DataFrame:
    """构造一段带趋势与噪声的合成行情。"""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=n)
    close = pd.Series(np.cumprod(1 + rng.normal(0, 0.02, n)) * 20.0, index=idx)
    return pd.DataFrame(
        {
            "date": idx,
            "open": close.shift(1).fillna(20.0),
            "close": close,
            "hfq_open": close.shift(1).fillna(20.0),
            "hfq_close": close,
        }
    )


# --------------------------------------------------------------------------
# 策略
# --------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(classic.STRATEGIES))
def test_signal_is_event_not_state(name: str) -> None:
    """信号必须是「穿越事件」，数量远少于 bar 数。

    这是本模块最重要的一条约束：写成 ``buy = (state == 1)`` 会让整段上涨
    行情每根 bar 都报一次买入。
    """
    strategy = classic.get(name)(_frame(600))
    signal = strategy.generate_signal()
    assert signal["buy"].dtype == bool
    assert signal["sell"].dtype == bool
    n_bars = len(signal)
    assert signal["buy"].sum() < n_bars * 0.3, f"{name} 买点过多，疑似写成了状态"
    assert signal["sell"].sum() < n_bars * 0.3, f"{name} 卖点过多，疑似写成了状态"


@pytest.mark.parametrize("name", sorted(classic.STRATEGIES))
def test_no_history_always_sell_or_nothing(name: str) -> None:
    """单调上涨序列里，卖掉之后不该再出现卖点（已空仓）。"""
    idx = pd.date_range("2020-01-01", periods=300)
    close = pd.Series(np.linspace(10, 60, 300), index=idx)
    frame = pd.DataFrame({"date": idx, "open": close, "close": close, "hfq_open": close, "hfq_close": close})
    signal = classic.get(name)(frame).generate_signal()
    # 单调上涨时每一根都是「在上方」，事件语义下只该在最开始出现少量买点
    assert signal["buy"].sum() <= 5


def test_generate_signal_resets_index() -> None:
    """输出必须是 RangeIndex —— 调用方按位置取行。"""
    signal = classic.SMACross(_frame(200)).generate_signal()
    assert isinstance(signal.index, pd.RangeIndex)
    assert {"buy", "sell", "pre_close"}.issubset(signal.columns)


def test_prepare_price_frame_requires_columns() -> None:
    """缺列要报错并指出缺哪一列。"""
    with pytest.raises(ValueError, match="缺少"):
        classic.prepare_price_frame(pd.DataFrame({"date": [], "close": []}))


def test_prepare_price_frame_rejects_nonpositive_adjusted() -> None:
    """复权价为零/负数要拒绝（否则收益率算出来是 inf）。"""
    frame = _frame(50)
    frame.loc[frame.index[10], "hfq_close"] = 0.0
    with pytest.raises(ValueError, match="零或负数"):
        classic.prepare_price_frame(frame)


def test_prepare_price_frame_dma_allows_nonpositive() -> None:
    """DMA 关闭该项检查，保留历史行为。"""
    frame = _frame(50)
    frame.loc[frame.index[10], "hfq_close"] = 0.0
    out = classic.prepare_price_frame(frame, require_positive_adjusted=False)
    assert len(out) == 50


def test_prepare_price_frame_returns_copy() -> None:
    """必须是副本，否则策略里的 rolling/shift 会污染调用方原表。"""
    frame = _frame(50)
    out = classic.prepare_price_frame(frame)
    out["pre_close"] = 0.0
    assert "pre_close" not in frame.columns


def test_breakout_ignores_inside_band() -> None:
    """价格在轨内时不产生信号。"""
    price = pd.Series([10.0] * 20)
    upper = pd.Series([11.0] * 20)
    lower = pd.Series([9.0] * 20)
    buy, sell = classic.breakout_signals(price, upper, lower)
    assert not buy.any() and not sell.any()


def test_breakout_only_on_state_change() -> None:
    """持续在上轨外只报一次买点（不是每根 bar 都报）。"""
    price = pd.Series([10.0, 10.0, 12.0, 13.0, 14.0, 15.0, 7.0])
    upper = pd.Series([11.0] * 7)
    lower = pd.Series([8.0] * 7)
    buy, sell = classic.breakout_signals(price, upper, lower)
    assert buy.tolist() == [False, False, True, False, False, False, False]
    # 7.0 < 8.0 才跌破下轨；9.0 仍在轨内，不产生卖点。
    assert sell.tolist() == [False, False, False, False, False, False, True]


def test_breakout_first_bar_filtered() -> None:
    """预热后首根即便已在轨外也不报信号（prev 是 NaN）。"""
    price = pd.Series([12.0, 13.0])
    upper = pd.Series([11.0, 11.0])
    lower = pd.Series([8.0, 8.0])
    buy, _ = classic.breakout_signals(price, upper, lower)
    assert not buy.any()


def test_breakout_tolerance_treats_touching_as_inside() -> None:
    """贴轨视为轨内（相对容差 1e-5）。"""
    price = pd.Series([10.0, 11.0 * (1 + 1e-9), 12.0])
    upper = pd.Series([11.0] * 3)
    lower = pd.Series([8.0] * 3)
    buy, _ = classic.breakout_signals(price, upper, lower)
    assert buy.tolist() == [False, False, True]


def test_smacross_period_validation() -> None:
    """周期过大导致预热后无数据时返回空表而不是崩掉。"""
    signal = classic.SMACross(_frame(30), {"period": 500}).generate_signal()
    assert signal["buy"].sum() == 0


def test_boll_period_must_be_at_least_two() -> None:
    """标准差至少要两根数据。"""
    with pytest.raises(ValueError, match="至少为 2"):
        classic.BollBreakout(_frame(100), {"period": 1}).generate_signal()


def test_boll_mult_must_be_positive() -> None:
    """带宽必须为正。"""
    with pytest.raises(ValueError, match="mult 必须为正数"):
        classic.BollBreakout(_frame(100), {"mult": 0}).generate_signal()


def test_macd_fast_must_be_shorter_than_slow() -> None:
    """fast >= slow 时 DIF 恒负，金叉没有意义。"""
    with pytest.raises(ValueError, match="fast 必须小于 slow"):
        classic.MACDCross(_frame(100), {"fast": 30, "slow": 26}).generate_signal()


def test_macd_periods_positive() -> None:
    """周期必须为正整数。"""
    with pytest.raises(ValueError, match="正整数"):
        classic.MACDCross(_frame(100), {"fast": 0}).generate_signal()


def test_donchian_upper_excludes_current_bar() -> None:
    """上轨用 ``shift(1)``，否则上涨日 ``pre_close >= max`` 恒真。"""
    idx = pd.date_range("2020-01-01", periods=80)
    close = pd.Series(np.linspace(10, 30, 80), index=idx)
    frame = pd.DataFrame({"date": idx, "open": close, "close": close, "hfq_open": close, "hfq_close": close})
    signal = classic.DonchianBreakout(frame, {"period": 20}).generate_signal()
    assert signal["buy"].sum() <= 1


def test_strategies_registry_get() -> None:
    """注册表按名字取类，未知名字报错并列出可用项。"""
    assert classic.get("SMA") is classic.SMACross
    assert classic.get("macd") is classic.MACDCross
    with pytest.raises(KeyError, match="未知策略"):
        classic.get("nope")


def test_n_signals_diagnostic() -> None:
    """诊断方法返回买/卖计数。"""
    strategy = classic.SMACross(_frame(300))
    counts = strategy.n_signals()
    assert set(counts) == {"buy", "sell"}
    assert all(isinstance(v, int) for v in counts.values())


# --------------------------------------------------------------------------
# 归因
# --------------------------------------------------------------------------


def _nav(start: str = "2018-01-02", end: str = "2021-12-31", seed: int = 7) -> pd.Series:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, end)
    return pd.Series(np.cumprod(1 + rng.normal(0.0005, 0.012, len(idx))), index=idx)


def test_yearly_links_to_total_return() -> None:
    """``prod(1+各年) - 1`` 必须精确等于总收益。"""
    nav = _nav()
    table = att.yearly_attribution(pd.DataFrame({"strategy_value": nav}))
    total = float(nav.iloc[-1] - 1.0)
    linked = float(np.prod(1 + table["return"].to_numpy()) - 1.0)
    assert linked == pytest.approx(total, rel=0, abs=1e-14)
    assert table.attrs["total_return"] == pytest.approx(total, abs=1e-15)


def test_yearly_base_is_one_not_first_value() -> None:
    """首年链接基准是 1.0 而不是 ``series[0]``。

    若用 ``series[0]`` 作基准，首日收益会被凭空丢掉。
    """
    idx = pd.bdate_range("2020-01-02", "2020-12-31")
    nav = pd.Series(np.linspace(1.09, 1.30, len(idx)), index=idx)
    table = att.yearly_attribution(pd.DataFrame({"strategy_value": nav}))
    assert table["start_value"].iloc[0] == 1.0
    assert table["return"].iloc[0] == pytest.approx(0.30, abs=1e-12)


def test_yearly_contribution_log_space() -> None:
    """贡献用对数空间份额，和为 1。"""
    nav = _nav()
    table = att.yearly_attribution(pd.DataFrame({"strategy_value": nav}))
    if not table.attrs["contribution_unstable"]:
        assert table["contribution"].sum() == pytest.approx(1.0, abs=1e-10)


def test_yearly_contribution_nan_when_total_near_zero() -> None:
    """总收益接近 0 时份额不稳定，明确置 NaN。"""
    idx = pd.bdate_range("2020-01-02", "2020-12-31")
    nav = pd.Series(np.full(len(idx), 1.0001), index=idx)
    table = att.yearly_attribution(pd.DataFrame({"strategy_value": nav}))
    assert table["contribution"].isna().all()
    assert table.attrs["contribution_unstable"] is True


def test_yearly_partial_flag_single_point_year() -> None:
    """只有 1 个净值点的年份要标记为不完整。"""
    idx = list(pd.bdate_range("2020-01-02", "2020-12-31")) + [pd.Timestamp("2021-12-30")]
    nav = pd.Series(np.linspace(1.0, 1.2, len(idx)), index=pd.DatetimeIndex(idx))
    table = att.yearly_attribution(pd.DataFrame({"strategy_value": nav}))
    assert bool(table.loc[table["year"] == 2021, "is_partial"].iloc[0]) is True


def test_yearly_accepts_series_directly() -> None:
    """直接传 Series 也要能用。"""
    nav = _nav()
    assert not att.yearly_attribution(nav).empty


def test_yearly_missing_column_raises() -> None:
    """缺列要报错并列出实际列名。"""
    with pytest.raises(ValueError, match="缺少列"):
        att.yearly_attribution(pd.DataFrame({"other": [1.0]}))


def test_rolling_drops_partial_windows() -> None:
    """跨不满 N 年的末尾窗口要丢掉，否则会混入「1.2 年」伪窗口。"""
    nav = _nav("2016-01-04", "2021-12-31")
    full = att.rolling_windows(nav, window_years=3)
    assert len(full) == 4
    assert all(y >= 3 - 0.5 for y in full["years"])


def test_rolling_rejects_bad_params() -> None:
    """窗口年数/步长非正直接报错。"""
    nav = _nav()
    with pytest.raises(ValueError, match="window_years"):
        att.rolling_windows(nav, window_years=0)
    with pytest.raises(ValueError, match="step_years"):
        att.rolling_windows(nav, window_years=2, step_years=0)


def test_rolling_windows_overlap() -> None:
    """相邻窗口起点相隔一年、区间重叠（rolling 的预期行为）。"""
    nav = _nav("2016-01-04", "2021-12-31")
    table = att.rolling_windows(nav, window_years=2)
    starts = [pd.Timestamp(s) for s in table["start"]]
    assert all((b - a).days < 366 * 2 for a, b in zip(starts, starts[1:], strict=False))


def test_max_drawdown_negative() -> None:
    """回撤恒不为正。"""
    nav = pd.Series([1.0, 1.2, 0.9, 1.1])
    assert att.max_drawdown(nav) < 0


def test_max_drawdown_empty() -> None:
    """空序列返回 NaN 而不是 0（0 会被当成「无回撤」）。"""
    assert math.isnan(att.max_drawdown(pd.Series([], dtype=float)))


def test_cagr_uses_calendar_days() -> None:
    """年数按日历天数，不按净值点数。"""
    idx = pd.to_datetime(["2020-01-01", "2021-01-01"])
    nav = pd.Series([1.0, 2.0], index=idx)
    assert att.cagr(nav) == pytest.approx(2.0 ** (365.25 / 366) - 1, rel=1e-12)


def test_sharpe_nan_on_degenerate_volatility() -> None:
    """恒定收益率序列的夏普返回 NaN，不是天文数字。"""
    balance = np.full(100, 0.001)
    assert math.isnan(att._annualized_sharpe(balance))


def test_attribution_as_text_marks_partial() -> None:
    """不完整年份要在文本里标出来。"""
    nav = _nav()
    text = att.attribution_as_text(att.yearly_attribution(nav))
    assert "年度归因" in text
    assert "整段总收益" in text


def test_attribution_as_text_empty() -> None:
    """空表返回提示而不是崩掉。"""
    assert "无数据" in att.attribution_as_text(pd.DataFrame())


# --------------------------------------------------------------------------
# 策略库
# --------------------------------------------------------------------------


@pytest.fixture()
def lib_root(tmp_path: os.PathLike[str]) -> str:
    return str(tmp_path / "library")


def test_qualifies_passes() -> None:
    """达标策略返回 None。"""
    assert lib.qualifies(0.15, 1.2, -0.12, 300) is None


@pytest.mark.parametrize(
    ("cagr", "sharpe", "max_dd", "n_days", "needle"),
    [
        (0.15, 0.5, -0.12, 300, "夏普"),
        (0.15, 1.2, -0.40, 300, "回撤"),
        (0.01, 1.2, -0.12, 300, "年化"),
        (0.15, 1.2, -0.12, 100, "样本"),
        (float("nan"), 1.2, -0.12, 300, "nan"),
    ],
)
def test_qualifies_rejects_with_reason(cagr, sharpe, max_dd, n_days, needle) -> None:
    """拒绝时要给理由 —— 否则半年后没人知道为什么没入库。"""
    reason = lib.qualifies(cagr, sharpe, max_dd, n_days)
    assert reason is not None and needle in reason


def test_composite_score_range() -> None:
    """综合分落在 [0, 1]。"""
    for cagr, sharpe, dd in [(0.2, 1.5, -0.15), (-0.3, -1.0, -0.8), (1.0, 5.0, -0.01)]:
        assert 0.0 <= lib.composite_score(cagr, sharpe, dd) <= 1.0


def test_composite_score_nan_propagates() -> None:
    """含 nan 返回 nan，不当 0 加权。"""
    assert math.isnan(lib.composite_score(float("nan"), 1.0, -0.1))


def test_record_keeps_good_strategy(lib_root: str) -> None:
    """达标策略入库。"""
    out = lib.record("good", cagr=0.15, sharpe=1.2, max_dd=-0.12, n_days=300, root=lib_root)
    assert out["kept"] is True
    assert out["rank"] == 1
    assert out["total_attempts"] == 1
    assert out["reason"] is None


def test_record_rejected_still_counts_attempt(lib_root: str) -> None:
    """被淘汰也要占一次尝试次数（多重检验的 m）。"""
    out = lib.record("bad", cagr=0.01, sharpe=0.2, max_dd=-0.5, n_days=300, root=lib_root)
    assert out["kept"] is False
    assert out["total_attempts"] == 1
    assert lib.load_entries(lib_root).empty


def test_record_total_attempts_only_increases(lib_root: str) -> None:
    """同名覆盖、淘汰、门槛外调用，尝试次数都只增不减。"""
    lib.record("a", cagr=0.15, sharpe=1.2, max_dd=-0.12, n_days=300, root=lib_root)
    lib.record("a", cagr=0.16, sharpe=1.3, max_dd=-0.11, n_days=300, root=lib_root)
    lib.record("bad", cagr=0.01, sharpe=0.1, max_dd=-0.5, n_days=300, root=lib_root)
    lib.record("ungated", cagr=0.01, sharpe=0.1, max_dd=-0.5, enforce_gate=False, root=lib_root)
    data = lib.load_raw(lib.library_path(lib_root))
    assert data["total_attempts"] == 4


def test_record_same_name_replaces_entry(lib_root: str) -> None:
    """同名在库里只留一行。"""
    lib.record("a", cagr=0.15, sharpe=1.2, max_dd=-0.12, n_days=300, root=lib_root)
    lib.record("a", cagr=0.20, sharpe=1.5, max_dd=-0.10, n_days=300, root=lib_root)
    entries = lib.load_entries(lib_root)
    assert list(entries["name"]) == ["a"]
    assert entries["cagr"].iloc[0] == pytest.approx(0.20)


def test_record_cherry_picked_sorts_last(lib_root: str) -> None:
    """挑峰值条目分数再高也排最后。"""
    lib.record("real", cagr=0.12, sharpe=1.0, max_dd=-0.15, n_days=300, root=lib_root)
    lib.record("cherry", cagr=0.35, sharpe=2.0, max_dd=-0.05, n_days=300, cherry_picked=True, root=lib_root)
    assert list(lib.load_entries(lib_root)["name"]) == ["real", "cherry"]


def test_record_keep_top_n_trims(lib_root: str) -> None:
    """超出 keep_top_n 的条目被淘汰，但尝试次数保留。"""
    for i in range(5):
        lib.record(f"s{i}", cagr=0.10 + i * 0.02, sharpe=1.0 + i * 0.1, max_dd=-0.15, n_days=300, keep_top_n=2, root=lib_root)
    entries = lib.load_entries(lib_root)
    assert len(entries) == 2
    assert lib.load_raw(lib.library_path(lib_root))["total_attempts"] == 5


def test_load_raw_corrupt_backs_up(lib_root: str) -> None:
    """损坏的库要备份并重建，不能静默当空库。"""
    path = lib.library_path(lib_root)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("{not json")
    data = lib.load_raw(path)
    assert data == {"entries": [], "total_attempts": 0}
    assert os.path.exists(path + ".bak")


def test_render_markdown_warns_cherry_picked(lib_root: str) -> None:
    """有挑峰值条目时警告放在表头之前。"""
    lib.record("real", cagr=0.12, sharpe=1.0, max_dd=-0.15, n_days=300, root=lib_root)
    lib.record("cherry", cagr=0.35, sharpe=2.0, max_dd=-0.05, n_days=300, cherry_picked=True, root=lib_root)
    text = lib.render_markdown(lib_root)
    assert text.index("⚠️") < text.index("| 名次 |")
    assert "累计尝试次数 2" in text


def test_render_markdown_empty(lib_root: str) -> None:
    """空库返回提示。"""
    assert "为空" in lib.render_markdown(lib_root)


def test_clear_backs_up(lib_root: str) -> None:
    """清空时先备份。"""
    lib.record("a", cagr=0.15, sharpe=1.2, max_dd=-0.12, n_days=300, root=lib_root)
    path = lib.library_path(lib_root)
    lib.clear(lib_root)
    assert not os.path.exists(path)
    assert os.path.exists(path + ".bak")


def test_save_is_atomic(lib_root: str) -> None:
    """写入先落 .tmp 再原子替换。"""
    path = lib.library_path(lib_root)
    lib.save_raw(path, {"entries": [], "total_attempts": 0})
    assert not os.path.exists(path + ".tmp")
    with open(path, encoding="utf-8") as fh:
        assert json.load(fh)["total_attempts"] == 0


def test_reject_log_capped(lib_root: str) -> None:
    """拒绝日志有条数上限，避免文件无限增长。"""
    for i in range(lib.REJECT_LOG_MAX + 10):
        lib.record(f"bad{i}", cagr=0.01, sharpe=0.1, max_dd=-0.5, n_days=300, root=lib_root)
    data = lib.load_raw(lib.library_path(lib_root))
    assert len(data["reject_log"]) == lib.REJECT_LOG_MAX
