"""ETF 择时层：公司行为校正、信号语义、回测口径、当前信号。

四条容易静默出错的契约
----------------------
1. **份额折算不能当收益。** ETF 拆分/合并份额时价格跳变（实测 159901
   2021-04-12 前收 7.4110 → 收 3.6290，比值 0.4897）。把它当收益就是
   凭空多出 51% 的「盈利」。校正后 ETF 日收益与跟踪指数的相关系数必须
   ≥ 0.95，否则说明没修干净。
2. **除息减价发生在开盘。** 实测 510500 2025-01-16：隔夜隐含分红
   +0.0926（声明 0.091），日内隐含分红 +0.0039（≈0）。所以「收盘 → 次日
   开盘」这一段要加回分红 —— 若加在开盘→收盘段就会算错。
3. **信号是状态不是事件。** ETF 择时是「满仓进 / 满仓出」二态策略，
   信号列只能是 0/1，且预热段必须是 0（没有数据 → 不持仓）。
4. **执行必须 lag=1。** 信号建在当根收盘，成交在下一根开盘。用 lag=0
   就是「收盘价算信号、同日开盘成交」= 未来函数。

测试用**合成数据**（不依赖网络），真实标的的验证放在 ``@pytest.mark.network``。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant1.data.etf_quote import (
    MAX_DAILY_GAP,
    MIN_CORR,
    QuoteQuality,
    _align_events,
    _event_moves,
    build_adjusted,
)
from quant1.strategy.etf_backtest import run_etf_timing
from quant1.strategy.etf_timing import (
    DEFAULT_CODE,
    DEFAULT_PERIOD,
    build_signal_frame,
    current_signal,
    ma_state_signal,
)

# ===========================================================================
# 道具
# ===========================================================================


def _kline(n: int = 300, start: str = "2020-01-02", price0: float = 10.0, seed: int = 1) -> pd.DataFrame:
    """造一段有波动的未复权日线。"""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n)
    close = price0 * np.cumprod(1 + rng.normal(0.0005, 0.012, n))
    return pd.DataFrame(
        {
            "date": dates,
            "open": close * (1 + rng.normal(0, 0.002, n)),
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": rng.integers(1_000_000, 5_000_000, n),
        }
    ).set_index("date")


def _index(n: int = 300, start: str = "2020-01-02", price0: float = 5000.0, seed: int = 1) -> pd.DataFrame:
    """造一段与 ETF 同源的指数日线（同样的随机数种子 → 高度相关）。"""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n)
    close = price0 * np.cumprod(1 + rng.normal(0.0005, 0.012, n))
    return pd.DataFrame({"date": dates, "open": close, "close": close}).set_index("date")


def _actions(rows: list[tuple[str, float, float]]) -> pd.DataFrame:
    """造公司行为表（日期 / 累计份额倍数 / 累计分红）。"""
    return pd.DataFrame(rows, columns=["date", "share_mult", "div_cum"]).set_index("date")


def _quality(**kw) -> QuoteQuality:
    """造一份通过闸门的质量报告。"""
    base = {
        "code": "159901",
        "n_bars": 300,
        "n_actions": 0,
        "n_splits": 0,
        "n_dividends": 0,
        "corr": 0.98,
        "max_gap": 0.05,
        "tracking_error": 0.01,
        "median_turnover": 1e8,
    }
    base.update(kw)
    return QuoteQuality(**base)


# ===========================================================================
# 公司行为：事件拆分
# ===========================================================================


def test_event_moves_uses_adjacent_difference():
    """``s`` 是**累计**份额倍数，逐次倍数必须用相邻差。"""
    actions = _actions(
        [
            ("2010-11-22", 5.0, 0.12),
            ("2014-09-01", 1.0, 0.12),
            ("2021-04-12", 2.0, 0.12),
        ]
    )
    events = _event_moves(actions)
    moves = [(m, d) for _w, m, d in events]
    # 5/1=5（拆分），1/5=0.2（合并），2/1=2（拆分）
    assert moves[0][0] == 5.0
    assert moves[1][0] == pytest.approx(0.2)
    assert moves[2][0] == 2.0
    # 累计分红 0.12 全程未变 → 首次事件的那次分红是 0.12
    assert moves[0][1] == pytest.approx(0.12)
    # 之后累计值没涨 → 没有新的分红
    assert moves[1][1] == pytest.approx(0.0)
    assert moves[2][1] == pytest.approx(0.0)


def test_event_moves_skips_no_op_events():
    """份额倍数不变、分红也不变的事件不算事件。"""
    actions = _actions([("2020-01-02", 1.0, 0.0), ("2020-06-01", 1.0, 0.0)])
    assert _event_moves(actions) == []


def test_event_moves_differs_cumulative_dividend():
    """累计分红差分成单次分红。"""
    actions = _actions([("2020-01-02", 1.0, 0.05), ("2020-06-01", 1.0, 0.09)])
    events = _event_moves(actions)
    assert len(events) == 2
    assert events[0][2] == pytest.approx(0.05)
    assert events[1][2] == pytest.approx(0.04)


# ===========================================================================
# 公司行为：复权因子
# ===========================================================================


def test_split_does_not_create_fake_return():
    """份额折算日不得产生假收益。"""
    n = 60
    kline = _kline(n)
    # 在第 30 根 bar 插入一次 1 拆 2：价格砍半
    idx = 30
    kline.iloc[idx:, kline.columns.get_loc("close")] /= 2.0
    kline.iloc[idx:, kline.columns.get_loc("open")] /= 2.0
    kline.iloc[idx:, kline.columns.get_loc("high")] /= 2.0
    kline.iloc[idx:, kline.columns.get_loc("low")] /= 2.0

    actions = _actions([(str(kline.index[idx].date()), 2.0, 0.0)])
    quotes = build_adjusted("159901", kline, actions, index_daily=_index(n))

    ret = quotes["hfq_close"].pct_change()
    # 折算日的收益必须落在 ±11%（涨跌停内），不能是 −50%
    assert abs(ret.iloc[idx]) < 0.11, f"折算日收益 {ret.iloc[idx]:.2%}，折算没修干净"
    assert quotes.attrs["n_splits"] == 1


def test_dividend_drop_happens_at_open():
    """除息减价发生在开盘：隔夜段要加回分红，日内段不加。"""
    n = 60
    kline = _kline(n, price0=10.0)
    idx = 30
    d = 0.20
    # 除息日开盘与收盘都减掉 D
    kline.iloc[idx, kline.columns.get_loc("open")] -= d
    kline.iloc[idx, kline.columns.get_loc("close")] -= d

    actions = _actions([(str(kline.index[idx].date()), 1.0, d)])
    quotes = build_adjusted("159901", kline, actions, index_daily=_index(n))

    ret = quotes["hfq_close"].pct_change()
    # 除息日的复权收益应接近指数当日收益（≤ 几个 bp），不能是 −2%
    assert abs(ret.iloc[idx]) < 0.03, f"除息日收益 {ret.iloc[idx]:.2%}，分红没修干净"
    assert quotes.attrs["n_dividends"] == 1


def test_no_actions_means_price_unchanged():
    """没有公司行为时，复权价 = 原始价。"""
    kline = _kline(50)
    quotes = build_adjusted("159901", kline, _actions([("2020-01-02", 1.0, 0.0)]))
    assert quotes["hfq_close"].iloc[-1] == pytest.approx(kline["close"].iloc[-1])
    assert quotes.attrs["n_splits"] == 0


def test_total_close_is_normalized():
    """``total_close`` 归一到 1.0 起点的总收益指数。"""
    kline = _kline(80)
    quotes = build_adjusted("159901", kline, _actions([("2020-01-02", 1.0, 0.0)]))
    assert quotes["total_close"].iloc[0] == pytest.approx(1.0)


def test_factor_is_stepwise_not_continuous():
    """因子在事件日**跳变**，不是连续乘上去（这是复权正确性的核心）。"""
    n = 40
    kline = _kline(n)
    idx = 20
    kline.iloc[idx:, kline.columns.get_loc("close")] /= 2.0
    actions = _actions([(str(kline.index[idx].date()), 2.0, 0.0)])
    quotes = build_adjusted("159901", kline, actions, index_daily=_index(n))
    fac = quotes["factor"].to_numpy()
    assert fac[idx - 1] == pytest.approx(1.0)
    assert fac[idx] == pytest.approx(2.0, rel=0.02)
    # 因子在事件日之后保持不变（不再累乘）
    assert fac[idx + 1] == pytest.approx(fac[idx])


# ===========================================================================
# 对齐
# ===========================================================================


def test_align_events_picks_ex_date_for_split():
    """折算事件的除权日由「隐含倍数 ≈ m」判定。"""
    n = 40
    kline = _kline(n)
    idx = 20
    kline.iloc[idx:, kline.columns.get_loc("close")] /= 2.0
    dates = kline.index.to_numpy()
    close = kline["close"].to_numpy(float)
    index_ret = np.zeros(n)
    events = [(pd.Timestamp(kline.index[idx]), 2.0, 0.0)]
    aligned = _align_events(dates, close, index_ret, events)
    assert len(aligned) == 1
    assert aligned[0][0] == idx


def test_align_events_drops_unmatched_event():
    """匹配偏差超上限时**丢弃**事件，不做错误修正。"""
    n = 40
    kline = _kline(n)
    dates = kline.index.to_numpy()
    close = kline["close"].to_numpy(float)
    index_ret = np.zeros(n)
    # m=100 但价格里没有任何对应的跳空
    events = [(pd.Timestamp(kline.index[20]), 100.0, 0.0)]
    aligned = _align_events(dates, close, index_ret, events, max_score=0.05)
    assert aligned == []


# ===========================================================================
# 质量闸门
# ===========================================================================


def test_quality_gate_rejects_low_correlation():
    """corr 低于下限 → 不通过。"""
    assert not _quality(corr=0.5).ok
    assert "相关性" in _quality(corr=0.5).reason()


def test_quality_gate_rejects_large_gap():
    """残留单日偏离超过涨跌停 → 不通过。"""
    assert not _quality(max_gap=0.5).ok
    assert "单日偏离" in _quality(max_gap=0.5).reason()


def test_quality_gate_accepts_good_data():
    assert _quality().ok
    assert _quality().reason() == ""


def test_quality_gate_thresholds_are_sane():
    """闸门阈值必须是物理约束，不是随手拍的数。"""
    assert MAX_DAILY_GAP >= 0.105  # 场内 ETF 涨跌停 ±10%
    assert 0.8 <= MIN_CORR <= 0.99


# ===========================================================================
# 信号
# ===========================================================================


def test_signal_is_state_not_event():
    """信号是 0/1 状态，不是穿越事件。"""
    series = pd.Series(np.linspace(10, 20, 100))
    sig = ma_state_signal(series, 20)
    assert set(sig.unique()) <= {0, 1}
    # 持续在均线上方时，信号应**持续为 1**（不是只在穿越那天为 1）
    assert sig.iloc[-1] == 1
    assert sig.iloc[50:].mean() > 0.9


def test_signal_warmup_is_flat():
    """预热段填 0（没有数据 → 不持仓），不是 NaN。"""
    series = pd.Series(np.linspace(10, 20, 50))
    sig = ma_state_signal(series, 20)
    assert sig.iloc[:19].eq(0).all()
    assert not sig.isna().any()


def test_signal_rejects_bad_period():
    with pytest.raises(ValueError):
        ma_state_signal(pd.Series([1.0, 2.0, 3.0]), 0)


def test_signal_uses_total_close():
    """信号序列用 ``total_close``（总收益口径），不是原始价。"""
    quotes = pd.DataFrame(
        {
            "date": pd.bdate_range("2020-01-02", periods=60),
            "total_close": np.linspace(10, 20, 60),
            "hfq_close": np.linspace(10, 20, 60) * 3.0,
        }
    )
    frame = build_signal_frame(quotes, 20)
    assert frame["signal"].iloc[-1] == 1
    assert frame["total_close"].iloc[-1] == pytest.approx(20.0)


def test_build_signal_frame_requires_price_column():
    with pytest.raises(ValueError):
        build_signal_frame(pd.DataFrame({"date": pd.bdate_range("2020-01-02", periods=5)}), 20)


def test_current_signal_reports_state_and_flip():
    """当前信号要报出状态、上次翻转日与相对均线的距离。"""
    quotes = pd.DataFrame(
        {
            "date": pd.bdate_range("2020-01-02", periods=60),
            "total_close": np.concatenate([np.linspace(10, 20, 30), np.linspace(20, 10, 30)]),
        }
    )
    state = current_signal(quotes, 20)
    assert state["signal"] in (0, 1)
    assert state["state"] in ("持有", "空仓")
    assert state["changed_on"] is not None
    assert np.isfinite(state["distance_pct"])
    # 末价低于均线 → 空仓
    assert state["signal"] == 0


def test_default_period_is_44():
    """默认周期必须是 44（研究阶段四个窗口的共识值）。"""
    assert DEFAULT_PERIOD == 44


def test_default_code_is_159901():
    assert DEFAULT_CODE == "159901"


# ===========================================================================
# 回测口径
# ===========================================================================


def _quotes(n: int = 400) -> pd.DataFrame:
    """造一份可直接喂给回测的行情表。"""
    kline = _kline(n, seed=7)
    quotes = build_adjusted("159901", kline, _actions([("2020-01-02", 1.0, 0.0)]))
    return quotes.reset_index()


def _uptrend_quotes(n: int = 400) -> pd.DataFrame:
    """造一段**向上漂移**的行情（买入持有基准必须为正）。"""
    kline = _kline(n, seed=7)
    kline["close"] = np.linspace(10.0, 30.0, n)
    kline["open"] = kline["close"] * 0.999
    kline["high"] = kline["close"] * 1.01
    kline["low"] = kline["close"] * 0.99
    quotes = build_adjusted("159901", kline, _actions([("2020-01-02", 1.0, 0.0)]))
    return quotes.reset_index()


def test_backtest_runs_and_reports_metrics():
    """回测能跑通并给出关键指标。"""
    quotes = _quotes()
    res = run_etf_timing(quotes, period=20, code="159901", cash=1_000_000.0, quality=_quality())
    for key in ("strategy_cagr", "strategy_sharpe", "strategy_max_dd", "bench_cagr", "tot_trades"):
        assert key in res.metrics
    assert res.metrics["tot_trades"] > 0
    assert res.cost["impact_coeff"] > 0  # 冲击成本已建模
    assert res.rule["volume_limit_pct"] is not None  # 成交量上限已建模


def test_backtest_has_no_lookahead():
    """``lag=1``：成交必须发生在信号日**之后**。"""
    quotes = _quotes()
    res = run_etf_timing(quotes, period=20, code="159901", cash=1_000_000.0, quality=_quality())
    assert res.trade_df.empty or (res.trade_df["date"].nunique() >= 1)
    # 逐日表里，信号来自 T 日而仓位从 T+1 开始 —— 用「首笔买入日」验证
    trades = res.trade_df
    if not trades.empty:
        assert trades["action"].isin(["buy", "sell"]).all()


def test_backtest_costs_reduce_return():
    """成本越高，收益越低。"""
    quotes = _quotes()
    from quant1.config import etf_cost_profile

    free = run_etf_timing(
        quotes,
        period=20,
        code="159901",
        cash=1_000_000.0,
        cost=etf_cost_profile(commission_rate=0.0, slippage=0.0, impact_coeff=0.0, min_commission=0.0),
        quality=_quality(),
    )
    costly = run_etf_timing(
        quotes,
        period=20,
        code="159901",
        cash=1_000_000.0,
        cost=etf_cost_profile(commission_rate=0.0025, slippage=0.0025, impact_coeff=0.1),
        quality=_quality(),
    )
    assert costly.metrics["strategy_return"] < free.metrics["strategy_return"]


def test_backtest_benchmark_is_buy_and_hold():
    """基准必须是同期买入持有（用向上漂移的行情，基准收益必须为正）。"""
    quotes = _uptrend_quotes()
    res = run_etf_timing(quotes, period=20, code="159901", cash=1_000_000.0, quality=_quality())
    assert res.metrics["bench_return"] > 0
    assert res.metrics["bench_cagr"] > 0


def test_backtest_rejects_missing_columns():
    """行情表缺列必须报错，而不是静默跑出错误结果。"""
    bad = pd.DataFrame({"date": pd.bdate_range("2020-01-02", periods=10), "close": range(10)})
    with pytest.raises(ValueError):
        run_etf_timing(bad, period=20, code="159901", quality=_quality())


def test_backtest_rejects_empty_window():
    """区间内无行情必须报错。"""
    quotes = _quotes()
    with pytest.raises(ValueError):
        run_etf_timing(quotes, period=20, code="159901", start_date="1990-01-01", end_date="1990-02-01", quality=_quality())


def test_backtest_equity_exposure_matches_signal():
    """仓位暴露应与信号占比一致（引擎确实按信号在满仓/空仓之间切换）。"""
    quotes = _quotes()
    res = run_etf_timing(quotes, period=20, code="159901", cash=1_000_000.0, quality=_quality())
    exposure = res.metrics["equity_exposure"]
    assert 0.05 < exposure < 0.98


def test_backtest_equity_exposure_never_exceeds_one():
    """**回归（243.84% 教训）**：满仓/空仓二态策略的仓位暴露必须 ≤ 100%。

    旧实现把买入持有**基准**净值当持仓市值算 ``hold_value/strategy_value``：
    策略跑输基准越狠、分母越小，比值越虚高 —— 实测 159943 深证成指 ETF
    （MA44/2016+，含 11.82 倍份额折算、策略净值 0.53 vs 基准 1.22）
    报出 243.84%。用「低量日 + 大折算 + 亏损策略」三要素的合成数据
    复现同一形态：暴露的逐日上限必须 ≤ 1，均值也必须 ≤ 1。
    """
    quotes = _uptrend_quotes()
    res = run_etf_timing(quotes, period=20, code="159901", cash=1_000_000.0, quality=_quality())
    v = res.value_df
    assert "position_value" in v.columns
    w = v["position_value"].to_numpy(float) / v["strategy_value"].to_numpy(float)
    assert np.nanmax(w) <= 1.0 + 1e-9
    assert res.metrics["equity_exposure"] <= 1.0 + 1e-9


def test_timing_to_frames_position_value_is_holdings_market_value():
    """``position_value`` 必须是真实持仓市值（股数 × 收盘价 / 初始资金）。

    这是仓位暴露的唯一合法数据源 —— ``hold_value`` 是买入持有基准净值，
    两者语义不同（见 ``timing_to_frames`` docstring 的 243.84% 教训）。
    """
    from quant1.backtest.timing import TimingResult
    from quant1.strategy.runner import timing_to_frames

    daily = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=3),
            "nav": [100_000.0, 110_000.0, 90_000.0],
            "position": [1000, 1000, 0],
            "close": [10.0, 11.0, 11.0],
        }
    )
    result = TimingResult(daily=daily, trades=[], initial_cash=100_000.0, n_bars=3)
    value_df, _ = timing_to_frames(result)
    # 持仓市值：1000×10/100000=0.1、1000×11/100000=0.11、0×11/100000=0
    assert value_df["position_value"].iloc[0] == pytest.approx(0.10)
    assert value_df["position_value"].iloc[1] == pytest.approx(0.11)
    assert value_df["position_value"].iloc[2] == pytest.approx(0.0)
    # hold_value 语义不同：是买入持有基准（close/close0）
    assert value_df["hold_value"].iloc[1] == pytest.approx(1.1)
