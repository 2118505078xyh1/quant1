"""策略信号生成：布尔列、无未来函数、warmup 裁剪、不改输入。

对应旧项目 ``tests/test_strategy_signals.py``（43 个测试）。新项目此前只覆盖了
「信号是布尔列」一条（``test_strategy_metrics.py``），其余断言没有等价测试。

四条容易静默出错的契约
----------------------
1. **信号列必须是 ``bool``**，不是 ``0/1`` 或 ``NaN`` —— 下游 ``&`` / ``|``
   混用会让 ``NaN`` 传染，整条信号消失；
2. **无未来函数**：第 ``t`` 根 bar 的信号只能用 ``<= t-1`` 的数据。本项目统一
   把指标建在 ``pre_close = close.shift(1)`` 上；
3. **warmup 要裁掉**：前 ``period`` 根 bar 指标是 ``NaN``，不裁会让下游分不清
   「指标还没算出来」和「算出来了但没触发」—— 这两者在持仓推进上语义不同；
4. **不得修改调用方的 frame** —— 回测里同一个 frame 会被多个策略复用。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant1.strategy import classic as CL

# ===========================================================================
# 道具
# ===========================================================================


def _frame(n: int = 300, seed: int = 42, trend: float = 0.05) -> pd.DataFrame:
    """造一段有趋势有波动的行情（含 hfq 列，策略默认用复权价）。"""
    rng = np.random.default_rng(seed)
    close = 10.0 + np.arange(n) * trend + np.cumsum(rng.normal(0, 0.15, n))
    close = np.maximum(close, 1.0)
    return pd.DataFrame(
        {
            "date": pd.bdate_range("2022-01-03", periods=n),
            "code": "000001",
            "open": close * 0.999,
            "high": close * 1.02,
            "low": close * 0.98,
            "close": close,
            "volume": rng.integers(10_000, 50_000, n),
            "hfq_open": close * 0.999,
            "hfq_high": close * 1.02,
            "hfq_low": close * 0.98,
            "hfq_close": close,
        }
    )


def _swing_frame(n: int = 400) -> pd.DataFrame:
    """明确的上涨-下跌-上涨，保证双向信号都会出现。"""
    seg = n // 4
    close = np.r_[np.linspace(10, 20, seg), np.linspace(20, 11, seg), np.linspace(11, 25, seg), np.linspace(25, 24, n - 3 * seg)]
    return pd.DataFrame(
        {
            "date": pd.bdate_range("2022-01-03", periods=n),
            "code": "000001",
            "open": close,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": np.full(n, 10_000),
            "hfq_open": close,
            "hfq_high": close * 1.01,
            "hfq_low": close * 0.99,
            "hfq_close": close,
        }
    )


#: 策略名 -> (类, 参数)。
STRATEGIES: dict[str, tuple[type, dict]] = {
    "单均线策略": (CL.SMACross, {"period": 20}),
    "双均线策略": (CL.DMACross, {"short_period": 5, "long_period": 30}),
    "唐奇安通道策略": (CL.DonchianBreakout, {"period": 20}),
    "布林带策略": (CL.BollBreakout, {"period": 20, "mult": 2.0}),
    "MACD策略": (CL.MACDCross, {"fast": 12, "slow": 26, "signal": 9}),
}

NAMES = list(STRATEGIES)


def _signal(name: str, frame: pd.DataFrame) -> pd.DataFrame:
    """按策略名生成信号表。"""
    cls, params = STRATEGIES[name]
    return cls(frame, dict(params)).generate_signal()


# ===========================================================================
# 布尔列契约
# ===========================================================================


@pytest.mark.parametrize("name", NAMES)
def test_signals_are_boolean_columns(name: str) -> None:
    """**信号列必须是 ``bool``，不是 ``0/1`` 或 ``NaN``。**

    ``NaN`` 参与 ``&`` / ``|`` 会传染，让整条信号消失且不报错。
    """
    sig = _signal(name, _frame())
    assert "buy" in sig.columns and "sell" in sig.columns
    assert sig["buy"].dtype == bool, f"{name} 的 buy 不是 bool（{sig['buy'].dtype}）"
    assert sig["sell"].dtype == bool, f"{name} 的 sell 不是 bool（{sig['sell'].dtype}）"


@pytest.mark.parametrize("name", NAMES)
def test_signals_have_no_nan(name: str) -> None:
    """信号表不能有 ``NaN``。"""
    sig = _signal(name, _frame())
    assert not sig[["buy", "sell"]].isna().any().any()


@pytest.mark.parametrize("name", NAMES)
def test_signals_produce_both_directions(name: str) -> None:
    """在明确的涨-跌-涨行情上，买卖两个方向都要出现。

    只有一个方向的策略在「买不到」或「卖不掉」时不会有任何提示，
    表现为「净值一动不动」而不是报错。
    """
    sig = _signal(name, _swing_frame(400))
    assert sig["buy"].any(), f"{name} 从未产生买入信号"
    assert sig["sell"].any(), f"{name} 从未产生卖出信号"


@pytest.mark.parametrize("name", NAMES)
def test_signals_are_events_not_states(name: str) -> None:
    """**信号是「事件」不是「状态」** —— 买点数量应远小于 bar 数。

    若 ``buy`` 数量接近 bar 数，说明信号写成了「是否满足条件」的状态，
    下游 ``buy.cumsum()`` 会每次重复加仓。
    """
    sig = _signal(name, _frame(600))
    assert sig["buy"].sum() < len(sig) * 0.2, f"{name} 的买点数 {sig['buy'].sum()}/{len(sig)} 太多，可能是状态"


# ===========================================================================
# 无未来函数
# ===========================================================================


@pytest.mark.parametrize("name", NAMES)
def test_signals_have_no_lookahead(name: str) -> None:
    """**无未来函数**：只用历史数据算出的信号，截短后必须逐位相同。

    做法：对完整 frame 算一遍，再把 frame 截到前 200 行算一遍。前 200 行的
    信号必须完全相同 —— 若不同，说明用到了未来数据。

    （本项目把指标统一建在 ``pre_close = close.shift(1)`` 上，这是正确性
    要求：用当根 ``close`` 算指标、当根成交就是最典型的未来函数。）
    """
    frame = _frame(300)
    k = 200
    full = _signal(name, frame)
    part = _signal(name, frame.iloc[:k].copy())
    for col in ("buy", "sell"):
        a = full[col].to_numpy()
        b = part[col].to_numpy()
        n = min(len(a), len(b))
        assert np.array_equal(a[:n], b[:n]), f"{name} 的 {col} 用到了未来数据"


@pytest.mark.parametrize("name", NAMES)
def test_indicators_built_on_pre_close(name: str) -> None:
    """指标必须建在 ``pre_close`` 上，且 ``pre_close == close.shift(1)``。"""
    frame = _frame(300)
    sig = _signal(name, frame)
    assert "pre_close" in sig.columns
    assert np.allclose(sig["pre_close"].to_numpy()[1:], sig["close"].to_numpy()[:-1])


@pytest.mark.parametrize("name", NAMES)
def test_signals_do_not_mutate_input(name: str) -> None:
    """**不得修改调用方的 frame** —— 回测里同一 frame 会被多个策略复用。"""
    frame = _frame(200)
    before = frame.copy()
    _signal(name, frame)
    pd.testing.assert_frame_equal(frame, before)


# ===========================================================================
# warmup 裁剪
# ===========================================================================


@pytest.mark.parametrize("name", NAMES)
def test_signals_trim_warmup(name: str) -> None:
    """**warmup 段要裁掉**，不能留下「指标是 NaN 但信号是 False」的行。

    保留那些行会让下游分不清「指标还没算出来」和「算出来了但没触发」，
    而这两者在「持仓状态推进」上的语义完全不同。
    """
    frame = _frame(300)
    sig = _signal(name, frame)
    assert len(sig) < len(frame), f"{name} 没裁 warmup（{len(sig)} == {len(frame)}）"
    assert not sig.isna().any().any(), f"{name} 裁剪后仍有 NaN"


def test_sma_warmup_length_equals_period() -> None:
    """单均线：裁掉的行数等于 ``period``。"""
    frame = _frame(300)
    for period in (5, 20, 60):
        sig = CL.SMACross(frame, {"period": period}).generate_signal()
        assert len(frame) - len(sig) == period, f"period={period} 裁掉 {len(frame) - len(sig)} 行"


@pytest.mark.parametrize("name", NAMES)
def test_tiny_input_does_not_crash(name: str) -> None:
    """样本极短时**不抛异常**（结果可以为空，也可以有信号）。

    注意 MACD 用 EMA，不需要满窗口就能算出值 —— 10 根 bar 上它确实会产
    信号。这不是 bug，是 EMA 的性质；写死「必须为空」会把它误判成问题。
    """
    sig = _signal(name, _frame(10))
    assert isinstance(sig, pd.DataFrame)
    assert {"buy", "sell"} <= set(sig.columns)


# ===========================================================================
# 参数语义
# ===========================================================================


def test_bollinger_wider_mult_triggers_fewer_breakouts() -> None:
    """**带宽倍数越大，突破信号越少。**

    这条能抓住「mult 只影响了画图、没进信号」这类静默 bug ——
    信号数量完全不变，而图上轨道明明变宽了。
    """
    frame = _swing_frame(400)
    narrow = CL.BollBreakout(frame, {"period": 20, "mult": 1.0}).generate_signal()
    wide = CL.BollBreakout(frame, {"period": 20, "mult": 3.0}).generate_signal()
    assert narrow["buy"].sum() > wide["buy"].sum(), "mult 放宽后买点没减少，说明参数没进信号"
    assert narrow["sell"].sum() >= wide["sell"].sum()


def test_donchian_shorter_period_triggers_more() -> None:
    """唐奇安周期越短，突破越容易触发。"""
    frame = _swing_frame(400)
    short = CL.DonchianBreakout(frame, {"period": 10}).generate_signal()
    long = CL.DonchianBreakout(frame, {"period": 60}).generate_signal()
    assert short["buy"].sum() >= long["buy"].sum()


def test_dma_requires_short_below_long() -> None:
    """双均线：快线周期必须严格小于慢线。"""
    with pytest.raises(ValueError, match="必须小于"):
        CL.DMACross(_frame(200), {"short_period": 30, "long_period": 5}).generate_signal()


def test_macd_fast_below_slow() -> None:
    """MACD：快线周期必须严格小于慢线。"""
    with pytest.raises(ValueError, match="必须小于"):
        CL.MACDCross(_frame(200), {"fast": 26, "slow": 12}).generate_signal()


def test_positive_period_required() -> None:
    """周期必须为正。"""
    for cls, key in ((CL.SMACross, "period"), (CL.DonchianBreakout, "period")):
        with pytest.raises(ValueError):
            cls(_frame(200), {key: 0}).generate_signal()


# ===========================================================================
# breakout_signals 纯函数
# ===========================================================================


def test_breakout_signals_are_boolean() -> None:
    """``breakout_signals`` 输出两个布尔序列。"""
    frame = _swing_frame(200)
    buy, sell = CL.breakout_signals(frame["hfq_close"], upper=frame["hfq_high"].shift(1), lower=frame["hfq_low"].shift(1))
    assert buy.dtype == bool and sell.dtype == bool


def test_breakout_signals_do_not_mutate_input() -> None:
    """纯函数不改输入。"""
    frame = _swing_frame(200)
    before = frame.copy()
    CL.breakout_signals(frame["hfq_close"], upper=frame["hfq_high"].shift(1), lower=frame["hfq_low"].shift(1))
    pd.testing.assert_frame_equal(frame, before)


def test_two_state_events_is_alternating() -> None:
    """``_two_state_events`` 把**三态**序列（``+1``/``-1``/``NaN``）转成交叉事件。

    连续多个 ``+1`` 只应产生一个 buy（已经在场了不再买）。
    """
    state = pd.Series([-1.0, 1.0, 1.0, 1.0, -1.0, -1.0, 1.0, -1.0])
    buy, sell = CL._two_state_events(state)
    assert list(buy.astype(int)) == [0, 1, 0, 0, 0, 0, 1, 0]
    assert list(sell.astype(int)) == [0, 0, 0, 0, 1, 0, 0, 1]


def test_two_state_events_fills_nan() -> None:
    """``NaN``（几乎相等）继承上一个明确状态，不产生额外事件。"""
    state = pd.Series([-1.0, np.nan, np.nan, 1.0, np.nan, -1.0])
    buy, sell = CL._two_state_events(state)
    assert list(buy.astype(int)) == [0, 0, 0, 1, 0, 0]
    assert list(sell.astype(int)) == [0, 0, 0, 0, 0, 1]


def test_two_state_events_first_row_never_triggers() -> None:
    """首行既非「上方」也非「下方」，不凭空触发信号。"""
    buy, sell = CL._two_state_events(pd.Series([1.0, -1.0]))
    assert not buy.iloc[0]


# ===========================================================================
# prepare_price_frame
# ===========================================================================


def test_prepare_price_frame_requires_adjusted() -> None:
    """**缺复权列时抛错，不静默退回原始价。**

    静默退回会让「以为在跑复权口径」的用户拿到不复权结果，系统性低估 40+ pp。
    """
    frame = _frame(100).drop(columns=["hfq_open", "hfq_high", "hfq_low", "hfq_close"])
    with pytest.raises(ValueError):
        CL.prepare_price_frame(frame)


def test_prepare_price_frame_keeps_only_ohlc() -> None:
    """只保留 OHLC 列，后续 ``shift``/``rolling`` 不会污染调用方原表。

    **本函数不排序** —— 排序由调用方（``runner``）负责。在这里顺手排序
    会让「输入本来乱序」的问题被悄悄掩盖掉（真相是取数 SQL 少了
    ``ORDER BY date``）。
    """
    frame = _frame(100)
    frame["junk"] = 1
    out = CL.prepare_price_frame(frame)
    assert "junk" not in out.columns
    assert set(CL.OHLC_COLUMNS) <= set(out.columns)


def test_prepare_price_frame_does_not_mutate_input() -> None:
    """不改输入。"""
    frame = _frame(100)
    before = frame.copy()
    CL.prepare_price_frame(frame)
    pd.testing.assert_frame_equal(frame, before)


def test_prepare_price_frame_rejects_negative_adjusted() -> None:
    """复权价出现非正值时抛错（除权数据损坏的信号）。"""
    frame = _frame(100)
    frame.loc[5, "hfq_close"] = -1.0
    with pytest.raises(ValueError):
        CL.prepare_price_frame(frame)


# ===========================================================================
# 注册表
# ===========================================================================


@pytest.mark.parametrize(
    ("short", "cls"),
    [("sma", CL.SMACross), ("dma", CL.DMACross), ("donchian", CL.DonchianBreakout), ("boll", CL.BollBreakout), ("macd", CL.MACDCross)],
)
def test_strategy_registered(short: str, cls: type) -> None:
    """5 个经典策略都能按**短名**取到（``sma``/``dma``/``donchian``/``boll``/``macd``）。

    注意 ``classic.get`` 的键是短名不是中文名 —— 中文名在
    ``strategy.runner`` 的注册表里（那是给 UI 用的展示名）。
    """
    assert CL.get(short) is cls


def test_strategy_defaults_documented() -> None:
    """默认参数就是旧项目文档里写的值（布林带 ``mult`` 是 2.0 不是 20）。"""
    assert CL.SMACross.DEFAULT_PARAMS == {"period": 20}
    assert CL.DMACross.DEFAULT_PARAMS == {"short_period": 2, "long_period": 23}
    assert CL.DonchianBreakout.DEFAULT_PARAMS == {"period": 20}
    assert CL.BollBreakout.DEFAULT_PARAMS == {"period": 20, "mult": 2.0}
    assert CL.MACDCross.DEFAULT_PARAMS == {"fast": 12, "slow": 26, "signal": 9}


def test_unknown_strategy_raises() -> None:
    """未知策略名报错。"""
    with pytest.raises(KeyError):
        CL.get("不存在的策略")


def test_n_signals_reports_counts() -> None:
    """``n_signals`` 给出买卖数量（诊断用）。"""
    strat = CL.SMACross(_frame(300), {"period": 20})
    got = strat.n_signals()
    assert set(got) == {"buy", "sell"}
    assert got["buy"] > 0 and got["sell"] > 0
