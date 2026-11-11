"""P3 组合层：信号 lag、同日切换、无杠杆、两腿相加。

这一层最容易静默出错的四件事
----------------------------
1. **执行信号必须是状态信号下移一格。** T 日收盘知道 159943 的 MA44 状态，
   成交发生在 T+1 开盘。用当天信号当天成交就是未来函数。
2. **切换必须发生在执行日的开盘。** 旧腿卖出与新腿买入在同一天完成
   （ETF T+0），不在信号日、也不拖到再下一天。
3. **两腿独立记账、不做再平衡。** 组合净值必须是两条腿绝对市值的和；
   任何一腿都不能超过自身净值（无杠杆）。
4. **成交量上限是硬约束。** 合成数据给足成交量，只验证账本恒等式；
   容量约束的真实数字来自 ``scripts/etf_portfolio_switch.py`` 实跑。

测试用**合成数据**，不依赖网络。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts.etf_portfolio_switch import (
    OFFENSIVE_CODE,
    build_exec_signal,
    combine_results,
    run_buy_hold,
    run_switch,
)


def _frame(dates: pd.DatetimeIndex, price: float, volume: float = 1e9) -> pd.DataFrame:
    """造一条可成交的行情腿（开盘=收盘，成交量给足）。"""
    close = pd.Series(float(price), index=dates, dtype=float)
    return pd.DataFrame(
        {
            "open": close.copy(),
            "close": close,
            "prev_close": close.shift(1).fillna(close.iloc[0]),
            "volume": float(volume),
        }
    )


def _aligned(dates: pd.DatetimeIndex, defensive: float = 10.0, offensive: float = 20.0) -> dict[str, pd.DataFrame]:
    """造对齐后的两腿行情。"""
    return {
        "512890": _frame(dates, defensive),
        "159943": _frame(dates, offensive),
    }


# ===========================================================================
# 信号 lag
# ===========================================================================


def test_exec_signal_is_state_shifted_by_one_bar():
    """执行信号 = 状态信号 ``shift(1)``；翻转日必须晚一天。"""
    dates = pd.bdate_range("2020-01-02", periods=70)
    total_close = np.concatenate([np.full(50, 100.0), np.full(20, 200.0)])
    quotes = pd.DataFrame({"total_close": total_close}, index=dates)
    quotes.index.name = "date"
    frames = {OFFENSIVE_CODE: quotes}

    state, exec_signal = build_exec_signal(frames, dates)

    flip = dates[50]
    previous = dates[49]
    assert state.loc[previous] == 0
    assert state.loc[flip] == 1
    # T 日知道状态，T+1 才执行
    assert exec_signal.loc[flip] == 0
    assert exec_signal.loc[dates[51]] == 1
    pd.testing.assert_series_equal(exec_signal, state.shift(1).fillna(0).astype(int), check_names=False)


# ===========================================================================
# 同日切换：卖出旧腿 → 买入新腿，都发生在执行日开盘
# ===========================================================================


def test_switch_executes_on_signal_day_open():
    """``exec_signal`` 在 D 日为 1 时，D 日开盘就完成换腿。"""
    dates = pd.bdate_range("2020-01-02", periods=6)
    aligned = _aligned(dates)
    signal = pd.Series([0, 0, 1, 1, 0, 0], index=dates)

    result = run_switch("512890", OFFENSIVE_CODE, signal, 300_000.0, dates, aligned, "test")

    trades = [(row.date, row.action) for row in result.trade_df.itertuples()]
    assert trades == [
        (dates[0], "buy"),
        (dates[2], "sell"),
        (dates[2], "buy"),
        (dates[4], "sell"),
        (dates[4], "buy"),
    ]
    # 成交价含滑点：只验证方向与量级，不把成本公式复制进测试。
    prices = result.trade_df["price"].to_numpy()
    np.testing.assert_allclose(prices, [10.0, 10.0, 20.0, 20.0, 10.0], rtol=1e-3)
    assert result.switch_count == 2
    # 没有空仓日：旧腿卖出与新腿买入在同一天完成
    assert result.days_cash == 0
    assert result.days_offense == 2
    assert result.days_defense == 4


def test_switch_sells_before_buying_so_cash_never_negative():
    """同日切换的现金顺序必须是「先卖后买」，账本不能透支。"""
    dates = pd.bdate_range("2020-01-02", periods=4)
    aligned = _aligned(dates)
    signal = pd.Series([0, 1, 1, 0], index=dates)

    # run_switch 内部在每次买入后断言现金 ≥ 0；这里只需确认它能跑完。
    result = run_switch("512890", OFFENSIVE_CODE, signal, 300_000.0, dates, aligned, "test")
    assert not result.trade_df.empty
    assert result.value_df["strategy_value"].notna().all()


# ===========================================================================
# 无杠杆与两腿相加
# ===========================================================================


def test_position_never_exceeds_nav():
    """上涨行情里仓位/净值也必须 ≤100%（不做再平衡、不透支）。"""
    dates = pd.bdate_range("2020-01-02", periods=80)
    prices = 10.0 * np.cumprod(np.full(80, 1.005))
    close = pd.Series(prices, index=dates)
    aligned = {
        "512890": pd.DataFrame({"open": close, "close": close, "prev_close": close.shift(1).fillna(close.iloc[0]), "volume": 1e9}),
        "159943": pd.DataFrame({"open": close, "close": close, "prev_close": close.shift(1).fillna(close.iloc[0]), "volume": 1e9}),
    }
    signal = pd.Series(np.ones(len(dates), dtype=int), index=dates)

    result = run_switch("512890", OFFENSIVE_CODE, signal, 300_000.0, dates, aligned, "test")
    weight = result.value_df["position_value"] / result.value_df["strategy_value"]
    assert weight.max() <= 1.0 + 1e-12
    assert weight.min() >= 0.0


def test_combine_results_adds_legs_without_rebalancing():
    """组合净值 = 两条腿绝对市值之和 / 总资金，不按固定权重重置。"""
    dates = pd.bdate_range("2020-01-02", periods=40)
    rise = 10.0 * np.cumprod(np.full(40, 1.003))
    flat = np.full(40, 20.0)
    aligned = {
        "512890": _frame(dates, 10.0),
        "159943": _frame(dates, 20.0),
    }
    aligned["512890"]["close"] = rise
    aligned["512890"]["open"] = rise
    aligned["512890"]["prev_close"] = pd.Series(rise, index=dates).shift(1).fillna(rise[0])
    aligned["159943"]["close"] = flat

    us = run_buy_hold("512890", 700_000.0, dates, aligned, "us")
    sleeve = run_buy_hold("512890", 300_000.0, dates, aligned, "sleeve")
    combo = combine_results("combo", [us, sleeve], 1_000_000.0)

    expected = (us.value_df["strategy_value"] * 700_000.0 + sleeve.value_df["strategy_value"] * 300_000.0) / 1_000_000.0
    pd.testing.assert_series_equal(combo.value_df["strategy_value"], expected, check_names=False)
    # 期末权重已经漂移：不做 70/30 再平衡
    assert combo.value_df["strategy_value"].iloc[-1] == pytest.approx(expected.iloc[-1])
