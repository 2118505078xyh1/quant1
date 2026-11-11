"""再平衡扩展：执行日、目标权重、部分卖出、切换与再平衡同日。

测试用合成数据，不依赖网络。真实数字来自
``scripts/etf_portfolio_rebalance.py`` 实跑。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant1.config import etf_cost_profile, etf_exchange_rule
from quant1.engine.exchange import Exchange
from scripts.etf_portfolio_rebalance import rebalance_legs, run_rebalanced
from scripts.etf_portfolio_switch import (
    DEFENSIVE_CODE,
    OFFENSIVE_CODE,
    US_CODE,
    Book,
    align_frames,
)


def _frame(dates: pd.DatetimeIndex, prices: np.ndarray, volume: float = 1e9) -> pd.DataFrame:
    """造一条可成交的行情腿（开盘=收盘，成交量给足）。"""
    close = pd.Series(prices, index=dates, dtype=float)
    return pd.DataFrame(
        {
            "open": close.copy(),
            "close": close,
            "prev_close": close.shift(1).fillna(close.iloc[0]),
            "volume": float(volume),
        }
    )


def _aligned(dates: pd.DatetimeIndex, us_growth: float = 0.001) -> dict[str, pd.DataFrame]:
    """纳指腿上涨、A 股两腿走平；用于制造 70/30 漂移。"""
    us = 2.0 * np.cumprod(np.full(len(dates), 1.0 + us_growth))
    flat = np.ones(len(dates))
    return {
        US_CODE: _frame(dates, us),
        DEFENSIVE_CODE: _frame(dates, flat),
        OFFENSIVE_CODE: _frame(dates, 2.0 * flat),
    }


def _new_book(cash: float) -> Book:
    """独立账本（每个 Book 一套撮合器）。"""
    return Book(Exchange(rule=etf_exchange_rule(), cost=etf_cost_profile()), cash)


def test_first_rebalance_is_on_period_day_open_and_converges():
    """首次再平衡必须在第 ``period`` 个交易日，且把权重拉回 70/30。"""
    dates = pd.bdate_range("2020-01-02", periods=200)
    aligned = _aligned(dates)
    signal = pd.Series(np.zeros(len(dates), dtype=int), index=dates)

    result, log = run_rebalanced(False, 126, dates, aligned, signal, "test")

    assert log, "权重已明显漂移，应该触发再平衡"
    date, status, before, after = log[0]
    assert date == dates[126]
    assert status == "ok"
    assert before is not None and after is not None
    assert before[0] > 0.705, f"再平衡前纳指权重应超配，实际 {before[0]:.4f}"
    assert after[0] == pytest.approx(0.70, abs=0.01)
    assert after[1] == pytest.approx(0.30, abs=0.01)
    assert result.rebalance_count == len(log)
    # 再平衡日必须有成交；首次建仓在 dates[0]，所以总数 > 2。
    assert len(result.trade_df) > 2


def test_rebalance_never_uses_leverage():
    """再平衡后持仓市值不能超过组合净值。"""
    dates = pd.bdate_range("2020-01-02", periods=200)
    aligned = _aligned(dates)
    signal = pd.Series(np.zeros(len(dates), dtype=int), index=dates)

    result, _ = run_rebalanced(False, 126, dates, aligned, signal, "test")
    strategy = result.value_df["strategy_value"].to_numpy()
    position = result.value_df["position_value"].to_numpy()
    assert (position <= strategy + 1e-9).all()
    assert (strategy > 0).all()


def test_within_tolerance_skips_trade():
    """偏离不到 0.5% 时不交易，状态记为 ``within tolerance``。"""
    dates = pd.bdate_range("2020-01-02", periods=140)
    aligned = _aligned(dates, us_growth=0.0)  # 两腿都不动，权重恒为 70/30
    signal = pd.Series(np.zeros(len(dates), dtype=int), index=dates)

    result, log = run_rebalanced(False, 126, dates, aligned, signal, "test")

    assert len(log) == 1
    assert log[0][1] == "within tolerance"
    assert log[0][2] == pytest.approx(log[0][3])  # before == after
    assert result.rebalance_count == 1


def test_sell_amount_partial_fill_keeps_remaining_shares():
    """成交量上限导致卖不完时，剩余股数必须留在账本里。"""
    dates = pd.bdate_range("2020-01-02", periods=2)
    aligned = {
        DEFENSIVE_CODE: _frame(dates, np.ones(len(dates)), volume=1000.0),
    }
    book = _new_book(0.0)
    book.shares[DEFENSIVE_CODE] = 1000
    book.cost_basis[DEFENSIVE_CODE] = 1000.0

    remaining = book.sell_amount(DEFENSIVE_CODE, float("inf"), dates[1], aligned)

    # 成交量上限 10% = 100 股；剩下的 900 股不能被丢弃。
    assert remaining == 900
    assert book.shares[DEFENSIVE_CODE] == 900
    assert book.partial_sell_days == 1
    assert book.sell_capped == 1
    assert book.cash > 0


def test_sell_amount_does_not_sell_more_than_requested():
    """按金额卖出时，成交金额不能明显超过请求金额。"""
    dates = pd.bdate_range("2020-01-02", periods=2)
    aligned = {DEFENSIVE_CODE: _frame(dates, np.ones(len(dates)))}
    book = _new_book(0.0)
    book.shares[DEFENSIVE_CODE] = 10_000
    book.cost_basis[DEFENSIVE_CODE] = 10_000.0

    remaining = book.sell_amount(DEFENSIVE_CODE, 1_500.0, dates[1], aligned)

    sold = 10_000 - remaining
    assert sold == 1_500  # 价格为 1 元，1500 元正好 15 手
    assert book.cash == pytest.approx(1_500.0 - 5.0, abs=1.0)  # 扣最低佣金


def test_switch_then_rebalance_same_day():
    """切换与再平衡同日：先完成切换，再按新持仓做再平衡。"""
    dates = pd.bdate_range("2020-01-02", periods=140)
    aligned = _aligned(dates)
    signal = pd.Series(np.zeros(len(dates), dtype=int), index=dates)
    signal.loc[dates[126] :] = 1  # 执行信号：第 126 天开盘切到 159943

    result, log = run_rebalanced(True, 126, dates, aligned, signal, "test")

    assert result.switch_count == 1
    assert len(log) == 1
    date, status, _before, after = log[0]
    assert date == dates[126]
    assert status == "ok", "切换应在再平衡前完成，不能是 skipped"
    assert after is not None and after[0] == pytest.approx(0.70, abs=0.01)
    # 同日先卖 512890、再买 159943；再平衡又动两腿，成交数至少 4。
    same_day = result.trade_df[result.trade_df["date"] == dates[126]]
    assert len(same_day) >= 4


def test_rebalance_weight_helpers_are_independent_of_asset_names():
    """``rebalance_legs`` 只依赖账本市值，不依赖具体代码。"""
    dates = pd.bdate_range("2020-01-02", periods=2)
    aligned = {
        US_CODE: _frame(dates, np.full(len(dates), 2.0)),
        DEFENSIVE_CODE: _frame(dates, np.ones(len(dates))),
    }
    us = _new_book(0.0)
    sleeve = _new_book(0.0)
    us.shares[US_CODE] = 400_000  # 2 元 × 40 万股 = 80 万
    us.cost_basis[US_CODE] = 800_000.0
    sleeve.shares[DEFENSIVE_CODE] = 200_000  # 1 元 × 20 万股 = 20 万
    sleeve.cost_basis[DEFENSIVE_CODE] = 200_000.0

    status, before, after = rebalance_legs(us, sleeve, DEFENSIVE_CODE, dates[1], aligned)

    # 两腿市值 80/20，偏离 70/30 超过 0.5%，应触发。
    assert status == "ok"
    assert before == pytest.approx((0.8, 0.2))
    assert after == pytest.approx((0.7, 0.3), abs=0.01)


def test_align_frames_keeps_open_nan_but_ffills_close():
    """对齐语义：open 不 ffill（不可成交），close 可 ffill（估值）。"""
    dates = pd.DatetimeIndex(["2020-01-02", "2020-01-03", "2020-01-06"])
    left = pd.DataFrame(
        {
            "hfq_open": [1.0, np.nan, 1.2],
            "hfq_close": [1.0, 1.1, 1.2],
            "volume": [100.0, 0.0, 100.0],
        },
        index=dates,
    )
    right = pd.DataFrame(
        {
            "hfq_open": [2.0, 2.0, 2.0],
            "hfq_close": [2.0, 2.0, 2.0],
            "volume": [100.0, 100.0, 100.0],
        },
        index=dates,
    )
    calendar, aligned = align_frames({"A": left, "B": right})

    assert calendar.equals(dates)
    assert np.isnan(aligned["A"].loc[dates[1], "open"])
    assert aligned["A"].loc[dates[1], "close"] == pytest.approx(1.1)
    assert aligned["A"].loc[dates[1], "volume"] == 0.0


def test_book_sell_all_uses_partial_sell_semantics():
    """``sell_all`` 必须委托给 ``sell_amount``，不能绕过成交量上限。"""
    dates = pd.bdate_range("2020-01-02", periods=2)
    aligned = {DEFENSIVE_CODE: _frame(dates, np.ones(len(dates)), volume=1000.0)}
    book = _new_book(0.0)
    book.shares[DEFENSIVE_CODE] = 500
    book.cost_basis[DEFENSIVE_CODE] = 500.0

    remaining = book.sell_all(DEFENSIVE_CODE, dates[1], aligned)

    assert remaining == 400
    assert book.shares[DEFENSIVE_CODE] == 400
    assert book.cash > 0


def test_sell_amount_rejects_when_limit_down():
    """跌停时卖不出，必须保留持仓并记录阻塞。"""
    dates = pd.bdate_range("2020-01-02", periods=2)
    aligned = {
        DEFENSIVE_CODE: pd.DataFrame(
            {
                "open": [1.0, 0.9],
                "close": [1.0, 0.9],
                "prev_close": [1.0, 1.0],
                "volume": [1e9, 1e9],
            },
            index=dates,
        )
    }
    book = _new_book(0.0)
    book.shares[DEFENSIVE_CODE] = 1000
    book.cost_basis[DEFENSIVE_CODE] = 1000.0

    remaining = book.sell_amount(DEFENSIVE_CODE, float("inf"), dates[1], aligned)

    assert remaining == 1000
    assert book.cash == 0.0
    assert book.sell_blocked_days == 1
