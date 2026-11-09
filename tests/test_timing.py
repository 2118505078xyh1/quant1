"""单标的择时引擎 + 价格基准测试。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant1.backtest import price_basis, timing
from quant1.core.types import CostProfile


def _frame(n=100, start="2024-01-01", price=10.0, trend=0.05):
    """造一段单调上涨的行情（open=前收，便于断言）。"""
    close = pd.Series([price + i * trend for i in range(n)])
    return pd.DataFrame(
        {
            "date": pd.date_range(start, periods=n),
            "open": close.shift(1).fillna(price),
            "close": close,
            "hfq_open": close.shift(1).fillna(price),
            "hfq_close": close,
            "volume": [1e8] * n,
        }
    )


def _signal(frame, value=1):
    return pd.DataFrame({"date": frame["date"], "signal": [value] * len(frame)})


# ===========================================================================
# 价格基准
# ===========================================================================


class TestPriceBasis:
    def test_default_is_adjusted(self):
        """默认复权 —— 引擎不建模股息，不复权会系统性低估 40+ 个百分点。"""
        assert price_basis.DEFAULT_ADJUSTED is True

    def test_adjusted_mapping(self):
        assert price_basis.price_columns(True) == {"open": "hfq_open", "close": "hfq_close"}
        assert price_basis.price_columns(False) == {"open": "open", "close": "close"}

    def test_select_adjusted(self):
        frame = _frame(5)
        assert price_basis.select_price_columns(frame, True) == ["hfq_open", "hfq_close"]
        assert price_basis.select_price_columns(frame, False) == ["open", "close"]

    def test_missing_adjusted_raises(self):
        """**关键**：缺复权列必须报错，不能静默退回原始列。

        静默退回会让「以为在跑复权口径」的用户拿到不复权结果 ——
        数字看上去完全正常，只是系统性偏低 40 个百分点。
        """
        frame = _frame(5).drop(columns=["hfq_open", "hfq_close"])
        with pytest.raises(ValueError, match="需要复权列"):
            price_basis.select_price_columns(frame, True)

    def test_unadjusted_works_without_hfq(self):
        frame = _frame(5).drop(columns=["hfq_open", "hfq_close"])
        assert price_basis.select_price_columns(frame, False) == ["open", "close"]

    def test_describe_basis(self):
        assert "后复权" in price_basis.describe_basis(True)
        assert "不复权" in price_basis.describe_basis(False)


# ===========================================================================
# 信号校验
# ===========================================================================


class TestSignalValidation:
    def test_rejects_short_signal(self):
        """**关键**：不能做空，``-1`` 必须报错而不是静默当 0。"""
        frame = _frame(10)
        sig = pd.DataFrame({"date": frame["date"], "signal": [1] * 5 + [-1] * 5})
        with pytest.raises(ValueError, match="只能取 0 或 1"):
            timing.run_timing(frame, sig)

    def test_rejects_missing_column(self):
        frame = _frame(10)
        with pytest.raises(ValueError, match="缺列"):
            timing.run_timing(frame, pd.DataFrame({"date": frame["date"]}))

    def test_nan_signal_treated_as_flat(self):
        frame = _frame(10)
        sig = pd.DataFrame({"date": frame["date"], "signal": [np.nan] * 10})
        result = timing.run_timing(frame, sig)
        assert result.n_trades == 0, "NaN 应视为空仓"

    def test_empty_frame_raises(self):
        with pytest.raises(ValueError, match="行情表为空"):
            timing.run_timing(pd.DataFrame(), pd.DataFrame({"date": [], "signal": []}))


# ===========================================================================
# lag=1（未来函数防护）
# ===========================================================================


class TestLagOne:
    """**核心不变量**：T 日信号必须 T+1 执行。"""

    def test_signal_executes_next_bar(self):
        frame = _frame(10)
        sig = pd.DataFrame({"date": frame["date"], "signal": [0, 1, 1, 1, 1, 1, 1, 1, 1, 1]})
        result = timing.run_timing(frame, sig)
        assert result.n_trades >= 1
        first = result.trades[0]
        assert first.side == "buy"
        # 信号在 idx1（第 2 根 bar）出现，必须在 idx2 执行
        assert first.date == frame["date"].iloc[2], f"应在下一根 bar 成交，实际 {first.date}"

    def test_all_ones_buys_once(self):
        """全程持有信号只该成交一次。"""
        frame = _frame(50)
        result = timing.run_timing(frame, _signal(frame, 1))
        assert result.n_trades == 1
        assert result.trades[0].side == "buy"

    def test_all_zeros_never_trades(self):
        frame = _frame(50)
        result = timing.run_timing(frame, _signal(frame, 0))
        assert result.n_trades == 0
        assert result.total_return == pytest.approx(0.0, abs=1e-9)

    def test_signal_on_last_bar_not_executed(self):
        """最后一根 bar 的信号没有「下一天」，不该成交。"""
        frame = _frame(10)
        sig = pd.DataFrame({"date": frame["date"], "signal": [0] * 9 + [1]})
        result = timing.run_timing(frame, sig)
        assert result.n_trades == 0


# ===========================================================================
# 成本与手数
# ===========================================================================


class TestCostsAndLots:
    def test_lot_size_respected(self):
        frame = _frame(20)
        result = timing.run_timing(frame, _signal(frame, 1))
        for trade in result.trades:
            assert trade.shares % 100 == 0, f"{trade.shares} 不是整手"

    def test_zero_cost_beats_paid(self):
        frame = _frame(30)
        sig = pd.DataFrame({"date": frame["date"], "signal": [1, 0] * 15})
        free = timing.run_timing(frame, sig, cost=CostProfile(name="zero", buy=0.0, sell=0.0))
        paid = timing.run_timing(frame, sig, cost=CostProfile(name="wan1", buy=0.0001, sell=0.0011))
        assert free.total_return > paid.total_return, "有成本必须更差"

    def test_commission_charged(self):
        frame = _frame(20)
        result = timing.run_timing(frame, _signal(frame, 1), cost=CostProfile(name="t", buy=0.001, sell=0.001))
        assert result.trades[0].commission > 0

    def test_min_commission_applied(self):
        """万一免五：小额成交也不收 5 元最低。"""
        frame = _frame(20)
        cost = CostProfile(name="mian5", buy=0.0001, sell=0.0011, min_commission=0.0)
        result = timing.run_timing(frame, _signal(frame, 1), cost=cost)
        buy = result.trades[0]
        assert buy.commission == pytest.approx(buy.shares * buy.price * 0.0001, rel=1e-6)

    def test_small_capital_skipped_buy(self):
        """买不起 1 手时必须记录，不能静默跳过。"""
        frame = _frame(20, price=10000.0, trend=0)
        result = timing.run_timing(frame, _signal(frame, 1), cash=100.0)
        assert result.skipped_buys >= 1
        assert result.n_trades == 0

    def test_cash_usage_leaves_room(self):
        frame = _frame(20)
        result = timing.run_timing(frame, _signal(frame, 1), cash=100000, cash_usage=0.5)
        buy = result.trades[0]
        assert buy.shares * buy.price <= 100000 * 0.5 * 1.05  # 允许回填的少量超出


# ===========================================================================
# 净值计算
# ===========================================================================


class TestNav:
    def test_nav_length_matches_bars(self):
        frame = _frame(50)
        result = timing.run_timing(frame, _signal(frame, 1))
        assert len(result.daily) == len(frame)
        assert result.n_bars == len(frame)

    def test_nav_starts_at_initial_cash_not_changed_day1(self):
        """第 1 根 bar 的 exec_signal 是 0（没有前一天），净值应等于初始资金。"""
        frame = _frame(10)
        result = timing.run_timing(frame, _signal(frame, 1), cash=50000)
        assert result.daily["nav"].iloc[0] == pytest.approx(50000)

    def test_hold_all_the_way_captures_upside(self):
        frame = _frame(100, price=10.0, trend=0.1)
        result = timing.run_timing(frame, _signal(frame, 1), cost=CostProfile(name="z", buy=0.0, sell=0.0))
        assert result.total_return > 0.5, "单调上涨 100 天应显著盈利"

    def test_flat_strategy_nav_constant(self):
        frame = _frame(50)
        result = timing.run_timing(frame, _signal(frame, 0))
        assert result.daily["nav"].nunique() == 1

    def test_position_column(self):
        frame = _frame(20)
        result = timing.run_timing(frame, _signal(frame, 1))
        assert result.daily["position"].iloc[-1] > 0
        assert result.daily["position"].iloc[0] == 0

    def test_nav_equals_cash_plus_position_value(self):
        """净值恒等式：nav = cash + 持仓 × 收盘价。"""
        frame = _frame(30)
        result = timing.run_timing(frame, _signal(frame, 1), cost=CostProfile(name="z", buy=0.0, sell=0.0))
        last = result.trades[-1]
        expected = last.cash_after + result.daily["position"].iloc[-1] * frame["close"].iloc[-1]
        assert result.daily["nav"].iloc[-1] == pytest.approx(expected, rel=1e-9)


class TestResultAccessors:
    def test_nav_series(self):
        frame = _frame(20)
        result = timing.run_timing(frame, _signal(frame, 1))
        nav = result.nav
        assert isinstance(nav.index, pd.DatetimeIndex)
        assert len(nav) == 20

    def test_trades_frame_empty(self):
        frame = _frame(10)
        result = timing.run_timing(frame, _signal(frame, 0))
        assert result.trades_frame().empty
        assert list(result.trades_frame().columns) == ["date", "side", "price", "shares", "commission", "cash_after", "impact"]

    def test_to_dict(self):
        frame = _frame(20)
        result = timing.run_timing(frame, _signal(frame, 1))
        payload = result.to_dict()
        assert payload["n_bars"] == 20
        assert "price_basis" in payload

    def test_price_basis_recorded(self):
        """口径必须写进结果 —— 事后分不清策略与基准是否同口径。"""
        frame = _frame(20)
        result = timing.run_timing(frame, _signal(frame, 1))
        assert "后复权" in result.price_basis

    def test_unadjusted_path(self):
        frame = _frame(20)
        frame["close"] = frame["close"] * 3  # 不复权价与复权价差别很大
        result = timing.run_timing(frame, _signal(frame, 1), adjusted=False)
        assert "不复权" in result.price_basis


class TestRunEngineCompat:
    def test_alias_works(self):
        frame = _frame(20)
        result = timing.run_engine(frame, _signal(frame, 1), cash=100000)
        assert result.n_bars == 20
