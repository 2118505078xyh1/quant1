"""撮合引擎与 walk-forward 测试 —— 重点覆盖旧项目的失败模式。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant1.core.data_view import DataView
from quant1.core.types import CostProfile, ExchangeRule, OrderSide, RejectReason
from quant1.engine.exchange import Exchange
from quant1.engine.sizing import FixedGross, PositionSizer, TopN, VolTarget
from quant1.engine.walk_forward import BacktestResult, WalkForwardEngine
from quant1.factors import library as lib
from quant1.metrics.evaluator import Evaluator, cagr, max_drawdown
from quant1.strategy import runner

# ---------------------------------------------------------------------------
# 面板工具
# ---------------------------------------------------------------------------


def make_panel(n_codes: int = 20, n_dates: int = 400, price_range: tuple = (3.0, 60.0), seed: int = 0) -> pd.DataFrame:
    """构造长表，价格在 ``price_range`` 上均匀分布（模拟 A 股真实分布）。"""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-01", periods=n_dates)
    prices = np.linspace(price_range[0], price_range[1], n_codes)
    rows = []
    for i in range(n_codes):
        code = f"{i:06d}"
        px = prices[i] * np.cumprod(1 + rng.normal(0.0004, 0.018, n_dates))
        vol = rng.integers(2e5, 5e6, n_dates)
        for d, p, v in zip(dates, px, vol, strict=True):
            rows.append(
                {
                    "date": d,
                    "code": code,
                    "open": p * 0.995,
                    "close": p,
                    "high": p * 1.01,
                    "low": p * 0.99,
                    "hfq_open": p * 0.995,
                    "hfq_close": p,
                    "hfq_high": p * 1.01,
                    "hfq_low": p * 0.99,
                    "volume": float(v),
                    "value": float(v * p),
                }
            )
    return pd.DataFrame(rows)


def simple_score(view: DataView, date) -> pd.Series:
    """按 mom20 打分的简单选股函数。"""
    expr = lib.FACTORS["mom20"]
    vals = expr.evaluate(view.frame)
    return vals.groupby(view.frame["code"]).last()


# ---------------------------------------------------------------------------
# DataView：未来函数保护
# ---------------------------------------------------------------------------


def test_data_view_rejects_future_data():
    """**核心保护**：``as_of`` 之后还有数据时必须报错，不能静默截断。

    旧项目被这个咬过三次，最贵的一次是 ``size_proxy`` 取数据末尾 60 日，
    用 2026 年成交额排名决定 2022 年持仓，夏普虚高 0.24。
    """
    df = make_panel(n_codes=3, n_dates=100)
    with pytest.raises(ValueError, match="未来数据"):
        DataView(df, as_of="2023-02-01")


def test_data_view_as_of_returns_new_object():
    """``as_of`` 返回新对象，不修改原视图。"""
    df = make_panel(n_codes=3, n_dates=100)
    v = DataView(df)
    cut = v.as_of("2023-03-01")
    assert cut.as_of_date == pd.Timestamp("2023-03-01")
    assert v.as_of_date is None
    assert len(cut) < len(v)
    # 原视图仍完整
    assert v.date_range[1] > cut.date_range[1]


def test_data_view_as_of_actually_truncates():
    """截断后不能有任何超出 ``as_of`` 的行。"""
    df = make_panel(n_codes=5, n_dates=200)
    v = DataView(df).as_of("2023-06-01")
    assert (v.frame["date"] <= pd.Timestamp("2023-06-01")).all()
    assert v.date_range[1] <= pd.Timestamp("2023-06-01")


def test_data_view_rejects_empty():
    """空数据必须有明确错误。"""
    with pytest.raises(ValueError):
        DataView(pd.DataFrame())


def test_data_view_rejects_missing_columns():
    """缺 date/code 必须报错。"""
    with pytest.raises(ValueError, match="必需列"):
        DataView(pd.DataFrame({"close": [1.0, 2.0]}))


def test_data_view_add_factor_preserves_as_of():
    """加因子列后时点语义要保持。"""
    df = make_panel(n_codes=3, n_dates=100)
    v = DataView(df).as_of("2023-03-01")
    v2 = v.add_factor("mom5", lib.FACTORS["mom5"])
    assert v2.as_of_date == v.as_of_date
    assert "mom5" in v2.frame.columns


def test_data_view_warns_on_negative_shift(caplog):
    """含负向 Ref 的表达式要告警（可能是未来函数）。"""
    import logging

    df = make_panel(n_codes=3, n_dates=100)
    v = DataView(df)
    from quant1.core.expression import Field, Ref

    with caplog.at_level(logging.WARNING):
        v.warn_on_negative_lookback(Ref(Field("close"), -1), "future")
    assert any("未来" in r.message or "负向" in r.message for r in caplog.records)


# ---------------------------------------------------------------------------
# Exchange：整手与资金约束
# ---------------------------------------------------------------------------


def make_exchange(**kw) -> Exchange:
    """构造一个默认撮合器。"""
    return Exchange(
        rule=ExchangeRule(**kw),
        cost=CostProfile("wan1_mian5", buy=0.0001, sell=0.00015, min_commission=0.0),
    )


def test_size_order_respects_lot_size():
    """下单股数必须是整手倍数。"""
    ex = make_exchange()
    shares = ex.size_order(10_000, 13.30)
    assert shares % 100 == 0
    assert shares > 0
    # 买不起一手时返回 0
    assert ex.size_order(500, 13.30) == 0


def test_buy_reports_not_enough_cash_instead_of_silence():
    """**核心改进**：买不起必须返回明确原因，不能静默跳过。

    旧项目 5 万本金下整组买不进、净值恒为 1，却没有任何提示 ——
    看起来像「策略没信号」，实际是「钱不够买」。
    """
    ex = make_exchange()
    trades, hr = ex.buy(
        intent={"A": 500.0, "B": 500.0},
        prices={"A": 13.30, "B": 13.30},
        prev_closes={"A": 13.0, "B": 13.0},
        volumes={"A": 1e7, "B": 1e7},
        cash=1000.0,
    )
    assert trades == []
    assert hr.rejected
    assert all(r in (RejectReason.BELOW_LOT, RejectReason.NOT_ENOUGH_CASH) for r in hr.rejected.values())
    assert hr.n_affordable == 0


def test_buy_rejects_limit_up():
    """涨停买不进，必须返回 ``LIMIT_UP``。"""
    ex = make_exchange(limit_pct=0.10)
    trades, hr = ex.buy(
        intent={"A": 20_000.0},
        prices={"A": 11.0},  # 前收 10，涨停 11
        prev_closes={"A": 10.0},
        volumes={"A": 1e7},
        cash=20_000.0,
    )
    assert trades == []
    assert hr.rejected["A"] is RejectReason.LIMIT_UP


def test_buy_cash_check_loops_until_affordable():
    """预算贴着现金时，佣金可能让「减一手」仍不够，必须继续减。"""
    ex = Exchange(
        rule=ExchangeRule(volume_limit_pct=None),
        cost=CostProfile("t", buy=0.00025, sell=0.00025, min_commission=5.0),
    )
    trades, hr = ex.buy(
        intent={"A": 500_000.0},
        prices={"A": 1.0},
        prev_closes={"A": 1.0},
        volumes={"A": 1e12},
        cash=500_000.0,
        allow_refill=False,
        absolute_budget=True,
        reserve_ratio=0.0,
    )
    assert len(trades) == 1
    trade = trades[0]
    assert trade.shares == 499_800
    assert trade.amount + trade.commission <= 500_000.0
    assert hr.cash_left >= 0.0


def test_sell_rejects_limit_down_and_keeps_holding():
    """跌停卖不出，必须返回原因（持仓由调用方保留）。"""
    ex = make_exchange(limit_pct=0.10)
    trades, failed = ex.sell(
        holdings={"A": 1000},
        prices={"A": 9.0},  # 前收 10，跌停 9
        prev_closes={"A": 10.0},
        volumes={"A": 1e7},
    )
    assert trades == []
    assert failed["A"] is RejectReason.LIMIT_DOWN


def test_buy_rejects_no_price():
    """停牌（NaN）要返回 ``NO_PRICE``。"""
    ex = make_exchange()
    trades, hr = ex.buy(
        intent={"A": 20_000.0},
        prices={"A": float("nan")},
        prev_closes={"A": 10.0},
        volumes={"A": 0.0},
        cash=20_000.0,
    )
    assert trades == []
    assert hr.rejected["A"] is RejectReason.NO_PRICE


def test_volume_limit_caps_fill():
    """**核心改进**：成交量上限必须生效（旧项目完全没有）。

    旧项目实测 top1% 年化 37.37%，加成交额过滤后崩到 3.16% ——
    那个过滤是事后加的，因为撮合时没建模。
    """
    ex_free = make_exchange(volume_limit_pct=None)
    ex_cap = make_exchange(volume_limit_pct=0.01)

    prices = {"A": 10.0}
    prev = {"A": 10.0}
    vols = {"A": 1_000_000.0}  # 上限 1% = 10000 股

    _, hr_free = ex_free.buy(intent={"A": 5_000_000.0}, prices=prices, prev_closes=prev, volumes=vols, cash=5_000_000.0)
    _, hr_cap = ex_cap.buy(intent={"A": 5_000_000.0}, prices=prices, prev_closes=prev, volumes=vols, cash=5_000_000.0)

    free_shares = hr_free.bought.get("A", 0)
    cap_shares = hr_cap.bought.get("A", 0)
    assert free_shares > 10_000, "无限制时应能买很多"
    assert cap_shares <= 10_000, f"成交量上限 10000 股，实际 {cap_shares}"


def test_volume_limit_sets_reject_reason():
    """被成交量上限截断时要记录原因。"""
    ex = make_exchange(volume_limit_pct=0.001)
    _, hr = ex.buy(
        intent={"A": 1e7},
        prices={"A": 10.0},
        prev_closes={"A": 10.0},
        volumes={"A": 1_000.0},  # 上限 1 股 -> 整手后 0
        cash=1e7,
    )
    assert hr.rejected.get("A") is RejectReason.VOLUME_LIMIT
    assert hr.bought.get("A", 0) == 0


def test_sell_cap_reprices_on_filled_shares_not_intended():
    """卖出被成交量上限截断后，冲击必须按**实际成交股数**算。

    旧实现拿「计划卖出股数」算二次冲击：计划 1000 股、cap 100 股时，
    participation 被高估 10 倍，冲击高估 100 倍。薄量 ETF 上会把卖出价
    直接打到跌停附近，再只成交 100 股 —— 成本凭空多扣。
    """
    ex = Exchange(
        rule=ExchangeRule(volume_limit_pct=0.10),
        cost=CostProfile("t", buy=0.0, sell=0.0, slippage=0.0, impact_coeff=0.1),
    )
    trades, failed = ex.sell(
        holdings={"A": 1000},
        prices={"A": 10.0},
        prev_closes={"A": 10.0},
        volumes={"A": 1000.0},  # cap = 100 股
    )
    assert failed["A"] is RejectReason.VOLUME_LIMIT
    assert len(trades) == 1
    assert trades[0].shares == 100
    # participation = 100*10 / (1000*10) = 0.10 -> impact = 0.1*0.10^2 = 0.001
    assert trades[0].price == pytest.approx(9.99)
    assert trades[0].impact == pytest.approx(100 * 10.0 * 0.001)


def test_slippage_moves_price_against_you():
    """滑点必须对买方加价、卖方减价。"""
    ex_buy = Exchange(ExchangeRule(), CostProfile("s", buy=0.0, sell=0.0, slippage=0.01))
    assert ex_buy.apply_slippage(100.0, OrderSide.BUY) == pytest.approx(101.0)
    assert ex_buy.apply_slippage(100.0, OrderSide.SELL) == pytest.approx(99.0)


def test_buy_leftover_cash_is_refilled():
    """余钱必须回填 —— 否则小资金大笔闲置。

    旧项目 ``calc_buy_sizes`` 给每只等额现金，买不起一手的跳过且不把钱
    分给别人；5 万本金分 5 组、组内 15 只时整组买不进。
    """
    ex = make_exchange()
    prices = {c: 13.3 for c in "ABCDEFGHIJ"}
    prev = {c: 13.3 for c in "ABCDEFGHIJ"}
    vols = {c: 1e8 for c in "ABCDEFGHIJ"}
    intent = {c: 5_000.0 for c in "ABCDEFGHIJ"}  # 每只预算 5000
    trades, hr = ex.buy(intent, prices, prev, vols, cash=50_000.0)
    spent = sum(t.amount + t.commission for t in trades)
    assert spent > 50_000 * 0.85, f"应投入 >85% 现金，实际 {spent / 50_000:.1%}"
    assert hr.n_bought == 10


# ---------------------------------------------------------------------------
# WalkForwardEngine
# ---------------------------------------------------------------------------


def test_rebalance_dates_freq_actually_differs():
    """不同频率的调仓次数必须**互不相等**。

    防的正是旧项目的 bug：``to_period("6M")`` 里的 ``M`` 是月，
    「半年」被静默变成「每月」；``to_period("3Q")`` 退化成 ``2Q``。
    两个别名都不报错，只是数字悄悄变了。
    """
    dates = pd.bdate_range("2021-01-01", periods=1250)  # 约 5 年
    counts = {m: len(WalkForwardEngine.rebalance_dates(dates, m)) for m in (1, 3, 6, 12)}
    assert len(set(counts.values())) == 4, f"频率退化了：{counts}"
    assert counts[1] > counts[3] > counts[6] > counts[12]


def test_rebalance_dates_rejects_bad_freq():
    """非法频率报错。"""
    with pytest.raises(ValueError):
        WalkForwardEngine.rebalance_dates(pd.bdate_range("2021-01-01", periods=10), 0)


def test_engine_runs_and_produces_daily_nav():
    """引擎能跑通，且日频净值比调仓点净值长得多。"""
    df = make_panel(n_codes=20, n_dates=400)
    view = DataView(df)
    eng = WalkForwardEngine(
        rule=ExchangeRule(),
        cost=CostProfile("wan1", buy=0.0001, sell=0.00015),
        score_func=simple_score,
        sizer=TopN(n=5),
        n_hold=5,
        warmup=130,
    )
    r = eng.run(view, "2023-01-01", "2024-06-30", freq_months=3, initial_cash=1_000_000)
    assert isinstance(r, BacktestResult)
    assert len(r.daily_nav) > 300
    assert len(r.rebalances) >= 3
    assert r.daily_nav.iloc[-1] > 0


def test_engine_daily_nav_avoids_sharpe_inflation():
    """**关键**：夏普必须用日频净值算，用调仓点净值会被放大数十倍。

    旧项目实测：5 个点的净值序列算出夏普 3.98。原因是 ``_stats`` 把
    序列每个点当成一天，再乘 ``sqrt(252)``。
    """
    df = make_panel(n_codes=20, n_dates=400)
    view = DataView(df)
    eng = WalkForwardEngine(
        rule=ExchangeRule(),
        cost=CostProfile("wan1", buy=0.0001, sell=0.00015),
        score_func=simple_score,
        sizer=TopN(n=5),
        n_hold=5,
        warmup=130,
    )
    r = eng.run(view, "2023-01-01", "2024-06-30", freq_months=12, initial_cash=1_000_000)
    ev = Evaluator()
    sharp_daily = ev.evaluate(r.daily_nav).sharpe
    # 调仓点净值只有几个点，算出的夏普不可靠；不应与日频相同
    assert len(r.nav) < 5
    # nav 必须是「现金 + 持仓市值」，不是建仓后的残余现金（后者接近 0）
    assert r.nav.min() > 100_000, f"nav 看起来是残余现金而不是组合权益：{r.nav.to_dict()}"
    assert abs(sharp_daily) < 10, f"日频夏普不该这么离谱：{sharp_daily}"
    assert np.isfinite(sharp_daily)


def test_engine_reports_small_capital_problem():
    """小资金必须被诊断出来，而不是静默给出「策略无效」。

    旧项目 5 万本金买 15 只：够买一手的标的数极少，净值几乎不动，
    但没有任何提示。
    """
    df = make_panel(n_codes=20, n_dates=300, price_range=(20.0, 80.0))  # 高价股
    view = DataView(df)
    eng = WalkForwardEngine(
        rule=ExchangeRule(),
        cost=CostProfile("wan1", buy=0.0001, sell=0.00015),
        score_func=simple_score,
        sizer=TopN(n=15),
        n_hold=15,
        warmup=130,
    )
    r = eng.run(view, "2023-01-01", "2024-03-31", freq_months=3, initial_cash=50_000)
    assert r.n_affordable_hist, "应记录每次调仓的够买手数"
    assert min(r.n_affordable_hist) < 15
    warn = r.small_capital_warning()
    assert warn is not None and "资金可能不足" in warn


def test_engine_rejection_report_non_empty_when_blocked():
    """有拒绝时必须能报出来。"""
    df = make_panel(n_codes=10, n_dates=300, price_range=(50.0, 100.0))
    view = DataView(df)
    eng = WalkForwardEngine(
        rule=ExchangeRule(),
        cost=CostProfile("wan1", buy=0.0001, sell=0.00015),
        score_func=simple_score,
        sizer=TopN(n=10),
        n_hold=10,
        warmup=130,
    )
    r = eng.run(view, "2023-01-01", "2024-03-31", freq_months=3, initial_cash=50_000)
    rep = r.rejection_report()
    assert "未成交" in rep


# ---------------------------------------------------------------------------
# PositionSizer
# ---------------------------------------------------------------------------


def test_top_n_equal_weights():
    """TopN 等权，权重和 = gross。"""
    s = pd.Series({"a": 3.0, "b": 2.0, "c": 1.0, "d": 0.5})
    w = TopN(n=2).weights(s, None)
    assert set(w) == {"a", "b"}
    assert sum(w.values()) == pytest.approx(1.0)
    assert len(set(w.values())) == 1


def test_top_n_validates():
    """参数校验。"""
    with pytest.raises(ValueError):
        TopN(n=0)
    with pytest.raises(ValueError):
        TopN(n=3, gross=1.5)


def test_fixed_gross_scales_position():
    """固定仓位按比例缩放。"""
    s = pd.Series({"a": 3.0, "b": 2.0})
    w = FixedGross(n=2, gross=0.5).weights(s, None)
    assert sum(w.values()) == pytest.approx(0.5)


def test_vol_target_reduces_gross_when_vol_high():
    """波动率高时总仓位应下降。"""
    rng = np.random.default_rng(5)
    dates = pd.bdate_range("2023-01-01", periods=120)
    high_vol = pd.DataFrame({c: 10 * np.cumprod(1 + rng.normal(0, 0.05, 120)) for c in "abc"}, index=dates)
    low_vol = pd.DataFrame({c: 10 * np.cumprod(1 + rng.normal(0, 0.005, 120)) for c in "abc"}, index=dates)
    s = pd.Series({"a": 3.0, "b": 2.0, "c": 1.0})

    vt = VolTarget(n=3, target_vol=0.20, min_gross=0.0, max_gross=1.0)
    w_high = vt.weights(s, None, high_vol)
    w_low = vt.weights(s, None, low_vol)
    assert sum(w_high.values()) < sum(w_low.values()), "高波动时仓位应更低"


def test_vol_target_floor_and_cap():
    """仓位必须在 [min_gross, max_gross] 内。"""
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2023-01-01", periods=120)
    hist = pd.DataFrame({c: 10 * np.cumprod(1 + rng.normal(0, 0.03, 120)) for c in "abc"}, index=dates)
    s = pd.Series({"a": 3.0, "b": 2.0, "c": 1.0})
    vt = VolTarget(n=3, target_vol=0.20, min_gross=0.4, max_gross=0.9)
    total = sum(vt.weights(s, None, hist).values())
    assert 0.4 - 1e-9 <= total <= 0.9 + 1e-9


def test_position_sizer_is_abstract():
    """``PositionSizer`` 是抽象类，不能直接实例化。"""
    with pytest.raises(TypeError):
        PositionSizer()  # type: ignore[abstract]


# ---------------------------------------------------------------------------
# Evaluator
# ---------------------------------------------------------------------------


def test_evaluator_sharpe_uses_risk_free():
    """夏普必须扣无风险利率 —— 不允许 rf=0 的口径。

    旧项目同时存在 rf=0 与 rf=2% 两个版本，同一策略出现过 0.931 / 0.838
    两个夏普值。
    """
    dates = pd.bdate_range("2020-01-01", periods=500)
    nav = pd.Series(np.linspace(1.0, 1.3, 500), index=dates)
    s0 = Evaluator(rf=0.0).evaluate(nav).sharpe
    s2 = Evaluator(rf=0.02).evaluate(nav).sharpe
    assert s0 > s2, "扣 rf 后夏普应更低"
    assert s0 - s2 > 0.01


def test_evaluator_rejects_negative_rf():
    """负无风险利率报错。"""
    with pytest.raises(ValueError):
        Evaluator(rf=-0.01)


def test_max_drawdown_known_series():
    """已知序列的最大回撤。"""
    dates = pd.bdate_range("2020-01-01", periods=5)
    nav = pd.Series([1.0, 1.2, 0.9, 1.1, 1.0], index=dates)
    assert max_drawdown(nav) == pytest.approx(0.9 / 1.2 - 1.0)


def test_cagr_uses_actual_days_not_point_count():
    """**关键**：CAGR 必须按实际天数年化，不能按点数。

    旧项目 ``_stats`` 把序列每个点当一天，只有 5 个点的净值序列
    算出了年化/夏普的荒谬数字。
    """
    # 一年（365 天）涨 20%，只有 2 个点
    dates = pd.DatetimeIndex([pd.Timestamp("2020-01-01"), pd.Timestamp("2021-01-01")])
    nav = pd.Series([1.0, 1.2], index=dates)
    assert cagr(nav) == pytest.approx(0.2, abs=0.01)


def test_evaluator_compare_output():
    """对比输出应包含两列与差异。"""
    dates = pd.bdate_range("2020-01-01", periods=300)
    a = pd.Series(np.linspace(1.0, 1.5, 300), index=dates)
    b = pd.Series(np.linspace(1.0, 1.2, 300), index=dates)
    txt = Evaluator().compare(a, b, "A", "B")
    assert "A" in txt and "B" in txt and "夏普" in txt


def test_subperiod_stability_returns_two_halves():
    """分期稳健性两段都要有结果。"""
    from quant1.metrics.evaluator import subperiod_stability

    dates = pd.bdate_range("2018-01-01", periods=1500)
    nav = pd.Series(np.linspace(1.0, 2.0, 1500), index=dates)
    out = subperiod_stability(nav, "2020-06-01")
    assert set(out) == {"first", "second"}
    assert out["first"]["cagr"] > 0 and out["second"]["cagr"] > 0


# ---------------------------------------------------------------------------
# 份额折算修复：与旧项目实测值对齐
# ---------------------------------------------------------------------------


def test_split_fix_restores_correlation_of_same_index_etfs():
    """**回归测试**：三只中证1000 ETF 修复后相关性必须接近 1。

    这是旧项目最重要的一个发现，也是新框架必须复现的基准：

        修复前  两两相关 0.025~0.101（折算日不同，收益序列被污染）
        修复后  0.992~0.994

    若修不出来，说明修复逻辑有 bug（比如只修了第一次折算）。
    """
    from quant1.core.data_view import DataView
    from quant1.data import apply_to_view, close_all
    from quant1.data.database import connect

    con = connect()
    has = con.execute("SELECT COUNT(*) FROM etf_data WHERE code IN ('159845','159629','159633')").fetchone()[0]
    if has == 0:
        pytest.skip("数据库里没有三只中证1000 ETF")
    codes = ["159845", "159629", "159633"]
    raw = DataView.from_db("2022-08-01", "2024-12-31", table="etf_data", codes=codes)
    fixed = apply_to_view(raw)
    px = fixed.frame.pivot_table(index="date", columns="code", values="hfq_close")
    cor = px.pct_change(fill_method=None).dropna().corr()
    iu = np.triu_indices(3, 1)
    vals = cor.to_numpy()[iu]
    close_all()
    assert vals.min() > 0.95, f"修复后相关应 >0.95，实测最小 {vals.min():.4f}"


def test_split_fix_handles_two_splits_per_etf():
    """**回归测试**：一只 ETF 可能有**多次**折算，且比值不一定在整数白名单上。

    实测：三只中证1000 各有两次跳变 —— 2022 年约 +115%（比值 2.77/2.12/2.14，
    白名单命中）和 2023 年约 +34%（比值 1.34/1.33，**白名单不命中**）。
    只用白名单时第二次被当「真实大涨」保留，修复后相关性只有 0.57。

    所以判据必须有第二条：**幅度超过 25% 的一律视为折算**
    （A 股 ETF 单日最多 20%）。
    """
    from quant1.data.price_fix import detect_splits

    # 构造：先 1拆2.77，再 1拆1.34
    prices = pd.Series([0.758, 2.099, 2.080, 2.797, 2.80])
    splits = detect_splits(prices)
    assert len(splits) == 2, f"应识别 2 次折算，实测 {splits}"
    ratios = [r for _, r in splits]
    assert any(abs(r - 2.77) < 0.05 for r in ratios), f"第一次折算未识别：{ratios}"
    assert any(abs(r - 1.34) < 0.05 for r in ratios), f"第二次折算未识别：{ratios}"


def test_split_fix_does_not_touch_real_limit_moves():
    """**不能误伤真实涨跌停**。

    实测反例（旧项目）：创业板 ETF 2024-09-27/30、10-08 连涨 **+20%**
    （924 行情，创业板 20% 涨跌停），被旧逻辑当 3 次折算「修复」，
    区间涨幅从 90% 被压到 58% —— 修出来的错比不修更糟。

    本项目用 25% 阈值：20% 的涨停**不该**被判为折算。
    """
    from quant1.data.price_fix import detect_splits

    prices = pd.Series([1.860, 2.232, 2.678, 2.242])  # +20%, +20%, -16%
    assert detect_splits(prices) == [], "20% 涨跌停不该被当成折算"


def test_split_fix_handles_split_at_first_row():
    """**回归测试**：折算落在数据首行时不能错位。

    实测：159845 的首次折算落在位置 1，早期实现从 pos 开始乘，
    首行仍是折算前的旧价，整段收益被扭曲。
    """
    from quant1.data.price_fix import adjust_prices

    df = pd.DataFrame(
        {
            "date": pd.bdate_range("2023-01-01", periods=5),
            "code": "A",
            "open": [2.083, 2.099, 2.080, 2.797, 2.810],
            "close": [2.083, 2.099, 2.080, 2.797, 2.810],
            "high": [2.083, 2.099, 2.080, 2.797, 2.810],
            "low": [2.083, 2.099, 2.080, 2.797, 2.810],
        }
    )
    fx = adjust_prices(df)
    # 修复后不应有 >25% 的单日跳变
    r = fx["hfq_close"].pct_change().abs().max()
    assert r < 0.25, f"修复后仍有 {r:.1%} 的跳变"


# --------------------------------------------------------------------------
# 价格精度：float32 存储误差的消除
# --------------------------------------------------------------------------


def test_round_price_columns_removes_float32_artifacts() -> None:
    """**回归测试**：必须 ``astype(float).round(3)``，否则净值与旧项目不逐位一致。

    库里价格列是 DuckDB ``FLOAT``（float32）。真实报价 ``5.31`` 存进去再
    读出来是 ``5.309999942779541``。旧项目引擎用 ``astype(float).round(3)``
    消除它，新项目曾漏掉这一步。

    实测（601898 / DMA(2,23) / 2020-2024）：漏掉时净值末端差 **3.72e-07**，
    年化差 1.8e-06；补上后 maxdiff 恰好 **0.0**。
    """
    from quant1.backtest.price_basis import PRICE_ROUND_NDIGITS, round_price_columns

    dirty = np.array([5.31, 5.17, 13.69, 13565.98], dtype=np.float32)
    frame = pd.DataFrame({"open": dirty, "close": dirty, "hfq_open": dirty, "hfq_close": dirty})
    # 前提：float32 确实带脏尾巴（否则这个测试没意义）
    assert float(dirty[0]) != 5.31
    round_price_columns(frame, ["hfq_open", "hfq_close"])
    assert frame["hfq_open"].iloc[0] == 5.31
    assert frame["hfq_close"].iloc[0] == 5.31
    assert frame["hfq_open"].iloc[3] == 13565.98
    # 未指定的列不被改动（避免顺手把财务列也 round 掉）
    assert frame["open"].iloc[0] == float(dirty[0])
    assert PRICE_ROUND_NDIGITS == 3


def test_round_price_columns_is_idempotent() -> None:
    """重复调用结果不变，且把类型定为 float64。"""
    from quant1.backtest.price_basis import round_price_columns

    frame = pd.DataFrame({"open": np.array([2.083, 2.797], dtype=np.float32)})
    round_price_columns(frame, ["open"])
    once = frame["open"].to_numpy()
    round_price_columns(frame, ["open"])
    assert np.array_equal(once, frame["open"].to_numpy())
    assert frame["open"].dtype == np.float64


def test_round_price_columns_skips_missing() -> None:
    """列不存在时跳过（新表可能没有某些复权列）。"""
    from quant1.backtest.price_basis import round_price_columns

    frame = pd.DataFrame({"open": [1.0]})
    round_price_columns(frame, ["open", "hfq_open", "nope"])
    assert list(frame.columns) == ["open"]


@pytest.mark.network
def test_run_timing_matches_old_project_bitwise() -> None:
    """端到端：601898 / DMA(2,23) / 2020-2024 与旧项目**逐位一致**。

    这条测试是 :func:`test_round_price_columns_removes_float32_artifacts`
    的端到端版本 —— 只有价格精度步骤在位时才通过。
    """
    result = runner.run_backtest("601898", "双均线策略", {"short_period": 2, "long_period": 23}, "2020-01-01", "2024-12-31", bench=None)
    assert result.metrics["strategy_cagr"] == 0.026779611381034574
    assert result.metrics["strategy_sharpe"] == 0.14184692460540327
    assert result.metrics["strategy_return"] == 0.14116095320000088
    assert result.metrics["strategy_max_dd"] == -0.3699312675508606
    assert result.metrics["tot_trades"] == 55
    assert np.asarray(result.trade_df["price"])[0] == 5.31


# --------------------------------------------------------------------------
# 趋势退出（唯一有效的择时规则，且只在 A 股指数上）
# --------------------------------------------------------------------------


def test_trend_exit_guard_rejects_non_a_share() -> None:
    """**硬守卫**：非 A 股指数直接报错，不静默降级成满仓。

    实测标普500 夏普 ``0.710 -> 0.501``（−0.209），是全部测试里最差的一项。
    A 股牛短熊长，跌破长期均线后趋势延续；美股长期上行，回调快速修复。
    """
    from quant1.engine.sizing import TREND_ALLOWED_MARKETS, TrendGuardNotAllowed, trend_exit_position

    assert TREND_ALLOWED_MARKETS == ("a_share_index",)
    prices = pd.Series(np.linspace(10, 20, 500), index=pd.bdate_range("2020-01-01", periods=500))
    for bad in ("nasdaq", "sp500", "gold", "", "A_SHARE_INDEX"):
        with pytest.raises(TrendGuardNotAllowed):
            trend_exit_position(prices, bad)


def test_trend_exit_guard_is_value_error() -> None:
    """守卫继承 ``ValueError`` —— 调用处的 ``except ValueError`` 能兜住，
    但它仍是显式错误，不是静默行为。"""
    from quant1.engine.sizing import TrendGuardNotAllowed

    assert issubclass(TrendGuardNotAllowed, ValueError)


def test_trend_exit_requires_both_conditions() -> None:
    """双条件（跌破均线 **且** 均线下行）才清仓。

    单用「跌破 MA200」会在均线附近反复触发，实测空仓时间从 30% 涨到 50%+。
    """
    from quant1.engine.sizing import trend_exit_position

    n = 600
    idx = pd.bdate_range("2018-01-01", periods=n)
    # 单调上涨后缓慢下跌：最后一根跌破均线，但均线仍在**上行**（因为下跌刚开始）
    up = np.linspace(10, 30, n - 5)
    down = np.linspace(30, 29.5, 5)
    prices = pd.Series(np.r_[up, down], index=idx)
    pos = trend_exit_position(prices, "a_share_index", ma_window=200, lookback=20)
    # 跌破均线成立，但均线尚未下行足够久 -> 不应清仓
    assert pos.iloc[-1] == 1.0


def test_trend_exit_clears_on_sustained_decline() -> None:
    """长期下跌时清仓（跌破 + 均线连续下行）。"""
    from quant1.engine.sizing import trend_exit_position

    n = 800
    idx = pd.bdate_range("2018-01-01", periods=n)
    prices = pd.Series(np.linspace(50, 10, n), index=idx)
    pos = trend_exit_position(prices, "a_share_index", ma_window=200, lookback=20)
    # 后半段应大面积为空仓
    assert float((pos.iloc[400:] == 0).mean()) > 0.9


def test_trend_exit_is_not_lagged() -> None:
    """**返回的序列未经滞后** —— 调用方必须自己 shift(1)。

    「跌破当天就清仓」等于用当天收盘价决定当天仓位，是最典型的未来函数。
    """
    from quant1.engine.sizing import trend_exit_position

    n = 800
    idx = pd.bdate_range("2018-01-01", periods=n)
    prices = pd.Series(np.linspace(50, 10, n), index=idx)
    pos = trend_exit_position(prices, "a_share_index")
    # 逐点等于「当天条件」而不是「前一天条件」
    ma = prices.rolling(200).mean()
    expect = (ma < ma.shift(20)).fillna(False).to_numpy() & (prices < ma).fillna(False).to_numpy()
    assert np.array_equal((pos.to_numpy() == 0.0), expect)


def test_trend_exit_validates_params() -> None:
    """参数校验：窗口太小 / lookback < 1 / 样本不足。"""
    from quant1.engine.sizing import trend_exit_position

    prices = pd.Series(np.linspace(10, 20, 500), index=pd.bdate_range("2020-01-01", periods=500))
    with pytest.raises(ValueError, match="ma_window 太小"):
        trend_exit_position(prices, "a_share_index", ma_window=10)
    with pytest.raises(ValueError, match="lookback 至少 1"):
        trend_exit_position(prices, "a_share_index", lookback=0)
    short = prices.iloc[:100]
    with pytest.raises(ValueError, match="样本不足"):
        trend_exit_position(short, "a_share_index", ma_window=200, lookback=20)


def test_trend_exit_drops_nan_rows() -> None:
    """``price`` 里的 NaN 被 ``dropna`` 丢掉，不当成看涨信号。

    保留 NaN 行会让 ``np.where`` 把 NaN 判成「不满足条件」从而给出满仓 ——
    等于把缺失数据当成看涨。
    """
    from quant1.engine.sizing import trend_exit_position

    n = 500
    idx = pd.bdate_range("2020-01-01", periods=n)
    prices = pd.Series(np.linspace(10, 20, n), index=idx)
    prices.iloc[100:110] = np.nan
    pos = trend_exit_position(prices, "a_share_index")
    assert len(pos) == n - 10
    assert not pos.index.isin(idx[100:110]).any()


def test_trend_exit_output_is_zero_one() -> None:
    """输出只有 0 与 1。"""
    from quant1.engine.sizing import trend_exit_position

    prices = pd.Series(
        np.cumprod(1.0 + np.random.default_rng(3).normal(0.0002, 0.02, 800)) * 100,
        index=pd.bdate_range("2018-01-01", periods=800),
    )
    pos = trend_exit_position(prices, "a_share_index")
    assert set(np.unique(pos.to_numpy())) <= {0.0, 1.0}
    assert pos.dtype == float


@pytest.mark.network
def test_trend_exit_matches_old_project_bitwise() -> None:
    """真实指数：与旧项目**逐位一致**（4 个 bench 文件）。

    空仓比例（旧项目文档记的是「30%」）：hs300 30.9% / hs500 29.7% /
    hs1000 38.1% / 纳指100 8.9%。
    """
    from pathlib import Path

    from quant1.engine.sizing import trend_exit_position

    # bench 文件已搬进本项目（原在旧项目 ``quant_code/bench/``）。
    bench = Path(__file__).resolve().parents[1] / "bench"
    if not bench.is_dir():
        pytest.skip("缺少 bench 目录")
    frame = pd.read_parquet(bench / "hs300.parquet")
    prices = pd.Series(frame["收盘"].astype(float).to_numpy(), index=pd.to_datetime(frame["日期"]))
    pos = trend_exit_position(prices, "a_share_index")
    assert len(pos) == 3202
    assert float((pos == 0).mean()) == pytest.approx(0.309, abs=0.002)
