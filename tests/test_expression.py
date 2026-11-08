"""核心类型与表达式引擎测试。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant1.core.expression import (
    Abs,
    Corr,
    Delay,
    ElemMax,
    ElemMin,
    Field,
    Mean,
    Rank,
    Ref,
    Std,
    Where,
    ZScore,
)
from quant1.core.types import (
    CostProfile,
    ExchangeRule,
    HoldResult,
    OrderSide,
    RejectReason,
)

# ---------------------------------------------------------------------------
# 合成数据工具
# ---------------------------------------------------------------------------


def make_panel(n_codes: int = 5, n_dates: int = 120, seed: int = 0) -> pd.DataFrame:
    """构造长表测试数据。"""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-01", periods=n_dates)
    rows = []
    for i in range(n_codes):
        code = f"{i:06d}"
        px = 10.0 * np.cumprod(1 + rng.normal(0.0005, 0.015, n_dates))
        for d, p in zip(dates, px, strict=True):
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
                    "volume": float(rng.integers(1e5, 1e6)),
                    "value": float(rng.integers(1e6, 1e7)),
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# CostProfile
# ---------------------------------------------------------------------------


def test_cost_profile_min_commission_dominates_small_orders():
    """最低佣金对小资金是致命的 —— 这是必须建模的原因。

    5 万买 5000 元时，万三名义费率 0.03%，但有 5 元下限 ->
    实际 0.10%，是名义的 3.3 倍。
    """
    p = CostProfile("wan3_min5", buy=0.0003, sell=0.0008, min_commission=5.0)
    assert p.commission(5000, OrderSide.BUY) == pytest.approx(5.0)
    real_rate = p.commission(5000, OrderSide.BUY) / 5000
    assert real_rate > 3 * 0.0003, f"最低佣金应放大费率，实测 {real_rate:.4f}"


def test_cost_profile_free_of_min_commission():
    """免五时按名义费率 —— 这才是「万一免五」的真实含义。"""
    p = CostProfile("wan1_mian5", buy=0.0001, sell=0.00015, min_commission=0.0)
    assert p.commission(5000, OrderSide.BUY) == pytest.approx(0.5)
    assert p.commission(100, OrderSide.BUY) == pytest.approx(0.01)


def test_cost_profile_rejects_negative():
    """负费率必须报错。"""
    with pytest.raises(ValueError):
        CostProfile("bad", buy=-0.0001, sell=0.0001)


def test_commission_rate_difference_is_large_enough_to_matter():
    """两档费率的年成本差必须足够大 —— 大到能翻转结论。

    实测（旧项目, 年换手 23x）: 万三档年成本 2.53%，万一免五 0.57%，
    差 1.96pp，而策略毛收益只有 6.32%。**足以让「能不能做」翻转。**
    """
    a = CostProfile("wan3_min5", buy=0.0003, sell=0.0008, min_commission=5.0)
    b = CostProfile("wan1_mian5", buy=0.0001, sell=0.00015, min_commission=0.0)
    turn = 23.0
    cost_a = turn * (a.buy + a.sell)
    cost_b = turn * (b.buy + b.sell)
    assert cost_a > 0.02
    assert cost_a - cost_b > 0.015, f"两档差 {cost_a - cost_b:.4f} 应 >1.5pp"


# ---------------------------------------------------------------------------
# ExchangeRule
# ---------------------------------------------------------------------------


def test_exchange_rule_price_limit():
    """涨跌停价计算。"""
    r = ExchangeRule(limit_pct=0.10)
    assert r.price_limit(100.0, OrderSide.BUY) == pytest.approx(110.0)
    assert r.price_limit(100.0, OrderSide.SELL) == pytest.approx(90.0)
    # 创业板 20%
    r20 = ExchangeRule(limit_pct=0.20)
    assert r20.price_limit(100.0, OrderSide.BUY) == pytest.approx(120.0)


def test_exchange_rule_no_limit():
    """无涨跌停时（跨境 ETF）不设限。"""
    r = ExchangeRule(limit_pct=None)
    assert r.price_limit(100.0, OrderSide.BUY) == float("inf")
    assert r.price_limit(100.0, OrderSide.SELL) == 0.0


def test_exchange_rule_validates_params():
    """参数校验。"""
    with pytest.raises(ValueError):
        ExchangeRule(lot_size=0)
    with pytest.raises(ValueError):
        ExchangeRule(limit_pct=1.5)
    with pytest.raises(ValueError):
        ExchangeRule(volume_limit_pct=0.0)


# ---------------------------------------------------------------------------
# HoldResult
# ---------------------------------------------------------------------------


def test_hold_result_rejection_summary():
    """拒绝原因要能汇总 —— 这是诊断小资金问题的关键。"""
    hr = HoldResult(
        bought={"a": 100},
        rejected={"b": RejectReason.NOT_ENOUGH_CASH, "c": RejectReason.NOT_ENOUGH_CASH, "d": RejectReason.LIMIT_UP},
        n_affordable=1,
    )
    summary = hr.rejection_summary()
    assert summary["not_enough_cash"] == 2
    assert summary["limit_up"] == 1
    assert hr.n_bought == 1


# ---------------------------------------------------------------------------
# Expression：算术与运算符重载
# ---------------------------------------------------------------------------


def test_expression_arithmetic():
    """表达式应能用 Python 原生运算符组合。"""
    df = make_panel()
    e = Field("close") * 2 + 1
    v = e.evaluate(df)
    want = df["close"] * 2 + 1
    assert np.allclose(v.dropna(), want.dropna())


def test_expression_reverse_operators():
    """反向运算符（``1 - expr``）也要支持。"""
    df = make_panel()
    e = 1 - Field("close") / 10
    v = e.evaluate(df)
    want = 1 - df["close"] / 10
    assert np.allclose(v.dropna(), want.dropna())


def test_expression_division_by_zero_gives_nan_not_inf():
    """除零必须给 NaN，不能给 inf。

    旧项目实测 ``inf`` 会污染 IC 计算（一个 inf 让均值变 inf）。
    """
    df = make_panel(n_codes=2, n_dates=10)
    df["zero"] = 0.0
    v = (Field("close") / Field("zero")).evaluate(df)
    assert not np.isinf(v.dropna()).any()
    assert v.isna().all()


def test_expression_dependencies_dedup():
    """依赖列要能自动推导并去重。"""
    e = Field("close") / Field("close") + Field("volume")
    deps = e.dependencies
    assert set(deps) == {"close", "volume"}
    assert len(deps) == len(set(deps))


def test_expression_lookback_propagates():
    """回看窗口要能沿表达式树传播（取最大值）。"""
    e = Mean(Field("close"), 20) + Std(Field("close"), 60)
    assert e.lookback == 60
    assert Mean(Field("close"), 5).lookback == 5
    assert Field("close").lookback == 0


# ---------------------------------------------------------------------------
# Expression：时序算子必须按 code 分组
# ---------------------------------------------------------------------------


def test_timeseries_does_not_leak_across_codes():
    """**关键正确性测试**：时序算子不能把 A 股票的窗口滑到 B 股票上。

    旧项目用 ``df.rolling()`` 直接全表滚动（不分组），这类 bug 会让 IC 虚高。
    构造：A 全是 1，B 全是 1000。若跨股票泄漏，B 的第一天窗口会包含 A 的 1。
    """
    dates = pd.bdate_range("2023-01-01", periods=10)
    rows = []
    for code, val in (("A", 1.0), ("B", 1000.0)):
        for d in dates:
            rows.append({"date": d, "code": code, "close": val})
    df = pd.DataFrame(rows)

    m = Mean(Field("close"), 3).evaluate(df)
    for code, val in (("A", 1.0), ("B", 1000.0)):
        sub = m[df["code"] == code].dropna()
        assert np.allclose(sub, val), f"{code} 的滚动均值被其他股票污染：{sub.unique()[:5]}"


def test_delay_uses_only_past():
    """``Delay(expr, n)`` 取过去 n 期，方向不能反。"""
    dates = pd.bdate_range("2023-01-01", periods=5)
    df = pd.DataFrame({"date": dates, "code": "A", "close": [10.0, 11.0, 12.0, 13.0, 14.0]})
    d1 = Delay(Field("close"), 1).evaluate(df)
    assert np.isnan(d1.iloc[0])
    assert d1.iloc[1] == pytest.approx(10.0)
    assert d1.iloc[4] == pytest.approx(13.0)


def test_ref_negative_is_future():
    """``Ref(expr, -1)`` 取**未来** —— 只该用于标签定义。"""
    dates = pd.bdate_range("2023-01-01", periods=5)
    df = pd.DataFrame({"date": dates, "code": "A", "close": [10.0, 11.0, 12.0, 13.0, 14.0]})
    f = Ref(Field("close"), -1).evaluate(df)
    assert f.iloc[0] == pytest.approx(11.0)
    assert np.isnan(f.iloc[-1])


# ---------------------------------------------------------------------------
# Expression：截面算子
# ---------------------------------------------------------------------------


def test_rank_is_cross_sectional_and_per_date():
    """``Rank`` 逐日独立，秩在 (0,1]。"""
    df = make_panel(n_codes=5, n_dates=10)
    r = Rank(Field("close")).evaluate(df)
    ok = r.dropna()
    assert ok.min() > 0.0 and ok.max() <= 1.0 + 1e-12
    # 同一天内 5 只应该拿到 5 个不同秩
    tmp = pd.DataFrame({"d": df["date"], "r": r}).dropna()
    counts = tmp.groupby("d")["r"].nunique()
    assert (counts == 5).all(), f"同日秩应互不相同：{counts.unique()}"


def test_rank_compresses_extremes():
    """秩变换压缩极值 —— 这是它比 z-score 稳健的原因。

    旧项目实测 104/145 个因子呈倒 U 型，极值段反而是噪声。
    """
    df = make_panel(n_codes=5, n_dates=5)
    df.loc[df.index[0], "close"] = 1e9  # 一个超大极值
    r = Rank(Field("close")).evaluate(df)
    z = ZScore(Field("close")).evaluate(df)
    assert r.dropna().max() <= 1.0 + 1e-12, "秩上界必须被压缩到 1"
    assert abs(z.dropna().max()) > 1.0, "z-score 不压缩极值（>1 是正常的）"


def test_zscore_per_date_mean_zero():
    """z-score 逐日均值应为 0。"""
    df = make_panel(n_codes=5, n_dates=20)
    z = ZScore(Field("close")).evaluate(df)
    tmp = pd.DataFrame({"d": df["date"], "z": z}).dropna()
    means = tmp.groupby("d")["z"].mean().abs()
    assert (means < 1e-9).all()


# ---------------------------------------------------------------------------
# Expression：其他算子
# ---------------------------------------------------------------------------


def test_corr_is_bounded_and_grouped():
    """相关必须在 [-1,1] 且按 code 分组。"""
    df = make_panel(n_codes=3, n_dates=100)
    c = Corr(Field("close"), Field("volume"), 20).evaluate(df)
    ok = c.dropna()
    assert ok.min() >= -1.0 - 1e-9 and ok.max() <= 1.0 + 1e-9
    assert len(ok) > 0


def test_elem_max_min_are_rowwise():
    """``ElemMax``/``ElemMin`` 是逐行取大/小，不是时序滚动。"""
    dates = pd.bdate_range("2023-01-01", periods=3)
    df = pd.DataFrame({"date": dates, "code": "A", "a": [1.0, 5.0, 3.0], "b": [4.0, 2.0, 6.0]})
    mx = ElemMax(Field("a"), Field("b")).evaluate(df)
    mn = ElemMin(Field("a"), Field("b")).evaluate(df)
    assert list(mx) == [4.0, 5.0, 6.0]
    assert list(mn) == [1.0, 2.0, 3.0]


def test_abs_and_where():
    """``Abs`` 与 ``Where`` 条件选择。"""
    df = make_panel(n_codes=2, n_dates=10)
    a = Abs(Field("close") - 5.0).evaluate(df)
    assert (a.dropna() >= 0).all()
    # 比较运算符也要被重载，返回表达式而不是布尔
    cond = Field("close") > Field("low") * 1.001
    w = Where(cond, Field("close"), Field("low")).evaluate(df)
    assert w.notna().all()
    # 条件为真处取 close，为假处取 low
    c = cond.evaluate(df)
    assert (w[c.fillna(False)].to_numpy() == df.loc[c.fillna(False), "close"].to_numpy()).all()
