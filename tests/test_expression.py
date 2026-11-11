"""核心类型与表达式引擎测试。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant1.core.data_view import DataView
from quant1.core.expression import (
    CV,
    EMA,
    WMA,
    Abs,
    Corr,
    Count,
    Cov,
    Delay,
    Delta,
    ElemMax,
    ElemMin,
    Field,
    IdxMax,
    IdxMin,
    Kurt,
    Mad,
    Mean,
    Med,
    Quantile,
    Rank,
    Ref,
    Resi,
    Rsquare,
    Skew,
    Slope,
    Std,
    TSRank,
    Var,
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


def test_timeseries_aligns_on_date_major_panel():
    """**DataView 是 date-major**：时序算子排序后必须还原原始行序。

    旧实现按 ``(code, date)`` 排序后直接把值按位置写回 ``view.index``，
    在 date-major 面板上会把 A 股票的滚动值错配给 B 股票 —— 不报错，
    但因子完全失真。这里用两只量级悬殊的股票钉住。
    """
    dates = pd.bdate_range("2023-01-01", periods=40)
    rows = []
    for d in dates:
        for code, base in (("A", 1.0), ("B", 1000.0)):
            rows.append({"date": d, "code": code, "close": base + float(d.day), "volume": float(d.day + 1)})
    view = DataView(pd.DataFrame(rows))  # 构造时按 date,code 排序
    frame = view.frame

    got = Mean(Field("close"), 5, min_periods=1).evaluate(frame)
    want = frame.groupby("code", sort=False)["close"].transform(lambda s: s.rolling(5, min_periods=1).mean())
    assert np.allclose(got.to_numpy(), want.to_numpy(), equal_nan=True)

    got = Std(Field("close"), 5, min_periods=2).evaluate(frame)
    want = frame.groupby("code", sort=False)["close"].transform(lambda s: s.rolling(5, min_periods=2).std(ddof=1))
    assert np.allclose(got.to_numpy(), want.to_numpy(), equal_nan=True)

    got = Ref(Field("close"), 1).evaluate(frame)
    want = frame.groupby("code", sort=False)["close"].shift(1)
    assert np.allclose(got.to_numpy(), want.to_numpy(), equal_nan=True)

    got = Corr(Field("close"), Field("volume"), 5, min_periods=2).evaluate(frame)
    want = (
        frame.groupby("code", sort=False)[["close", "volume"]]
        .apply(lambda g: g["close"].rolling(5, min_periods=2).corr(g["volume"]))
        .reset_index(level=0, drop=True)
        .reindex(frame.index)
    )
    assert np.allclose(got.to_numpy(), want.to_numpy(), equal_nan=True)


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


# ---------------------------------------------------------------------------
# Expression：新增滚动算子（与 pandas 手算对拍）
# ---------------------------------------------------------------------------


def _date_major(n_codes: int = 4, n_dates: int = 60) -> pd.DataFrame:
    """构造 DataView 的 date-major 面板，专门覆盖行序错位风险。"""
    return DataView(make_panel(n_codes=n_codes, n_dates=n_dates, seed=11)).frame


def test_var_equals_std_squared():
    """``Var`` 与 ``Std`` 必须同口径（样本方差，``ddof=1``）。"""
    df = _date_major()
    var = Var(Field("close"), 10).evaluate(df)
    std = Std(Field("close"), 10).evaluate(df)
    assert np.allclose(var.to_numpy(), (std**2).to_numpy(), equal_nan=True)


def test_quantile_and_med_match_pandas():
    """分位数与中位数直接对拍 pandas rolling。"""
    df = _date_major()
    got = Quantile(Field("close"), 10, q=0.25).evaluate(df)
    want = df.groupby("code", sort=False)["close"].transform(lambda s: s.rolling(10, min_periods=5).quantile(0.25))
    assert np.allclose(got.to_numpy(), want.to_numpy(), equal_nan=True)

    med = Med(Field("close"), 10).evaluate(df)
    want_med = df.groupby("code", sort=False)["close"].transform(lambda s: s.rolling(10, min_periods=5).median())
    assert np.allclose(med.to_numpy(), want_med.to_numpy(), equal_nan=True)


def test_mad_is_median_absolute_deviation():
    """MAD 是 ``median(|x - median(x)|)``，不是标准差。"""
    dates = pd.bdate_range("2023-01-01", periods=5)
    df = pd.DataFrame({"date": dates, "code": "A", "close": [1.0, 2.0, 3.0, 10.0, 5.0]})
    got = Mad(Field("close"), 5, min_periods=5).evaluate(df)
    x = np.array([1.0, 2.0, 3.0, 10.0, 5.0])
    want = float(np.median(np.abs(x - np.median(x))))
    assert got.iloc[-1] == pytest.approx(want)
    assert want < x.std(ddof=1), "MAD 应比标准差稳健"


def test_count_and_idx_ops():
    """``Count`` 数有效值；``IdxMax/IdxMin`` 返回 1 基位置。"""
    dates = pd.bdate_range("2023-01-01", periods=5)
    df = pd.DataFrame({"date": dates, "code": "A", "close": [3.0, 1.0, 5.0, np.nan, 2.0]})
    cnt = Count(Field("close"), 5, min_periods=1).evaluate(df)
    assert cnt.iloc[-1] == pytest.approx(4.0)

    idx_max = IdxMax(Field("close"), 5, min_periods=1).evaluate(df)
    assert idx_max.iloc[2] == pytest.approx(3.0)  # 窗口 [3,1,5] 最大值在第 3 位
    idx_min = IdxMin(Field("close"), 5, min_periods=1).evaluate(df)
    assert idx_min.iloc[2] == pytest.approx(2.0)


def test_tsrank_matches_pandas_and_differs_from_rank():
    """``TSRank`` 是同一股票跨时间的滚动秩，与截面 ``Rank`` 语义不同。"""
    df = _date_major()
    got = TSRank(Field("close"), 10, min_periods=5).evaluate(df)
    want = df.groupby("code", sort=False)["close"].transform(lambda s: s.rolling(10, min_periods=5).rank(pct=True))
    assert np.allclose(got.to_numpy(), want.to_numpy(), equal_nan=True)
    ok = got.dropna()
    assert ok.min() > 0.0 and ok.max() <= 1.0 + 1e-12

    cs = Rank(Field("close")).evaluate(df)
    assert not np.allclose(got.fillna(0).to_numpy(), cs.fillna(0).to_numpy())


def test_wma_weights_newest_most():
    """WMA 权重为 ``1,2,...,n``，越新权重越大。"""
    dates = pd.bdate_range("2023-01-01", periods=3)
    df = pd.DataFrame({"date": dates, "code": "A", "close": [1.0, 2.0, 3.0]})
    got = WMA(Field("close"), 3, min_periods=3).evaluate(df)
    want = (1.0 * 1 + 2.0 * 2 + 3.0 * 3) / 6.0
    assert got.iloc[-1] == pytest.approx(want)


def test_ema_matches_pandas_ewm():
    """EMA 与 pandas ``ewm(span=N, adjust=True)`` 一致。"""
    df = _date_major()
    got = EMA(Field("close"), 5, min_periods=1).evaluate(df)
    want = df.groupby("code", sort=False)["close"].transform(lambda s: s.ewm(span=5, min_periods=1, adjust=True).mean())
    assert np.allclose(got.to_numpy(), want.to_numpy(), equal_nan=True)


def test_slope_rsquare_resi_match_manual_ols():
    """斜率 / R² / 残差用同一窗口的 OLS 手算对拍。"""
    dates = pd.bdate_range("2023-01-01", periods=10)
    y = np.array([1.0, 2.0, 4.0, 3.0, 5.0, 7.0, 6.0, 8.0, 9.0, 10.0])
    df = pd.DataFrame({"date": dates, "code": "A", "close": y})
    window = 5

    slope, r2, resi = (
        Slope(Field("close"), window, min_periods=window).evaluate(df),
        Rsquare(Field("close"), window, min_periods=window).evaluate(df),
        Resi(Field("close"), window, min_periods=window).evaluate(df),
    )
    for end in range(window, len(y)):
        seg = y[end - window : end]
        t = np.arange(window, dtype=float)
        coef = np.polyfit(t, seg, 1)
        pred = np.polyval(coef, t)
        ss_res = float(np.sum((seg - pred) ** 2))
        ss_tot = float(np.sum((seg - seg.mean()) ** 2))
        assert slope.iloc[end - 1] == pytest.approx(coef[0])
        assert r2.iloc[end - 1] == pytest.approx(1.0 - ss_res / ss_tot)
        assert resi.iloc[end - 1] == pytest.approx(seg[-1] - pred[-1])


def test_rsquare_perfect_line_is_one_and_constant_window_is_nan():
    """R²：完美直线 ≈ 1（拟合优度上界）；窗口内常数（ss_tot≈0）为 NaN。"""
    dates = pd.bdate_range("2023-01-01", periods=10)
    line = pd.DataFrame({"date": dates, "code": "A", "close": 3.0 + np.arange(10.0)})
    r2 = Rsquare(Field("close"), 5, min_periods=5).evaluate(line)
    assert (r2.iloc[4:] > 0.999999).all()

    const = pd.DataFrame({"date": dates, "code": "A", "close": np.full(10, 7.0)})
    r2c = Rsquare(Field("close"), 5, min_periods=5).evaluate(const)
    assert r2c.iloc[4:].isna().all()


def test_cv_matches_manual_std_over_mean():
    """CV 与手算 ``std(ddof=1) / |mean|`` 逐位一致。"""
    dates = pd.bdate_range("2023-01-01", periods=12)
    y = np.array([10.0, 10.5, 11.2, 10.8, 11.5, 12.3, 11.9, 12.6, 13.4, 13.0, 13.8, 14.5])
    df = pd.DataFrame({"date": dates, "code": "A", "close": y})
    got = CV(Field("close"), 5, min_periods=5).evaluate(df)
    for end in range(5, len(y) + 1):
        seg = y[end - 5 : end]
        want = float(np.std(seg, ddof=1) / abs(np.mean(seg)))
        assert got.iloc[end - 1] == pytest.approx(want)


def test_cv_constant_is_zero_and_zero_mean_is_nan():
    """常数序列 CV=0（std=0）；均值≈0 时无界 → NaN 而不是爆炸值。"""
    dates = pd.bdate_range("2023-01-01", periods=10)
    const = pd.DataFrame({"date": dates, "code": "A", "close": np.full(10, 5.0)})
    assert (CV(Field("close"), 5, min_periods=5).evaluate(const).iloc[4:] == 0.0).all()

    # ±1 交替：任意 2 点窗口均值恰为 0 → CV 无界，应给 NaN
    zigzag = pd.DataFrame({"date": dates, "code": "A", "close": [1.0, -1.0] * 5})
    got = CV(Field("close"), 2, min_periods=2).evaluate(zigzag)
    assert got.iloc[1:].isna().all()


def test_cv_window_must_be_at_least_two():
    """除数是均值、std 至少要两点 —— window<2 直接报错。"""
    with pytest.raises(ValueError):
        CV(Field("close"), 1)


def test_delta_is_n_period_difference():
    """``Delta`` = 当前值 − n 期前值。"""
    dates = pd.bdate_range("2023-01-01", periods=5)
    df = pd.DataFrame({"date": dates, "code": "A", "close": [10.0, 11.0, 12.0, 13.0, 14.0]})
    got = Delta(Field("close"), 2).evaluate(df)
    assert np.isnan(got.iloc[0]) and np.isnan(got.iloc[1])
    assert got.iloc[2] == pytest.approx(2.0)
    assert got.iloc[4] == pytest.approx(2.0)


def test_cov_matches_pandas():
    """滚动协方差与 pandas 对拍。"""
    df = _date_major()
    got = Cov(Field("close"), Field("volume"), 10).evaluate(df)
    want = (
        df.groupby("code", sort=False)[["close", "volume"]]
        .apply(lambda g: g["close"].rolling(10, min_periods=5).cov(g["volume"]))
        .reset_index(level=0, drop=True)
        .reindex(df.index)
    )
    assert np.allclose(got.to_numpy(), want.to_numpy(), equal_nan=True)


def test_skew_kurt_need_enough_points():
    """偏度至少 3 个点、峰度至少 4 个点，不足给 NaN。"""
    dates = pd.bdate_range("2023-01-01", periods=8)
    df = pd.DataFrame({"date": dates, "code": "A", "close": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 9.0]})
    sk = Skew(Field("close"), 5).evaluate(df)
    ku = Kurt(Field("close"), 5).evaluate(df)
    assert sk.iloc[:2].isna().all()
    assert ku.iloc[:3].isna().all()
    assert np.isfinite(sk.iloc[-1]) and np.isfinite(ku.iloc[-1])


def test_pow_and_logical_operators():
    """``**`` / ``&`` / ``|`` / ``~`` 重载后仍返回表达式。"""
    df = _date_major(n_dates=20)
    sq = (Field("close") ** 2).evaluate(df)
    assert np.allclose(sq.to_numpy(), (df["close"] ** 2).to_numpy())

    cube = (2 ** Field("close")).evaluate(df)  # 反向幂
    assert np.allclose(cube.to_numpy(), (2 ** df["close"]).to_numpy())

    cond = Field("close") > Field("low")
    both = (cond & (Field("volume") > 0)).evaluate(df)
    either = (cond | (Field("volume") > 0)).evaluate(df)
    neg = (~cond).evaluate(df)
    assert both.dtype == bool and either.dtype == bool and neg.dtype == bool
    assert (neg.to_numpy() == ~cond.evaluate(df).to_numpy()).all()
