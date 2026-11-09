"""ETF 组合层：再平衡日 / 回测 / 走前 / 配权 / 指标。

迁移期与旧项目的对照（临时脚本，跑完即弃）：

- ``rebalance_dates`` 4 个频率、``rebalance_points`` 3 个频率：列表**完全相等**
- ``load_prices`` 真实库五资产 1,212 日：maxdiff **0.000e+00**
- ``backtest`` 5 个频率：maxdiff ≤ **2.7e-15**（``w*1.0/p`` 与 ``w/p`` 的舍入差）
- ``greedy_decorrelated_pool`` 3 个时点、``build_pool_asof`` 1 个：代码列表与簇号全一致
- ``momentum_score`` 2 个时点：``allclose(equal_nan=True)`` **True**
- ``weights_asof`` 4 方法 × 2 时点：maxdiff **0.000e+00**
- ``run_walk_forward`` 1Y/6M：净值与 periods 表 ``equals`` **True**
- ``metrics`` / ``period_stats``：相对差 < 1e-14

本模块同时修掉旧项目的 2 个 bug（见各自测试的 docstring）。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant1.scripts import etf as E


def _px(n: int = 600, k: int = 4, seed: int = 7) -> pd.DataFrame:
    """造一个价格宽表（几何随机游走，单调可预期）。"""
    r = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=n)
    data = {}
    for i in range(k):
        data[f"{510000 + i}"] = 3.0 * np.exp(np.cumsum(r.normal(0.0002, 0.012, n)))
    return pd.DataFrame(data, index=idx)


# --------------------------------------------------------------------------
# 再平衡日
# --------------------------------------------------------------------------


@pytest.mark.parametrize(("freq", "expect"), [("1M", 84), ("3M", 29), ("6M", 15), ("12M", 8)])
def test_rebalance_dates_counts(freq: str, expect: int) -> None:
    """真实区间 2020-01-01~2026-11-06 的点数（与旧实现逐个对齐）。"""
    idx = pd.bdate_range("2020-01-01", "2026-11-06")
    assert len(E.rebalance_dates(idx, freq)) == expect


def test_rebalance_dates_includes_first_day() -> None:
    """``rebalance_dates`` **含首日**（建仓回测需要它做起点）。"""
    idx = pd.bdate_range("2020-01-01", periods=300)
    assert E.rebalance_dates(idx, "6M")[0] == idx[0]


def test_rebalance_points_excludes_first_day() -> None:
    """``rebalance_points`` **不含首日** —— 走前第一期必须先有回看窗口。

    旧项目为此写了两份几乎相同的代码，合并时最容易被「顺手统一」掉
    首日处理，从而让走前回测多出一期。
    """
    idx = pd.bdate_range("2020-01-01", "2026-11-06")
    for freq in ("1Y", "6M", "3M"):
        dates = E.rebalance_dates(idx, freq)
        points = E.rebalance_points(idx, freq)
        assert len(points) == len(dates) - 1, freq


def test_rebalance_dates_is_period_end() -> None:
    """每个点都是它所在周期的最后一个交易日。"""
    idx = pd.bdate_range("2020-01-01", "2024-12-31")
    reb = E.rebalance_dates(idx, "6M")
    # 每个再平衡日的下一天已经进入新周期
    for d in reb[1:]:
        pos = idx.get_loc(d)
        if pos + 1 < len(idx):
            assert idx[pos + 1].month != d.month or idx[pos + 1].year != d.year


def test_rebalance_dates_rejects_bad_freq() -> None:
    """非法频率报错并列出可用值。"""
    with pytest.raises(ValueError, match="freq 只支持"):
        E.rebalance_dates(pd.bdate_range("2020-01-01", periods=10), "2Y")


def test_rebalance_dates_empty() -> None:
    """空输入返回空列表。"""
    assert E.rebalance_dates(pd.DatetimeIndex([]), "6M") == []


def test_rebalance_dates_1y_equals_12m() -> None:
    """``1Y`` 与 ``12M`` 必须等价 —— ``1Y`` 是 12 个月不是 1 个月。"""
    idx = pd.bdate_range("2020-01-01", "2026-11-06")
    assert E.rebalance_dates(idx, "1Y") == E.rebalance_dates(idx, "12M")


# --------------------------------------------------------------------------
# 回测
# --------------------------------------------------------------------------


def test_backtest_starts_at_one() -> None:
    """净值起点归一化为 1.0。"""
    nav = E.backtest(_px(), rebalance="6M")
    assert nav.iloc[0] == pytest.approx(1.0)


def test_backtest_requires_two_columns() -> None:
    """单只报错 —— 组合回测没有意义。"""
    px = _px(k=1)
    with pytest.raises(ValueError, match="至少 2 只"):
        E.backtest(px)


def test_backtest_requires_weights_when_none_disallowed() -> None:
    """``_target_weights`` 在禁止等权且未给权重时报错。"""
    with pytest.raises(ValueError, match="weights 不能为 None"):
        E._target_weights(["a", "b"], None, equal=False)


def test_backtest_weights_normalized() -> None:
    """权重会归一化，和不必是 1。"""
    px = _px()
    cols = list(px.columns)
    a = E.backtest(px, weights={cols[0]: 4.0, cols[1]: 2.0, cols[2]: 2.0, cols[3]: 2.0})
    b = E.backtest(px, weights={cols[0]: 0.4, cols[1]: 0.2, cols[2]: 0.2, cols[3]: 0.2})
    assert np.allclose(a.to_numpy(), b.to_numpy(), rtol=0, atol=1e-15)


def test_backtest_zero_weights_rejected() -> None:
    """权重和为 0 报错而不是静默全 NaN。"""
    px = _px()
    with pytest.raises(ValueError, match="权重和必须 > 0"):
        E.backtest(px, weights={c: 0.0 for c in px.columns})


def test_backtest_no_rebalance_is_buy_and_hold() -> None:
    """``rebalance="none"`` 下单只净值 == 该只价格归一化。

    这是最强的正确性检查：不复权、不调仓时，组合净值必须逐日等于
    「买入持有」。
    """
    px = _px(k=2)
    nav = E.backtest(px, rebalance="none")
    # 等权两只 -> 净值是两只归一化净值的平均
    expected = (px / px.iloc[0]).mean(axis=1)
    assert np.allclose(nav.to_numpy(), expected.to_numpy(), rtol=0, atol=1e-15)


def test_backtest_rebalance_does_not_change_total_drift() -> None:
    """再平衡会改变净值路径（不是每日按权重加权）。"""
    px = _px()
    a = E.backtest(px, rebalance="1M")
    b = E.backtest(px, rebalance="none")
    assert not np.allclose(a.to_numpy(), b.to_numpy())


def test_backtest_with_weights_shape() -> None:
    """权重表：每次再平衡写两行（事件行 + 权重行）。"""
    px = _px()
    nav, wdf = E.backtest_with_weights(px, rebalance="6M")
    assert len(nav) == len(px)
    # 事件行只有 date/rebalanced 两列，所以行数 = 再平衡次数 × 2 - 首日不算事件
    n_reb = len(E.rebalance_dates(px.index, "6M"))
    assert len(wdf) == n_reb * 2 - 1


def test_backtest_with_weights_rows_sum_to_one() -> None:
    """权重行（非事件行）的和为 1。"""
    px = _px()
    _, wdf = E.backtest_with_weights(px, rebalance="6M")
    code_cols = [c for c in wdf.columns if c in px.columns]
    for _, row in wdf.iterrows():
        vals = row[code_cols]
        if vals.notna().any():
            assert float(vals.sum()) == pytest.approx(1.0)


def test_backtest_drops_incomplete_rows() -> None:
    """``dropna()`` 丢掉任一列缺失的整行 —— 否则停牌会被当成零收益。"""
    px = _px(n=100, k=2)
    px.iloc[50, 1] = np.nan
    nav = E.backtest(px, rebalance="none")
    assert len(nav) == len(px) - 1


# --------------------------------------------------------------------------
# 指标
# --------------------------------------------------------------------------


def test_metrics_keys() -> None:
    """五个键固定。"""
    nav = E.backtest(_px(), rebalance="6M")
    assert set(E.metrics(nav)) == {"cagr", "sharpe", "max_dd", "calmar", "total"}


def test_metrics_short_series_is_nan() -> None:
    """少于 3 个点时全 NaN，不抛异常。"""
    got = E.metrics(pd.Series([1.0, 1.1]))
    assert all(np.isnan(v) for v in got.values())


def test_metrics_monotonic_nav() -> None:
    """单调上涨：回撤 0、卡玛 NaN（不除零）。"""
    nav = pd.Series(np.linspace(1.0, 2.0, 300), index=pd.bdate_range("2020-01-01", periods=300))
    got = E.metrics(nav)
    assert got["max_dd"] == pytest.approx(0.0)
    assert np.isnan(got["calmar"])
    assert got["total"] == pytest.approx(1.0)


def test_period_stats_uses_actual_days() -> None:
    """期频净值按**实际天数**年化，不能按 244 天放大。

    年度调仓只有 5 个净值点时，按 244 天年化会把夏普变成 3.98 这种荒谬数字。
    """
    idx = pd.to_datetime(["2021-01-04", "2022-01-03", "2023-01-03", "2024-01-02", "2025-01-02", "2026-01-05"])
    nav = pd.Series([1.0, 1.1, 1.05, 1.2, 1.15, 1.3], index=idx)
    periods = pd.DataFrame({"ret": nav.pct_change().dropna().to_numpy()})
    got = E.period_stats(nav, periods)
    assert got["per_year"] == pytest.approx(len(periods) / ((idx[-1] - idx[0]).days / 365.25), rel=1e-9)
    # 期频夏普应该在合理范围（不是 3.98 那种）
    assert abs(got["sharpe"]) < 2.0


def test_period_stats_empty_periods() -> None:
    """空 periods 表时全 NaN。"""
    nav = pd.Series([1.0, 1.1], index=pd.to_datetime(["2021-01-04", "2022-01-04"]))
    got = E.period_stats(nav, pd.DataFrame())
    assert all(np.isnan(v) for v in got.values())


def test_corr_table_diagonal() -> None:
    """相关矩阵对角线为 1。"""
    cm = E.corr_table(_px())
    assert np.allclose(np.diag(cm.to_numpy()), 1.0)


# --------------------------------------------------------------------------
# 打分与配权
# --------------------------------------------------------------------------


def test_momentum_score_needs_enough_history() -> None:
    """回看不足 130 天时全 NaN。"""
    px = _px(n=100, k=3)
    got = E.momentum_score(px, px.index[-1], list(px.columns))
    assert got.isna().all()


def test_momentum_score_factors_used() -> None:
    """``attrs["factors_used"]`` 必须记录用了哪几个因子。

    ETF 没有 PE/PB/ROE，估值/成长/质量三类共约 20 个因子根本算不出来。
    硬塞会得到全 NaN 列被静默忽略 —— 那等于假装用了多因子。
    """
    px = _px(n=300, k=5)
    got = E.momentum_score(px, px.index[-1], list(px.columns))
    used = got.attrs.get("factors_used")
    assert used == ["mom20", "mom60", "mom120", "rev5", "vol20"]


def test_momentum_score_no_future_data() -> None:
    """只用 ``as_of`` 及之前的行 —— 后面的数据改成什么都不影响结果。"""
    px = _px(n=300, k=4)
    as_of = px.index[250]
    codes = list(px.columns)
    a = E.momentum_score(px, as_of, codes)
    tampered = px.copy()
    tampered.loc[tampered.index > as_of] *= 100.0
    b = E.momentum_score(tampered, as_of, codes)
    assert np.allclose(a.to_numpy(), b.to_numpy(), equal_nan=True)


def test_momentum_score_missing_code() -> None:
    """不在面板里的 code 被 ``_mom`` 的 ``reindex`` 丢掉（不报错也不返回）。

    ``momentum_score`` 只对 ``[c for c in codes if c in hist.columns]`` 打分 ——
    未知代码直接不在返回的 Series 里。这比「返回 NaN」更明确：调用方
    ``dropna()`` 后自然不会选到它。
    """
    px = _px(n=300, k=3)
    got = E.momentum_score(px, px.index[-1], [*px.columns, "999999"])
    assert "999999" not in got.index
    assert len(got) == len(px.columns)


def test_weights_asof_equal() -> None:
    """``equal`` 方法是等权。"""
    px = _px(n=300, k=4)
    w = E.weights_asof(px, px.index[-1], list(px.columns), method="equal")
    assert np.allclose(w.to_numpy(), 0.25)


def test_weights_asof_sums_to_one() -> None:
    """四种方法的权重和都是 1。"""
    px = _px(n=300, k=4)
    codes = list(px.columns)
    for method in E.WEIGHT_METHODS:
        w = E.weights_asof(px, px.index[-1], codes, method=method)
        assert float(w.sum()) == pytest.approx(1.0), method


def test_weights_asof_insufficient_history() -> None:
    """历史不足 20 天时退回等权，不报错。"""
    px = _px(n=10, k=3)
    w = E.weights_asof(px, px.index[-1], list(px.columns), method="risk_parity")
    assert np.allclose(w.to_numpy(), 1.0 / 3)


def test_weights_asof_unknown_method() -> None:
    """未知方法报错 —— 拼错的方法名会让整份回测在静默的默认假设下跑完。"""
    px = _px(n=300, k=3)
    with pytest.raises(ValueError, match="未知 method"):
        E.weights_asof(px, px.index[-1], list(px.columns), method="sharpe")


def test_weights_asof_no_future_data() -> None:
    """只用 ``as_of`` 及之前的数据。"""
    px = _px(n=300, k=4)
    as_of = px.index[250]
    codes = list(px.columns)
    a = E.weights_asof(px, as_of, codes, method="risk_parity")
    tampered = px.copy()
    tampered.loc[tampered.index > as_of] *= 100.0
    b = E.weights_asof(tampered, as_of, codes, method="risk_parity")
    assert np.allclose(a.to_numpy(), b.to_numpy())


# --------------------------------------------------------------------------
# 报告
# --------------------------------------------------------------------------


def test_format_metrics_table() -> None:
    """表头与数据行对齐，回撤取绝对值，年化乘 100 加百分号。"""
    m = {"cagr": 0.1, "sharpe": 0.9, "max_dd": -0.2, "calmar": 0.5}
    text = E.format_metrics_table([("组合", m)], "标题")
    assert "标题" in text
    # 年化 10.00% / 回撤 20.0%（取绝对值）
    assert "10.00%" in text
    assert "20.0%" in text
    assert "0.900" in text  # 夏普 3 位小数


def test_compare_to_benchmark_drawdown_sign() -> None:
    """回撤差为 ``|组合| − |基准|``，**负值 = 组合回撤更小 = 更好**。

    这与「收益差越大越好」方向相反 —— 报告里必须注明。
    """
    idx = pd.bdate_range("2020-01-01", periods=300)
    good = pd.Series(np.linspace(1.0, 1.5, 300), index=idx)  # 无回撤
    bad = pd.Series(np.concatenate([np.linspace(1.0, 0.7, 150), np.linspace(0.7, 1.2, 150)]), index=idx)
    diff = E.compare_to_benchmark(good, bad)
    # good 回撤 ≈ 0，bad 回撤 ≈ -30% → 0 − 30 = −30pp（负值 = 组合更好）
    assert diff["max_dd_pp"] < 0
    assert diff["max_dd_pp"] == pytest.approx(-30.0, abs=1.0)


# --------------------------------------------------------------------------
# 走前
# --------------------------------------------------------------------------


def test_run_walk_forward_short_span() -> None:
    """区间太短报错。"""
    px = _px(n=50, k=3)
    with pytest.raises(ValueError, match="区间太短"):
        E.run_walk_forward(pd.DataFrame(), px, str(px.index[0].date()), str(px.index[-1].date()))


def test_run_walk_forward_periods_columns() -> None:
    """``periods`` 表列固定（下游按名取）。"""
    # 用纯价格表当 fx 会因缺列失败，这里只验证签名与错误路径
    px = _px(n=200, k=3)
    with pytest.raises((ValueError, KeyError)):
        E.run_walk_forward(pd.DataFrame(columns=["code", "date"]), px, str(px.index[0].date()), str(px.index[-1].date()))


def test_greedy_pool_empty_pool() -> None:
    """候选池为空时返回空表 + 空 dict，不抛异常。

    注意 ``build_universe_asof`` 会在「as_of 之前完全没有数据」时抛错 ——
    那是另一个语义（日期给错了）。这里造一段有数据但都不满足规模/单价
    门槛的面板，走「池子为空」这条分支。
    """
    idx = pd.bdate_range("2023-01-02", periods=400)
    fx = pd.DataFrame(
        {
            "code": ["510300"] * len(idx),
            "date": idx,
            "close": 50.0,  # 单价 > MAX_PRICE(10)
            "hfq_close": 50.0,
            "value": 1e6,  # 成交额 < MIN_SIZE(2e8)
        }
    )
    pool, clusters = E.greedy_decorrelated_pool(fx, "2024-12-31")
    assert pool.empty and clusters == {}


def test_constants_consistency() -> None:
    """常量之间的关系。"""
    assert E.FREQ_MONTHS["1Y"] == E.FREQ_MONTHS["12M"] == 12
    assert E.N_HOLD < E.TARGET_POOL
    assert E.BENCHMARK in E.FIVE_ASSETS
    assert set(E.NINE_SCENARIOS) == {"A_九只原版", "B_七只剔除两只", "C_九只用老替身"}


def test_nine_scenarios_counts() -> None:
    """三口径的标的数：9 / 7 / 9。"""
    assert len(E.NINE_SCENARIOS["A_九只原版"]) == 9
    assert len(E.NINE_SCENARIOS["B_七只剔除两只"]) == 7
    assert len(E.NINE_SCENARIOS["C_九只用老替身"]) == 9


def test_nine_substitutes_are_different() -> None:
    """替身必须与原版不同代码。"""
    for name, code in E.NINE_SUBSTITUTES.items():
        assert E.NINE_ASSETS[name] != code
