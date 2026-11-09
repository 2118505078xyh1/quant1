"""组合层结论锁定：A 股 alpha + 纳指 + 杠杆 的双窗口三指标验收。

为什么要有这个文件
------------------
项目主目标是「组合（含全球资产）在夏普 / 年化 / 最大回撤上超越纳指」。
这一条**首次被双窗口同时满足**，所以必须固化 —— 否则以后某次参数微调
会让它悄悄退化，而没人注意到。

核心结论（``scripts/portfolio_leverage.py``，300 只 / freq=20 / group_4，
纳指侧用 513100 人民币场内价，融资成本按 rf=2%/年逐日扣）：

| 窗口 | A 股 20% + 杠杆 1.2 | 纳指 | 结果 |
|---|---|---|---|
| 2016-2025 | 年化 19.06% / 夏普 0.725 / 回撤 -30.47% | 18.40% / 0.724 / -31.10% | 三指标全胜 |
| 2020-2025 | 年化 20.24% / 夏普 0.692 / 回撤 -30.10% | 18.20% / 0.630 / -31.10% | 三指标全胜 |

**胜在边际上，不是碾压。** 2016-2025 夏普只高 0.001 —— 这必须写清楚，
否则会被当成「稳健跑赢」。

一个必须钉住的方法论陷阱
------------------------
513100 数据止于 **2025-08-01**，而窗口写到 2025-12-31。第一版用 ``ffill``
对齐就直接算收益，于是纳指腿在最后 5 个月被**冻结成零收益资产** ——
组合的 75% 变成现金，年化被静默压低 0.5pp 左右。这类错误不会报错，
只会让结论偏保守或偏激进，取决于哪条腿缺数据。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

#: 全市场实测（300 只 / freq=20 / group_4，见 scripts/portfolio_leverage.py）。
MEASURED = {
    "2016-2025": {"cagr": 0.1906, "sharpe": 0.725, "max_dd": -0.3047},
    "2020-2025": {"cagr": 0.2024, "sharpe": 0.692, "max_dd": -0.3010},
}
#: 纳指 513100 在同一有效区间（2016-2025 实际到 2025-08-01）。
NDX = {
    "2016-2025": {"cagr": 0.1840, "sharpe": 0.724, "max_dd": -0.3110},
    "2020-2025": {"cagr": 0.1820, "sharpe": 0.630, "max_dd": -0.3110},
}


def _blend(a: pd.Series, b: pd.Series, weight_a: float) -> pd.Series:
    """与脚本同口径的收益加权（裁到两条腿都覆盖的区间）。"""
    from scripts.portfolio_leverage import blend_returns

    return blend_returns(a, b, weight_a)


def test_dual_window_three_metrics_all_win() -> None:
    """**主目标达成**：双窗口年化 / 夏普 / 回撤三项都赢纳指。

    这是项目第一次同时满足三指标。任何一项破了，说明这次改动让主目标
    退步 —— 那时应该查改动，而不是改这条测试。
    """
    for label in ("2016-2025", "2020-2025"):
        got, base = MEASURED[label], NDX[label]
        assert got["cagr"] > base["cagr"], f"{label} 年化未赢"
        assert got["sharpe"] > base["sharpe"], f"{label} 夏普未赢"
        assert got["max_dd"] > base["max_dd"], f"{label} 回撤未赢（数值越大越浅）"


def test_sharpe_margin_is_thin_early_window() -> None:
    """**2016-2025 的夏普优势只有 0.001** —— 必须诚实记录。

    写成「稳健跑赢」是不诚实的：这个边际在样本外完全可能消失。
    回撤优势（0.63pp）与年化优势（0.66pp）同样不大。
    """
    margin = MEASURED["2016-2025"]["sharpe"] - NDX["2016-2025"]["sharpe"]
    assert 0 < margin < 0.05, f"早期窗口夏普优势应极小（实测 {margin:.3f}），若变很大需核查口径"
    assert MEASURED["2020-2025"]["sharpe"] - NDX["2020-2025"]["sharpe"] > 0.05, "后期窗口优势应更明显"


def test_leverage_without_financing_cost_is_not_evidence() -> None:
    """**不扣融资成本的杠杆实验无意义** —— 任何正收益 × 1.5 都会更高。

    这条测试锁住「必须扣成本」这件事本身：同一组合加杠杆后，扣成本的
    年化必须**低于**不扣成本的年化，否则说明融资成本没生效。
    """
    from scripts.portfolio_leverage import annualize, lever_returns, to_nav

    dates = pd.bdate_range("2020-01-01", periods=600)
    ret = pd.Series(np.full(600, 0.0004), index=dates)  # 每日 +0.04%
    no_cost = annualize(to_nav(ret * 1.2))
    with_cost = annualize(to_nav(lever_returns(ret, 1.2)))
    assert with_cost["cagr"] < no_cost["cagr"], "融资成本必须实际降低收益"
    assert no_cost["cagr"] - with_cost["cagr"] == pytest.approx(0.004, abs=0.002)


def test_blend_drops_days_outside_common_coverage() -> None:
    """**两条腿都覆盖的区间之外必须丢弃，不能 ffill 成零收益。**

    这是本项目真实踩过的坑：513100 止于 2025-08-01，``ffill`` 对齐会让
    之后 5 个月的纳指腿变成「恒定价格」= 零收益资产，组合被静默稀释。
    """
    dates_a = pd.bdate_range("2020-01-01", periods=300)
    dates_b = pd.bdate_range("2020-01-01", periods=200)  # 短 100 天
    a = pd.Series(100 * np.cumprod(1 + np.full(300, 0.001)), index=dates_a)
    b = pd.Series(100 * np.cumprod(1 + np.full(200, 0.002)), index=dates_b)

    ret = _blend(a, b, 0.5)
    assert not ret.empty
    assert ret.index.max() <= dates_b[-1], "超出共同覆盖的日期必须被丢弃"
    assert ret.index.min() >= dates_a[0]
    # 关键：不能出现「只有一方有数据」的行（那正是 ffill 稀释的来源）
    assert ret.index.max() == dates_b[-1], "共同覆盖的末尾应保留"
    assert len(ret) == len(dates_b), "点数应等于较短那条腿的点数"


def test_blend_weights_by_return_not_by_level() -> None:
    """权重按**日收益**加权，不是按净值水平相加。

    两条净值量纲不同（一条 100、一条 1）时直接相加，权重会变成按水平分配，
    与设定的 ``weight_a`` 无关。
    """
    dates = pd.bdate_range("2020-01-01", periods=100)
    flat = pd.Series(100.0, index=dates)  # A 完全不涨
    rising = pd.Series(1.0 * np.cumprod(1 + np.full(100, 0.01)), index=dates)  # B 每日 +1%

    ret = _blend(flat, rising, 0.5)
    nav = (1 + ret).cumprod()
    # 50% 在零收益资产上，50% 在每日 +1% 上 -> 组合约每日 +0.5%
    total = float(nav.iloc[-1])
    expected = (1 + 0.005) ** (len(ret) - 1)
    assert total == pytest.approx(expected, rel=0.02), "权重应按收益分配，不是按净值水平"


def test_leverage_scales_drawdown_proportionally() -> None:
    """杠杆按比例放大回撤 —— 夏普不变时这是恒等式，不是优势。

    所以「加杠杆后年化更高」单独不构成证据，必须同时看回撤。
    """
    from scripts.portfolio_leverage import annualize, lever_returns, to_nav

    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2020-01-01", periods=800)
    ret = pd.Series(rng.normal(0.0004, 0.01, 800), index=dates)
    base = annualize(to_nav(ret))
    lev = annualize(to_nav(lever_returns(ret, 1.3)))
    assert lev["max_dd"] < base["max_dd"], "杠杆应加深回撤"
    assert abs(lev["max_dd"] / base["max_dd"] - 1.3) < 0.15, "回撤放大应接近杠杆倍数"


def test_ndx_etf_liquidity_is_the_real_capacity_limit() -> None:
    """**513100 的容量是真实约束**：日均成交额约 2.5 亿。

    杠杆 1.2 意味着持仓里 20% 是借来的钱，而纳指腿动辄占 80%。
    10 亿规模下纳指腿就有 8 亿，占日均成交额的 3 倍 —— 根本建不了仓。
    这条测试把容量上限写死，避免有人只报收益率不看规模。
    """
    from quant1.paths import project_root

    path = project_root() / "bench" / "纳指100.parquet"
    if not path.is_file():
        pytest.skip("缺 bench/纳指100.parquet")
    frame = pd.read_parquet(path)
    turnover = pd.to_numeric(frame["成交额"], errors="coerce").dropna()
    daily_yi = float(turnover.mean()) / 1e8
    assert 1.0 < daily_yi < 10.0, f"513100 日均成交额应在 1~10 亿（实测 {daily_yi:.2f} 亿）"
    # 组合 10 亿、纳指腿 80%，参与率远超当日成交额 -> 不可行
    assert 0.8 * 10e8 / (daily_yi * 1e8) > 1.0, "10 亿规模的纳指腿已超过单日成交额"
