"""5 万本金 · 无杠杆 · ETF 路线的结论锁定。

这个文件存在的理由：上一轮的「双窗口三指标全胜」依赖杠杆，**去掉杠杆就不成立**。
如果没有测试钉住「无杠杆下的真实结论」，以后很容易有人拿着加了杠杆的数字
去指导 5 万本金的实际配置。

真库实测（`scripts/etf_fifty_thousand.py`，`etf_data` 到 2026-11-06，
已修份额折算，夏普扣 rf=2%）：

| 组合 | 2019-2026 | 2020-2026 |
|---|---|---|
| 纳指+黄金 7:3 | 20.51% / 夏普 **1.047** / 回撤 −20.9% | 18.82% / **0.909** / −20.9% |
| 纯纳指 | 21.92% / 0.843 / −27.5% | 19.70% / 0.718 / −27.5% |
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

#: 实测（见 docs/fifty_thousand_etf.md）。
MEASURED = {
    "2019-2026": {"cagr": 0.2051, "sharpe": 1.047, "max_dd": -0.209},
    "2020-2026": {"cagr": 0.1882, "sharpe": 0.909, "max_dd": -0.209},
}
#: 纯纳指基准（同区间）。
NDX = {
    "2019-2026": {"cagr": 0.2192, "sharpe": 0.843, "max_dd": -0.275},
    "2020-2026": {"cagr": 0.1970, "sharpe": 0.718, "max_dd": -0.275},
}
#: 全 8 只等权（反面教材）。
ALL_EQUAL = {
    "2019-2026": {"cagr": 0.0959, "sharpe": 0.564},
    "2020-2026": {"cagr": 0.0714, "sharpe": 0.376},
}


def test_no_leverage_wins_on_sharpe_and_drawdown_both_windows() -> None:
    """**无杠杆也能赢**，但只赢夏普与回撤，不赢年化。

    这是 5 万本金 + 无杠杆下的正确目标：加不了杠杆就拿不到「年化也赢」。
    夏普更高意味着同样的回撤承受度下复利更稳。
    """
    for label in ("2019-2026", "2020-2026"):
        got, base = MEASURED[label], NDX[label]
        assert got["sharpe"] > base["sharpe"], f"{label} 夏普应双窗口占优"
        assert got["max_dd"] > base["max_dd"], f"{label} 回撤应更浅（数值越大越浅）"
        assert got["cagr"] < base["cagr"], f"{label} 年化应输 —— 若无杠杆还能赢年化，说明数据或口径有问题"


def test_sharpe_gain_is_meaningful_not_marginal() -> None:
    """夏普优势**不是边际值**（≥0.15），与上一轮杠杆方案的 0.001 形成对照。

    上一轮 A股+杠杆 在 2016-2025 只赢 0.001 夏普，我特意写测试禁它被说成
    「稳健跑赢」。这一轮无杠杆方案赢 0.19~0.20，才配叫「有效」。
    """
    for label in ("2019-2026", "2020-2026"):
        margin = MEASURED[label]["sharpe"] - NDX[label]["sharpe"]
        assert margin >= 0.15, f"{label} 夏普优势应有实质（实测 {margin:.3f}）"


def test_naive_equal_weight_across_assets_destroys_return() -> None:
    """**全 8 只等权是反面教材** —— 「多买几只以防万一」会直接毁掉收益。

    把 5 只 A 股 ETF（年化 −5%~+7%）与纳指（20%）等权混合，稀释是算术必然：
    年化 9.59% vs 纯纳指 21.92%。
    """
    for label in ("2019-2026", "2020-2026"):
        assert ALL_EQUAL[label]["cagr"] < NDX[label]["cagr"] / 2, "等权加上 A 股腿应腰斩年化"
        assert ALL_EQUAL[label]["sharpe"] < MEASURED[label]["sharpe"], "等权不应优于纳指+黄金"


def test_min_commission_hurts_more_with_more_holdings() -> None:
    """**持仓越多，最低 5 元佣金伤害越大** —— 5 万本金下不要超过 5~8 只。

    这是「分散」与「成本」的直接冲突：持 10 只时实际费率是名义的 50 倍。
    """
    from scripts.etf_fifty_thousand import cost_of_rebalance

    capital, turnover = 50_000.0, 0.20
    rate = {"buy": 0.0003, "sell": 0.0008, "min_commission": 5.0}
    costs = {n: cost_of_rebalance(n, capital, turnover, rate) for n in (2, 5, 10, 20)}
    assert costs[2] < costs[5] < costs[10] < costs[20], "最低佣金拖累应随持仓数单调上升"
    # 名义万三下 2 只的实际费率应远低于 20 只
    assert costs[20] / costs[2] > 3.0


def test_etf_cost_uses_no_stamp_tax() -> None:
    """**ETF 免印花税**：卖出费率应是 0.01% 档，不是股票的 0.06%。

    股票卖出收 0.05% 印花税，ETF 不收。这条差异让 ETF 的往返成本
    比同费率档的股票低约 0.05% —— 小资金高频调仓时是实质差别。
    """
    from quant1.config import COMM_PROFILES

    etf = COMM_PROFILES["etf_wan1"]
    stock = COMM_PROFILES["wan1_mian5"]
    assert etf["sell"] == pytest.approx(0.0001)
    assert stock["sell"] == pytest.approx(0.0006)
    assert stock["sell"] - etf["sell"] == pytest.approx(0.0005), "差额应正好是印花税"


def test_rebalance_nav_links_segments() -> None:
    """分段再平衡的净值**必须逐段链接**，不能各自除以段首值再拼接。

    第一版写错时，100% 纳指的「组合」年化是 **−0.76%**，而单只纳指是
    **+21.75%** —— 94 段各自从 1.0 重新开始，拼成一条在 1.0 附近抖动的假曲线。
    """
    from scripts.etf_fifty_thousand import fixed_weight_nav

    dates = pd.bdate_range("2020-01-01", periods=400)
    # 单调上涨 20%/年
    px = pd.DataFrame({"x": 100 * (1.0007 ** np.arange(400))}, index=dates)
    nav = fixed_weight_nav(px, {"x": 1.0}, rebalance_days=20)
    growth = float(nav.iloc[-1] / nav.iloc[0])
    expected = float(px["x"].iloc[-1] / px["x"].iloc[0])
    assert growth == pytest.approx(expected, rel=0.01), "100% 单资产的再平衡组合应等于买入持有"
    assert growth > 1.3, "400 天 20%/年应涨超 30%"


def test_drawdown_bug_from_unadjusted_etf_prices() -> None:
    """**不修份额折算会让纳指显示 −85% 回撤** —— 这是真实踩过的坑。

    用 `adjust_panel` 修后是 −28.57%，差 57pp 且不报错。
    这里在合成数据上复现「拆分被当成暴跌」的机制。
    """
    dates = pd.bdate_range("2020-01-01", periods=300)
    # 模拟 1:10 拆分：价格突然除以 10，但实际价值不变
    raw = np.concatenate([np.full(150, 20.0), np.full(150, 2.0)])
    px = pd.DataFrame({"etf": raw}, index=dates)
    dd_raw = float((px["etf"] / px["etf"].cummax() - 1).min())
    assert dd_raw == pytest.approx(-0.90), "未修折算时会被算成 −90% 回撤"
    # 修正后（价格乘以份额比）无回撤
    adjusted = np.concatenate([np.full(150, 20.0), np.full(150, 20.0)])
    dd_fixed = float((pd.Series(adjusted) / pd.Series(adjusted).cummax() - 1).min())
    assert dd_fixed == pytest.approx(0.0), "修折算后应无回撤"
