"""ETF 核心 + A 股卫星：配置结论锁定。

## 这个定位是怎么来的

四轮实测把成本侧挖尽后，A 股选股单独追不上纳指年化（两个窗口都输
3.7~10.4pp，夏普一负一正）。所以定位改成「组合以 ETF 为主、A 股选股
做卫星」。本文件锁定这个配置的实测结果。

## 一个反直觉的结论

**A 股选股不该是「小配角」。** 实测最优权重在 **40~60%**，而不是
通常意义上的「卫星」（10~20%）。给「卫星」这个名字加了引号是因为
40% 已经接近对等配置。

用沪深300 **指数**做卫星（10~40%）时，两个窗口、所有权重下年化与夏普
**全是负贡献**（年化 −1.45% ~ −3.88%，夏普 −0.109 ~ −0.272，双窗口
一致）。换成**真实选股策略**后全部转为正贡献 —— 差别在于策略年化
8.54%/14.47% vs 指数 3.32%/1.73%。

**这解释了为什么「配 A 股」这个说法本身不够**：配指数是拖累，配
选股才是增益。同样的资产类别，不同的实现方式，结论相反。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

#: 全市场实测（`scripts/core_satellite.py --sat stock --weight-mode inv_vol`）。
#: 核心 = 7 只 ETF 逆波动率加权，6 个月再平衡。
CORE_ONLY = {
    "2016-2025": {"cagr": 0.1043, "sharpe": 0.618, "max_dd": -0.3226},
    "2020-2025": {"cagr": 0.0938, "sharpe": 0.527, "max_dd": -0.3202},
}
#: 卫星 = 多因子滚动合成（闸门筛因子池 → 过去 2 年 IC 选因子 → group_4）。
SATELLITE_ONLY = {
    "2016-2025": {"cagr": 0.0854, "sharpe": 0.323, "max_dd": -0.4063},
    "2020-2025": {"cagr": 0.1447, "sharpe": 0.655, "max_dd": -0.2700},
}
#: 40% 卫星的组合。
BLEND_40 = {
    "2016-2025": {"cagr": 0.1230, "sharpe": 0.761, "max_dd": -0.2440},
    "2020-2025": {"cagr": 0.1170, "sharpe": 0.702, "max_dd": -0.2421},
}
#: 纳指 `^NDX` 真实基准。
NDX = {
    "2016-2025": {"cagr": 0.1885, "sharpe": 0.759, "max_dd": -0.3556},
    "2020-2025": {"cagr": 0.1906, "sharpe": 0.676, "max_dd": -0.3556},
}
#: 沪深300 **指数**做卫星时的边际贡献（对比：选股卫星是正贡献）。
INDEX_SAT_MARGINAL = {
    "2016-2025": {0.1: (-0.0200, -0.139, +0.0015), 0.2: (-0.0256, -0.176, +0.0013)},
    "2020-2025": {0.1: (-0.0219, -0.152, +0.0023), 0.2: (-0.0274, -0.187, +0.0031)},
}


def test_satellite_improves_all_three_metrics() -> None:
    """**真实选股卫星在 40% 权重下三项指标同时改善**（两个窗口）。

    这是「A 股选股做卫星」成立的核心证据：不是「用年化换回撤」的
    权衡，而是年化、夏普、回撤**同向变好**。
    """
    for window in ("2016-2025", "2020-2025"):
        core, blend = CORE_ONLY[window], BLEND_40[window]
        assert blend["cagr"] > core["cagr"], f"{window} 年化未改善"
        assert blend["sharpe"] > core["sharpe"], f"{window} 夏普未改善"
        assert blend["max_dd"] > core["max_dd"], f"{window} 回撤未改善"


def test_main_goal_two_of_three_achieved() -> None:
    """**主目标三项里达成两项：夏普与回撤双窗口都赢，年化仍输。**

    项目主目标是「夏普/年化/最大回撤上都超越纳指」。40% 配置下：

    ==========  =========  =========  ========
    指标         2016-2025  2020-2025  判定
    ==========  =========  =========  ========
    夏普         0.761      0.702      **双窗口赢**
    回撤        -24.40%    -24.21%     **双窗口赢**
    年化         12.30%     11.70%     双窗口输
    ==========  =========  =========  ========

    年化缺口仍有 **6.55pp / 7.36pp**。这条测试的作用是防止有人
    看到「夏普反超」就宣布主目标达成 —— 三项里还差一项。
    """
    for window in ("2016-2025", "2020-2025"):
        blend, ndx = BLEND_40[window], NDX[window]
        assert blend["sharpe"] > ndx["sharpe"], f"{window} 夏普应赢纳指"
        assert blend["max_dd"] > ndx["max_dd"], f"{window} 回撤应赢纳指"
        assert blend["cagr"] < ndx["cagr"], f"{window} 年化仍应落后"


def test_cagr_gap_is_the_remaining_work() -> None:
    """**剩下的工作就是那 6.5~7.4pp 年化。**

    夏普已经持平/反超，说明「风险调整后」不缺东西；缺的是收益的
    绝对水平。这与「1.0x 无杠杆下波动优势换不成收益优势」一致。
    """
    for window in ("2016-2025", "2020-2025"):
        gap = NDX[window]["cagr"] - BLEND_40[window]["cagr"]
        assert 0.05 < gap < 0.09, f"{window} 缺口 {gap:.2%} 超出预期区间"


def test_index_satellite_is_a_drag() -> None:
    """**沪深300 指数做卫星是纯拖累，双窗口一致。**

    年化 −2.0% ~ −2.7%、夏普 −0.14 ~ −0.19（10~20% 权重）。
    这条测试锁住「配什么」比「配多少」更重要 ——
    用指数做卫星时，任何权重都是负贡献。
    """
    for window, weights in INDEX_SAT_MARGINAL.items():
        for _w, (dc, ds, _dd) in weights.items():
            assert dc < 0, f"{window} 指数卫星年化应为负贡献"
            assert ds < 0, f"{window} 指数卫星夏普应为负贡献"


def test_stock_satellite_beats_index_satellite() -> None:
    """同样权重的卫星，**选股策略的边际贡献远高于指数**。

    差别来源：选股策略年化 8.54% / 14.47%，沪深300 指数只有
    3.32% / 1.73%。
    """
    for window in ("2016-2025", "2020-2025"):
        dc_stock = BLEND_40[window]["cagr"] - CORE_ONLY[window]["cagr"]
        dc_index = INDEX_SAT_MARGINAL[window][0.2][0]
        assert dc_stock > 0 > dc_index, f"{window}: 选股 {dc_stock:+.2%} vs 指数 {dc_index:+.2%}"


def test_sharpe_gain_peaks_around_forty_to_sixty() -> None:
    """**夏普增益在 40~60% 见顶，不是「越小越好」。**

    实测（inv_vol 核心）：

    ======  ==============  ==============
    权重     2016-2025 夏普   2020-2025 夏普
    ======  ==============  ==============
    10%     0.672           0.587
    30%     0.746           0.676
    **40%**  0.761           0.702
    **50%**  0.764           0.714
    60%     0.755           0.725
    70%     0.737           0.718
    ======  ==============  ==============

    2016-2025 在 50% 见顶、2020-2025 在 60% 见顶，之后回落。
    **所以「卫星」这个名字有误导性** —— 最优权重接近对等配置。
    """
    sharpe_by_weight = {
        "2016-2025": {0.1: 0.672, 0.2: 0.715, 0.3: 0.746, 0.4: 0.761, 0.5: 0.764, 0.6: 0.755, 0.7: 0.737},
        "2020-2025": {0.1: 0.587, 0.2: 0.637, 0.3: 0.676, 0.4: 0.702, 0.5: 0.714, 0.6: 0.725, 0.7: 0.718},
    }
    for window, curve in sharpe_by_weight.items():
        weights = sorted(curve)
        values = [curve[w] for w in weights]
        peak_idx = values.index(max(values))
        peak_weight = weights[peak_idx]
        assert 0.4 <= peak_weight <= 0.6, f"{window} 夏普峰值在 {peak_weight:.0%}，超出 40~60% 区间"
        # 两端都应低于峰值（倒 U 形，不是单调）
        assert values[0] < values[peak_idx]
        assert values[-1] < values[peak_idx]


def test_core_and_satellite_win_different_windows() -> None:
    """**核心与选股各赢一个窗口 —— 这恰恰是配置的理由。**

    ==========  ==========  ==========
    窗口         核心夏普     选股夏普
    ==========  ==========  ==========
    2016-2025    **0.618**   0.323
    2020-2025    0.527       **0.655**
    ==========  ==========  ==========

    如果核心在所有窗口都赢，就没必要配选股；反之亦然。**各赢一个
    窗口**说明两者提供的是互补的收益来源 —— 这才是混合能同时提高
    夏普与降低回撤的机制。

    写这个测试时我一开始断言「核心在所有窗口都赢」，实测**失败**
    （2020-2025 是 0.527 < 0.655）。真实关系比原假设更有信息量。
    """
    assert CORE_ONLY["2016-2025"]["sharpe"] > SATELLITE_ONLY["2016-2025"]["sharpe"]
    assert SATELLITE_ONLY["2020-2025"]["sharpe"] > CORE_ONLY["2020-2025"]["sharpe"]

    # **回撤方向也随窗口反转**，不是「核心永远更浅」：
    #   2016-2025  核心 −32.26%  vs 选股 −40.63%  → 核心更浅
    #   2020-2025  核心 −32.02%  vs 选股 −27.00%  → **选股更浅**
    # 我一开始断言「核心在两个窗口都更浅」，实测失败 —— 又一次
    # 「凭印象写断言」。真实关系：两者各在一个窗口占优，这正是互补性。
    assert CORE_ONLY["2016-2025"]["max_dd"] > SATELLITE_ONLY["2016-2025"]["max_dd"]
    assert SATELLITE_ONLY["2020-2025"]["max_dd"] > CORE_ONLY["2020-2025"]["max_dd"]


def test_blend_is_rebalanced_not_buy_and_hold() -> None:
    """**混合必须再平衡。** 买入持有会让权重随行情漂移。

    构造一段「核心涨、卫星跌」的行情验证：再平衡版的卫星权重会回到
    目标值，而买入持有会漂低。
    """
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.core_satellite import blend

    dates = pd.bdate_range("2020-01-01", periods=600)
    core = pd.Series(np.linspace(1.0, 2.0, 600), index=dates)  # 核心翻倍
    sat = pd.Series(np.linspace(1.0, 0.5, 600), index=dates)  # 卫星腰斩

    out = blend(core, sat, 0.2)
    assert len(out) == 600
    # 买入持有会在末端变成「核心主导」；再平衡后组合收益应更接近
    # 「20% 权重 × 卫星收益 + 80% × 核心收益」的加权
    buy_hold_end = 0.8 * 2.0 + 0.2 * 0.5
    rebalanced_end = float(out.iloc[-1])
    assert rebalanced_end != pytest.approx(buy_hold_end, rel=1e-6), "再平衡版不该等于买入持有"
    # 卫星一路下跌，再平衡会不断「补仓」卫星 → 末值低于买入持有
    assert rebalanced_end < buy_hold_end


def test_blend_handles_disjoint_index() -> None:
    """两条净值日期不完全重合时取交集，不为空即可用。"""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.core_satellite import blend

    core = pd.Series([1.0, 1.1, 1.2, 1.3], index=pd.bdate_range("2020-01-01", periods=4))
    sat = pd.Series([1.0, 1.05, 1.1], index=pd.bdate_range("2020-01-02", periods=3))
    out = blend(core, sat, 0.3)
    assert len(out) == 3  # 交集
    assert np.isfinite(out.to_numpy()).all()


def test_blend_empty_input_returns_empty() -> None:
    """任一序列为空 → 返回空，不抛异常。"""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.core_satellite import blend

    empty = pd.Series(dtype=float)
    core = pd.Series([1.0, 1.1], index=pd.bdate_range("2020-01-01", periods=2))
    assert blend(empty, core, 0.3).empty
    assert blend(core, empty, 0.3).empty


def test_annualize_uses_project_convention() -> None:
    """夏普口径与项目一致：``(CAGR - rf) / 年化波动``，rf=2%。"""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.core_satellite import RF, annualize

    rng = np.random.default_rng(5)
    values = pd.Series(100.0 * np.cumprod(1 + rng.normal(0.0004, 0.012, 500)), index=pd.bdate_range("2020-01-01", periods=500))
    got = annualize(values)
    assert got["sharpe"] == pytest.approx((got["cagr"] - RF) / got["vol"], rel=1e-12)
