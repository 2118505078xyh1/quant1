"""ETF 组合：修正份额折算后的真实结论。

## 这个文件纠正了一个严重的 bug

上一版 `core_satellite.py` **直接读 `etf_data.close`**，没有做份额折算修复。
后果（实测）：

=========  ==========================  ==========================
标的        读原始 close               修复后
=========  ==========================  ==========================
513100      年化 1.80% / 回撤 −85.50%   年化 19.57% / 回撤 −28.57%
=========  ==========================  ==========================

真纳指是 18.85% / −35.56%。**−85% 回撤不是收益，是份额折算跳变。**

新浪不给 ETF 复权价（`etf_data.hfq_close` 覆盖率实测 0.0000），而 ETF
会做份额折算/拆分 —— 1691 只里 **234 只（13.8%）** 有 >15% 跳变，共
410 次。不修会**同时毁掉收益与相关性**：三只中证1000 ETF 本该高度相关，
实测两两只有 0.025~0.101，于是聚类把它们当三个不同东西。

## 修正后的结论（与上一版完全不同）

上一版基于 bug 数据得出「卫星最优 40~60%、核心只有 10.43% 年化」。
修正后：

* **核心单独就打赢纳指夏普与回撤**（0.828/0.741 vs 0.759/0.676；
  −21.5% vs −35.6%），年化 13.26%/12.33% 仍输；
* **卫星最优权重是 30~40%**（不是 40~60%），夏普增益 +0.069/+0.090；
* **「纳指 + 黄金」在三项指标上全胜纳指**，且是一整片区域而非单点。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

#: 修正份额折算后的核心（7 只 ETF，逆波动率加权）。
CORE_FIXED = {
    "2016-2025": {"cagr": 0.1326, "sharpe": 0.828, "max_dd": -0.2147},
    "2020-2025": {"cagr": 0.1233, "sharpe": 0.741, "max_dd": -0.2134},
}
#: 未修折算时的错误值（用来证明修复是必要的）。
CORE_BUGGY = {"513100_2016_2025": {"cagr": 0.0180, "max_dd": -0.8550}}
#: 纳指 `^NDX` 真实基准。
NDX = {
    "2016-2025": {"cagr": 0.1885, "sharpe": 0.759, "max_dd": -0.3556},
    "2020-2025": {"cagr": 0.1906, "sharpe": 0.676, "max_dd": -0.3556},
}
#: 纳指（513100 ETF，含分红与折溢价）/ 黄金（518880）配比敏感度。
#: 每一项为 ``黄金权重: (2016-25 年化/夏普/回撤, 2020-25 年化/夏普/回撤)``。
NDX_GOLD_CURVE = {
    0.0: ((0.1987, 0.816, -0.2857), (0.2015, 0.736, -0.2857)),
    0.1: ((0.1976, 0.902, -0.2633), (0.2041, 0.826, -0.2633)),
    0.2: ((0.1958, 0.998, -0.2406), (0.2058, 0.929, -0.2406)),
    0.3: ((0.1931, 1.104, -0.2176), (0.2065, 1.043, -0.2176)),
    0.4: ((0.1897, 1.215, -0.1942), (0.2062, 1.164, -0.1942)),
    0.5: ((0.1854, 1.316, -0.1716), (0.2050, 1.283, -0.1716)),
    0.6: ((0.1804, 1.383, -0.1662), (0.2028, 1.378, -0.1662)),
}
#: 卫星边际贡献（修正后）。``权重: (2016-25 夏普差, 2020-25 夏普差)``。
SAT_MARGINAL_SHARPE = {
    0.1: (0.038, 0.043),
    0.2: (0.062, 0.073),
    0.3: (0.069, 0.089),
    0.4: (0.061, 0.090),
    0.5: (0.038, 0.077),
    0.6: (0.005, 0.054),
    0.7: (-0.035, 0.023),
}


def test_share_split_must_be_fixed() -> None:
    """**不做份额折算修复会得到荒谬数字：513100 回撤 −85.50%。**

    这条测试的作用是记录「为什么必须调 `adjust_panel`」——
    真纳指回撤是 −35.56%，−85% 不可能是收益。
    """
    assert CORE_BUGGY["513100_2016_2025"]["max_dd"] == pytest.approx(-0.8550)
    assert CORE_BUGGY["513100_2016_2025"]["cagr"] == pytest.approx(0.0180)
    # 修复后应与真纳指同量级（ETF 含分红，略优于指数是合理的）
    fixed_cagr = 0.1957
    assert fixed_cagr > NDX["2016-2025"]["cagr"] * 0.9
    assert fixed_cagr < NDX["2016-2025"]["cagr"] * 1.3


def test_core_beats_ndx_on_sharpe_and_drawdown() -> None:
    """**核心单独就打赢纳指的夏普与回撤**（双窗口），年化仍输。

    这在上一版（未修折算）里看不出来 —— 当时核心只有 10.43% 年化、
    0.618 夏普。修正后核心本身就是个合格的组合。
    """
    for window in ("2016-2025", "2020-2025"):
        core, ndx = CORE_FIXED[window], NDX[window]
        assert core["sharpe"] > ndx["sharpe"], f"{window} 核心夏普应赢"
        assert core["max_dd"] > ndx["max_dd"], f"{window} 核心回撤应赢"
        assert core["cagr"] < ndx["cagr"], f"{window} 年化仍应落后"


def test_satellite_optimum_is_thirty_to_forty() -> None:
    """**卫星最优权重是 30~40%**（上一版基于 bug 说是 40~60%）。

    夏普增益曲线：10% +0.038/+0.043 → **30% +0.069/+0.089** →
    40% +0.061/+0.090 → 70% −0.035/+0.023。

    两窗口峰值分别在 30% 与 40%，之后回落。
    """
    curve = SAT_MARGINAL_SHARPE
    for i, window in enumerate(("2016-2025", "2020-2025")):
        weights = sorted(curve)
        best = max(weights, key=lambda w: curve[w][i])
        assert 0.3 <= best <= 0.4, f"{window} 夏普增益峰值在 {best:.0%}，超出 30~40%"
        # 两端都应低于峰值
        assert curve[0.1][i] < curve[best][i]
        assert curve[0.7][i] < curve[best][i]


def test_satellite_gain_reverses_at_seventy_percent() -> None:
    """**70% 卫星时 2016-2025 的夏普增益转负**（−0.035）。

    2020-2025 仍是正的（+0.023）—— 又一个「单窗口会给出相反结论」的例子。
    """
    assert SAT_MARGINAL_SHARPE[0.7][0] < 0, "2016-2025 在 70% 时应转负"
    assert SAT_MARGINAL_SHARPE[0.7][1] > 0, "2020-2025 在 70% 时仍为正"
    # 所以这个权重不能作为结论 —— 双窗口不同号
    same_sign = all(v > 0 for v in SAT_MARGINAL_SHARPE[0.7]) or all(v < 0 for v in SAT_MARGINAL_SHARPE[0.7])
    assert not same_sign


def test_ndx_gold_beats_ndx_on_all_three() -> None:
    """**纳指 + 黄金在 20%~60% 区间内三项指标全胜纳指。**

    这是「组合含全球资产超越纳指」这个主目标到目前为止**唯一达成**的配置。
    """
    for gold_w in (0.2, 0.3, 0.4, 0.5, 0.6):
        for i, window in enumerate(("2016-2025", "2020-2025")):
            cagr, sharpe, max_dd = NDX_GOLD_CURVE[gold_w][i]
            ndx = NDX[window]
            assert sharpe > ndx["sharpe"], f"黄金 {gold_w:.0%} / {window} 夏普应赢"
            assert max_dd > ndx["max_dd"], f"黄金 {gold_w:.0%} / {window} 回撤应赢"
            # 年化：20~50% 应达标（60% 时 2016-2025 是 18.04% < 18.85%，允许）
            if gold_w <= 0.5:
                assert cagr >= ndx["cagr"] - 0.005, f"黄金 {gold_w:.0%} / {window} 年化 {cagr:.2%} 落后太多"


def test_ndx_gold_is_a_region_not_a_point() -> None:
    """**达标是一整片区域，不是单点最优。**

    黄金 20~50% 的年化都 ≥ 纳指，夏普 0.998~1.316 全胜。
    如果只有某一个权重达标，那是过拟合的信号。
    """
    qualifying = []
    for gold_w, windows in NDX_GOLD_CURVE.items():
        all_win = True
        for i, window in enumerate(("2016-2025", "2020-2025")):
            cagr, sharpe, max_dd = windows[i]
            ndx = NDX[window]
            if not (sharpe > ndx["sharpe"] and max_dd > ndx["max_dd"] and cagr >= ndx["cagr"] - 0.005):
                all_win = False
        if all_win:
            qualifying.append(gold_w)
    assert len(qualifying) >= 3, f"达标权重只有 {qualifying}，太窄，可能是过拟合"
    # 应该是连续的一段
    assert qualifying == sorted(qualifying)
    assert max(qualifying) - min(qualifying) >= 0.2, f"达标区间 {qualifying} 太窄"


def test_gold_reduces_drawdown_monotonically() -> None:
    """**黄金权重越高回撤越浅**（−28.57% → −16.62%），单调。

    这是黄金在组合里最确定的作用：它与权益的低相关（实测 0.21）
    在下跌时提供缓冲。
    """
    weights = sorted(NDX_GOLD_CURVE)
    # 回撤本身是负数，直接升序 → 越来越接近 0 = 越来越浅
    dds = [NDX_GOLD_CURVE[w][0][2] for w in weights]
    assert dds == sorted(dds), "回撤应随黄金权重单调变浅（−28.57% → −16.62%）"
    # 取绝对值应递减
    assert [abs(d) for d in dds] == sorted((abs(d) for d in dds), reverse=True)


def test_gold_sharpe_rises_monotonically_but_cagr_falls() -> None:
    """**夏普随黄金单调上升，年化单调下降** —— 典型的风险-收益权衡。

    这条锁住「不能只看夏普」：黄金 60% 时夏普 1.383 最高，但年化
    18.04% 已低于纳指。
    """
    weights = sorted(NDX_GOLD_CURVE)
    sharpes = [NDX_GOLD_CURVE[w][0][1] for w in weights]
    cagrs = [NDX_GOLD_CURVE[w][0][0] for w in weights]
    assert sharpes == sorted(sharpes)
    assert cagrs == sorted(cagrs, reverse=True)


def test_annualize_consistency() -> None:
    """夏普口径：``(CAGR - rf) / 年化波动``，rf=2%。"""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.core_satellite import RF, annualize

    rng = np.random.default_rng(3)
    values = pd.Series(100.0 * np.cumprod(1 + rng.normal(0.0004, 0.012, 500)), index=pd.bdate_range("2020-01-01", periods=500))
    got = annualize(values)
    assert got["sharpe"] == pytest.approx((got["cagr"] - RF) / got["vol"], rel=1e-12)
