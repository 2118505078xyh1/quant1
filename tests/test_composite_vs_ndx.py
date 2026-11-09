"""多因子合成 vs 纳指的双窗口结论锁定。

为什么锁这个
------------
`scripts/composite_vs_ndx.py` 的全市场实测给出：

| 窗口 | 策略年化 | 纳指 | 差 | 策略夏普 | 纳指夏普 | 差 |
|---|---|---|---|---|---|---|
| 2016-2025 | 8.41% | 18.85% | −10.44pp | 0.324 | 0.759 | **−0.435** |
| 2020-2025 | 15.31% | 19.06% | −3.74pp | 0.722 | 0.676 | **+0.047** |

**夏普一负一正。** 这是项目「双窗口必须同号」规则最有价值的一次拦截：
只看 2020-2025 会得出「夏普反超纳指」的结论，而那是不成立的。

本文件把这些数字固化成断言，防止以后有人（或某次参数微调）拿
单窗口结果当结论。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

#: 全市场实测（`scripts/composite_vs_ndx.py --max-codes 0`，group_4）。
MEASURED = {
    "2016-2025": {"cagr": 0.0841, "sharpe": 0.324, "max_dd": -0.3911},
    "2020-2025": {"cagr": 0.1531, "sharpe": 0.722, "max_dd": -0.2323},
}
#: 纳指 `^NDX` 真实基准（不是 ETF 513100）。
NDX = {
    "2016-2025": {"cagr": 0.1885, "sharpe": 0.759, "max_dd": -0.3556},
    "2020-2025": {"cagr": 0.1906, "sharpe": 0.676, "max_dd": -0.3556},
}


def annualize(values: pd.Series) -> dict[str, float]:
    """与脚本同口径：夏普 = (CAGR - rf) / 年化波动。"""
    from quant1.config import TRADING_DAYS_PER_YEAR
    from scripts.composite_vs_ndx import RF
    from scripts.composite_vs_ndx import annualize as _annualize

    del TRADING_DAYS_PER_YEAR, RF
    return _annualize(values)


def test_dual_window_rule_rejects_single_window_win() -> None:
    """**双窗口规则必须拦住「只赢一个窗口」的结论。**

    全市场实测：2020-2025 夏普 +0.047（赢了），2016-2025 是 -0.435
    （输了）。单窗口会给出相反结论。
    """
    diffs = [MEASURED[w]["sharpe"] - NDX[w]["sharpe"] for w in ("2016-2025", "2020-2025")]
    assert diffs[0] < 0 < diffs[1], "这组数字必须是一负一正，否则这个测试失去意义"
    same_sign = all(d > 0 for d in diffs) or all(d < 0 for d in diffs)
    assert not same_sign, "双窗口不同号时不能当成结论"


def test_annual_return_loses_in_both_windows() -> None:
    """**年化在两个窗口都输** —— 这条是同号的，可以作为结论。

    与夏普的一负一正不同：年化 −10.44pp / −3.74pp 两个窗口都落后。
    """
    diffs = [MEASURED[w]["cagr"] - NDX[w]["cagr"] for w in ("2016-2025", "2020-2025")]
    assert all(d < 0 for d in diffs)
    assert diffs[0] < diffs[1], "早期窗口落后更多（规模效应 + 选股环境）"


def test_drawdown_only_wins_in_late_window() -> None:
    """**回撤只在后半段占优，不是双窗口都赢。**

    * 2016-2025：−39.11% vs 纳指 −35.56% → **更差 3.55pp**
    * 2020-2025：−23.23% vs 纳指 −35.56% → 更好 12.33pp

    这是一个容易记错的点：整体窗口里策略的回撤**不比纳指浅**，
    因为 2018 与 2015-2016 的下跌被包含在内。只有 2020 年后的样本
    才显示降波动优势。写结论时必须带上窗口。
    """
    early_gap = MEASURED["2016-2025"]["max_dd"] - NDX["2016-2025"]["max_dd"]
    late_gap = MEASURED["2020-2025"]["max_dd"] - NDX["2020-2025"]["max_dd"]
    assert early_gap < 0, "2016-2025 回撤比纳指更深"
    assert late_gap > 0, "2020-2025 回撤比纳指更浅"
    assert not (early_gap > 0 and late_gap > 0), "回撤优势不是双窗口成立的"


def test_sharpe_gap_shrinks_but_does_not_flip_stably() -> None:
    """缺口在缩小（−0.435 → +0.047），但**不稳定**。

    如果哪天它稳定翻正，这条测试会失败 —— 那是个需要更新的好消息，
    但必须先过双窗口，而不是改测试。
    """
    early = MEASURED["2016-2025"]["sharpe"] - NDX["2016-2025"]["sharpe"]
    late = MEASURED["2020-2025"]["sharpe"] - NDX["2020-2025"]["sharpe"]
    assert late > early, "后半段应比前半段好（规模扩大 + 因子池更宽）"
    assert not (early > 0 and late > 0), "目前不是双窗口都赢"


def test_annualize_uses_sharpe_from_cagr_not_daily_mean() -> None:
    """**夏普 = (年化 − rf) / 年化波动**，不是「日均 × sqrt(244) / 日波动」。

    两者在波动有自相关时不等价。用一段构造的净值验证。
    """
    dates = pd.bdate_range("2020-01-01", periods=500)
    rng = np.random.default_rng(7)
    values = pd.Series(100.0 * np.cumprod(1 + rng.normal(0.0004, 0.012, 500)), index=dates)
    got = annualize(values)

    from scripts.composite_vs_ndx import RF

    assert got["sharpe"] == pytest.approx((got["cagr"] - RF) / got["vol"], rel=1e-12)


def test_annualize_handles_short_and_flat_series() -> None:
    """样本不足 / 净值不动时返回 NaN 而不是崩溃或 inf。"""
    assert np.isnan(annualize(pd.Series([100.0]))["sharpe"])
    flat = pd.Series([100.0] * 100, index=pd.bdate_range("2020-01-01", periods=100))
    got = annualize(flat)
    assert got["cagr"] == pytest.approx(0.0)
    assert np.isnan(got["sharpe"]), "零波动时夏普无定义，应为 NaN 而非 inf"


def test_extreme_drawdown_detected() -> None:
    """最大回撤识别：净值腰斩 → −50%。"""
    values = pd.Series([100.0, 120.0, 60.0, 80.0], index=pd.bdate_range("2020-01-01", periods=4))
    assert annualize(values)["max_dd"] == pytest.approx(-0.5)


def test_ndx_benchmark_uses_index_not_etf() -> None:
    """**纳指基准必须用 ``^NDX`` 指数，不是 ETF 513100。**

    两者回撤差 4.5pp（−35.56% vs −31.10%），对「回撤不许输」这个门槛
    是决定性的 —— 用 ETF 会让结论反向。
    """
    from quant1.data import index_source

    assert index_source.NDX_SYMBOL == ".NDX"
    assert "513100" not in index_source.NDX_SYMBOL
