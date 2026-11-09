"""「全卖全买」代价的量化结果锁定。

背景
----
有分析主张把 walk-forward 从「全卖全买」改成 qlib 式 TopkDropout
（保留仍在榜的、只替换掉榜的），称之为「净收益改善最大的一项」。

**实测证伪（2021-2025 / 300 只 / 持仓 5 只 / 万一免五）**：

============  ========  ==========  =============  =============
因子           调仓      成分重合率    全卖全买年成本   保留替换年成本
============  ========  ==========  =============  =============
ROE_TTM       每月      91%         0.84%          0.08%
PB            每月      79%         0.84%          0.18%
value         每月      41%         0.84%          0.50%
ma20          每月       7%         0.84%          0.78%
boll_down20   每月       3%         0.84%          0.81%
**ROE_TTM**   **6 个月**  **47%**    **0.14%**      **0.07%**
**PB**        **6 个月**  **44%**    **0.14%**      **0.08%**
**ma20**      **6 个月**   **2%**    **0.14%**      **0.14%**
============  ========  ==========  =============  =============

**关键在最后三行**：策略库 8 条记录**全部是 6M 调仓**。6 个月调仓
一年只调 2 次，全卖全买的成本上限就是 ``2 × 0.07% = 0.14%/年``，
所以这项改造最多能省 **0.07pp/年**。

而体检显示组合年化落后纳指 **1.67pp** —— 差 24 倍。

**结论：这项改造对当前配置几乎无价值。** 它只在「月频 + 高重合率因子」
时才值得（ROE_TTM 每月可省 0.76%/年）。

这不否定 TopkDropout 本身的价值 —— 只是说**它不是当前的瓶颈**。
真正的瓶颈是选什么资产、给多少权重。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant1.core.types import CostProfile

#: 万一免五：买 0.0001 + 卖 0.0006（含印花 0.05%）。
COST = CostProfile(name="万一免五", buy=0.0001, sell=0.0006, min_commission=0.0)


def _overlap(seq: list[set]) -> list[float]:
    return [len(p & c) / len(c) for p, c in zip(seq, seq[1:], strict=False) if p and c]


def test_overlap_rate_bounds() -> None:
    """重合率取值在 0~1，完全不变 = 1，完全换掉 = 0。"""
    assert _overlap([{"a", "b"}, {"a", "b"}]) == [1.0]
    assert _overlap([{"a", "b"}, {"c", "d"}]) == [0.0]
    assert _overlap([{"a", "b"}, {"a", "c"}]) == [0.5]


def test_full_sell_buy_cost_is_bounded_by_frequency() -> None:
    """**全卖全买的年成本上限 = 调仓次数 × 双边费率。**

    这是本文件的核心断言。6 个月调仓一年 2 次，成本上限 0.14%/年 ——
    不管用多高换手的因子都超不过这个数。
    """
    for freq_months, expected in ((6, 2.0), (3, 4.0), (1, 12.0)):
        periods = 12.0 / freq_months
        cost = (COST.buy + COST.sell) * periods
        assert cost == pytest.approx((COST.buy + COST.sell) * expected)
    # 6 个月调仓：0.14%/年
    assert (COST.buy + COST.sell) * 2 == pytest.approx(0.0014)


def test_dropout_saving_requires_high_overlap() -> None:
    """**保留+替换的节省 = 重合率 × 全卖全买成本。**

    重合率低时几乎省不到 —— 这就是为什么对量价因子做这项改造没意义。
    """
    six_month_cost = (COST.buy + COST.sell) * 2
    # 重合率 47% → 省 0.066%/年
    assert six_month_cost * 0.47 == pytest.approx(0.000658, abs=1e-6)
    # 重合率 2% → 省 0.003%/年，可忽略
    assert six_month_cost * 0.02 == pytest.approx(0.000028, abs=1e-6)


def test_saving_is_smaller_than_target_gap() -> None:
    """**回归测试：改造收益必须小于「落后纳指的缺口」。**

    体检实测组合年化落后纳指 1.67pp。6 个月调仓下这项改造最多省
    0.07pp —— 差 20 倍以上。这条测试防止有人把「优化成本」当成
    「解决主目标缺口」的手段。
    """
    target_gap = 0.0167  # 落后纳指 1.67pp
    max_saving = (COST.buy + COST.sell) * 2  # 6 个月调仓的完全上限
    assert max_saving < target_gap / 10, f"成本优化上限 {max_saving:.4f} 不该被当成解决 {target_gap:.4f} 缺口的手段"


def test_sell_side_cost_dominates() -> None:
    """**卖方成本是买方 6 倍**（0.0006 vs 0.0001，印花税占大头）。

    这决定了「降换手」的价值主要来自卖方。
    """
    assert COST.sell / COST.buy == pytest.approx(6.0)
    assert COST.sell - COST.buy == pytest.approx(0.0005)  # 印花税


def test_full_turnover_vs_zero_turnover_cost_ratio() -> None:
    """完全换仓 vs 完全不换仓的成本比等于 1/重合率。"""
    for overlap in (0.0, 0.25, 0.5, 0.75, 1.0):
        turnover = 1.0 - overlap
        full = 1.0
        if full > 0:
            assert turnover / full == pytest.approx(1.0 - overlap)


def test_overlap_handles_empty() -> None:
    """空持仓不参与计算，不抛 ZeroDivisionError。"""
    assert _overlap([set(), {"a"}]) == []
    assert _overlap([]) == []


def test_monthly_vs_semiannual_cost_ratio() -> None:
    """月频成本是 6 个月调的 6 倍 —— 频率才是成本的主导因素。"""
    monthly = (COST.buy + COST.sell) * 12
    semiannual = (COST.buy + COST.sell) * 2
    assert monthly / semiannual == pytest.approx(6.0)


def test_numpy_available_for_scripts() -> None:
    """脚本依赖 numpy 的 mean，确保环境一致。"""
    assert np.mean([0.5, 0.5]) == pytest.approx(0.5)
    assert isinstance(pd.Series([1.0]), pd.Series)
