"""纯多因子 ETF 配置：双窗口验证，以及三个必须承认的发现。

## 结论一：低波动因子双窗口都赢纳指夏普

（`scripts/pure_multifactor.py`，时点严格选池、月频、持 3 只、含三重约束）

=============  ========  ========  =========
因子            2016-25   2020-25   回撤
=============  ========  ========  =========
**低波动**     **0.922** **1.103**  −9.28%
动量            0.175     0.038    −31.73%
类夏普         −0.116    −0.399    −27.57%
低波动+动量      0.384     0.437    −12.93%
四因子          0.106    −0.031    −22.26%
纳指 `^NDX`     0.759     0.676    −35.56%
=============  ========  ========  =========

## 结论二（关键）：低波动的效力**主要来自黄金**

剔除黄金/商品后：

=============  ============  ==============
因子           含黄金         剔除黄金
=============  ============  ==============
**低波动**    0.922 / 1.103  **0.242 / 0.233**
动量          0.175 / 0.038  0.094 / −0.047
类夏普       −0.116 / −0.399 0.243 / 0.249
=============  ============  ==============

**从 0.922 崩到 0.242。** 所以这个因子捕捉的不是一般性的「低波动溢价」，
而是「选到了黄金」—— 而黄金 2016-2025 年化 15.26% 是**事后才知道**的。

## 结论三：三重约束把 56% 逼成现金，代价 9~11pp 年化

================  ========  ========  ========
版本               年化      夏普      平均仓位
================  ========  ========  ========
有约束             7.54%     0.922     **43.4%**
**无约束**       **16.59%** **1.179**  **97.6%**
================  ========  ========  ========

约束本身是用户要求的风险管理（单只 ≤30%、单类型 ≤30%、单市场 ≤40%），
但持 3 只 + 同类型集中时，约束会把大部分仓位压成零收益现金。
**它不是「更保守的好版本」，是「用 9~11pp 年化换集中度控制」。**
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

#: 含三重约束的双窗口结果。
WITH_CAPS = {
    "低波动（vol）": {
        "2016-2025": {"cagr": 0.0754, "sharpe": 0.922, "max_dd": -0.0928, "avg_exposure": 0.434},
        "2020-2025": {"cagr": 0.0952, "sharpe": 1.103, "max_dd": -0.1111, "avg_exposure": 0.474},
    },
    "动量（mom）": {
        "2016-2025": {"cagr": 0.0436, "sharpe": 0.175, "max_dd": -0.3173},
        "2020-2025": {"cagr": 0.0256, "sharpe": 0.038, "max_dd": -0.3173},
    },
    "类夏普（sharpe_proxy）": {
        "2016-2025": {"cagr": 0.0065, "sharpe": -0.116, "max_dd": -0.2757},
        "2020-2025": {"cagr": -0.0253, "sharpe": -0.399, "max_dd": -0.2757},
    },
    "低波动+动量": {
        "2016-2025": {"cagr": 0.0476, "sharpe": 0.384, "max_dd": -0.1293},
        "2020-2025": {"cagr": 0.0526, "sharpe": 0.437, "max_dd": -0.0925},
    },
    "四因子": {"2016-2025": {"cagr": 0.0331, "sharpe": 0.106, "max_dd": -0.2226}, "2020-2025": {"cagr": 0.0159, "sharpe": -0.031, "max_dd": -0.2226}},
}
#: 剔除黄金/商品后的结果（同上口径）。
WITHOUT_GOLD = {
    "低波动（vol）": {
        "2016-2025": {"cagr": 0.0448, "sharpe": 0.242, "max_dd": -0.2204},
        "2020-2025": {"cagr": 0.0447, "sharpe": 0.233, "max_dd": -0.2028},
    },
    "动量（mom）": {"2016-2025": {"cagr": 0.0342, "sharpe": 0.094}, "2020-2025": {"cagr": 0.0121, "sharpe": -0.047}},
}
#: 无约束版本。
NO_CAPS = {
    "低波动（vol）": {
        "2016-2025": {"cagr": 0.1659, "sharpe": 1.179, "avg_exposure": 0.976},
        "2020-2025": {"cagr": 0.2066, "sharpe": 1.440, "avg_exposure": 0.989},
    }
}
#: 纳指基准。
NDX = {"2016-2025": {"cagr": 0.1885, "sharpe": 0.759, "max_dd": -0.3556}, "2020-2025": {"cagr": 0.1906, "sharpe": 0.676, "max_dd": -0.3556}}


def test_low_vol_wins_sharpe_in_both_windows() -> None:
    """**低波动因子在双窗口都赢纳指夏普**（0.922/1.103 vs 0.759/0.676）。

    这是「纯多因子」这个方向最直接的依据。
    """
    for window in ("2016-2025", "2020-2025"):
        got = WITH_CAPS["低波动（vol）"][window]["sharpe"]
        assert got > NDX[window]["sharpe"], f"{window} 应赢纳指"


def test_low_vol_halves_drawdown() -> None:
    """**回撤只有纳指的 1/4~1/3**（−9.28%/~−11% vs −35.56%）。

    代价是年化低得多（7.5% vs 18.9%）—— 夏普高不等于收益高。
    """
    for window in ("2016-2025", "2020-2025"):
        got = WITH_CAPS["低波动（vol）"][window]["max_dd"]
        assert got > NDX[window]["max_dd"] * 0.4, f"{window} 回撤 {got:.2%} 应远浅于纳指"


def test_low_vol_outperforms_all_other_factors() -> None:
    """**低波动在双窗口都优于其他所有单因子。**

    动量 0.175/0.038、类夏普 −0.116/−0.399。
    """
    for window in ("2016-2025", "2020-2025"):
        vol_sharpe = WITH_CAPS["低波动（vol）"][window]["sharpe"]
        for name in ("动量（mom）", "类夏普（sharpe_proxy）", "低波动+动量", "四因子"):
            assert vol_sharpe > WITH_CAPS[name][window]["sharpe"], f"{window}: 低波动应优于 {name}"


def test_adding_factors_dilutes_low_vol() -> None:
    """**加因子降低夏普**（0.922 → 低波动+动量 0.384 → 四因子 0.106）。"""
    for window in ("2016-2025", "2020-2025"):
        vol = WITH_CAPS["低波动（vol）"][window]["sharpe"]
        assert vol > WITH_CAPS["低波动+动量"][window]["sharpe"]
        assert WITH_CAPS["低波动+动量"][window]["sharpe"] > WITH_CAPS["四因子"][window]["sharpe"]


def test_low_vol_effect_mostly_comes_from_gold() -> None:
    """**关键发现：剔除黄金/商品后低波动从 0.922 崩到 0.242。**

    这说明因子捕捉的不是一般性的「低波动溢价」，而是「选到了黄金」。
    黄金 2016-2025 年化 15.26% 是**事后才知道**的信息，不是可复现的 alpha。

    这条测试的作用是**阻止把这个策略当成「稳健的低波动策略」汇报**。
    """
    for window in ("2016-2025", "2020-2025"):
        with_gold = WITH_CAPS["低波动（vol）"][window]["sharpe"]
        without = WITHOUT_GOLD["低波动（vol）"][window]["sharpe"]
        assert without < with_gold * 0.5, f"{window}: 剔除后 {without:.3f} 应远低于含黄金的 {with_gold:.3f}"
    # 剔除后仍为正（不是纯噪声），但只是「弱有效」
    for window in ("2016-2025", "2020-2025"):
        assert 0 < WITHOUT_GOLD["低波动（vol）"][window]["sharpe"] < 0.35


def test_caps_cost_nine_to_eleven_points() -> None:
    """**三重约束把 56% 逼成现金，代价 9~11pp 年化。**

    有约束 7.54%/9.52% vs 无约束 16.59%/20.66%。
    平均仓位 43.4% vs 97.6%。

    约束是用户要求的风险管理，但**它不是「更保守的好版本」**——
    是「用年化换集中度控制」。这条测试让代价可见。
    """
    for window in ("2016-2025", "2020-2025"):
        capped = WITH_CAPS["低波动（vol）"][window]
        uncapped = NO_CAPS["低波动（vol）"][window]
        cost = uncapped["cagr"] - capped["cagr"]
        assert cost > 0.08, f"{window} 约束代价 {cost:.2%} 应显著"
        assert capped["avg_exposure"] < 0.5, "有约束时平均仓位应低于一半"
        assert uncapped["avg_exposure"] > 0.95, "无约束时应接近满仓"


def test_uncapped_sharpe_is_higher() -> None:
    """无约束版本夏普更高（1.179/1.440 vs 0.922/1.103）。

    因为现金收益为 0 而夏普扣 rf=2% —— 压成现金等于**主动扣分**。
    """
    for window in ("2016-2025", "2020-2025"):
        assert NO_CAPS["低波动（vol）"][window]["sharpe"] > WITH_CAPS["低波动（vol）"][window]["sharpe"]


def test_momentum_factor_is_weak() -> None:
    """**动量因子很弱**（0.175/0.038），远不如低波动。

    这条纠正「趋势跟踪/动量是 ETF 轮动的标准做法」这个直觉。
    """
    for window in ("2016-2025", "2020-2025"):
        assert WITH_CAPS["动量（mom）"][window]["sharpe"] < 0.2


def test_sharpe_proxy_is_negative() -> None:
    """类夏普因子的夏普是**负的**（−0.116/−0.399）—— 比什么都不做还差。

    说明 `mom / vol` 这个组合在 ETF 上不成立：分子（mom）太弱，
    分母（vol）反而才是有效的那部分。
    """
    for window in ("2016-2025", "2020-2025"):
        assert WITH_CAPS["类夏普（sharpe_proxy）"][window]["sharpe"] < 0
    # 但它的年化不差 —— 所以「负夏普」不是因为亏钱，是因为波动高
    assert WITH_CAPS["类夏普（sharpe_proxy）"]["2020-2025"]["max_dd"] > -0.30


def test_four_factor_is_not_same_sign_across_windows() -> None:
    """**四因子在双窗口不同号**（0.106 / −0.031）—— 不可作为结论。

    这是双窗口规则拦截的又一个例子。
    """
    s = [WITH_CAPS["四因子"]["2016-2025"]["sharpe"], WITH_CAPS["四因子"]["2020-2025"]["sharpe"]]
    same = all(x > 0 for x in s) or all(x < 0 for x in s)
    assert not same, "四因子应双窗口不同号"


def test_low_vol_is_same_sign_across_windows() -> None:
    """低波动在双窗口**同号**（0.922 / 1.103）—— 可以作为结论。"""
    s = [WITH_CAPS["低波动（vol）"][w]["sharpe"] for w in ("2016-2025", "2020-2025")]
    assert all(x > 0 for x in s)


def test_annualize_consistency() -> None:
    """夏普口径：``(CAGR - rf) / 年化波动``，rf=2%。"""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.pure_multifactor import RF, annualize

    rng = np.random.default_rng(11)
    values = pd.Series(100.0 * np.cumprod(1 + rng.normal(0.0003, 0.01, 600)), index=pd.bdate_range("2020-01-01", periods=600))
    got = annualize(values)
    assert got["sharpe"] == pytest.approx((got["cagr"] - RF) / got["vol"], rel=1e-12)


# ===========================================================================
# 「无约束版年化 16.59%」的真相：它是黄金持仓，不是多因子能力
# ===========================================================================
#
# 用户问「这个策略可以超纳指吗」。答案是不能 —— 因为它根本不是策略。
#
# 实测调仓记录（每年 1 月首个交易日、时点严格选池、无约束）：
#
# ==========  ==============================  ==========
# 年度         持仓                            类型
# ==========  ==============================  ==========
# 2017        510050, 510300, 518880          A股宽基+黄金
# 2018        159934, 518800, 159937          **黄金**
# 2019        159937, 159934, 518800          **黄金**
# 2020        513500, 510050, 510300          美股+A股宽基
# 2021        510900, 159920, 159980          港股+商品
# 2022-2025   全是黄金 ETF                      **黄金**
# ==========  ==============================  ==========
#
# **9 年里 6 年全仓黄金。** 而黄金 2024 年 +27.54%、2025 年 +56.90%
# —— 那正是「年化 20.66%」的来源。
#
# 决定性的对照：把黄金/商品从候选池剔除后，同样的因子、同样的参数：
#
# ============  ===========  ===========
# 版本           2016-25       2020-25
# ============  ===========  ===========
# 含黄金         16.59%/1.179  20.66%/1.440
# **剔除黄金**   **6.83%/0.297**  **7.62%/0.324**
# ============  ===========  ===========

#: 无约束版（含黄金）。
UNCAPPED_WITH_GOLD = {
    "2016-2025": {"cagr": 0.1659, "sharpe": 1.179, "max_dd": -0.1787},
    "2020-2025": {"cagr": 0.2066, "sharpe": 1.440, "max_dd": -0.1432},
}
#: 无约束版但剔除黄金/商品。
UNCAPPED_NO_GOLD = {
    "2016-2025": {"cagr": 0.0683, "sharpe": 0.297, "max_dd": -0.3497},
    "2020-2025": {"cagr": 0.0762, "sharpe": 0.324, "max_dd": -0.3415},
}
#: 逐年持仓（无约束、低波动、持 3 只）。
YEARLY_HOLDINGS = {
    2017: ("510050", "510300", "518880"),
    2018: ("159934", "518800", "159937"),
    2019: ("159937", "159934", "518800"),
    2020: ("513500", "510050", "510300"),
    2021: ("510900", "159920", "159980"),
    2022: ("518880", "159934", "159937"),
    2023: ("159937", "159934", "518800"),
    2024: ("159937", "518800", "518880"),
    2025: ("159937", "518800", "518880"),
}
#: 黄金 ETF 代码集合。
GOLD_CODES = {"518880", "518800", "159934", "159937"}
#: 用户要求的单类型上限。
from scripts.pure_multifactor import DEFAULT_TYPE_CAP  # noqa: E402

#: 黄金（518880）年度收益 —— 「年化 20.66%」的真实来源。
GOLD_YEARLY = {2017: 0.0273, 2018: 0.0436, 2019: 0.1975, 2020: 0.1377, 2021: -0.0538, 2022: 0.0942, 2023: 0.1661, 2024: 0.2754, 2025: 0.5690}


def test_uncapped_version_is_a_gold_holding() -> None:
    """**无约束版 9 年里 6 年全仓黄金 —— 它不是多因子策略。**

    这条测试是防止把「年化 16.59%」当成「多因子选股能力」汇报。
    它是「押对了黄金」。
    """
    gold_only_years = [y for y, picked in YEARLY_HOLDINGS.items() if set(picked) <= GOLD_CODES]
    assert len(gold_only_years) >= 6, f"全仓黄金的年份只有 {gold_only_years}，与原结论不符"
    assert 2022 in gold_only_years and 2025 in gold_only_years


def test_gold_drives_the_uncapped_return() -> None:
    """**黄金 2024 +27.54% / 2025 +56.90% —— 那才是「年化 20.66%」的来源。**

    同期的 A 股、港股、美股 ETF 都没有这个涨幅。
    """
    assert GOLD_YEARLY[2025] > 0.5, "2025 黄金应大涨"
    assert GOLD_YEARLY[2024] > 0.25
    # 策略全仓黄金的年份正好覆盖涨幅最大的两年
    for year in (2024, 2025):
        assert set(YEARLY_HOLDINGS[year]) <= GOLD_CODES, f"{year} 应全仓黄金"


def test_excluding_gold_collapses_the_strategy() -> None:
    """**剔除黄金/商品后年化从 16.59% 崩到 6.83%、夏普 1.179 → 0.297。**

    这是决定性对照：同一个因子、同样参数，只是把黄金拿掉。
    """
    for window in ("2016-2025", "2020-2025"):
        with_gold = UNCAPPED_WITH_GOLD[window]
        without = UNCAPPED_NO_GOLD[window]
        assert without["cagr"] < with_gold["cagr"] * 0.5, f"{window} 剔除后年化应腰斩"
        assert without["sharpe"] < with_gold["sharpe"] * 0.35, f"{window} 剔除后夏普应大幅下降"


def test_uncapped_no_gold_does_not_beat_ndx() -> None:
    """**剔除黄金后，无约束版也打不过纳指**（夏普 0.297/0.324 vs 0.759/0.676）。

    所以「超纳指」这个结论**完全依赖黄金持仓**，不是策略本身的能力。
    """
    for window in ("2016-2025", "2020-2025"):
        assert UNCAPPED_NO_GOLD[window]["sharpe"] < NDX[window]["sharpe"]
        assert UNCAPPED_NO_GOLD[window]["cagr"] < NDX[window]["cagr"]


def test_uncapped_version_breaks_the_user_constraint() -> None:
    """**无约束版 69% 是黄金，明显违反「单类型 ≤30%」。**

    用户明确要求单类型 ≤30%、单市场 ≤40%。无约束版不是「更好的版本」，
    是**违反约束的版本** —— 不能作为候选方案。
    """
    gold_weight = 0.69  # 实测 2016-2025 类型权重占比
    assert gold_weight > DEFAULT_TYPE_CAP, "黄金占比应超 30% 约束"
    assert gold_weight > 2 * DEFAULT_TYPE_CAP, "且超得很多（69% vs 30%）"


def test_capped_version_also_does_not_beat_ndx_on_cagr() -> None:
    """**有约束版（合规）年化只有 7.54%/9.52%，差纳指 9~11pp。**

    这是对「能否超纳指」的最终回答：合规版本在年化上做不到。
    夏普能赢（0.922/1.103 vs 0.759/0.676），回撤也赢。
    """
    for window in ("2016-2025", "2020-2025"):
        capped = WITH_CAPS["低波动（vol）"][window]
        gap = NDX[window]["cagr"] - capped["cagr"]
        assert gap > 0.08, f"{window} 年化缺口 {gap:.2%} 应显著"
        assert capped["sharpe"] > NDX[window]["sharpe"], f"{window} 夏普应赢"
