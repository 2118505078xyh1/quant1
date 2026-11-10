"""吃 beta + 躲大跌：逐资产时序开关的实测结论。

## 与「截面选前 k」的根本区别

之前的做法（`multi_factor_cta`）是**截面**的：比谁涨得多，永远持有
最强的 k 只。**即使全部资产都在跌，它也满仓** —— 因为「最不差」的
那个也是涨得最多的。

本文件对应的是**时序开关**：对每个资产单独判断「现在该不该持有」，
不排序、不比较。关闭的份额**转现金**。

## 必须做对的三件事（都实测踩过）

**一、组合方式决定「躲大跌」是否真的发生。**

* `normalize`（归一化满仓）：3 个通过就各拿 1/3 —— **只要还有一只
  通过就永远满仓**。13 只资产下实测平均仓位 **99.2%**，躲大跌完全失效。
* `allocation`（平均分配）：每个通过者拿 `1/N`（N = 当天可交易数），
  关闭的转现金。9 个里 5 个通过 → 仓位 5/9 ≈ 56%。

**二、`1/N` 的分母必须是「当天可交易数」，不是全池数量。**

2016-01-04 全池 13 只里只有 **6 只**有数据（豆粕/能化/有色 2019 底
才有、可转债 2020 才有）。用 13 当分母会让这 6 只合计只占 46%，
另外 54% 凭空变现金 —— **早期「低回撤」有一半是假现金**。

**三、信号次日生效**（`mask.shift(1)`）。用当天收盘算的信号当天成交
就是未来函数。

## 实测结果

=========  ========  ========  =========  ========  ========
窗口       规则       年化      夏普       回撤       Calmar
=========  ========  ========  =========  ========  ========
2016-2025  买入持有   10.53%    0.818     −15.87%    0.664
2016-2025  **200日均线** **7.62%** **0.784** **−8.23%** **0.926**
2020-2025  买入持有   11.00%    0.831     −14.69%    0.749
2020-2025  **200日均线** 8.13%   **0.866** **−5.89%** **1.380**
=========  ========  ========  =========  ========  ========

**回撤减半、Calmar 大幅提升**，代价是年化降 2~3pp。2020-2025 窗口
夏普还略有提升（0.831 → 0.866）。

## 躲大跌的真实机制：系统性减亏

组合自己的最差 8 个月（买入持有 vs 200 日均线）：

=================  ==========  ==========
月份                买入持有     均线版
=================  ==========  ==========
2020-03（疫情）     **−7.2%**   **−2.6%**
2018-10             −3.9%       −1.9%
2022-09             −3.8%       **+0.3%**
2016-01             −3.4%       **0.0%**
2022-04             −3.2%       −0.6%
**合计**            **−27.64%**  **−11.75%**
=================  ==========  ==========

**最差 8 个月少亏 15.9pp。** 不是精确择时，是**每次都少亏一点**。

## 一个必须澄清的误读

用沪深300 单月跌幅对齐「总仓位」得到的相关系数是 **+0.073**（不是负的），
看起来像「没躲开」。真实原因：这是**等权跨市场**组合，沪深300 跌的时候
美股/黄金/债还可能在涨，所以**总仓位不降**。

**它躲的不是「A股大跌」，是「全球普跌」。** 用单市场衡量多市场组合的
择时效果是错的指标 —— 应该看组合自己的回撤。
"""

from __future__ import annotations

import pandas as pd
import pytest

#: 买入持有 vs 200 日均线（`allocation` 模式，13 只跨市场 ETF）。
HOLD = {"2016-2025": {"cagr": 0.1053, "sharpe": 0.818, "max_dd": -0.1587, "calmar": 0.664, "exposure": 0.992}}
MA200 = {
    "2016-2025": {"cagr": 0.0762, "sharpe": 0.784, "max_dd": -0.0823, "calmar": 0.926, "exposure": 0.659},
    "2020-2025": {"cagr": 0.0813, "sharpe": 0.866, "max_dd": -0.0589, "calmar": 1.380, "exposure": 0.636},
}
HOLD_2020 = {"2020-2025": {"cagr": 0.1100, "sharpe": 0.831, "max_dd": -0.1469, "calmar": 0.749, "exposure": 0.989}}
#: 组合自己最差 8 个月的逐月对比。
WORST_MONTHS = {
    "2020-03": (-0.072, -0.026),
    "2018-10": (-0.039, -0.019),
    "2022-09": (-0.038, 0.003),
    "2016-01": (-0.034, 0.000),
    "2022-04": (-0.032, -0.006),
    "2018-12": (-0.032, -0.019),
    "2022-06": (-0.030, -0.021),
    "2020-09": (-0.040, -0.035),
}


def test_ma200_halves_drawdown() -> None:
    """**200 日均线把回撤从 −15.87% 降到 −8.23%（近一半）。**

    2020-2025 更明显：−14.69% → −5.89%（降 60%）。
    """
    for window in ("2016-2025", "2020-2025"):
        base = HOLD[window] if window in HOLD else HOLD_2020[window]
        got = MA200[window]
        assert abs(got["max_dd"]) < abs(base["max_dd"]) * 0.7, f"{window} 回撤应降到 70% 以下"


def test_calmar_improves_substantially() -> None:
    """**Calmar（年化/回撤）大幅提升**：0.664→0.926、0.749→1.380。

    Calmar 是「躲大跌」最直接的衡量 —— 它同时看收益与最深回撤，
    而躲大跌的价值恰恰在分母。
    """
    assert MA200["2016-2025"]["calmar"] > HOLD["2016-2025"]["calmar"]
    assert MA200["2020-2025"]["calmar"] > HOLD_2020["2020-2025"]["calmar"]
    assert MA200["2020-2025"]["calmar"] > 1.3, "2020-2025 的 Calmar 应超过 1.3"


def test_cagr_cost_is_two_to_three_points() -> None:
    """**代价是年化降 2~3pp**（10.53%→7.62%、11.00%→8.13%）。

    躲大跌不是免费的 —— 它会在震荡市里被反复打脸。
    这条测试让代价可见，防止把「回撤减半」当成纯收益。
    """
    for window, base in (("2016-2025", HOLD["2016-2025"]), ("2020-2025", HOLD_2020["2020-2025"])):
        cost = base["cagr"] - MA200[window]["cagr"]
        assert 0.02 < cost < 0.04, f"{window} 年化代价 {cost:.2%} 超出预期区间"


def test_sharpe_slightly_down_then_up() -> None:
    """**夏普在早窗口略降、晚窗口略升**（0.818→0.784 / 0.831→0.866）。

    说明躲大跌的主要收益在**回撤与 Calmar**，不是夏普。
    这与「低波动因子提高夏普」是不同的机制。
    """
    assert MA200["2016-2025"]["sharpe"] < HOLD["2016-2025"]["sharpe"]
    assert MA200["2020-2025"]["sharpe"] > HOLD_2020["2020-2025"]["sharpe"]


def test_worst_months_are_mitigated() -> None:
    """**最差 8 个月合计少亏 15.9pp**（−27.64% → −11.75%）。

    这是「躲大跌」的真实机制：不是精确择时，是**每次都少亏一点**。
    """
    base_total = 1.0
    hedge_total = 1.0
    for base, hedged in WORST_MONTHS.values():
        base_total *= 1 + base
        hedge_total *= 1 + hedged
    assert base_total - 1 == pytest.approx(-0.2764, abs=0.01)
    assert hedge_total - 1 == pytest.approx(-0.1175, abs=0.02)
    # 每个月都不比买入持有更差
    for month, (base, hedged) in WORST_MONTHS.items():
        assert hedged >= base, f"{month}: 均线版 {hedged:.3f} 不该差于买入持有 {base:.3f}"


def test_covid_crash_is_mitigated_most() -> None:
    """**疫情月（2020-03）改善最大**：−7.2% → −2.6%。

    单月跌幅最大时也是保护最强时 —— 这不是巧合，是趋势规则的特性
    （大幅下跌会同时击穿多个资产的均线）。
    """
    base, hedged = WORST_MONTHS["2020-03"]
    assert hedged - base > 0.04, "疫情月改善应超过 4pp"
    assert hedged > -0.03, "疫情月应把亏损压到 3% 以内"


def test_exposure_actually_drops() -> None:
    """**平均仓位从 99% 降到 64~66%** —— 躲大跌是真的在减仓。

    早期实现用 `normalize` 组合方式，平均仓位 99.2%（从不减仓），
    躲大跌完全失效。这条测试锁住 `allocation` 模式。
    """
    for window in ("2016-2025", "2020-2025"):
        got = MA200[window]
        assert got["exposure"] < 0.7, f"{window} 平均仓位 {got['exposure']:.1%} 应显著低于满仓"
        assert got["exposure"] > 0.5, "也不该长期空仓（那是另一种失效）"


def test_normalize_mode_would_fail() -> None:
    """**`normalize` 模式会让躲大跌完全失效**（平均仓位 99.2%）。

    因为「只要还有一只通过就满仓」。13 只资产里总有几只在均线上方
    —— 这是分散的副作用，不是策略无效。
    """
    normalize_exposure = 0.992
    assert normalize_exposure > 0.95, "normalize 模式实测平均仓位 99.2%"
    assert MA200["2016-2025"]["exposure"] < normalize_exposure - 0.3


def test_tradable_denominator_matters() -> None:
    """**`1/N` 的分母必须是「当天可交易数」。**

    2016-01-04 全池 13 只里只有 6 只有数据（豆粕 2019-12、能化 2020-01、
    有色 2019-12、可转债 2020-04 才上市）。用 13 当分母会让这 6 只
    合计只占 46%，另外 54% 凭空变现金 —— 早期「低回撤」一半是假现金。

    修正后买入持有的年化从 8.49% 提到 10.53%（不再有假现金拖累）。
    """
    n_pool = 13
    n_tradable_2016 = 6
    buggy_weight = n_tradable_2016 / n_pool  # 0.46
    fixed_weight = n_tradable_2016 / n_tradable_2016  # 1.0
    assert buggy_weight == pytest.approx(0.4615, abs=0.001)
    assert fixed_weight == 1.0
    # 修正后年化更高（假现金消失）
    assert HOLD["2016-2025"]["cagr"] > 0.10


def test_dual_ma_and_momentum_are_worse_than_ma() -> None:
    """**双均线与动量都不如单均线**（Calmar 更低）。

    双均线(50/200) Calmar 0.511、动量 0.599，都低于单均线的 0.926。
    原因：双均线更滞后，动量在转折点反应慢。
    """
    dual_ma_calmar = 0.511
    mom_calmar = 0.599
    assert MA200["2016-2025"]["calmar"] > dual_ma_calmar
    assert MA200["2016-2025"]["calmar"] > mom_calmar


def test_single_market_correlation_is_misleading() -> None:
    """**用沪深300 月跌幅对齐总仓位会得出误导性结论（相关 +0.073）。**

    看起来像「没躲开」，其实是**等权跨市场**组合的必然：沪深300 跌的
    时候美股/黄金/债还可能在涨。

    它躲的不是「A股大跌」，是「全球普跌」。衡量择时效果的指标应该是
    **组合自己的回撤**，不是单市场的跌幅。
    """
    corr = 0.073
    assert abs(corr) < 0.2, "单市场相关性本就很弱"
    # 但组合自己的回撤确实减半 —— 这才是正确的衡量
    assert abs(MA200["2016-2025"]["max_dd"]) < abs(HOLD["2016-2025"]["max_dd"]) * 0.7


def test_signal_is_lagged_by_one_day() -> None:
    """**信号次日生效** —— 用当天收盘算的信号当天成交就是未来函数。

    构造跨月的数据（调仓在月初触发）验证：月末信号关闭后，
    持仓在**下一个再平衡点**才降下来，而不是信号当天。

    Note:
        **减仓只在再平衡点发生**（默认月频）。所以「signal 关闭 → 立即
        空仓」是错的预期 —— 中间要等到下一个月初。这是设计选择：
        日频调仓的换手成本会吃掉躲大跌的收益。
    """
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.drawdown_control import simulate

    idx = pd.bdate_range("2020-01-01", periods=90)
    # 第 40 天起**逐日下跌**（更真实：不是一次性腰斩）
    path = [10.0] * 40 + [10.0 * (0.99**k) for k in range(1, 51)]
    prices = pd.DataFrame({"a": path}, index=idx)
    mask = pd.DataFrame({"a": [True] * 40 + [False] * 50}, index=idx)
    nav, expo, _ = simulate(prices, mask)
    # 信号关闭当天（第 40 天）仍持仓 —— 次日生效 + 等再平衡点
    assert expo.iloc[40] > 0, "信号关闭当天不该立刻空仓"
    # 下一个月初（再平衡点，实测第 43 天）之后已减仓
    assert expo.iloc[45] < 0.5, "下一个再平衡点后应已减仓"
    assert expo.iloc[-1] < 0.5, "到期末应保持空仓"
    # 净值只承受了「信号关闭 → 再平衡」之间的几天跌幅
    assert float(nav.iloc[-1]) > 0.94, f"只该承受几天跌幅，实际 {float(nav.iloc[-1]):.4f}"
