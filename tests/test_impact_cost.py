"""市场冲击成本（学 qlib 的 ``impact_cost``）。

为什么需要这个
--------------
项目原本只有**线性**滑点：买 1 万和买 1000 万，单位成本一样。
而流动性是有价格的 —— 吃掉当日成交额 1% 几乎不留痕迹，
吃掉 30% 会把价格推走很远。

qlib 的模型是二次的::

    impact = coeff * (成交额 / 当日成交额) ** 2

这决定了「这个策略能做多大」。线性滑点会系统性**高估高换手策略的容量**，
表现为「回测能成交、实盘滑点吃掉全部收益」。

``impact_coeff`` **默认 0**，此时行为与只有滑点完全一致 ——
不改变任何历史回测结果。
"""

from __future__ import annotations

import pytest

from quant1.core.types import CostProfile, ExchangeRule, OrderSide
from quant1.engine.exchange import Exchange


def _cost(coeff: float = 0.1) -> CostProfile:
    return CostProfile(name="t", buy=0.0001, sell=0.0006, impact_coeff=coeff)


def test_impact_is_quadratic() -> None:
    """**冲击与「占成交额比例」的平方成正比。**

    占 1% → 0.001%，占 10% → 0.1%，占 30% → 0.9%。
    从 1% 到 30% 成交量占比增加 30 倍，成本增加 **900 倍**。
    """
    cost = _cost()
    day = 1_000_000.0
    assert cost.impact(10_000, day) == pytest.approx(0.1 * (0.01**2))
    assert cost.impact(100_000, day) == pytest.approx(0.1 * (0.10**2))
    assert cost.impact(300_000, day) == pytest.approx(0.1 * (0.30**2))
    # 900 倍
    assert cost.impact(300_000, day) / cost.impact(10_000, day) == pytest.approx(900.0)


def test_impact_scales_with_coefficient() -> None:
    """系数线性缩放。"""
    assert _cost(0.2).impact(100_000, 1_000_000) == pytest.approx(2 * _cost(0.1).impact(100_000, 1_000_000))


def test_default_zero_means_no_impact() -> None:
    """**默认 ``impact_coeff=0`` → 冲击恒为 0，历史结果不变。**"""
    cost = CostProfile(name="z", buy=0.0001, sell=0.0006)
    assert cost.impact_coeff == 0.0
    assert cost.impact(10_000_000, 100.0) == 0.0


def test_impact_guards() -> None:
    """零/负成交额、零/负金额返回 0 —— **不能返回 inf**。

    停牌或极小成交量时，``amount / 0 = inf`` 会让上层算出一笔价格
    无穷大的成交，直接污染净值。这种情况本就该由 ``volume_cap`` 拦住。
    """
    cost = _cost()
    assert cost.impact(1_000, 0.0) == 0.0
    assert cost.impact(1_000, -1.0) == 0.0
    assert cost.impact(0.0, 1_000_000) == 0.0
    assert cost.impact(-1.0, 1_000_000) == 0.0


def test_negative_impact_coeff_rejected() -> None:
    """负系数在构造时就被拒绝。"""
    with pytest.raises(ValueError, match="impact_coeff"):
        CostProfile(name="bad", buy=0.0001, sell=0.0006, impact_coeff=-0.1)


def test_slippage_unchanged_without_impact() -> None:
    """**无冲击时 ``apply_slippage`` 与旧行为逐位一致。**"""
    ex = Exchange(ExchangeRule(), CostProfile(name="s", buy=0.0001, sell=0.0006, slippage=0.001))
    assert ex.apply_slippage(10.0, OrderSide.BUY) == pytest.approx(10.01)
    assert ex.apply_slippage(10.0, OrderSide.SELL) == pytest.approx(9.99)
    # 传了 amount/day_turnover 但 coeff=0，结果不变
    assert ex.apply_slippage(10.0, OrderSide.BUY, amount=1e6, day_turnover=1e6) == pytest.approx(10.01)


def test_slippage_and_impact_add() -> None:
    """滑点与冲击**相加**（都表达为价格比例）。"""
    cost = CostProfile(name="si", buy=0.0001, sell=0.0006, slippage=0.001, impact_coeff=0.1)
    ex = Exchange(ExchangeRule(), cost)
    got = ex.apply_slippage(10.0, OrderSide.BUY, amount=100_000, day_turnover=1_000_000)
    # 滑点 0.001 + 冲击 0.1 * 0.1^2 = 0.001 + 0.001
    assert got == pytest.approx(10.0 * 1.002)


def test_impact_direction_favors_nothing() -> None:
    """买入加价、卖出减价 —— 冲击对两边都**不利**。"""
    cost = CostProfile(name="si", buy=0.0001, sell=0.0006, impact_coeff=0.1)
    ex = Exchange(ExchangeRule(), cost)
    buy = ex.apply_slippage(10.0, OrderSide.BUY, amount=200_000, day_turnover=1_000_000)
    sell = ex.apply_slippage(10.0, OrderSide.SELL, amount=200_000, day_turnover=1_000_000)
    assert buy > 10.0
    assert sell < 10.0


def test_large_order_cost_grows_faster_than_size() -> None:
    """**成本总额随规模三次增长** —— 这是与线性滑点的本质区别。

    金额翻 10 倍：
    * 线性滑点：成本率不变，成本总额涨 **10 倍**；
    * 二次冲击：成本率涨 100 倍（占比²），成本总额涨 **1000 倍**（再 × 金额）。
    """
    cost = _cost()
    day = 1_000_000.0
    small = cost.impact(10_000, day) * 10_000
    large = cost.impact(100_000, day) * 100_000
    assert large / small == pytest.approx(1000.0)


def test_impact_makes_capacity_visible() -> None:
    """**容量视角：同一笔钱在流动性差的标的上成本高得多。**

    这解释了为什么「5 万资金」可以不管冲击，而「5000 万」不行。
    """
    cost = _cost()
    amount = 50_000.0
    liquid = cost.impact(amount, 100_000_000)  # 日成交额 1 亿
    illiquid = cost.impact(amount, 1_000_000)  # 日成交额 100 万
    # 成交额差 100 倍 → 占比差 100 倍 → 冲击差 100² = **10000 倍**
    assert illiquid / liquid == pytest.approx(10_000.0)
    # 5 万买 1 亿日成交额的标的：冲击 0.1 * (5e-4)^2 = 2.5e-8，完全可忽略
    assert liquid == pytest.approx(2.5e-8)
    assert liquid < 1e-6  # 远小于万一佣金
    # 而 5000 万买 100 万日成交额的标的：占比 50 倍 → 冲击 250%
    big = cost.impact(50_000_000, 1_000_000)
    assert big > 1.0, "吃掉 50 倍当日成交额，成本率超过 100% —— 不可能成交"


def test_trade_records_impact_and_cash_is_not_double_charged() -> None:
    """成交里记录冲击金额，但现金只按「冲击后的成交价」扣一次。

    冲击已通过价格体现：``amount = shares × impacted_price``。
    ``Trade.impact`` 只是归因，若再从现金扣一次就是重复收费。
    """
    from quant1.core.types import CostProfile

    free = CostProfile(name="free", buy=0.0, sell=0.0)
    impacted = CostProfile(name="impact", buy=0.0, sell=0.0, impact_coeff=0.1)
    rule = ExchangeRule(volume_limit_pct=None)

    buys_free, _ = Exchange(rule, free).buy(
        {"A": 100_000.0},
        {"A": 10.0},
        {"A": 10.0},
        {"A": 1_000_000.0},
        cash=100_000.0,
    )
    buys_impact, _ = Exchange(rule, impacted).buy(
        {"A": 100_000.0},
        {"A": 10.0},
        {"A": 10.0},
        {"A": 1_000_000.0},
        cash=100_000.0,
    )
    t_free, t_impact = buys_free[0], buys_impact[0]

    assert t_free.impact == 0.0
    assert t_impact.impact > 0.0
    assert t_impact.price > t_free.price, "买入冲击必须抬高成交价"
    assert t_impact.amount == pytest.approx(t_impact.shares * t_impact.price)
    # 总现金流出不含额外的 impact 字段
    assert t_impact.total_cost == pytest.approx(t_impact.amount + t_impact.commission)

    sells, failed = Exchange(rule, impacted).sell(
        {"A": t_impact.shares},
        {"A": 10.0},
        {"A": 10.0},
        {"A": 1_000_000.0},
    )
    assert not failed
    assert sells[0].price < 10.0, "卖出冲击必须压低成交价"
    assert sells[0].impact > 0.0
