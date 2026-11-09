"""全局常量一致性。

旧项目最隐蔽的一类 bug 是同一个「年化基数」在三个模块里写成 252/243/244：
同一份净值换个入口，夏普就差 1.6%，而结果看起来完全正常。这里钉死唯一值。
"""

from __future__ import annotations


def test_trading_days_are_unified_at_244() -> None:
    """所有入口的年化基数必须是 244。"""
    from quant1 import config
    from quant1.engine import sizing
    from quant1.factors import audit, groups, ic
    from quant1.metrics import attribution, evaluator, performance, research
    from quant1.scripts import weekly

    assert config.TRADING_DAYS_PER_YEAR == 244
    assert config.DAYS_PER_YEAR == 365.25

    assert evaluator.TRADING_DAYS == 244
    assert sizing.TRADING_DAYS_PER_YEAR == 244
    assert performance.TRADING_DAYS_PER_YEAR == 244
    assert attribution.TRADING_DAYS_PER_YEAR == 244
    assert research.PERIODS_PER_YEAR == 244.0
    assert groups.TRADING_DAYS_PER_YEAR == 244
    assert ic.TRADING_DAYS_PER_YEAR == 244
    assert audit.TRADING_DAYS_PER_YEAR == 244
    assert weekly.TRADING_DAYS_PER_YEAR == 244


def test_evaluator_and_performance_agree_on_annualization() -> None:
    """同一组日收益，两个入口算出的年化波动必须完全一致。"""
    import numpy as np
    import pandas as pd

    from quant1.metrics.evaluator import Evaluator
    from quant1.metrics.performance import calc_volatility_and_dd

    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2022-01-03", periods=500)
    nav = pd.Series(np.cumprod(1.0 + rng.normal(0.0004, 0.01, len(dates))), index=dates)
    ret = nav.pct_change(fill_method=None).dropna().to_numpy()

    got = Evaluator(rf=0.0).evaluate(nav).vol
    want = calc_volatility_and_dd(nav.to_numpy(), nav.to_numpy(), ret, ret, ret * 0.0)["strategy_volatility"]
    assert got == want
