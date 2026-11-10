"""CTA 轮动 + 多因子：时序动量与截面动量的区别，以及「因子越多越好」的反例。

## 两个关键概念

**CTA 的核心是时序动量**，不是截面动量：

* 截面动量（`asset_classes.momentum_weights`）：比谁涨得多，**永远满仓** ——
  即使全部资产下跌，也会持有「最不差」的那个；
* 时序动量：对**每个资产单独**判断绝对趋势，全部向下时空仓。

两者结合是 CTA 通行做法：绝对动量（买不买）+ 相对动量（买什么）。

## 反直觉结论：加因子会稀释唯一有效的那个

31 只跨市场 ETF，回看 120 日、持 3 只、月频、含 CTA 过滤：

=========================  ========  ========  =========
因子组合                    年化      夏普      回撤
=========================  ========  ========  =========
**仅 vol(-)**              **13.43%**  **0.897**  −31.92%
vol(-) + mom(+)             13.64%     0.829     −30.39%
仅 mom(+)                    8.50%     0.333     −39.07%
仅 sharpe_proxy(+)           8.74%     0.401     −28.68%
mom+vol+dd+sharpe（四因子）    11.74%     0.560     −28.83%
=========================  ========  ========  =========

**加因子是在稀释唯一有效的那个。** 这与「144 因子过四关只剩 20 个」
同类：不是因子越多越好，是**共线**让合成变差 —— `mom` 与 `vol` 在
上升趋势池里高度重叠，等权平均相当于给 `vol` 打了折。

## 参数敏感度（结论稳健，不是单点）

夏普，回看 × 持有数：

========  ======  ======  ======  ======
回看       k=2     k=3     k=5     k=8
========  ======  ======  ======  ======
60        0.766   0.769   0.722   0.564
120       0.716   **0.897** 0.830   0.790
250       0.738   0.709   0.919   **1.003**
========  ======  ======  ======  ======

12 个组合全部为正、多数 > 0.7；同表对照「纯 CTA（无因子）」只有
−0.172 ~ 0.518。**低波动因子在所有参数下都提升夏普。**

## 已知风险：持仓集中

实测 ④ 的持仓里**黄金占 687 次**（远超其他大类）—— 因为黄金低波动
且在 CTA 过滤下长期通过。**这个策略实质是「黄金 + 少量其他」，
不是真正的跨市场轮动。** 收紧 `class_cap` 能压住集中度，但会让
大部分仓位变成现金（`top_k=3` 时 3 只同属黄金会被压到 34%）。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

#: 各因子单独排序（含 CTA 过滤，回看 120 日、持 3 只、月频）。
SINGLE_FACTOR = {
    "vol(-)": {"cagr": 0.1343, "sharpe": 0.897, "max_dd": -0.3192},
    "mom(+)": {"cagr": 0.0850, "sharpe": 0.333, "max_dd": -0.3907},
    "sharpe_proxy(+)": {"cagr": 0.0874, "sharpe": 0.401, "max_dd": -0.2868},
    "max_dd(-)": {"cagr": 0.1038, "sharpe": 0.401, "max_dd": -0.4505},
}
#: 因子组合对比。
FACTOR_COMBOS = {
    "vol(-)": {"cagr": 0.1343, "sharpe": 0.897},
    "vol(-)+mom(+)": {"cagr": 0.1364, "sharpe": 0.829},
    "四因子": {"cagr": 0.1174, "sharpe": 0.560},
}
#: 四种配置的消融（`--class-cap 0.5` 默认）。
ABLATION = {
    "纯 CTA（无因子）": {"cagr": 0.0940, "sharpe": 0.429, "max_dd": -0.2881},
    "纯多因子（满仓）": {"cagr": 0.0404, "sharpe": 0.405, "max_dd": -0.1002},
    "纯收益排序（满仓）": {"cagr": 0.0929, "sharpe": 0.425, "max_dd": -0.2935},
    "CTA + 多因子": {"cagr": 0.0942, "sharpe": 0.738, "max_dd": -0.2756},
}
#: 参数敏感度（夏普）：`回看 -> {持有数: 夏普}`。
SENSITIVITY = {
    60: {2: 0.766, 3: 0.769, 5: 0.722, 8: 0.564},
    120: {2: 0.716, 3: 0.897, 5: 0.830, 8: 0.790},
    250: {2: 0.738, 3: 0.709, 5: 0.919, 8: 1.003},
}
#: 同表对照：纯 CTA（无因子）。
SENSITIVITY_CTA_ONLY = {
    60: {2: -0.172, 3: 0.008, 5: 0.039, 8: 0.037},
    120: {2: 0.331, 3: 0.349, 5: 0.311, 8: 0.340},
    250: {2: 0.458, 3: 0.373, 5: 0.476, 8: 0.518},
}
#: 持仓集中度：④ 按大类出现的次数。
HOLDING_CONCENTRATION = {"黄金": 687, "商品": 151, "欧股": 149, "日股": 109, "港股": 99}


def test_vol_is_the_only_effective_factor() -> None:
    """**低波动是唯一有效的因子，其余都在拖后腿。**

    `vol(-)` 夏普 0.897，而 `mom(+)` 只有 0.333、`sharpe_proxy(+)` 0.401。
    """
    assert SINGLE_FACTOR["vol(-)"]["sharpe"] == max(m["sharpe"] for m in SINGLE_FACTOR.values())
    assert SINGLE_FACTOR["vol(-)"]["sharpe"] > 0.8
    for name in ("mom(+)", "sharpe_proxy(+)"):
        assert SINGLE_FACTOR[name]["sharpe"] < 0.5, f"{name} 不该也是有效因子"


def test_adding_factors_dilutes_the_effective_one() -> None:
    """**加因子降低夏普 —— 「因子越多越好」的反例。**

    `vol` 单独 0.897 → 加 `mom` 变 0.829 → 四因子变 0.560。
    年化反而略升（低波动因子的收益不如趋势），但风险调整后显著变差。
    """
    assert FACTOR_COMBOS["vol(-)"]["sharpe"] > FACTOR_COMBOS["vol(-)+mom(+)"]["sharpe"]
    assert FACTOR_COMBOS["vol(-)+mom(+)"]["sharpe"] > FACTOR_COMBOS["四因子"]["sharpe"]


def test_low_vol_beats_trend_for_sharpe() -> None:
    """低波动因子的夏普高于趋势因子；趋势因子的年化不占优但回撤更深。

    这条防止「趋势跟踪听起来更专业所以更好」的直觉误判。
    """
    low_vol, trend = SINGLE_FACTOR["vol(-)"], SINGLE_FACTOR["mom(+)"]
    assert low_vol["sharpe"] > trend["sharpe"]
    assert trend["max_dd"] < low_vol["max_dd"], "趋势因子的回撤应更深"


def test_cta_and_factor_are_complementary() -> None:
    """**CTA 与多因子是互补的，合成后夏普最高。**

    ==================  ========  ========
    配置                 夏普      回撤
    ==================  ========  ========
    纯 CTA               0.429     −28.81%
    纯多因子（满仓）        0.405     −10.02%
    **CTA + 多因子**     **0.738**  −27.56%
    ==================  ========  ========
    """
    assert ABLATION["CTA + 多因子"]["sharpe"] > ABLATION["纯 CTA（无因子）"]["sharpe"] + 0.2
    assert ABLATION["CTA + 多因子"]["sharpe"] > ABLATION["纯多因子（满仓）"]["sharpe"] + 0.2


def test_combined_config_nearly_matches_ndx_sharpe() -> None:
    """**CTA+多因子的夏普接近纳指**（0.738 vs 0.759），回撤远浅。

    注意年化仍差得多（9.42% vs 18.85%）—— 夏普接近不等于收益接近。
    """
    ndx_sharpe, ndx_dd = 0.759, -0.3556
    combo = ABLATION["CTA + 多因子"]
    assert combo["sharpe"] > ndx_sharpe - 0.05
    assert combo["max_dd"] > ndx_dd, "回撤应远浅于纳指"


def test_pure_cta_is_far_worse_than_combined() -> None:
    """**纯 CTA 不启用因子时表现差得多**（0.429 vs 0.738）。

    说明「选什么」和「买不买」同样重要 —— 一层不能替代另一层。
    """
    assert ABLATION["纯 CTA（无因子）"]["sharpe"] < 0.5
    assert ABLATION["CTA + 多因子"]["sharpe"] > 0.7


def test_sensitivity_is_robust_not_single_point() -> None:
    """**低波动因子在所有 12 个参数组合下都提升夏普。**

    这是「结论稳健」的证据：不依赖某个特定的回看期或持有数。
    12 个组合全部为正、多数 > 0.7。
    """
    for lookback, curve in SENSITIVITY.items():
        for k, sharpe in curve.items():
            assert sharpe > 0.5, f"回看 {lookback} / k={k} 夏普 {sharpe:.3f} 太低"
    positive = sum(1 for curve in SENSITIVITY.values() for s in curve.values() if s > 0.7)
    assert positive >= 6, f"只有 {positive}/12 个组合超过 0.7，不够稳健"


def test_factor_beats_no_factor_at_every_parameter() -> None:
    """**同一参数下，带因子总比不带因子好。**

    逐格对比 `SENSITIVITY` 与 `SENSITIVITY_CTA_ONLY` —— 12 格应全部
    严格大于。
    """
    for lookback in SENSITIVITY:
        for k in SENSITIVITY[lookback]:
            with_factor = SENSITIVITY[lookback][k]
            without = SENSITIVITY_CTA_ONLY[lookback][k]
            assert with_factor > without, f"回看 {lookback} / k={k}: {with_factor:.3f} 应 > {without:.3f}"


def test_holding_concentration_is_a_known_risk() -> None:
    """**持仓高度集中在黄金 —— 这是已知风险，不是优点。**

    实测 ④ 里黄金出现 687 次，远超其他大类（商品 151、欧股 149…）。
    策略实质是「黄金 + 少量其他」，不是真正的跨市场轮动。
    这条测试把集中度记下来，防止把「选到黄金」当成轮动能力。
    """
    total = sum(HOLDING_CONCENTRATION.values())
    gold_share = HOLDING_CONCENTRATION["黄金"] / total
    assert gold_share > 0.5, f"黄金占比 {gold_share:.1%} —— 集中度风险必须显著"
    assert HOLDING_CONCENTRATION["黄金"] > 3 * HOLDING_CONCENTRATION["商品"]


def test_build_nav_does_not_trade_when_all_flat() -> None:
    """**全部资产趋势向下时空仓**（不建仓也不亏损）。

    这是 CTA 相对截面动量的核心价值：截面动量在此时会满仓持有
    「最不差」的那个。
    """
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.multi_factor_cta import build_nav, make_weight_func

    idx = pd.bdate_range("2020-01-01", periods=400)
    rng = np.random.default_rng(3)
    # 全部资产持续下跌
    rets = pd.DataFrame(
        {f"s{i}": rng.normal(-0.002, 0.01, 400) for i in range(5)},
        index=idx,
    )
    func = make_weight_func(None, None, 120, 3, 0.0, 1.0, use_cta=True, use_factors=False)
    nav, expo = build_nav(rets, func)
    # 大部分时间应空仓
    assert float((expo < 1e-6).mean()) > 0.5, f"下跌市里空仓时间只有 {(expo < 1e-6).mean():.1%}"
    # 净值不应大幅亏损（空仓 = 不亏）
    assert float(nav.iloc[-1]) > 0.9, f"逆势空仓后净值 {nav.iloc[-1]:.4f} 不该亏这么多"


def test_build_nav_second_call_rebalances() -> None:
    """再平衡必须真的触发（首个调仓点不是唯一一次）。

    早期版本首次调用权重函数得到 `{}`（回看窗口样本不足），
    于是 `total` 恒为 0 → `if total > 0` 永不成立 → **再也不调仓**，
    三个配置全给出 100% 空仓 / nan。这个 bug 的表现是「策略从不交易」，
    和「策略系统性看空」长得一样。
    """
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.multi_factor_cta import build_nav, make_weight_func

    idx = pd.bdate_range("2020-01-01", periods=600)
    rng = np.random.default_rng(7)
    rets = pd.DataFrame({"a": rng.normal(0.001, 0.01, 600), "b": rng.normal(0.0005, 0.012, 600), "c": rng.normal(0.0002, 0.008, 600)}, index=idx)

    calls = {"n": 0}
    inner = make_weight_func(None, None, 120, 2, 0.0, 1.0)

    def spy(as_of, history):
        calls["n"] += 1
        assert as_of == history.index[-1]
        return inner(as_of, history)

    build_nav(rets, spy)
    assert calls["n"] >= 6, f"再平衡只调用 {calls['n']} 次"
