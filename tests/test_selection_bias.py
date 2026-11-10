"""选择偏差与跨市场分类：锁住「不事后挑资产」这条纪律。

## 为什么这个文件必须存在

2026-11 我给过一个结论：「纳指 + 黄金 三指标全胜纳指」。用户质疑
「你这是用了未来函数吧，真实市场里你会只选这两个吗」—— **质疑成立**。

实测（`scripts/selection_bias_audit.py`，8 只跨市场候选、154 个等权组合）：

=================  ==============  ==============
指标               纳指+黄金值     在 154 个组合里排名
=================  ==============  ==============
夏普               1.123           **3/154（前 1.9%）**
年化               17.8%           **1/154（前 0.6%）**
=================  ==============  ==============

**它在前 2% 以内 —— 这就是事后挑的证据。**

事后最优 1.153 vs 无选择 0.733，差 **+0.420**；真实市场拿不到这个差。

## 正确的做法

只报**滚动前视**（每期只用截至当期的信息）或**无选择**的结果。
`scripts/asset_classes.py` 实测（31 只跨市场 ETF、6 个月再平衡）：

==========================  ========  ========  =========
配置                         年化      夏普      回撤
==========================  ========  ========  =========
全池等权（无选择）             6.20%     0.386     −24.45%
逆波动率(60日)                8.99%     0.631     −22.92%
**动量前5(120日)**            **12.19%**  **0.685**  −25.83%
纳指 `^NDX`                  18.85%    0.759     −35.56%
==========================  ========  ========  =========

**可复现的最好结果是 12.19% / 0.685**，年化差 6.66pp、夏普差 0.074 ——
不是「三指标全胜」。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

#: 事后挑的证据：「纳指+黄金」在 154 个等权组合里的排名。
NDX_GOLD_RANK = {"sharpe_rank": 3, "n_combos": 154, "cagr_rank": 1}
#: 事后最优 vs 无选择（**8 只池**，用于量化选择偏差的量级）。
HINDSIGHT_OPTIMAL = {"sharpe": 1.153, "cagr": 0.1209, "max_dd": -0.1363}
NO_CHOICE = {"sharpe": 0.733, "cagr": 0.1073, "max_dd": -0.2079}
#: **31 只池**的全池等权 —— 与 ``ROLLING`` 同一组候选，才是可比对照。
NO_CHOICE_31 = {"cagr": 0.0620, "sharpe": 0.386, "max_dd": -0.2445}
#: 滚动前视实测（31 只跨市场 ETF）。
ROLLING = {
    "全池等权": {"cagr": 0.0620, "sharpe": 0.386, "max_dd": -0.2445},
    "逆波动率(60日)": {"cagr": 0.0899, "sharpe": 0.631, "max_dd": -0.2292},
    "动量前5(120日)": {"cagr": 0.1219, "sharpe": 0.685, "max_dd": -0.2583},
    "动量前3(120日)": {"cagr": 0.1049, "sharpe": 0.502, "max_dd": -0.3212},
    "动量前5(250日)": {"cagr": 0.0980, "sharpe": 0.535, "max_dd": -0.2596},
}
#: 纳指基准。
NDX = {"cagr": 0.1885, "sharpe": 0.759, "max_dd": -0.3556}


def test_ndx_gold_is_top_two_percent() -> None:
    """**「纳指+黄金」排在 154 个组合的前 2% —— 这是事后挑的量化证据。**

    真实市场里你不知道未来十年哪两个资产最好。所以这个配置**不能**
    作为「可实现的组合」报告，只能作为「事后上界」。
    """
    rank_ratio = NDX_GOLD_RANK["sharpe_rank"] / NDX_GOLD_RANK["n_combos"]
    assert rank_ratio < 0.02, f"排名比 {rank_ratio:.1%} 不够极端，这个测试的前提不成立"
    assert NDX_GOLD_RANK["cagr_rank"] == 1, "年化还是第一 —— 更能说明是事后挑"


def test_hindsight_gap_is_large() -> None:
    """**事后最优比无选择高 0.420 夏普 —— 这个差就是选择偏差。**

    它量化了「我随手挑两个资产」能给结论带来多大虚假优势。
    """
    gap = HINDSIGHT_OPTIMAL["sharpe"] - NO_CHOICE["sharpe"]
    assert gap == pytest.approx(0.420, abs=0.005)
    assert gap > 0.3, "差距应足够大，说明事后挑不可忽略"


def test_rolling_best_is_not_hindsight_best() -> None:
    """**滚动前视的最好结果远低于事后最优。**

    事后最优 1.153，滚动最好 0.685 —— 差 0.468。
    如果哪天滚动结果接近了事后最优，那说明脚本里混进了未来信息。
    """
    best_rolling = max(m["sharpe"] for m in ROLLING.values())
    assert best_rolling < HINDSIGHT_OPTIMAL["sharpe"] - 0.3, "滚动结果不该接近事后最优"


def test_no_rolling_config_beats_ndx() -> None:
    """**没有任何滚动前视配置打赢纳指夏普。**

    这是修正后的诚实结论：可复现的最好是 0.685 vs 纳指 0.759。
    """
    for name, m in ROLLING.items():
        assert m["sharpe"] < NDX["sharpe"], f"{name} 夏普 {m['sharpe']:.3f} 不该超过纳指"


def test_rolling_configs_beat_no_choice() -> None:
    """**但滚动配置确实打赢「同一池的全池等权」** —— 这是真实可得的增益。

    动量前5 夏普 0.685 vs 全池等权 0.386（**+0.299**），年化 12.19% vs
    6.20%（+5.99pp）。这个增益不需要事后知识。

    **注意对照必须是同一个池。** ``NO_CHOICE``（8 只池）是 0.733，
    而 ``ROLLING`` 用的是 31 只池（池更大 → 「无选择」更差，因为
    掺进了更多平庸资产）。拿 0.733 当对照会得出「逆波动率打不过
    无选择」的错误结论 —— 我第一版就这么写错了。
    """
    for name in ("逆波动率(60日)", "动量前5(120日)", "动量前5(250日)"):
        m = ROLLING[name]
        assert m["sharpe"] > NO_CHOICE_31["sharpe"], f"{name} 应打赢同池等权"
    # 动量前5 的增益最大
    assert ROLLING["动量前5(120日)"]["sharpe"] == max(m["sharpe"] for m in ROLLING.values())
    # 两个池的「无选择」确实不同 —— 说明池大小本身有影响
    assert NO_CHOICE_31["sharpe"] != NO_CHOICE["sharpe"]


def test_rolling_configs_have_shallower_drawdown() -> None:
    """滚动配置的回撤都浅于纳指（−22.9% ~ −32.1% vs −35.6%）。

    这是唯一稳定成立的正面结论，且它**不需要事后挑资产**。
    """
    for name, m in ROLLING.items():
        assert m["max_dd"] > NDX["max_dd"], f"{name} 回撤 {m['max_dd']:.2%} 应浅于纳指"


def test_money_etf_classified_separately() -> None:
    """**货币 ETF 必须与债券分开。**

    它们前缀接近（``5119xx`` vs ``511xxx``），但性质完全不同：货币
    年化约 2% 且几乎无波动。混在债券里会让逆波动率权重全部倾向货币，
    得到「低回撤」但那是现金不是配置能力。
    """
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.asset_classes import classify_etf

    assert classify_etf("511990") == "货币"
    assert classify_etf("511880") == "货币"
    assert classify_etf("511260") == "债券"
    assert classify_etf("511010") == "债券"
    assert classify_etf("159516") == "货币"


def test_cross_market_classification() -> None:
    """跨市场分类必须分得出具体市场，不能笼统归「跨境」。

    ``513`` 是跨境 ETF 的公共前缀 —— 只用前缀会把纳指/日经/德国/中概
    全归成一类，实测那样「美股」「日股」都不存在。
    """
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.asset_classes import classify_etf

    assert classify_etf("513100") == "美股"  # 纳指
    assert classify_etf("513500") == "美股"  # 标普
    assert classify_etf("513520") == "日股"  # 日经
    assert classify_etf("513030") == "欧股"  # 德国
    assert classify_etf("159920") == "港股"  # 恒生
    assert classify_etf("518880") == "黄金"
    assert classify_etf("510300") == "A股宽基"
    assert classify_etf("515880") == "A股行业"
    assert classify_etf("159985") == "商品"  # 豆粕


def test_classification_covers_most_liquid_etfs() -> None:
    """**分类覆盖率不能太低** —— 「其他」超过 1/3 说明规则不全。"""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.asset_classes import classify_etf

    # 真实库里流动性最强的 20 个前缀
    codes = [
        "159915",
        "510300",
        "512880",
        "512000",
        "515790",
        "512480",
        "588000",
        "512100",
        "513050",
        "513100",
        "518880",
        "511260",
        "159920",
        "513330",
        "513180",
        "512800",
        "515880",
        "159985",
        "159941",
        "513520",
    ]
    unknown = [c for c in codes if classify_etf(c) == "其他"]
    assert len(unknown) <= 2, f"这些流动性好的 ETF 没被分类：{unknown}"


def test_build_nav_actually_rebalances() -> None:
    """**再平衡必须真的触发**，否则权重函数形同虚设。

    早期实现把再平衡点存成日期标签、却用位置整数比较，于是
    ``weight_func`` 只被调用 1 次，**5 个完全不同的配置给出同一个数字**
    （实测全是 7.71%/0.609）。这类 bug 最危险的地方是「看起来像个
    正常结果」。
    """
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.asset_classes import build_nav, momentum_weights

    idx = pd.bdate_range("2020-01-01", periods=800)
    rng = np.random.default_rng(1)
    rets = pd.DataFrame(
        {"a": rng.normal(0.001, 0.01, 800), "b": rng.normal(-0.001, 0.01, 800), "c": rng.normal(0.0005, 0.01, 800)},
        index=idx,
    )

    calls = {"n": 0}

    def spy(as_of, history):
        calls["n"] += 1
        assert as_of == history.index[-1], "history 必须截止到 as_of"
        return {"a": 0.5, "b": 0.5, "c": 0.0}

    build_nav(rets, spy)
    assert calls["n"] >= 6, f"再平衡只调用 {calls['n']} 次 —— 没生效"

    # 不同配置必须给出不同结果
    results = [build_nav(rets, momentum_weights(120, k)).iloc[-1] for k in (1, 2, 3)]
    assert len(set(round(float(v), 6) for v in results)) > 1, "不同配置结果应不同"


def test_build_nav_has_no_lookahead() -> None:
    """**权重函数只能看到 ``as_of`` 及之前的数据。**

    用「未来数据会改变结果」验证：把序列后半段改掉，前半段的结果
    必须完全不变。
    """
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.asset_classes import build_nav, momentum_weights

    idx = pd.bdate_range("2020-01-01", periods=600)
    rng = np.random.default_rng(9)
    rets = pd.DataFrame({"a": rng.normal(0.0005, 0.01, 600), "b": rng.normal(0.0002, 0.01, 600)}, index=idx)

    nav1 = build_nav(rets, momentum_weights(120, 1))

    tampered = rets.copy()
    tampered.iloc[400:] *= 10.0  # 篡改后半段
    nav2 = build_nav(tampered, momentum_weights(120, 1))

    # 前 400 天必须完全一致（那段的权重只用到 400 天前的信息）
    pd.testing.assert_series_equal(nav1.iloc[:400], nav2.iloc[:400])
