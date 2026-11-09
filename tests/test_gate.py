"""因子筛选闸门：把「换手」放在第一道。

为什么这组测试重要
------------------
项目原有四道关卡（IC / ICIR / 多重检验 / 容量）**没有换手这一关**。
实测 145 个因子里，按 ``|IC_IR|`` 取前 10 有 **7 个不可交易**：

=============  =======  =======  ======  =======
因子            IC      IC_IR    秩自相关  换手
=============  =======  =======  ======  =======
boll_down20    0.070    0.429    0.176   76.5%   <- IC_IR 全池最高
turnover_chg  -0.091   -0.813    0.386   66.9%   <- IC_IR 也是最高
ROE_TTM       -0.062   -0.534    0.983    5.0%
=============  =======  =======  ======  =======

如果只看 IC/ICIR，选出来的会是最不可交易的那些。这组测试锁住
「换手优先」这个判定顺序。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant1.factors.gate import (
    DEFAULT_MAX_TURNOVER,
    REJECT_AUTOCORR,
    REJECT_ICIR,
    REJECT_NO_DATA,
    REJECT_TURNOVER,
    TradabilityGate,
    build_gate_table,
    gate_factors,
)


def _table(rows: list[tuple]) -> pd.DataFrame:
    """构造可交易性表：``(factor, IC, IC_IR, turnover, rank_autocorr)``。"""
    return pd.DataFrame(
        [{"factor": f, "IC": ic, "IC_IR": ir, "turnover": to, "rank_autocorr": ac, "annual_cost": to * 0.0007 * 12} for f, ic, ir, to, ac in rows]
    )


def _sample() -> pd.DataFrame:
    """真实数据形状的样本（数字来自 2023-2024 / 300 只实测）。"""
    return _table(
        [
            ("boll_down20", 0.070, 0.429, 0.765, 0.176),
            ("ROE_TTM", -0.062, -0.534, 0.0496, 0.983),
            ("value", -0.095, -0.525, 0.3283, 0.783),
            ("ma20", 0.044, 0.277, 0.7625, 0.001),
            ("DAR", -0.001, -0.010, 0.0188, 0.997),
            ("GPM", -0.040, -0.331, 0.0210, 0.992),
        ]
    )


def test_gate_rejects_high_turnover() -> None:
    """**IC_IR 最高的因子也可能被拒 —— 因为换手太高。**

    ``boll_down20`` 的 IC_IR 0.429 是全表最高，但换手 76.5% 超过 50% 上限。
    这条是整个模块存在的理由。
    """
    result = gate_factors(_sample())
    names = set(result.passed["factor"])
    assert "boll_down20" not in names
    assert "ma20" not in names
    rejected = result.rejected.set_index("factor")
    assert rejected.loc["boll_down20", "reason"] == REJECT_TURNOVER


def test_gate_passes_low_turnover_good_ic() -> None:
    """低换手 + 足够 IC_IR 的因子通过。"""
    result = gate_factors(_sample())
    names = set(result.passed["factor"])
    assert {"ROE_TTM", "value", "GPM"} <= names


def test_gate_rejects_low_icir() -> None:
    """换手极低但 IC_IR 不够 → 以 ``IC_IR 不足`` 拒，不是 ``换手过高``。

    ``DAR`` 换手 1.9%、秩自相关 0.997 —— 可交易性完美，但 IC_IR 只有
    -0.010，没有信号。拒因必须区分这两件事。
    """
    rejected = gate_factors(_sample()).rejected.set_index("factor")
    assert rejected.loc["DAR", "reason"] == REJECT_ICIR


def test_gate_rejects_low_autocorr_with_ok_turnover() -> None:
    """换手低但秩自相关低 → ``秩自相关过低``。

    这种组合现实中较少（低换手通常意味着排名稳定），但一旦出现说明
    「成分少但常换」，需要单独识别。
    """
    table = _table([("weird", 0.05, 0.30, 0.20, 0.10)])
    rejected = gate_factors(table).rejected.set_index("factor")
    assert rejected.loc["weird", "reason"] == REJECT_AUTOCORR


def test_gate_priority_turnover_before_icir() -> None:
    """**换手先判。** 同时违反换手和 IC_IR 时，拒因记换手。

    顺序不能反：反过来会让人以为「主要问题是 IC 不够」，从而去优化一个
    根本不可交易的因子。
    """
    table = _table([("both_bad", 0.01, 0.01, 0.90, 0.05)])
    rejected = gate_factors(table).rejected.set_index("factor")
    assert rejected.loc["both_bad", "reason"] == REJECT_TURNOVER


def test_gate_no_data_reason() -> None:
    """换手/自相关为 NaN 时归因 ``无数据``，不混进「换手过高」。"""
    table = _table([("nan_row", 0.05, 0.30, float("nan"), float("nan"))])
    rejected = gate_factors(table).rejected.set_index("factor")
    assert rejected.loc["nan_row", "reason"] == REJECT_NO_DATA


def test_gate_without_ic_ir_column() -> None:
    """没有 ``IC_IR`` 列时只筛换手与自相关（可交易性不依赖 IC）。"""
    table = _table([("a", 0.0, 0.0, 0.10, 0.90), ("b", 0.0, 0.0, 0.80, 0.90)]).drop(columns=["IC_IR", "IC"])
    result = gate_factors(table)
    assert result.passed["factor"].tolist() == ["a"]
    assert result.n_rejected == 1


def test_gate_sorts_passed_by_abs_icir() -> None:
    """通过表按 ``|IC_IR|`` 降序 —— 方便直接取前几名。"""
    result = gate_factors(_sample())
    values = result.passed["IC_IR"].abs().tolist()
    assert values == sorted(values, reverse=True)


def test_gate_thresholds_are_configurable() -> None:
    """阈值可调：放宽换手后 ``boll_down20`` 能进来。"""
    loose = TradabilityGate(max_turnover=0.9, min_rank_autocorr=0.1, min_abs_icir=0.15)
    names = set(gate_factors(_sample(), loose).passed["factor"])
    assert "boll_down20" in names


def test_gate_strict_is_stricter() -> None:
    """``strict()`` 通过数不超过默认档。"""
    default_n = gate_factors(_sample()).n_passed
    strict_n = gate_factors(_sample(), TradabilityGate.strict()).n_passed
    assert strict_n <= default_n
    assert TradabilityGate.strict().max_turnover < DEFAULT_MAX_TURNOVER


def test_gate_rejects_invalid_thresholds() -> None:
    """非法阈值在构造时就报错（不是运行时静默算错）。"""
    with pytest.raises(ValueError, match="max_turnover"):
        TradabilityGate(max_turnover=0.0)
    with pytest.raises(ValueError, match="max_turnover"):
        TradabilityGate(max_turnover=1.5)
    with pytest.raises(ValueError, match="min_rank_autocorr"):
        TradabilityGate(min_rank_autocorr=2.0)
    with pytest.raises(ValueError, match="min_abs_icir"):
        TradabilityGate(min_abs_icir=-0.1)


def test_gate_missing_columns_raises() -> None:
    """缺必需列时明确报错，不静默返回空表。"""
    with pytest.raises(ValueError, match="缺列"):
        gate_factors(pd.DataFrame({"factor": ["a"], "IC_IR": [0.3]}))


def test_gate_empty_table() -> None:
    """空表返回空结果，不抛异常。"""
    empty = pd.DataFrame(columns=["factor", "IC", "IC_IR", "turnover", "rank_autocorr", "annual_cost"])
    result = gate_factors(empty)
    assert result.n_passed == 0
    assert result.n_rejected == 0
    assert result.reject_summary().empty


def test_gate_result_format() -> None:
    """``format()`` 输出阈值与拒因统计。"""
    text = gate_factors(_sample()).format()
    assert "通过" in text and "被拒" in text
    assert "换手" in text
    assert REJECT_TURNOVER in text


def test_build_gate_table_columns_and_consistency() -> None:
    """``build_gate_table`` 的输出可直接喂给闸门，且列齐全。"""
    rng = np.random.default_rng(2026)
    dates = pd.bdate_range("2023-01-02", periods=120)
    rows = []
    for d in dates:
        for i in range(60):
            rows.append(
                {
                    "date": d,
                    "code": f"{i:06d}",
                    "stable": float(i) + rng.normal(0, 0.01),
                    "noisy": rng.normal(),
                    "hfq_close": 10.0 + rng.normal(0, 0.1),
                }
            )
    frame = pd.DataFrame(rows)
    table = build_gate_table(frame, ["stable", "noisy"], freq=20)
    assert list(table.columns) == ["factor", "IC", "IC_IR", "turnover", "rank_autocorr", "annual_cost"]
    # 随机数据没有真实 alpha，IC_IR 都很小 —— 但**换手/自相关两关的结果必须正确**：
    # stable 的排名几乎不动（换手 ≈ 0、自相关 ≈ 1），noisy 每期全换。
    lookup = table.set_index("factor")
    assert lookup.loc["stable", "turnover"] == pytest.approx(0.0, abs=1e-9)
    assert lookup.loc["stable", "rank_autocorr"] == pytest.approx(1.0)
    assert lookup.loc["noisy", "turnover"] > 0.5
    assert lookup.loc["noisy", "rank_autocorr"] < 0.3

    # 用「只筛可交易性」的闸门验证（min_abs_icir=0 关掉 IC 关）
    trad_only = TradabilityGate(min_abs_icir=0.0)
    result = trad_only.apply(table)
    assert "stable" in set(result.passed["factor"])
    assert "noisy" in set(result.rejected["factor"])


def test_build_gate_table_empty_inputs() -> None:
    """空输入 / 无匹配列返回带正确列的空表。"""
    empty = build_gate_table(pd.DataFrame(), ["x"])
    assert empty.empty
    assert list(empty.columns) == ["factor", "IC", "IC_IR", "turnover", "rank_autocorr", "annual_cost"]

    frame = pd.DataFrame({"date": pd.to_datetime(["2024-01-01"]), "code": ["000001"], "hfq_close": [10.0]})
    assert build_gate_table(frame, ["nonexistent"]).empty
