"""因子筛选闸门 —— 把「换手」放在第一道，而不是最后才发现。

为什么需要这个模块
------------------
项目原有的四道关卡（IC / ICIR / 多重检验 / 容量）**没有换手这一关**。
实测这导致系统性的误选：

=================  =========  ==========  ==========  =======
因子                 IC        IC_IR       秩自相关     换手
=================  =========  ==========  ==========  =======
``boll_down20``     0.070      0.429       0.176      76.5%
``ROE_TTM``        -0.062     -0.534       0.983       5.0%
=================  =========  ==========  ==========  =======

``boll_down20`` 的 IC_IR 是**全池最高**，只看 IC 会把它选成最优因子 ——
但它换手 76.5%，扣费后归零。全池 145 个因子里，按 ``|IC_IR|`` 取前 10
有 **7 个不可交易**。

所以顺序必须是：**先过换手，再看 IC**。理由不是「换手高的可能不行」，
而是「换手高的**一定**不行」—— 成本是确定性的扣除，alpha 是不确定的。

设计原则
--------
**闸门只做过滤，不做打分。** 它回答「这个因子能不能用」，不回答
「哪个更好」—— 后者仍然该由 IC_IR / 多重检验决定。

门槛依据
--------
* ``max_turnover = 0.5``：月频调仓下年化摩擦成本约
  ``0.5 × 0.0007 × 12 ≈ 0.42%``，与 A 股选股策略 6.32% 的年化同量级。
  超过它，成本开始主导结论。
* ``min_rank_autocorr = 0.5``：排名半衰期约 1 期。低于它说明因子的
  排序在相邻期之间基本打乱，收益全部来自频繁换手。
* 这两个阈值是**启发式**，不是精确门槛。``TradabilityGate.strict()``
  给更严的一组（0.3 / 0.7），用于「只挑最稳的那几个」。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:  # pragma: no cover
    from collections.abc import Sequence

#: 默认换手上限。
DEFAULT_MAX_TURNOVER = 0.5
#: 默认秩自相关下限。
DEFAULT_MIN_RANK_AUTOCORR = 0.5
#: 默认 ``|IC_IR|`` 下限（过了换手关之后才看这个）。
DEFAULT_MIN_ABS_ICIR = 0.15

#: 每条因子被拒的原因标签。
REJECT_TURNOVER = "换手过高"
REJECT_AUTOCORR = "秩自相关过低"
REJECT_ICIR = "IC_IR 不足"
REJECT_NO_DATA = "无数据"
REJECT_NONE = ""

#: 闸门输入表必需的列。
REQUIRED_COLUMNS = ("factor", "turnover", "rank_autocorr")


@dataclass(frozen=True)
class GateResult:
    """闸门的判定结果。

    Attributes:
        passed: 通过的因子表（按 ``|IC_IR|`` 降序）。
        rejected: 被拒的因子表，多一列 ``reason``。
        thresholds: 使用的阈值（便于写进报告）。
    """

    passed: pd.DataFrame
    rejected: pd.DataFrame
    thresholds: dict[str, float]

    @property
    def n_passed(self) -> int:
        """通过数。"""
        return int(len(self.passed))

    @property
    def n_rejected(self) -> int:
        """被拒数。"""
        return int(len(self.rejected))

    def reject_summary(self) -> pd.Series:
        """按原因统计被拒数量。"""
        if self.rejected.empty:
            return pd.Series(dtype=int)
        return self.rejected["reason"].value_counts()

    def format(self) -> str:
        """渲染成给人看的一段文字。"""
        lines = [f"因子闸门：{self.n_passed} 通过 / {self.n_rejected} 被拒"]
        thresholds = self.thresholds
        lines.append(
            f"  阈值: 换手 < {thresholds['max_turnover']:.0%}, 秩自相关 > {thresholds['min_rank_autocorr']:.1f}, |IC_IR| >= {thresholds['min_abs_icir']:.2f}"
        )
        for reason, count in self.reject_summary().items():
            lines.append(f"  拒因 {reason}: {count}")
        return "\n".join(lines)


class TradabilityGate:
    """因子可交易性闸门。

    Args:
        max_turnover: 换手上限。
        min_rank_autocorr: 秩自相关下限。
        min_abs_icir: ``|IC_IR|`` 下限。

    Note:
        **换手是硬闸门，IC_IR 是软门槛。** 前者确定性扣成本，后者是
        估计量 —— 所以先过滤换手，再看 IC_IR。这个顺序不能反：
        反过来会让你在一堆不可交易的因子里挑「IC 最高的」。
    """

    def __init__(
        self,
        max_turnover: float = DEFAULT_MAX_TURNOVER,
        min_rank_autocorr: float = DEFAULT_MIN_RANK_AUTOCORR,
        min_abs_icir: float = DEFAULT_MIN_ABS_ICIR,
    ) -> None:
        """保存阈值。"""
        if not 0 < max_turnover <= 1:
            raise ValueError(f"max_turnover 必须在 (0, 1]：{max_turnover}")
        if not -1 <= min_rank_autocorr <= 1:
            raise ValueError(f"min_rank_autocorr 必须在 [-1, 1]：{min_rank_autocorr}")
        if min_abs_icir < 0:
            raise ValueError(f"min_abs_icir 不能为负：{min_abs_icir}")
        self.max_turnover = float(max_turnover)
        self.min_rank_autocorr = float(min_rank_autocorr)
        self.min_abs_icir = float(min_abs_icir)

    @classmethod
    def strict(cls) -> TradabilityGate:
        """更严的一组阈值 —— 只挑最稳的那几个。

        Returns:
            TradabilityGate: 换手 < 30% / 秩自相关 > 0.7 / |IC_IR| >= 0.20。
        """
        return cls(max_turnover=0.3, min_rank_autocorr=0.7, min_abs_icir=0.20)

    @property
    def thresholds(self) -> dict[str, float]:
        """当前阈值。"""
        return {
            "max_turnover": self.max_turnover,
            "min_rank_autocorr": self.min_rank_autocorr,
            "min_abs_icir": self.min_abs_icir,
        }

    def apply(self, table: pd.DataFrame) -> GateResult:
        """对 :func:`quant1.factors.ic.tradability_table` 的输出做筛选。

        Args:
            table: 含 ``factor`` / ``turnover`` / ``rank_autocorr`` 的表；
                可含 ``IC_IR``（有则一并筛）。

        Returns:
            GateResult: 通过 / 被拒两张表。

        Raises:
            ValueError: 缺少必需列。

        Note:
            判定顺序固定为 换手 -> 秩自相关 -> IC_IR，所以 ``reason`` 记的是
            **第一个**不满足的条件。这样统计拒因时不会重复计数，
            也让人知道「主要卡在哪一关」。
        """
        missing = [c for c in REQUIRED_COLUMNS if c not in table.columns]
        if missing:
            raise ValueError(f"闸门输入缺列：{missing}")
        if table.empty:
            empty = pd.DataFrame(columns=[*table.columns, "reason"])
            return GateResult(passed=table.copy(), rejected=empty, thresholds=self.thresholds)

        work = table.copy()
        work["reason"] = REJECT_NONE
        # 判定顺序就是优先级：先换手（确定性成本），再秩自相关，最后 IC_IR
        turnover_bad = ~(work["turnover"] < self.max_turnover)
        autocorr_bad = ~(work["rank_autocorr"] > self.min_rank_autocorr)
        work.loc[turnover_bad, "reason"] = REJECT_TURNOVER
        work.loc[~turnover_bad & autocorr_bad, "reason"] = REJECT_AUTOCORR

        if "IC_IR" in work.columns:
            icir_bad = ~(work["IC_IR"].abs().fillna(0.0) >= self.min_abs_icir)
            work.loc[(work["reason"] == REJECT_NONE) & icir_bad, "reason"] = REJECT_ICIR

        # 数据缺失（NaN 换手/自相关）单独归因，不混进「换手过高」
        nan_rows = work["turnover"].isna() | work["rank_autocorr"].isna()
        work.loc[nan_rows, "reason"] = REJECT_NO_DATA

        passed = work[work["reason"] == REJECT_NONE].drop(columns=["reason"])
        rejected = work[work["reason"] != REJECT_NONE]

        if "IC_IR" in passed.columns:
            order = passed["IC_IR"].abs().fillna(0.0).sort_values(ascending=False).index
            passed = passed.loc[order]
        return GateResult(
            passed=passed.reset_index(drop=True),
            rejected=rejected.reset_index(drop=True),
            thresholds=self.thresholds,
        )


def gate_factors(table: pd.DataFrame, gate: TradabilityGate | None = None) -> GateResult:
    """:meth:`TradabilityGate.apply` 的便捷入口。

    Args:
        table: 可交易性表。
        gate: 闸门；``None`` 用默认阈值。

    Returns:
        GateResult: 筛选结果。
    """
    return (gate or TradabilityGate()).apply(table)


def build_gate_table(
    frame: pd.DataFrame,
    factor_cols: Sequence[str],
    freq: int = 20,
    top_frac: float = 0.2,
    ic_freq: int | None = None,
) -> pd.DataFrame:
    """一步算出「IC + 可交易性」，可直接喂给 :func:`gate_factors`。

    Args:
        frame: 长表，含 ``date`` / ``code`` 与因子列。
        factor_cols: 因子列名。
        freq: 换手统计的重采样周期（交易日）。
        top_frac: 头部比例。
        ic_freq: IC 的收益预测窗口；``None`` 用 ``freq``。

    Returns:
        pd.DataFrame: 列 ``factor`` / ``IC`` / ``IC_IR`` / ``turnover`` /
        ``rank_autocorr`` / ``annual_cost``。

    Note:
        IC 用 :func:`quant1.factors.ic.ic_series` 逐因子算。**没有前向收益
        列时 IC 为 NaN**，此时闸门的前两关（换手 / 秩自相关）仍然生效 ——
        这正是设计意图：可交易性不依赖 IC。
    """
    from quant1.factors import ic as icmod

    columns = ["factor", "IC", "IC_IR", "turnover", "rank_autocorr", "annual_cost"]
    keys = [k for k in factor_cols if k in frame.columns]
    if not keys:
        return pd.DataFrame(columns=columns)

    trad = icmod.tradability_table(frame, keys, freq=freq, top_frac=top_frac)
    if trad.empty:
        return pd.DataFrame(columns=columns)

    panel = icmod.build_panel(frame)
    window = int(ic_freq if ic_freq is not None else freq)
    stats: dict[str, tuple[float, float]] = {}
    for key in keys:
        try:
            series = icmod.ic_series(frame, key, freq=window, panel=panel)
        except (KeyError, ValueError, TypeError):
            stats[key] = (float("nan"), float("nan"))
            continue
        if len(series) < 2:
            stats[key] = (float("nan"), float("nan"))
            continue
        mean = float(series.mean())
        std = float(series.std(ddof=1))
        stats[key] = (mean, mean / std if np.isfinite(std) and std > 1e-12 else float("nan"))

    nan_pair = (float("nan"), float("nan"))
    out = trad.copy()
    out["IC"] = out["factor"].map(lambda k: stats.get(k, nan_pair)[0])
    out["IC_IR"] = out["factor"].map(lambda k: stats.get(k, nan_pair)[1])
    return out[columns]


__all__ = [
    "DEFAULT_MAX_TURNOVER",
    "DEFAULT_MIN_ABS_ICIR",
    "DEFAULT_MIN_RANK_AUTOCORR",
    "GateResult",
    "TradabilityGate",
    "build_gate_table",
    "gate_factors",
]
