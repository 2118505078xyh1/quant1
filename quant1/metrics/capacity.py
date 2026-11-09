"""容量研究 —— 从成交记录反推「这个策略能做多大」。

为什么需要它
------------
回测只回答「在给定资金下赚多少」，不回答「资金放大 100 倍还成不成立」。
固定佣金与滑点是线性的，规模再大也只按比例扣；**市场冲击是二次的**：

.. math::

    impact_i = coeff \\times participation_i^2,
    \\quad participation_i = \\frac{trade_i}{day\\_turnover_i}

资金放大 ``k`` 倍时每笔成交额也放大 ``k`` 倍，参与率放大 ``k`` 倍，
于是冲击成本变成 ``k^3`` 倍，**占组合的比例变成 ``k^2`` 倍**。

本模块把一次基准回测（``impact_coeff=0``）的成交记录当作「策略形状」，
然后解析地外推到任意资金规模，不需要反复重跑回测：

.. math::

    drag(C) = coeff \\times \\left(\\frac{C}{C_0}\\right)^2
              \\times \\frac{\\sum_i amount_i \\times participation_i^2}
                            {C_0 \\times years}

这样能直接回答两类问题：

* 「年化拖累不超过 1% 时，这个策略最多能放多少钱？」
* 「放到 10 亿时，单笔最大参与率是多少？会不会超过当日成交额？」

设计边界
--------
**这是容量估算，不是成交模拟。** 它假设：

1. 资金放大后仍然买卖同一批标的、同样的权重；
2. 冲击不改变选股与调仓决策；
3. 未考虑 ``volume_limit_pct`` 导致的成交不足。

要做真实成交模拟，请在 :class:`~quant1.engine.walk_forward.WalkForwardEngine`
上直接用 ``CostProfile.impact_coeff`` 重跑 —— 本模块的价值是**扫描成本低**，
可以先把资金刻度铺开，再对少数关键点做完整重跑。
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from quant1.config import DAYS_PER_YEAR
from quant1.core.types import Trade

#: :func:`participation_frame` 的输出列。
PARTICIPATION_COLUMNS = ("date", "code", "side", "amount", "day_turnover", "participation")


def participation_frame(trades: Iterable[Trade]) -> pd.DataFrame:
    """把成交记录转成「参与率表」。

    Args:
        trades: 成交列表。

    Returns:
        pd.DataFrame: 列见 :data:`PARTICIPATION_COLUMNS`。只保留金额与当日
        成交额都有效的成交；未知成交额的记录被**丢弃而不是当成 0** ——
        把「未知」当 0 会让容量被严重高估。

    Note:
        ``day_turnover`` 默认 0，表示旧回测没有采集该字段。要得到有意义的
        容量结论，必须用带成交量数据的撮合路径（``Exchange`` 已自动记录）。
    """
    rows: list[dict[str, object]] = []
    for trade in trades:
        amount = float(trade.amount)
        turnover = float(getattr(trade, "day_turnover", 0.0))
        if not (math.isfinite(amount) and amount > 0):
            continue
        if not (math.isfinite(turnover) and turnover > 0):
            continue
        rows.append(
            {
                "date": getattr(trade, "date", None),
                "code": trade.code,
                "side": getattr(getattr(trade, "side", None), "value", str(getattr(trade, "side", ""))),
                "amount": amount,
                "day_turnover": turnover,
                "participation": amount / turnover,
            }
        )
    return pd.DataFrame(rows, columns=list(PARTICIPATION_COLUMNS))


def _infer_years(dates: Iterable[object]) -> float:
    """从成交日期推断回测年数；日期不足时返回 ``nan``。"""
    stamps = [pd.Timestamp(d) for d in dates if d is not None and not pd.isna(d)]
    if len(stamps) < 2:
        return float("nan")
    return (max(stamps) - min(stamps)).days / DAYS_PER_YEAR


@dataclass(frozen=True)
class CapacityModel:
    """由一次基准回测得到的容量模型。

    Args:
        base_capital: 基准回测的初始资金（元）。
        years: 回测年数（按实际天数 / 365.25）。
        impact_coeff: 冲击系数，与 :class:`~quant1.core.types.CostProfile` 同义。
        impact_weight: ``Σ 成交额 × 参与率²``，容量外推的核心统计量。
        max_participation: 基准回测里的单笔最大参与率。
        mean_participation: 基准回测里的平均参与率。
        n_trades: 参与率有效的成交笔数。

    Note:
        模型只依赖**成交形状**，与基准回测用的是哪个因子无关。换成另一个
        ``score_func`` 重新构造即可，不需要改本类。
    """

    base_capital: float
    years: float
    impact_coeff: float
    impact_weight: float
    max_participation: float
    mean_participation: float
    n_trades: int

    @classmethod
    def from_trades(
        cls,
        trades: Iterable[Trade],
        base_capital: float,
        years: float | None = None,
        impact_coeff: float = 0.1,
    ) -> CapacityModel:
        """从成交记录构造模型。

        Args:
            trades: 基准回测（建议 ``impact_coeff=0``）的成交列表。
            base_capital: 基准回测的初始资金。
            years: 回测年数；``None`` 时用首末成交日推断。
            impact_coeff: 要评估的冲击系数，默认 0.1（qlib 默认值）。

        Returns:
            CapacityModel: 容量模型。

        Raises:
            ValueError: 基准资金 <= 0、年数 <= 0 或冲击系数为负。

        Note:
            ``impact_coeff`` 默认 0.1 只是**占位参考**。A 股的真实系数需要
            用自己的成交数据标定，不能把 qlib 的默认值当结论。
        """
        base = float(base_capital)
        if not (math.isfinite(base) and base > 0):
            raise ValueError(f"base_capital 必须为正：{base_capital}")
        coeff = float(impact_coeff)
        if coeff < 0:
            raise ValueError(f"impact_coeff 不能为负：{impact_coeff}")

        frame = participation_frame(trades)
        span = float(years) if years is not None else _infer_years(frame["date"])
        if not (math.isfinite(span) and span > 0):
            raise ValueError(f"years 必须为正（可用首末成交日推断）：{span}")

        if frame.empty:
            return cls(
                base_capital=base,
                years=span,
                impact_coeff=coeff,
                impact_weight=0.0,
                max_participation=float("nan"),
                mean_participation=float("nan"),
                n_trades=0,
            )

        amount = frame["amount"].to_numpy(dtype=float)
        part = frame["participation"].to_numpy(dtype=float)
        return cls(
            base_capital=base,
            years=span,
            impact_coeff=coeff,
            impact_weight=float(np.sum(amount * part * part)),
            max_participation=float(np.max(part)),
            mean_participation=float(np.mean(part)),
            n_trades=int(len(frame)),
        )

    def drag(self, capital: float) -> float:
        """给定资金规模下的**年化冲击拖累**（占组合比例）。

        Args:
            capital: 组合资金（元）。

        Returns:
            float: 年化拖累，例如 ``0.012`` 表示 1.2%/年。系数或成交为空时
            返回 0；资金为负时返回 ``nan``。

        Note:
            公式是 ``coeff × (C/C0)² × impact_weight / (C0 × years)`` ——
            对资金是**平方**关系，这是容量约束比佣金更早发作的原因。
        """
        cap = float(capital)
        if not math.isfinite(cap) or cap < 0:
            return float("nan")
        if self.impact_coeff <= 0 or self.impact_weight <= 0:
            return 0.0
        scale = cap / self.base_capital
        return float(self.impact_coeff * scale * scale * self.impact_weight / (self.base_capital * self.years))

    def capital_for_drag(self, max_drag: float) -> float:
        """求「年化拖累不超过 ``max_drag``」时的最大资金。

        Args:
            max_drag: 允许的年化冲击拖累（小数），如 ``0.01`` 表示 1%/年。

        Returns:
            float: 最大资金（元）。无冲击或零成交时返回 ``inf``；
            ``max_drag=0`` 时返回 0。

        Raises:
            ValueError: ``max_drag`` 为负。
        """
        target = float(max_drag)
        if target < 0:
            raise ValueError(f"max_drag 不能为负：{max_drag}")
        if self.impact_coeff <= 0 or self.impact_weight <= 0:
            return float("inf")
        if target == 0:
            return 0.0
        scale_sq = target * self.base_capital * self.years / (self.impact_coeff * self.impact_weight)
        return float(self.base_capital * math.sqrt(scale_sq))

    def table(self, capitals: Sequence[float]) -> pd.DataFrame:
        """生成容量刻度表。

        Args:
            capitals: 待评估的资金规模（元）。

        Returns:
            pd.DataFrame: 列 ``capital`` / ``scale`` / ``max_participation`` /
            ``annual_drag`` / ``annual_drag_bps`` /
            ``exceeds_daily_volume`` / ``extrapolation_invalid``。

        Note:
            **两列布尔标记各管一件事，不能混用：**

            * ``exceeds_daily_volume``：放大后单笔成交额**超过**标的当日
              成交额 —— 真实市场里根本成交不了。
            * ``extrapolation_invalid``：单笔参与率超过 **10%**，二次型
              公式已经不可信。实测资金放大 10000 倍时它给出
              ``annual_drag = 853%`` —— 数字算得出来，但**没有任何意义**。

            这两个标记的用途不同：前者说「物理上做不到」，后者说
            「模型外推失效」。看表时应该先看后者 —— 因为在一个
            参与率 34% 的规模上，冲击成本早就不是「扣多少」的问题，
            而是「价格会被推到哪」的问题，模型根本没建模这一层。

            ``10%`` 这个阈值的依据：qlib 的 ``impact_cost`` 系数取 0.1
            时，参与率 10% 对应冲击 0.1%，与万一佣金同量级；超过它之后
            二次外推的误差开始主导结果。
        """
        rows = []
        for capital in capitals:
            cap = float(capital)
            scale = cap / self.base_capital
            drag = self.drag(cap)
            rows.append(
                {
                    "capital": cap,
                    "scale": scale,
                    "max_participation": self.max_participation * scale,
                    "annual_drag": drag,
                    "annual_drag_bps": drag * 10_000.0,
                    "exceeds_daily_volume": bool(scale * self.max_participation >= 1.0),
                    "extrapolation_invalid": bool(scale * self.max_participation > 0.10),
                }
            )
        return pd.DataFrame(rows)


__all__ = ["PARTICIPATION_COLUMNS", "CapacityModel", "participation_frame"]
