"""仓位管理 —— 可插拔的目标权重（学 rqalpha 的 Mod 模式）。

旧项目的问题
------------
``group_engine`` 是**硬编码满仓**的：每次调仓先全卖再全买，``cash`` 只是
内部状态。全仓搜 ``cash_ratio`` / ``position_ratio`` / ``exposure`` 零结果。
加仓位控制要改引擎核心，会破坏全部历史结果。

本项目把仓位做成**独立抽象**：引擎只依赖 :class:`PositionSizer` 接口，
换仓位逻辑不需要改引擎。
"""

from __future__ import annotations

import abc
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    import pandas as pd


class PositionSizer(abc.ABC):
    """仓位控制器接口：给定每只标的的打分，输出目标权重。

    实现方必须满足：

    * 权重和 ``<= 1``（允许留现金）；
    * 权重 ``>= 0``（本项目不做空 —— A 股个人无法做空）；
    * **只能用 ``as_of`` 之前的数据**。
    """

    @abc.abstractmethod
    def weights(
        self,
        scores: pd.Series,
        date,
        history: pd.DataFrame | None = None,
    ) -> dict[str, float]:
        """算目标权重。

        Args:
            scores: ``{code: 分数}``，已按多头方向排序（分高者优先）。
            date: 调仓日（**不能用到它之后的数据**）。
            history: 可选的历史价格宽表（index=date，columns=code），
                只含 ``date`` 及之前的数据。

        Returns:
            dict: ``{code: 目标权重}``。
        """


class TopN(PositionSizer):
    """等权持有分数最高的 N 只。

    Args:
        n: 持仓数。
        gross: 总仓位（1.0 = 满仓）。

    Note:
        这是最朴素的实现，也是旧项目的默认。**但旧项目的问题不在选前 N，
        在于它把「选 N 只」和「仓位恒定 100%」绑死了。**
    """

    def __init__(self, n: int = 3, gross: float = 1.0) -> None:
        """保存参数。"""
        if n < 1:
            raise ValueError(f"n 必须 >= 1：{n}")
        if not 0 < gross <= 1:
            raise ValueError(f"gross 必须在 (0,1]：{gross}")
        self.n = int(n)
        self.gross = float(gross)

    def weights(self, scores, date, history=None) -> dict[str, float]:
        """取前 N 名等权。"""
        ranked = scores.dropna().sort_values(ascending=False)
        picked = list(ranked.index[: self.n])
        if not picked:
            return {}
        w = self.gross / len(picked)
        return {c: w for c in picked}


class VolTarget(TopN):
    """在 TopN 基础上叠加**波动率目标**（按已实现波动调整总仓位）。

    Args:
        n: 持仓数。
        target_vol: 年化目标波动率。
        window: 波动率估计窗口。
        lookback: 用多少历史日收益算波动。
        min_gross: 总仓位下限。
        max_gross: 总仓位上限。

    Note:
        旧项目实测结论（12.7 年纳指）：

        ==============  ========  ===========  ========
        规则            年化      夏普(rf=2%)  最大回撤
        ==============  ========  ===========  ========
        满仓            19.17%    0.837        28.6%
        波动目标 20%    17.85%    **0.885**    **23.2%**
        ==============  ========  ===========  ========

        「用 1.3pp 年化换 5.4pp 回撤」。**但要注意两点**：

        1. 旧项目实测的是**日频调仓**版；只在再平衡日调时回撤**没有改善**
           （仍是 28.6%），必须把调仓频率也考虑进去；
        2. 目标波动**必须低于资产实际波动**才生效 —— 纳指+黄金等权的
           实际波动只有 13.4%，目标 20% 会让公式恒大于 1、被上限夹住，
           机制完全空转（旧项目实测夏普 1.144 -> 1.141）。

        所以本实现加了 ``min_gross`` 并会**告警机制空转**。
    """

    def __init__(
        self,
        n: int = 3,
        target_vol: float = 0.20,
        window: int = 60,
        lookback: int = 120,
        min_gross: float = 0.0,
        max_gross: float = 1.0,
    ) -> None:
        """保存参数。"""
        super().__init__(n=n, gross=1.0)
        if not 0 < target_vol < 5:
            raise ValueError(f"target_vol 不合理：{target_vol}")
        if not 0 <= min_gross <= max_gross <= 1:
            raise ValueError(f"仓位区间不合法：[{min_gross}, {max_gross}]")
        self.target_vol = float(target_vol)
        self.window = int(window)
        self.lookback = int(lookback)
        self.min_gross = float(min_gross)
        self.max_gross = float(max_gross)

    def _realized_vol(self, history: pd.DataFrame | None) -> float | None:
        """算组合等权的已实现年化波动。

        Args:
            history: 价格宽表（index=date，columns=code）。

        Returns:
            float | None: 年化波动；数据不足返回 ``None``。
        """
        import math

        if history is None or history.empty or len(history) < 20:
            return None
        ret = history.pct_change(fill_method=None).dropna(how="all")
        if ret.empty:
            return None
        port = ret.mean(axis=1)  # 等权组合日收益
        sd = float(port.std(ddof=1))
        if not math.isfinite(sd) or sd <= 1e-12:
            return None
        return sd * math.sqrt(252.0)

    def weights(self, scores, date, history=None) -> dict[str, float]:
        """按波动率目标调整总仓位。"""
        base = super().weights(scores, date, history)
        if not base:
            return {}
        vol = self._realized_vol(history)
        if vol is None or vol <= 1e-12:
            gross = self.max_gross
        else:
            gross = self.target_vol / vol
        if vol is not None and vol < self.target_vol:
            # **机制空转**：目标波动高于实际波动，``target/vol > 1`` 被
            # ``max_gross`` 夹住，仓位恒为上限 —— 等于没做波动率管理。
            #
            # 实测（旧项目, 纳指+黄金等权）: 实际波动 13.4% < 目标 20%，
            # 平均仓位 98%，夏普 1.144 -> 1.141（等于没变）。
            # 目标波动**必须低于资产实际波动**才生效。
            import logging as _lg

            _lg.getLogger(__name__).warning(
                "波动率目标空转：实际波动 %.1f%% < 目标 %.1f%%，" "仓位恒为上限 %.0f%%。要生效需把 target_vol 调到 %.1f%% 以下",
                vol * 100,
                self.target_vol * 100,
                self.max_gross * 100,
                vol * 100,
            )
        gross = min(max(gross, self.min_gross), self.max_gross)
        n = len(base)
        return {c: gross / n for c in base}


class FixedGross(PositionSizer):
    """固定总仓位（不分标的，权重由分数决定）。

    Args:
        gross: 总仓位比例。

    Note:
        旧项目实测：**永久降仓是纯亏**。100% -> 80% 仓，回撤只少 0.7pp，
        年化少 1.64pp。这个类存在是为了做对照，不是推荐用法。
    """

    def __init__(self, n: int = 3, gross: float = 0.5) -> None:
        """保存参数。"""
        self.inner = TopN(n=n, gross=gross)
        self.gross = float(gross)

    def weights(self, scores, date, history=None) -> dict[str, float]:
        """固定仓位等权。"""
        return self.inner.weights(scores, date, history)


__all__ = ["FixedGross", "PositionSizer", "TopN", "VolTarget"]
