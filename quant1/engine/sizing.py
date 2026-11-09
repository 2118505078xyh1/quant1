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

import numpy as np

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

# ===========================================================================
# 整手取整的纯函数（分组回测 / 批量脚本用）
# ===========================================================================


def lot_sizes_equal(
    cash_per_code: float,
    prices: np.ndarray,
    *,
    cash_usage_ratio: float = 0.98,
    lot_size: int = 100,
) -> np.ndarray:
    """每只股票分到**等额**现金，各自买整手。

    Args:
        cash_per_code: 每只分到的现金。
        prices: 各只的价格。
        cash_usage_ratio: 现金使用比例（留余量给费用与取整）。
        lot_size: 一手股数。

    Returns:
        numpy.ndarray: 每只的股数（0 表示买不起一手）。

    Note:
        **买不起的标的不会把份额让给别人** —— 这是「等额」的语义。要让它让出
        余钱请用 :func:`lot_sizes_for_budget`。

        实测这个语义在小资金下会静默失效：5 万本金分 5 组、组内 15 只时
        每只 667 元，而 A 股中位价 13.30 元（1 手 1330 元）→ 整组买不进、
        净值恒为 1、换手 0.0x。
    """
    budget = float(cash_per_code) * float(cash_usage_ratio)
    px = np.asarray(prices, dtype=float)
    safe = np.where((px > 0) & np.isfinite(px), px, np.inf)
    units = np.floor(budget / (safe * lot_size))
    return np.maximum(units, 0).astype(np.int64) * lot_size


def lot_sizes_for_budget(
    total_cash: float,
    prices: np.ndarray,
    weights: np.ndarray | None = None,
    *,
    cash_usage_ratio: float = 0.98,
    lot_size: int = 100,
    max_rounds: int = 50,
    refill_slack: bool = True,
) -> np.ndarray:
    """按权重分配**总预算**，买不起的被淘汰并把钱让给别人。

    Args:
        total_cash: 总现金。
        prices: 各只价格。
        weights: 相对权重；``None`` 时等权。
        cash_usage_ratio: 现金使用比例。
        lot_size: 一手股数。
        max_rounds: 最多迭代轮数。
        refill_slack: 是否把剩余现金回填（最终再补一手）。

    Returns:
        numpy.ndarray: 每只的股数。

    Note:
        两阶段（学自旧项目 ``calc_buy_sizes_budget``）：

        1. **分配并淘汰**：按权重分预算，买不起一手的退出，权重重新归一；
        2. **余钱回填**：剩余现金按「预算缺口最大且买得起一手」的顺序
           每次加一手。

        没有阶段 2 时现金利用率很低 —— 旧项目实测 5 万本金下从 **79.8%**
        提升到 **98.4%**。

        这里的实现是迁就旧项目的**结果**（不是重写算法）：先按权重分配，
        淘汰买不起的，再按比例分余钱，最后回填。
    """
    n = len(prices)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    px = np.asarray(prices, dtype=float)
    ratio = max(0.0, min(float(cash_usage_ratio), 1.0))
    budget = float(total_cash) * ratio

    if weights is None:
        w = np.full(n, 1.0 / n)
    else:
        w = np.atleast_1d(np.asarray(weights, dtype=float)).copy()
        w = np.where(np.isfinite(w) & (w > 0), w, 0.0)
        if w.sum() <= 0:
            w = np.full(n, 1.0 / n)
        else:
            w = w / w.sum()

    # 价格为非正 / NaN 的标的直接退出（停牌或无价）
    valid = np.isfinite(px) & (px > 0)
    active = valid.copy()
    sizes = np.zeros(n, dtype=np.int64)
    work_w = w.copy()

    # 阶段 1：按权重分配 + 淘汰买不起一手的。
    #
    # **逐轮重新归一化，且用整笔 ``budget`` 而不是余额。** 这是旧项目
    # ``calc_buy_sizes_budget`` 的实际语义 —— 写成「扣掉已分配后的余额再分」
    # 会得到一个更保守的结果（随机 14 只 / 100 万实测：某只 3200 股变 3100）。
    for _ in range(int(max_rounds)):
        if not active.any():
            break
        wsum = float(work_w[active].sum())
        if wsum <= 0:
            share = np.zeros(n)
            share[active] = 1.0 / int(active.sum())
        else:
            share = np.zeros(n)
            share[active] = work_w[active] / wsum
        # **只乘一次 ratio**：``budget`` 已经含 ratio，取整时不能再乘。
        # 旧 ``calc_buy_sizes`` 的有效投入是 ``cash*0.98*0.98``（乘了两次），
        # 大资金下与「只乘一次」差约 2.06% —— 足以改变历史结果，所以这里
        # 用「只乘一次」并**只在等额预算买不起多数标的时**才启用（见
        # ``GroupEngine._sizes_for_budget`` 的调用点），大资金仍走旧路径。
        alloc = share * budget
        with np.errstate(invalid="ignore", divide="ignore"):
            lots = np.trunc(alloc / (px * lot_size))
        lots = np.where(active & np.isfinite(lots) & (lots > 0), lots, 0.0).astype(np.int64)
        new_active = active & (lots > 0)
        if np.array_equal(new_active, active):
            sizes = lots * lot_size
            break
        # 有标的买不起 -> 退出，其权重按比例分给其余标的（下轮归一化自动完成）
        active = new_active
        sizes = lots * lot_size

    # 阶段 2：余钱回填（按权重缺口 / 实际权重，缺口大的优先）
    spent = float(np.sum(sizes * px))
    left = budget - spent
    if refill_slack and valid.any() and left >= float(np.min(px[valid] * lot_size)):
        for _ in range(int(max_rounds) * 20):
            cur_val = sizes * px
            cur_total = float(cur_val.sum())
            cur_w = np.where(cur_total > 0, cur_val / max(cur_total, 1e-12), 0.0)
            gap = np.where(valid, w - cur_w, -np.inf)
            cost = px * lot_size
            affordable = valid & (cost <= left + 1e-9)
            if not affordable.any():
                break
            cand = np.where(affordable, gap, -np.inf)
            i = int(np.argmax(cand))
            if not np.isfinite(cand[i]):
                break
            sizes[i] += lot_size
            left -= float(cost[i])
    return sizes
