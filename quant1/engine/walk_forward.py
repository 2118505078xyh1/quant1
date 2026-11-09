"""回测引擎 —— 事件式 walk-forward，撮合交给 :class:`~quant1.engine.exchange.Exchange`。

设计要点
--------
* **引擎不 import 具体实现**：选股用 ``ScoreFunc``、仓位用 ``PositionSizer``、
  撮合用 ``Exchange``。都是抽象或纯数据类。
* **每期严格 ``as_of`` 截断**：用 :class:`~quant1.core.data_view.DataView`
  派生视图，而不是自己 ``df[df.date <= d]``。
* **统计拒绝原因**：回测结束输出「N 笔未成交，其中 X% 是资金不足」——
  旧项目这个信息完全丢失，导致 5 万本金下净值恒为 1 却看不出原因。
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from quant1.core.data_view import DataView
from quant1.core.types import CostProfile, ExchangeRule, RejectReason, Trade
from quant1.engine.exchange import Exchange
from quant1.engine.sizing import PositionSizer, TopN

if TYPE_CHECKING:  # pragma: no cover
    import pandas as pd

logger = logging.getLogger(__name__)

#: 选股函数签名：``(view, date) -> {code: 分数}``。
ScoreFunc = Callable[[DataView, object], "pd.Series"]


@dataclass
class BacktestResult:
    """回测结果。

    Args:
        nav: 组合权益序列（现金 + 持仓市值，index=调仓日）。
        daily_nav: 日频净值（用持仓漂移推算，用于与日频基准比较）。
        trades: 全部成交。
        rebalances: 每次调仓的明细（DataFrame）。
        reject_stats: ``{拒绝原因: 次数}``。
        n_affordable_hist: 每次调仓「预算够买一手的标的数」列表。
        config: 回测配置摘要。

    Note:
        ``daily_nav`` 与 ``nav`` 的区别很重要：``nav`` 只有调仓日那么多点，
        直接算夏普会被放大（旧项目实测 5 个点的净值序列算出夏普 3.98）。
        ``daily_nav`` 是逐日推算的，**夏普/回撤必须用它**。
    """

    nav: pd.Series
    daily_nav: pd.Series
    trades: list[Trade] = field(default_factory=list)
    rebalances: pd.DataFrame = None  # type: ignore[assignment]
    reject_stats: dict[str, int] = field(default_factory=dict)
    n_affordable_hist: list[int] = field(default_factory=list)
    config: dict[str, object] = field(default_factory=dict)

    def rejection_report(self) -> str:
        """未成交原因报告（人可读）。

        Returns:
            str: 例如 ``"未成交 1234 笔：not_enough_cash 98%, limit_up 2%"``。
        """
        total = sum(self.reject_stats.values())
        if total == 0:
            return "没有未成交记录"
        parts = [f"{k} {v / total:.1%}" for k, v in sorted(self.reject_stats.items(), key=lambda kv: -kv[1])]
        return f"未成交 {total} 笔：" + ", ".join(parts)

    def small_capital_warning(self) -> str | None:
        """小资金告警。

        Returns:
            str | None: 若多数调仓期「够买一手的标的」很少，返回告警文本。

        Note:
            旧项目 5 万本金下整组买不进、净值恒为 1，却没有任何提示。
            这个方法让问题**在结果里可见**。
        """
        if not self.n_affordable_hist:
            return None
        import statistics

        med = statistics.median(self.n_affordable_hist)
        if med <= 3:
            return (
                f"⚠️ 资金可能不足：{len(self.n_affordable_hist)} 次调仓中，"
                f"中位数只有 {med:.0f} 只标的的预算够买一手。"
                "回测结果会严重受整手约束扭曲，建议加大本金或减少持仓数。"
            )
        return None


class WalkForwardEngine:
    """walk-forward 回测引擎。

    Args:
        rule: 交易规则。
        cost: 成本档。
        score_func: 选股函数 ``(view, date) -> Series``，返回 ``{code: 分数}``。
        sizer: 仓位控制器。
        n_hold: 目标持仓数（仅用于报告；实际由 ``sizer`` 决定）。
        warmup: 首次调仓前需要的交易日数（给因子预热）。

    Note:
        **调仓时点**：用 :meth:`rebalance_dates` 按自然月整数分组算，
        不使用 pandas 的 period 别名 —— 旧项目踩过坑：``to_period("6M")``
        里的 ``M`` 是**月**，「半年」被静默变成「每月」；``to_period("3Q")``
        退化成 ``2Q``。两个别名都不报错，只是数字悄悄变了。
    """

    def __init__(
        self,
        rule: ExchangeRule,
        cost: CostProfile,
        score_func: ScoreFunc,
        sizer: PositionSizer | None = None,
        n_hold: int = 3,
        warmup: int = 250,
    ) -> None:
        """保存配置。"""
        self.rule = rule
        self.cost = cost
        self.score_func = score_func
        self.sizer = sizer or TopN(n=n_hold)
        self.n_hold = int(n_hold)
        self.warmup = int(warmup)
        self.exchange = Exchange(rule, cost)

    # -- 调仓日 ------------------------------------------------------------

    @staticmethod
    def rebalance_dates(dates: pd.DatetimeIndex, freq_months: int) -> list:
        """算调仓日：每 ``freq_months`` 个月的**最后一个交易日**。

        Args:
            dates: 交易日序列。
            freq_months: 周期月数（1/3/6/12）。

        Returns:
            list: 调仓日列表。

        Note:
            **不用 pandas 的 period 别名。** 用「月份序号 // 周期」整数分组，
            以 2020-01 为锚点，跨年不断。
        """
        import pandas as pd

        if freq_months < 1:
            raise ValueError(f"freq_months 必须 >= 1：{freq_months}")
        if len(dates) == 0:
            return []
        idx = pd.DatetimeIndex(dates)
        grp = (idx.year * 12 + idx.month - 1 - (2020 * 12)) // int(freq_months)
        out = []
        for _, pos in pd.Series(range(len(idx)), index=grp).groupby(level=0):
            out.append(idx[int(pos.iloc[-1])])
        return sorted(out)

    # -- 主循环 ------------------------------------------------------------

    def run(
        self,
        view: DataView,
        start: str,
        end: str,
        freq_months: int = 6,
        initial_cash: float = 1_000_000.0,
    ) -> BacktestResult:
        """跑一次 walk-forward。

        Args:
            view: 数据视图（**不应带 as_of** —— 引擎自己按期截断）。
            start / end: 回测区间。
            freq_months: 调仓频率（月）。
            initial_cash: 初始资金。

        Returns:
            BacktestResult: 结果。

        Note:
            **成交价用当日开盘、信号用前一日收盘** —— 这是「收盘出信号、
            次日开盘成交」的标准假设。旧项目也是这样（``EngineGroup``
            在 ``dates[:-1:freq]`` 打分，成交在次日开盘）。

            本实现的简化：调仓日当天用**开盘价成交**，而打分用的是
            **调仓日前一日**的数据（通过 ``view.as_of(prev_date)`` 实现）。
            这样不会用到当日收盘信息。
        """
        import pandas as pd

        frame = view.frame
        mask = (frame["date"] >= pd.Timestamp(start)) & (frame["date"] <= pd.Timestamp(end))
        window = frame.loc[mask]
        if window.empty:
            raise ValueError(f"区间 {start} ~ {end} 内没有数据")

        all_dates = pd.DatetimeIndex(sorted(window["date"].unique()))
        if len(all_dates) <= self.warmup:
            raise ValueError(f"交易日太少：{len(all_dates)} <= warmup {self.warmup}")
        points = self.rebalance_dates(all_dates, freq_months)
        points = [d for d in points if d >= all_dates[self.warmup]]

        # 宽表：开盘价 / 收盘价 / 成交量 / 前收
        px_open = window.pivot_table(index="date", columns="code", values="open").sort_index()
        px_close = window.pivot_table(index="date", columns="code", values="close").sort_index()
        px_prev = px_close.shift(1)
        px_vol = window.pivot_table(index="date", columns="code", values="volume").sort_index()
        px_hfq_close = window.pivot_table(index="date", columns="code", values="hfq_close").sort_index()

        cash = float(initial_cash)
        holdings: dict[str, int] = {}
        trades: list[Trade] = []
        rows: list[dict] = []
        reject_stats: dict[str, int] = {}
        affordable_hist: list[int] = []
        daily_levels: dict[object, float] = {}

        prev_date = all_dates[0]
        for i, d in enumerate(points):
            # ---- 1. 打分（只能用 d 之前的数据）----
            prev_idx = all_dates.searchsorted(d) - 1
            if prev_idx < 0:
                continue
            signal_date = all_dates[prev_idx]
            sub = view.as_of(str(pd.Timestamp(signal_date).date()))
            try:
                scores = self.score_func(sub, signal_date)
            except Exception as exc:  # noqa: BLE001 - 单个调仓期失败不该中断整个回测
                logger.warning("%s 打分失败：%s", d.date(), exc)
                continue
            if scores is None or len(scores) == 0:
                continue

            # ---- 2. 算目标权重 ----
            hist = px_hfq_close.loc[:signal_date]
            weights = self.sizer.weights(scores, signal_date, hist)
            if not weights:
                continue

            # ---- 3. 卖出全部持仓（用 d 的开盘价）----
            if holdings:
                open_now = px_open.loc[d] if d in px_open.index else pd.Series(dtype=float)
                prev_now = px_prev.loc[d] if d in px_prev.index else pd.Series(dtype=float)
                vol_now = px_vol.loc[d] if d in px_vol.index else pd.Series(dtype=float)
                sell_trades, failed = self.exchange.sell(
                    holdings,
                    {c: float(open_now.get(c, float("nan"))) for c in holdings},
                    {c: float(prev_now.get(c, float("nan"))) for c in holdings},
                    {c: float(vol_now.get(c, 0.0)) for c in holdings},
                )
                for t in sell_trades:
                    trade = replace(t, date=d)
                    trades.append(trade)
                    cash += trade.amount - trade.commission
                    holdings.pop(trade.code, None)
                for _code, reason in failed.items():
                    reject_stats[reason.value] = reject_stats.get(reason.value, 0) + 1

            # ---- 4. 买入目标 ----
            open_now = px_open.loc[d] if d in px_open.index else pd.Series(dtype=float)
            prev_now = px_prev.loc[d] if d in px_prev.index else pd.Series(dtype=float)
            vol_now = px_vol.loc[d] if d in px_vol.index else pd.Series(dtype=float)
            intent = {c: cash * w for c, w in weights.items()}
            buy_trades, hold_result = self.exchange.buy(
                intent,
                {c: float(open_now.get(c, float("nan"))) for c in intent},
                {c: float(prev_now.get(c, float("nan"))) for c in intent},
                {c: float(vol_now.get(c, 0.0)) for c in intent},
                cash,
            )
            for t in buy_trades:
                trade = replace(t, date=d)
                trades.append(trade)
                cash -= trade.amount + trade.commission
                holdings[trade.code] = holdings.get(trade.code, 0) + trade.shares
            for reason in hold_result.rejected.values():
                if reason is not RejectReason.OK:
                    reject_stats[reason.value] = reject_stats.get(reason.value, 0) + 1
            affordable_hist.append(hold_result.n_affordable)

            # ---- 4.5 组合权益 = 现金 + 持仓市值（收盘价）----
            # 旧实现把 ``cash`` 当净值写进 ``nav``：建仓后现金≈0，nav 看起来
            # 像「净值归零」。这里必须按调仓日收盘价重新估值。
            equity = cash
            for code, sh in holdings.items():
                p = px_hfq_close.at[d, code] if d in px_hfq_close.index and code in px_hfq_close.columns else float("nan")
                if pd.isna(p):
                    p = px_close.at[d, code] if d in px_close.index and code in px_close.columns else float("nan")
                if pd.notna(p):
                    equity += sh * float(p)

            rows.append(
                {
                    "date": d,
                    "signal_date": signal_date,
                    "n_weights": len(weights),
                    "gross": sum(weights.values()),
                    "n_bought": hold_result.n_bought,
                    "n_affordable": hold_result.n_affordable,
                    "cash": cash,
                    "equity": equity,
                }
            )

            # ---- 5. 逐日净值（持有期内用收盘价漂移）----
            next_d = points[i + 1] if i + 1 < len(points) else all_dates[-1]
            seg_dates = all_dates[(all_dates > prev_date) & (all_dates <= next_d)]
            for dd in seg_dates:
                val = cash
                for code, sh in holdings.items():
                    p = px_hfq_close.at[dd, code] if dd in px_hfq_close.index and code in px_hfq_close.columns else float("nan")
                    if pd.isna(p):
                        p = px_close.at[dd, code] if dd in px_close.index and code in px_close.columns else float("nan")
                    if pd.notna(p):
                        val += sh * float(p)
                daily_levels[dd] = val
            prev_date = next_d

        if not rows:
            raise ValueError("没有任何有效调仓期 —— 检查 warmup / 数据覆盖 / 打分函数")

        reb = pd.DataFrame(rows)
        nav = pd.Series([r["equity"] for r in rows], index=pd.DatetimeIndex([r["date"] for r in rows]))
        daily = pd.Series(daily_levels).sort_index()
        if not daily.empty:
            daily = daily / daily.iloc[0] * initial_cash

        return BacktestResult(
            nav=nav,
            daily_nav=daily,
            trades=trades,
            rebalances=reb,
            reject_stats=reject_stats,
            n_affordable_hist=affordable_hist,
            config={
                "start": start,
                "end": end,
                "freq_months": freq_months,
                "initial_cash": initial_cash,
                "cost": self.cost.name,
                "rule": self.rule,
                "n_hold": self.n_hold,
            },
        )


__all__ = ["BacktestResult", "ScoreFunc", "WalkForwardEngine"]
