"""P3 组合层：70% 纳指 ETF + 30% A 股袖子（512890 / 159943 MA44 切换）。

## 预登记（跑之前写死，跑完不做「挑最好」）

* **资金与权重**：100 万，513100 70 万、A 股袖子 30 万。**不做 70/30 再平衡**
  —— 两腿各自复利，权重随行情漂移。再平衡是另一个策略，不在本脚本里。
* **A 股袖子**：默认 512890（红利低波）。159943（深证成指）的 **MA44 状态
  信号为 1** 时，袖子切到 159943；信号回到 0 时切回 512890。信号就是
  HISTORY 3.6 已登记的 ``total_close > MA44(total_close)``，**不重新调参**。
* **执行**：T 日收盘定信号，T+1 开盘成交（``lag=1``）；ETF T+0，允许同日
  卖出旧腿后立即买入新腿。涨跌停/滑点用**同一后复权序列的真实前收**
  （``hfq_close.shift(1)``），不复制 ``run_timing`` 用当日 close 当
  ``prev_closes`` 的怪癖。
* **窗口**：513100 与 512890 的首个共同 bar 起（2019-01-18）到三者共同
  最后 bar。159943 的信号用其 2015-07 起的全历史预热，**不截断预热段**。
* **成本**：:func:`quant1.config.etf_cost_profile`（佣金 2.5bp/边、滑点 2bp、
  价差 0.5bp、二次冲击 0.1）+ :func:`etf_exchange_rule`（整手 100、
  涨跌停 ±10%、单日成交量上限 10%、T+0）。两次换手都计入。
* **成交约束**：卖出按 ``volume_cap`` 部分成交、次日续卖；买入被 cap 后
  **不补**（镜像 ``run_timing``）。159943 日成交额中位数只有 142 万，这条
  约束会真实压低进攻腿的仓位 —— 这不是 bug，是容量。
* **对比行**（预登记，不按结果增删）：

  ==================  ==========================================
  组合A               70% 513100 + 30% 512890，买入持有
  组合B               70% 513100 + 30% 袖子（MA44 切换）
  袖子A               30 万 512890，买入持有
  袖子B               30 万袖子（MA44 切换）
  ==================  ==========================================

  另外报告 70 万 513100 单腿与 512890 单腿，仅用于分解，不参与任何选择。

## 已试 / 未试（诚实清单）

* **已试**：HISTORY 3.6 的 159943 / 159901 MA44 单标的择时；P2 的多因子
  时序择时（已被证伪，不进本脚本信号）。
* **已试（本脚本，2026-11-11）**：70/30 + A 股袖子切换。这是**配置层**
  实验，不是新信号；MA44 是提前登记的参数，本脚本不扫描周期/权重。
* **未试**：70/30 再平衡、A 股袖子做空/对冲、513100 溢价折价建模、
  159943 之外的进攻腿、按波动率调权重、月度/季度调仓。没有这些变体的
  证据，不要从本脚本的结果外推。

## 口径与已知局限

* 513100 / 512890 **不在** :data:`quant1.data.etf_quote.ETF_INDEX`，没有
  跟踪指数可做交叉校验。两者走直连路径：新浪 K 线 + ``fetch_actions`` +
  ``build_adjusted(index_daily=None)``。只做「后复权日收益 ≤ 10.5%」的
  物理上限检查；这**不能**替代指数相关性校验。
* 513100 是 QDII ETF，场内价格含溢价/折价，且按 A 股交易时段成交；
  本脚本用其人民币场内价，不建模美股盘后波动与 QDII 额度。
* 512890 在新浪 ``hfq.js`` 里没有分红事件。若源端漏记分红，红利腿收益
  会被低估；这是数据源局限，不是策略结论。
* 回测只有 2019-01-18 起的约 7.8 年，覆盖 2020 疫情、2022 熊市与
  2023-2025 纳指上涨，但仍是单一历史路径；没有样本外。
* 组合 A/B 的基准分别是自身 / 组合 A；袖子 B 的基准是袖子 A。这样
  ``excess_cagr`` 回答的是「切换相对不切换」，不是相对某个市场指数。
* ``assemble_metrics`` 的仓位暴露用 ``position_value``（真实持仓市值）；
  ``hold_value`` 是同期买入持有基准，不参与暴露计算。
* 159943 的 2019+ 表现比 2016+ 更短，MA44 的登记证据主要来自 2016+；
  本脚本不据此重选周期，但读者应知道窗口变短会放大单一路径的影响。

用法::

    python scripts/etf_portfolio_switch.py
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quant1.backtest.price_basis import round_price_columns
from quant1.config import etf_cost_profile, etf_exchange_rule
from quant1.core.types import OrderSide, RejectReason
from quant1.data.etf_quote import _symbol, build_adjusted, load_etf_quote
from quant1.data.fetch import sina_stock
from quant1.engine.exchange import Exchange
from quant1.metrics.performance import assemble_metrics
from quant1.strategy.etf_backtest import run_etf_timing
from quant1.strategy.etf_timing import build_signal_frame
from quant1.strategy.runner import TRADE_COLUMNS

#: 纳指腿（人民币场内价）。
US_CODE = "513100"
#: 袖子默认腿：红利低波。
DEFENSIVE_CODE = "512890"
#: 袖子进攻腿：深证成指 ETF。
OFFENSIVE_CODE = "159943"
#: 已登记的均线周期。**不扫描、不改。**
MA_PERIOD = 44
#: 三者首个共同 bar。512890 在 2019-01-18 上市。
START_DATE = "2019-01-18"
#: 组合总资金与两腿资金。
COMBO_CASH = 1_000_000.0
US_CASH = 700_000.0
SLEEVE_CASH = 300_000.0

#: 数据质量上限：场内 ETF 涨跌停 ±10%，留 0.5pp 余量。
MAX_ABS_DAILY_RET = 0.105


@dataclass
class PortfolioResult:
    """一条腿或一个组合的逐日净值、成交与诊断。"""

    label: str
    initial_cash: float
    value_df: pd.DataFrame
    trade_df: pd.DataFrame
    metrics: dict[str, Any] = field(default_factory=dict)
    switch_count: int = 0
    partial_sell_days: int = 0
    sell_blocked_days: int = 0
    buy_capped: int = 0
    sell_capped: int = 0
    buy_rejections: dict[str, int] = field(default_factory=dict)
    sell_rejections: dict[str, int] = field(default_factory=dict)
    days_offense: int = 0
    days_defense: int = 0
    days_cash: int = 0
    rebalance_count: int = 0


def _bump(mapping: dict[str, int], reason: Any) -> None:
    """把拒绝原因计数加一。"""
    key = getattr(reason, "value", str(reason))
    mapping[key] = mapping.get(key, 0) + 1


def _trade_row(date: pd.Timestamp, trade: Any, pnl: float) -> dict[str, Any]:
    """把引擎成交转成 ``TRADE_COLUMNS`` 的一行。"""
    return {
        "date": date,
        "action": "buy" if trade.side is OrderSide.BUY else "sell",
        "size": int(trade.shares),
        "price": float(trade.price),
        "commission": float(trade.commission),
        "impact": float(trade.impact),
        "pnl": pnl,
        "day_turnover": float(trade.day_turnover),
    }


class Book:
    """一条独立资金腿的现金/持仓账本。

    两腿分开记账是**预登记的一部分**：70/30 不再平衡。把纳指腿的现金和
    A 股袖子的现金混在一起，袖子的切换就可能偷偷用掉纳指腿的钱，等于
    做了再平衡。分开之后，每腿只能用自己的现金。
    """

    def __init__(self, exchange: Exchange, cash: float) -> None:
        self.exchange = exchange
        self.cash = float(cash)
        self.shares: dict[str, int] = {}
        self.cost_basis: dict[str, float] = {}
        self.trades: list[dict[str, Any]] = []
        self.switch_count = 0
        self.partial_sell_days = 0
        self.sell_blocked_days = 0
        self.buy_capped = 0
        self.sell_capped = 0
        self.buy_rejections: dict[str, int] = {}
        self.sell_rejections: dict[str, int] = {}

    def can_trade(self, code: str, date: pd.Timestamp, side: OrderSide, aligned: dict[str, pd.DataFrame]) -> bool:
        """当日是否至少能成交一手（价格/成交量/涨跌停/成交量上限）。"""
        row = aligned[code].loc[date]
        price = float(row["open"])
        volume = float(row["volume"])
        if not (np.isfinite(price) and price > 0):
            return False
        if not (np.isfinite(volume) and volume > 0):
            return False
        if self.exchange.volume_cap(volume) < self.exchange.rule.lot_size:
            return False
        ok, _, _ = self.exchange.tradable(price, float(row["prev_close"]), volume, side)
        return bool(ok)

    def buy(self, code: str, budget: float, date: pd.Timestamp, aligned: dict[str, pd.DataFrame]) -> bool:
        """按绝对预算买入一次；返回是否至少成交一手。"""
        if not self.can_trade(code, date, OrderSide.BUY, aligned):
            return False
        budget = min(float(budget), float(self.cash))
        if budget <= 0:
            return False
        row = aligned[code].loc[date]
        filled, result = self.exchange.buy(
            intent={code: budget},
            prices={code: float(row["open"])},
            prev_closes={code: float(row["prev_close"])},
            volumes={code: float(row["volume"])},
            cash=self.cash,
            allow_refill=False,
            absolute_budget=True,
            reserve_ratio=0.0,
        )
        for trade in filled:
            cash_out = float(trade.amount) + float(trade.commission)
            self.cash -= cash_out
            self.shares[code] = self.shares.get(code, 0) + int(trade.shares)
            self.cost_basis[code] = self.cost_basis.get(code, 0.0) + cash_out
            self.trades.append(_trade_row(date, trade, np.nan))
        if code in result.rejected:
            _bump(self.buy_rejections, result.rejected[code])
            if result.rejected[code] is RejectReason.VOLUME_LIMIT:
                self.buy_capped += 1
        if self.cash < -1e-6:
            raise RuntimeError(f"{date.date()} {code} 买入后现金为负：{self.cash:.6f}")
        return bool(filled)

    def sell_amount(self, code: str, amount: float, date: pd.Timestamp, aligned: dict[str, pd.DataFrame]) -> int:
        """卖出不超过 ``amount`` 元的持仓；返回剩余股数。

        ``amount=inf`` 表示全部卖出（:meth:`sell_all` 的语义）。实际成交仍受
        涨跌停、成交量上限与整手约束；卖不完的股数留在账本里。
        """
        shares_before = int(self.shares.get(code, 0))
        if shares_before <= 0 or amount <= 0:
            return shares_before
        if not self.can_trade(code, date, OrderSide.SELL, aligned):
            self.sell_blocked_days += 1
            return shares_before
        row = aligned[code].loc[date]
        price = float(row["open"])
        lot = self.exchange.rule.lot_size
        if math.isinf(amount):
            target = shares_before
        else:
            target = int(float(amount) / price / lot) * lot
            target = min(target, shares_before)
        if target <= 0:
            return shares_before
        filled, failed = self.exchange.sell(
            holdings={code: target},
            prices={code: price},
            prev_closes={code: float(row["prev_close"])},
            volumes={code: float(row["volume"])},
        )
        avg_cost = self.cost_basis.get(code, 0.0) / shares_before if shares_before else 0.0
        for trade in filled:
            proceeds = float(trade.amount) - float(trade.commission)
            pnl = proceeds - avg_cost * int(trade.shares)
            self.cash += proceeds
            self.shares[code] -= int(trade.shares)
            self.cost_basis[code] -= avg_cost * int(trade.shares)
            self.trades.append(_trade_row(date, trade, pnl))
        if code in failed:
            _bump(self.sell_rejections, failed[code])
            if failed[code] is RejectReason.VOLUME_LIMIT:
                self.sell_capped += 1
        if self.shares.get(code, 0) <= 0:
            self.shares[code] = 0
            self.cost_basis[code] = 0.0
        else:
            self.partial_sell_days += 1
        return int(self.shares.get(code, 0))

    def sell_all(self, code: str, date: pd.Timestamp, aligned: dict[str, pd.DataFrame]) -> int:
        """卖出该标的全部可卖持仓；返回剩余股数。"""
        return self.sell_amount(code, float("inf"), date, aligned)

    def value_at_open(self, codes: list[str], date: pd.Timestamp, aligned: dict[str, pd.DataFrame]) -> float:
        """按当日开盘价估值（现金 + 持仓）；无开盘价时退到收盘价。"""
        total = float(self.cash)
        for code in codes:
            shares = int(self.shares.get(code, 0))
            if shares <= 0:
                continue
            row = aligned[code].loc[date]
            price = float(row["open"])
            if not (np.isfinite(price) and price > 0):
                price = float(row["close"])
            if not (np.isfinite(price) and price > 0):
                raise ValueError(f"{date.date()} {code} 无有效价格，无法估值")
            total += shares * price
        return total

    def snapshot(self, date: pd.Timestamp, aligned: dict[str, pd.DataFrame]) -> tuple[float, float]:
        """返回 ``(总市值, 持仓市值)``；停牌日沿用最后收盘价。"""
        position_mv = 0.0
        for code, shares in self.shares.items():
            if shares <= 0:
                continue
            price = float(aligned[code].loc[date, "close"])
            if not np.isfinite(price):
                raise ValueError(f"{date.date()} {code} 无有效收盘价，无法估值")
            position_mv += shares * price
        return self.cash + position_mv, position_mv


def load_frames() -> tuple[dict[str, pd.DataFrame], Any]:
    """加载三只 ETF 的行情。

    159943 走 :func:`load_etf_quote`（有跟踪指数可做质量报告）；
    513100 / 512890 不在 ``ETF_INDEX``，走直连路径，没有指数交叉校验。
    """
    offensive, quality = load_etf_quote(OFFENSIVE_CODE, check=False)
    frames = {OFFENSIVE_CODE: offensive}
    for code in (US_CODE, DEFENSIVE_CODE):
        symbol = _symbol(code)
        kline = sina_stock.fetch_kline(symbol)
        actions = sina_stock.fetch_actions(symbol)
        frames[code] = build_adjusted(code, kline, actions, index_daily=None)
    for frame in frames.values():
        # 与 run_timing 一样把价格压到 3 位小数，避免浮点尾差进入现金结算。
        round_price_columns(frame, ["hfq_open", "hfq_close"])
    return frames, quality


def align_frames(frames: dict[str, pd.DataFrame]) -> tuple[pd.DatetimeIndex, dict[str, pd.DataFrame]]:
    """把三只 ETF 对齐到交易日并集。

    * ``close`` 用 ffill 估值（停牌日沿用最后收盘）；
    * ``open`` 不 ffill —— NaN 表示当日没有可成交的 bar；
    * ``volume`` 缺失填 0，交给 ``volume_cap`` 拒绝；
    * ``prev_close`` 用**同一后复权序列的真实前收**。折算/分红日因子跳变，
      这样得到的涨跌停基准与交易所的除权调整后前收一致；不用
      ``run_timing`` 的「当日 close 当前收」。
    """
    all_dates = sorted(set().union(*(set(frame.index) for frame in frames.values())))
    calendar = pd.DatetimeIndex(all_dates)
    aligned: dict[str, pd.DataFrame] = {}
    for code, frame in frames.items():
        close = frame["hfq_close"].reindex(calendar).ffill()
        aligned[code] = pd.DataFrame(
            {
                "open": frame["hfq_open"].reindex(calendar),
                "close": close,
                "prev_close": close.shift(1),
                "volume": frame["volume"].reindex(calendar).fillna(0.0),
            }
        )
    return calendar, aligned


def build_exec_signal(frames: dict[str, pd.DataFrame], calendar: pd.DatetimeIndex) -> tuple[pd.Series, pd.Series]:
    """构造 159943 的 MA44 状态信号与 T+1 执行信号。

    Returns:
        tuple: ``(state, exec_signal)``。``state`` 是 T 日收盘可知的状态；
        ``exec_signal`` 是它按主日历下移一格后的结果（T+1 开盘执行）。
    """
    quotes = frames[OFFENSIVE_CODE]
    work = quotes.reset_index() if quotes.index.name == "date" else quotes.copy()
    signal_frame = build_signal_frame(work, MA_PERIOD)
    state = signal_frame.set_index("date")["signal"].reindex(calendar).ffill().fillna(0).astype(int)
    return state, state.shift(1).fillna(0).astype(int)


def _make_result(
    label: str,
    initial_cash: float,
    dates: pd.DatetimeIndex,
    navs: list[float],
    positions: list[float],
    book: Book,
) -> PortfolioResult:
    """把逐日序列与账本打包成 :class:`PortfolioResult`。"""
    value_df = pd.DataFrame(
        {
            "strategy_value": np.asarray(navs, dtype=float) / initial_cash,
            "position_value": np.asarray(positions, dtype=float) / initial_cash,
        },
        index=dates,
    )
    if book.trades:
        trade_df = pd.DataFrame(book.trades)
        trade_df = trade_df[TRADE_COLUMNS]
    else:
        trade_df = pd.DataFrame(columns=TRADE_COLUMNS)
    return PortfolioResult(
        label=label,
        initial_cash=float(initial_cash),
        value_df=value_df,
        trade_df=trade_df,
        switch_count=book.switch_count,
        partial_sell_days=book.partial_sell_days,
        sell_blocked_days=book.sell_blocked_days,
        buy_capped=book.buy_capped,
        sell_capped=book.sell_capped,
        buy_rejections=dict(book.buy_rejections),
        sell_rejections=dict(book.sell_rejections),
    )


def run_buy_hold(
    code: str,
    cash: float,
    dates: pd.DatetimeIndex,
    aligned: dict[str, pd.DataFrame],
    label: str,
) -> PortfolioResult:
    """买入持有单腿：首日（或首个可成交日）买入，之后不再交易。"""
    book = Book(Exchange(rule=etf_exchange_rule(), cost=etf_cost_profile()), cash)
    navs: list[float] = []
    positions: list[float] = []
    for date in dates:
        if book.shares.get(code, 0) == 0:
            book.buy(code, cash, date, aligned)
        nav, position = book.snapshot(date, aligned)
        navs.append(nav)
        positions.append(position)
    return _make_result(label, cash, dates, navs, positions, book)


def run_switch(
    defensive: str,
    offensive: str,
    exec_signal: pd.Series,
    cash: float,
    dates: pd.DatetimeIndex,
    aligned: dict[str, pd.DataFrame],
    label: str,
) -> PortfolioResult:
    """A 股袖子：防御腿 / 进攻腿二态切换。

    执行细节（预登记）：

    * 目标腿当日不可成交（无 bar / 成交量上限不足一手 / 涨跌停）时，
      **整个切换推迟**，不先卖出旧腿 —— 避免因为进攻腿停牌而意外空仓；
    * 旧腿只能部分卖出时，次日续卖；未卖完不买新腿；
    * 新腿买入被成交量上限截断后**不补**（与 ``run_timing`` 的买入语义一致）。
    """
    book = Book(Exchange(rule=etf_exchange_rule(), cost=etf_cost_profile()), cash)
    navs: list[float] = []
    positions: list[float] = []
    asset: str | None = None
    pending_from: str | None = None
    days_offense = 0
    days_defense = 0
    days_cash = 0

    for date in dates:
        desired = offensive if int(exec_signal.at[date]) == 1 else defensive

        if asset is None:
            if book.buy(desired, book.cash, date, aligned):
                if pending_from is not None and desired != pending_from:
                    book.switch_count += 1
                pending_from = None
                asset = desired
        elif desired != asset:
            # 目标腿必须先可买、旧腿必须先可卖，才动第一笔卖单。
            if book.can_trade(desired, date, OrderSide.BUY, aligned) and book.can_trade(asset, date, OrderSide.SELL, aligned):
                remaining = book.sell_all(asset, date, aligned)
                if remaining == 0:
                    pending_from, asset = asset, None
                    if book.buy(desired, book.cash, date, aligned):
                        if pending_from is not None and desired != pending_from:
                            book.switch_count += 1
                        pending_from = None
                        asset = desired

        if asset == offensive:
            days_offense += 1
        elif asset == defensive:
            days_defense += 1
        else:
            days_cash += 1

        nav, position = book.snapshot(date, aligned)
        navs.append(nav)
        positions.append(position)

    result = _make_result(label, cash, dates, navs, positions, book)
    result.days_offense = days_offense
    result.days_defense = days_defense
    result.days_cash = days_cash
    return result


def combine_results(label: str, legs: list[PortfolioResult], initial_cash: float) -> PortfolioResult:
    """把独立资金腿按绝对市值相加，得到组合净值。"""
    dates = legs[0].value_df.index
    for leg in legs[1:]:
        if not leg.value_df.index.equals(dates):
            raise ValueError(f"{leg.label} 与 {legs[0].label} 的日期轴不一致")
    nav = sum(leg.value_df["strategy_value"].to_numpy(dtype=float) * leg.initial_cash for leg in legs)
    position = sum(leg.value_df["position_value"].to_numpy(dtype=float) * leg.initial_cash for leg in legs)
    value_df = pd.DataFrame(
        {
            "strategy_value": nav / initial_cash,
            "position_value": position / initial_cash,
        },
        index=dates,
    )
    frames = [leg.trade_df for leg in legs if len(leg.trade_df)]
    if frames:
        trade_df = pd.concat(frames, ignore_index=True).sort_values("date").reset_index(drop=True)
        trade_df = trade_df[TRADE_COLUMNS]
    else:
        trade_df = pd.DataFrame(columns=TRADE_COLUMNS)

    result = PortfolioResult(label=label, initial_cash=float(initial_cash), value_df=value_df, trade_df=trade_df)
    for leg in legs:
        result.switch_count += leg.switch_count
        result.partial_sell_days += leg.partial_sell_days
        result.sell_blocked_days += leg.sell_blocked_days
        result.buy_capped += leg.buy_capped
        result.sell_capped += leg.sell_capped
        result.days_offense += leg.days_offense
        result.days_defense += leg.days_defense
        result.days_cash += leg.days_cash
        for key, value in leg.buy_rejections.items():
            result.buy_rejections[key] = result.buy_rejections.get(key, 0) + value
        for key, value in leg.sell_rejections.items():
            result.sell_rejections[key] = result.sell_rejections.get(key, 0) + value
    return result


def attach_metrics(result: PortfolioResult, benchmark: pd.Series, name: str) -> PortfolioResult:
    """挂上同期买入持有基准并计算绩效指标。"""
    bench = benchmark.reindex(result.value_df.index)
    if bench.isna().any():
        raise ValueError(f"{result.label} 的基准含 NaN")
    result.value_df["hold_value"] = bench.to_numpy(dtype=float)
    result.metrics = assemble_metrics(
        result.value_df,
        result.trade_df,
        bench.to_numpy(dtype=float),
        result.initial_cash,
        name,
    )
    return result


def _cost_of(result: PortfolioResult) -> float:
    """Σ佣金 + Σ冲击（滑点已含在成交价里，不重复计）。"""
    if result.trade_df.empty:
        return 0.0
    return float(result.trade_df["commission"].sum() + result.trade_df["impact"].sum())


def _print_table(rows: list[PortfolioResult], title: str) -> None:
    """打印主对比表。"""
    print(title)
    print(
        f"{'策略':<26} {'CAGR':>8} {'夏普':>7} {'最大回撤':>9} {'暴露':>8} {'期末(万)':>9} "
        f"{'成交':>5} {'平仓':>5} {'胜率':>7} {'切换':>5} {'成本(元)':>10}"
    )
    print("-" * 118)
    for result in rows:
        metrics = result.metrics
        closed = int(metrics["tot_trades"])
        win = f"{metrics['win_ratio'] * 100:>6.1f}%" if closed else "     —"
        print(
            f"{result.label:<26} "
            f"{metrics['strategy_cagr'] * 100:>7.2f}% "
            f"{metrics['strategy_sharpe']:>7.3f} "
            f"{metrics['strategy_max_dd'] * 100:>8.2f}% "
            f"{metrics['equity_exposure'] * 100:>7.2f}% "
            f"{metrics['end_value'] / 10000:>9.2f} "
            f"{len(result.trade_df):>5} {closed:>5} {win} {result.switch_count:>5} {_cost_of(result):>10,.0f}"
        )
    print()


def _print_excess(label: str, base: PortfolioResult, variant: PortfolioResult) -> None:
    """打印相对基准的增量。"""
    a = base.metrics
    b = variant.metrics
    print(
        f"{label}：CAGR {b['strategy_cagr'] * 100 - a['strategy_cagr'] * 100:+.2f}pp，"
        f"夏普 {b['strategy_sharpe'] - a['strategy_sharpe']:+.3f}，"
        f"最大回撤 {b['strategy_max_dd'] * 100 - a['strategy_max_dd'] * 100:+.2f}pp，"
        f"成本 {_cost_of(variant) - _cost_of(base):+,.0f} 元"
    )


def _validate_frames(frames: dict[str, pd.DataFrame]) -> None:
    """数据物理上限检查：后复权日收益不能超过 ±10.5%。"""
    for code, frame in frames.items():
        returns = frame["hfq_close"].pct_change().abs()
        worst = float(returns.max()) if len(returns.dropna()) else 0.0
        if worst > MAX_ABS_DAILY_RET + 1e-9:
            when = returns.idxmax()
            raise ValueError(f"{code} 后复权日收益 {worst:.2%} 超过 {MAX_ABS_DAILY_RET:.1%}（{when.date()}），数据不可用")


def price_buy_hold_stats(frame: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> tuple[float, float]:
    """价格口径的买入持有 ``(CAGR, 最大回撤)``，不含成本与容量。"""
    sub = frame.loc[(frame.index >= start) & (frame.index <= end), "hfq_close"].astype(float)
    if len(sub) < 2:
        return float("nan"), float("nan")
    years = (sub.index[-1] - sub.index[0]).days / 365.25
    cagr = (sub.iloc[-1] / sub.iloc[0]) ** (1.0 / years) - 1.0 if years > 0 else float("nan")
    max_dd = float((sub / sub.cummax() - 1.0).min())
    return float(cagr), max_dd


def main(argv: list[str] | None = None) -> int:
    """加载数据、跑四条预登记对比 + 单腿分解。"""
    parser = argparse.ArgumentParser(description="70% 513100 + 30% A 股袖子（MA44 切换）")
    parser.parse_args(argv)

    print("=" * 118)
    print("P3 组合：70% 513100 + 30% A 股袖子（默认 512890，159943 MA44 信号触发时切换）")
    print("=" * 118)

    frames, quality = load_frames()
    _validate_frames(frames)
    calendar, aligned = align_frames(frames)
    common_start = max(frame.index.min() for frame in frames.values())
    common_end = min(frame.index.max() for frame in frames.values())
    if common_start != pd.Timestamp(START_DATE):
        raise ValueError(f"共同起点 {common_start.date()} 与预登记的 {START_DATE} 不一致")
    dates = calendar[(calendar >= common_start) & (calendar <= common_end)]
    _, exec_signal = build_exec_signal(frames, calendar)
    signal = exec_signal.loc[dates]

    print("\n[数据]")
    for code in (US_CODE, DEFENSIVE_CODE, OFFENSIVE_CODE):
        frame = frames[code]
        turnover = float((frame["volume"] * frame["close"]).median())
        ret = frame["hfq_close"].pct_change().abs()
        print(
            f"  {code}: {len(frame)} bars {frame.index[0].date()} ~ {frame.index[-1].date()}  "
            f"折算 {frame.attrs.get('n_splits', 0)} 次 分红 {frame.attrs.get('n_dividends', 0)} 次  "
            f"最大|日收益| {float(ret.max()):.2%}  中位成交额 {turnover:,.0f} 元"
        )
    print(
        f"  159943 质量：corr {quality.corr:.4f} / max_gap {quality.max_gap:.2%} / "
        f"跟踪误差 {quality.tracking_error:+.2%} / 中位成交额 {quality.median_turnover:,.0f} 元"
    )
    print("  513100 / 512890：无跟踪指数交叉校验（不在 ETF_INDEX），只做 ±10.5% 物理上限检查。")

    print("\n[信号]")
    print(
        f"  159943 MA{MA_PERIOD}（total_close）状态式；T 收盘定信号，T+1 开盘成交。"
        f" 起始执行状态：{'持有 159943' if int(signal.iloc[0]) else '持有 512890'}。"
    )
    flips = int((signal.diff().abs() == 1).sum())
    print(
        f"  窗口 {dates[0].date()} ~ {dates[-1].date()}（{len(dates)} 个交易日）；"
        f"执行信号翻转 {flips} 次；进攻状态 {int((signal == 1).sum())} 天 / 防御状态 {int((signal == 0).sum())} 天。"
    )

    # 预登记的四条对比 + 两条单腿分解。两腿独立记账，不做 70/30 再平衡。
    us_leg = run_buy_hold(US_CODE, US_CASH, dates, aligned, "513100 买入持有（70万）")
    sleeve_a = run_buy_hold(DEFENSIVE_CODE, SLEEVE_CASH, dates, aligned, "袖子A 512890 买入持有")
    sleeve_b = run_switch(DEFENSIVE_CODE, OFFENSIVE_CODE, exec_signal, SLEEVE_CASH, dates, aligned, "袖子B MA44 切换")
    ma44_ref = run_etf_timing(
        frames[OFFENSIVE_CODE],
        period=MA_PERIOD,
        code=OFFENSIVE_CODE,
        start_date=str(dates[0].date()),
        cash=1_000_000.0,
        quality=quality,
    )
    combo_a = combine_results("组合A 70/30 买入持有", [us_leg, sleeve_a], COMBO_CASH)
    combo_b = combine_results("组合B 70/30 + MA44 切换", [us_leg, sleeve_b], COMBO_CASH)

    attach_metrics(combo_a, combo_a.value_df["strategy_value"], "combo_A_70_30")
    attach_metrics(combo_b, combo_a.value_df["strategy_value"], "combo_B_ma44_sleeve")
    attach_metrics(sleeve_a, sleeve_a.value_df["strategy_value"], "sleeve_A_512890")
    attach_metrics(sleeve_b, sleeve_a.value_df["strategy_value"], "sleeve_B_ma44")
    attach_metrics(us_leg, us_leg.value_df["strategy_value"], "513100_buy_hold")

    print("\n[预登记对比]")
    _print_table([combo_a, combo_b, sleeve_a, sleeve_b], "")
    _print_excess("组合B - 组合A", combo_a, combo_b)
    _print_excess("袖子B - 袖子A", sleeve_a, sleeve_b)

    print("\n[单腿分解（仅用于解释，不参与选择）]")
    _print_table([us_leg, sleeve_a, sleeve_b], "")
    price_cagr, price_dd = price_buy_hold_stats(frames[OFFENSIVE_CODE], dates[0], dates[-1])
    one_shot = run_buy_hold(OFFENSIVE_CODE, SLEEVE_CASH, dates, aligned, "159943 一次性买入容量探针")
    first_fill = float(one_shot.value_df["position_value"].iloc[0])
    print(
        f"  参考（价格口径，不含执行）：159943 在 {dates[0].date()}~{dates[-1].date()} 的 hfq 买入持有 "
        f"CAGR {price_cagr:.2%} / 最大回撤 {price_dd:.2%}。"
    )
    print(f"  30 万一次性买入在首日只能成交 {first_fill:.2%}（成交量上限）；它不是可执行策略，" f"只用于说明「进攻腿本身也跑输 512890」。")
    ref = ma44_ref.metrics
    ref_cost = float(ma44_ref.trade_df["commission"].sum() + ma44_ref.trade_df["impact"].sum())
    print(
        f"  参考（现有引擎，100 万）：159943 MA44 2019+ CAGR {ref['strategy_cagr']:.2%} / "
        f"最大回撤 {ref['strategy_max_dd']:.2%} / 暴露 {ref['equity_exposure']:.2%} / "
        f"成本 {ref_cost:,.0f} 元。该参考仍用 run_timing 的 prev_close 口径，只作量级对照。"
    )

    # 仓位暴露 = 持仓市值 / 当日净值；position_value 是相对初始资金的，
    # 直接用它在上涨后会超过 100%，必须再除以 strategy_value。
    weight = sleeve_b.value_df["position_value"] / sleeve_b.value_df["strategy_value"]
    max_weight = float(weight.max())
    if max_weight > 1.0 + 1e-9:
        raise RuntimeError(f"袖子B 出现 {max_weight:.2%} 的仓位暴露，账本可能发生了透支")
    offense_mask = signal == 1
    offense_exposure = float(weight.loc[offense_mask].mean()) if offense_mask.any() else float("nan")
    defense_exposure = float(weight.loc[~offense_mask].mean()) if (~offense_mask).any() else float("nan")
    print("[袖子的执行摩擦]")
    print(
        f"  袖子B：进攻持仓 {sleeve_b.days_offense} 天 / 防御持仓 {sleeve_b.days_defense} 天 / 空仓 {sleeve_b.days_cash} 天；"
        f"执行信号翻转 {flips} 次，实际完成切换 {sleeve_b.switch_count} 次"
        f"（差额来自部分卖出跨日时信号翻回：两次翻转合并为一次换腿）。"
    )
    print(
        f"  进攻状态日平均仓位 {offense_exposure:.2%}（持仓/当日净值）；"
        f"防御状态日平均仓位 {defense_exposure:.2%}；最大仓位 {max_weight:.2%}。"
        f"159943 的容量是进攻腿的主要约束。"
    )
    print(
        f"  成交截断：买入被 volume_cap 截断 {sleeve_b.buy_capped} 次；"
        f"卖出被截断 {sleeve_b.sell_capped} 次；部分卖出后次日续卖 {sleeve_b.partial_sell_days} 天；"
        f"旧腿不可卖/目标腿不可买而推迟 {sleeve_b.sell_blocked_days} 天。"
    )
    print(f"  买入拒绝原因：{sleeve_b.buy_rejections or '无'}")
    print(f"  卖出拒绝原因：{sleeve_b.sell_rejections or '无'}")
    print(
        f"  组合B 总成本（Σ佣金+Σ冲击）{_cost_of(combo_b):,.0f} 元；"
        f"组合A {_cost_of(combo_a):,.0f} 元；增量 {_cost_of(combo_b) - _cost_of(combo_a):+,.0f} 元。"
    )

    print("\n[读法]")
    print("  1. 组合B 的超额基准是组合A（同样的 70/30、同样的买入持有），不是纳指；")
    print("     袖子B 的超额基准是袖子A（30 万 512890 买入持有）。")
    print("  2. 70/30 不做再平衡；两腿各自复利，期末权重已经漂移。")
    print("  3. 159943 日成交额中位数只有约 142 万，30 万袖子也常常买不满；")
    print("     进攻日平均仓位低于 100% 是撮合约束的结果，不是信号没触发。")
    print("  4. 513100 / 512890 没有指数交叉校验；513100 还有 QDII 溢价折价与")
    print("     美股/ A 股交易时段差异，场内价不能等同于纳指总收益。")
    print("  5. 窗口只有 2019-01-18 起约 7.8 年，单一历史路径；本脚本没有样本外，")
    print("     也没有扫描权重/周期/再平衡频率。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
