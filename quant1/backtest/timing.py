"""单标的择时回测引擎（对应旧 ``Cerebro``）。

与 :class:`quant1.engine.walk_forward.WalkForwardEngine` 的分工
--------------------------------------------------------------
* ``WalkForwardEngine`` —— **多标的选股调仓**：每期选 top-N 持股，重平衡。
* ``TimingEngine``（本模块）—— **单标的择时**：一个标的 + 一个信号序列，
  全仓进 / 全仓出。

两者都需要「撮合 + 费用 + 手数」，所以共用 :mod:`quant1.engine.exchange`。

为什么还要保留单标的引擎
------------------------
旧项目的 5 个经典策略（SMA/DMA/BOLL/DONCHIAN/MACD）都是**单标的择时**，
用选股引擎表达是扭曲的（top-1 且频繁换手）。而且单标的引擎是**验证指标
信号本身**的最小单元 —— 换个标的就能看信号是否稳健。

设计要点（全部来自旧项目踩过的坑）
----------------------------------
1. **信号必须 ``lag=1`` 执行。** 用当天收盘价算的信号不能当天成交 ——
   那是最典型的未来函数。实测旧项目某策略不加 lag 是 28.52%/1.493，
   加 lag 后变 10.86%/0.549。
2. **价格口径由 :mod:`quant1.backtest.price_basis` 统一决定。** 引擎与基准
   必须同口径，否则超额收益跨价格体系相减（旧项目实测差 60+ 个百分点）。
3. **买入用 ``open``、卖出用 ``open``** —— 与信号同步（信号在 T 日收盘后
   产生，T+1 开盘执行）。
4. **买不起 1 手时明确记录，不静默跳过。**
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from quant1.backtest.price_basis import DEFAULT_ADJUSTED, describe_basis, round_price_columns, select_price_columns
from quant1.core.types import CostProfile, ExchangeRule
from quant1.engine.exchange import Exchange

logger = logging.getLogger(__name__)

#: 默认初始资金。
DEFAULT_CASH = 100_000.0
#: 现金使用比例（留一点余量给费用与滑点）。
DEFAULT_CASH_USAGE = 0.98


@dataclass
class TimingTrade:
    """一笔成交。

    Attributes:
        date: 成交日。
        side: ``buy`` / ``sell``。
        price: 成交价（已含滑点）。
        shares: 股数（整手）。
        commission: 佣金。
        cash_after: 成交后现金。
        impact: 冲击成本（元，仅归因；已含在成交价里）。
        day_turnover: 标的当日成交额（元）。**仅供容量研究**
            （:mod:`quant1.metrics.capacity`），不参与撮合。
    """

    date: pd.Timestamp
    side: str
    price: float
    shares: int
    commission: float
    cash_after: float
    impact: float = 0.0
    day_turnover: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """转 dict。"""
        return {
            "date": self.date,
            "side": self.side,
            "price": self.price,
            "shares": self.shares,
            "commission": self.commission,
            "cash_after": self.cash_after,
            "impact": self.impact,
        }


@dataclass
class TimingResult:
    """单标的择时回测结果。

    Attributes:
        daily: 逐日表（``date``/``nav``/``position``/``close``）。
        trades: 成交列表。
        initial_cash: 初始资金。
        n_bars: bar 数。
        skipped_buys: 因买不起 1 手而跳过的次数。
        price_basis: 价格口径描述（写进报告，避免事后分不清）。
    """

    daily: pd.DataFrame
    trades: list[TimingTrade] = field(default_factory=list)
    initial_cash: float = DEFAULT_CASH
    n_bars: int = 0
    skipped_buys: int = 0
    price_basis: str = ""

    @property
    def nav(self) -> pd.Series:
        """净值序列（index=date）。"""
        if self.daily.empty:
            return pd.Series(dtype=float)
        return self.daily.set_index("date")["nav"]

    @property
    def total_return(self) -> float:
        """总收益率。"""
        nav = self.nav
        return float(nav.iloc[-1] / nav.iloc[0] - 1) if len(nav) else 0.0

    @property
    def n_trades(self) -> int:
        """成交笔数。"""
        return len(self.trades)

    def trades_frame(self) -> pd.DataFrame:
        """成交明细表。"""
        if not self.trades:
            return pd.DataFrame(columns=["date", "side", "price", "shares", "commission", "cash_after", "impact"])
        return pd.DataFrame([t.to_dict() for t in self.trades])

    def to_dict(self) -> dict[str, Any]:
        """转 dict。"""
        return {
            "n_bars": self.n_bars,
            "n_trades": self.n_trades,
            "total_return": self.total_return,
            "skipped_buys": self.skipped_buys,
            "price_basis": self.price_basis,
        }


def _prepare_signals(frame: pd.DataFrame, signal_col: str = "signal") -> pd.DataFrame:
    """校验并标准化信号表。

    Args:
        frame: 含 ``date`` 与信号列的表。
        signal_col: 信号列名。

    Returns:
        pd.DataFrame: ``date`` / ``signal`` 两列，按日期升序，信号为 ``0/1``。

    Raises:
        ValueError: 缺列或信号值非法。

    Note:
        信号语义：``1`` = 持有，``0`` = 空仓。**任何其它值都报错** ——
        把 ``-1``（做空）静默当 0 会让「不能做空」的约束形同虚设。
    """
    missing = [c for c in ("date", signal_col) if c not in frame.columns]
    if missing:
        raise ValueError(f"信号表缺列 {missing}")
    out = frame[["date", signal_col]].copy()
    out["date"] = pd.to_datetime(out["date"])
    out = out.sort_values("date").reset_index(drop=True)
    values = set(out[signal_col].dropna().unique())
    bad = values - {0, 1}
    if bad:
        raise ValueError(f"信号只能取 0 或 1（不能做空），收到 {sorted(bad)}")
    out["signal"] = out[signal_col].fillna(0).astype(int)
    return out[["date", "signal"]]


def run_timing(
    frame: pd.DataFrame,
    signal: pd.DataFrame,
    cash: float = DEFAULT_CASH,
    cost: CostProfile | None = None,
    rule: ExchangeRule | None = None,
    adjusted: bool = DEFAULT_ADJUSTED,
    cash_usage: float = DEFAULT_CASH_USAGE,
    signal_col: str = "signal",
    lag: int = 1,
) -> TimingResult:
    """执行单标的择时回测。

    Args:
        frame: 行情表（含 ``date`` 与价格列）。
        signal: 信号表（含 ``date`` 与 ``signal``），或已含在 ``frame`` 里。
        cash: 初始资金。
        cost: 费用配置；``None`` 用默认（万一免五）。
        rule: 交易所规则；``None`` 用默认（A 股主板）。
        adjusted: 是否用后复权价。
        cash_usage: 现金使用比例。
        signal_col: 信号列名。
        lag: 信号延后几根 bar 成交。**默认 1**（T 日收盘产生信号，
            T+1 开盘成交）。

    Returns:
        TimingResult: 结果。

    Raises:
        ValueError: 输入缺列、区间为空。

    Note:
        **信号在 T 日产生，T+1 开盘执行（``lag=1``）**。这是正确性要求，
        不是可选参数 —— 用当天收盘价算的信号当天成交就是未来函数。

        旧项目实测某「回撤>15% 清仓」规则：不加 lag 是 28.52%/1.493，
        加 lag 后 **10.86%/0.549**，回撤从 14.9% 变成 50.0%。

        **但 ``lag=0`` 在一种情况下是正确的**：信号本身已经建在「当根之前」
        的数据上。:mod:`quant1.strategy.classic` 的所有策略都用
        ``pre_close = close.shift(1)`` 算指标并输出信号 —— 那根 bar 的
        开盘价发生在它之前，所以「当根开盘成交」恰好是 T+1 语义。
        此时再 ``lag=1`` 就变成了 **lag=2**：实测 601898 / DMA 2-23 /
        2020-2024 每笔成交都晚一天，年化从 2.68% 变 4.23%（不是更好，
        是**不同的策略**）、最大回撤从 -36.99% 变 -33.27%。

        所以 ``lag`` 必须由调用方按信号的构造方式声明，不能有全局默认。
    """
    if frame is None or frame.empty:
        raise ValueError("行情表为空")
    if "date" not in frame.columns:
        raise ValueError("行情表缺 date 列")

    quotes = frame.copy()
    quotes["date"] = pd.to_datetime(quotes["date"])
    quotes = quotes.sort_values("date").reset_index(drop=True)
    price_cols = select_price_columns(quotes, adjusted=adjusted)
    open_col, close_col = price_cols
    # 消除 float32 存储误差 —— 详见 price_basis.PRICE_ROUND_NDIGITS。
    # 少了这步，601898/2020-2024 的净值与旧项目差 3.72e-07。
    round_price_columns(quotes, price_cols)

    sig = _prepare_signals(signal if signal is not None else quotes, signal_col=signal_col)
    # **lag=1**：把信号按日期对齐到行情，然后下移一格。
    quotes = quotes.merge(sig, on="date", how="left")
    quotes["signal"] = quotes["signal"].fillna(0).astype(int)
    if lag < 0:
        raise ValueError(f"lag 不能为负，收到 {lag}")
    if lag == 0:
        quotes["exec_signal"] = quotes["signal"]
    else:
        quotes["exec_signal"] = quotes["signal"].shift(lag).fillna(0).astype(int)
    quotes = quotes.dropna(subset=[open_col, close_col]).reset_index(drop=True)
    if quotes.empty:
        raise ValueError("有效价格行为 0，无法回测")

    cost = cost or CostProfile(name="default", buy=0.0001, sell=0.0011)
    rule = rule or ExchangeRule()
    exchange = Exchange(rule=rule, cost=cost)

    current_cash = float(cash)
    shares = 0
    trades: list[TimingTrade] = []
    navs: list[float] = []
    positions: list[int] = []
    skipped = 0

    for row in quotes.itertuples(index=False):
        price_open = float(getattr(row, open_col))
        price_close = float(getattr(row, close_col))
        volume = float(getattr(row, "volume", np.inf)) if hasattr(row, "volume") else np.inf
        want = int(row.exec_signal)

        if want == 1 and shares == 0:
            budget = current_cash * cash_usage
            filled, result = exchange.buy(
                intent={"*": budget},
                prices={"*": price_open},
                prev_closes={"*": price_close},
                volumes={"*": volume},
                cash=current_cash,
                # **单标的择时不能用余钱回填**：否则 cash_usage 被完全抵消
                # （实测 0.5 仓位仍买到 98%）。择时的仓位本身就是信号的一部分。
                allow_refill=False,
                absolute_budget=True,
                # **``reserve_ratio=0``**：预算已经乘过 ``cash_usage``，
                # 这里再留白 2% 就是 0.98 × 0.98 = 96%，每笔都少买 2%。
                reserve_ratio=0.0,
            )
            if not filled:
                skipped += 1
                if skipped == 1:
                    reason = next(iter(result.rejected.values()), None) if result.rejected else "买不起一手"
                    logger.warning("%s 买入失败（现金 %.2f，价格 %.3f）：%s", row.date, current_cash, price_open, reason)
            else:
                for t in filled:
                    current_cash -= t.shares * t.price + t.commission
                    shares += t.shares
                    trades.append(TimingTrade(row.date, "buy", t.price, t.shares, t.commission, current_cash, t.impact, t.day_turnover))

        elif want == 0 and shares > 0:
            filled, reject_map = exchange.sell(
                holdings={"*": shares},
                prices={"*": price_open},
                prev_closes={"*": price_close},
                volumes={"*": volume},
            )
            if not filled:
                logger.debug("%s 卖出失败：%s", row.date, reject_map)
            else:
                for t in filled:
                    current_cash += t.shares * t.price - t.commission
                    shares -= t.shares
                    trades.append(TimingTrade(row.date, "sell", t.price, t.shares, t.commission, current_cash, t.impact, t.day_turnover))

        navs.append(current_cash + shares * price_close)
        positions.append(shares)

    daily = pd.DataFrame(
        {
            "date": quotes["date"],
            "nav": navs,
            "position": positions,
            "close": quotes[close_col].astype(float),
        }
    )
    return TimingResult(
        daily=daily,
        trades=trades,
        initial_cash=cash,
        n_bars=len(daily),
        skipped_buys=skipped,
        price_basis=describe_basis(adjusted),
    )


def run_engine(
    frame: pd.DataFrame,
    signal: pd.DataFrame,
    cash: float = DEFAULT_CASH,
    cost: CostProfile | None = None,
    adjusted: bool = DEFAULT_ADJUSTED,
    **kwargs: Any,
) -> TimingResult:
    """兼容旧项目 ``run_engine`` 签名的入口。

    Args:
        frame: 行情表。
        signal: 信号表。
        cash: 初始资金。
        cost: 费用配置。
        adjusted: 价格口径。
        **kwargs: 透传给 :func:`run_timing`。

    Returns:
        TimingResult: 结果。

    Note:
        旧项目 ``run_engine`` 优先走 numba，失败回退纯 Python。**新项目不做
        numba 加速** —— 单标的择时的循环只有几千次迭代，纯 Python 就够
        （实测 3000 bar 约 8ms）。旧项目的 numba 分支反而带来过一个坑：
        它硬编码 ``open``/``close``（不复权）而参考引擎走复权，导致
        「本机跑」与「CI 跑」结论不同 —— 实测 601898 / DMA 2-23 /
        2015-2025 凭空产生 **-113.95pp** 的假负超额。

        少一条并行实现路径 = 少一处口径分叉。
    """
    return run_timing(frame, signal, cash=cash, cost=cost, adjusted=adjusted, **kwargs)


__all__ = [
    "DEFAULT_CASH",
    "DEFAULT_CASH_USAGE",
    "TimingResult",
    "TimingTrade",
    "run_engine",
    "run_timing",
]
