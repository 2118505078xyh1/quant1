"""ETF 择时回测：真实行情 + 真实成本 + 真实撮合。

与 :mod:`quant1.strategy.runner` 的分工
--------------------------------------
``run_backtest`` 面向**股票**：从 ``stocks_data_all`` 取数、用
``SMACross`` 等事件式策略、用股票的费率档。
本模块面向**ETF**：从新浪抓实时行情（折算/分红已校正）、用状态式均线
信号、用 ETF 费率档（含滑点与市场冲击）、并带**成交量上限**的撮合约束。

为什么不能直接复用 ``run_backtest``
----------------------------------
1. **数据源不同**：ETF 的 ``hfq_*`` 在库里全为 NULL（新浪不给 ETF 复权价），
   走 ``load_stock`` 会拿到空的价格。
2. **策略语义不同**：经典策略输出事件，ETF 择时是状态（见
   :mod:`quant1.strategy.etf_timing`）。
3. **成本与规则不同**：ETF 免印花税、有 T+0、涨跌停 ±10%、需要成交量上限。

执行链路（与研究阶段**逐位一致**）
----------------------------------
::

    信号：total_close > MA_n(total_close)   （T 日收盘）
    执行：T+1 开盘成交                        （lag=1）
    收益：开→开复利，pos_T 覆盖 open_T → open_{T+1}
    成本：佣金 + 滑点 + 价差 + 冲击（二次）

**为什么用 ``lag=1`` 而不是 ``lag=0``**：本模块的信号建在**当根收盘**
（``total_close``）上，而执行在**下一根开盘**。用 ``lag=0`` 就是「用收盘价
算信号、同一天开盘成交」= 未来函数。经典策略用 ``lag=0`` 是因为它的指标
建在 ``pre_close``（昨收）上 —— 两者不能混。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from quant1.backtest.timing import TimingResult, run_timing
from quant1.core.types import CostProfile, ExchangeRule
from quant1.strategy.etf_timing import DEFAULT_CODE, DEFAULT_PERIOD, build_signal_frame

logger = logging.getLogger(__name__)

#: 撮合用的价格列（后复权 / 总收益口径）。
PRICE_COLUMNS = ("hfq_open", "hfq_close")


@dataclass
class EtfBacktestResult:
    """一次 ETF 择时回测的全部产出。

    Attributes:
        timing: 引擎原始结果（逐日净值 + 成交明细）。
        value_df: 净值表（index=date，列 ``strategy_value``/``hold_value``）。
        trade_df: 成交明细（含 ``pnl``）。
        metrics: 绩效指标字典。
        quality: 数据质量报告（corr / 跟踪误差 / 公司行为次数）。
        code: ETF 代码。
        period: 均线周期。
        start_date / end_date: 回测区间。
        cost: 成本假设（写进报告，避免事后分不清）。
        rule: 交易规则（写进报告）。
    """

    timing: TimingResult
    value_df: pd.DataFrame
    trade_df: pd.DataFrame
    metrics: dict[str, Any]
    quality: Any
    code: str
    period: int
    start_date: str
    end_date: str
    cost: dict[str, Any] = field(default_factory=dict)
    rule: dict[str, Any] = field(default_factory=dict)


def _buy_hold_values(quotes: pd.DataFrame) -> np.ndarray:
    """同期买入持有的归一化净值（开→开，含分红）。

    Args:
        quotes: 含 ``hfq_open`` 的行情表。

    Returns:
        np.ndarray: 归一到 1.0 起点的净值序列。
    """
    op = quotes["hfq_open"].to_numpy(dtype=float)
    div = quotes["div"].to_numpy(dtype=float) if "div" in quotes.columns else np.zeros(len(quotes))
    nxt_op = np.concatenate([op[1:], [np.nan]])
    nxt_div = np.concatenate([div[1:], [np.nan]])
    ret = (nxt_op + nxt_div) / op - 1.0
    nav = np.cumprod(1 + np.nan_to_num(ret, nan=0.0))
    return nav / nav[0]


def run_etf_timing(
    quotes: pd.DataFrame,
    period: int = DEFAULT_PERIOD,
    *,
    code: str = DEFAULT_CODE,
    start_date: str | None = None,
    end_date: str | None = None,
    cash: float = 1_000_000.0,
    cost: CostProfile | None = None,
    rule: ExchangeRule | None = None,
    quality: Any = None,
    lag: int = 1,
) -> EtfBacktestResult:
    """跑一次 ETF 单标的择时回测。

    Args:
        quotes: :func:`quant1.data.etf_quote.load_etf_quote` 的输出。
        period: 均线周期。
        code: ETF 代码（写进报告）。
        start_date / end_date: 回测区间；``None`` 用全部数据。
        cash: 初始资金。
        cost: 成本档；``None`` 用 :func:`quant1.config.etf_cost_profile`。
        rule: 交易规则；``None`` 用 :func:`quant1.config.etf_exchange_rule`。
        quality: 数据质量报告（透传给结果）。
        lag: 信号延后几根 bar 成交。**默认 1**（信号建在当根收盘，
            成交在下一根开盘）。

    Returns:
        EtfBacktestResult: 回测产出。

    Raises:
        ValueError: 行情表缺必要列，或区间内无有效行情。

    Note:
        **预热段不占回测区间。** 均线需要 ``period`` 根 bar 预热，
        所以行情从 ``start_date - period*1.6`` 个自然日之前开始读，
        但**净值曲线只统计 ``[start_date, end_date]``**。
    """
    from quant1.config import etf_cost_profile, etf_exchange_rule
    from quant1.metrics.performance import assemble_metrics
    from quant1.strategy.runner import timing_to_frames

    cost = cost if cost is not None else etf_cost_profile()
    rule = rule if rule is not None else etf_exchange_rule()

    work = quotes.reset_index() if quotes.index.name == "date" else quotes.copy()
    work["date"] = pd.to_datetime(work["date"])
    work = work.sort_values("date").reset_index(drop=True)
    missing = [c for c in (*PRICE_COLUMNS, "total_close", "volume") if c not in work.columns]
    if missing:
        raise ValueError(f"行情表缺列 {missing}")

    lo = pd.Timestamp(start_date) if start_date else work["date"].iloc[0]
    hi = pd.Timestamp(end_date) if end_date else work["date"].iloc[-1]

    signal = build_signal_frame(work, period)
    # 信号与行情对齐（同一 date 轴）
    merged = work.merge(signal[["date", "signal"]], on="date", how="left")
    merged["signal"] = merged["signal"].fillna(0).astype(int)
    merged = merged[(merged["date"] >= lo) & (merged["date"] <= hi)].reset_index(drop=True)
    if merged.empty:
        raise ValueError(f"{code} 在 {lo}~{hi} 无有效行情")

    timing = run_timing(
        # **必须丢掉 ``signal`` 列**：引擎内部会把信号表 merge 回行情表，
        # 行情表自带 signal 列会产生 ``signal_x``/``signal_y``，
        # 引擎取 ``quotes["signal"]`` 直接 KeyError（见
        # :mod:`quant1.strategy.runner` 的同款注释）。
        merged[["date", *PRICE_COLUMNS, "volume"]],
        merged[["date", "signal"]],
        cash=cash,
        cost=cost,
        rule=rule,
        adjusted=True,  # 行情表已给 hfq_* 列（总收益口径）
        cash_usage=1.0,
        lag=lag,
    )

    value_df, trade_df = timing_to_frames(timing)
    value_df = value_df.loc[(value_df.index >= lo) & (value_df.index <= hi)]
    bench = _buy_hold_values(merged)
    metrics = assemble_metrics(value_df, trade_df, bench, cash, f"ETF_MA({period})@{code}")

    return EtfBacktestResult(
        timing=timing,
        value_df=value_df,
        trade_df=trade_df,
        metrics=metrics,
        quality=quality,
        code=code,
        period=int(period),
        start_date=str(lo.date()),
        end_date=str(hi.date()),
        cost={
            "name": cost.name,
            "buy": cost.buy,
            "sell": cost.sell,
            "min_commission": cost.min_commission,
            "slippage": cost.slippage,
            "impact_coeff": cost.impact_coeff,
        },
        rule={
            "lot_size": rule.lot_size,
            "limit_pct": rule.limit_pct,
            "volume_limit_pct": rule.volume_limit_pct,
            "t_plus_one": rule.t_plus_one,
        },
    )


__all__ = [
    "PRICE_COLUMNS",
    "EtfBacktestResult",
    "run_etf_timing",
]
