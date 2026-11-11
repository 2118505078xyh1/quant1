"""单标回测的执行编排（把「策略类 -> 引擎 -> 绩效」串起来）。

从旧项目 ``strategy/runner.py``（405 行）、``strategy/batch_common.py``
（150 行）、``strategy/grid_search.py``（290 行）迁移并重新分层：

* :mod:`quant1.backtest.timing` 负责撮合（``run_timing``）；
* :mod:`quant1.metrics.performance` 负责指标（``assemble_metrics``）；
* **本模块只负责编排**：取数 → 信号 → 撮合 → 基准 → 指标 → 归因 → 落盘。

三条实测教训
------------
1. **基准必须用与撮合引擎同一套价格列。** 旧实现基准写死 ``hfq_open``/
   ``hfq_close``，而引擎用 ``open``/``close``，超额收益在两个价格体系上
   相减 —— 实测同一只股票同期买入持有差 **60pp 以上**。
2. **读库必须经过 :func:`warmup_start_date`。** 直接按 ``start_date`` 截断会
   丢掉均线预热所需的前置行情，使首批信号与全历史读库的结果不一致。
3. **``ProcessPoolExecutor`` 在 Windows(spawn) 下子进程是全新解释器**，
   必须显式 ``setup_logging_for_process``，否则子进程的 ``logging.info``
   完全不输出 —— 表现成「批量回测跑完但一个字都没打」。
"""

from __future__ import annotations

import itertools
import logging
import time
import traceback
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from quant1.backtest.price_basis import select_price_columns
from quant1.backtest.timing import TimingResult, run_timing
from quant1.strategy.classic import STRATEGIES

logger = logging.getLogger(__name__)

__all__ = [
    "BENCH_NONE",
    "BacktestResult",
    "DEFAULT_BENCH",
    "DEFAULT_END_DATE",
    "DEFAULT_START_DATE",
    "GridPoint",
    "GridSearchResult",
    "MAX_WORKERS",
    "REGISTRY",
    "WARMUP_DAYS",
    "available_strategies",
    "events_to_position",
    "build_param_grid",
    "format_grid_row",
    "list_bench_names",
    "register_strategy",
    "resolve_bench_values",
    "run_backtest",
    "run_grid_search",
    "run_sma_period_grid",
    "save_outputs",
    "setup_logging_for_process",
    "strategy_id",
    "timing_to_frames",
    "warmup_start_date",
]

#: 默认回测起止。
DEFAULT_START_DATE = "2015-01-01"
DEFAULT_END_DATE = "2030-01-01"

#: 指标预热的自然日窗口（约 2.5 年，够 900 个交易日）。
WARMUP_DAYS = 900

#: 批量回测的进程数上限。
MAX_WORKERS = 20

#: 日志格式。
LOG_FORMAT = "%(asctime)s - %(processName)s - %(levelname)s - %(message)s"

#: 基准目录名（相对仓库根）。
BENCH_DIR_NAME = "bench"
BENCH_FILE_SUFFIX = ".parquet"
DEFAULT_BENCH = "hs300"
BENCH_NONE = "none"

#: 策略展示名 -> (类, 参数名列表)。
#:
#: **展示名保持中文**：旧项目的 UI 与历史报告都用这套名字，改英文需要一次
#: 全局替换，且历史 csv 里的「策略」列会对不上。
REGISTRY: dict[str, tuple[type, list[str]]] = {
    "单均线策略": (STRATEGIES["sma"], ["period"]),
    "双均线策略": (STRATEGIES["dma"], ["short_period", "long_period"]),
    "唐奇安通道策略": (STRATEGIES["donchian"], ["period"]),
    "布林带策略": (STRATEGIES["boll"], ["period", "mult"]),
    "MACD策略": (STRATEGIES["macd"], ["fast", "slow", "signal"]),
}

#: 「不检查涨跌停」的交易所规则。
#:
#: 单标的择时的历史行为：不检查涨跌停。启用检查会让涨停日的买入被拒，
#: 与旧结果分叉。要做真实可成交模拟时用默认的 :class:`ExchangeRule`。
_NO_LIMIT_RULE: Any = None


def _no_limit_rule() -> Any:
    """构造「不检查涨跌停」的交易所规则。

    Returns:
        ExchangeRule: ``limit_pct=None``。
    """
    from quant1.core.types import ExchangeRule

    return ExchangeRule(limit_pct=None)


#: 策略 ID 前缀映射。
ID_PREFIX = {
    "单均线策略": "SMA",
    "双均线策略": "DMA",
    "唐奇安通道策略": "DON",
    "布林带策略": "BOLL",
    "MACD策略": "MACD",
}


def register_strategy(name: str, strategy_class: type, param_names: Sequence[str]) -> None:
    """注册一个策略（供外部扩展）。

    Args:
        name: 展示名。
        strategy_class: 策略类，须实现 ``__init__(frame, params)`` +
            ``generate_signal()``。
        param_names: 参数名列表（UI 用来画参数输入框）。
    """
    REGISTRY[str(name)] = (strategy_class, list(param_names))


def available_strategies() -> dict[str, tuple[type, list[str]]]:
    """返回注册表副本。

    Returns:
        dict: 展示名 -> (类, 参数名列表)。
    """
    return dict(REGISTRY)


def warmup_start_date(start_date: str, days: int = WARMUP_DAYS) -> str:
    """返回读库时应该取的最早日期（回测起点减指标预热窗口）。

    Args:
        start_date: 回测起始日 ``YYYY-MM-DD``。
        days: 前置自然日数。

    Returns:
        str: ``YYYY-MM-DD`` 形式的最早读库日期。

    Note:
        **所有按日期下推的读库都必须经过本函数。** 直接按 ``start_date``
        截断会丢掉均线预热所需的前置行情，使首批信号与全历史读库的结果
        不一致 —— 而差异只出现在最前面几十根 bar 上，很难被发现。
    """
    return (pd.Timestamp(start_date) - pd.Timedelta(days=int(days))).strftime("%Y-%m-%d")


def setup_logging_for_process(level: int = logging.INFO) -> None:
    """配置当前进程的日志（作为 ``ProcessPoolExecutor`` 的 ``initializer``）。

    Args:
        level: 日志级别。

    Note:
        ``ProcessPoolExecutor`` 在 POSIX 上默认 fork，子进程会继承父进程的
        logging 配置；但 **Windows(spawn) 下子进程是全新解释器，必须显式
        配置**，否则子进程里的 ``logging.info`` 完全不输出。
    """
    logging.basicConfig(level=level, format=LOG_FORMAT)


def _repo_root() -> Path:
    """仓库根目录（相对本文件的 ``quant1/strategy/``）。"""
    return Path(__file__).resolve().parents[2]


def list_bench_names() -> list[str]:
    """列出 ``bench/`` 下可用的基准名（不含扩展名）。

    Returns:
        list[str]: 排序后的基准名；目录不存在时返回空列表。
    """
    bench_dir = _repo_root() / BENCH_DIR_NAME
    if not bench_dir.is_dir():
        return []
    return sorted(p.stem for p in bench_dir.glob(f"*{BENCH_FILE_SUFFIX}"))


@lru_cache(maxsize=16)
def _load_bench_file(bench_path_str: str) -> pd.DataFrame:
    """读取并缓存一份基准行情（按 ``date`` 升序，索引为 ``date``）。

    Args:
        bench_path_str: 基准行情文件绝对路径（parquet）。

    Returns:
        pd.DataFrame: 含 ``开盘``/``收盘`` 两列，索引为 ``date``。

    Note:
        解析实测 **1.58ms/次**；批量回测 1800 只股票时原先每只都重新解析，
        纯废掉约 2.8 秒。缓存键是**绝对路径**，同一份文件只读一次。

        只读 ``["日期","开盘","收盘"]`` 三列 —— 基准 parquet 可能带几十列，
        全读再丢是纯浪费。
    """
    frame = pd.read_parquet(bench_path_str, columns=["日期", "开盘", "收盘"])
    frame["date"] = pd.to_datetime(frame["日期"])
    return frame.set_index("date").sort_index()


def resolve_bench_values(
    bench: str | None,
    frame: pd.DataFrame,
    start_date: str,
    end_date: str,
    dates: pd.DatetimeIndex,
    adjusted: bool = True,
) -> pd.Series | None:
    """构造与 ``dates`` 对齐的基准净值序列。

    Args:
        bench: 基准名；``None``/``"none"`` 表示用股票自身买入持有。
        frame: 已生成信号的行情表（第 2 种来源才用到）。
        start_date: 回测起始日期。
        end_date: 回测结束日期。
        dates: 回测净值日期序列。
        adjusted: ``True`` 用复权价。**默认 ``True``**，与
            :mod:`quant1.backtest.price_basis` 的默认一致。

    Returns:
        ``pd.Series | None``: index 为 ``dates`` 的归一化基准净值；
        区间内无数据时返回 ``None``。

    Raises:
        FileNotFoundError: ``bench`` 指定的基准文件不存在。

    Note:
        **``adjusted`` 必须与撮合引擎一致。** 混用会让超额收益在两个价格
        体系上相减 —— 实测同一只股票同期买入持有差 60pp 以上。

        基准用**开盘价**归一到首日 1.0，与策略净值口径一致（策略也在开盘
        成交）。用收盘价归一会让基准在第一天就「领先」一个日内涨幅。
    """
    if not bench or str(bench).lower() == BENCH_NONE:
        window = frame.loc[(frame["date"] >= start_date) & (frame["date"] <= end_date)]
        if window.empty:
            return None
        open_col, close_col = select_price_columns(window, adjusted)
        base = float(window[open_col].iloc[0])
        if base <= 0:
            logger.warning("基准首日开盘价 %.6f ≤ 0，跳过", base)
            return None
        series = pd.Series(
            window[close_col].to_numpy(dtype=float) / base,
            index=pd.DatetimeIndex(window["date"]),
            name="bench_value",
        )
    else:
        bench_path = _repo_root() / BENCH_DIR_NAME / f"{bench}{BENCH_FILE_SUFFIX}"
        if not bench_path.is_file():
            raise FileNotFoundError(f"基准文件不存在: {bench_path}（可选: {list_bench_names()}）")
        bench_df = _load_bench_file(str(bench_path))
        bench_df = bench_df.loc[(bench_df.index >= start_date) & (bench_df.index <= end_date)]
        if bench_df.empty:
            return None
        base = float(bench_df["开盘"].iloc[0])
        if base <= 0:
            logger.warning("基准 %r 首日开盘价 %.6f ≤ 0，跳过", bench, base)
            return None
        series = pd.Series(bench_df["收盘"].to_numpy(dtype=float) / base, index=bench_df.index, name="bench_value")

    # 对齐到回测净值日期：基准当日无数据时向前填充，起始缺失则向后填充
    return series.reindex(pd.DatetimeIndex(dates), method="ffill").bfill()


def strategy_id(strategy_name: str, params: Mapping[str, Any], code: str) -> str:
    """拼出策略标识串，用于报告标题与输出文件名。

    Args:
        strategy_name: 策略展示名。
        params: 策略参数。
        code: 股票代码。

    Returns:
        str: 形如 ``"DMA(params=(2,23))@601898"``。

    Note:
        **参数必须全部进文件名。** 旧实现布林带只写 ``period`` 不写 ``mult``、
        MACD 只写 ``fast``/``slow`` 不写 ``signal``，结果「同周期不同倍数」
        的两次回测落到同一个文件名上，**后一次直接覆盖前一次的
        csv/html/png** —— 数据静默丢失。
    """
    prefix = ID_PREFIX.get(strategy_name, strategy_name)
    if "short_period" in params and "long_period" in params:
        param_str = f"({params['short_period']},{params['long_period']})"
    elif "period" in params and "mult" in params:
        param_str = f"({params['period']},{params['mult']})"
    elif "fast" in params and "slow" in params:
        param_str = f"({params['fast']},{params['slow']},{params.get('signal', '-')})"
    elif "period" in params:
        param_str = f"({params['period']})"
    elif params:
        param_str = "(" + ",".join(str(v) for v in params.values()) + ")"
    else:
        param_str = "()"
    return f"{prefix}(params={param_str})@{code}"


# 旧名保留。
_build_strategy_id = strategy_id


def events_to_position(signal_df: pd.DataFrame) -> pd.DataFrame:
    """把策略的「穿越事件」（``buy``/``sell`` 布尔列）转成「持仓状态」（``signal`` 0/1）。

    Args:
        signal_df: 策略输出，含 ``date``/``buy``/``sell``。

    Returns:
        pd.DataFrame: 原表加一列 ``signal``（1=持仓，0=空仓）。

    Raises:
        ValueError: 缺 ``buy``/``sell`` 列。

    Note:
        **事件 -> 状态的转换必须在这里做一次，不能各策略各写一遍。**
        策略层刻意输出事件（见 :mod:`quant1.strategy.classic` 的 docstring），
        把事件累积成状态是**引擎**的职责 —— 这样「同一根 bar 既有买又有卖」
        这类矛盾只在唯一一处被处理。

        累积规则：**状态先加减再钳到 {0, 1}**，逐步推进::

            state = clamp(state + buy - sell, 0, 1)

        三条分支都要想清楚：

        1. **不能直接 ``buy.cumsum() - sell.cumsum() > 0``。** 策略在区间内
           可能先出现一次孤立的 sell（首根 bar 就在均线下方，事件版只报
           下穿），累积差值从 -1 起步；此后 55 次买入才把它推回正数，
           表现成前几百根 bar 完全不建仓 —— 实测 2020-2024 段成交量 0 笔。
        2. **不能用 ``ffill``。** 同一根 bar 既有 buy 又有 sell（贴轨边界
           抖动）时，``ffill`` 或「后写覆盖先写」会静默选一个方向。
        3. **钳制保证重复买点不叠加。** 事件版理论上不会连出两个 buy，
           但外部传入的信号可能；连加会让 state 变成 2，后续一次 sell
           只减到 1，从此永远持仓。
    """
    missing = [c for c in ("buy", "sell") if c not in signal_df.columns]
    if missing:
        raise ValueError(f"策略信号缺列 {missing}；实际列：{list(signal_df.columns)}")
    out = signal_df.copy()
    buys = out["buy"].fillna(False).to_numpy(dtype=bool).astype(int)
    sells = out["sell"].fillna(False).to_numpy(dtype=bool).astype(int)
    state = 0
    states = np.empty(len(out), dtype=int)
    for i in range(len(out)):
        state = min(max(state + int(buys[i]) - int(sells[i]), 0), 1)
        states[i] = state
    out["signal"] = states
    return out


def timing_to_frames(result: TimingResult) -> tuple[pd.DataFrame, pd.DataFrame]:
    """把 :class:`TimingResult` 转成旧接口的 ``(value_df, trade_df)``。

    Args:
        result: :func:`quant1.backtest.timing.run_timing` 的产出。

    Returns:
        tuple: ``(value_df, trade_df)``。

        * ``value_df``: index 为 ``date``，含 ``strategy_value``（净值 / 初始
          资金，**基准点 1.0**）、``hold_value``（同期买入持有 / 初始资金，
          **仅展示**）与 ``position_value``（**真实持仓市值 / 初始资金**，
          供仓位暴露计算）。
        * ``trade_df``: 列 ``date``/``action``/``size``/``price``/``commission``/
          ``impact``/``pnl``/``day_turnover``。``impact`` 是冲击成本归因
          （已含在成交价里）；``day_turnover`` 是标的当日成交额，**仅供
          容量研究**（:mod:`quant1.metrics.capacity`），不参与撮合。

    Note:
        ``strategy_value`` 除以**初始资金**而不是首日净值。首日若已建仓且
        收盘上涨，``daily["nav"].iloc[0]`` 会是 ``1.09 × cash`` 这种值；
        用它作基准会凭空丢掉首日收益 —— 实测 601898 因此差 8.9 个百分点
        （同 :mod:`quant1.metrics.attribution` 的基准点选择）。

        ``pnl`` 只在卖出时给值（买入行 NaN）。买入记 pnl 会把成本当成收益，
        污染 ``win_ratio`` / ``pl_ratio``。

        ``hold_value`` 用复权收盘价 / 首日收盘价 —— **仅用于展示**。
        它按收盘价对齐，与策略的开盘成交口径差一个日内涨幅，
        因此不参与任何超额收益计算。

        **``position_value`` 是仓位暴露的唯一合法数据源。**
        ``hold_value`` 是「买入持有基准净值」：对跑输基准的策略，
        ``hold_value / strategy_value`` 可以远大于 1（实测 159943 深证成指
        ETF / MA44 / 2016+ 按旧口径算出 **243.84% 仓位暴露**，而该策略
        是满仓/空仓二态）。仓位暴露必须用真实持仓市值算。
    """
    if result.daily.empty:
        return pd.DataFrame(columns=["strategy_value", "hold_value", "position_value"]), pd.DataFrame(columns=TRADE_COLUMNS)

    daily = result.daily.copy()
    daily["date"] = pd.to_datetime(daily["date"])
    cash = float(result.initial_cash)
    position_mv = daily["position"].to_numpy(dtype=float) * daily["close"].to_numpy(dtype=float)
    value_df = pd.DataFrame(
        {
            "strategy_value": daily["nav"].to_numpy(dtype=float) / cash,
            "hold_value": daily["close"].to_numpy(dtype=float) / float(daily["close"].iloc[0]),
            "position_value": position_mv / cash,
        },
        index=pd.DatetimeIndex(daily["date"]),
    )

    if not result.trades:
        trade_df = pd.DataFrame(columns=TRADE_COLUMNS)
    else:
        rows: list[dict[str, Any]] = []
        # 卖出时用「卖出价 × 股数 - 佣金」减「成本价 × 股数 + 佣金」。
        # 单标的择时是满仓进出，持仓成本只有一个值，不需要加权平均。
        cost_basis: float | None = None
        for t in result.trades:
            if t.side == "buy":
                gross = t.price * t.shares
                cost_basis = gross + t.commission
                pnl = np.nan
            else:
                gross = t.price * t.shares
                pnl = gross - t.commission - (cost_basis or 0.0)
                cost_basis = None
            rows.append(
                {
                    "date": t.date,
                    "action": t.side,
                    "size": int(t.shares),
                    "price": float(t.price),
                    "commission": float(t.commission),
                    "impact": float(t.impact),
                    "day_turnover": float(getattr(t, "day_turnover", 0.0)),
                    "pnl": pnl,
                }
            )
        trade_df = pd.DataFrame(rows)
    return value_df, trade_df


#: ``trade_df`` 的列顺序。**集中的一份**，避免空表与非空表列不一致
#: —— 下游按位置取列时会静默错位。
TRADE_COLUMNS = ["date", "action", "size", "price", "commission", "impact", "pnl", "day_turnover"]


@dataclass
class BacktestResult:
    """一次回测的全部产出。

    Attributes:
        value_df: 净值表，含 ``strategy_value``/``hold_value``，索引为日期。
        trade_df: 成交明细，含 ``action``/``pnl``。
        metrics: 绩效指标字典。
        bench_series: 与 ``value_df.index`` 对齐的基准净值；无法构造时 ``None``。
        strategy_name: 策略标识串。
        code: 股票代码。
        params: 本次使用的策略参数。
        bench: 本次使用的基准名（``"none"`` 表示股票自身）。
        yearly: 年度归因表，由**同一条净值曲线**切分而成。
        initial_cash: 初始资金。``None`` 表示该入口未记录。
        cost: 成交成本假设（佣金/滑点/冲击），用于清单追溯。
    """

    value_df: pd.DataFrame
    trade_df: pd.DataFrame
    metrics: dict[str, Any]
    bench_series: pd.Series | None
    strategy_name: str
    code: str
    params: dict[str, Any] = field(default_factory=dict)
    bench: str = DEFAULT_BENCH
    yearly: pd.DataFrame | None = None
    initial_cash: float | None = None
    cost: dict[str, Any] | None = None


def _cost_profile(buy: float, sell: float, min_commission: float | None = None) -> Any:
    """构造撮合的费率对象。

    Args:
        buy: 买入费率。
        sell: 卖出费率（含印花税）。
        min_commission: 单笔最低佣金；``None`` 用配置默认值（5 元）。

    Returns:
        CostProfile: 用于 ``run_timing``。

    Note:
        **``min_commission`` 漏传会让小资金回测严重偏乐观。** ``CostProfile``
        的字段默认值是 0（免五），而旧项目的引擎默认是 5 元。同一策略在
        「万三+最低5元」与「免五」下净收益差 1.96pp —— 足以让「能不能做」
        的结论翻转。所以这里必须显式从配置取值，不能吃字段默认。
    """
    from quant1.config import MIN_COMMISSION
    from quant1.core.types import CostProfile

    return CostProfile(
        name="custom",
        buy=float(buy),
        sell=float(sell),
        min_commission=MIN_COMMISSION if min_commission is None else float(min_commission),
    )


def run_backtest(
    code: str,
    strategy_name: str,
    params: Mapping[str, Any],
    start_date: str,
    end_date: str,
    bench: str | None = DEFAULT_BENCH,
    frame: pd.DataFrame | None = None,
    initial_cash: float | None = None,
    buy_comm: float | None = None,
    sell_comm: float | None = None,
    enforce_limits: bool = False,
    progress: Callable[[str], None] | None = None,
) -> BacktestResult:
    """跑一次完整回测（取数 → 信号 → 撮合 → 基准 → 绩效 → 归因）。

    Args:
        code: 6 位股票代码。
        strategy_name: 已注册的策略展示名。
        params: 策略参数。
        start_date: 回测起始日。
        end_date: 回测结束日。
        bench: 基准名；``None``/``"none"`` 用股票自身买入持有。
        frame: 已加载的行情（避免重复查库）；``None`` 时按需查库。
        initial_cash: 初始资金；``None`` 用配置默认值。
        buy_comm: 买入费率；``None`` 用配置默认值。
        sell_comm: 卖出费率；``None`` 用配置默认值。
        enforce_limits: 是否检查涨跌停。**默认 ``False``**：单标的择时的目的
            是评估策略形态而不是模拟成交可行性，历史结果也都不做该检查。
        progress: 进度回调（UI 用来刷新状态栏）。

    Returns:
        BacktestResult: 回测产出。

    Raises:
        KeyError: 策略名未注册。
        FileNotFoundError: 指定的基准文件不存在。
        ValueError: 策略参数非法（由策略类抛出）。

    Note:
        **行情先按 ``[warmup_start_date, end_date]`` 取，信号算完再截到
        ``[start_date, end_date]``。** 反过来的话均线在区间首日是 NaN，
        前 ``period`` 根 bar 全被丢掉，月度换手率会被高估。

        **年度归因从刚算出的同一条净值曲线切分，不重跑回测** ——
        因此各年收益几何链接后必然等于 ``metrics["strategy_return"]``，
        不会出现「逐年相加 ≠ 总收益」的口径矛盾。归因失败只记警告、
        不中断 —— 它只是展示层。
    """
    from quant1.config import DEFAULT_BUY_COMM, DEFAULT_INITIAL_CASH, DEFAULT_SELL_COMM
    from quant1.data.database import QUOTE_COLUMNS, load_stock
    from quant1.metrics.attribution import yearly_attribution
    from quant1.metrics.performance import assemble_metrics

    def _say(msg: str) -> None:
        logger.info(msg)
        if progress is not None:
            progress(msg)

    if strategy_name not in REGISTRY:
        raise KeyError(f"未注册的策略: {strategy_name!r}；可选: {sorted(REGISTRY)}")
    strategy_class, _ = REGISTRY[strategy_name]

    if frame is None:
        _say(f"读取 {code} 行情...")
        # 单标回测只需价格列 —— 197 万行级别实测省 67% 峰值内存。
        frame = load_stock(code, start=warmup_start_date(start_date), end=end_date, select_columns=QUOTE_COLUMNS)

    _say(f"生成 {strategy_name} 信号...")
    signal_df = strategy_class(frame, dict(params)).generate_signal()
    # 信号算完再截区间：预热段只用来算指标，不该进净值曲线
    signal_df = signal_df.loc[(signal_df["date"] >= start_date) & (signal_df["date"] <= end_date)].reset_index(drop=True)
    if signal_df.empty:
        raise ValueError(f"{code} 在 {start_date}~{end_date} 无有效行情")

    _say("撮合中...")
    cash = DEFAULT_INITIAL_CASH if initial_cash is None else float(initial_cash)
    cost = _cost_profile(DEFAULT_BUY_COMM if buy_comm is None else buy_comm, DEFAULT_SELL_COMM if sell_comm is None else sell_comm)
    positioned = events_to_position(signal_df)
    # 行情表**不带 signal 列**（否则 merge 后产生 signal_x/signal_y 后缀，
    # 引擎取 quotes["signal"] 直接 KeyError）。信号表只留 date+signal。
    # **必须丢掉 ``signal`` 列**：MACD 策略会把 DEA 写成 ``signal`` 列，
    # 与引擎的信号列同名。不丢的话 ``run_timing`` 内部 merge 后
    # 变成 ``signal_x``/``signal_y``，取 ``quotes["signal"]`` 直接 KeyError。
    quotes = signal_df.drop(columns=["buy", "sell", "signal"], errors="ignore")
    # **把 ``volume`` 并回 quotes。** 策略的 ``generate_signal()`` 只返回价格与
    # 指标列，不带成交量；而容量研究（:mod:`quant1.metrics.capacity`）需要
    # 「当日成交额」才能算参与率。没有它 ``TimingTrade.day_turnover`` 会是
    # ``inf``（引擎的「不限量」哨兵），容量表直接给出荒谬结论。
    if "volume" not in quotes.columns and frame is not None and "volume" in getattr(frame, "columns", ()):
        vol = frame[["date", "volume"]].drop_duplicates(subset=["date"])
        quotes = quotes.merge(vol, on="date", how="left")
    # **``lag=0`` 而不是 1**：策略的信号建在 ``pre_close``（昨收）上，
    # 那根 bar 的开盘价发生在昨收之后 —— 「当根开盘成交」已经等价于 T+1。
    # 再 lag 一次就是 lag=2，实测 601898/DMA/2020-2024 每笔晚一天。
    #
    # **``rule=NO_LIMIT_RULE``**：单标的择时（单一股票全仓进出）历史上不做
    # 涨跌停检查，因为它的目的是评估策略形态而不是模拟成交可行性。
    # 打开涨跌停检查会让 601898/2021-10-13 这类涨停日的买入被拒，
    # 净值曲线与旧结果分叉 —— 这是行为差异，不是 bug 修复。
    # 需要真实可成交模拟时传 ``enforce_limits=True``。
    timing = run_timing(
        quotes,
        positioned[["date", "signal"]],
        cash=cash,
        cost=cost,
        rule=None if enforce_limits else _no_limit_rule(),
        lag=0,
    )
    value_df, trade_df = timing_to_frames(timing)
    trade_df["code"] = code
    dates = value_df.index

    _say(f"计算基准({bench or BENCH_NONE})...")
    bench_series = resolve_bench_values(bench, signal_df, start_date, end_date, dates)

    sid = strategy_id(strategy_name, params, code)
    _say("计算绩效...")
    metrics = assemble_metrics(value_df, trade_df, bench_series, cash, sid)

    try:
        yearly = yearly_attribution(value_df)
    except (KeyError, ValueError) as exc:
        logger.warning("年度归因失败（不影响回测结果）: %s: %s", type(exc).__name__, exc)
        yearly = None

    return BacktestResult(
        value_df=value_df,
        trade_df=trade_df,
        metrics=metrics,
        bench_series=bench_series,
        strategy_name=sid,
        code=code,
        params=dict(params),
        bench=str(bench or BENCH_NONE),
        yearly=yearly,
        initial_cash=cash,
        cost={
            "name": cost.name,
            "buy": cost.buy,
            "sell": cost.sell,
            "min_commission": cost.min_commission,
            "slippage": cost.slippage,
            "impact_coeff": cost.impact_coeff,
        },
    )


def run_sma_period_grid(
    code: str,
    init_df: pd.DataFrame,
    period_list: Sequence[int],
    start_date: str = DEFAULT_START_DATE,
    end_date: str = DEFAULT_END_DATE,
) -> list[dict]:
    """对单只股票跑一组均线周期，返回每组的绩效字典。

    Args:
        code: 6 位股票代码。
        init_df: 该股票完整行情。
        period_list: 待测试的均线周期。
        start_date: 回测起始日。
        end_date: 回测结束日。

    Returns:
        list[dict]: 每组参数的绩效字典，额外带 ``code``/``period``。
        **单组失败时记日志并跳过，不中断整批。**

    Note:
        延迟导入运行时依赖 —— 本函数常作为 ``ProcessPoolExecutor`` 的任务
        入口，子进程导入它时不该顺带拉起引擎与绩效模块。
    """
    from quant1.config import DEFAULT_BUY_COMM, DEFAULT_INITIAL_CASH, DEFAULT_SELL_COMM
    from quant1.metrics.performance import assemble_metrics
    from quant1.strategy.classic import SMACross

    results: list[dict] = []
    cost = _cost_profile(DEFAULT_BUY_COMM, DEFAULT_SELL_COMM)
    for period in period_list:
        try:
            signal_df = SMACross(init_df, {"period": int(period)}).generate_signal()
            window = signal_df.loc[(signal_df["date"] >= start_date) & (signal_df["date"] <= end_date)].reset_index(drop=True)
            if window.empty:
                logger.warning("%s period=%s 区间内无行情，跳过", code, period)
                continue
            positioned = events_to_position(window)
            quotes = window.drop(columns=["buy", "sell", "signal"], errors="ignore")
            timing = run_timing(quotes, positioned[["date", "signal"]], cash=DEFAULT_INITIAL_CASH, cost=cost, lag=0)
            value_df, trade_df = timing_to_frames(timing)
            logger.info("%s period=%s 处理完成", code, period)
            trade_df["code"] = code

            open_col, close_col = select_price_columns(window, adjusted=True)
            base_price = float(window[open_col].iloc[0])
            bench_values = window[close_col].to_numpy(dtype=float) / base_price

            row = assemble_metrics(value_df, trade_df, bench_values, DEFAULT_INITIAL_CASH, f"SMA(params={period})@{code}")
            row["code"] = code
            row["period"] = int(period)
            results.append(row)
        except Exception:
            logger.error("%s period=%s 出错:\n%s", code, period, traceback.format_exc())
    return results


def save_outputs(result: BacktestResult, out_dir: Path | None = None) -> dict[str, Path]:
    """把回测结果落盘为 xlsx / html / png + manifest 四件套。

    Args:
        result: :func:`run_backtest` 的返回值。
        out_dir: 输出目录，默认仓库根下 ``outputs/``。

    Returns:
        dict: ``{"xlsx": ..., "html": ..., "png": ..., "manifest": ...}``。
            清单写入失败时不含 ``manifest`` 键（其它产物不受影响）。

    Note:
        基准序列缺失时用全 1 兜底 —— 画图函数要求两条曲线等长，
        少一个 ``NaN`` 序列会让整个落盘失败。

        ``plot_performance`` 内部会关 figure，所以循环批量落盘不会
        内存持续上涨。

        **manifest 是附加产物，写失败只告警。** 回测结果本身已经落盘，
        不该因为 git 命令超时或磁盘权限问题把整个流程判失败。
    """
    from quant1.metrics.html_report import generate_html_report
    from quant1.metrics.logs import get_his_list
    from quant1.metrics.plotting import plot_performance
    from quant1.strategy.manifest import write_manifest

    target_dir = Path(out_dir) if out_dir is not None else _repo_root() / "outputs"
    target_dir.mkdir(parents=True, exist_ok=True)
    stem = result.strategy_name

    xlsx_path = target_dir / f"{stem}.xlsx"
    html_path = target_dir / f"{stem}.html"
    png_path = target_dir / f"{stem}.png"

    result.value_df.to_excel(xlsx_path, sheet_name="Equity")

    bench_values = result.bench_series.to_numpy(dtype=float) if result.bench_series is not None else None
    his_series = get_his_list(result.trade_df.loc[result.trade_df["action"] != ""])
    generate_html_report(his_series, html_path, result.strategy_name, result.metrics)

    plot_performance(
        result.value_df.index.to_numpy(),
        result.value_df["strategy_value"].to_numpy(dtype=float),
        bench_values if bench_values is not None else np.ones(len(result.value_df)),
        png_path,
        result.strategy_name,
    )

    manifest_path = target_dir / f"{stem}.manifest.json"
    try:
        write_manifest(
            result,
            manifest_path,
            artifacts={"xlsx": xlsx_path.name, "html": html_path.name, "png": png_path.name},
        )
    except Exception as exc:  # noqa: BLE001 - 清单是附加产物，不能拖垮落盘
        logger.warning("manifest 写入失败（%s）：%s", manifest_path, exc)
        return {"xlsx": xlsx_path, "html": html_path, "png": png_path}
    return {"xlsx": xlsx_path, "html": html_path, "png": png_path, "manifest": manifest_path}


# --------------------------------------------------------------------------
# 参数网格
# --------------------------------------------------------------------------

#: 网格结果表的指标列。
METRIC_COLUMNS = ("total_return", "sharpe", "max_drawdown", "trades")

#: 指标的展示名。
METRIC_LABELS = {"total_return": "总收益", "sharpe": "夏普", "max_drawdown": "最大回撤", "trades": "交易数"}


@dataclass(frozen=True)
class GridPoint:
    """一个待回测的参数组合。

    Attributes:
        params: 参数名 -> 取值。
    """

    params: dict[str, Any]

    @property
    def label(self) -> str:
        """人类可读的组合描述，如 ``"short=2, long=23"``。"""
        return ", ".join(f"{k}={v}" for k, v in self.params.items())


def _decimals(value: float) -> int:
    """返回一个数在十进制表示下的小数位数（用于消除浮点累加误差）。

    Args:
        value: 待检查的数。

    Returns:
        int: 小数位数；整数返回 0。
    """
    text = f"{float(value):.10f}".rstrip("0")
    return len(text.split(".")[1]) if "." in text else 0


def build_param_grid(ranges: Mapping[str, tuple[float, float, float]]) -> list[GridPoint]:
    """把「起止 + 步长」展开成参数组合列表。

    Args:
        ranges: ``{参数名: (起, 止, 步长)}``，止值**包含**在内。

    Returns:
        list[GridPoint]: 展开后的组合，顺序为各参数按字典序的笛卡尔积。

    Raises:
        ValueError: 步长为 0 或负数，或起止方向与步长矛盾。

    Note:
        **参数之间取笛卡尔积** —— 双均线的 short×long 必须两两组合，
        不能只扫单变量。

        用整数序列再转回原类型：浮点累加会攒出 ``0.30000000000000004``
        这类脏值，让「步长 0.1」扫出 0.1/0.2/0.30000000000000004 三个点，
        而参数标签会原样显示成后者 —— 写进 CSV 后无法与 0.3 匹配。
    """
    names: list[str] = []
    axes: list[list[Any]] = []
    for name, (start, stop, step) in ranges.items():
        if step <= 0:
            raise ValueError(f"参数 {name} 的步长必须为正数，收到 {step}")
        if stop < start:
            raise ValueError(f"参数 {name} 的止值 {stop} 小于起值 {start}")
        count = int(round((stop - start) / step)) + 1
        if all(isinstance(v, int) for v in (start, stop, step)):
            values: list[Any] = [start + i * step for i in range(count)]
        else:
            decimals = max(_decimals(v) for v in (start, stop, step))
            values = [round(start + i * step, decimals) for i in range(count)]
        names.append(name)
        axes.append(values)
    if not names:
        return []
    return [GridPoint(dict(zip(names, combo, strict=True))) for combo in itertools.product(*axes)]


@dataclass
class GridSearchResult:
    """网格搜索的产出。

    Attributes:
        rows: 每组一行的明细，含参数列与指标列。
        cancelled: 是否因用户取消而提前结束。
        elapsed: 总耗时（秒）。
        errors: ``(参数描述, 错误信息)`` 列表。单组失败不中断整轮。
    """

    rows: list[dict[str, Any]] = field(default_factory=list)
    cancelled: bool = False
    elapsed: float = 0.0
    errors: list[tuple[str, str]] = field(default_factory=list)

    def to_frame(self, sort_by: str = "total_return") -> pd.DataFrame:
        """转成按 ``sort_by`` 降序排列的表格。

        Args:
            sort_by: 排序依据列；缺列时退回 ``total_return``。

        Returns:
            pd.DataFrame: 参数列 + 指标列。
        """
        if not self.rows:
            return pd.DataFrame(columns=list(METRIC_COLUMNS))
        frame = pd.DataFrame(self.rows)
        key = sort_by if sort_by in frame.columns else "total_return"
        if key in frame.columns:
            frame = frame.sort_values(key, ascending=False, kind="mergesort").reset_index(drop=True)
        return frame

    @property
    def n_done(self) -> int:
        """已完成的组合数（含失败）。"""
        return len(self.rows) + len(self.errors)


def extract_metrics(metrics: Mapping[str, Any]) -> dict[str, Any]:
    """从绩效字典里取四个指标。

    Args:
        metrics: 绩效字典。

    Returns:
        dict: ``total_return``/``sharpe``/``max_drawdown``/``trades``。

    Note:
        源字典有 38 个键。**显式映射而不是透传** —— 整份塞进结果表会让
        表格宽到没法看，也让 csv 导出失去重点。
    """
    return {
        "total_return": metrics.get("strategy_return"),
        "sharpe": metrics.get("strategy_sharpe"),
        "max_drawdown": metrics.get("strategy_max_dd"),
        "trades": metrics.get("tot_trades"),
    }


_extract_metrics = extract_metrics


def run_grid_search(
    code: str,
    strategy_name: str,
    grid: Sequence[GridPoint],
    start_date: str,
    end_date: str,
    bench: str | None = None,
    frame: pd.DataFrame | None = None,
    initial_cash: float | None = None,
    progress: Callable[[int, int, str], None] | None = None,
    on_result: Callable[[dict[str, Any]], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> GridSearchResult:
    """对每个参数组合跑一次完整回测，汇总绩效。

    Args:
        code: 股票代码。
        strategy_name: 策略展示名。
        grid: :func:`build_param_grid` 的产出。
        start_date: 回测起始日。
        end_date: 回测结束日。
        bench: 基准名。
        frame: 已加载行情；``None`` 时每次回测各自查库（慢，但接口完整）。
        initial_cash: 初始资金；``None`` 用配置默认值。
        progress: ``(已完成, 总数, 文本)``。
        on_result: 每组完成立刻回调该组明细，便于 UI 边跑边追加。
        should_stop: 返回 ``True`` 时在**下一组开始前**停止；已完成的
            组合保留。

    Returns:
        GridSearchResult: 明细、是否取消、耗时与失败组合。

    Note:
        **取消检查放在每组开始前**：已经跑完的那组结果一定要留下，
        否则用户点了取消却丢掉刚算出的绩效，等于白等。

        **单组失败不中断整轮** —— 某组参数不合法时其余组合仍应跑完，
        失败原因记进 ``errors``。
    """
    from quant1.config import DEFAULT_INITIAL_CASH

    cash = DEFAULT_INITIAL_CASH if initial_cash is None else float(initial_cash)
    total = len(grid)
    result = GridSearchResult()
    started = time.perf_counter()

    for index, point in enumerate(grid):
        if should_stop is not None and should_stop():
            result.cancelled = True
            break

        label = point.label
        try:
            backtest = run_backtest(
                code=code,
                strategy_name=strategy_name,
                params=dict(point.params),
                start_date=start_date,
                end_date=end_date,
                bench=bench,
                frame=frame,
                initial_cash=cash,
            )
            row: dict[str, Any] = dict(point.params)
            row.update(extract_metrics(backtest.metrics))
            row["label"] = label
        except Exception as exc:
            result.errors.append((label, f"{type(exc).__name__}: {exc}"))
            if progress is not None:
                progress(index + 1, total, f"第 {index + 1}/{total} 组失败: {label} ({type(exc).__name__})")
            continue

        result.rows.append(row)
        if on_result is not None:
            on_result(row)
        if progress is not None:
            progress(index + 1, total, f"第 {index + 1}/{total} 次回测，当前参数: {label}")

    result.elapsed = time.perf_counter() - started
    return result


def format_grid_row(row: Mapping[str, Any], param_names: Iterable[str]) -> str:
    """把一组结果格式化成一行摘要文本（供 UI 边跑边追加）。

    Args:
        row: :func:`run_grid_search` 的单行明细。
        param_names: 需要展示的参数名，按给定顺序。

    Returns:
        str: 形如 ``"short=2, long=10 | 收益 12.34% | 夏普 0.85 | 回撤 -8.10% | 12 笔"``。
    """

    def _pct(value: Any) -> str:
        if isinstance(value, (int, float)) and pd.notna(value):
            return f"{value * 100:.2f}%"
        return "-"

    def _num(value: Any) -> str:
        if isinstance(value, (int, float)) and pd.notna(value):
            return f"{value:.2f}"
        return "-"

    def _int(value: Any) -> str:
        if isinstance(value, (int, float)) and pd.notna(value):
            return f"{int(value)}"
        return "-"

    parts = [f"{name}={row.get(name)}" for name in param_names]
    return " | ".join(
        [
            ", ".join(parts),
            f"收益 {_pct(row.get('total_return'))}",
            f"夏普 {_num(row.get('sharpe'))}",
            f"回撤 {_pct(row.get('max_drawdown'))}",
            f"{_int(row.get('trades'))} 笔",
        ]
    )
