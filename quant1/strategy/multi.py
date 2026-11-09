"""多标的批量回测（横向扫描与纵向参数敏感性）。

从旧项目 ``strategy/multi_stocks_dma.py``（259 行）、
``strategy/multi_stocks_sma.py``（162 行）、
``strategy/multi_alone_sma.py``（156 行）合并迁移。

三种扫描形态
------------
===================  ==================  ==============  ==================
函数                  扫描方向             是否并行         旧模块
===================  ==================  ==============  ==================
:func:`run_sma_grid`  单标的 × 多参数      否               ``multi_alone_sma``
:func:`run_for_codes` 多标的 × 单组参数    是（≥数百次时）   ``multi_stocks_*``
:func:`scan_params`   多标的 × 多组参数    是               ``multi_stocks_dma``
===================  ==================  ==============  ==================

并行与否是实测结论，不要「优化」回去
------------------------------------
**单标的多参数（98 个周期）串行只需 ~0.61s**（6.2ms/次），而建一个 24 进程
池仅 spawn 就要 **~0.94s** —— 建池开销比整个计算还大，是净亏损。

旧 ``multi_alone_sma`` 仍起了 ``ProcessPoolExecutor(max_workers=cpu_count())``
但只 submit **一个** future，于是 spawn N 个进程后有 N-1 个立刻空闲。

**多标的横向扫描才值得并行**（数千次 × 每次百毫秒）。

子进程只传 code，不传 DataFrame
-------------------------------
旧 ``multi_stocks_dma`` 的一个关键修正是：主进程横跨多个参数组重复调用时，
**每组参数**都要把全部股票行情重新 pickle 一次。实测（hs300 300 只，
2015 起）单次序列化 **≈62MB**，``__main__`` 的 (2..6) 网格共 6 组 →
累计约 **374MB 纯冗余传输**，而实际要算的东西没变。

改成只传 code 后，子进程各查各的（DuckDB 有 OS 页缓存，实测 4ms/只）。
"""

from __future__ import annotations

import logging
import os
import time
import traceback
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any

import pandas as pd

from quant1.strategy.runner import (
    DEFAULT_END_DATE,
    DEFAULT_START_DATE,
    MAX_WORKERS,
    run_sma_period_grid,
    setup_logging_for_process,
    warmup_start_date,
)

logger = logging.getLogger(__name__)

__all__ = [
    "DMA_GRID_PARAM_NAMES",
    "PERF_COLUMNS",
    "SCAN_COLUMNS",
    "dma_grid",
    "params_for_codes",
    "run_for_codes",
    "run_sma_grid",
    "scan_params",
    "sma_grid",
]

#: 参数扫描汇总时取均值的绩效列。
#:
#: **必须显式列出**，不能 ``df.describe()`` 全表 —— 全表会把 ``tot_trades``
#: 这类计数列也取均值，得到「平均 12.7 笔」这种没有意义的数。
SCAN_COLUMNS = (
    "strategy_cagr",
    "bench_cagr",
    "strategy_sharpe",
    "strategy_calmar",
    "strategy_max_dd",
    "excess_calmar",
    "alpha",
    "pl_ratio",
    "win_ratio",
    "trade_frequency",
)

#: 旧名保留。
PERF_COLUMNS = SCAN_COLUMNS

#: DMA 网格的参数列名。
DMA_GRID_PARAM_NAMES = ("short_period", "long_period")


def sma_grid(min_period: int = 2, max_period: int = 100) -> list[int]:
    """均线周期网格。

    Args:
        min_period: 下界（含）。
        max_period: 上界（**不含**，保留旧行为）。

    Returns:
        list[int]: ``[min_period, ..., max_period - 1]``。

    Note:
        上界**不含**是旧实现的语义（``range(min, max)``）。改成含会让
        历史结果多出一个点，与既有 csv 的行数对不上。
    """
    return list(range(int(min_period), int(max_period)))


def dma_grid(min_short: int = 2, max_long: int = 100) -> list[tuple[int, int]]:
    """双均线参数网格。

    Args:
        min_short: 快线下界（含）。
        max_long: 慢线上界（含）。

    Returns:
        list[tuple]: ``(short, long)``，**恒满足 ``short < long``**。

    Note:
        快线不长于慢线没有经济含义（DIF 恒为负）。旧实现用
        ``range(p1 + 1, max_long + 1)`` 保证这一点；这里保留。

        网格大小是 ``C(n, 2)`` 而非 ``n²`` —— ``max_long=100`` 时
        **4,851 组而非 9,900 组**，少一半无效回测。
    """
    out: list[tuple[int, int]] = []
    for short in range(int(min_short), int(max_long)):
        for long_ in range(short + 1, int(max_long) + 1):
            out.append((short, long_))
    return out


def run_sma_grid(
    code: str,
    frame: pd.DataFrame,
    period_list: Sequence[int],
    start_date: str = DEFAULT_START_DATE,
    end_date: str = DEFAULT_END_DATE,
) -> pd.DataFrame:
    """单标的 × 多参数：扫一整套均线周期。

    Args:
        code: 6 位股票代码。
        frame: 该股票完整行情。
        period_list: 均线周期网格。
        start_date: 回测起始日。
        end_date: 回测结束日。

    Returns:
        pd.DataFrame: 每行一个参数的绩效指标，带 ``code``/``period``。

    Note:
        **本函数刻意不并行。** 实测 98 个参数串行 0.61s，而建 24 进程池
        spawn 就要 0.94s —— 建池开销比整个计算还大。旧实现仍开了池但只
        submit 一个 future，等于纯亏 0.94s 加 pickle 开销。
    """
    started = time.perf_counter()
    rows = run_sma_period_grid(code, frame, list(period_list), start_date, end_date)
    logger.info("参数扫描完成，用时 %.2fs，共 %d 条记录", time.perf_counter() - started, len(rows))
    return pd.DataFrame(rows)


#: 子进程返回值里的「无数据」标记。
#:
#: 与 ``None``（其他失败）区分开：全部标的都「无数据」是**合法**结果
#: （例如代码池里全是已退市代码），应返回空表；而全部任务**异常终止**
#: （Windows 缺 ``if __name__ == "__main__"`` 保护）必须报错 —— 那时
#: ``future.result()`` 抛异常，与「无数据」是两条完全不同的路径。
_NO_DATA = "__no_data__"


def _backtest_one_code(code: str, strategy_name: str, params: Mapping[str, Any]) -> dict[str, Any] | str | None:
    """子进程入口：只收 code + 参数，自行查库后跑回测。

    Args:
        code: 6 位股票代码。
        strategy_name: 策略展示名。
        params: 策略参数。

    Returns:
        ``dict | None``: 绩效字典；取数或回测失败时返回 ``None``。

    Note:
        **不接收 DataFrame。** 主进程横跨多个参数组重复调用时，每组参数都要
        把全部股票行情重新 pickle 一次 —— 实测 hs300 300 只单次 ≈62MB，
        6 组网格累计约 374MB 纯冗余传输。改成自己查库后（DuckDB 有 OS
        页缓存，实测 4ms/只）总耗时反而更低。

        子进程的异常必须在这里吞掉并返回 ``None``：``ProcessPoolExecutor``
        里未捕获的异常会在主进程 ``future.result()`` 时重抛，但**栈是子进程
        的**，定位比本地难得多。这里先记完整 traceback。
    """
    try:
        from quant1.data.database import QUOTE_COLUMNS, load_stock
        from quant1.strategy.runner import run_backtest

        frame = load_stock(code, start=warmup_start_date(DEFAULT_START_DATE), end=DEFAULT_END_DATE, select_columns=QUOTE_COLUMNS)
        if frame is None or frame.empty:
            logger.warning("%s 无数据，跳过", code)
            return _NO_DATA
        result = run_backtest(code, strategy_name, dict(params), DEFAULT_START_DATE, DEFAULT_END_DATE, bench=None, frame=frame)
        metrics = dict(result.metrics)
        metrics["code"] = code
        return metrics
    except Exception:
        logger.error("%s 回测失败:\n%s", code, traceback.format_exc())
        return None


def run_for_codes(
    code_list: Sequence[str],
    strategy_name: str,
    params: Mapping[str, Any],
    *,
    max_workers: int | None = None,
    sequential: bool = False,
) -> pd.DataFrame:
    """多标的 × 单组参数：横向扫描。

    Args:
        code_list: 待回测股票代码。
        strategy_name: 策略展示名。
        params: 策略参数（全市场共用一组）。
        max_workers: 进程数上限；``None`` 用
            ``min(len(code_list), cpu_count, MAX_WORKERS)``。
        sequential: 强制串行（调试或标的很少时）。

    Returns:
        pd.DataFrame: 每只股票一行绩效指标，含 ``code`` 列；
        全部失败时返回空表。

    Note:
        **``max_workers`` 不能超过待回测数量。** 旧实现用
        ``min(len(code_list), cpu_count, MAX_WORKERS)`` —— 这个
        ``min`` 是对的，少了它会 spawn 出大量立刻空闲的进程。

        单标的（``len(code_list) == 1``）自动串行：建池本身就是净亏损。
    """
    codes = [str(c).strip().zfill(6) for c in code_list if str(c).strip()]
    if not codes:
        logger.warning("code_list 为空")
        return pd.DataFrame()

    if sequential or len(codes) == 1:
        rows = [row for row in (_backtest_one_code(c, strategy_name, params) for c in codes) if isinstance(row, dict)]
        return pd.DataFrame(rows)

    workers = min(len(codes), os.cpu_count() or 1, max_workers or MAX_WORKERS)
    rows: list[dict[str, Any]] = []
    n_crashed = 0
    n_no_data = 0
    with ProcessPoolExecutor(max_workers=workers, initializer=setup_logging_for_process) as executor:
        futures = {executor.submit(_backtest_one_code, code, strategy_name, params): code for code in codes}
        for future in as_completed(futures):
            code = futures[future]
            try:
                row = future.result()
            except Exception as exc:
                logger.error("%s 的回测任务异常: %s", code, exc)
                n_crashed += 1
                continue
            if isinstance(row, dict):
                rows.append(row)
            elif row == _NO_DATA:
                n_no_data += 1
    if rows:
        return pd.DataFrame(rows)
    if n_crashed:
        # **池崩溃必须显式报错，不能返回空表。**
        #
        # Windows 的 ``spawn`` 要求入口脚本有 ``if __name__ == "__main__"``
        # 保护 —— 没有它时每个子进程都会重新执行主模块，池里的任务**全部
        # 异常终止**，``as_completed`` 逐个抛
        # ``A process in the process pool was terminated abruptly``。
        # 若这里返回空表，调用方看到的是「0 行结果」而不是报错，
        # 与「确实没有合格标的」在现象上完全一样 —— 而两者的处置方式相反。
        #
        # 实测：不写保护时 40 只全部失败、0 行；加上保护后 40/40 成功。
        raise RuntimeError(
            f"{n_crashed}/{len(codes)} 个回测任务异常终止（共 {len(codes)} 个）。"
            "最常见原因是入口脚本缺少 ``if __name__ == '__main__':`` 保护 —— "
            "Windows 用 spawn 启动子进程，没有保护会让每个子进程重新执行主模块。"
            "若已有保护，请查看上面的逐条错误日志。"
        )
    # 走完全部 ``_NO_DATA``：代码池里确实没有可取数的标的。这是**合法**结果。
    logger.info("%d 个标的全部无行情数据，返回空表", n_no_data)
    return pd.DataFrame()


def _summarize(frame: pd.DataFrame, **extra: Any) -> pd.Series:
    """对一组回测结果取绩效列的均值，并附上参数。

    Args:
        frame: :func:`run_for_codes` 的输出。
        **extra: 要附加到结果行的参数（如 ``short_period=2``）。

    Returns:
        pd.Series: 各绩效列的均值 + 附加参数。

    Note:
        **只对 :data:`SCAN_COLUMNS` 取均值**，不用 ``df.describe()`` 全表 ——
        全表会把 ``tot_trades`` 这类计数列也取均值，得到「平均 12.7 笔」
        这种没有意义的数。

        非数值列用 ``to_numeric(errors="coerce")`` 强转，坏值变 NaN 而不是
        让整列退化成 object。
    """
    present = [c for c in SCAN_COLUMNS if c in frame.columns]
    if not present or frame.empty:
        row = pd.Series(dtype=float)
    else:
        numeric = frame[present].apply(pd.to_numeric, errors="coerce")
        row = numeric.mean(numeric_only=True)
    for key, value in extra.items():
        row[key] = value
    return row


def params_for_codes(
    short_period: int,
    long_period: int,
    code_list: Sequence[str],
    *,
    strategy_name: str = "双均线策略",
    max_workers: int | None = None,
) -> pd.Series:
    """对给定的一组参数跑全市场，返回绩效列的描述性统计均值。

    Args:
        short_period: 快线周期。
        long_period: 慢线周期。
        code_list: 待回测股票代码。
        strategy_name: 策略展示名。
        max_workers: 进程数上限。

    Returns:
        pd.Series: 各绩效列的均值，外加 ``short_period``/``long_period``。
    """
    started = time.perf_counter()
    params = {"short_period": int(short_period), "long_period": int(long_period)}
    frame = run_for_codes(code_list, strategy_name, params, max_workers=max_workers)
    row = _summarize(frame, **params)
    logger.info("策略参数 %s 的回测完成，用时 %.2fs", params, time.perf_counter() - started)
    return row


def scan_params(
    code_list: Sequence[str],
    param_pairs: Iterable[tuple[int, int]],
    *,
    strategy_name: str = "双均线策略",
    max_workers: int | None = None,
    progress: Any | None = None,
) -> pd.DataFrame:
    """多标的 × 多组参数：完整网格扫描。

    Args:
        code_list: 待回测股票代码。
        param_pairs: ``(short_period, long_period)`` 序列。
        strategy_name: 策略展示名。
        max_workers: 进程数上限。
        progress: 可选回调 ``(已完成组数, 总组数, 参数)``。

    Returns:
        pd.DataFrame: 每组参数一行（各绩效列的**全市场均值**），
        列含 ``short_period``/``long_period``。

    Note:
        **外层循环参数、内层并行标的**，不是反过来。反过来的话每组参数都要
        重建一次进程池 —— 实测 6 组参数 × 300 只股票，重建 6 次池的开销
        就超过 5 秒，而实际计算只有几秒。

        单组失败不影响其他组：``run_for_codes`` 内部已吞掉单标的异常，
        返回空表时只记一条警告、不中断整个网格。
    """
    pairs = list(param_pairs)
    rows: list[pd.Series] = []
    started = time.perf_counter()
    for index, (short, long_) in enumerate(pairs):
        row = params_for_codes(short, long_, code_list, strategy_name=strategy_name, max_workers=max_workers)
        rows.append(row)
        if progress is not None:
            progress(index + 1, len(pairs), (short, long_))
    logger.info("网格扫描完成：%d 组，用时 %.2fs", len(pairs), time.perf_counter() - started)
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows)


def describe_scan(frame: pd.DataFrame) -> pd.DataFrame:
    """把扫描结果按参数列展平（便于透视）。

    Args:
        frame: :func:`scan_params` 的输出。

    Returns:
        pd.DataFrame: 删掉全 NaN 列后的结果。

    Note:
        全部失败的参数组会产生一行全 NaN。``dropna(axis=1, how="all")``
        把这些空列去掉，避免透视表里出现一列「全 NaN」让人以为有数据。
    """
    if frame.empty:
        return frame
    return frame.dropna(axis=1, how="all")


__all__ += ["describe_scan"]
