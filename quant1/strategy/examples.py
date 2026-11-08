"""单次回测示例（CLI）。

从旧项目 ``strategy/eg_alone.py``（239 行）迁移。

这个模块此前有自己的 ``Cerebro()`` 调用路径与一份 ``_resolve_bench_values``
拷贝，导致**同一只股票用 ``eg_alone`` 跑和用 UI/批量脚本跑出不同数字**。
现在全部转调 :mod:`quant1.strategy.runner` 的唯一实现。

用法::

    python -m quant1.strategy.examples --code 601898 --short 2 --long 23
    python -m quant1.strategy.examples --code 600519 --bench none

Windows 控制台默认代码页是 GBK(936)，任何非 GBK 字符（``⚠`` / ``─`` / ``→``）
打印时都会抛 ``UnicodeEncodeError``。历史上这让整张年度归因表被调用方的
``try/except`` 吞掉，报表看起来「功能没实现」。本模块在 ``main`` 里把
stdout/stderr 切成 UTF-8 并用 ``replace`` 兜底：即便终端显示成乱码，
也不会再丢掉整段输出。
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from quant1.strategy.runner import (
    DEFAULT_BENCH,
    DEFAULT_END_DATE,
    DEFAULT_START_DATE,
    BacktestResult,
    list_bench_names,
    run_backtest,
    save_outputs,
)

logger = logging.getLogger(__name__)

__all__ = ["DEFAULT_CODE", "DEFAULT_LONG_PERIOD", "DEFAULT_SHORT_PERIOD", "describe_result", "main", "run_single"]

#: 默认示例标的。
DEFAULT_CODE = "601898"
DEFAULT_SHORT_PERIOD = 2
DEFAULT_LONG_PERIOD = 23

#: 输出目录名。
OUTPUT_DIR_NAME = "outputs"


def _use_utf8_streams() -> None:
    """把 stdout/stderr 切成 UTF-8，并允许无法编码的字符降级。

    Note:
        ``reconfigure`` 在 3.7+ 才有；被重定向到非 ``TextIOWrapper``
        （如 pytest 的 capture）时也会缺这个方法。两种都静默跳过 ——
        为了一个控制台编码让整个回测崩掉不划算。
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
        except (AttributeError, OSError):
            pass


def run_single(
    code: str = DEFAULT_CODE,
    short_period: int = DEFAULT_SHORT_PERIOD,
    long_period: int = DEFAULT_LONG_PERIOD,
    start_date: str = DEFAULT_START_DATE,
    end_date: str = DEFAULT_END_DATE,
    bench: str | None = DEFAULT_BENCH,
) -> BacktestResult:
    """对单只股票跑一次 DMA 回测。

    Args:
        code: 6 位股票代码。
        short_period: 短均线周期。
        long_period: 长均线周期。
        start_date: 回测起始日。
        end_date: 回测结束日。
        bench: 基准指数名（``bench/<name>.parquet``）；``None``/``"none"``
            表示退化为该股票自身买入持有。

    Returns:
        BacktestResult: 含 ``value_df``/``trade_df``/``metrics``/
        ``bench_series``/``yearly``。

    Raises:
        KeyError: 数据库中查不到该 ``code``。
        FileNotFoundError: ``bench`` 指定的基准文件不存在。

    Note:
        绩效表与净值图**必须用同一条基准序列**，否则表里写的是指数超额、
        图里画的却是别的线。``BacktestResult.bench_series`` 就是那条，
        直接给 :func:`describe_result` 与 ``save_outputs`` 复用。
    """
    return run_backtest(
        code=code,
        strategy_name="双均线策略",
        params={"short_period": int(short_period), "long_period": int(long_period)},
        start_date=start_date,
        end_date=end_date,
        bench=bench,
    )


def describe_result(
    result: BacktestResult,
    *,
    rolling_years: int = 3,
    show_attribution: bool = True,
) -> str:
    """把绩效 + 年度归因 + 滚动窗口渲染成一段可打印文本。

    Args:
        result: :func:`run_single` 的返回值。
        rolling_years: 滚动窗口长度（年）；``0`` 关闭。
        show_attribution: 是否输出归因段。

    Returns:
        str: 多行文本。

    Note:
        归因与绩效都从**同一条净值曲线**切分，因此
        ``prod(1+各年) - 1`` 必然等于 ``metrics["strategy_return"]`` ——
        不存在「逐年相加 ≠ 总收益」的口径矛盾。

        归因失败只跳过该段，不影响绩效输出 —— 它只是展示层。
    """
    from quant1.metrics.attribution import attribution_as_text, rolling_windows, yearly_attribution
    from quant1.metrics.performance import metrics_as_string

    parts: list[str] = [metrics_as_string(result.metrics)]
    if not show_attribution:
        return "\n".join(parts)

    try:
        yearly = result.yearly if result.yearly is not None else yearly_attribution(result.value_df)
        roll = rolling_windows(result.value_df, window_years=rolling_years) if rolling_years else None
        parts.append("")
        parts.append(attribution_as_text(yearly, roll))
    except (KeyError, ValueError) as exc:
        parts.append(f"年度归因跳过: {type(exc).__name__}: {exc}")
    return "\n".join(parts)


def main(
    code: str = DEFAULT_CODE,
    short_period: int = DEFAULT_SHORT_PERIOD,
    long_period: int = DEFAULT_LONG_PERIOD,
    output_dir: Path | None = None,
    bench: str | None = DEFAULT_BENCH,
    start_date: str = DEFAULT_START_DATE,
    end_date: str = DEFAULT_END_DATE,
    show_attribution: bool = True,
    rolling_years: int = 3,
) -> list[Path]:
    """CLI 主流程：回测 → 打印 → 落盘三件套。

    Args:
        code: 股票代码。
        short_period: 短均线周期。
        long_period: 长均线周期。
        output_dir: 输出目录；默认仓库根下 ``outputs/``。
        bench: 基准指数名；``"none"`` 退化为股票自身。
        start_date: 回测起始日。
        end_date: 回测结束日。
        show_attribution: 是否打印年度归因。
        rolling_years: 滚动窗口长度（年）；``0`` 关闭。

    Returns:
        list[Path]: 实际生成的文件路径。
    """
    _use_utf8_streams()
    started = time.time()

    result = run_single(code, short_period, long_period, start_date, end_date, bench)
    logger.info("回测用时: %.5fs", time.time() - started)
    print(describe_result(result, rolling_years=rolling_years, show_attribution=show_attribution))

    out_dir = Path(output_dir) if output_dir else Path(__file__).resolve().parents[2] / OUTPUT_DIR_NAME
    paths = save_outputs(result, out_dir)
    order = ("xlsx", "html", "png")
    result_paths = [paths[k] for k in order]
    for path in result_paths:
        print(f"已生成: {path}")
    print(f"总用时: {time.time() - started:.2f}s")
    return result_paths


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """解析命令行参数。

    Args:
        argv: 参数列表；``None`` 用 ``sys.argv[1:]``。

    Returns:
        argparse.Namespace: 解析结果。
    """
    parser = argparse.ArgumentParser(description="DMA 策略单次回测示例")
    parser.add_argument("--code", default=DEFAULT_CODE, help="股票代码")
    parser.add_argument("--short", type=int, default=DEFAULT_SHORT_PERIOD, help="短均线周期")
    parser.add_argument("--long", type=int, default=DEFAULT_LONG_PERIOD, help="长均线周期")
    parser.add_argument("--out", default=None, help="输出目录")
    parser.add_argument("--bench", default=DEFAULT_BENCH, help=f"基准指数名(bench/<name>.parquet)，传 none 关闭，默认 {DEFAULT_BENCH}")
    parser.add_argument("--start", default=DEFAULT_START_DATE, help=f"回测起始日，默认 {DEFAULT_START_DATE}")
    parser.add_argument("--end", default=DEFAULT_END_DATE, help=f"回测结束日，默认 {DEFAULT_END_DATE}")
    parser.add_argument("--no-attribution", action="store_true", help="不打印年度归因与滚动窗口")
    parser.add_argument("--rolling-years", type=int, default=3, help="滚动窗口长度(年)，默认 3，传 0 关闭")
    parser.add_argument("--list-bench", action="store_true", help="列出可用基准后退出")
    return parser.parse_args(argv)


def _cli(argv: Sequence[str] | None = None) -> int:
    """CLI 入口。

    Args:
        argv: 参数列表。

    Returns:
        int: 退出码。
    """
    args = _parse_args(argv)
    if args.list_bench:
        names = list_bench_names()
        print("可用基准：" + (", ".join(names) if names else "（bench/ 目录下无 parquet 文件）"))
        return 0
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    main(
        args.code,
        args.short,
        args.long,
        Path(args.out) if args.out else None,
        args.bench,
        start_date=args.start,
        end_date=args.end,
        show_attribution=not args.no_attribution,
        rolling_years=args.rolling_years,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_cli())
