"""绘制净值曲线与回撤曲线。

从旧项目 ``metrics/plotting.py``（82 行）迁移。

**历史缺陷：figure 从不关闭。**

旧实现在 ``savefig`` 之后曾有 ``plt.show()`` 且从不 ``close`` —— 非交互
后端（Agg）下 ``show()`` 是空操作，但 figure 会一直挂在 pyplot 全局状态里。
批量回测时累积几十上百个 12×8 画布，内存持续上涨，后续 ``savefig`` 越来越
慢（**实测 700 个交易日的图从 4s 涨到 60s+**）。

现在用 ``try/finally`` 保证 ``plt.close(fig)`` 一定执行。
"""

from __future__ import annotations

import logging
import os
from collections.abc import Sequence
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

__all__ = ["drawdown_curve", "plot_performance"]

#: 中文字体候选（按优先级）。
FONT_CANDIDATES = ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "PingFang SC")

#: 输出图片 DPI。
DPI = 300


def drawdown_curve(values: Sequence[float]) -> np.ndarray:
    """按净值序列算回撤曲线。

    Args:
        values: 净值序列。

    Returns:
        np.ndarray: 逐点回撤（≤ 0 的小数）。

    Note:
        用 ``np.maximum.accumulate`` 而不是 pandas ``cummax()`` —— 后者对
        NaN 的处理与 numpy 不同，混用会让两条曲线在同一天错开。
    """
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return arr
    peak = np.maximum.accumulate(arr)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (arr - peak) / peak


def _pick_font(plt) -> None:
    """按优先级设置中文字体，找不到时只警告不抛错。

    Args:
        plt: ``matplotlib.pyplot`` 模块。
    """
    from matplotlib import font_manager

    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in FONT_CANDIDATES:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name]
            plt.rcParams["axes.unicode_minus"] = False
            return
    # 找不到字体时**不抛错** —— 图上会显示成方框，但回测结果仍然正确。
    # 为了一个绘图字体让批量回测整体崩掉不划算。
    logger.warning("未找到中文字体（候选：%s），图中中文可能显示为方框", FONT_CANDIDATES)
    plt.rcParams["axes.unicode_minus"] = False


def plot_performance(
    dates: Sequence,
    strategy_values: Sequence[float],
    bench_values: Sequence[float],
    save_path: Path | str,
    strategy_name: str = "",
) -> str | None:
    """绘制策略净值 vs 基准净值（上图）与回撤曲线（下图），并保存为图片。

    Args:
        dates: 交易日序列。
        strategy_values: 策略归一化净值。
        bench_values: 基准归一化净值。
        save_path: 图片输出路径（png/jpg）。
        strategy_name: 策略名称，显示在标题中。

    Returns:
        ``str | None``: 实际写入的路径；``save_path`` 为空时返回 ``None``。

    Raises:
        ValueError: 净值序列过短，或日期/策略/基准三者长度不一致。

    Note:
        **figure 必须在 ``finally`` 里关闭**，见模块 docstring。
        不关的话批量回测的内存与耗时都是线性恶化。
    """
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker

    if len(strategy_values) < 2:
        raise ValueError("strategy_values 为空或只有 1 行，无法计算绩效指标")
    if len(strategy_values) != len(bench_values) or len(dates) != len(strategy_values):
        raise ValueError(f"长度不一致：dates={len(dates)} strategy={len(strategy_values)} bench={len(bench_values)}")

    strategy_arr = np.asarray(strategy_values, dtype=float)
    drawdowns = drawdown_curve(strategy_arr)

    plt.style.use("seaborn-v0_8-whitegrid")
    _pick_font(plt)

    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(12, 8), gridspec_kw={"height_ratios": [3, 1]})
    try:
        fig.suptitle(f"策略资产净值曲线{strategy_name}", fontsize=16)

        ax1.plot(dates, strategy_arr, color="red", label="Strategy")
        ax1.plot(dates, np.asarray(bench_values, dtype=float), color="blue", label="Benchmark")
        ax1.grid(True)
        ax1.legend()
        ax1.set_ylabel("资产净值")
        ax1.set_title("净值曲线", fontsize=12)

        ax2.fill_between(dates, drawdowns, 0, color="indianred", alpha=0.5, label="Drawdown")
        ax2.grid(True)
        ax2.legend()
        ax2.set_ylabel("回撤")
        ax2.set_title("回撤曲线", fontsize=12)
        ax2.set_xlabel("日期")
        ax2.yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _: f"{y:.0%}"))

        plt.tight_layout(rect=(0, 0, 1, 0.96))
        if not save_path:
            return None
        target = os.fspath(save_path)
        parent = os.path.dirname(target)
        if parent:
            os.makedirs(parent, exist_ok=True)
        fig.savefig(target, dpi=DPI)
        logger.info("回测图已保存至 %s", target)
        return target
    finally:
        # 必须关闭：本函数是纯保存用途，不弹窗。不关会让 figure 留在 pyplot
        # 全局状态里，批量回测时内存与耗时都线性恶化。
        plt.close(fig)
