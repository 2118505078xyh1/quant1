"""IC 置信区间：移动块自助法（moving block bootstrap）。

从旧项目 ``factors/ic_confidence.py``（227 行）迁移。

为什么需要它
------------
点估计 ``IC = 0.05`` 本身**不告诉你它是否稳定**。同一个 0.05 可能来自
「每天都是 0.05」也可能来自「半年 +0.3、半年 −0.2」。区间宽度回答的正是
「如果再抽一次这段历史，均值可能落在哪里」。

为什么是「移动块」而不是「非重叠块」
------------------------------------
非重叠块要求 ``n`` 能被 ``block`` 整除，否则要么丢弃尾部（浪费样本）、
要么让最后一块长度不齐（引入偏移）。移动块允许块起点取 ``0..n-block``
的任意位置，块之间可以重叠 —— 样本利用率更高，且不需要人为对齐。

**块长应对重叠 IC 取 ``>= freq``。** IC 用前向 ``freq`` 日收益算时，相邻
两天的 IC 共享 ``freq-1`` 天的未来收益，天然强正相关。按独立同分布自举
会把区间压窄到真实宽度的几分之一 —— 那正是「看起来很显著」的来源。

区间宽度的解读边界
------------------
**它衡量的是「如果再抽一次这段历史，均值可能落在哪里」。它不包含
「未来市场结构变化」的不确定性** —— 一个在 2020-2026 上 CI 很窄的因子，
在 2013-2015 可能反号。跨区间的稳健性要看逐年 IC，不是看这个区间。
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_N_BOOT",
    "DEFAULT_SEED",
    "block_bootstrap_ci",
    "ic_confidence_table",
    "moving_block_indices",
    "paired_difference_ci",
]

#: 默认重采样次数。
#:
#: 2000 次是「95% 分位点估计的蒙特卡洛误差 < 0.5% 分位宽」的经验值；
#: 1000 次时尾部估计已有可见抖动，5000 次收益递减（耗时翻倍但区间几乎不动）。
DEFAULT_N_BOOT = 2000

#: 默认随机种子。
#:
#: **固定种子很重要**：同一次分析重跑必须得到同一个区间，否则「这个因子
#: CI 是 [-0.08,-0.05]」这种结论会随重跑漂移。
DEFAULT_SEED = 20260101

#: 判「标准差退化」的相对阈值。与 :mod:`quant1.metrics.performance` 同口径。
MIN_REL = 1e-6


def moving_block_indices(n: int, block: int, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """生成移动块自助法的索引矩阵。

    Args:
        n: 原始序列长度。
        block: 块长度（交易日数）。
        n_boot: 重采样次数。
        rng: 随机数发生器。

    Returns:
        np.ndarray: ``(n_boot, n)`` 的整数索引矩阵；每行是一个重采样序列
        在原始序列上的下标。

    Note:
        ``block`` 会被夹到 ``[1, n]``：块长等于 ``n`` 时等价于「整段重采样」，
        所有重采样序列都等于原序列，区间宽度退化为 0 —— 这是**正确的**
        （样本里只有 1 个独立块时无法估计不确定性），但调用方应意识到这点。
    """
    block = int(max(1, min(block, n)))
    n_blocks = int(np.ceil(n / block))
    # 每个块的起点：0 .. n-block（含）
    starts = rng.integers(0, n - block + 1, size=(n_boot, n_blocks))
    offsets = np.arange(block)
    # (n_boot, n_blocks, block) -> (n_boot, n_blocks*block) -> 截到 n
    return (starts[:, :, None] + offsets[None, None, :]).reshape(n_boot, -1)[:, :n]


# 旧名保留。
_moving_block_indices = moving_block_indices


def block_bootstrap_ci(
    values: pd.Series | np.ndarray,
    block: int,
    *,
    n_boot: int = DEFAULT_N_BOOT,
    alpha: float = 0.05,
    seed: int = DEFAULT_SEED,
    statistic: str = "mean",
) -> tuple[float, float, float]:
    """对序列的均值做块自助法，返回置信区间。

    Args:
        values: IC 序列（或 IC 差值序列）。NaN 会被丢弃。
        block: 块长度（交易日）。对重叠 IC 应取 ``>= freq``。
        n_boot: 重采样次数。
        alpha: 显著性水平；``0.05`` 给 95% 区间。
        seed: 随机种子（固定以保证可复现）。
        statistic: ``"mean"``（默认）或 ``"median"``。

    Returns:
        tuple: ``(下界, 上界, 点估计)``。样本不足（有效点数 < 3）时三者
        均为 ``nan``。

    Raises:
        ValueError: ``statistic`` 不是 ``mean``/``median``。

    Note:
        **有效点数 < 3 时返回全 NaN 而不是给一个假窄的区间。** 2 个点算出的
        「95% 置信区间」看起来完全正常，会被直接采信。
    """
    if statistic not in ("mean", "median"):
        raise ValueError(f"statistic 只能是 'mean' 或 'median'，收到 {statistic!r}")

    if isinstance(values, pd.Series):
        arr = values.to_numpy(dtype=float)
    else:
        arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]

    n = arr.size
    # 少于 3 个点时块自助法几乎没有意义（只有 1~2 个块），直接返回 nan
    # 比给一个假窄的区间更诚实。
    if n < 3:
        return float("nan"), float("nan"), float("nan")

    point = float(np.mean(arr)) if statistic == "mean" else float(np.median(arr))

    rng = np.random.default_rng(seed)
    idx = moving_block_indices(n, block, n_boot, rng)
    samples = arr[idx]
    boot = samples.mean(axis=1) if statistic == "mean" else np.median(samples, axis=1)

    lo = float(np.nanquantile(boot, alpha / 2))
    hi = float(np.nanquantile(boot, 1 - alpha / 2))
    return lo, hi, point


def paired_difference_ci(
    ics_a: pd.Series,
    ics_b: pd.Series,
    block: int,
    *,
    n_boot: int = DEFAULT_N_BOOT,
    alpha: float = 0.05,
    seed: int = DEFAULT_SEED,
) -> tuple[float, float, float]:
    """对两个因子的 IC **差值**做块自助法，判断差异是否显著。

    Args:
        ics_a: 因子 A 的 IC 序列。
        ics_b: 因子 B 的 IC 序列。
        block: 块长度（交易日）。
        n_boot: 重采样次数。
        alpha: 显著性水平。
        seed: 随机种子。

    Returns:
        tuple: ``(差值下界, 差值上界, 差值点估计)``。区间不含 0 即在
        ``alpha`` 水平上显著。

    Note:
        **为什么必须配对**：同一天的 ``IC_a`` 与 ``IC_b`` 面对的是**同一段
        未来收益**，两者的抽样误差高度相关。先各自算区间再比较（或直接
        相减两个均值）会**高估**差异的不确定性；按日期对齐后对差值序列做
        bootstrap 才是正确的。

        两个序列按**索引交集**对齐 —— 缺任何一侧的日期都不参与。
    """
    joined = pd.concat([ics_a.rename("a"), ics_b.rename("b")], axis=1, join="inner")
    diff = (joined["a"] - joined["b"]).dropna()
    return block_bootstrap_ci(diff, block, n_boot=n_boot, alpha=alpha, seed=seed)


def ic_confidence_table(
    ic_series: dict[str, pd.Series] | Sequence[tuple[str, pd.Series]],
    freq: int,
    *,
    block: int | None = None,
    n_boot: int = DEFAULT_N_BOOT,
    alpha: float = 0.05,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """把一批 IC 序列汇总成「带置信区间」的评估表。

    Args:
        ic_series: ``{因子名: IC 序列}``，或 ``[(因子名, IC 序列), ...]``。
        freq: 前向收益窗口。``block`` 缺省时取 ``max(freq, 5)``。
        block: 块长度覆盖值。
        n_boot: 重采样次数。
        alpha: 显著性水平。
        seed: 随机种子。

    Returns:
        pd.DataFrame: 每因子一行，列 ``factor``/``IC``/``CI_low``/``CI_high``/
        ``CI_width``/``显著``/``n``/``IC_IR``；按 ``|IC|`` 降序。

    Note:
        **``显著`` 只回答「与 0 有区别」，不回答「比其他因子强」。**
        比较两个因子要用 :func:`paired_difference_ci` —— 两个都「显著」的
        因子之间差多少，是另一个问题。

        ``block`` 缺省 ``max(freq, 5)``：IC 用 ``freq`` 日前向收益算时，
        相邻 ``freq`` 天的 IC 共享未来收益。取小于 ``freq`` 的块长会低估
        相关性、压窄区间。
    """
    items = list(ic_series.items()) if isinstance(ic_series, dict) else list(ic_series)
    blk = int(block if block is not None else max(int(freq), 5))

    rows: list[dict[str, object]] = []
    for name, series in items:
        lo, hi, point = block_bootstrap_ci(series, blk, n_boot=n_boot, alpha=alpha, seed=seed)
        valid = series.dropna() if isinstance(series, pd.Series) else pd.Series(series).dropna()
        n = int(len(valid))
        std = float(valid.std(ddof=1)) if n > 1 else float("nan")
        # 标准差相对量级保护：恒定 IC 序列的浮点噪声会让 IR 变成天文数字
        scale = abs(float(valid.mean())) if n else 0.0
        ir = point / std if np.isfinite(std) and std > max(scale * MIN_REL, 0.0) else float("nan")
        rows.append(
            {
                "factor": name,
                "IC": point,
                "CI_low": lo,
                "CI_high": hi,
                "CI_width": hi - lo if np.isfinite(lo) and np.isfinite(hi) else float("nan"),
                "显著": bool(np.isfinite(lo) and np.isfinite(hi) and (lo > 0 or hi < 0)),
                "n": n,
                "IC_IR": ir,
            }
        )

    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    frame["abs_IC"] = frame["IC"].abs()
    return frame.sort_values("abs_IC", ascending=False).drop(columns=["abs_IC"]).reset_index(drop=True)
