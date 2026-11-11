"""101 Formulaic Alphas 的算子层（宽表矩阵形式）。

从旧项目 ``factors/formula_ops.py``（434 行）迁移。

为什么是宽表而不是 Expression
------------------------------
:mod:`quant1.core.expression` 是**长表面板**上的表达式树（``DataView`` +
``groupby code``），适合「一次算一个因子、结果存回长表」。

而 101 个 alpha 的每个算子都是**截面**操作（``rank`` 在每行内跨股票排序、
``indneutralize`` 按行业分组去均值），宽表（index=date, columns=code）
天然匹配这个语义。用长表表达会有大量 ``pivot``/``unpivot`` 开销。

所以两套并存、各管一段：
* 长表 Expression → 因子库（``quant1.factors.library`` 的 36 个）
* 宽表算子（本模块）→ 101 个公式 alpha

旧项目的 5 个关键语义（全部保留，都是实测出来的）
------------------------------------------------
1. **``rank`` 是分位秩（0~1）而不是 1..N。** 论文只写 ``rank(x)``，未规定
   基准；多数 alpha 的常数项（``-0.5``、``*20``）按 0~1 设计才量纲合理。
2. **``inf`` 必须当缺失。** 内核会把 ``inf`` 当有效值排序，但数学上没有
   秩序可言。实测 ``Alpha#84`` 的 ``|x|^delta`` 会溢出 308 个 ``inf``，
   若不清掉会被排成第 1 名，且分位最大值达 **1.0188 > 1**。
3. **``safe_div`` 分母为 0 转 NaN。** 直接用 ``/`` 会得到 ``inf``，而
   ``inf`` 进 ``rank`` 会污染整行截面。
4. **``window`` 是 ``max(1, floor(d))``。** 论文有 ``4.16783`` 这种小数窗口。
5. **``indneutralize`` 里行业缺失的股票自成一组**，不丢弃 —— 丢弃会让它们
   逃过中性化，等于给了它们一个未解释的暴露。
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

#: 分母的绝对下限。小于它的分母视为 0（避免 1e-320 这种怪值产生巨大商）。
DENOM_EPS = 1e-12


def window(d: float) -> int:
    """把论文里的「天数」转成整数窗口。

    Args:
        d: 论文参数（可能是 ``4.16783`` 这种小数）。

    Returns:
        int: ``max(1, floor(d))``。
    """
    return max(1, int(math.floor(float(d))))


# ===========================================================================
# 截面算子（axis=1）
# ===========================================================================


def rank(x: pd.DataFrame) -> pd.DataFrame:
    """截面秩：每行内跨股票的**分位秩**（0~1）。

    Args:
        x: 宽表。

    Returns:
        pd.DataFrame: 与 ``x.rank(axis=1, pct=True)`` 语义一致；NaN 保持 NaN。

    Note:
        **``inf`` 必须当缺失。** 用 ``np.isfinite`` 过滤而不是只挡 ``NaN``
        —— 实测 ``Alpha#84`` 会产生 308 个 ``inf``，若不清理会被排成第 1 名，
        分位最大值达 1.0188（> 1，违背分位的定义）。
    """
    values = x.to_numpy(dtype=float)
    values = np.where(np.isfinite(values), values, np.nan)
    frame = pd.DataFrame(values, index=x.index, columns=x.columns)
    return frame.rank(axis=1, pct=True)


def scale(x: pd.DataFrame, a: float = 1.0) -> pd.DataFrame:
    """按行缩放使 ``sum(abs(x)) = a``（论文 A.2）。

    Args:
        x: 宽表。
        a: 目标绝对值和。

    Returns:
        pd.DataFrame: 缩放结果；整行绝对值和为 0 时返回 NaN（不能除 0）。
    """
    denom = x.abs().sum(axis=1, skipna=True)
    return x.div(denom.replace(0.0, np.nan), axis=0) * a


def indneutralize(x: pd.DataFrame, industry: pd.Series) -> pd.DataFrame:
    """行业中性化：在每个（交易日, 行业）组内**去均值**。

    Args:
        x: 宽表（index=date, columns=code）。
        industry: ``code -> 行业编号``；索引需覆盖 ``x.columns``。

    Returns:
        pd.DataFrame: 去均值后的宽表。

    Note:
        **行业缺失的股票自成一组，而不是被丢弃。** 丢弃会让它们逃过中性化，
        等于给了它们一个未解释的暴露。

        实现用 ``groupby(axis=1)`` —— 先按行业把列分组，每组减去组均值。
        行业编号转成字符串再分组，避免 ``NaN`` 被 pandas 从 groupby 里剔除。
    """
    mapping = {}
    for code in x.columns:
        value = industry.get(code)
        mapping[code] = "__missing__" if value is None or pd.isna(value) else str(int(value))
    labels = pd.Series(mapping)
    grouped = x.T.groupby(labels, sort=False)
    centered = grouped.transform(lambda block: block - block.mean(axis=0))
    return centered.T.reindex(columns=x.columns)


# ===========================================================================
# 时序算子（沿 index=date 方向）
# ===========================================================================


def delay(x: pd.DataFrame, d: float) -> pd.DataFrame:
    """``delay(x, d)`` —— 取 d 天前的值（论文 ``Delay``）。

    Args:
        x: 宽表。
        d: 天数（会过 :func:`window`）。

    Returns:
        pd.DataFrame: 滞后结果。
    """
    return x.shift(window(d))


def delta(x: pd.DataFrame, d: float) -> pd.DataFrame:
    """``delta(x, d)`` —— 与 d 天前的差。

    Args:
        x: 宽表。
        d: 天数。

    Returns:
        pd.DataFrame: 差值。
    """
    return x - x.shift(window(d))


def ts_sum(x: pd.DataFrame, d: float) -> pd.DataFrame:
    """``sum(x, d)`` —— 滚动 d 天求和。"""
    return x.rolling(window(d)).sum()


def ts_mean(x: pd.DataFrame, d: float) -> pd.DataFrame:
    """``average(x, d)`` —— 滚动 d 天均值。"""
    return x.rolling(window(d)).mean()


def ts_min(x: pd.DataFrame, d: float) -> pd.DataFrame:
    """``min(x, d)`` —— 滚动 d 天最小。"""
    return x.rolling(window(d)).min()


def ts_max(x: pd.DataFrame, d: float) -> pd.DataFrame:
    """``max(x, d)`` —— 滚动 d 天最大。"""
    return x.rolling(window(d)).max()


def ts_std(x: pd.DataFrame, d: float) -> pd.DataFrame:
    """``stddev(x, d)`` —— 滚动 d 天标准差（``ddof=1``，与论文一致）。"""
    return x.rolling(window(d)).std()


def ts_rank(x: pd.DataFrame, d: float) -> pd.DataFrame:
    """``rank(x, d)`` —— 当前值在过去 d 天里的**时序分位秩**（0~1）。

    Args:
        x: 宽表。
        d: 窗口。

    Returns:
        pd.DataFrame: 每格是在其窗口内的分位位置。

    Note:
        与截面 ``rank`` 不同：这里是**沿时间轴**在窗口内排序。

        **窗口必须完整但允许含 NaN**（与 :func:`ts_argmax` 同一约束）。
        pandas 的 ``rolling().rank()`` 遇到 NaN 会让整格变 NaN，而旧项目的
        numba 内核用有效值排序（``(less + (eq+1)/2) / valid_count``），
        实测两者差 24 个格子。这里按旧语义实现。
    """
    return _rolling_window_batch(x, window(d), _pct_rank_last_batch)


def _rolling_apply_allow_nan(x: pd.DataFrame, w: int, func: Callable[[np.ndarray], float]) -> pd.DataFrame:
    """滚动窗口 apply，**要求窗口完整但允许窗口内含 NaN**。

    Args:
        x: 宽表。
        w: 窗口长度。
        func: 接收长度 ``w`` 的一维数组，返回标量。

    Returns:
        pd.DataFrame: 结果；前 ``w-1`` 行为 NaN。

    Note:
        pandas 的 ``rolling.apply`` 只有两种行为：``min_periods=w`` 时
        「含 NaN 即 NaN」，``min_periods=1`` 时「窗口不完整也算」。
        旧项目的 numba 内核是**第三种**：窗口必须完整（前 w-1 行为 NaN），
        但窗口内有 NaN 时用 ``nanargmax`` 跳过。

        所以只能用「按位置切窗口 + 逐个算」的方式。实现上按列做
        ``sliding_window_view`` 以避免 Python 循环过多。
    """
    values = x.to_numpy(dtype=float)
    n_rows, n_cols = values.shape
    out = np.full((n_rows, n_cols), np.nan)
    if n_rows < w or w <= 0:
        return pd.DataFrame(out, index=x.index, columns=x.columns)
    # (n_rows - w + 1, n_cols, w) 的滑动窗口视图
    windows = np.lib.stride_tricks.sliding_window_view(values, w, axis=0)
    # windows shape: (n_rows - w + 1, n_cols, w)
    flat = windows.reshape(-1, w)
    computed = np.array([func(row) for row in flat], dtype=float)
    out[w - 1 :] = computed.reshape(n_rows - w + 1, n_cols)
    return pd.DataFrame(out, index=x.index, columns=x.columns)


def _rolling_corr_cov(x: pd.DataFrame, y: pd.DataFrame, w: int, want_corr: bool) -> pd.DataFrame:
    """滚动相关 / 协方差，**窗口完整但允许成对 NaN**。

    Args:
        x: 左宽表。
        y: 右宽表（同形状）。
        w: 窗口。
        want_corr: ``True`` 算相关，``False`` 算样本协方差（``ddof=1``）。

    Returns:
        pd.DataFrame: 结果；前 ``w-1`` 行为 NaN。

    Note:
        **必须用「两遍标量循环」而不是 ``np.nanmean``/``np.sum``。**
        旧项目的 numba 内核是：

        1. 第一遍累加 ``s``（成对有效数）、``sx``、``sy``；
        2. 算 ``mx = sx/s``、``my = sy/s``；
        3. 第二遍累加 ``vx``、``vy``、``vxy``；
        4. ``vxy / sqrt(vx*vy)``，要求 ``vx>0 and vy>0``。

        向量化实现（``np.nanmean`` + 广播）的求和顺序不同，会差 1e-16 ——
        本身无害，但**窗口内全是重复值时**（``rank`` 的输出并列极多），
        ``vx`` 可能一边算出 1e-17、一边算出 0，于是「有没有值」判断相反。
        实测 ``Alpha#68`` 因此有 3 个格子 NaN 不一致。
    """
    xv = x.to_numpy(dtype=float)
    yv = y.to_numpy(dtype=float)
    n_rows, n_cols = xv.shape
    out = np.full((n_rows, n_cols), np.nan)
    if n_rows < w or w < 2:
        return pd.DataFrame(out, index=x.index, columns=x.columns)

    # 旧实现是 ``for col: for row: for k`` 三重 Python 循环 —— 每个格子都走
    # 一遍解释器，300 只 × 1180 个窗口 × 10 期 ≈ **350 万次**窗口内迭代，
    # 实测 ``correlation`` 单算子 90.5s（101 个 alpha 里 58 个用它）。
    #
    # 现在把「列 × 窗口」两个轴一起向量化，**只保留 ``k`` 这一层循环**。
    # 这是能保持逐位一致的关键：每个格子的累加次序仍然是
    # ``k = 0 .. w-1``（窗口内由旧到新），只是所有格子同时推进。
    # 若改成 ``cumsum`` 之类的整体求和，求和结合顺序会变，末位会漂 1e-16 ——
    # 而并列极多的窗口里 ``vx`` 可能一侧算出 1e-17、另一侧算出 0，
    # 于是「有没有值」的判断相反（实测 Alpha#68 有 3 个格子 NaN 不一致）。
    wx = np.lib.stride_tricks.sliding_window_view(xv, w, axis=0)
    wy = np.lib.stride_tricks.sliding_window_view(yv, w, axis=0)
    n_win = wx.shape[0]

    valid = np.empty(wx.shape, dtype=bool)
    s_cnt = np.zeros((n_win, n_cols), dtype=np.float64)
    sx = np.zeros((n_win, n_cols), dtype=np.float64)
    sy = np.zeros((n_win, n_cols), dtype=np.float64)
    for k in range(w):
        a = wx[:, :, k]
        b = wy[:, :, k]
        pair = np.isfinite(a) & np.isfinite(b)
        valid[:, :, k] = pair
        # ``np.add(..., where=pair)`` 与旧代码的 ``if pair: sx += a`` 完全等价：
        # mask 为 False 的格子不参与写入，连 ``+0.0`` 都不做。
        np.add(s_cnt, 1.0, out=s_cnt, where=pair)
        np.add(sx, a, out=sx, where=pair)
        np.add(sy, b, out=sy, where=pair)

    enough = s_cnt >= 2
    mx = np.zeros((n_win, n_cols), dtype=np.float64)
    my = np.zeros((n_win, n_cols), dtype=np.float64)
    np.divide(sx, s_cnt, out=mx, where=enough)
    np.divide(sy, s_cnt, out=my, where=enough)

    vx = np.zeros((n_win, n_cols), dtype=np.float64)
    vy = np.zeros((n_win, n_cols), dtype=np.float64)
    vxy = np.zeros((n_win, n_cols), dtype=np.float64)
    for k in range(w):
        pair = valid[:, :, k]
        da = wx[:, :, k] - mx
        db = wy[:, :, k] - my
        np.add(vx, da * da, out=vx, where=pair)
        np.add(vy, db * db, out=vy, where=pair)
        np.add(vxy, da * db, out=vxy, where=pair)

    with np.errstate(invalid="ignore", divide="ignore"):
        if want_corr:
            ok = enough & (vx > 0) & (vy > 0)
            ratio = np.full((n_win, n_cols), np.nan)
            np.divide(vxy, np.sqrt(vx * vy), out=ratio, where=ok)
            result = ratio
        else:
            ok = enough & (vx > 0) & (vy > 0)
            # 协方差允许某一侧是常数（此时 vxy 也是 0）—— 旧代码里是 elif 分支
            flat_ok = enough & (vx == 0)
            covar = np.full((n_win, n_cols), np.nan)
            np.divide(vxy, s_cnt - 1.0, out=covar, where=ok)
            result = np.where(ok, covar, np.where(flat_ok, 0.0, np.nan))

    out[w - 1 :] = result
    return pd.DataFrame(out, index=x.index, columns=x.columns)


def _pct_rank_last(values: np.ndarray) -> float:
    """窗口内**最后一个值**在窗口内的分位秩（旧项目语义）。

    Args:
        values: 长度 = 窗口的一维数组。

    Returns:
        float: 分位秩；全 NaN 时返回 NaN。

    Note:
        公式来自旧项目：``(less + (eq + 1) * 0.5) / valid_count``，其中
        ``less`` = 严格小于末值的有效个数，``eq`` = 与末值相等的有效个数。
        这是 ``scipy.stats.rankdata('average')`` 归一化后的等价形式，
        但**只对末值**计算（不需要排整窗），所以比 ``rolling().rank()`` 快。

        保留单窗口标量版本：它是 :func:`_rolling_apply_allow_nan` 的通用入口，
        便于逐窗口校验向量化实现（``ts_rank`` 走 :func:`_pct_rank_last_batch`）。
    """
    if np.all(np.isnan(values)):
        return np.nan
    last = values[-1]
    if not np.isfinite(last):
        return np.nan
    valid = values[np.isfinite(values)]
    if valid.size == 0:
        return np.nan
    less = int((valid < last).sum())
    eq = int((valid == last).sum())
    return (less + (eq + 1) * 0.5) / valid.size


def _pct_rank_last_batch(windows: np.ndarray) -> np.ndarray:
    """整块算「末值在窗口内的分位秩」（:func:`_pct_rank_last` 的批量版）。

    Args:
        windows: ``(n_win, w)`` 的窗口矩阵（每行一个窗口，最后一列是当前值）。

    Returns:
        np.ndarray: 长度 ``n_win``，与逐窗口调 :func:`_pct_rank_last` 逐位相同。

    Note:
        **分母是「窗口内有效值个数」，不是窗口长度** —— 这是旧语义里最容易
        写错的一处：有 NaN 的窗口分母变小，秩可以等于 1。

        逐窗口标量版的判断顺序是「全 NaN -> 末值非有限 -> 有效值为空」，
        这里用等价的三条掩码表达；三者都是 NaN，合并成一个即可。
    """
    finite = np.isfinite(windows)
    n_valid = finite.sum(axis=1)
    last = windows[:, -1]
    has_last = np.isfinite(last)
    # 旧代码先判 ``np.all(np.isnan(values))`` 再判末值。两者都导致 NaN，
    # 所以这里只需要 ``has_last & (n_valid > 0)``。
    ok = has_last & (n_valid > 0)
    last_col = np.where(ok, last, np.nan)
    with np.errstate(invalid="ignore"):
        less = np.count_nonzero(windows < last_col[:, None], axis=1)
        eq = np.count_nonzero(windows == last_col[:, None], axis=1)
    out = np.full(windows.shape[0], np.nan)
    ok_rows = ok
    out[ok_rows] = (less[ok_rows] + (eq[ok_rows] + 1) * 0.5) / n_valid[ok_rows]
    return out


def _argmax_last(values: np.ndarray) -> float:
    """窗口内最大值**距今天数**（``0`` = 今天，``w-1`` = 最早）。"""
    if np.all(np.isnan(values)):
        return np.nan
    return float(len(values) - 1 - np.nanargmax(values))


def _argmin_last(values: np.ndarray) -> float:
    """窗口内最小值**距今天数**（``0`` = 今天，``w-1`` = 最早）。"""
    if np.all(np.isnan(values)):
        return np.nan
    return float(len(values) - 1 - np.nanargmin(values))


def _arg_last_batch(windows: np.ndarray, want_max: bool) -> np.ndarray:
    """整块算「极值距今天数」（``nanargmax``/``nanargmin`` 的批量版）。

    Args:
        windows: ``(n_win, w)`` 的窗口矩阵。
        want_max: ``True`` 找最大值，``False`` 找最小值。

    Returns:
        np.ndarray: 长度 ``n_win``，与逐窗口 ``len-1-np.nanargmax`` 逐位相同。

    Note:
        **并列时取「第一个」** —— ``np.nanargmax`` 的语义是最小下标。
        ``np.argmax`` 对 NaN 会把 NaN 当最大值，所以必须先把 NaN 换成
        ``-inf``（找最大）或 ``+inf``（找最小），再对「全 NaN 行」单独置 NaN。
    """
    finite = np.isfinite(windows)
    any_valid = finite.any(axis=1)
    fill = -np.inf if want_max else np.inf
    filled = np.where(finite, windows, fill)
    idx = np.argmax(filled, axis=1) if want_max else np.argmin(filled, axis=1)
    out = np.full(windows.shape[0], np.nan)
    out[any_valid] = (windows.shape[1] - 1 - idx[any_valid]).astype(np.float64)
    return out


def ts_argmax(x: pd.DataFrame, d: float) -> pd.DataFrame:
    """``ts_argmax(x, d)`` —— 最大值发生在第几天。

    Args:
        x: 宽表。
        d: 窗口。

    Returns:
        pd.DataFrame: ``0`` = 今天，``w-1`` = 最早。

    Note:
        **是「距今天数」不是「1-based 位置」。** 论文的 ``ts_argmax`` 语义
        在 101 alpha 里是「多少天前出现极值」，很多公式直接拿它参与算术
        （如 ``rank(ts_argmax(...))``），基准差 1 会整体偏移。
        实测按 1-based 写会与旧项目**差整整一个窗口长度**。

        两个约束**同时**要满足，缺一个都会与旧项目不一致：

        1. **窗口必须完整**（前 ``w-1`` 行为 NaN）；
        2. **窗口内含 NaN 仍要计算**（用 ``nanargmax`` 跳过）。

        改成整块向量化（:func:`_arg_last_batch`）而不是逐窗口 Python 调用：
        300 只 × 1180 个窗口 = 35.4 万次 ``np.nanargmax``，实测 24.6s。
    """
    w = window(d)
    return _rolling_window_batch(x, w, lambda win: _arg_last_batch(win, want_max=True))


def ts_argmin(x: pd.DataFrame, d: float) -> pd.DataFrame:
    """``ts_argmin(x, d)`` —— 最小值发生在第几天（``0`` = 今天）。"""
    w = window(d)
    return _rolling_window_batch(x, w, lambda win: _arg_last_batch(win, want_max=False))


def _rolling_window_batch(x: pd.DataFrame, w: int, func: Callable[[np.ndarray], np.ndarray]) -> pd.DataFrame:
    """把「逐窗口」算子套到整张宽表上，**按列分批**以控制内存。

    Args:
        x: 宽表。
        w: 窗口。
        func: 接收 ``(n_win, w)`` 窗口矩阵、返回 ``(n_win,)`` 的批量函数。

    Returns:
        pd.DataFrame: 结果；前 ``w-1`` 行为 NaN。

    Note:
        与 :func:`_rolling_apply_allow_nan` 语义完全相同（窗口必须完整、
        窗口内允许 NaN），区别只是把 Python 逐窗口循环换成了批量数组运算。
        分批是为了避免 ``(n_win, w)`` 窗口矩阵在多列时把内存撑爆。
    """
    values = x.to_numpy(dtype=float)
    n_rows, n_cols = values.shape
    out = np.full((n_rows, n_cols), np.nan)
    if n_rows < w or w <= 0 or n_cols == 0:
        return pd.DataFrame(out, index=x.index, columns=x.columns)
    n_win = n_rows - w + 1
    # 每批控制在约 4M 个元素（32MB）以内
    batch = max(1, min(n_cols, 4_000_000 // max(1, n_win * w)))
    for start in range(0, n_cols, batch):
        block = values[:, start : start + batch]
        windows = np.lib.stride_tricks.sliding_window_view(block, w, axis=0)
        # (n_win, n_block, w)：第 1 轴是列、第 2 轴是窗口内位置
        computed = np.empty((n_win, block.shape[1]), dtype=float)
        for j in range(block.shape[1]):
            computed[:, j] = func(windows[:, j, :])
        out[w - 1 :, start : start + batch] = computed
    return pd.DataFrame(out, index=x.index, columns=x.columns)


def ts_product(x: pd.DataFrame, d: float) -> pd.DataFrame:
    """``product(x, d)`` —— 滚动 d 天乘积。

    Note:
        **含 NaN 的窗口整格为 NaN** —— ``np.prod`` 遇到 NaN 就是 NaN，
        与 ``rolling(w).apply(np.prod)`` 的 ``min_periods=w`` 行为一致。

        改成整块向量化（``np.prod(..., axis=2)``）：300 只 × 1180 个窗口
        的 Python 调用实测 3.7s。乘法在 IEEE-754 下**可交换但不可结合**，
        ``np.prod`` 走的是成对归约，与逐窗口 ``np.prod`` 的顺序**相同**
        （两者都是对同一长度窗口调同一个归约），逐位一致已由基线验证。
    """
    w = window(d)
    return _rolling_window_batch(x, w, lambda win: np.prod(win, axis=1))


def decay_linear(x: pd.DataFrame, d: float) -> pd.DataFrame:
    """``decay_linear(x, d)`` —— 线性衰减加权均值（论文 A.1）。

    Args:
        x: 宽表。
        d: 窗口。

    Returns:
        pd.DataFrame: 权重为 ``d, d-1, ..., 1``（最近的权重最大）的加权均值，
        再除以 ``d(d+1)/2`` 归一化。
    """
    w = window(d)
    # **不要提前归一化权重。** 旧版 numba 内核是「拿到整数权重 1..w，
    # 累加 Σv·k 与 Σk，最后再除」；若先把权重除以总和，每项的浮点值就变了，
    # 结果差 3.3e-16 —— 这点差异本身无害，但下游 ``rank`` 会把两个几乎相等的
    # 值排出不同名次，实测 Alpha#31 因此差 0.04（正好是 1/25 的名次步长）。
    weights = np.arange(1, w + 1, dtype=float)
    min_valid = max(1, w // 2)

    def _weighted_batch(windows: np.ndarray) -> np.ndarray:
        """整块算「按可用点重新归一化的线性衰减加权均值」。

        Note:
            **要求有效点 >= w//2**，否则返回 NaN。这条阈值是旧项目实测
            得出来的：真实面板约 2% 停牌，严格版（有 NaN 就整块 NaN）会让
            长窗口因子几乎全空 —— 实测 ``Alpha#97``（窗口 20.45 天）覆盖率
            只有 5.26%，等于把因子废掉。全有效时两种实现逐位一致。

            **逐 ``k`` 推进而不是 ``windows @ weights``。** BLAS 的点积求和
            顺序与标量循环不同，会产生 1e-16 级差异；而下游 ``rank`` 会把
            「两个几乎相等的值」排出不同名次 —— 实测 Alpha#31 因此差 0.04
            （正好是 1/25 的名次步长），8 个 alpha 受影响。
        """
        mask = np.isfinite(windows)
        total = np.zeros(windows.shape[0], dtype=np.float64)
        wsum = np.zeros(windows.shape[0], dtype=np.float64)
        for k in range(w):
            mk = mask[:, k]
            np.add(total, windows[:, k] * weights[k], out=total, where=mk)
            np.add(wsum, weights[k], out=wsum, where=mk)
        n_valid = mask.sum(axis=1)
        out = np.full(windows.shape[0], np.nan)
        ok = (n_valid >= min_valid) & (wsum > 0)
        np.divide(total, wsum, out=out, where=ok)
        return out

    return _rolling_window_batch(x, w, _weighted_batch)


def correlation(x: pd.DataFrame, y: pd.DataFrame, d: float) -> pd.DataFrame:
    """``correlation(x, y, d)`` —— 滚动 d 天 Pearson 相关。

    Note:
        窗口完整但允许 NaN（成对的 NaN 会被跳过）—— 与旧项目 numba 内核
        一致。pandas 默认「含 NaN 即 NaN」会少算 24 个格子。
    """
    return _rolling_corr_cov(x, y, window(d), want_corr=True)


def covariance(x: pd.DataFrame, y: pd.DataFrame, d: float) -> pd.DataFrame:
    """``covariance(x, y, d)`` —— 滚动 d 天样本协方差（``ddof=1``）。

    Note:
        窗口完整但允许 NaN —— 与旧项目 numba 内核一致。
    """
    return _rolling_corr_cov(x, y, window(d), want_corr=False)


# ===========================================================================
# 安全算术
# ===========================================================================


def safe_div(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    """逐元素相除；分母为 0 或非有限时返回 NaN。

    Args:
        a: 分子。
        b: 分母。

    Returns:
        pd.DataFrame: 商。

    Note:
        论文里大量 ``close / (high - low)``、``volume / adv20``。直接用 ``/``
        会得到 ``inf``，而 ``inf`` 进 ``rank`` 会被当成有效值参与排序，
        污染整行截面。
    """
    denom = b.where(np.isfinite(b) & (b.abs() > DENOM_EPS))
    return a / denom


def signed_power(x: pd.DataFrame, a: Any) -> pd.DataFrame:
    """``sign(x) * |x|^a``（论文 ``SignedPower``）。

    Args:
        x: 底数。
        a: 指数，常数或同形状面板。

    Returns:
        pd.DataFrame: 结果；溢出成 ``inf`` 时为 NaN。

    Note:
        **必须在对数域算。** ``Alpha#84`` 的指数是 ``delta(close, 4.96796)``，
        实测取值 ±6800；直接算 ``|x|^6800`` 会溢出成 ``inf``（实测 308 个
        inf、有限值最大 5.9e307），而 ``inf`` 会被下游 ``rank`` 当成有效值
        排到第 1 名，让分位超过 1.0。

        对数域：``sign(x) * exp(a * log|x|)``。溢出/下溢的结果（``inf``/``0``）
        在数学上正确，但 ``inf`` 对排序无意义，统一转成 ``NaN``。
        ``x == 0`` 单独处理：正指数得 0，非正指数无定义（NaN）。
    """
    absx = x.abs()
    if isinstance(a, pd.DataFrame):
        av = absx.to_numpy(dtype=float)
        aexp = a.reindex_like(absx).to_numpy(dtype=float)
        positive = av > 0
        with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
            log_term = np.where(positive, np.log(np.where(positive, av, 1.0)) * aexp, 0.0)
            magnitude = np.exp(log_term)
        # x == 0: 正指数 -> 0，非正指数 -> NaN
        zero_mask = av == 0
        magnitude = np.where(zero_mask & (aexp > 0), 0.0, magnitude)
        magnitude = np.where(zero_mask & ~(aexp > 0), np.nan, magnitude)
        # 溢出（inf）对排序无意义 -> NaN
        magnitude = np.where(np.isfinite(magnitude), magnitude, np.nan)
        sign = np.sign(x.to_numpy(dtype=float))
        return pd.DataFrame(sign * magnitude, index=x.index, columns=x.columns)

    a_float = float(a)
    if a_float == 0:
        return pd.DataFrame(np.where(np.isfinite(x.to_numpy(dtype=float)), 1.0, np.nan), index=x.index, columns=x.columns)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
        magnitude = np.exp(a_float * np.log(absx.to_numpy(dtype=float)))
    magnitude = np.where(np.isfinite(magnitude), magnitude, np.nan)
    return pd.DataFrame(np.sign(x.to_numpy(dtype=float)) * magnitude, index=x.index, columns=x.columns)


def safe_log(x: pd.DataFrame) -> pd.DataFrame:
    """自然对数；非正数返回 NaN。

    Args:
        x: 宽表。

    Returns:
        pd.DataFrame: 对数。
    """
    return np.log(x.where(x > 0))


def safe_sqrt(x: pd.DataFrame) -> pd.DataFrame:
    """平方根；负数返回 NaN。"""
    return np.sqrt(x.where(x >= 0))


#: 算子注册表：论文里的名字 -> 实现。
#: 供 :mod:`quant1.factors.alphas` 与测试用。
OPS: dict[str, Callable] = {
    "rank": rank,
    "scale": scale,
    "indneutralize": indneutralize,
    "delay": delay,
    "delta": delta,
    "ts_sum": ts_sum,
    "ts_mean": ts_mean,
    "ts_min": ts_min,
    "ts_max": ts_max,
    "ts_std": ts_std,
    "ts_rank": ts_rank,
    "ts_argmax": ts_argmax,
    "ts_argmin": ts_argmin,
    "ts_product": ts_product,
    "decay_linear": decay_linear,
    "correlation": correlation,
    "covariance": covariance,
    "safe_div": safe_div,
    "signed_power": signed_power,
    "log": safe_log,
    "sqrt": safe_sqrt,
}


__all__ = [
    "DENOM_EPS",
    "OPS",
    "correlation",
    "covariance",
    "decay_linear",
    "delay",
    "delta",
    "indneutralize",
    "rank",
    "safe_div",
    "safe_log",
    "safe_sqrt",
    "scale",
    "signed_power",
    "ts_argmax",
    "ts_argmin",
    "ts_max",
    "ts_mean",
    "ts_min",
    "ts_product",
    "ts_rank",
    "ts_std",
    "ts_sum",
    "window",
]
