"""按股票代码分组的滚动算子（全项目唯一实现）。

从旧项目 ``factors/factor_calc.py``（1240 行）中的分组内核部分迁移。

**为什么集中在这里**：这批函数原住在 ``scripts/factor_zoo.py``，后来搬到
``factor_calc.py`` 因为看板的因子计算也要用同样的窗口语义 —— 两处各写一份
必然分叉（本项目已在 ``_safe_ratio`` / ``_keep_predicate`` / ``_pe_predicate``
上踩过三次）。

统一约定
--------
输入是「一列值 + 每行的股票代码」，**不认 Panel**。代码必须已按
``code``/``date`` 排好序 —— 所有实现都靠 :func:`group_bounds` 切连续段。

前缀和为什么能逐位相等
----------------------
窗口和是两个前缀和相减，而 pandas 的滚动求和也是逐项累加 —— 两者都是
IEEE-754 双精度加法，在这个量级下顺序差异不产生可观测误差。实测
1942×255 与 pandas 完全一致。

**但这只对「求和/均值」成立。** ``std`` 走 ``E[x²] − E[x]²`` 会有灾难性
抵消（实测最大差 3.6e-8），所以本模块的滚动标准差走 pandas，
不用前缀和。
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

__all__ = [
    "group_bounds",
    "group_shift",
    "group_codes_int",
    "past_return",
    "pct_change_by_code",
    "rolling_max_by_code",
    "rolling_maxdd",
    "rolling_mean_by_code",
    "rolling_mean_multi",
    "rolling_min_by_code",
    "rolling_skew",
    "rolling_std_by_code",
    "scatter_groupby_rolling",
]

#: 判「窗口有效」的最小观测数下限（偏度需要至少 3 个）。
MIN_OBS_SKEW = 3

#: 滚动回撤的分块行数。
#:
#: 128 × 250 × 8B = 256KB，能留在 L2 缓存里。大块（8000 行 = 16MB）会退化成
#: 内存带宽受限，实测 9.7s vs 6.7s。
MAXDD_CHUNK = 128


def as_index_array(values: np.ndarray) -> np.ndarray:
    """把行号/列号压缩成 ``int32``，避免为全市场长表多占一倍内存。

    Args:
        values: 非负下标或 ``-1`` 缺失标记（``pd.factorize`` 的编码）。

    Returns:
        np.ndarray: 能放进 ``int32`` 时返回 ``int32``，否则退回 ``np.intp``。

    Note:
        真实行情行数远小于 ``2**31``，正常路径都是 ``int32``。
    """
    if values.size and int(values.max()) > np.iinfo(np.int32).max:
        return values.astype(np.intp, copy=False)
    return values.astype(np.int32, copy=False)


def group_codes_int(frame: pd.DataFrame) -> np.ndarray:
    """把 ``code`` 列编码成连续整数数组，供分组计算复用。

    Args:
        frame: 含 ``code`` 列的长表（已按 code 排序）。

    Returns:
        np.ndarray: 与 ``frame`` 等长的整数编码；**同一 code 的值相同**，
        相邻行比较即可判断分组边界。

    Note:
        **为什么需要它**：``code`` 在全市场是 ``ArrowStringArray``，
        ``to_numpy()`` 每次复制成 object 数组（383 万行 **159ms**），而
        :func:`group_bounds` 对 object 数组做 ``!=`` 又是逐元素 Python 比较
        （**211ms**）。一个 ``build_factor_dataframe`` 里有 8 个因子函数各用
        一次，合计近 3 秒。

        编码用 ``pd.factorize(sort=False)``：**不排序**是关键 —— 只要相邻
        同 code 的编码相同，分组边界就正确，而 ``sort=True`` 会多花时间。
    """
    codes, _ = pd.factorize(frame["code"], sort=False)
    return as_index_array(codes)


# 旧名保留。
_group_codes_int = group_codes_int


def group_bounds(codes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """返回按 ``codes`` 连续分块的分组起止下标。

    Args:
        codes: 每行的股票代码。**优先传整数编码**（:func:`group_codes_int`）
            —— object/arrow 数组的 ``!=`` 是逐元素 Python 比较，
            全市场实测 211ms vs 整数编码 **5.2ms（40x）**。

    Returns:
        tuple: ``(starts, ends)``，左闭右开。

    Note:
        前提：数据已按 code 排序，同一 code 的行**连续**。这是下面所有
        前缀和快路径的正确性基础。

        空输入返回两个空数组，**不是 ``[0]``/``[0]``** —— 后者会让调用方
        以为存在一个长度为 0 的分组，白白跑一轮循环。
    """
    if len(codes) == 0:
        return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.intp)
    changed = np.r_[True, codes[1:] != codes[:-1]]
    starts = np.flatnonzero(changed)
    ends = np.r_[starts[1:], len(codes)]
    return starts, ends


def _prefix_stats(segment: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """算「求和」与「计数」两条前缀和（缺失值分别填 0 / 不计数）。

    Args:
        segment: 一段连续的同股票数据。

    Returns:
        tuple: ``(cumsum, cumcnt)``，长度都是 ``len(segment)+1``。

    Note:
        求和用 ``fillna(0)``、计数用 ``notna`` —— 与 pandas 的
        ``rolling.mean`` 语义一致：窗口内**非缺失**观测数不足
        ``min_periods`` 时整格为 NaN。
    """
    n = len(segment)
    observed = np.isfinite(segment)
    cumsum = np.zeros(n + 1)
    np.cumsum(np.where(observed, segment, 0.0), out=cumsum[1:])
    cumcnt = np.zeros(n + 1)
    np.cumsum(observed, out=cumcnt[1:])
    return cumsum, cumcnt


def rolling_mean_by_code(values: np.ndarray, codes: np.ndarray, period: int, min_periods: int = 1) -> np.ndarray:
    """按股票分组算滚动均值（前缀和实现）。

    Args:
        values: 输入序列，可含 NaN。
        codes: 与 ``values`` 同序的代码。
        period: 窗口长度（行数）。
        min_periods: 窗口内最少**非缺失观测数**，不足则输出 NaN。

    Returns:
        np.ndarray: 滚动均值。

    Note:
        ``groupby().rolling().mean()`` 要为每个组、每次调用重建窗口索引器
        （实测 255 只 × 4 个周期 = 上千次 ``get_window_bounds`` 调用，每次
        都做一遍 ``arange``/``clip``/``take``）。前缀和把窗口和变成两次减法。
    """
    out = np.full(len(values), np.nan)
    starts, ends = group_bounds(codes)
    for start, end in zip(starts, ends, strict=True):
        n = end - start
        if n == 0:
            continue
        cumsum, cumcnt = _prefix_stats(values[start:end])
        hi = np.arange(1, n + 1)
        lo = np.maximum(0, hi - period)
        counts = cumcnt[hi] - cumcnt[lo]
        with np.errstate(divide="ignore", invalid="ignore"):
            res = (cumsum[hi] - cumsum[lo]) / counts
        res[counts < min_periods] = np.nan
        out[start:end] = res
    return out


def rolling_mean_multi(values: np.ndarray, codes: np.ndarray, periods: Sequence[int]) -> list[np.ndarray]:
    """一次分组遍历算出多个周期的滚动均值。

    Args:
        values: 输入序列（缺失值应已填 0）。
        codes: 与 ``values`` 同序的代码。
        periods: 各周期（行数）。``min_periods`` 取周期本身，与
            ``rolling(window=p, min_periods=p)`` 一致。

    Returns:
        list[np.ndarray]: 与 ``periods`` 一一对应的滚动均值序列。

    Note:
        ``bbic`` 要 (3, 6, 12, 24) 四个周期。逐个调
        :func:`rolling_mean_by_code` 会对 255 个组遍历 4 遍，每遍都重建一次
        ``cumsum`` 和 ``arange``；合并后前缀和只算一次。实测
        **0.082s → 0.032s（2.5x）**，每个周期的结果与单独调用**逐位相等**。
    """
    starts, ends = group_bounds(codes)
    outs = [np.full(len(values), np.nan) for _ in periods]
    for start, end in zip(starts, ends, strict=True):
        n = end - start
        if n == 0:
            continue
        cumsum, cumcnt = _prefix_stats(values[start:end])
        hi = np.arange(1, n + 1)
        for period, out in zip(periods, outs, strict=True):
            lo = np.maximum(0, hi - period)
            counts = cumcnt[hi] - cumcnt[lo]
            with np.errstate(divide="ignore", invalid="ignore"):
                out[start:end] = np.where(counts >= period, (cumsum[hi] - cumsum[lo]) / counts, np.nan)
    return outs


# 旧名保留。
_group_rolling_mean = rolling_mean_by_code
_group_rolling_mean_multi = rolling_mean_multi


def scatter_groupby_rolling(result: pd.Series, n_rows: int | None = None) -> np.ndarray:
    """把 ``groupby().rolling()`` 的多层索引结果摊回「与输入同序」的数组。

    Args:
        result: ``groupby(..., sort=False).rolling(...)`` 的返回值，
            索引为 ``(group_key, 原始位置)``。
        n_rows: 原始行数。``None`` 时用 ``len(result)``。

    Returns:
        np.ndarray: 长度 ``n_rows`` 的 float 数组，缺失处为 NaN。

    Raises:
        ValueError: 位置索引越界（``result`` 不是整数位置索引）。

    Note:
        **不能用 ``result.to_numpy().reshape(-1, n)``** —— 组内长度不等，
        只有取回位置层才能正确摊平。

        **``n_rows`` 必须显式传，或保证 ``len(result) == n_rows``。**
        部分 pandas 操作（``xs`` 取二维切片、``unstack`` 后的列选择）
        会让位置层的类型变成 **object 或 float** —— 那时 ``out[pos]``
        会抛 ``IndexError: arrays used as indices must be of integer (or
        boolean) type``，而报错信息完全看不出问题在索引类型上。

        实测踩过：``groupby().rolling().corr().xs("y", level=-1)["x"]``
        的位置层是 object 数组（内容仍是整数），直接索引就崩。
    """
    pos = result.index.get_level_values(-1).to_numpy()
    # 位置层可能是 object/float，先转成整数索引。
    try:
        pos = pos.astype(np.intp, copy=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"scatter_groupby_rolling 需要整数位置索引，收到 dtype={pos.dtype}") from exc
    size = n_rows if n_rows is not None else len(result)
    if size == 0:
        return np.empty(0, dtype=float)
    if pos.size and (pos.min() < 0 or pos.max() >= size):
        raise ValueError(f"位置索引越界：{pos.min()}..{pos.max()} 超出 0..{size - 1}（n_rows={size}）")
    out = np.full(size, np.nan)
    out[pos] = result.to_numpy(dtype=float)
    return out


# 旧名保留。
_scatter_groupby_rolling = scatter_groupby_rolling


def rolling_std_by_code(values: np.ndarray, codes: np.ndarray, period: int, min_periods: int = 1) -> np.ndarray:
    """按股票分组算滚动标准差（**总体**标准差，``ddof=0``）。

    Args:
        values: 输入序列。
        codes: 与 ``values`` 同序的代码。
        period: 窗口长度。
        min_periods: 窗口内最少**非缺失观测数**，不足则输出 NaN。

    Returns:
        np.ndarray: 滚动标准差。

    Note:
        用 pandas 的 ``groupby().rolling()`` 逐窗口计算，**不用**
        ``E[x²] − E[x]²``（那个式子在收益率量级 1e-2 上会灾难性抵消），
        **也不能**「先滚动均值再滚动平方偏差」—— 后者混入窗口外的点，
        不是窗口内标准差。

        实测（800 只 × 3000 行，period=250）：本实现 0.12s，旧的两次滚动
        均值实现 0.52s，且结果在真实量级上与 ``pandas.rolling`` 逐位一致。
    """
    series = pd.Series(values, dtype=float)
    result = series.groupby(codes, sort=False).rolling(period, min_periods=min_periods).std(ddof=0)
    return scatter_groupby_rolling(result)


def _rolling_extreme_by_code(
    values: np.ndarray,
    codes: np.ndarray,
    period: int,
    min_periods: int,
    want_min: bool,
) -> np.ndarray:
    """滚动极值的统一实现（走 pandas ``groupby().rolling()``）。

    Args:
        values: 输入序列。
        codes: 与 ``values`` 同序的代码。
        period: 窗口长度。
        min_periods: 最少非缺失观测数。
        want_min: ``True`` 取最小，``False`` 取最大。

    Returns:
        np.ndarray: 滚动极值。

    Raises:
        ValueError: ``period < 1``。

    Note:
        旧实现用 Python ``deque`` 维护单调队列，每行都要做几次比较 +
        ``append`` + ``popleft``。全市场 594 万行 × 2 次调用（250 日最高/最低）
        实测 **16.8s**，占 ``build_candidates`` 总时间的 40%。

        pandas 走 C 实现，同一份数据 **0.69s vs 4.85s（7 倍）**，且结果与
        deque 版**逐位相同**（有限值 ``atol=0`` 相等、NaN 位置完全一致）。

        ``min_periods`` 语义两边一致：pandas 的 rolling 按**非缺失**观测数
        计数，与旧实现的前缀和口径相同。
    """
    if period < 1:
        raise ValueError(f"period 至少为 1，当前 {period}")
    if len(values) == 0:
        return np.empty(0, dtype=float)
    # ``factorize(sort=False)`` 保留首次出现顺序，避免对 594 万个字符串排序。
    # 分组键只用于切窗口，具体取值无关。
    frame = pd.DataFrame({"g": pd.factorize(codes, sort=False)[0], "v": values})
    rolled = frame.groupby("g", sort=False)["v"].rolling(period, min_periods=min_periods)
    result = rolled.min() if want_min else rolled.max()
    return scatter_groupby_rolling(result)


def rolling_min_by_code(values: np.ndarray, codes: np.ndarray, period: int, min_periods: int = 1) -> np.ndarray:
    """按股票分组算滚动最小值。

    Args:
        values: 输入序列，可含 NaN。
        codes: 与 ``values`` 同序的代码。
        period: 窗口长度。
        min_periods: 最少非缺失观测数。

    Returns:
        np.ndarray: 滚动最小值。
    """
    return _rolling_extreme_by_code(values, codes, period, min_periods, want_min=True)


def rolling_max_by_code(values: np.ndarray, codes: np.ndarray, period: int, min_periods: int = 1) -> np.ndarray:
    """按股票分组算滚动最大值。

    Args:
        values: 输入序列，可含 NaN。
        codes: 与 ``values`` 同序的代码。
        period: 窗口长度。
        min_periods: 最少非缺失观测数。

    Returns:
        np.ndarray: 滚动最大值。
    """
    return _rolling_extreme_by_code(values, codes, period, min_periods, want_min=False)


def pct_change_by_code(values: np.ndarray, codes: np.ndarray) -> np.ndarray:
    """按股票分组算简单收益率（每组首行 NaN）。

    Args:
        values: 价格或量序列。
        codes: 与 ``values`` 同序的代码。

    Returns:
        np.ndarray: 收益率数组，每组首行为 NaN。

    Note:
        前值为 0 时给 NaN 而不是 ``inf`` —— ``inf`` 会一路传到排序与 IC，
        而「某天价格为 0」通常是数据错误，不该被当成最大涨幅。
    """
    out = np.full(len(values), np.nan)
    starts, ends = group_bounds(codes)
    for start, end in zip(starts, ends, strict=True):
        seg = values[start:end]
        if len(seg) > 1:
            prev = seg[:-1]
            with np.errstate(divide="ignore", invalid="ignore"):
                out[start + 1 : end] = np.where(prev != 0, seg[1:] / prev - 1.0, np.nan)
    return out


def group_shift(values: np.ndarray, codes: np.ndarray, periods: int) -> np.ndarray:
    """按股票分组做滞后位移，每组前 ``periods`` 行为 NaN。

    Args:
        values: 输入序列。
        codes: 与 ``values`` 同序的代码。
        periods: 滞后行数（正数表示取过去）。

    Returns:
        np.ndarray: 位移后的数组。

    Note:
        用于替代全局 ``np.roll`` —— 后者会把上一只股票的数据接到下一只的
        开头，于是每只股票的第一行拿到的都是**别的股票**的最后一行。
    """
    out = np.full(len(values), np.nan)
    starts, ends = group_bounds(codes)
    for start, end in zip(starts, ends, strict=True):
        if end - start > periods:
            out[start + periods : end] = values[start : end - periods]
    return out


# 旧名保留。
_group_shift = group_shift


def past_return(close: np.ndarray, codes: np.ndarray, window: int) -> np.ndarray:
    """过去 ``window`` 日收益（**不含当日**，避免用未来数据）。

    Args:
        close: 收盘价。
        codes: 与 ``close`` 同序的代码。
        window: 回看窗口。

    Returns:
        np.ndarray: 收益率；每组前 ``window`` 行为 NaN。
    """
    out = np.full(len(close), np.nan)
    starts, ends = group_bounds(codes)
    for start, end in zip(starts, ends, strict=True):
        n = end - start
        if n <= window:
            continue
        out[start + window : end] = close[start + window : end] / close[start : end - window] - 1.0
    return out


# 旧名保留。
_past_return = past_return


def rolling_skew(values: np.ndarray, codes: np.ndarray, period: int) -> np.ndarray:
    """按股票分组算滚动偏度（**总体**口径，即 ``scipy.stats.skew(bias=True)``）。

    Args:
        values: 输入序列。
        codes: 与 ``values`` 同序的代码。
        period: 窗口长度。

    Returns:
        np.ndarray: 滚动偏度。

    Note:
        用 pandas 的 ``Rolling.skew``（内部是修正样本偏度 G1）再换算回
        总体偏度：

        .. code-block:: text

            G1 = sqrt(n(n-1)) / (n-2) * g1   =>   g1 = G1 * (n-2) / sqrt(n(n-1))

        旧的「滚动均值 + 滚动二阶/三阶矩」实现混入窗口外的点，
        与窗口内偏度不等价。

        ``min_periods`` 必须**同时**满足两个约束：至少 3 个观测（样本偏度在
        n<3 时无定义），且不超过窗口长度 —— 否则 pandas 直接抛
        ``ValueError: min_periods must be <= window``（period=4 时曾踩过）。
    """
    min_periods = max(MIN_OBS_SKEW, min(period, max(5, period // 4)))
    series = pd.Series(values, dtype=float)
    grouped = series.groupby(codes, sort=False)
    g1 = grouped.rolling(period, min_periods=min_periods).skew()
    n = grouped.rolling(period, min_periods=min_periods).count().to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = g1.to_numpy(dtype=float) * (n - 2.0) / np.sqrt(n * (n - 1.0))
    out[n < MIN_OBS_SKEW] = np.nan
    return out


# 旧名保留。
_rolling_skew = rolling_skew


def rolling_maxdd(close: np.ndarray, codes: np.ndarray, period: int, min_periods: int = 20) -> np.ndarray:
    """按股票分组算**窗口内**的最大回撤（负数，越接近 0 越好）。

    Args:
        close: 收盘价（后复权）。
        codes: 与 ``close`` 同序的代码。
        period: 窗口长度。
        min_periods: 窗口内最少非缺失观测数。

    Returns:
        np.ndarray: 滚动最大回撤。

    Note:
        **回撤必须逐窗口重算**：窗口内的累计最高点只能来自窗口自己。旧实现
        先算全历史 ``cummax`` 再切窗口，于是 2008 年的高点会一直压住 2024 年
        任何窗口的回撤，而且窗口不满时直接跳过（首段全是 NaN）。

        成本是 O(n × period)：全市场 594 万行 × 250 窗口。这里做了三处优化，
        把实测 17.6s 降到 **8.0s**，且与旧实现**逐位一致**（0 个元素不同）：

        1. **用 ``fmax.accumulate`` / ``fmin.reduce``** 代替 ``nanmax`` 语义。
           两者把 NaN 当作 ``-inf``/``+inf``，天然跳过缺失值，省掉了
           ``np.where(valid, block, 0.0)`` 与 ``np.where(valid, ..., nan)``
           两次物化 —— 每块都要额外读写 ``n × period`` 个元素。
        2. **小分块（:data:`MAXDD_CHUNK` = 128）** 让窗口矩阵留在 L2 缓存。
        3. **满窗后不再数有效值。** 窗口长 ``period``（250）而
           ``min_periods`` 只有 20 —— 只要窗口内**无** NaN，有效数就是
           ``period``，必然达标。因此段内无 NaN 时只有前 ``period-1`` 行
           （窗口还没满）需要数。实测 9.9s → **8.0s**。

        也试过把窗口矩阵换成 float32（降到 6.2s），但会引入 4.5e-8 的误差，
        破坏「与旧实现逐位一致」这个可用于回归锚点的性质 —— 不值得。
    """
    out = np.full(len(close), np.nan)
    starts, ends = group_bounds(codes)
    pad = np.full(period - 1, np.nan)
    for start, end in zip(starts, ends, strict=True):
        seg = close[start:end]
        n = end - start
        if n < min_periods:
            continue
        ext = np.concatenate([pad, seg])
        windows = np.lib.stride_tricks.sliding_window_view(ext, period)
        # ``min_periods > period`` 时「满窗即达标」不成立（永远凑不够），
        # 快路径必须关掉 —— 否则会多出一批值。
        clean = min_periods <= period and not np.isnan(seg).any()
        head_end = period - 1 if clean else n
        res = np.empty(n)
        for a in range(0, n, MAXDD_CHUNK):
            b = min(n, a + MAXDD_CHUNK)
            block = windows[a:b]
            # fmax 把 NaN 当 -inf：窗口内的累计最高点自动跳过缺失值。
            running_max = np.fmax.accumulate(block, axis=1)
            with np.errstate(divide="ignore", invalid="ignore"):
                part = np.fmin.reduce(block / running_max, axis=1) - 1.0
            if a < head_end:
                count = np.isfinite(block).sum(axis=1)
                part[count < min_periods] = np.nan
            res[a:b] = part
        out[start:end] = res
    return out


# 旧名保留。
_rolling_maxdd = rolling_maxdd
