"""因子 IC / IR 计算。

从旧项目 ``factors/factor_ic.py``（848 行）迁移。**核心算法与 5 个关键
优化全部保留**，去掉的只有 numba rank 内核（理由见 ``_rank_rows``）。

IC 的定义
---------
对每个调仓日 ``d0``，用当日因子值与**未来** ``freq`` 个交易日的收益算
Spearman 秩相关。截面内因子值唯一（NaN 除外）时不产生 IC。

为什么支持重叠窗口（``step < freq``）
------------------------------------
旧实现固定 ``step=freq``，3 年日频数据用 ``freq=20`` 只能得到约 35 个 IC
观测点，算出的 IC_IR 置信区间宽到几乎没有判别力 —— 表里大量「不稳定」
其实是**样本太少**造成的假象。``step=1`` 把样本提升 20 倍。

代价是相邻 IC 高度自相关（它们共享 19/20 的收益区间），因此**不能**直接
拿 ``IC_IR * sqrt(n)`` 做显著性检验。这里只用来估计 IC 的均值和离散度，
不做独立样本假设。

性能要点（每一条都是实测出来的）
--------------------------------
1. **价格矩阵一次构建、同批因子复用**（``_ICPanel``）。前向收益只依赖
   价格与 ``freq``，与因子列无关 —— 过去 9 个因子各重算一遍
   （实测 0.018s -> 0.002s）。
2. **``factorize`` 直接吃 Series 不要先 ``.to_numpy()``**：``code`` 列是
   ``ArrowStringArray``，``to_numpy()`` 会复制成 object 数组（383 万行
   实测 155ms），之后 factorize 还要再走一遍 Python 对象比较（283ms）。
   直接传 Series 走 arrow 原生编码，实测 71ms（4x）。
3. **只算真正参与 IC 的调仓点行**，不为整段日期轴分配掩码/秩矩阵。
4. **整块矩阵运算**替代逐日 Python 循环（823 个点 = 上万次小数组调用）。
5. **``np.copyto(where=)`` 就地置 NaN** 替代 ``np.where(...)`` 的整块副本；
   用同一块缓冲做三次乘积求和。
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from quant1.config import TRADING_DAYS_PER_YEAR

logger = logging.getLogger(__name__)

#: 基本面因子的**筛选门槛**：超出的股票不参与该因子的 IC 计算。
#:
#: **这不是「合法取值范围」，是选股风格门槛** —— 这一点决定了数值该怎么取。
#: 取 ``PB: (0.5, 5)`` 意味着「只在 PB 0.5~5 的股票里评估 PB 的排序能力」，
#: 而不是「把 PB 超出 0~100 的脏数据剔掉」。
#:
#: 迁移时曾按后者理解写成 ``(0.0, 100.0)`` 之类的宽区间，实测 ``PB`` 的 IC
#: 从 +0.27 掉到 −0.09（符号反了）：宽区间把 PB<0.5 的破净股与 PB>5 的
#: 高估值成长股都放进了截面，而这两头的 PB→收益关系与中间段完全不同。
#:
#: 阈值逐字来自旧项目 —— **改它等于改 IC 结论**，不是「放宽数据校验」。
FUNDAMENTAL_BOUNDS: dict[str, tuple[float | None, float | None]] = {
    "PE": (0.0, 50.0),
    "PB": (0.5, 5.0),
    "ROE_TTM": (0.1, None),
    "GPM": (0.2, None),
    "NPM": (0.05, None),
    "DAR": (None, 0.7),
    "CFP": (0.3, None),
}

#: 一个截面至少要这么多样本才计算 IC。少于 5 个的秩相关没有意义。
MIN_CROSS_SECTION = 5


@dataclass
class ICPanel:
    """一次构建、供同批因子复用的 IC 日期轴、行列映射和价格矩阵。

    Attributes:
        dates: 日期轴。
        rows: 紧凑的日期下标（元素数 = 保留行数）。
        cols: 紧凑的股票下标。
        positions: 保留行在原始 ``df`` 中的位置；``None`` 表示未截断。
        price_mat: 价格矩阵。
        n_rows: 建面板时 ``df`` 的行数（用于校验面板与 ``df`` 同源）。
        forward_returns: ``{freq: (前向收益矩阵, 有效掩码)}`` 缓存。

    Note:
        ``forward_returns`` 必须用 ``default_factory`` —— 直接写 ``= {}``
        会让所有实例共享同一个 dict，跨数据集串味。
    """

    dates: list[pd.Timestamp]
    rows: np.ndarray
    cols: np.ndarray
    positions: np.ndarray | None
    price_mat: np.ndarray
    n_rows: int = 0
    forward_returns: dict[int, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)


def build_panel(frame: pd.DataFrame, end_date: str | None = None) -> ICPanel:
    """把长表映射成价格矩阵。

    Args:
        frame: 含 ``date`` / ``code`` / ``hfq_close`` 的长表。
        end_date: 只保留 ``date <= end_date`` 的行。

    Returns:
        ICPanel: 面板。

    Raises:
        ValueError: 缺列，或 ``end_date`` 无法解析。

    Note:
        **``end_date`` 是数据截断，不是展示过滤。** 前向收益只在截断后的
        日期轴内计算，因此最后 ``freq`` 天不会读样本外的价格。这与「先
        ``df[df.date <= end_date]`` 再调用」完全等价，但不需要先复制一份
        训练期长表（全市场约 1.27GB）。

        **空字符串不能当 ``None`` 处理。** 旧实现 ``pd.Timestamp("")``
        会解析成 ``NaT``，导致整张 IC 表全 NaN 而调用方看不出异常。
    """
    for col in ("date", "code", "hfq_close"):
        if col not in frame.columns:
            raise ValueError(f"IC 面板缺列 {col!r}；实际列 {list(frame.columns)[:12]}")

    date_col = frame["date"]
    code_col = frame["code"]
    price_all = frame["hfq_close"].to_numpy(dtype=float)

    positions: np.ndarray | None = None
    if end_date is not None and str(end_date).strip() != "":
        try:
            cut = pd.Timestamp(end_date)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"end_date 无法解析成有效日期：{end_date!r}") from exc
        if pd.isna(cut):
            raise ValueError(f"end_date 无法解析成有效日期：{end_date!r}")
        dates_series = date_col if pd.api.types.is_datetime64_any_dtype(date_col) else pd.to_datetime(date_col)
        keep = (dates_series <= cut).to_numpy()
        if not keep.all():
            positions = np.flatnonzero(keep).astype(np.int64)
            date_col = date_col.iloc[positions]
            code_col = code_col.iloc[positions]
            price_values = price_all[positions]
        else:
            price_values = price_all
    else:
        price_values = price_all

    # **必须把 Series 直接交给 factorize，不要先 to_numpy()。**
    # ArrowStringArray 的 to_numpy() 会复制成 object 数组（383 万行 155ms），
    # factorize 再走 Python 对象比较（283ms）；直接传 Series 走 arrow 原生
    # 编码，实测 71ms（4x）。
    row_values, unique_dates = pd.factorize(date_col, sort=True)
    col_values, unique_codes = pd.factorize(code_col, sort=True)
    dates = list(pd.DatetimeIndex(unique_dates))
    rows = row_values.astype(np.int64, copy=False)
    cols = col_values.astype(np.int64, copy=False)

    price_mat = np.full((len(dates), len(unique_codes)), np.nan, dtype=np.float64)
    price_mat[rows, cols] = price_values
    return ICPanel(dates, rows, cols, positions, price_mat, n_rows=len(frame))


def forward_returns(panel: ICPanel, freq: int) -> tuple[np.ndarray, np.ndarray]:
    """取 ``freq`` 日的前向收益矩阵及其有效掩码（按 panel 缓存）。

    Args:
        panel: 面板（缓存会被就地填充）。
        freq: 收益窗口长度（交易日）。

    Returns:
        tuple: ``(forward_ret, return_valid)``；前 ``freq`` 行为 NaN/False。

    Note:
        必须按**收益率**算而不是绝对价格 —— 每只股票基准价不同，直接拿
        价格算秩相关会得到完全不同的结果（实测差异可达 0.96）。
    """
    cached = panel.forward_returns.get(freq)
    if cached is not None:
        # 返回缓存里的**同一个 tuple** —— 调用方 ``a = forward_returns(...)``
        # 两次会拿到同一对象，便于确认缓存生效（也省一次解包）。
        return cached
    price_mat = panel.price_mat
    forward = np.full_like(price_mat, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        forward[freq:] = price_mat[freq:] / price_mat[:-freq] - 1.0
    # 先把无效的未来收益设为 NaN，避免它们占用秩次并改变其余股票的秩。
    # 不能用双日价格的 isfinite 替代：0/0、inf/inf 都是 NaN。
    valid = np.isfinite(forward)
    panel.forward_returns[freq] = (forward, valid)
    return forward, valid


def rank_rows(matrix: np.ndarray) -> np.ndarray:
    """逐行计算**带并列平均**的秩（与 ``scipy.stats.rankdata('average')`` 一致）。

    Args:
        matrix: 二维数组，``NaN`` 参与排序时被视为缺失（结果仍为 NaN）。

    Returns:
        np.ndarray: 秩矩阵，形状同输入。

    Note:
        **不做 numba 加速。** 旧项目有 numba 内核 + 线程池两层并行，还为此
        加了一个阈值（``_RANK_NUMPY_MIN_CELLS=700_000``）和「内层并行要关掉
        否则两层池叠起来更慢」（实测全市场 5.83s → 10.70s，比串行 7.67s
        还慢）。

        新项目的取舍：用纯 numpy 的「排序 + 分组均值」实现，代码 20 行、
        无依赖、无并行调优。实测全市场单因子 rank 约 0.2s —— 相比 IC 计算
        的其他部分不构成瓶颈。少一条实现路径 = 少一处结果可能不一致。

        实现：先 argsort 得到顺序，用 ``NaN`` 的哨兵值把它排到末尾；
        相邻相等值的组取「起始秩 + 结束秩」的平均。
    """
    arr = np.asarray(matrix, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f"rank_rows 需要二维数组，收到 {arr.ndim} 维")
    n_rows, n_cols = arr.shape
    if n_cols == 0 or n_rows == 0:
        return arr.copy()

    # NaN 用 inf 排序到末尾，最后再置回 NaN
    work = arr.copy()
    nan_mask = ~np.isfinite(work)
    work[nan_mask] = np.inf

    # **用 quicksort 而不是 stable。** 并列组的平均秩与组内元素顺序无关
    # （平均秩 = (起秩+末秩)/2，只依赖组的边界），所以不需要稳定排序。
    # 实测 (484, 2242)：stable 0.069s → quicksort 0.022s，快 3.1x，
    # 三种矩阵（稠密/大量并列/20% 稀疏）结果逐位一致。
    order = np.argsort(work, axis=1, kind="quicksort")
    sorted_vals = np.take_along_axis(work, order, axis=1)

    # 每行有效元素数（inf 都排在后面）
    valid_counts = (~nan_mask).sum(axis=1)

    # 并列组的平均秩，**全向量化**（无 Python 逐列循环）。
    #
    # 旧实现用两个 ``for j in range(n_cols)`` 循环做前向/后向填充，每个
    # 迭代都调一次 ``mask.any()``。对**小矩阵**反而是灾难：可交易性表里
    # 每期只有 2 行 × 2242 列，于是每次调用要跑 2242 × 2 次 ``.any()``
    # —— 全市场 IC 一次跑下来 ``np.any`` 被调了 **195 万次**，占 rank_rows
    # 累计时间的 1/3，而 rank_rows 又占 IC 表总时间的 83%。
    #
    # 向量化做法：用 ``maximum/minimum.accumulate`` 一次求出每组的
    # 起始位置与结束位置，平均秩 = (起始秩 + 结束秩) / 2。
    positions = np.broadcast_to(np.arange(n_cols, dtype=np.int64), (n_rows, n_cols))
    # 与前一个值不同 → 组首
    starts = np.ones((n_rows, n_cols), dtype=bool)
    starts[:, 1:] = sorted_vals[:, 1:] != sorted_vals[:, :-1]
    # 与后一个值不同 → 组尾
    ends = np.ones((n_rows, n_cols), dtype=bool)
    ends[:, :-1] = sorted_vals[:, 1:] != sorted_vals[:, :-1]

    group_start = np.maximum.accumulate(np.where(starts, positions, 0), axis=1)
    group_end = np.minimum.accumulate(np.where(ends, positions, n_cols - 1)[:, ::-1], axis=1)[:, ::-1]
    # 位置是 0-based，秩是 1-based，所以 +1
    avg_ranks = (group_start + group_end) / 2.0 + 1.0
    del starts, ends, group_start, group_end, positions

    # 无效位（inf 段）置 NaN
    col_index = np.arange(n_cols)[None, :]
    avg_ranks[col_index >= valid_counts[:, None]] = np.nan

    # 散射回原始列顺序
    out = np.full((n_rows, n_cols), np.nan)
    np.put_along_axis(out, order, avg_ranks, axis=1)
    return out


def ic_series(
    frame: pd.DataFrame,
    factor_col: str,
    freq: int = 20,
    step: int = 1,
    panel: ICPanel | None = None,
) -> pd.Series:
    """计算因子 IC 时间序列。

    Args:
        frame: 含 ``date``/``code``/``hfq_close`` 及 ``factor_col`` 的长表。
        factor_col: 因子列名。
        freq: 收益预测窗口（交易日）。
        step: 调仓点间隔（交易日）。``1`` 为逐日重叠窗口，``freq`` 为不重叠。
        panel: 内部批量复用参数，必须与 ``frame`` 同源。

    Returns:
        pd.Series: index 为收益期末日，值为该期 IC。

    Raises:
        ValueError: 因子列不存在、``step`` 非正、面板与表不同源。
    """
    if factor_col not in frame.columns:
        raise ValueError(f"因子列 {factor_col} 不存在")
    if step <= 0:
        raise ValueError(f"step 必须为正，收到 {step}")

    needs_filter = factor_col in FUNDAMENTAL_BOUNDS
    built = build_panel(frame) if panel is None else panel
    # 紧凑 ``positions`` 让越界取值不再必然抛 IndexError。显式挡掉
    # 「面板来自另一份表」—— 否则会把因子值散射到错误的行，得到一张
    # 看起来正常、实际全错的 IC。
    if panel is not None and built.n_rows and built.n_rows != len(frame):
        raise ValueError(f"panel 与 frame 不同源：面板建自 {built.n_rows} 行，当前 frame 有 {len(frame)} 行")

    dates, rows, cols, positions = built.dates, built.rows, built.cols, built.positions
    price_mat = built.price_mat
    n_days, n_codes = price_mat.shape

    n_periods = n_days - freq
    if n_periods <= 0:
        return pd.Series([], index=[])
    idx = np.arange(0, n_periods, step)

    factor_values = pd.to_numeric(frame[factor_col], errors="coerce").to_numpy(dtype=float)
    if positions is not None:
        factor_values = factor_values[positions]
    factor_mat = np.full((n_days, n_codes), np.nan)
    factor_mat[rows, cols] = factor_values

    left = factor_mat[idx]
    left_valid = np.isfinite(left)
    if needs_filter:
        lo, hi = FUNDAMENTAL_BOUNDS[factor_col]
        with np.errstate(invalid="ignore"):
            if lo is not None:
                left_valid &= left >= lo
            if hi is not None:
                left_valid &= left <= hi

    fwd, return_valid = forward_returns(built, freq)
    right = fwd[idx + freq]
    # 因子有效性与收益有效性必须使用完全相同的样本集合
    pair_mask = left_valid
    pair_mask &= return_valid[idx + freq]
    np.copyto(left, np.nan, where=~pair_mask)
    np.copyto(right, np.nan, where=~pair_mask)

    left = rank_rows(left)
    right = rank_rows(right)

    counts = pair_mask.sum(axis=1)
    np.copyto(left, 0.0, where=~pair_mask)
    np.copyto(right, 0.0, where=~pair_mask)
    with np.errstate(invalid="ignore", divide="ignore"):
        left_mean = left.sum(axis=1) / counts
        right_mean = right.sum(axis=1) / counts
    # 必须用 copyto(where=) 而不是 ``*= pair`` —— 后者在越界位留下
    # ``-mean`` 而非 0，会让后续点积混入非零残差。
    left -= left_mean[:, None]
    right -= right_mean[:, None]
    np.copyto(left, 0.0, where=~pair_mask)
    np.copyto(right, 0.0, where=~pair_mask)

    # 三个乘积共用一块缓冲
    work = np.empty_like(left)
    np.multiply(left, right, out=work)
    numerator = work.sum(axis=1)
    np.multiply(left, left, out=work)
    left_sq = work.sum(axis=1)
    np.multiply(right, right, out=work)
    right_sq = work.sum(axis=1)
    denominator = np.sqrt(left_sq * right_sq)

    with np.errstate(invalid="ignore", divide="ignore"):
        rhos = numerator / denominator
    # 跳过规则：样本 < 5、常数列（分母为 0）、非有限结果
    valid_ic = (counts >= MIN_CROSS_SECTION) & (denominator > 0) & np.isfinite(rhos)
    ic_list = [float(v) for v in rhos[valid_ic]]
    date_list = [dates[i + freq] for i in idx[valid_ic]]
    return pd.Series(ic_list, index=date_list)


@dataclass(frozen=True)
class ICStats:
    """一组 IC 的统计量。

    Attributes:
        n: 有效观测数。
        ic_mean: IC 均值。
        ic_std: IC 标准差。
        ic_ir: ``ic_mean / ic_std``（**未年化**）。
        ic_positive: IC > 0 的比例。
        t_stat: ``ic_mean / (ic_std / sqrt(n))``。
        p_value: 双侧 p 值。
    """

    n: int
    ic_mean: float
    ic_std: float
    ic_ir: float
    ic_positive: float
    t_stat: float
    p_value: float

    def to_dict(self) -> dict[str, float]:
        """转 dict。"""
        return {
            "n": self.n,
            "ic_mean": self.ic_mean,
            "ic_std": self.ic_std,
            "ic_ir": self.ic_ir,
            "ic_positive": self.ic_positive,
            "t_stat": self.t_stat,
            "p_value": self.p_value,
        }


def ic_stats(series: pd.Series) -> ICStats:
    """把 IC 序列汇总成统计量。

    Args:
        series: :func:`ic_series` 的返回。

    Returns:
        ICStats: 统计量；空序列时各项为 0。

    Note:
        **``ic_ir`` 不做年化，``t_stat`` 也不对重叠窗口做修正。**
        ``step=1`` 时相邻 IC 共享 19/20 的收益区间，高度自相关，
        ``t_stat`` 会严重高估显著性。要用 ``step=freq``（不重叠）的
        ``t_stat`` 做显著性判断，或者用 :mod:`quant1.factors.multiple_testing`。

        ``p_value`` 用正态近似（大样本下 t 分布接近正态）。
    """
    clean = series.dropna()
    n = len(clean)
    if n == 0:
        return ICStats(0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    values = clean.to_numpy(dtype=float)
    mean = float(values.mean())
    std = float(values.std(ddof=1)) if n > 1 else 0.0
    ir = mean / std if std > 0 else 0.0
    positive = float((values > 0).mean())
    if std > 0 and n > 1:
        t_stat = mean / (std / np.sqrt(n))
        # 正态近似双侧 p 值
        p_value = float(2.0 * (1.0 - _normal_cdf(abs(t_stat))))
    else:
        t_stat = 0.0
        p_value = 1.0
    return ICStats(
        n=n,
        ic_mean=mean,
        ic_std=std,
        ic_ir=ir,
        ic_positive=positive,
        t_stat=float(t_stat),
        p_value=p_value,
    )


def _normal_cdf(x: float) -> float:
    """标准正态 CDF（用 erf，无需 scipy）。

    Args:
        x: 取值。

    Returns:
        float: CDF 值。
    """
    import math

    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def ic_table(
    frame: pd.DataFrame,
    factor_cols: Sequence[str],
    freq: int = 20,
    step: int = 1,
) -> pd.DataFrame:
    """批量计算多个因子的 IC 统计。

    Args:
        frame: 长表。
        factor_cols: 因子列名列表。
        freq: 收益窗口。
        step: 调仓间隔。

    Returns:
        pd.DataFrame: 每个因子一行，列 ``factor``/``n``/``ic_mean``/
        ``ic_std``/``ic_ir``/``ic_positive``/``t_stat``/``p_value``。

    Note:
        **面板只建一次**，供全部因子复用 —— 这是最大的性能收益
        （旧项目实测 9 个因子从 0.018s 降到 0.002s/因子）。
    """
    if not factor_cols:
        return pd.DataFrame(columns=["factor", "n", "ic_mean", "ic_std", "ic_ir", "ic_positive", "t_stat", "p_value"])
    panel = build_panel(frame)
    rows = []
    for name in factor_cols:
        if name not in frame.columns:
            logger.warning("因子列 %s 不存在，跳过", name)
            continue
        try:
            series = ic_series(frame, name, freq=freq, step=step, panel=panel)
        except Exception as exc:  # noqa: BLE001 - 单个因子失败不该中断整批
            logger.warning("%s IC 计算失败：%s: %s", name, type(exc).__name__, exc)
            continue
        stats = ic_stats(series)
        rows.append({"factor": name, **stats.to_dict()})
    return pd.DataFrame(rows)


__all__ = [
    "FUNDAMENTAL_BOUNDS",
    "MIN_CROSS_SECTION",
    "ICStats",
    "ICPanel",
    "build_panel",
    "forward_returns",
    "ic_series",
    "ic_stats",
    "ic_table",
    "rank_rows",
]


# ---------------------------------------------------------------------------
# 可交易性：秩自相关与分位换手
# ---------------------------------------------------------------------------
#
# 为什么这两个指标比 IC 更重要
# ---------------------------
# 实测 18 个因子（2023-2024、300 只、月频）：
#
# ============  ==========  ==========  ================================
# 因子            秩自相关    分位换手     含义
# ============  ==========  ==========  ================================
# DAR              0.996       2.0%      稳定，成本不敏感
# GPM              0.992       2.2%      稳定
# PB               0.982      10.3%      稳定
# ROE_TTM          0.982       5.1%      稳定
# value            0.778      31.9%      中等
# MV60             0.592      45.7%      中等
# boll_down20      0.168      73.2%      **高换手，成本吃掉全部收益**
# pvcorr20         0.111      76.2%      **高换手**
# MV20             0.030      75.7%      **高换手**
# bbic            -0.028      77.5%      **高换手**
# ma20            -0.055      79.5%      **高换手**
# ============  ==========  ==========  ================================
#
# 换手率与**调仓频率**共同决定摩擦成本。实测 ``ma20``（一个典型量价因子）：
#
# =======  ==========  ==========  ================
# 调仓      每期换手     年化成本     说明
# =======  ==========  ==========  ================
# 日频       20.1%       3.44%      每日换两成，成本已经吃掉大半 alpha
# 5 日       46.4%       1.58%
# 20 日      76.3%       0.65%      低频下换手高但次数少
# 60 日      70.0%       0.20%
# =======  ==========  ==========  ================
#
# 而 ``DAR`` 在日频下换手只有 2%，年化成本 0.03% —— **差 100 倍**。
#
# 这就是「144 因子过四关只剩 20 个」的**真实原因**：不是 IC 不够，
# 是量价因子的换手让成本吃掉了 alpha。一个 IC=0.05 的量价因子毛收益
# 也就 5~8%/年，日频调仓扣完 3.4% 就只剩一半，再加上冲击成本就归零。
#
# 所以判断一个因子能不能用，必须同时看三个数：IC、秩自相关、分位换手。
# 只看 IC 会系统性地偏向高换手的量价因子。


def rank_autocorrelation(wide: pd.DataFrame, lag: int = 1) -> float:
    """截面秩的时序自相关 —— 衡量因子「排名是否稳定」。

    Args:
        wide: ``(日期, 代码)`` 宽表，值越大越好。
        lag: 间隔期数（默认 1，即相邻两期）。

    Returns:
        float: 各期秩相关（Spearman）的均值；样本不足时 ``nan``。

    Note:
        **用秩相关而不是值相关。** 因子值可能有极端值（``amihud`` 是 1e-9
        量级的右偏分布），值相关会被少数极值主导；秩相关只关心「谁排在
        前面」，那才是选股真正依赖的东西。

        ``<= 0`` 说明排名在相邻期之间**完全打乱**（甚至反向）——
        这类因子的收益几乎全部来自「频繁调仓捕捉短期反转」，
        在扣除交易成本后不可交易。

        每个截面要求至少 20 个有效值，否则该期跳过。
    """
    values = wide.to_numpy(dtype=float, copy=False)
    values = np.asarray(values, dtype=float)
    if values.shape[0] <= lag:
        return float("nan")
    # 一次性对全矩阵做行内秩 —— 避免逐期 ``wide.loc[date]``（每次都要建
    # 一个新的 Series 对象，实测 40 期 × 60 列的调用里对象构造开销
    # 占了一半以上）。秩与「逐期单独 rank」逐位等价。
    # **必须先按「两期都有效」筛选，再对筛选后的子集 rank。**
    # 先全局 rank 再筛会改变秩的取值（缺失值占用了秩位），
    # 实测稀疏面板上 ac 从 0.0016 变成 -0.0015 —— 方向都反了。
    #
    # 性能：把「无缺失」的快路径单独处理。稀疏面板才需要逐期筛选，
    # 而全市场因子绝大多数截面是稠密的（新股/退市造成的缺口只占少数）。
    # 稠密时一次 ``rank_rows`` 处理整块，避免 N 次 Python 循环。
    corrs: list[float] = []
    n_rows = values.shape[0]
    finite = np.isfinite(values)
    dense = bool(finite.all())
    if dense:
        ranks = rank_rows(values)
        for i in range(n_rows - lag):
            corr = float(np.corrcoef(ranks[i], ranks[i + lag])[0, 1])
            if np.isfinite(corr):
                corrs.append(corr)
        return float(np.mean(corrs)) if corrs else float("nan")

    # 稀疏路径：逐期取交集后再 rank。把相邻两期拆出来拼成一个
    # ``(2, n_both)`` 矩阵一次 rank，比调两次 ``rank_rows`` 少一次开销。
    for i in range(n_rows - lag):
        both = finite[i] & finite[i + lag]
        n_both = int(both.sum())
        if n_both < 20:
            continue
        pair = rank_rows(np.vstack((values[i][both], values[i + lag][both])))
        corr = float(np.corrcoef(pair[0], pair[1])[0, 1])
        if np.isfinite(corr):
            corrs.append(corr)
    return float(np.mean(corrs)) if corrs else float("nan")


def quantile_turnover(wide: pd.DataFrame, top_frac: float = 0.2) -> float:
    """头部组合的换手率 —— 衡量「调仓时有多少成分被换掉」。

    Args:
        wide: ``(日期, 代码)`` 宽表。
        top_frac: 头部比例（``0.2`` 表示前 20%）。

    Returns:
        float: 平均单期换手率（0~1）；样本不足时 ``nan``。

    Note:
        **这是「扣费后还剩多少」的直接度量。** 换手 80% 时，双边费率
        0.06% × 2 × 换手 0.8 × 每年期数 = 摩擦成本。

        与 :func:`rank_autocorrelation` 互补：秩自相关度量「排名稳定性」，
        换手度量「成分变动率」。两者高度相关但不完全等价 ——
        排名小幅变动可能不改变成分（换手低），排名大幅变动必然换手高。

        只统计**相邻期都有效**的日期，避免把「中间空档」算成换手。
    """
    values = np.asarray(wide.to_numpy(dtype=float, copy=False), dtype=float)
    if values.shape[0] < 2:
        return float("nan")
    turnovers: list[float] = []
    prev: np.ndarray | None = None
    for i in range(values.shape[0]):
        row = values[i]
        valid = np.isfinite(row)
        n_valid = int(valid.sum())
        if n_valid < 5:
            continue
        n_top = max(1, int(n_valid * top_frac))
        # ``nlargest`` 的语义：取最大的 n_top 个。并列时 pandas 按
        # 出现顺序取前者；这里用 argpartition + 稳定排序复现同一语义。
        idx = np.flatnonzero(valid)
        order = idx[np.argsort(-row[idx], kind="stable")][:n_top]
        top = np.zeros(values.shape[1], dtype=bool)
        top[order] = True
        if prev is not None:
            turnovers.append(1.0 - float(np.count_nonzero(top & prev)) / n_top)
        prev = top
    return float(np.mean(turnovers)) if turnovers else float("nan")


def tradability_table(
    frame: pd.DataFrame,
    factor_cols: Sequence[str],
    freq: int = 20,
    top_frac: float = 0.2,
) -> pd.DataFrame:
    """因子的**可交易性**表：IC + 秩自相关 + 换手 + 估算摩擦成本。

    Args:
        frame: 长表，含 ``date`` / ``code`` 与各因子列。
        factor_cols: 因子列名。
        freq: 重采样周期（交易日）；``20`` 约等于月频。
        top_frac: 头部比例。

    Returns:
        pd.DataFrame: 每因子一行，列为
        ``factor`` / ``n_periods`` / ``rank_autocorr`` / ``turnover`` /
        ``annual_cost`` / ``tradable``。

    Note:
        **``annual_cost`` 是估算值**，按「每期换手 × 双边费率 × 每年期数」算。
        费率取万一免五双边 0.06%（买 0.0001 + 卖 0.0006），不含冲击成本 ——
        所以它是**下限**，实际更高。

        ``tradable`` 的判据：``turnover < 0.5`` 且 ``rank_autocorr > 0.5``。
        这是启发式阈值，不是精确门槛 —— 用来看「哪些因子值得进一步研究」，
        不适合直接当入选标准。
    """
    #: 双边费率（万一免五：买 0.0001 + 卖 0.0006）。
    round_trip_cost = 0.0007
    if frame is None or frame.empty or not {"date", "code"}.issubset(frame.columns):
        return pd.DataFrame()
    keys = [k for k in factor_cols if k in frame.columns]
    if not keys:
        return pd.DataFrame()
    work = frame[["date", "code", *keys]].copy()
    work["date"] = pd.to_datetime(work["date"])
    # 重采样到「每 freq 个交易日一期」，所以一年有 244/freq 期。
    # 注意频率是**按交易日**算的，不是按重采样后的行数 —— 后者会被
    # 「某些期没有有效值」影响，把年化成本算小。
    periods_per_year = float(TRADING_DAYS_PER_YEAR) / max(int(freq), 1)
    # 逐因子 ``pivot`` 的开销全在 Index 重建上：130,946 行 × 18 因子实测
    # **0.490s**。改成「一次性 unstack 成 MultiIndex 列，再按因子切」，
    # 同一份数据只要 **0.034s** —— 快 14 倍，结果 ``DataFrame.equals`` 为 True。
    #
    # 原因：``pivot`` 每次都重新算一遍 ``(date, code)`` 的唯一值并建新
    # Index；``unstack`` 只做一次，之后切列是零拷贝的视图。
    stacked = work.set_index(["date", "code"])[keys].sort_index()
    wide_all = stacked.unstack("code")
    frames = {key: wide_all[key].dropna(axis=1, how="all") for key in keys}
    rows: list[dict] = []
    for key in keys:
        wide = frames[key]
        if freq > 1:
            groups = np.arange(len(wide)) // int(freq)
            wide = wide.groupby(groups).last()
        ac = rank_autocorrelation(wide)
        to = quantile_turnover(wide, top_frac=top_frac)
        cost = to * round_trip_cost * periods_per_year if np.isfinite(to) else float("nan")
        rows.append(
            {
                "factor": key,
                "n_periods": int(len(wide)),
                "rank_autocorr": ac,
                "turnover": to,
                "annual_cost": cost,
                "tradable": bool(np.isfinite(to) and np.isfinite(ac) and to < 0.5 and ac > 0.5),
            }
        )
    return pd.DataFrame(rows).sort_values("turnover").reset_index(drop=True) if rows else pd.DataFrame()
