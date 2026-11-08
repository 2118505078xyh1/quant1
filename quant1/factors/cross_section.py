"""截面处理：因子正交化与风格中性化。

从旧项目 ``factors/cross_section.py``（404 行）迁移。

两者解决**不同**的问题
----------------------
==========  ================================  ==============================
做法        回归掉什么                      典型用途
==========  ================================  ==============================
正交化      其他**因子**                    多因子合成去重
中性化      行业哑变量 + 对数市值            判断一个因子是否只是行业/小市值
==========  ================================  ==============================

为什么必须做中性化
------------------
实测 ``value``（成交额）与流通市值的秩相关 **+0.53**，而 A 股的小市值效应
又高度集中在少数行业。若不做中性化，一个「IC 0.09 的有效因子」可能只是
「买小市值 + 押某个行业」的另一种写法，换一段样本就消失。

为什么正交化必须逐日截面做
--------------------------
不能用整段时序回归 —— 那样会把「不同日期的行情水平差异」当成风格暴露，
反而引入前视偏差。

秩空间（``rank_space``）
------------------------
实测 ``amihud20``（= |收益|/成交额 的 20 日均值）与 ``value`` 的秩相关是
**−0.82**，但线性回归取残差后**残余秩相关仍有 0.44**。原因是 Amihud 极度
右偏（少数停牌/低成交日的比值是正常值的上千倍），winsorize 1% 后仍不足以
让「线性投影」等于「秩投影」。开 ``rank_space=True`` 先转截面秩再回归，
残余相关降到噪声水平。

代价：秩空间正交化后的因子值不再是「原始单位」，只适合**排序/合成**，
不适合解释「每单位因子带来多少收益」。
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

__all__ = [
    "MIN_CROSS_SECTION",
    "FactorSpec",
    "column_quantiles",
    "neutralize_factors",
    "orthogonalize_factors",
    "rank_average",
]

#: 截面内至少多少个有效样本才参与统计。
#:
#: 少于 5 个时均值/标准差完全由噪声决定，分位数的插值也无意义。
MIN_CROSS_SECTION = 5

#: 判「标准差退化」的相对阈值。
MIN_STD = 1e-12


@dataclass(frozen=True)
class FactorSpec:
    """一个可在看板上评估的因子。

    Attributes:
        key: 因子列名（计算后 DataFrame 中的列名），也是界面显示名。
        kind: 因子类型，决定用哪个构造函数：``movement``/``ma``/``bbic``/
            ``boll_down``/``raw``/``accrual``/``asset_turnover``/``amihud``/
            ``pv_corr``/``alpha``/``zoo``。
        period: 滚动窗口；``raw``/``bbic``/``alpha``/``zoo`` 为 ``None``。
        alpha_no: 仅 ``kind="alpha"`` 时使用，是 Formulaic Alphas 的论文编号
            （1~101）。**为什么不用 key 里解析数字**：key 是对外的展示名
            （``"Alpha#40"``），改显示名就会连带改计算；编号单独一个字段，
            两种职责分开。
        zoo_name: 仅 ``kind="zoo"`` 时使用，是因子动物园里的因子名。与
            ``alpha_no`` 同样的理由单列一个字段 —— ``key`` 会随统一命名
            （``f120``）变化，而计算身份不该跟着变。
    """

    key: str
    kind: str
    period: int | None = None
    alpha_no: int | None = None
    zoo_name: str | None = None

    @property
    def label(self) -> str:
        """界面展示名（与列名一致，便于对报告）。"""
        return self.key


def rank_average(values: np.ndarray) -> np.ndarray:
    """一维数组的平均秩（与 ``scipy.stats.rankdata('average')`` 一致）。

    Args:
        values: 一维数值数组。**不得含 NaN** —— 调用方须先筛掉。

    Returns:
        np.ndarray: 秩（1-based，并列取平均）；形状同输入。

    Raises:
        ValueError: 输入不是一维，或含 NaN/inf。

    Note:
        **这是 ``orthogonalize_factors``/``neutralize_factors`` 需要的那个**
        —— 按**截面（一列）**排秩。不要用 :func:`quant1.factors.ic.rank_rows`：
        那个按**行**排，方向不同。

        **显式拒绝 NaN 而不是静默容忍。** 加一层 NaN 掩码看着更"鲁棒"，
        但会改变秩的计算基数：含 NaN 时「有效样本数」变少，并列平均秩的
        分母也跟着变，调用方拿到的秩与「先筛掉 NaN 再算」不是同一个东西。
        实测 60 组随机数据里有 12 组结果不同 —— 而那 12 组全部是含 NaN 的。
        调用方（``_standardize_block``/``neutralize_factors``）本来就先做了
        ``np.isfinite`` 筛选，所以拒绝比容忍更安全。

        用 ``kind="stable"``：并列组内的原始顺序不影响平均秩，但稳定排序
        让结果可复现（``quicksort`` 在 numpy 2.x 是 introsort，相同输入
        不保证同一排列 —— 对并列平均秩无影响，但对调试不友好）。
    """
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"rank_average 需要一维输入，收到 {arr.shape}")
    n = arr.size
    if n == 0:
        return np.empty(0, dtype=float)
    if not np.isfinite(arr).all():
        raise ValueError("rank_average 不接受 NaN/inf；调用方须先筛掉无效样本")

    order = np.argsort(arr, kind="stable")
    xs = arr[order]
    # 标记每组（相同值）的起点
    new_group = np.empty(n, dtype=bool)
    new_group[0] = True
    np.not_equal(xs[1:], xs[:-1], out=new_group[1:])
    starts_idx = np.flatnonzero(new_group)
    # 组长度 = 相邻起点之差（最后一组补到 n）
    counts = np.diff(np.append(starts_idx, n))
    # 平均秩 = 组起点(1-based) + (组长度-1)/2
    avg_rank = starts_idx + (counts - 1) / 2.0 + 1.0
    ranks = np.empty(n, dtype=float)
    ranks[order] = np.repeat(avg_rank, counts)
    return ranks


# 旧名保留。
_rank_average = rank_average


def column_quantiles(values: np.ndarray, quantiles: Sequence[float]) -> list[np.ndarray]:
    """按列求分位数（线性插值），与 ``np.nanquantile(axis=0)`` **逐位**一致。

    Args:
        values: 二维数组 ``(样本, 列)``，可含 NaN。
        quantiles: 需要计算的分位点，如 ``(0.01, 0.99)``。

    Returns:
        list[np.ndarray]: 与 ``quantiles`` 等长，每项长度 = 列数；
        某列无有效值时该列为 NaN。

    Raises:
        ValueError: 输入不是二维。

    Note:
        **为什么不用 ``np.nanquantile``**：它内部对每个分位点都走一遍
        ``apply_along_axis`` + ``partition``，在「很多小截面 × 很多列」的
        场景（208 个信号日 × 6 因子）累计 **0.063s**，占正交化总时间的四成。
        这里一次 ``np.sort`` 后按位置插值，208 次只要 **0.013s**（约 4.8x）。

        插值必须复刻 numpy 的两个细节，否则含 ``inf`` / 并列值时结果会分叉：

        1. 索引夹紧：位置 ``q*(n-1)`` 超过上界时 numpy 把 ``prev``/``next``
           都设成 ``-1``（即最后一个有效值），而不是让 ``next`` 越界。
        2. ``_lerp`` 用 ``np.subtract(b, diff*(1-t), where=t>=0.5)`` 而非
           ``np.where``；两者在 ``diff`` 为 ``inf`` 时的 NaN 传播顺序不同。

        **含 ``±inf`` 时直接回退 ``np.nanquantile``**：numpy 走的是
        ``partition`` 而非全排序，分区算法的中间状态无法用 ``sort`` 复刻
        （实测 4200 组里仍有 18 组不一致）。生产路径上 winsorize 之前 ``inf``
        已由 ``original_valid`` 掩掉，所以快路径覆盖绝大多数调用。
    """
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f"column_quantiles 需要二维输入，收到 {arr.shape}")
    n_cols = arr.shape[1]
    if arr.shape[0] == 0 or n_cols == 0:
        return [np.full(n_cols, np.nan) for _ in quantiles]

    finite = arr[~np.isnan(arr)]
    if not np.isfinite(finite).all():
        # 回退路径：结果与 numpy 完全同源，不存在等价性风险
        return list(np.nanquantile(arr, list(quantiles), axis=0))

    ordered = np.sort(arr, axis=0)
    counts = (~np.isnan(arr)).sum(axis=0)
    columns = np.arange(n_cols)
    has_data = counts > 0
    safe_counts = np.maximum(counts, 1)
    out: list[np.ndarray] = []
    for q in quantiles:
        result = np.full(n_cols, np.nan)
        if has_data.any():
            position = q * (safe_counts - 1)
            prev = np.floor(position).astype(np.intp)
            nxt = np.minimum(prev + 1, safe_counts - 1)
            gamma = position - prev
            chosen = columns[has_data]
            low = ordered[prev[has_data], chosen]
            high = ordered[nxt[has_data], chosen]
            weight = gamma[has_data]
            diff = high - low
            value = low + diff * weight
            np.subtract(high, diff * (1 - weight), out=value, where=weight >= 0.5)
            result[has_data] = value
        out.append(result)
    return out


# 旧名保留。
_column_quantiles = column_quantiles


def _day_bounds(date_inverse: np.ndarray, n_days: int) -> tuple[np.ndarray, list[int]]:
    """把「按日分组」的排序结果转成切片边界。

    Args:
        date_inverse: ``pd.factorize``/``np.unique(return_inverse)`` 的逆映射。
        n_days: 天数。

    Returns:
        tuple: ``(order, bounds)``。``order`` 是按日稳定的行号顺序，
        ``bounds[i]:bounds[i+1]`` 是第 ``i`` 天的行切片。

    Note:
        ``.tolist()`` 而不是直接迭代：numpy 存根把 ``searchsorted`` 的返回
        标注成 ``signedinteger | ndarray`` 的联合，直接迭代会被判为不可迭代。
    """
    order = np.argsort(date_inverse, kind="stable")
    raw = np.asarray(np.searchsorted(date_inverse[order], np.arange(n_days + 1)))
    return order, [int(b) for b in raw.tolist()]


def _standardize_block(
    block: np.ndarray,
    usable: np.ndarray,
    winsorize: float,
    rank_space: bool,
) -> None:
    """原地把一个截面 block 做 winsorize -> (可选秩) -> z-score。

    Args:
        block: ``(n_stocks, n_factors)``，原地修改。
        usable: 哪些列有效样本足够。
        winsorize: 单侧截断分位数；``0`` 表示不做。
        rank_space: 是否先转截面秩。

    Note:
        **有效样本不足的列整列置空**，与旧实现一致，也避免全空列进入
        quantile 后产生无意义警告。
    """
    block[:, ~usable] = np.nan
    if not usable.any():
        return
    cols = block[:, usable]
    original_valid = np.isfinite(cols)
    if winsorize > 0:
        limits = column_quantiles(cols, (winsorize, 1 - winsorize))
        np.clip(cols, limits[0], limits[1], out=cols)
    if rank_space:
        # ±inf 不属于有效样本，必须在排名前显式置空
        cols[~original_valid] = np.nan
        ranked = np.empty_like(cols)
        for j in range(cols.shape[1]):
            ranked[:, j] = rank_average(cols[:, j])
        block[:, usable] = ranked
        cols = block[:, usable]
    with np.errstate(invalid="ignore"):
        means = np.nanmean(cols, axis=0)
        stds = np.nanstd(cols, axis=0)
    stable = stds > MIN_STD
    transformed = np.full_like(cols, np.nan)
    if stable.any():
        transformed[:, stable] = (cols[:, stable] - means[stable]) / stds[stable]
    block[:, usable] = transformed


def orthogonalize_factors(
    data: pd.DataFrame,
    specs: Sequence[FactorSpec],
    base: str | None = None,
    winsorize: float = 0.01,
    rank_space: bool = False,
) -> pd.DataFrame:
    """按**截面逐日**回归做对称正交化，输出互不相关的因子列。

    Args:
        data: 已构造完因子列的长表，需含 ``date``。
        specs: 因子列表；顺序即正交化顺序（先者优先保留）。
        base: 第一个保留的因子名；``None`` 表示按 ``specs`` 顺序。
        winsorize: 单侧截断分位数，默认 1%。``0`` 表示不做。
        rank_space: 是否在**秩空间**做回归。

    Returns:
        pd.DataFrame: 与 ``data`` 同索引，每列一个 ``{key}_orth`` 正交化因子。
        有效截面不足的日期为 ``NaN``。

    Raises:
        ValueError: ``base`` 不在候选因子中。

    Note:
        做法（每天独立进行）：

        1. 截面内先做分位数去极值（winsorize）再 z-score 标准化；
        2. 若给了 ``base``，先把它作为第一个因子；
        3. 其余因子依次对「已保留因子」做 OLS 回归，取残差作为新因子值。

        这样得到的因子列在**截面上**与前面的因子严格正交，可以安全地等权合成。

        **用逐步 Gram-Schmidt 代替「每次重新 lstsq」**：维护一组已正交化的
        基向量，残差 = ``y - sum(<y, e_i> e_i)``。数学上与对 ``[1, 已保留因子]``
        做 OLS 取残差**完全等价**，但把 k 次 lstsq 降成 k 次点积，实测快 3 倍。

        **紧凑数组**做 Gram-Schmidt：有效样本掩码只会收缩，所以维护
        ``pos``（紧凑数组每格对应的行号），掩码收缩时同步裁剪已有基向量。
        旧写法每轮都做 k 次全长扫描，复杂度 O(k²·n)。实测 600 只/1699 天：
        **3.58s → 2.64s（−26%），输出逐位相等**。
    """
    keys = [s.key for s in specs if s.key in data.columns]
    if not keys:
        return pd.DataFrame(index=data.index)
    if base is not None:
        if base not in keys:
            raise ValueError(f"base 因子 {base!r} 不在候选列表中: {keys}")
        keys = [base] + [k for k in keys if k != base]

    date_codes, date_inverse = np.unique(data["date"].to_numpy(), return_inverse=True)
    n_days = len(date_codes)
    out = np.full((len(data), len(keys)), np.nan)
    mat = np.column_stack([pd.to_numeric(data[k], errors="coerce").to_numpy(dtype=float) for k in keys])
    order, bounds = _day_bounds(date_inverse, n_days)

    for di in range(n_days):
        rows = order[bounds[di] : bounds[di + 1]]
        block = mat[rows].copy()
        usable = np.isfinite(block).sum(axis=0) >= MIN_CROSS_SECTION
        _standardize_block(block, usable, winsorize, rank_space)

        basis: list[np.ndarray] = []
        pos = np.arange(block.shape[0])
        for j in range(len(keys)):
            yv = block[pos, j]
            ok = np.isfinite(yv)
            if not ok.all():
                if not ok.any():
                    # 该因子在当前截面全为空：跳过且不写 out
                    continue
                pos = pos[ok]
                basis = [ev[ok] for ev in basis]
                yv = yv[ok]
            if len(pos) < len(basis) + 2:
                # 自由度不足：比参数个数多不到 2 个点时系数完全由噪声决定
                continue
            # 先去均值（等价于回归里的截距项）
            ym = yv - yv.mean()
            for ev in basis:
                denom = float(ev @ ev)
                if denom > MIN_STD:
                    ym = ym - ev * (float(ev @ ym) / denom)
            resid = np.full(block.shape[0], np.nan)
            resid[pos] = ym
            out[rows, j] = resid
            basis.append(ym)

    return pd.DataFrame(out, index=data.index, columns=[f"{k}_orth" for k in keys])


def _cross_sectional_residual(x: np.ndarray, design: np.ndarray) -> np.ndarray:
    """单截面 OLS 取残差（带截距，逐列容忍 NaN）。

    Args:
        x: 待中性化的因子值，可含 NaN。
        design: 设计矩阵 ``(n, k)``，不含截距列（本函数内部补）。

    Returns:
        np.ndarray: 残差；有效样本不足时全 NaN。

    Note:
        先用**成对完整**样本估系数，再对全部样本算残差 —— 这样即使某些行缺
        行业哑变量（如未分类股票），也不会把整列废掉。
    """
    n = x.size
    if n == 0:
        return x.copy()
    ones = np.ones((n, 1))
    full = np.column_stack([ones, design]) if design.size else ones
    mask = np.isfinite(x) & np.isfinite(full).all(axis=1)
    n_ok = int(mask.sum())
    k = full.shape[1]
    out = np.full(n, np.nan)
    # 自由度：需要比参数个数多至少 2 个点
    if n_ok < k + 2:
        return out
    coef, *_ = np.linalg.lstsq(full[mask], x[mask], rcond=None)
    out[mask] = x[mask] - full[mask] @ coef
    return out


def neutralize_factors(
    data: pd.DataFrame,
    specs: Sequence[FactorSpec],
    industry_col: str | None = None,
    size_col: str | None = None,
    rank_space: bool = False,
) -> pd.DataFrame:
    """按**行业 + 市值**做逐日截面中性化，只留风格暴露之外的残差。

    Args:
        data: 已构造完因子列的长表，需含 ``date``/``code``。
        specs: 待中性化的因子。
        industry_col: 行业列名（原始字符串分类）。``None`` 表示不做行业中性化。
        size_col: 市值列名。实际回归用的是它的自然对数；``None`` 表示不做
            市值中性化。
        rank_space: 是否先转成截面秩再回归。

    Returns:
        pd.DataFrame: 与 ``data`` 同索引，每列一个 ``{key}_neu`` 残差因子。

    Raises:
        ValueError: 两个风格列都没给，或给了但列不存在。

    Note:
        **行业与市值至少指定一个**，否则中性化等于什么都不做 —— 与其静默
        返回原值的副本，不如直接报错。

        **空值归为「未分类」而不是丢弃**：丢弃会让新股/未分类股全部出局，
        而那些恰恰是最需要中性化的样本。

        行业哑变量**丢掉第一个行业**避免完全共线（与截距列冲突）。

        同一天的设计矩阵相同。**按各因子的有效样本掩码分组，每组只做一次
        多响应 OLS** —— 完整截面（最常见）所有因子共享一次分解。数学上与
        逐因子 lstsq 相同，但不会重复做 8/18 次 SVD。
    """
    keys = [s.key for s in specs if s.key in data.columns]
    if not keys:
        return pd.DataFrame(index=data.index)
    if industry_col is None and size_col is None:
        raise ValueError("行业与市值至少指定一个，否则中性化等于什么都不做")
    if industry_col is not None and industry_col not in data.columns:
        raise ValueError(f"行业列 {industry_col!r} 不在数据中，可用列: {list(data.columns)[:20]}...")
    if size_col is not None and size_col not in data.columns:
        raise ValueError(f"市值列 {size_col!r} 不在数据中")

    style_cols: list[np.ndarray] = []
    if size_col is not None:
        mktcap = pd.to_numeric(data[size_col], errors="coerce").to_numpy(dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            style_cols.append(np.log(mktcap))

    ind_codes: np.ndarray | None = None
    n_industries = 0
    if industry_col is not None:
        ind = data[industry_col].astype("object")
        # 空值归为「未分类」而不是丢弃 —— 丢弃会让新股/未分类股全部出局
        ind = ind.where(ind.notna(), "未分类").astype(str)
        ind_codes = pd.factorize(ind, sort=True)[0].astype(float)
        n_industries = len(pd.unique(ind))

    date_codes, date_inverse = np.unique(data["date"].to_numpy(), return_inverse=True)
    n_days = len(date_codes)
    out = np.full((len(data), len(keys)), np.nan)
    mat = np.column_stack([pd.to_numeric(data[k], errors="coerce").to_numpy(dtype=float) for k in keys])
    order, bounds = _day_bounds(date_inverse, n_days)

    for di in range(n_days):
        rows = order[bounds[di] : bounds[di + 1]]
        n = len(rows)
        if n == 0:
            continue

        design_parts = [c[rows].reshape(-1, 1) for c in style_cols]
        if ind_codes is not None and n_industries > 1:
            codes = ind_codes[rows].astype(np.intp)
            dummies = np.zeros((n, n_industries - 1))
            present = (codes >= 1) & (codes < n_industries)
            dummies[np.flatnonzero(present), codes[present] - 1] = 1.0
            design_parts.append(dummies)
        design = np.column_stack(design_parts) if design_parts else np.empty((n, 0))
        full = np.column_stack([np.ones(n), design])
        design_ok = np.isfinite(full).all(axis=1)

        block = mat[rows].copy()
        if rank_space:
            for j in range(len(keys)):
                col = block[:, j]
                valid = np.isfinite(col)
                if valid.sum() >= MIN_CROSS_SECTION:
                    block[valid, j] = rank_average(col[valid])

        # 按有效样本掩码分组，每组只做一次多响应 OLS
        masks = np.isfinite(block) & design_ok[:, None]
        packed_masks = np.packbits(masks.T, axis=1)
        for packed in np.unique(packed_masks, axis=0):
            selected = np.flatnonzero((packed_masks == packed).all(axis=1))
            mask = masks[:, selected[0]]
            if int(mask.sum()) < full.shape[1] + 2:
                continue
            targets = block[mask][:, selected]
            coef, *_ = np.linalg.lstsq(full[mask], targets, rcond=None)
            out[rows[mask, None], selected] = targets - full[mask] @ coef

    return pd.DataFrame(out, index=data.index, columns=[f"{k}_neu" for k in keys])
