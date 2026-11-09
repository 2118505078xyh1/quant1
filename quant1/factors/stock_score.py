"""基本面截面打分：硬阈值过滤 + 分位/Z-score 归一化 + 加权合成。

从旧项目 ``factors/score_stock.py``（244 行）迁移。

**这是「多因子基本面选股」的唯一权威实现。** 历史上同一套权重表在三个地方
各抄了一份（``get_alldata_from_db``、``group_engine``、``multi_factors_v3``），
三份的过滤条件、归一化方式、权重全都不一样，其中两份还把 PE/PB 的方向
**写反了**。现在统一到这里。

与 :func:`quant1.factors.groups.score_by_rank` 的分工
------------------------------------------------------
* **本模块** —— 带**硬阈值过滤**（PE 0~70、ROE ≥5%、毛利率 ≥15%、
  资产负债率 ≤60% …）+ 7 个加权因子 + 两种归一化方式。适合「先筛掉不合格
  标的、再在合格池里排序」的选股场景。
* ``groups.score_by_rank`` —— 不做硬过滤，只做分位打分。用于分组回测，
  因为它需要每个截面都留下足够多的股票才能均分成 N 组；硬过滤会让某些
  交易日的合格股不足 N 只。

两者都遵守同一条方向规则：**PE/PB/DAR 是反向因子（越小越好）**。

权重之和必须是 1.0
-------------------
原实现合计只有 0.9，分位法下 ``score`` 上限因此是 0.9 而非 1.0，
让「满分」失去意义。现在由 :func:`check_weights` 强制校验。
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

__all__ = [
    "FACTOR_BOUNDS",
    "FACTOR_WEIGHTS",
    "SCORED_FACTORS",
    "check_weights",
    "consensus_picks",
    "score_stock_mean_std",
    "score_stock_rank",
]

#: 因子定义：``{列名: (权重, 方向)}``。
#:
#: 方向 ``+1`` 越大越好、``-1`` 越小越好。**权重之和必须为 1.0**。
FACTOR_WEIGHTS: dict[str, tuple[float, int]] = {
    "ROE_TTM": (0.20, +1),  # 净资产收益率（TTM）
    "NP_YoY": (0.20, +1),  # 净利润同比增速
    "CFP": (0.10, +1),  # 现金含量：每股经营现金流 / 每股收益
    "GPM": (0.10, +1),  # 毛利率
    "PE": (0.15, -1),  # 市盈率 —— 越低越好
    "PB": (0.10, -1),  # 市净率 —— 越低越好
    "DAR": (0.15, -1),  # 资产负债率 —— 越低越好
}

#: 硬阈值过滤：``{列名: (下限, 上限)}``，``None`` 表示该侧不限。
#:
#: 超出区间的值被置为 ``NaN``，随后在 ``dropna`` 中被剔除。
#:
#: **``OCFPS_TTM``/``EPS_TTM`` 只用于过滤、不参与加权** —— 它们是
#: 「基本面合格」的门槛，不是「更好」的排序依据。把门槛也当因子会让
#: 「刚好达标」与「远超门槛」之间产生虚假的评分差异。
FACTOR_BOUNDS: dict[str, tuple[float | None, float | None]] = {
    "PE": (0.0, 70.0),  # 亏损股（PE<0）与极端高估剔除
    "PB": (None, None),  # 暂无限制（历史上曾试过 60）
    "ROE_TTM": (0.05, None),  # 净资产收益率至少 5%
    "GPM": (0.15, None),  # 毛利率至少 15%
    "DAR": (None, 0.60),  # 资产负债率不超过 60%
    "NP_YoY": (-0.10, None),  # 净利润同比不低于 -10%
    "OCFPS_TTM": (0.0, None),  # 每股经营现金流非负
    "EPS_TTM": (0.0, None),  # 每股收益非负
    "CFP": (0.50, None),  # 现金含量至少 0.5
}

#: 参与最终加权的因子（是 :data:`FACTOR_WEIGHTS` 的子集）。
SCORED_FACTORS: list[str] = list(FACTOR_WEIGHTS)

#: 打分需要的全部列。
REQUIRED_COLUMNS: list[str] = ["code", *FACTOR_BOUNDS]

#: 权重之和的容差。
WEIGHT_TOLERANCE = 1e-9


def check_weights() -> None:
    """校验权重之和为 1.0。

    Raises:
        ValueError: 权重之和偏离 1.0 超过 :data:`WEIGHT_TOLERANCE`。

    Note:
        **在模块导入时调用一次。** 权重表若有笔误（比如漏了一个 0.10），
        分位法下的 ``score`` 上限就会悄悄变成 0.9 —— 而排序结果看起来
        完全正常，只是所有分数都偏小。这种事必须在导入时就炸掉。

        原实现合计只有 0.9，就是这么来的。
    """
    total = sum(w for w, _ in FACTOR_WEIGHTS.values())
    if abs(total - 1.0) > WEIGHT_TOLERANCE:
        raise ValueError(f"FACTOR_WEIGHTS 权重之和必须为 1.0，实际 {total!r}")


check_weights()


def _validate_columns(frame: pd.DataFrame) -> None:
    """检查 ``frame`` 是否含全部必需列。

    Args:
        frame: 待打分的截面数据。

    Raises:
        KeyError: 缺少 ``code`` 或任一 :data:`FACTOR_BOUNDS` 中的列。

    Note:
        **显式列出缺哪一列。** 直接让 pandas 在 ``df[col]`` 处抛
        ``KeyError: 'PE'`` 看不出是「列名拼错」还是「宽表还没回填该列」。
    """
    missing = [c for c in REQUIRED_COLUMNS if c not in frame.columns]
    if missing:
        raise KeyError(f"截面数据缺少必需列: {missing}")


def apply_bounds(frame: pd.DataFrame) -> pd.DataFrame:
    """按 :data:`FACTOR_BOUNDS` 把越界值置为 ``NaN``。

    Args:
        frame: 含全部 :data:`FACTOR_BOUNDS` 列的数据。

    Returns:
        pd.DataFrame: 只含 ``code`` 与各因子列、越界值已置 NaN 的新表。

    Note:
        **NaN 的比较结果是 False**，所以 ``series >= low`` 会把 NaN 也筛掉
        —— 与「越界置 NaN」的效果相同（后续 ``dropna`` 都会剔除）。
        这不是巧合，是本函数依赖的行为：缺失值本来就不该参与打分。
    """
    out = pd.DataFrame({"code": frame["code"]})
    for col, (low, high) in FACTOR_BOUNDS.items():
        series = frame[col]
        mask = pd.Series(True, index=series.index)
        if low is not None:
            mask &= series >= low
        if high is not None:
            mask &= series <= high
        out[col] = series.where(mask)
    return out


def rank_score(series: pd.Series, direction: int) -> pd.Series:
    """用分位（rank 百分比）归一化，并按方向翻正。

    Args:
        series: 已过滤的因子序列（可含 NaN，但调用方已 dropna）。
        direction: ``+1`` 正向，``-1`` 反向。

    Returns:
        pd.Series: 0~1 的分位，**一律越大越好**（反向因子已翻正）。

    Note:
        ``pct=True`` 给的秩是 ``(1..n)/n``，最小值是 ``1/n`` 而不是 0。
        在 n 很大时无影响；在 n 很小时（比如只有 3 只候选）三只的分位是
        0.33/0.67/1.00 —— 差异被放大，但排序不变，不影响选股结论。
    """
    pct = series.rank(pct=True).to_numpy(dtype=np.float64)
    if direction < 0:
        pct = 1.0 - pct
    return pd.Series(pct, index=series.index, dtype=np.float32)


def zscore(series: pd.Series, direction: int) -> pd.Series:
    """用 Z-score（均值-标准差）归一化，并按方向翻正。

    Args:
        series: 已过滤的因子序列。
        direction: ``+1`` 正向，``-1`` 反向。

    Returns:
        pd.Series: Z-score，**一律越大越好**（反向因子已翻正）。

    Note:
        **零标准差（全截面同值）时退化为全 0**，避免除零产生 ``inf``。
        ``inf`` 会一路传到加权求和，让整个截面的 score 变成 NaN 或
        ``inf`` —— 而表面上只是「这一列恰好都相等」。
    """
    std = float(series.std())
    z = (series - series.mean()) / (std if std != 0 else 1.0)
    if direction < 0:
        z = -z
    return z.astype(np.float32)


def _score(frame: pd.DataFrame, normalize: str) -> pd.DataFrame:
    """两种归一化共用的打分内核。

    Args:
        frame: 截面数据。
        normalize: ``"rank"`` 或 ``"zscore"``。

    Returns:
        pd.DataFrame: 含各因子原值、``{因子}_s`` 归一化列与 ``score``，
        按 ``score`` **降序**。

    Note:
        ``dropna()`` 不带 ``subset`` 是刻意的：**任一**基本面列缺失就不该
        参与打分。用 ``subset=SCORED_FACTORS`` 会让 PE 缺失的股票靠
        「只算剩下的因子」混进榜单。
    """
    _validate_columns(frame)
    scored = apply_bounds(frame).dropna().reset_index(drop=True)

    score = np.zeros(len(scored), dtype=np.float64)
    for col, (weight, direction) in FACTOR_WEIGHTS.items():
        values = rank_score(scored[col], direction) if normalize == "rank" else zscore(scored[col], direction)
        scored[f"{col}_s"] = values
        score += weight * values.to_numpy(dtype=np.float64)
    scored["score"] = score.astype(np.float32)
    return scored.sort_values(by=["score"], ascending=False).reset_index(drop=True)


def score_stock_rank(frame: pd.DataFrame) -> pd.DataFrame:
    """硬阈值过滤 + 分位（rank）归一化 + 加权打分。

    Args:
        frame: 截面数据，需含 ``code`` 及 :data:`FACTOR_BOUNDS` 中的全部列。

    Returns:
        pd.DataFrame: 含 ``code``、各因子原值、``{因子}_s`` 分位列与
        ``score`` 总分，按 ``score`` **降序**（分数越高越好，即最优在前）。

    Raises:
        KeyError: 缺少必需列。

    Note:
        流程：① 按 :data:`FACTOR_BOUNDS` 把越界值置 NaN；② 丢弃含 NaN 的行；
        ③ 每个因子取全截面分位并按方向翻正；④ 按权重加权。

        分位法对异常值稳健，适合与 :func:`score_stock_mean_std` 交叉验证。
    """
    return _score(frame, "rank")


def score_stock_mean_std(frame: pd.DataFrame) -> pd.DataFrame:
    """硬阈值过滤 + Z-score 归一化 + 加权打分。

    Args:
        frame: 列要求同 :func:`score_stock_rank`。

    Returns:
        pd.DataFrame: 结构同上，但 ``*_s`` 为 Z-score（可为负）。

    Raises:
        KeyError: 缺少必需列。

    Note:
        过滤条件与权重与 :func:`score_stock_rank` **完全相同**，区别只在
        归一化：Z-score 对异常值更敏感，排名法更稳健，两者常交叉验证取交集。
    """
    return _score(frame, "zscore")


def _top_codes(frame: pd.DataFrame, quantile: float) -> set:
    """取 ``score`` 最高的前 ``1 - quantile`` 比例股票代码。

    Args:
        frame: 打分结果（已按 ``score`` 降序）。
        quantile: 头部比例阈值。

    Returns:
        set: 股票代码集合。

    Note:
        两个打分函数均按 ``score`` **降序**返回，故直接取头部即可。

        **历史实现用 ``score >= quantile(quantile)`` 配合升序排列，实际选出
        的是得分最低的一批** —— 排序方向与筛选方向自相矛盾，而且完全
        不报错。这正是「只测函数不测语义」会漏掉的那类 bug。
    """
    if frame.empty:
        return set()
    n_top = max(1, int(round(len(frame) * (1.0 - quantile))))
    return set(frame["code"].head(n_top).astype(str))


def consensus_picks(frame: pd.DataFrame, quantile: float = 0.8) -> list[str]:
    """取两种打分法都排在前 ``quantile`` 分位的股票代码（交集）。

    Args:
        frame: 截面数据，列要求同 :func:`score_stock_rank`。
        quantile: 头部比例阈值，默认 0.8 表示取分数最高的 20%。
            取值须在 ``(0, 1)``；越接近 1 选出的股票越少。

    Returns:
        list[str]: 共识股票代码（升序去重）。任一方法筛不出股票则为空列表。

    Raises:
        ValueError: ``quantile`` 不在 ``(0, 1)`` 区间。

    Note:
        交叉验证的实用形式：排名法与 Z-score 法各自选出头部，只保留共识票。
        两种方法对异常值的敏感度不同，交集通常更稳。

        ``quantile=0.8`` 时选出约 20%，但因为要取**交集**，实际数量通常
        明显少于 20% —— 这正是「只买两种方法都认可」的代价与价值。
    """
    if not 0.0 < quantile < 1.0:
        raise ValueError(f"quantile 须在 (0, 1) 区间，收到 {quantile}")
    return sorted(_top_codes(score_stock_rank(frame), quantile) & _top_codes(score_stock_mean_std(frame), quantile))
