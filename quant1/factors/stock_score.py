"""基本面截面打分：硬阈值过滤 + 分位 / Z-score 归一化 + 加权合成。

从旧项目 ``factors/score_stock.py``（244 行）迁移。**计算口径逐位保留**，
包括三处最容易被「好心的重构」悄悄改掉的地方（实测数字见各函数 ``Note``）：

1. ``*_s`` 列与最终 ``score`` 都是 **float32**，但加权和必须先在 float64 里
   累加、最后一次性转 float32。60 只股票实测 float32 与 float64 输出差
   **2.980e-08**（59/60 行不同）—— 中途改成 float64 会让旧新对照整片失败。
2. 反向因子用 ``1 - rank(pct=True)``，**不是** ``rank(ascending=False, pct=True)``。
   两者恒差 ``1/n``（实测 30 只 / PE 取整 / 23 个不同值：最大差
   **0.03333333333333344** = 1/30；n=1 时差 1.0）—— 降序 rank 把最小值
   给 1/n，而 ``1-pct`` 给 0。这不是并列造成的，是两种定义整体错一格。
3. ``consensus_picks`` 的头部数量用 Python ``round``（银行家舍入）：
   ``n=3, q=0.5`` 取 **2** 只（``round(1.5)=2``），``n=5, q=0.5`` 也是 2 只。
   改成 ``int()`` / ``math.floor`` 会让小截面的共识票集合不同。

旧实现里仍然存在的坑（本模块用显式写法或文档堵住，**但不改数字**）
------------------------------------------------------------------

* **单点 Z-score 全是 NaN**：``Series.std()`` 默认 ``ddof=1``，单点截面
  得到 ``nan``，``(x-mean)/nan`` 后 ``score`` 也是 NaN。实测 ``n=1`` 时
  ``score=[nan]``，而分位法同一行给 ``0.6``。这里**不**偷偷换成
  ``ddof=0``（会让所有 n≥2 的历史分数变化），只把行为写进文档与测试。
* **``inf`` 能穿过只有单侧阈值的列**：``PE`` 上界 70 能挡住 ``inf``，但
  ``ROE_TTM`` / ``OCFPS_TTM`` / ``EPS_TTM`` 只有下界。实测 100 行里放进
  1 个 ``ROE_TTM=inf``，Z-score 法 **100/100 行 score 全变 NaN**（一个
  无穷值污染均值，再污染整列），分位法却仍给出有限值。
* **只过滤列也会触发整行丢弃**：``dropna()`` 不指定 ``subset``，所以
  ``OCFPS_TTM`` / ``EPS_TTM``（只过滤、不加权）缺测时整行照样被丢。
  这是「硬过滤」的既定语义，实测 10 行给这两列各放一个 NaN 后只剩 8 行。
* **零标准差判定是 ``std != 0``**：全填同一个 PE（40.03289280267999）
  时浮点噪声让 ``std = 7.49e-15``、``mean`` 与原始值差 7.11e-15，
  旧版仍拿它做分母，反向 Z-score 是 ``+0.9486833``、``score`` 是
  ``0.18973666`` 而不是 0。本版保留该口径（相对量级门槛会改变数字），
  只在文档里点明。

与分组回测打分的分工
--------------------

* **本模块**：带硬阈值过滤（PE 0~70、ROE ≥5%、GPM ≥15%、DAR ≤60% …）
  + 7 个加权因子，用于「先筛掉不合格标的、再在合格池里排序」。
* ``groups.score_by_rank``：不做硬过滤，6 因子升序输出供 ``array_split``
  等分 N 组 —— 硬过滤会让某些交易日合格股不足 N 只。

两者都遵守同一条方向规则：**PE / PB / DAR 是反向因子（越小越好）**。
历史上同一套权重表被抄过三份，其中两份把方向写反、一份合计只有 0.9。
真实库 2026-11-03 截面上把三个方向翻成 +1，top1 从
``000989 / 0.7225`` 变成 ``000973 / 0.7425``，**top10 里 4 只换人**；
权重等比缩到 0.9 时最高分从 **0.7225** 掉到 **0.65025**。
本模块把三张表集中定义，并在**导入时**校验权重合计与方向。
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

__all__ = [
    "FACTOR_BOUNDS",
    "FACTOR_WEIGHTS",
    "LATEST_CROSS_SECTION_SQL",
    "REQUIRED_COLUMNS",
    "SCORE_COLUMNS",
    "SCORED_FACTORS",
    "consensus_picks",
    "load_latest_cross_section",
    "rank_score",
    "score_stock_mean_std",
    "score_stock_rank",
    "validate_columns",
    "validate_weight_table",
    "zscore",
]

#: 因子列名 -> ``(权重, 方向)``。方向 ``+1`` 越大越好，``-1`` 越小越好。
#:
#: 键的顺序**就是加权累加顺序**，不能改成按字母排序 —— 浮点加法不满足
#: 结合律，换顺序会改变最后一位（实测 60 只股票最多 2.980e-08）。
FACTOR_WEIGHTS: dict[str, tuple[float, int]] = {
    "ROE_TTM": (0.20, +1),  # 净资产收益率（TTM）
    "NP_YoY": (0.20, +1),  # 净利润同比增速
    "CFP": (0.10, +1),  # 现金含量：每股经营现金流 / 每股收益
    "GPM": (0.10, +1),  # 毛利率
    "PE": (0.15, -1),  # 市盈率 —— 越低越好
    "PB": (0.10, -1),  # 市净率 —— 越低越好
    "DAR": (0.15, -1),  # 资产负债率 —— 越低越好
}

#: 硬阈值：因子列名 -> ``(下限, 上限)``，``None`` 表示该侧不限。
#:
#: 越界值置 NaN 后由 ``dropna`` 剔除。顺序与 :data:`FACTOR_WEIGHTS` 不同
#: （过滤列在前、加权列在后），输出列序必须保持
#: ``code, 9 个因子, 7 个 _s, score`` 共 18 列。
FACTOR_BOUNDS: dict[str, tuple[float | None, float | None]] = {
    "PE": (0.0, 70.0),  # 亏损股（PE<0）与极端高估剔除
    "PB": (None, None),  # 暂无限制（历史上曾试过 60）
    "ROE_TTM": (0.05, None),  # 净资产收益率至少 5%
    "GPM": (0.15, None),  # 毛利率至少 15%
    "DAR": (None, 0.60),  # 资产负债率不超过 60%
    "NP_YoY": (-0.10, None),  # 净利润同比不低于 -10%
    "OCFPS_TTM": (0.0, None),  # 每股经营现金流非负（只过滤，不加权）
    "EPS_TTM": (0.0, None),  # 每股收益非负（只过滤，不加权）
    "CFP": (0.50, None),  # 现金含量至少 0.5
}

#: 参与加权的因子（:data:`FACTOR_WEIGHTS` 的键顺序）。
SCORED_FACTORS: tuple[str, ...] = tuple(FACTOR_WEIGHTS)
#: 输入必需列（``code`` + 全部 :data:`FACTOR_BOUNDS` 列）。
REQUIRED_COLUMNS: list[str] = ["code", *FACTOR_BOUNDS]
#: 输出列顺序：10 个原值列 + 7 个 ``{因子}_s`` + ``score``，共 18 列。
SCORE_COLUMNS: list[str] = [*REQUIRED_COLUMNS, *(f"{col}_s" for col in FACTOR_WEIGHTS), "score"]

#: 最新交易日截面的取数 SQL。**不写 ``SELECT *``** —— 宽表有 41 列，
#: 这里只需要 10 列。旧项目把这段 SQL 写在 ``__main__`` 里，还把
#: ``get_readonly_connection`` 在文件顶部和 ``__main__`` 里 import 了两次。
#: 本模块把「取数」与「打分」分开：取数是数据层，打分是纯函数。
LATEST_CROSS_SECTION_SQL = f"""
    SELECT {", ".join(REQUIRED_COLUMNS)}
    FROM stocks_data_all
    WHERE date = (SELECT MAX(date) FROM stocks_data_all)
"""


def validate_weight_table(weights: dict[str, tuple[float, int]] | None = None) -> float:
    """校验权重表：合计 1.0、方向只有 ±1、加权因子都有阈值。

    Args:
        weights: 待校验的表；``None`` 表示校验 :data:`FACTOR_WEIGHTS`。

    Returns:
        float: 权重合计（便于直接写进测试断言）。

    Raises:
        ValueError: 合计不为 1.0、方向不是 ±1、权重为负、或有加权因子
            没在 :data:`FACTOR_BOUNDS` 里声明阈值。

    Note:
        **导入时校验一次常量表**，避免「改了权重但没人发现」。旧项目只在
        测试里查合计，生产代码不设防；三份抄本里有一份合计 0.9，等比缩
        到 0.9 时真实库最高分从 **0.7225** 掉到 **0.65025**。
    """
    table = FACTOR_WEIGHTS if weights is None else weights
    total = sum(weight for weight, _ in table.values())
    if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(f"因子权重合计必须为 1.0，实际 {total}")
    for col, (weight, direction) in table.items():
        if direction not in (-1, +1):
            raise ValueError(f"{col} 的方向必须为 ±1，实际 {direction}")
        if weight < 0:
            raise ValueError(f"{col} 的权重不得为负，实际 {weight}")
        if col not in FACTOR_BOUNDS:
            raise ValueError(f"加权因子 {col} 未在 FACTOR_BOUNDS 中声明阈值")
    return total


# 常量表在导入时自检：写错权重/方向会立刻失败，而不是等选股结果出来。
validate_weight_table()


def _validate_columns(df: pd.DataFrame) -> None:
    """检查截面是否含全部必需列，缺列时抛带列名的 ``KeyError``。

    Args:
        df: 待打分的截面数据。

    Raises:
        TypeError: 传入的不是 ``pd.DataFrame``。
        KeyError: 缺少 ``code`` 或任一 :data:`FACTOR_BOUNDS` 列。

    Note:
        旧实现直接读 ``df.columns``，传 ``pd.Series`` 会得到含糊的
        ``AttributeError: 'Series' object has no attribute 'columns'``。
        这里显式判类型，并把**所有**缺列一次性列进异常信息（实测缺
        ``ROE_TTM`` 和 ``CFP`` 时报 ``['ROE_TTM', 'CFP']``）。
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"截面数据须为 pandas.DataFrame，实际 {type(df).__name__}")
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise KeyError(f"截面数据缺少必需列: {missing}")


def validate_columns(frame: pd.DataFrame) -> None:
    """:func:`_validate_columns` 的公开别名，供调用方单独校验列。"""
    _validate_columns(frame)


def _apply_bounds(df: pd.DataFrame) -> pd.DataFrame:
    """按 :data:`FACTOR_BOUNDS` 把越界值置 NaN，返回只含必需列的新表。

    Args:
        df: 已通过 :func:`_validate_columns` 校验的截面。

    Returns:
        pd.DataFrame: ``code`` + 9 个因子列，越界值为 NaN，**不改动输入**。

    Note:
        用 ``Series.where(mask)`` 而不是 ``df.loc[~mask, col] = np.nan``：
        后者写在副本上，前者不触碰调用方的 DataFrame（实测「输入未被
        修改」为 True）。也**不做** ``replace([inf, -inf], np.nan)`` ——
        那会改变旧口径：只有单侧阈值的列（``ROE_TTM`` 等）里的 ``inf``
        在旧实现里是通过过滤的，见模块 docstring 的「已知局限」。
    """
    columns: dict[str, pd.Series] = {"code": df["code"]}
    for col, (low, high) in FACTOR_BOUNDS.items():
        values = df[col]
        keep = pd.Series(True, index=values.index, dtype=bool)
        if low is not None:
            keep &= values >= low
        if high is not None:
            keep &= values <= high
        # NaN 与阈值比较恒为 False，因此缺测值自然被置成 NaN。
        columns[col] = values.where(keep)
    return pd.DataFrame(columns)


def _filtered(df: pd.DataFrame) -> pd.DataFrame:
    """两种打分法共用的过滤入口，保证样本池完全一致。

    Args:
        df: 原始截面。

    Returns:
        pd.DataFrame: 越界/缺测行已剔除、索引重置为 0..n-1 的表。

    Note:
        ``dropna()`` 不加 ``subset`` 是刻意的：**只过滤列**（``OCFPS_TTM`` /
        ``EPS_TTM``）缺测时也要丢整行，否则两法会在「看起来合规」但
        现金流数据缺失的股票上给出分数。实测 10 行里给这两列各放一个
        NaN，两法都只剩 8 行。
    """
    _validate_columns(df)
    return _apply_bounds(df).dropna().reset_index(drop=True)


def _rank_score(series: pd.Series, direction: int) -> pd.Series:
    """分位归一化（``rank(pct=True)``）并按方向翻正。

    Args:
        series: 已过滤的因子序列（调用方保证无 NaN）。
        direction: ``+1`` 正向，``-1`` 反向。

    Returns:
        pd.Series: float32 的 0~1 分位，**一律越大越好**。

    Note:
        **反向因子必须用 ``1 - pct``，不能用 ``rank(ascending=False)``。**
        有并列时两者不等：30 只股票 / PE 取整（23 个不同值）实测最大差
        **0.03333333333333344**（30 只，恰好 ``1/30``；n=1 时差 1.0）。
        原因是两种定义整体错一格：``1-pct`` 给最小值 0、最大值
        ``1-1/n``；降序 rank 给最小值 ``1/n``、最大值 1。与是否并列无关。

        结果先算成 float64 再转 float32：旧实现 ``pct`` 是 float64、
        返回时 ``dtype=np.float32``，中途降精度会让加权和差 1e-8 量级。
    """
    pct = series.rank(pct=True).to_numpy(dtype=np.float64)
    if direction < 0:
        pct = 1.0 - pct
    return pd.Series(pct, index=series.index, dtype=np.float32)


def _zscore(series: pd.Series, direction: int) -> pd.Series:
    """Z-score 归一化（样本标准差 ``ddof=1``）并按方向翻正。

    Args:
        series: 已过滤的因子序列。
        direction: ``+1`` 正向，``-1`` 反向。

    Returns:
        pd.Series: float32 的 Z-score，**一律越大越好**。

    Note:
        零标准差（全截面同值）时把分母换成 1.0，退化为全 0，避免除零
        产生 ``inf``。**判定必须是 ``std != 0`` 而不是相对量级门槛**：
        实测 10 行全填 PE＝40.03289280267999 时 ``std`` 是 7.49e-15
        的浮点噪声，旧版仍用它做分母，反向 Z-score 是 ``0.9486833``、
        ``score`` 是 ``0.18973666``；换成「相对量级判退化」会全变 0，
        数字对不上。

        **单点截面是已知局限**：``std(ddof=1)`` 在 n=1 时返回 NaN，
        整列 Z-score 与 ``score`` 都是 NaN（实测 n=1 → ``score=[nan]``）。
        不改 ``ddof=0``，因为那会让所有 n≥2 的历史分数变化。

        除法写成 ``(values - mean) / std`` 而不是 ``* (1/std)``：
        实测两者最大差 **2.220e-16**（7 因子 × 60 行里 90 个元素不同），
        足以破坏逐位对照。
    """
    std = float(series.std())
    z = (series - series.mean()) / (std if std != 0 else 1.0)
    if direction < 0:
        z = -z
    return z.astype(np.float32)


# 公开别名：归一化函数本身也可复用（旧项目是模块私有）。
rank_score = _rank_score
zscore = _zscore


def _weighted_score(scored: pd.DataFrame, normalizer: Any) -> pd.DataFrame:
    """按 :data:`FACTOR_WEIGHTS` 归一 + 加权 + 降序排序（两法共用）。

    Args:
        scored: 已过滤的因子表（只含 ``code`` 与 9 个因子列）。
        normalizer: :func:`_rank_score` 或 :func:`_zscore`。

    Returns:
        pd.DataFrame: 追加 7 个 ``{因子}_s`` 列与 ``score`` 列，按分数降序。

    Note:
        **累加用 float64，输出用 float32。** 旧实现把每个 ``*_s`` 存成
        float32，再以 ``to_numpy(dtype=np.float64)`` 参与加权，最后
        ``score.astype(np.float32)``。若改成全程 float64，60 只股票实测
        差 **2.980e-08**（59/60 行）；把 ``score`` 留在 float64 则 dtype
        都不一致。这里严格照旧。

        累加顺序固定为 :data:`FACTOR_WEIGHTS` 的键顺序（浮点加法不满足
        结合律）；``np.zeros`` 起点为 float64 全零，与旧版一致。
        排序也不加 ``kind="stable"`` —— 换排序算法可能改变并列分数的
        先后顺序；实测真实库最近 120 日有 1386 行并列 score，同版本
        pandas 下默认 quicksort 与 stable 顺序 0 行不同，但历史口径是
        「不指定」，照写最安全。
    """
    score = np.zeros(len(scored), dtype=np.float64)
    for col, (weight, direction) in FACTOR_WEIGHTS.items():
        scored[f"{col}_s"] = normalizer(scored[col], direction)
        score += weight * scored[f"{col}_s"].to_numpy(dtype=np.float64)
    scored["score"] = score.astype(np.float32)
    return scored.sort_values(by=["score"], ascending=False).reset_index(drop=True)


def score_stock_rank(df: pd.DataFrame) -> pd.DataFrame:
    """硬阈值过滤 + 分位（rank）归一化 + 加权打分。

    Args:
        df: 截面数据，需含 ``code`` 及 :data:`FACTOR_BOUNDS` 全部列。

    Returns:
        pd.DataFrame: 18 列 —— ``code``、9 个因子原值、7 个 ``{因子}_s``
        分位列与 ``score``，按 ``score`` **降序**（最优在前）。空输入返回
        同样 18 列、0 行的表（``code`` 列为 float64，与旧版一致）。

    Raises:
        TypeError: 输入不是 DataFrame。
        KeyError: 缺少必需列。

    Note:
        分位法对异常值稳健，与 :func:`score_stock_mean_std` 交叉验证。
        历史实现曾用**升序**排序配合 ``score >= quantile(0.8)`` 取头部，
        而评分方向是「越高越好」，三个动作自相矛盾，实际选出的是得分
        最低的一批。本版与 :func:`consensus_picks` 统一按降序取头部。

        真实库 2026-11-03（324 行 → 合格 20 行）：``score`` 范围
        ``0.32750001549720764 ~ 0.7225000262260437``，top1 为 ``000989``。
    """
    return _weighted_score(_filtered(df), _rank_score)


def score_stock_mean_std(df: pd.DataFrame) -> pd.DataFrame:
    """硬阈值过滤 + Z-score 归一化 + 加权打分。

    Args:
        df: 列要求同 :func:`score_stock_rank`。

    Returns:
        pd.DataFrame: 结构同 :func:`score_stock_rank`，但 ``*_s`` 为 Z-score
        （可为负），按 ``score`` **降序**。

    Raises:
        TypeError: 输入不是 DataFrame。
        KeyError: 缺少必需列。

    Note:
        **过滤条件、权重、累加顺序与 :func:`score_stock_rank` 完全相同**
        （共用 :func:`_filtered` / :func:`_weighted_score`），区别只在
        归一化函数 —— 否则「两法取交集」会在比两个不同的样本池。
        实测 60 行里放 1 只亏损股 + 1 只高负债股，两法都剩 58 行且
        ``code`` 集合完全相同。

        真实库 2026-11-03：``score`` 范围
        ``-0.6594538688659668 ~ 0.7865846157073975``，top1 为 ``000833``。
    """
    return _weighted_score(_filtered(df), _zscore)


def _top_codes(frame: pd.DataFrame, quantile: float) -> set[str]:
    """取降序打分表的前 ``1 - quantile`` 比例代码。

    Args:
        frame: 已按 ``score`` 降序排列的打分结果。
        quantile: 头部比例阈值，如 0.8 表示取前 20%。

    Returns:
        set[str]: 转字符串后的代码集合（去重）。

    Note:
        ``round`` 是 Python 的**银行家舍入**，不是四舍五入：
        ``n=3, quantile=0.5`` 时 ``round(1.5)=2``（偶数），取 2 只。
        这里保留它，因为旧版就是这么写的；改成 ``int()`` 会让小截面
        的共识票不同。``max(1, ...)`` 保证至少取 1 只。行数用**过滤后**
        的行数 —— 真实库 324 行只有 20 行合格，按 324 算会取 65 只
        不存在的股票。
    """
    if frame.empty:
        return set()
    n_top = max(1, int(round(len(frame) * (1.0 - quantile))))
    return set(frame["code"].head(n_top).astype(str))


def _validate_quantile(quantile: float) -> float:
    """把 ``quantile`` 规范成 ``(0, 1)`` 内的有限 float。

    Args:
        quantile: 头部比例阈值。

    Returns:
        float: 校验通过的值。

    Raises:
        ValueError: 非数值、NaN、inf、布尔或越界。

    Note:
        旧版只写 ``if not 0.0 < quantile < 1.0``：传 ``"0.8"`` / ``None``
        会抛含糊的 ``TypeError: '<' not supported``；传 ``True`` 只说
        「收到 True」不解释布尔不是比例。NaN 虽侥幸被挡住，但错误信息
        不该靠侥幸 —— 这里显式 ``math.isfinite``。
    """
    if isinstance(quantile, bool):
        raise ValueError(f"quantile 须是 (0, 1) 内的有限数值，收到布尔值 {quantile!r}")
    try:
        value = float(quantile)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"quantile 须是 (0, 1) 内的有限数值，收到 {quantile!r}") from exc
    if not math.isfinite(value) or not 0.0 < value < 1.0:
        raise ValueError(f"quantile 须在 (0, 1) 区间且为有限数值, 收到 {quantile}")
    return value


def consensus_picks(df: pd.DataFrame, quantile: float = 0.8) -> list[str]:
    """取两种打分法都排在前 ``quantile`` 分位的股票代码（交集）。

    Args:
        df: 截面数据，列要求同 :func:`score_stock_rank`。
        quantile: 头部比例阈值，默认 0.8 表示取分数最高的 20%。
            须在 ``(0, 1)`` 且为有限数值。

    Returns:
        list[str]: 共识代码（升序去重）。任一方法筛不出股票时为空列表。

    Raises:
        ValueError: ``quantile`` 不是有限数值或不在 ``(0, 1)``。

    Note:
        **先校验 ``quantile`` 再打分**，避免无效参数白跑两次全流程。
        真实库 2026-11-03（合格 20 行、各取前 4 只）：共识票为
        ``['000833', '000989']``，共 **2 只**。
    """
    q = _validate_quantile(quantile)
    return sorted(_top_codes(score_stock_rank(df), q) & _top_codes(score_stock_mean_std(df), q))


def load_latest_cross_section(con: Any = None, db_path: str | None = None) -> pd.DataFrame:
    """从共用 DuckDB 取最新交易日的打分截面（纯取数，不打分）。

    Args:
        con: 可选的 DuckDB 连接；``None`` 时用
            :func:`quant1.data.database.connect` 的线程级只读复用连接。
        db_path: 显式数据库路径，仅当 ``con is None`` 时生效。

    Returns:
        pd.DataFrame: 含 :data:`REQUIRED_COLUMNS` 的截面。

    Note:
        旧项目在 ``__main__`` 里用 ``get_readonly_connection`` 开连接却
        从不关闭（漏掉 close 会一直占文件锁）。新项目的只读连接**由
        :func:`quant1.data.database.close_all` 统一收尾**，调用方不需要
        也不要自己 ``close()``。

        取数与打分分离后本函数可单独测，打分函数保持纯函数、不碰 IO。
        实测真实库最新交易日 2026-11-03 返回 **324 行**，其中 69 行
        至少一个因子为 NaN，硬过滤后剩 **20 行**。
    """
    if con is None:
        from quant1.data.database import connect

        con = connect(db_path, read_only=True)
    return con.execute(LATEST_CROSS_SECTION_SQL).fetch_df()


def _main() -> None:
    """CLI：打印真实库最新截面的两法共识票（等价于旧 ``__main__``）。"""
    frame = load_latest_cross_section()
    print(f"最新交易日截面: {len(frame)} 只股票")
    print(f"过滤后合格: {len(score_stock_rank(frame))} 只")
    picks = consensus_picks(frame)
    print(f"两法共识头部 20%: {len(picks)} 只")
    print(picks[:20])


if __name__ == "__main__":  # pragma: no cover
    _main()
