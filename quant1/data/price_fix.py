"""价格修正：份额折算修复 —— 旧项目踩过的坑，直接内建。

问题
----
新浪**不给 ETF 复权价**（``adjust="hfq"`` 与不复权 ``close`` 逐行相同）。
而 ETF 会做**份额折算/拆分**，不复权价出现巨大跳变 —— 那**不是收益**。

实测（旧项目，1691 只 ETF）：

============  =========================
项            数量
============  =========================
有 >15% 跳变  **234 只（13.8%）**
跳变总次数    **410 次**
最多的一只    5 次
============  =========================

三只中证1000 ETF 本该高度相关（同一个指数），因折算日不同，实测两两相关
只有 **0.025~0.101** —— 于是聚类把它们拆成 3 类、都被选成「代表标的」，
而它们是同一个东西。**不复权会直接毁掉相关性分析，不只是低估收益。**

修法
----
对每个 ``|日收益| > 阈值`` 的跳变，把当日价格比值当乘数，之后所有价格
除以它 —— 等价于把跳变拉平。**但必须有二次确认**（见下）。
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    import pandas as pd

logger = logging.getLogger(__name__)

#: 判定「份额折算」的单日收益阈值。
#: A 股 ETF 涨跌停 10%（主板）/20%（创业板科创板），跨境 ETF 无涨跌停。
#: 取 15% 是因为真实折算的跳变远大于此，而真实涨跌停达不到 15%。
SPLIT_THRESHOLD = 0.15

#: 真实折算的比值集合（1 拆 N = 1/N，N 合 1 = N）。
#:
#: **必须有这个白名单。** 旧项目实测反例：创业板 ETF ``159915`` 在
#: 2024-09-27 至 10-08 连涨 **+20.0% / +20.0%**（924 行情，创业板 20% 涨跌停），
#: 旧逻辑把它们当 3 次折算「修复」掉了，区间涨幅从 90% 被压到 58%
#: —— **修出来的错，比不修更糟**。
SPLIT_RATIOS: tuple[float, ...] = (
    0.5,
    0.333333,
    0.25,
    0.2,
    0.166667,
    0.125,
    0.1,
    0.05,
    0.01,
    2.0,
    3.0,
    4.0,
    5.0,
    6.0,
    8.0,
    10.0,
    20.0,
    100.0,
)
#: 比值匹配的相对容差。
RATIO_TOL = 0.08


def looks_like_split(ratio: float, tol: float = RATIO_TOL) -> bool:
    """跳变比值是否像一次真实的份额折算。

    Args:
        ratio: 当日收盘 / 前一日收盘。
        tol: 相对容差。

    Returns:
        bool: ``True`` 表示像折算。

    Note:
        **不能用对数判定。** 旧项目试过 ``log(ratio)/log(base)`` 是否整数，
        但 ``1.2`` 能被 ``6/5`` 凑出来（``log(1.2)/log(2) = 0.263``），
        在 0.08 容差下被判成 2 的幂 —— 真实大涨又被当成折算。
        显式集合没有这个歧义。
    """
    import math

    if not (math.isfinite(ratio) and ratio > 0):
        return False
    return any(abs(ratio - c) / c <= tol for c in SPLIT_RATIOS)


def detect_splits(
    prices: pd.Series,
    threshold: float = SPLIT_THRESHOLD,
    confirm_ratio: bool = True,
    split_if_beyond: float = 0.25,
) -> list[tuple[int, float]]:
    """检测价格跳变（份额折算/拆分）。

    Args:
        prices: 按日期升序的收盘价序列。
        threshold: 单日收益绝对值阈值。
        confirm_ratio: 是否做二次确认。
        split_if_beyond: 跳变幅度超过它时**无条件**视为折算，默认 0.25。
            A 股 ETF 单日最多 20%，超过 25% 必是份额调整。

    Returns:
        list[tuple]: ``[(位置, 比值), ...]``，位置是 ``prices`` 里的整数位置。

    Note:
        **返回位置而不是索引标签**。旧项目在这里踩过坑：返回标签后下游用
        ``np.searchsorted(dates, np.datetime64(位置))``，整数标签被当成
        epoch 纳秒或直接抛 ``ValueError``，异常又被 ``except`` 吞掉，
        于是修复**静默失效**（``hfq_close`` 与 ``close`` 逐位相同），
        只看「函数有没有报错」发现不了。
    """
    import numpy as np

    s = prices.dropna()
    if len(s) < 2:
        return []
    r = s.pct_change()
    prev = s.shift(1)
    pos = np.arange(len(s))[r.abs().to_numpy() > threshold]
    out = [(int(i), float(s.iloc[i] / prev.iloc[i])) for i in pos]
    if confirm_ratio:
        kept = []
        dropped = 0
        for i, rt in out:
            if looks_like_split(rt):
                kept.append((i, rt))
                continue
            # **二次判据：跳变幅度本身**。
            # A 股 ETF 单日涨跌停最多 20%（创业板科创板），超过 25% 的跳变
            # 无论比值是否落在整数比上，都必然是份额调整/分红送转，不是收益。
            #
            # 实测反例：中证1000 三只 ETF 各有 **两次** 跳变 —— 2022 年约
            # +115%（比值 2.77/2.12/2.14，白名单命中）和 2023 年约 +34%
            # （比值 1.34/1.33，**白名单不命中**）。只用白名单时第二次被
            # 当成「真实大涨」保留，于是修复后相关性只有 0.57，而正确值
            # 应接近 1.0。
            if abs(rt - 1.0) > split_if_beyond:
                kept.append((i, rt))
            else:
                dropped += 1
        if dropped:
            logger.info("按比值/幅度确认滤掉 %d 个伪跳变（真实大涨/大跌，非折算）", dropped)
        out = kept
    return out


def adjust_prices(
    frame: pd.DataFrame,
    price_cols: Sequence[str] = ("open", "close", "high", "low"),
    threshold: float = SPLIT_THRESHOLD,
    confirm_ratio: bool = True,
) -> pd.DataFrame:
    """按检测到的跳变构造**后复权**价格，写入 ``hfq_*`` 列。

    Args:
        frame: 单只 ETF 的长表，含 ``date`` 与价格列，按日期升序。
        price_cols: 要复权的列。
        threshold: 跳变阈值。
        confirm_ratio: 是否二次确认比值。

    Returns:
        pd.DataFrame: 副本，``hfq_*`` 已填；``attrs["n_splits"]`` 是折算次数。

    Note:
        **对每只单独调用** —— 跨标的共享一条乘数会把 A 的折算算到 B 头上。

        跳变日之后累积乘数，之前不受影响（与后复权定义一致）。
        方向是「跳变日之后除以比值」，等价于把跳变拉平。
    """
    import numpy as np
    import pandas as pd

    out = frame.sort_values("date").reset_index(drop=True).copy()
    if out.empty:
        out.attrs["n_splits"] = 0
        return out
    prices = pd.Series(out["close"].to_numpy(dtype=float), index=out.index)
    splits = detect_splits(prices, threshold, confirm_ratio)

    mult = np.ones(len(out))
    cum = 1.0
    for pos, ratio in sorted(splits, key=lambda x: x[0]):
        if ratio and abs(ratio) > 1e-12:
            cum /= ratio
        # ``pos`` 是**跳变那一天的**位置。跳变日的价格已经是折算后的新价，
        # 所以乘数从 ``pos`` 开始生效 —— 但若 ``pos == 0``（数据首行就是
        # 折算后价），则**整段都要乘**，否则首行与其余行基准不一致。
        #
        # 实测踩过：159845 的折算落在 position 1（首行之后第 1 行），
        # 早期实现从 pos 开始乘，首行仍是折算前的旧价（2.083），
        # 归一化后整段收益被扭曲，修复后相关性只有 0.57（应为 0.99）。
        mult[max(0, pos) :] = cum  # type: ignore[index]

    for col in price_cols:
        if col in out.columns:
            out["hfq_" + col] = out[col].to_numpy(dtype=float) * mult
    out.attrs["n_splits"] = len(splits)
    out.attrs["splits"] = splits
    return out


def adjust_panel(frame: pd.DataFrame, threshold: float = SPLIT_THRESHOLD, confirm_ratio: bool = True) -> pd.DataFrame:
    """对整个长表逐只修复，返回含 ``hfq_*`` 列的新表。

    Args:
        frame: 多标的长表（含 ``code`` / ``date`` / 价格列）。
        threshold: 跳变阈值。
        confirm_ratio: 是否二次确认比值。

    Returns:
        pd.DataFrame: 新表；``attrs["n_adjusted"]`` 是被修过的标的数。
    """
    import pandas as pd

    if frame is None or frame.empty:
        return frame
    pieces = []
    n_adj = 0
    for code, grp in frame.groupby("code", sort=False):
        fixed = adjust_prices(grp, threshold=threshold, confirm_ratio=confirm_ratio)
        if fixed.attrs.get("n_splits", 0) > 0:
            n_adj += 1
        fixed["code"] = code  # type: ignore[assignment]
        pieces.append(fixed)
    out = pd.concat(pieces, ignore_index=True)
    out.attrs["n_adjusted"] = n_adj
    logger.info("份额折算修复：%d / %d 只标的被修", n_adj, frame["code"].nunique())
    return out


def coverage_report(frame: pd.DataFrame, code_col: str = "code") -> dict:
    """统计折算覆盖情况（用于数据质量报告）。

    Args:
        frame: 长表。
        code_col: 代码列名。

    Returns:
        dict: ``{"n_codes", "n_with_splits", "ratio", "n_splits"}``。
    """
    n_codes = int(frame[code_col].nunique())
    n_with = 0
    total = 0
    for _, grp in frame.groupby(code_col, sort=False):
        s = detect_splits(grp.sort_values("date")["close"])
        if s:
            n_with += 1
            total += len(s)
    return {
        "n_codes": n_codes,
        "n_with_splits": n_with,
        "ratio": n_with / n_codes if n_codes else 0.0,
        "n_splits": total,
    }


def apply_to_view(view, threshold: float = SPLIT_THRESHOLD):
    """把折算修复作用到 :class:`~quant1.core.data_view.DataView`。

    Args:
        view: DataView。
        threshold: 跳变阈值。

    Returns:
        DataView: 新视图（含 ``hfq_*`` 列）。

    Note:
        返回值仍是 DataView，**保持时点语义** —— 修复只用历史价格，
        不引入未来信息（乘数是「跳变日之后」累积的，跳变日本身也是历史）。
    """
    from quant1.core.data_view import DataView

    fixed = adjust_panel(view.frame, threshold=threshold)
    return DataView._from_valid(fixed, view.as_of_date)


__all__ = [
    "RATIO_TOL",
    "SPLIT_RATIOS",
    "SPLIT_THRESHOLD",
    "adjust_panel",
    "adjust_prices",
    "apply_to_view",
    "coverage_report",
    "detect_splits",
    "looks_like_split",
]
