"""ETF 候选池：规模筛选、相关性聚类、代表性标的。

从旧项目 ``factors/etf_universe.py``（442 行）迁移。

筛选口径
--------
* **规模 > 20 亿**（用户给定）；
* **单价 < 10 元**（用户给定，保证 5 万本金能买得起一手）；
* 规模用 **60 日成交额中位数**作代理（见 :func:`size_proxy`）。

两个未来函数陷阱（2026-11 实测踩到，本模块负责堵住）
----------------------------------------------------
.. code-block:: text

    陷阱 1  size_proxy 取的是「数据末尾 60 日」中位数。
            默认 as_of=None 时 = 2026-08~11。站在 2022-12-22 回测起点的
            人**不可能知道 2026 年的成交额排名**。
            实测：用 2026 排名选前 3（中韩半导体/港股创新药/黄金）
            = 29.62% / 夏普 1.223；用 2022-12-22 正确时点选前 3
            （恒生科技/黄金/纳指）= **15.91% / 0.979**。夏普虚高 0.24。

    陷阱 2  调用方在外部做「历史 ≥ N 日」过滤时，若用全样本历史长度，
            刚上市的 ETF 会因为「后来涨了很久」而被纳入。
            实测 513310 在 2022-12-22 只有 **1 个交易日**数据，
            但全样本看是 937 日 —— 于是它被当成「有 3 年历史」纳入了回测。

**``as_of`` 是必填的，没有默认值。** 这是刻意的 —— 默认值一定会有人忘了传，
然后就变成用「数据末尾」当决策时点。
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

__all__ = [
    "CORR_LOOKBACK",
    "CORR_THRESHOLD",
    "MAX_PRICE",
    "MIN_CORR_OBS",
    "MIN_SIZE",
    "SIZE_LOOKBACK",
    "UNIVERSE_COLUMNS",
    "build_universe",
    "build_universe_asof",
    "cluster_by_corr",
    "cluster_walk_forward",
    "corr_matrix",
    "pick_representatives",
    "size_proxy",
]

#: 规模门槛（元）。用户要求的 20 亿。
MIN_SIZE = 2e9

#: 单价上限（元）。用户要求的 10 元。
MAX_PRICE = 10.0

#: 规模代理回看的交易日数。
SIZE_LOOKBACK = 60

#: 相关性聚类的距离门槛（``1 - corr > threshold`` 即分成两类）。
CORR_THRESHOLD = 0.6

#: 聚类用的相关矩阵回看天数。
CORR_LOOKBACK = 500

#: 相关性估计至少需要多少个有效观测。
#:
#: 60 个观测的相关系数标准误约 ``1/√60 ≈ 0.13`` —— 已经够区分「相关 0.9」
#: 与「相关 0.2」，但不足以区分 0.85 与 0.90。低于这个数就不该参与聚类。
MIN_CORR_OBS = 60

#: ``build_universe`` 的输出列。
UNIVERSE_COLUMNS = ("code", "price", "size_proxy", "n_obs", "start", "end")


def size_proxy(amount: pd.Series, lookback: int = SIZE_LOOKBACK) -> float:
    """用近 N 日成交额中位数作规模代理。

    Args:
        amount: 成交额序列（按日期升序）。
        lookback: 回看交易日数。

    Returns:
        float: 中位数成交额（元）；无有效值时 ``nan``。

    Note:
        **用中位数而不是均值**：ETF 偶有单日巨额申赎导致成交额暴增，
        均值会被少数几天拉高。实测某 ETF 均值是中位数的 3.7 倍。

        只取 ``> 0`` 的值：停牌日的成交额是 0，把它算进中位数会低估规模。
    """
    arr = np.asarray(amount, dtype=float)
    arr = arr[np.isfinite(arr) & (arr > 0)]
    if arr.size == 0:
        return float("nan")
    return float(np.median(arr[-lookback:]))


def build_universe(
    frame: pd.DataFrame,
    *,
    min_size: float = MIN_SIZE,
    max_price: float = MAX_PRICE,
    size_proxy_kind: str = "amount",
    as_of: str | None = None,
    min_days: int = 0,
) -> pd.DataFrame:
    """按「规模 + 单价」筛出 ETF 候选池。

    Args:
        frame: ``etf_data`` 长表（含 ``date``/``code``/``close``/``value``）。
        min_size: 规模门槛（元）。
        max_price: 单价上限（元）。
        size_proxy_kind: ``"amount"``（成交额代理，唯一可用）/ ``"shares"``。
        as_of: 截止日；``None`` 用最后一根 K 线（**生产路径不该用 None**）。
        min_days: 要求 ``as_of`` 之前至少多少个交易日的历史。

    Returns:
        pd.DataFrame: 每只 ETF 一行，列见 :data:`UNIVERSE_COLUMNS`，按规模降序。

    Raises:
        ValueError: ``size_proxy_kind`` 未知，或请求 ``"shares"``（无数据源）。

    Note:
        **``shares`` 分支刻意抛错而不是静默降级** —— 静默用成交额顶替真实市值
        会让「市值 > 20 亿」这个说法名不副实，而报告上看不出来。

        ``min_size``/``min_days`` 都只在 ``as_of`` 之前的数据上计算，
        因此只要显式传 ``as_of``，整个筛选过程就不含未来信息。

        **``n_obs`` 是 as_of 之前的行数。** 不要在外部改成全样本计数 ——
        那正是陷阱 2（实测 513310 在 2022-12-22 只有 1 个交易日数据，
        全样本看是 937 日）。
    """
    if size_proxy_kind == "shares":
        raise ValueError(
            "size_proxy='shares' 当前不可用：etf_data 表里 outstanding_shares/"
            "outstanding_market 覆盖率为 0（新浪 ETF 接口不返回份额）。"
            "要真实市值需先接 fund_etf_hist_em 的换手率反推份额。"
        )
    if size_proxy_kind != "amount":
        raise ValueError(f"size_proxy_kind 必须是 'amount' 或 'shares'，收到 {size_proxy_kind!r}")

    if frame is None or frame.empty:
        return pd.DataFrame(columns=list(UNIVERSE_COLUMNS))

    # **只取需要的列再复制。** 长表有 15 列（open/high/low/hfq_*/premium…），
    # 全量 ``frame.copy()`` 每个时点复制 115 万 × 15 列 —— 月频 119 个
    # 时点就是 20 亿个单元格的内存拷贝。这里只要 4 列。
    need = [c for c in ("code", "date", "close", "value") if c in frame.columns]
    work = frame[need].copy()
    # **已经是 datetime64 就不要再转。** ``pd.to_datetime`` 对 115 万行
    # 的 object 列要 0.1s 量级；调用方通常已经转过，重复转纯属浪费。
    if not pd.api.types.is_datetime64_any_dtype(work["date"]):
        work["date"] = pd.to_datetime(work["date"])
    if as_of:
        work = work[work["date"] <= pd.Timestamp(as_of)]
    work = work.dropna(subset=["close"])
    work = work[work["close"] > 0]

    # ---- 向量化：一次 groupby 拿到全部统计，不再逐只 Python 循环 ----
    #
    # 旧实现是 ``for code, grp in work.groupby("code")`` 里做
    # ``grp.sort_values("date")`` + ``size_proxy(amt)`` —— 1363 只标的
    # 每只都建一个子 DataFrame 并重排一次。实测 119 个时点（月频
    # 2016-2025）合计 **19.5s**，占整条回测路径的 80%。
    #
    # 向量化后：``groupby.agg`` 一次出价格/天数/起止日；
    # 规模代理用「组内对 >0 的成交额做滚动中位数」，语义与
    # :func:`size_proxy` **完全一致**（先过滤 >0，再取最后 N 个）。
    work = work.sort_values(["code", "date"], kind="stable").reset_index(drop=True)
    grouped = work.groupby("code", sort=False)

    agg = grouped.agg(
        price=("close", "last"),
        n_obs=("close", "size"),
        start=("date", "first"),
        end=("date", "last"),
    )
    if "value" in work.columns:
        # **关键：先过滤 <=0 再取每个窗口内的最后 60 个有效值的中位数。**
        # 直接对含 0 的序列 rolling 会低估规模（实测让 2023-12-31
        # 少选 3 只），与 :func:`size_proxy` 的口径不符。
        amt = work.loc[work["value"] > 0, ["code", "value"]].copy()
        if amt.empty:
            size = pd.Series(dtype=float, name="size_proxy")
        else:
            # 每行在「该只资产有效成交额序列」里的位置，用它取最后 N 个
            amt["_pos"] = amt.groupby("code", sort=False).cumcount()
            amt["_total"] = amt.groupby("code", sort=False)["value"].transform("size")
            # 只保留最后 SIZE_LOOKBACK 个有效值
            amt = amt[amt["_pos"] >= (amt["_total"] - SIZE_LOOKBACK)]
            size = amt.groupby("code", sort=False)["value"].median().rename("size_proxy")
        agg = agg.join(size, how="left")
    else:
        agg["size_proxy"] = np.nan
    out = agg.reset_index()
    out["code"] = out["code"].astype(str)
    # **列顺序必须与 ``UNIVERSE_COLUMNS`` 一致** —— 下游有按位置取列的代码，
    # 列序变了会静默错位（``n_obs`` 与 ``size_proxy`` 互换就是两次全错的筛选）。
    out = out[[c for c in UNIVERSE_COLUMNS if c in out.columns]]
    if out.empty:
        return out

    keep = (out["size_proxy"] >= min_size) & (out["price"] < max_price) & out["size_proxy"].notna()
    if min_days and int(min_days) > 0:
        # n_obs 已经是「as_of 之前的行数」（上面的 work 已按 as_of 截断），
        # 所以这里直接用，**不能**改成全样本计数。
        keep = keep & (out["n_obs"] >= int(min_days))

    logger.info(
        "ETF 池：%d 只 -> 规模代理>=%.0f亿 且 单价<%.0f元%s -> %d 只",
        len(out),
        min_size / 1e8,
        max_price,
        f" 且 历史>={min_days}日" if min_days else "",
        int(keep.sum()),
    )
    return out[keep].sort_values("size_proxy", ascending=False).reset_index(drop=True)


def corr_matrix(
    frame: pd.DataFrame,
    codes: Sequence[str],
    start: str,
    end: str,
    lookback: int = CORR_LOOKBACK,
) -> pd.DataFrame:
    """算一批 ETF 在某窗口内的日收益相关矩阵。

    Args:
        frame: 长表（含 ``date``/``code``/``close``）。
        codes: 参与计算的代码。
        start: 窗口起点（含）。**空字符串表示不设下界。**
        end: 窗口终点（含）。
        lookback: 最多使用的交易日数。

    Returns:
        pd.DataFrame: 相关矩阵（index/columns 都是 code）；数据不足时返回空表。

    Note:
        **必须先做份额折算修复，用 ``hfq_close``。** 不复权价的份额折算跳变
        会把相关性彻底毁掉：三只中证1000 ETF（本来相关 0.99+）在折算日不同
        的情况下实测两两相关只有 **0.025~0.101**，于是 2024 年的聚类把它们
        拆成 3 类、都被选成「代表标的」—— 而它们是同一个东西。

        所以优先取 ``hfq_close``；只有该列不存在时才退回 ``close``，
        并**明确告警**，不静默降级。

        **``start=""`` 会让 ``pd.Timestamp("")`` 变成 NaT**，比较全为 False，
        于是数据被清空、返回空矩阵 —— 而且**不报错**。这正是旧项目踩到的坑
        （聚类完全没生效，只按成交额取了前 20，但 ``n_clusters`` 显示 0
        才被发现）。现在空字符串/None 表示「不设下界」。
    """
    work = frame[frame["code"].isin(list(codes))].copy()
    if work.empty:
        return pd.DataFrame()
    work["date"] = pd.to_datetime(work["date"])
    if start:
        work = work[work["date"] >= pd.Timestamp(start)]
    work = work[work["date"] <= pd.Timestamp(end)]

    # **判「有数据」而不是判「列存在」。** 真实库实测 etf_data.hfq_close
    # 覆盖率 **0.0000**（1691 只全空）—— 只判列存在会拿到全 NaN 的价格矩阵，
    # 相关性全 NaN，聚类退化成「每只一簇」，而**没有一行报错**。
    # 这条检查是迁移时用真实库跑出来才发现的。
    price_col = "hfq_close" if "hfq_close" in work.columns and work["hfq_close"].notna().any() else "close"
    if price_col == "close":
        logger.warning(
            "corr_matrix 用未复权的 close —— 份额折算跳变会毁掉相关性估计。请先跑 data.price_fix 再传进来。"
            "（若 hfq_close 列存在但全空，也会走到这里。）"
        )
    work = work.rename(columns={price_col: "_px"})
    px = work.pivot_table(index="date", columns="code", values="_px")
    px = px.tail(lookback)
    ret = px.pct_change(fill_method=None)
    ret = ret.loc[:, ret.notna().sum() >= MIN_CORR_OBS]
    if ret.shape[1] < 2:
        return pd.DataFrame()
    return ret.corr(min_periods=MIN_CORR_OBS)


def cluster_by_corr(corr: pd.DataFrame, threshold: float = CORR_THRESHOLD) -> dict[str, int]:
    """按相关性做层次聚类（平均连接），返回每个 code 的簇编号。

    Args:
        corr: 相关矩阵。
        threshold: 距离门槛，``distance = 1 - corr``，高于它就分簇。

    Returns:
        dict: ``{code: cluster_id}``，簇编号按「簇内最小原始下标」排序；
        无法聚类时每只单独一簇。

    Note:
        **不用 ``corr > threshold`` 做连通分量** —— 那会产生「链式合并」：
        A~B 高相关、B~C 高相关，但 A~C 完全不相关，结果三者被并成一簇。
        层次聚类用**平均连接**衡量簇间距离，能避免这条链。

        复杂度 O(n³)：ETF 数量筛完后通常 < 100，可接受。换成 scipy 的
        ``linkage`` 能到 O(n²)，但那引入一个只为 100 个点的依赖 —— 不值得。

        缺失相关按「完全不相关」（距离 1）处理，而不是丢弃 —— 丢弃会让
        相关性估计失败的 ETF 全部消失，而它们恰恰可能是独立的资产类别。
    """
    codes = list(corr.index)
    if len(codes) < 2:
        return {c: i for i, c in enumerate(codes)}

    dist = 1.0 - corr.to_numpy(dtype=float)
    dist = np.clip(np.nan_to_num(dist, nan=1.0), 0.0, 2.0)
    np.fill_diagonal(dist, 0.0)

    clusters: list[list[int]] = [[i] for i in range(len(codes))]
    while len(clusters) > 1:
        best = None
        best_d = float("inf")
        for a in range(len(clusters)):
            for b in range(a + 1, len(clusters)):
                ia, ib = clusters[a], clusters[b]
                d = float(dist[np.ix_(ia, ib)].mean())
                if d < best_d:
                    best_d = d
                    best = (a, b)
        if best is None or best_d > threshold:
            break
        a, b = best
        clusters[a] = clusters[a] + clusters[b]
        clusters.pop(b)

    out: dict[str, int] = {}
    for cid, members in enumerate(sorted(clusters, key=min)):
        for i in members:
            out[codes[i]] = cid
    return out


def pick_representatives(
    universe: pd.DataFrame,
    clusters: dict[str, int],
    size_col: str = "size_proxy",
) -> pd.DataFrame:
    """每个簇取规模代理最大的 ETF 作为代表标的。

    Args:
        universe: :func:`build_universe` 的输出。
        clusters: :func:`cluster_by_corr` 的输出。
        size_col: 用作排序的列名。

    Returns:
        pd.DataFrame: 每簇一行，含 ``cluster``/``code``/``price``/
        ``size_proxy``/``n_members``，按规模降序。

    Note:
        只保留**既有候选池资格、又有簇编号**的 ETF。簇里若只有候选池外
        的成员，这个簇整个消失 —— 那是正确的（候选池外的不该被选）。
    """
    cols = ["cluster", "code", "price", "size_proxy", "n_members"]
    if universe is None or universe.empty:
        return pd.DataFrame(columns=cols)
    work = universe.copy()
    work["cluster"] = work["code"].map(clusters)
    work = work[work["cluster"].notna()]
    if work.empty:
        return pd.DataFrame(columns=cols)

    rows: list[dict[str, object]] = []
    for cid, grp in work.groupby("cluster"):
        top = grp.sort_values(size_col, ascending=False).iloc[0]
        rows.append(
            {
                "cluster": int(cid),
                "code": str(top["code"]),
                "price": float(top["price"]),
                "size_proxy": float(top[size_col]),
                "n_members": int(len(grp)),
            }
        )
    return pd.DataFrame(rows).sort_values("size_proxy", ascending=False).reset_index(drop=True)


def cluster_walk_forward(
    frame: pd.DataFrame,
    universe: pd.DataFrame,
    years: Sequence[int],
    *,
    lookback_years: int = 2,
    threshold: float = CORR_THRESHOLD,
) -> pd.DataFrame:
    """**走前聚类**：第 y 年只用 ``[y-lookback, y-1]`` 年的相关矩阵选代表标的。

    Args:
        frame: 长表。
        universe: 候选池（已按规模/价格筛过）。
        years: 要生成代表标的的年份列表。
        lookback_years: 训练窗口年数。
        threshold: 聚类距离门槛。

    Returns:
        pd.DataFrame: 每 ``(year, cluster)`` 一行，含 ``year``/``cluster``/
        ``code``/``price``/``size_proxy``。

    Note:
        **这是与「全样本聚类」的关键区别**：全样本看起来能挑出「最不相关的
        一组」，但那用了未来信息。走前口径下每年的代表标的会变 ——
        变化本身是可接受（甚至期望）的，只要每年只用当年可得的信息。
    """
    cols = ["year", "cluster", "code", "price", "size_proxy"]
    codes = list(universe["code"]) if universe is not None and not universe.empty else []
    if not codes:
        return pd.DataFrame(columns=cols)

    rows: list[dict[str, object]] = []
    for y in years:
        train_start = f"{int(y) - int(lookback_years)}-01-01"
        train_end = f"{int(y) - 1}-12-31"
        sub_univ = build_universe(frame[frame["date"] <= pd.Timestamp(train_end)], size_proxy_kind="amount")
        if sub_univ.empty:
            continue
        sub_codes = [c for c in codes if c in set(sub_univ["code"])]
        if len(sub_codes) < 2:
            continue
        cm = corr_matrix(frame, sub_codes, train_start, train_end)
        if cm.empty:
            continue
        cl = cluster_by_corr(cm, threshold)
        reps = pick_representatives(sub_univ[sub_univ["code"].isin(sub_codes)], cl)
        for r in reps.itertuples(index=False):
            rows.append({"year": int(y), "cluster": int(r.cluster), "code": r.code, "price": r.price, "size_proxy": r.size_proxy})
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=cols)


#: 预计算缓存：``{(data_id, as_of): DataFrame}``。
#:
#: **为什么要缓存。** ``build_universe_asof`` 每次调用都要：
#:   1. 复制并过滤整张长表（``frame.copy()`` + ``date <= as_of``）；
#:   2. ``groupby("code")`` 对每只算一遍「最近价 / 规模代理 / 历史天数」。
#: 在月频调仓里它被调用 119 次（2016-2025 的 120 个月），每次都是
#: **1363 只 ETF × 115 万行**的扫描 —— 实测占整条回测路径的 **80%**
#: （``build_nav`` 24.96s 里它占 19.5s）。
#:
#: 缓存按 ``as_of`` 键，因为不同调仓点的候选池本来就不同。
#: ``data_id`` 是**内容指纹**（行数 + 代码数 + 最早/最晚日期），
#: 同一份数据在不同调用间复用；换了数据就自动失效。
_UNIVERSE_CACHE: dict[tuple[str, str, float, float, int], pd.DataFrame] = {}
_UNIVERSE_CACHE_MAX = 256


def _data_id(frame: pd.DataFrame) -> str:
    """数据的轻量指纹（避免「同一份数据」被当成不同的算）。"""
    if frame is None or frame.empty:
        return "empty"
    codes = frame["code"] if "code" in frame.columns else None
    dates = frame["date"] if "date" in frame.columns else None
    n_codes = int(codes.nunique()) if codes is not None else 0
    first = str(dates.min())[:10] if dates is not None and len(dates) else ""
    last = str(dates.max())[:10] if dates is not None and len(dates) else ""
    return f"{len(frame)}:{n_codes}:{first}:{last}"


def build_universe_asof(
    frame: pd.DataFrame,
    as_of: str,
    *,
    min_size: float = MIN_SIZE,
    max_price: float = MAX_PRICE,
    min_days: int = 250,
) -> pd.DataFrame:
    """**时点严格**的候选池构造：``as_of`` 之后的数据一律不看。

    Args:
        frame: ``etf_data`` 长表。
        as_of: 决策时点（**必填**）。
        min_size: 规模门槛（元）。
        max_price: 单价上限（元）。
        min_days: 要求 ``as_of`` 之前至少多少个交易日（默认 250，约 1 年）。

    Returns:
        pd.DataFrame: 候选池，额外带 ``hist_days`` 列（``as_of`` 前实际天数）。

    Raises:
        ValueError: ``as_of`` 为空，或该时点没有任何有效数据。

    Note:
        **``as_of`` 是必填的，没有默认值。** 这是刻意的 —— 默认值一定会有人
        忘了传，然后就变成用「数据末尾」当决策时点，也就是未来函数。
        本项目已经因此虚高过一次（**夏普 1.223 vs 真实的 0.979**）。

        与 :func:`build_universe` 的区别：

        * 本函数把 ``min_days`` **在 as_of 之前**统计（不是全样本天数）；
        * 返回的 ``hist_days`` 让调用方能复核「这只当时到底有多少历史」。

        重复截断（这里一次 + ``build_universe`` 内部一次）是刻意的：
        ``build_universe`` 是公开 API，可能被单独调用；本函数不能假设
        调用方一定传了 ``as_of``。
    """
    if not as_of:
        raise ValueError("build_universe_asof 必须显式给 as_of —— 不给就是未来函数")

    # 缓存：同一份数据、同一 as_of、同一组阈值 → 直接复用
    key = (_data_id(frame), str(as_of), float(min_size), float(max_price), int(min_days))
    hit = _UNIVERSE_CACHE.get(key)
    if hit is not None:
        return hit.copy()

    work = frame.copy()
    work["date"] = pd.to_datetime(work["date"])
    cut = pd.Timestamp(as_of)
    work = work[work["date"] <= cut]
    if work.empty:
        raise ValueError(f"as_of={as_of} 之前没有任何数据")

    hist = work.groupby("code").size().rename("hist_days")
    out = build_universe(work, min_size=min_size, max_price=max_price, as_of=as_of, min_days=min_days)
    if out.empty:
        return out
    out = out.merge(hist, left_on="code", right_index=True, how="left")
    logger.info(
        "时点 %s 的候选池：%d 只（成交额>=%.0f亿, 单价<%.0f元, 历史>=%d日）",
        as_of,
        len(out),
        min_size / 1e8,
        max_price,
        min_days,
    )
    # 缓存容量上限：LRU 风格（dict 保序，淘汰最早的）
    if len(_UNIVERSE_CACHE) >= _UNIVERSE_CACHE_MAX:
        _UNIVERSE_CACHE.pop(next(iter(_UNIVERSE_CACHE)))
    _UNIVERSE_CACHE[key] = out.copy()
    return out
