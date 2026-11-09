"""因子动物园：全市场面板 + 分位回测 + 稳健性检验。

与 :mod:`quant1.factors.calc` 的分工
------------------------------------
``calc`` 回答「一个因子怎么算」；本模块回答「一堆因子里哪些真的能赚钱」——
它需要**面板化**的数据结构（一次加载、所有因子复用）和一套防未来函数的
撮合逻辑。

为什么单独一个模块
------------------
旧项目的 ``scripts/factor_zoo.py`` 1,597 行把三件事混在一起：
面板加载 / 39 个因子公式 / 回测与报告。这里拆成：

* :class:`Panel` —— 面板 + 缓存（掩码、每日行下标、代码索引、未来收益）
* :func:`backtest_quantile` —— 分位回测（撮合口径与 :mod:`quant1.engine` 一致）
* :func:`equal_weight_benchmark` —— 等权基准（**含退市股估值**）
* :func:`factor_ic` / :func:`_ic_stats` —— 日度截面 IC
* :func:`split_panel` —— 分段稳健性

因子公式本身**不在这里** —— 已迁到 :mod:`quant1.factors.calc`（26 个 zoo
因子）与 :mod:`quant1.factors.calc` 的 ``ZOO_FACTORS`` 注册表。本模块的
``build_candidates`` 只是把两者拼起来，供一次性评估用。

关键口径（旧项目踩过的坑，全部保留）
------------------------------------
1. **持仓按股票代码索引，不按行下标** —— 行下标每天都在变，用行下标会让
   第二天起全部「忘记」已有持仓，每期全量重买。实测换手率虚高到 4.19
   （理论约 1.0），成本吃掉全部 alpha。
2. **退市股用最后有效收盘价继续估值** —— 只对「当日出现的行」求和会让
   退市 / 停牌当天这笔持仓从净值里消失，相当于凭空按 0 元卖出。实测全市场
   2010~2026 基准因此被低估 **0.74pp**（2.69% → 3.43%）。
3. **涨跌停按开盘价判** —— 按开盘价成交就该判开盘。分买卖方向：涨停买不进、
   跌停卖不出。全程用**原始价**，复权价是量纲错误。
4. **等权基准要动态分配预算** —— 早期 A 股价格很高（2010 年中位 51.5 元），
   按 ``cash/len(sel)`` 均分时一半以上股票连一手都买不起，实际只投入 39%
   资金，基准变成「60% 现金 + 40% 股票」，年化被拉低到 −2.9%。
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from quant1.factors.by_code import (
    group_bounds,
    pct_change_by_code,
    rolling_max_by_code,
    rolling_mean_by_code,
    rolling_min_by_code,
    rolling_skew,
    rolling_std_by_code,
)
from quant1.metrics.performance import TRADING_DAYS_PER_YEAR

logger = logging.getLogger(__name__)

#: 默认评估区间。
DEFAULT_START = "2010-01-01"
DEFAULT_END = "2026-11-06"
#: 默认持有期（交易日）。
DEFAULT_HOLD = 20
#: 默认持仓只数。
DEFAULT_N_HOLD = 50
#: 默认初始资金。
DEFAULT_CASH = 1_000_000.0
#: 一手股数。
LOT_SIZE = 100
#: 等额预算里留给费用的比例。
CASH_USAGE_RATIO = 0.98

#: A 股股票代码前缀。
#:
#: **白名单**而不是黑名单：库里实测混进过 ETF ``512690``（1812 行，2019-05
#: 起）。ETF 没有财务数据、没有涨跌停、不适用 ST 规则，混在股票池里会直接
#: 污染因子截面排名与等权基准。
#:
#: 60x 沪市主板 / 68x 科创板 / 00x 深市主板（含原中小板 002）/ 30x 创业板。
STOCK_PREFIXES: tuple[str, ...] = ("60", "68", "00", "30")

#: 加载面板需要的列（财务列全取 —— 候选因子可能用到任意一列）。
PANEL_COLUMNS: tuple[str, ...] = (
    "date",
    "code",
    "open",
    "close",
    "high",
    "low",
    "hfq_open",
    "hfq_close",
    "volume",
    "value",
    "turnover",
    "outstanding_shares",
    "outstanding_market",
    "PE",
    "PB",
    "PEG",
    "ROE",
    "ROE_TTM",
    "GPM",
    "NPM",
    "NP_YoY",
    "REV_YoY",
    "EPS",
    "EPS_TTM",
    "BVPS",
    "DAR",
    "CRPS",
    "REPS",
    "OCFPS",
    "OCFPS_TTM",
    "CFP",
    "ROA",
    "NP",
    "NP_TTM",
    "Core_NP",
    "REV",
    "REV_TTM",
)


@dataclass
class Panel:
    """一次加载的全市场面板，供所有候选因子复用。

    Attributes:
        frame: 长表，含 code/date/价格/成交量/换手/财务列。
        codes: 每行的股票代码（与 frame 同序）。
        dates: 每行的日期。
        close: 后复权收盘价。
        open_: 后复权开盘价。
        raw_open: 不复权开盘价（涨跌停判定用）。
        raw_high: 不复权最高价。
        raw_low: 不复权最低价。
        volume: 成交量。
        value: 成交额。
        limit_masks: 缓存的 ``(禁买, 禁卖)`` 掩码。
        day_rows: 缓存的每日行下标。
        code_index: 缓存的 ``(唯一代码, 每行代码下标)``。
        cache: 通用缓存（如 ``("fwd", hold) -> forward_returns``）。
        day_cache: 截面分组缓存。
    """

    frame: pd.DataFrame
    codes: np.ndarray
    dates: np.ndarray
    close: np.ndarray
    open_: np.ndarray
    raw_open: np.ndarray
    raw_high: np.ndarray
    raw_low: np.ndarray
    volume: np.ndarray
    value: np.ndarray
    # 面板级缓存：价格、代码、日期固定后，掩码与索引与具体因子无关。
    limit_masks: tuple[np.ndarray, np.ndarray] | None = None
    day_rows: list[np.ndarray] | None = None
    code_index: tuple[np.ndarray, np.ndarray] | None = None
    # 通用缓存：如 ``("fwd", hold) -> forward_returns``。所有因子共用同一份
    # 未来收益；旧实现每个因子都重算一次（每次约 0.4s × 39 个候选）。
    #
    # 值的类型不统一：``("fwd", hold)`` 存 ndarray，``("split_groups", ...)``
    # 存 ``List[np.ndarray]``。用 ``object`` 而不是 union —— 后者会让每处
    # 取值都要 cast，而这些值都是本模块自己写进去的。
    cache: dict[tuple[str, int], object] = field(default_factory=dict)
    day_cache: dict[tuple[int, int], list[np.ndarray]] = field(default_factory=dict)

    @property
    def n_rows(self) -> int:
        """行数。"""
        return len(self.codes)

    def subset(self, mask: np.ndarray, with_frame: bool = True) -> Panel:
        """按行掩码取子面板，各数组保持同序等长。

        **不要手写逐字段拷贝** —— 加字段时漏改任何一处，那个字段就会在
        子面板里变成旧面板的完整长度，``codes[mask]`` 与 ``frame`` 长度
        不一致，报错位置离真正原因很远（通常在某个 for 循环里）。

        Args:
            mask: 布尔行掩码，长度等于当前行数。
            with_frame: 是否切 ``frame``。**不需要 DataFrame 时务必传
                ``False``**：对 500 万行的 frame 做布尔索引 + ``reset_index``
                实测 160ms，而切 10 个 numpy 数组只要 30ms。

        Returns:
            Panel: 子面板；缓存的掩码 / 索引**不继承**（它们与具体行集合绑定）。

        Raises:
            ValueError: 掩码长度不符。
        """
        m = np.asarray(mask, dtype=bool)
        if len(m) != self.n_rows:
            raise ValueError(f"掩码长度 {len(m)} 与面板行数 {self.n_rows} 不符")
        frame = self.frame.loc[m].reset_index(drop=True) if with_frame else self.frame.iloc[0:0]
        return Panel(
            frame=frame,
            codes=self.codes[m],
            dates=self.dates[m],
            close=self.close[m],
            open_=self.open_[m],
            raw_open=self.raw_open[m],
            raw_high=self.raw_high[m],
            raw_low=self.raw_low[m],
            volume=self.volume[m],
            value=self.value[m],
        )


# --------------------------------------------------------------------------
# 取数
# --------------------------------------------------------------------------


def load_panel(start: str = DEFAULT_START, end: str = DEFAULT_END, max_codes: int = 0, db_path: str | None = None) -> Panel:
    """从 DuckDB 加载全市场面板。

    会剔掉两类脏数据：

    1. **非股票标的** —— 库里实测混进过 ETF ``512690``。按
       :data:`STOCK_PREFIXES` 白名单过滤。
    2. **脏交易日** —— 库里存在零星脏行（实测 2026-10-26 和 10-27 各只有
       1 只股票，而前后每天都 1796 只）。这种日子留在面板里会让末日估值
       把所有持仓都丢掉，净值凭空崩溃（实测基准从 +6% 变 −18%）。

    Args:
        start: 起始日期。
        end: 结束日期。
        max_codes: 限制股票数（0 表示全部）。调试时用小值。
        db_path: 数据库路径。

    Returns:
        Panel: 按 ``code`` / ``date`` 升序的长表及各列 numpy 视图。

    Raises:
        ValueError: 区间内没有任何行情行。

    Note:
        日期一律**参数绑定**；代码前缀是模块常量（无注入面），但为统一
        风格也一并绑定。

        ``max_codes`` 按 **md5** 抽样，不用 ``ORDER BY count(*) DESC`` ——
        后者取到的是历史上存在最久的股票，退市 / 短历史股票天然被排除，
        是幸存者偏差。
    """
    from quant1.data.database import connect, database_path, fetch_frame

    con = connect(db_path or database_path(None), read_only=True)
    cols = ", ".join(f'"{c}"' for c in PANEL_COLUMNS)
    prefix_sql = " OR ".join(f"substr(t.code, 1, 2) = '{p}'" for p in STOCK_PREFIXES)
    daily_prefix_sql = " OR ".join(f"substr(stocks_data_all.code, 1, 2) = '{p}'" for p in STOCK_PREFIXES)

    # 脏交易日守卫：当日股票数 < 全区间日中位数的 10% 就整日剔除。
    # 用相对门槛而非绝对值，因为早期（1990 年代）本来就只有几十只股票。
    sql = f"""
        WITH daily AS (
            SELECT date, count(*) AS n FROM stocks_data_all
            WHERE date >= ? AND date <= ?
              AND ({daily_prefix_sql})
            GROUP BY date
        ), thr AS (
            SELECT median(n) * 0.10 AS cut FROM daily
        )
        SELECT {cols}
        FROM stocks_data_all t
        JOIN daily d USING (date)
        CROSS JOIN thr
        WHERE t.date >= ? AND t.date <= ?
          AND t.hfq_close IS NOT NULL AND t.hfq_close > 0
          AND d.n >= thr.cut
          AND ({prefix_sql})
    """
    params: list = [start, end, start, end]
    if max_codes:
        sql += """
          AND t.code IN (
            SELECT code FROM stocks_data_all
            WHERE date >= ? AND date <= ?
            GROUP BY code ORDER BY md5(code) LIMIT ?
          )
        """
        params.extend([start, end, int(max_codes)])
    sql += " ORDER BY t.code, t.date"
    frame = fetch_frame(con, sql, params)
    if frame.empty:
        raise ValueError(f"{start} ~ {end} 区间内没有任何行情行")
    for col in PANEL_COLUMNS:
        if col not in ("date", "code"):
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
    return Panel(
        frame=frame,
        codes=frame["code"].to_numpy(),
        dates=frame["date"].to_numpy(),
        close=frame["hfq_close"].to_numpy(dtype=float),
        open_=frame["hfq_open"].to_numpy(dtype=float),
        raw_open=frame["open"].to_numpy(dtype=float),
        raw_high=frame["high"].to_numpy(dtype=float),
        raw_low=frame["low"].to_numpy(dtype=float),
        volume=frame["volume"].to_numpy(dtype=float),
        value=frame["value"].to_numpy(dtype=float),
    )


# --------------------------------------------------------------------------
# 面板级缓存
# --------------------------------------------------------------------------


def iter_day_groups(dates: np.ndarray, step: int = 1, cache: dict[tuple[int, int], list[np.ndarray]] | None = None) -> Iterator[np.ndarray]:
    """按交易日分组，产出每日的**行下标**，可每隔 ``step`` 天取一个。

    这段「排序 → 找日期变化点 → 切片」的样板在 3 个地方重复过
    （``factor_ic`` / ``_ic_positive_ratio`` / ``_quantile_cagr``）。重复的
    代价不是行数，而是**改口径时漏改一处**。

    Args:
        dates: 每行的日期（可与行序不同序）。
        step: 每隔多少个交易日取一组；1 表示每天都要。
        cache: 可选的 ``{(id(dates), step): 每日行下标}`` 缓存。

    Returns:
        Iterator[np.ndarray]: 每次产出该交易日所有行的下标数组，按时间升序。

    Raises:
        ValueError: ``step < 1``。

    Note:
        键里带 ``id(dates)`` 是**必需的**：同一个缓存 dict 若被不同面板复用，
        只按 ``step`` 索引会把行下标套到另一份日期数组上 —— 静默错位，
        数字看着正常。

        ``step`` 的计数基准是**数据里出现过的交易日**，不是日历日。
    """
    if step < 1:
        raise ValueError(f"step 至少为 1，当前 {step}")
    key = (id(dates), step)
    if cache is not None and key in cache:
        yield from cache[key]
        return
    order = np.argsort(dates, kind="stable")
    sd = dates[order]
    chg = np.r_[True, sd[1:] != sd[:-1]]
    starts = np.flatnonzero(chg)
    ends = np.r_[starts[1:], len(order)]
    out: list[np.ndarray] = []
    for k, (ds, de) in enumerate(zip(starts, ends, strict=True)):
        if k % step != 0:
            continue
        out.append(order[ds:de])
    if cache is not None:
        cache[key] = out
    yield from out


def panel_day_rows(panel: Panel) -> list[np.ndarray]:
    """返回各交易日的行下标，结果缓存到面板。"""
    if panel.day_rows is None:
        panel.day_rows = list(iter_day_groups(panel.dates))
    return panel.day_rows


def panel_code_index(panel: Panel) -> tuple[np.ndarray, np.ndarray]:
    """返回 ``(唯一代码, 每行对应的代码下标)``，结果缓存到面板。

    面板由 SQL 的 ``ORDER BY code, date`` 产出，代码列**已经分块有序**，
    所以唯一代码与逆下标都能一次线性扫描得到，不必 ``np.unique`` ——
    后者要对 594 万个 Python ``str`` 做排序 + 去重，实测 0.73s，而回测
    本身只要 0.07s。

    Args:
        panel: 面板。

    Returns:
        tuple: ``(唯一代码数组, 每行的代码下标)``。

    Note:
        只在**代码块内**比较 ``codes[1:] != codes[:-1]``：字符串比较次数
        从 O(n log n) 降到 O(n)，且不分配中间排序索引。
    """
    if panel.code_index is None:
        codes = panel.codes
        n = len(codes)
        if n == 0:
            panel.code_index = (np.empty(0, dtype=codes.dtype), np.empty(0, dtype=np.intp))
        else:
            # 块边界：与前一行的代码不同即为新块起点。
            change: np.ndarray = np.empty(n, dtype=bool)
            change[0] = True
            np.not_equal(codes[1:], codes[:-1], out=change[1:])
            starts = np.flatnonzero(change)
            # 每行属于第几个块 = 块起点的累计计数。
            inverse: np.ndarray = np.cumsum(change) - 1
            panel.code_index = (codes[starts], inverse.astype(np.intp, copy=False))
    return panel.code_index


def limit_masks(panel: Panel) -> tuple[np.ndarray, np.ndarray]:
    """构造涨跌停掩码 ``(禁买, 禁卖)``。

    判据是「**开盘价是否已经封板**」—— 按开盘价成交就该判开盘。分买卖方向：
    涨停买不进、跌停卖不出。板块幅度按代码前缀区分（主板 10%、创业板 /
    科创板 20%）。全程用**原始价**，复权价是量纲错误。

    Args:
        panel: 面板数据。

    Returns:
        tuple: ``(禁买掩码, 禁卖掩码)``。

    Note:
        容差 0.5% 是为了避开浮点与四舍五入：``9.95/9.95`` 算出来是
        ``1.0000000000000002``，没有容差会被判成 0.0002% 的涨幅。
    """
    if panel.limit_masks is not None:
        return panel.limit_masks
    codes = panel.codes
    limit = np.full(len(codes), 0.10)
    # 复用 ``panel_code_index`` 的缓存：旧实现这里又做了一次
    # ``np.unique(codes, return_inverse=True)``，与别处完全重复 ——
    # 594 万个字符串各排序一遍，合计 0.8s。
    uniq_codes, code_idx = panel_code_index(panel)
    code_prefix = np.array([str(c)[:2] for c in uniq_codes])
    limit[np.isin(code_prefix, ("30", "68"))[code_idx]] = 0.20
    # 相对昨收的开盘涨幅。原始收盘价转换一次；逐组首行留 NaN。
    raw_close = pd.to_numeric(panel.frame["close"], errors="coerce").to_numpy(dtype=float)
    prev_close = np.full(len(codes), np.nan)
    starts, _ends = group_bounds(codes)
    same_group: np.ndarray = np.ones(len(codes), dtype=bool)
    same_group[starts] = False
    prev_close[same_group] = raw_close[:-1][same_group[1:]]
    with np.errstate(divide="ignore", invalid="ignore"):
        gap = panel.raw_open / prev_close - 1.0
    tol = 0.005
    no_buy = gap >= (limit - tol)
    no_sell = gap <= -(limit - tol)
    no_buy |= ~np.isfinite(gap)
    no_sell |= ~np.isfinite(gap)
    panel.limit_masks = (no_buy, no_sell)
    return panel.limit_masks


def forward_returns(close: np.ndarray, codes: np.ndarray, horizon: int) -> np.ndarray:
    """算未来 ``horizon`` 个交易日的收益（按股票分组，末段 NaN）。

    Args:
        close: 后复权收盘价。
        codes: 与 ``close`` 同序的代码。
        horizon: 持有期（交易日）。

    Returns:
        np.ndarray: 未来收益，数据不足处 NaN。

    Note:
        **必须按股票分组** —— 全局 ``np.roll`` 会把上一只股票的尾巴接到
        下一只的开头，等于把别的股票的未来收益当成这只的。
    """
    out = np.full(len(close), np.nan)
    starts, ends = group_bounds(codes)
    for s, e in zip(starts, ends, strict=True):
        n = e - s
        if n <= horizon:
            continue
        out[s : e - horizon] = close[s + horizon : e] / close[s : e - horizon] - 1.0
    return out


def panel_forward_returns(panel: Panel, horizon: int) -> np.ndarray:
    """取（并缓存）面板的未来收益。"""
    key = ("fwd", int(horizon))
    cached = panel.cache.get(key)
    if cached is None:
        cached = forward_returns(panel.close, panel.codes, horizon)
        panel.cache[key] = cached
    return cached  # type: ignore[return-value]


# --------------------------------------------------------------------------
# IC
# --------------------------------------------------------------------------

#: 单个截面至少要这么多样本才计算 IC。
MIN_CROSS_SECTION = 20


def _rank_average(values: np.ndarray) -> np.ndarray:
    """一维数组的平均秩（与 ``scipy.stats.rankdata('average')`` 一致）。

    Args:
        values: 无 NaN 的一维数组。

    Returns:
        np.ndarray: 浮点秩，从 1 开始。

    Note:
        **不接受 NaN** —— 调用方本来就先 ``np.isfinite`` 筛过。加 NaN 掩码
        会改变秩的计算基数（实测 60 组里 12 组与 ``scipy`` 不一致）。
    """
    from quant1.factors.cross_section import rank_average

    return rank_average(values)


def ic_stats(
    factor: np.ndarray,
    fwd: np.ndarray,
    dates: np.ndarray,
    cache: dict[tuple[int, int], list[np.ndarray]] | None = None,
    groups: list[np.ndarray] | None = None,
) -> tuple[float, float, int, float]:
    """一次遍历算出日度截面 IC 的均值、ICIR、有效日数、正号占比。

    Args:
        factor: 因子值。
        fwd: 未来收益。
        dates: 与两者同序的日期。
        cache: 交易日分组缓存，通常传 ``panel.day_cache``。
        groups: **已算好的**每日行下标。传入时不再看 ``dates`` / ``cache``。
            给「同一批日期要算很多次」的场景用 —— 典型是分段稳健性检验，
            它的段掩码只由面板和段数决定、与因子无关。

    Returns:
        tuple: ``(IC 均值, ICIR, 有效日数, IC 为正的日占比)``。

    Note:
        ``factor_ic`` 与「数正号」原本各写一遍「按日分组 → 算两个秩 →
        求相关」，只是最后一步不同。全市场实测 417ms + 360ms，合并后
        **420ms**（省 42%）。两者必须用**同一套样本**，合并也顺便消除了
        口径分叉的风险。

        用 :func:`_rank_average` 而不是 ``pd.Series().rank()``：后者每次要
        构造 Series + factorize，全市场 4079 个交易日 × 39 个因子累计 12s。
    """
    valid = np.isfinite(factor) & np.isfinite(fwd)
    ics: list[float] = []
    day_groups = groups if groups is not None else iter_day_groups(dates, cache=cache)
    for idx in day_groups:
        sel = idx[valid[idx]]
        if len(sel) < MIN_CROSS_SECTION:
            continue
        a = _rank_average(factor[sel])
        b = _rank_average(fwd[sel])
        a -= a.mean()
        b -= b.mean()
        sa = float(a @ a)
        sb = float(b @ b)
        if sa <= 0 or sb <= 0:
            continue
        ics.append(float(a @ b) / (sa * sb) ** 0.5)
    if not ics:
        return 0.0, 0.0, 0, 0.0
    arr = np.asarray(ics)
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    icir = mean / std if std > 0 else 0.0
    pos = float((arr > 0).sum()) / len(arr)
    return mean, icir, len(arr), pos


def factor_ic(
    factor: np.ndarray,
    fwd: np.ndarray,
    dates: np.ndarray,
    cache: dict[tuple[int, int], list[np.ndarray]] | None = None,
    groups: list[np.ndarray] | None = None,
) -> tuple[float, float, int]:
    """算因子的日度截面 IC（秩相关）均值与 ICIR。

    Args:
        factor: 因子值。
        fwd: 未来收益。
        dates: 与两者同序的日期。
        cache: 交易日分组缓存。
        groups: 已算好的每日行下标。

    Returns:
        tuple: ``(IC 均值, ICIR, 有效日数)``。
    """
    mean, icir, n, _pos = ic_stats(factor, fwd, dates, cache, groups)
    return mean, icir, n


# --------------------------------------------------------------------------
# 分段稳健性
# --------------------------------------------------------------------------


def _date_segments(dates: np.ndarray, n_parts: int = 2) -> list[np.ndarray]:
    """把交易日轴切成 ``n_parts`` 段，返回每段的**行掩码**。

    Args:
        dates: 每行日期。
        n_parts: 段数。

    Returns:
        list[np.ndarray]: 每段的布尔掩码（长度 = 行数）。

    Raises:
        ValueError: ``n_parts < 1``。

    Note:
        按**交易日**等分而不是按自然日 —— 停牌多的年份交易日会少，按自然日
        切会让某一段几乎没样本。
    """
    if n_parts < 1:
        raise ValueError(f"n_parts 至少为 1，当前 {n_parts}")
    uniq = np.unique(dates)
    if len(uniq) == 0:
        return []
    bounds = np.linspace(0, len(uniq), n_parts + 1).astype(int)
    segs: list[np.ndarray] = []
    for i in range(n_parts):
        lo, hi = bounds[i], bounds[i + 1]
        if lo >= hi:
            continue
        mask = (dates >= uniq[lo]) & (dates < uniq[hi] if hi < len(uniq) else dates <= uniq[-1])
        segs.append(mask)
    return segs


def split_panel(panel: Panel, train_end: str) -> tuple[Panel, Panel]:
    """按日期切样本内 / 样本外。

    Args:
        panel: 面板。
        train_end: 训练期最后一天（**含**）。

    Returns:
        tuple: ``(样本内, 样本外)``。

    Raises:
        ValueError: 有一侧为空。
    """
    cut = np.datetime64(pd.Timestamp(train_end))
    train_mask = panel.dates <= cut
    test_mask = ~train_mask
    if not train_mask.any():
        raise ValueError(f"train_end={train_end} 之前没有任何数据")
    if not test_mask.any():
        raise ValueError(f"train_end={train_end} 之后没有任何数据（样本外为空）")
    return panel.subset(train_mask), panel.subset(test_mask)


def split_ic(
    panel: Panel,
    factor: np.ndarray,
    fwd: np.ndarray,
    n_parts: int = 2,
) -> list[tuple[float, float, int]]:
    """算因子在各段上的 IC（稳健性检验）。

    Args:
        panel: 面板。
        factor: 因子值。
        fwd: 未来收益。
        n_parts: 段数。

    Returns:
        list[tuple]: 每段一个 ``(IC 均值, ICIR, 有效日数)``。

    Note:
        段掩码只由面板与段数决定、**与因子无关**，所以每日行下标可以
        预先算一份复用。旧实现每段都 ``dates[mask]`` 出新数组，导致以
        ``id(dates)`` 为键的缓存永远 miss：39 个因子 × 2 段共 78 次重复
        ``argsort``，实测 8.51s → **6.31s**。
    """
    out: list[tuple[float, float, int]] = []
    for mask in _date_segments(panel.dates, n_parts):
        sub_dates = panel.dates[mask]
        groups = list(iter_day_groups(sub_dates))
        mean, icir, n, _pos = ic_stats(factor[mask], fwd[mask], sub_dates, groups=groups)
        out.append((mean, icir, n))
    return out


def ic_stable(ic_first: float, ic_second: float) -> bool:
    """判断分段 IC 是否同号（稳健性门槛）。

    Args:
        ic_first: 前半段 IC。
        ic_second: 后半段 IC。

    Returns:
        bool: 同号且都非零返回 ``True``；任一段为 NaN 时返回 ``True``
        （数据不足不构成「不稳」的证据，不应误伤）。

    Note:
        **判据必须是「同一个因子在两段都同号」**，不是「某一段里最优值
        更高」—— 后者在一段里总有某个因子最高，没有判别力。
    """
    if not (np.isfinite(ic_first) and np.isfinite(ic_second)):
        return True
    return (ic_first > 0) == (ic_second > 0) and ic_first != 0.0 and ic_second != 0.0


# --------------------------------------------------------------------------
# 回测
# --------------------------------------------------------------------------


def _metrics_from_nav(nav: np.ndarray, cash: float, turnover: float, n_rebalance: float) -> dict[str, float]:
    """从净值数组算绩效指标。

    Args:
        nav: 逐日净值。
        cash: 初始资金。
        turnover: 平均换手率。
        n_rebalance: 调仓次数。

    Returns:
        dict: ``total`` / ``cagr`` / ``max_dd`` / ``sharpe`` / ``turnover`` /
        ``n_rebalance``。

    Note:
        **年数按净值点数 / ``TRADING_DAYS_PER_YEAR``**，不是日历天数 ——
        这是面板回测的既有口径（每个点是一个交易日）。与
        :func:`~quant1.metrics.attribution.cagr` 的日历天口径不同，
        两者在长假多的年份会差几个 bp。
    """
    if len(nav) == 0:
        return {"total": 0.0, "cagr": 0.0, "max_dd": 0.0, "sharpe": 0.0, "turnover": 0.0, "n_rebalance": 0.0}
    total = float(nav[-1] / cash - 1.0)
    years = len(nav) / TRADING_DAYS_PER_YEAR
    cagr = float((1.0 + total) ** (1.0 / years) - 1.0) if years > 0 and total > -1 else -1.0
    peak = np.maximum.accumulate(nav)
    dd = float((nav / peak - 1.0).min())
    rets = np.diff(nav) / nav[:-1]
    sd = float(rets.std(ddof=1)) if len(rets) > 1 else 0.0
    sharpe = float(rets.mean() / sd * np.sqrt(TRADING_DAYS_PER_YEAR)) if len(rets) > 1 and sd > 1e-12 else 0.0
    return {
        "total": total,
        "cagr": cagr,
        "max_dd": dd,
        "sharpe": sharpe,
        "turnover": float(turnover),
        "n_rebalance": float(n_rebalance),
    }


def _cost_profile():
    """面板回测用的费率（与 :mod:`quant1.config` 一致）。"""
    from quant1.config import DEFAULT_BUY_COMM, DEFAULT_SELL_COMM, MIN_COMMISSION
    from quant1.core.types import CostProfile

    return CostProfile(name="zoo", buy=DEFAULT_BUY_COMM, sell=DEFAULT_SELL_COMM, min_commission=MIN_COMMISSION)


def backtest_quantile(
    panel: Panel,
    factor: np.ndarray,
    hold: int = DEFAULT_HOLD,
    n_hold: int = DEFAULT_N_HOLD,
    cash: float = DEFAULT_CASH,
    top: bool = True,
) -> dict[str, float]:
    """按因子排序持有前 ``n_hold`` 只，定期调仓，返回绩效指标。

    撮合口径与 :mod:`quant1.engine` 一致：次日开盘成交、含最低 5 元佣金、
    卖出加印花税、涨跌停不可成交、整手交易。

    Args:
        panel: 面板。
        factor: 因子值（越大越好，已按方向调整）。
        hold: 调仓间隔（交易日）。
        n_hold: 持仓只数。
        cash: 初始资金。
        top: ``True`` 做多最高分位，``False`` 做多最低分位。

    Returns:
        dict: ``total`` / ``cagr`` / ``max_dd`` / ``sharpe`` / ``turnover`` /
        ``n_rebalance``。

    Note:
        **持仓按股票代码索引** —— 行下标每天都在变，而持仓是跨日的。
        用行下标会让第二天起全部「忘记」已有持仓，每期都全量重买，实测
        换手率虚高到 4.19（理论约 1.0），成本吃掉全部 alpha。

        **每个代码维护最后一个有效收盘价**，用于停牌 / 退市后继续估值。
        必须对**全部持仓**估值，不能只给当日出现的行估值：否则停牌一天的
        持仓会从净值里消失一天，复牌又凭空回来。

        调仓日只遍历**当前持仓集合**，不扫描全市场 —— 旧实现用
        ``np.flatnonzero(pos & ~picked)``，每次调仓要在 5000+ 个槽位上做
        两次布尔运算 + 一次 flatnonzero，实测 ``n_hold=50`` 时回测 1.65s、
        ``n_hold=400`` 只要 0.086s（持仓少反而更慢，说明开销全在扫描上）。
    """
    from quant1.config import commission

    uniq = np.unique(panel.dates)
    no_buy, no_sell = limit_masks(panel)
    day_rows = panel_day_rows(panel)
    uniq_codes, code_idx = panel_code_index(panel)

    cost = _cost_profile()
    pos = np.zeros(len(uniq_codes), dtype=bool)
    shares = np.zeros(len(uniq_codes))
    cash_now = float(cash)
    nav: list[float] = []
    turnover_sum = 0.0
    n_reb = 0
    close = panel.close
    last_px = np.zeros(len(uniq_codes))
    held_value = 0.0

    n_codes = len(uniq_codes)
    picked = np.zeros(n_codes, dtype=bool)
    next_px = np.full(n_codes, np.nan)
    next_buy = np.zeros(n_codes, dtype=bool)
    next_sell = np.zeros(n_codes, dtype=bool)
    stale_px: np.ndarray = np.empty(0, dtype=np.intp)
    held_ids: np.ndarray = np.empty(0, dtype=np.intp)

    for di in range(len(uniq)):
        rows = day_rows[di]
        ci = code_idx[rows]
        px_today = close[rows]
        ok_today = np.isfinite(px_today) & pos[ci]
        moving_ids = ci[ok_today]
        moving_px = px_today[ok_today]
        held_value += float(shares[moving_ids] @ (moving_px - last_px[moving_ids]))
        last_px[moving_ids] = moving_px
        equity = cash_now + held_value
        nav.append(equity)
        if di % hold != 0 or di + 1 >= len(uniq):
            continue

        # 调仓日：用当日收盘的因子值排序，次日开盘成交。
        f = factor[rows]
        ok = np.isfinite(f) & ~no_buy[rows]
        cand = rows[ok]
        if len(cand) == 0:
            continue
        fv = factor[cand]
        k = min(n_hold, len(cand))
        pick = cand[np.argsort(-fv if top else fv, kind="stable")[:k]]
        pick_ids = code_idx[pick]

        # 复用缓冲区：每次调仓都新建 4 个长度 = 股票数的数组会吃掉可观时间。
        picked[:] = False
        picked[pick_ids] = True
        nxt = day_rows[di + 1]
        nxt_ids = code_idx[nxt]
        next_px[stale_px] = np.nan
        stale_px = nxt_ids
        next_px[nxt_ids] = panel.open_[nxt]
        next_buy[:] = False
        next_buy[nxt_ids] = ~no_buy[nxt]
        next_sell[:] = False
        next_sell[nxt_ids] = ~no_sell[nxt]

        sold: list[int] = []
        new_held: list[int] = []
        sell_value = 0.0
        for ci_i in held_ids[~picked[held_ids]]:
            px = next_px[ci_i]
            if not next_sell[ci_i] or not np.isfinite(px) or shares[ci_i] <= 0:
                continue
            amt = shares[ci_i] * px
            # 卖出费用走统一口径（``DEFAULT_SELL_COMM`` 已含印花税），
            # 不在这里自己把买费率 + 印花税加一遍 —— 那正是费率漂移的来源。
            cash_now += amt - commission(amt, cost.sell, cost.min_commission)
            sell_value += amt
            pos[ci_i] = False
            held_value -= shares[ci_i] * last_px[ci_i]
            shares[ci_i] = 0.0
            sold.append(int(ci_i))

        budget = cash_now * CASH_USAGE_RATIO
        to_buy_ids = pick_ids[~pos[pick_ids]]
        per = budget / max(1, len(to_buy_ids))
        bought = 0.0
        for ci_i in to_buy_ids:
            px = next_px[ci_i]
            if not next_buy[ci_i] or not np.isfinite(px) or px <= 0:
                continue
            lots = int(per / (px * LOT_SIZE))
            if lots <= 0:
                continue
            sz = lots * LOT_SIZE
            amt = sz * px
            fee = commission(amt, cost.buy, cost.min_commission)
            if amt + fee > cash_now:
                continue
            cash_now -= amt + fee
            pos[ci_i] = True
            shares[ci_i] = sz
            new_held.append(int(ci_i))
            # 当日最后收盘价可能不同于次日成交价；这里先用成交价初始化，
            # 到次日收盘再按增量差额修正。
            held_value += sz * px
            last_px[ci_i] = px
            bought += amt

        if sold:
            held_ids = held_ids[~np.isin(held_ids, sold)]
        if new_held:
            held_ids = np.concatenate([held_ids, np.asarray(new_held, dtype=held_ids.dtype)])
        turnover_sum += (sell_value + bought) / max(equity, 1e-9)
        n_reb += 1

    return _metrics_from_nav(np.asarray(nav), cash, turnover_sum / max(1, n_reb), n_reb)


def equal_weight_benchmark(panel: Panel, cash: float = DEFAULT_CASH) -> dict[str, float]:
    """等权买入持有基准：期初等权买入当日全部可交易股票，一直持有。

    Args:
        panel: 面板。
        cash: 初始资金。

    Returns:
        dict: 与 :func:`backtest_quantile` 同结构的指标（``turnover`` 与
        ``n_rebalance`` 恒为 0）。

    Note:
        **退市股必须用最后有效收盘价继续估值。** 旧实现只对「当日出现的行」
        求和，退市 / 停牌当天这笔持仓就从净值里消失，第二天也不回来 ——
        相当于凭空按 0 元卖出。实测全市场 2010~2026 年基准因此被低估
        **0.74 个百分点**（2.69% → 3.43%），同时把基准回撤也弄成假的。

        **预算必须动态分配。** 早期 A 股价格很高（2010 年中位 51.5 元），
        若按 ``cash/len(sel)`` 均分，单只预算只有 5000 元，**一半以上的
        股票连一手都买不起**，实际只投入 39% 资金 —— 基准就变成了
        「60% 现金 + 40% 股票」，年化被拉低到 −2.9%，完全不能用来衡量策略。
        正确做法：先剔除买不起的，在剩下的里面均分，反复迭代直到没有新的
        被剔除。
    """
    from quant1.config import commission

    day_rows = panel_day_rows(panel)
    first = day_rows[0]
    px = panel.open_[first]
    ok = np.isfinite(px) & (px > 0)
    sel = first[ok]
    px = px[ok]

    # 持仓按**股票代码**索引，不按行下标 —— 行下标每天都在变。
    uniq_codes, code_idx = panel_code_index(panel)
    shares = np.zeros(len(uniq_codes))
    cash_left = float(cash)
    cost = _cost_profile()

    budget = cash * CASH_USAGE_RATIO
    affordable = px * LOT_SIZE <= budget
    while True:
        if not affordable.any():
            break
        px_now = px[affordable]
        per = budget / len(px_now)
        lots = (per / (px_now * LOT_SIZE)).astype(int)
        if (lots >= 1).all():
            break
        idx_aff = np.flatnonzero(affordable)
        affordable[idx_aff[lots < 1]] = False

    sel_now = sel[affordable]
    px_now = px[affordable]
    per = budget / max(1, len(sel_now))
    for r, p in zip(sel_now, px_now, strict=True):
        n_lots = int(per / (p * LOT_SIZE))
        if n_lots <= 0:
            continue
        sz = n_lots * LOT_SIZE
        amt = sz * p
        fee = commission(amt, cost.buy, cost.min_commission)
        if amt + fee > cash_left:
            continue
        cash_left -= amt + fee
        shares[code_idx[r]] = sz

    close = panel.close
    last_px = np.zeros(len(uniq_codes))
    held_value = 0.0
    nav: list[float] = []
    for day in day_rows:
        ci = code_idx[day]
        px_today = close[day]
        ok_today = np.isfinite(px_today) & (shares[ci] > 0)
        moving = ci[ok_today]
        held_value += float(shares[moving] @ (px_today[ok_today] - last_px[moving]))
        last_px[moving] = px_today[ok_today]
        nav.append(cash_left + held_value)
    return _metrics_from_nav(np.asarray(nav), cash, 0.0, 0)


# --------------------------------------------------------------------------
# 候选因子
# --------------------------------------------------------------------------


def build_candidates(panel: Panel) -> dict[str, np.ndarray]:
    """构造全部候选因子（26 个 zoo 因子 + 若干组合列）。

    因子公式本身在 :mod:`quant1.factors.calc` 的 ``ZOO_FACTORS`` 里；这里
    只负责把它们在面板上算一遍，加上几个面板专属的派生列。

    Args:
        panel: 已加载的面板。

    Returns:
        dict: 因子名 -> 值数组（与面板同长）。

    Note:
        **每个滚动窗口只算一次。** 旧实现 ``mom_2_12`` 又单独调了一次
        ``past_return(close, codes, 20)`` / ``(250)`` —— 同一个 100ms 的
        计算在 ``build_candidates`` 里跑了多遍（实测 594 万行），而结果
        完全一样。

        **没有 ``rev_1m``。** 它等于 ``-past_return[20]``，与 ``ret20``
        逐位相反（实测全样本 72016 个有效值 ``max|diff| = 0``），而符号
        本来就由 ``direction`` 承担。保留它会让同一个因子在库里存两行
        互为相反数的 IC，冗余表也会把「ret20 vs rev_1m 相关性 −1.0」报成
        一对可剔除因子 —— 剔除掉的那个其实等于另一个。
    """
    from quant1.factors.by_code import past_return
    from quant1.factors.calc import ZOO_FACTORS, zoo_factor

    out: dict[str, np.ndarray] = {}
    for name in ZOO_FACTORS:
        try:
            out[name] = zoo_factor(panel.frame, name)
        except Exception as exc:  # noqa: BLE001 - 单因子失败不该中断整批
            logger.warning("%s 计算失败：%s: %s", name, type(exc).__name__, exc)

    codes, close, vol, val = panel.codes, panel.close, panel.volume, panel.value
    ret = pct_change_by_code(close, codes)
    logret = np.log1p(np.where(np.isfinite(ret), ret, np.nan))

    # 面板专属派生列（需要 numpy 视图，走不了 zoo 的 DataFrame 接口）。
    past_ret = {w: past_return(close, codes, w) for w in (5, 10, 20, 60, 120, 250)}
    for w, values in past_ret.items():
        out.setdefault(f"ret{w}", values)
    out.setdefault("mom_2_12", past_ret[250] - past_ret[20])

    hi250 = rolling_max_by_code(close, codes, 250, 120)
    out.setdefault("dist_high250", np.where(hi250 > 0, close / hi250, np.nan))
    lo250 = rolling_min_by_code(close, codes, 250, 120)
    out.setdefault("dist_low250", np.where(lo250 > 0, close / lo250, np.nan))

    for w in (20, 60, 250):
        out[f"vol{w}"] = rolling_std_by_code(logret, codes, w, max(5, w // 4))
    out["skew60"] = rolling_skew(ret, codes, 60)

    out["amihud20"] = rolling_mean_by_code(np.where(val > 0, np.abs(ret) / val * 1e9, np.nan), codes, 20, 10)
    out["log_value"] = np.log1p(val)
    # 量价相关：成交量也要按股票分组算变化率（全局 pct_change 会跨股票）。
    out["pvcorr20"] = rolling_corr(ret, pct_change_by_code(vol, codes), codes, 20)
    return out


def rolling_corr(x: np.ndarray, y: np.ndarray, codes: np.ndarray, period: int) -> np.ndarray:
    """按股票分组算滚动相关系数。

    Args:
        x: 第一个序列。
        y: 第二个序列。
        codes: 分组代码。
        period: 窗口。

    Returns:
        np.ndarray: 滚动相关，样本不足处 NaN。

    Note:
        必须按**成对非缺失**样本计算 —— 「各自滚动均值再相乘」的口径不同：
        后者 ``x`` 有值而 ``y`` 缺失时，分母仍用 ``x`` 的偏差，得到的不是
        相关系数。所以这里走 pandas 的 ``groupby().rolling().corr()``。
    """
    from quant1.factors.by_code import scatter_groupby_rolling

    # **``x`` / ``y`` 必须放在同一个 DataFrame 里再 groupby。**
    # 旧写法 ``series_x.groupby(codes).rolling(p).corr(series_y)`` 会让 pandas
    # 做「组 × 全序列」的笛卡尔积：10 万行就产出 **1 亿** 个结果（17s），
    # 全市场 594 万行直接申请 24.5 GiB 后 MemoryError。
    minp = max(3, period // 2)
    frame = pd.DataFrame({"x": x, "y": y, "g": codes})
    rolled = frame.groupby("g", sort=False)[["x", "y"]].rolling(period, min_periods=minp).corr()
    # 结果是 MultiIndex ``(g, 原始位置)`` × 列 ``(x/y)`` 的对称矩阵；
    # 只要 ``(x 行, y 列)`` 那一片 —— 它等价于 ``(y 行, x 列)``。
    result = rolled.xs("y", level=-1)["x"]
    return scatter_groupby_rolling(result, n_rows=len(x))


__all__ = [
    "CASH_USAGE_RATIO",
    "DEFAULT_CASH",
    "DEFAULT_END",
    "DEFAULT_HOLD",
    "DEFAULT_N_HOLD",
    "DEFAULT_START",
    "LOT_SIZE",
    "MIN_CROSS_SECTION",
    "PANEL_COLUMNS",
    "STOCK_PREFIXES",
    "Panel",
    "backtest_quantile",
    "build_candidates",
    "equal_weight_benchmark",
    "factor_ic",
    "forward_returns",
    "ic_stable",
    "ic_stats",
    "iter_day_groups",
    "limit_masks",
    "load_panel",
    "panel_code_index",
    "panel_day_rows",
    "panel_forward_returns",
    "rolling_corr",
    "split_ic",
    "split_panel",
]
