"""选股**粗筛**：按「市值前 N + PE 区间」筛当日 / 逐日截面。

为什么需要粗筛
--------------
全市场 5000+ 只股票里，三分之一是「没流动性 / 亏损 / 极小市值」的标的。
把它们全塞进因子截面，排名会被一堆噪声挤占 —— 而因子 IC 是秩相关，
噪声标的的秩次会系统性地稀释真实信号。

粗筛的三个关键口径（全部踩过坑）
--------------------------------
1. **必须逐日滚动排名，不能用「最后一天的市值前 N 名」回看历史。**

   实测（2026-10-23 的前 2000 名 vs 2015-06-30 的实际截面）：

   ============================  ======
   2015-06-30 当天有数据          1305 只
   两者交集                       1089 只
   2015 存在但不在今日前 2000      216 只
   **今日前 2000 但 2015 不存在**   **911 只**
   ============================  ======

   911 只是 2015 年之后才上市的股票。用今日名单回看，等于把「未来才会
   出现的股票」提前放进 2015 年的截面 —— 这是纯粹的前视偏差。

2. **市值排名必须加确定性 tie-breaker。** DuckDB 的 ``ROW_NUMBER()`` 在
   排序键并列时不保证分配顺序稳定 —— 实测同一函数、同样参数、连续两次
   调用会得到不同的股票集合（差 ``600385`` 一只）。后果是 IC 与回测结果
   **不可复现**，而因为差异只有 1~2 只，数字看起来仍然合理，极难发现。

3. **PE 的两个边界不对称。** 下限 ``PE > min``（**严格**），上限
   ``PE <= max``（**含**）。用户说「市盈率为正数」而 0 不是正数；说
   「小于 30」要含 30。两边用同一个符号听起来更一致，但那样必然有一边
   是错的。
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

#: 默认每日市值排名上限。
DEFAULT_TOP_N = 2000
#: 默认 PE 下限（不含）。
DEFAULT_PE_MIN = 0.0
#: 默认 PE 上限（含）。
DEFAULT_PE_MAX = 30.0
#: 市值列名。
MARKET_CAP_COLUMN = "outstanding_market"

#: 市值排名的**确定性 tie-breaker**。
#:
#: 不加这个的话，市值并列（实测大量股票的 ``outstanding_market`` 相同，
#: 尤其在 NULL 与 0 附近）时 DuckDB 不保证 ``ROW_NUMBER()`` 的分配顺序稳定
#: —— **同一函数、同样参数、连续两次调用会得到不同的股票集合**（实测差
#: ``600385`` 一只）。后果是 IC 与回测结果**不可复现**。
#:
#: 用 ``code`` 升序兜底：它对每只股票唯一，于是排名完全确定。
_RANK_ORDER = "{cap} DESC NULLS LAST, code ASC"


def rank_expression() -> str:
    """生成 ``ROW_NUMBER()`` 的 ``ORDER BY`` 片段。

    Returns:
        str: 形如 ``outstanding_market DESC NULLS LAST, code ASC``。
    """
    return _RANK_ORDER.format(cap=MARKET_CAP_COLUMN)


def pe_predicate(pe_min: float | None, pe_max: float | None) -> str:
    """生成 PE 区间条件的 SQL 片段。**唯一事实来源**。

    ``screen_codes`` 与 ``screen_snapshot`` 必须用**逐字相同**的 PE 判据 ——
    否则会出现「明细表按 900 只标合格、实际选股只取到 894 只」这种分歧，
    而它极难发现：两个数字都合理，只是不同。

    两个边界**不对称**，这是有意的：

    * 下限 ``PE > min`` —— **严格**。用户说「市盈率为正数」，而 0 不是正数；
      且 PE=0 在数据里通常表示「市值 / 盈利算不出来」而非「估值极低」。
    * 上限 ``PE <= max`` —— **含**。用户明确说「小于 30」要含 30。

    ``PE`` 为 NULL 时比较结果为 NULL（在 ``WHERE`` 里等于 False）—— 保持
    不满足：NULL 表示「算不出来」，而算不出来不能声称它是正数且不高于 30。

    Args:
        pe_min: 下限（不含）；``None`` 不限。
        pe_max: 上限（**含**）；``None`` 不限。

    Returns:
        str: 形如 ``PE > 0.0 AND PE <= 30.0`` 的片段；两侧都不限时为 ``TRUE``。
    """
    conds = []
    if pe_min is not None:
        conds.append(f"PE > {float(pe_min)}")
    if pe_max is not None:
        conds.append(f"PE <= {float(pe_max)}")
    return (" AND ".join(conds)) if conds else "TRUE"


def screen_sql(top_n: int | None, pe_min: float | None, pe_max: float | None) -> str:
    """生成粗筛查询（一个 ``date = ?`` 参数）。

    单独抽出来是为了让「排序 + 三个区间条件」的写法只有**一份** ——
    :func:`screen_snapshot` 与 :func:`screen_codes` 必须用逐字相同的口径，
    否则明细表里看到 900 只、实际选股只取到 894 只，这种分歧极难发现。

    Args:
        top_n: 市值排名上限。
        pe_min: PE 下限（不含）。
        pe_max: PE 上限（**含**）。

    Returns:
        str: SQL；用 ``?`` 传日期。

    Note:
        ``top_n`` 为 ``None`` 或 ``<=0`` 时**不加上限**（``10**9`` 而不是
        省略子句）—— 省略会让 SQL 结构变化，而 ``10**9`` 只是让条件恒真。
    """
    where = pe_predicate(pe_min, pe_max)
    limit = "" if (top_n is None or int(top_n) <= 0) else f"WHERE rk <= {int(top_n)}"
    return f"""
        WITH snap AS (
            SELECT code, PE, {MARKET_CAP_COLUMN} AS mv,
                   ROW_NUMBER() OVER (ORDER BY {rank_expression()}) AS rk
            FROM stocks_data_all
            WHERE date = ?
        )
        SELECT code FROM snap {limit} {'AND' if limit else 'WHERE'} {where}
    """


def screen_codes(
    as_of: str,
    top_n: int | None = DEFAULT_TOP_N,
    pe_min: float | None = DEFAULT_PE_MIN,
    pe_max: float | None = DEFAULT_PE_MAX,
    db_path: str | None = None,
) -> list[str]:
    """按「市值前 N + PE 区间」筛出当日代码。

    Args:
        as_of: 截面日期 ``YYYY-MM-DD``。必须是**有数据的日子** —— 传一个
            停更日（如库尾那几天只有 324 只股票）会得到一份几乎全空的名单，
            并且看起来完全正常。用 :func:`resolve_screen_date` 先归一。
        top_n: 取市值最大的 N 只；``None`` 或 ``<=0`` 表示不限。
        pe_min: PE 下限（不含）；``None`` 不限。
        pe_max: PE 上限（**含**）；``None`` 不限。
        db_path: 数据库路径。

    Returns:
        list[str]: 升序代码列表。当日无数据时返回空列表（不抛异常，让批量
        脚本能继续处理别的日期）。
    """
    from quant1.data.database import connect

    con = connect(db_path, read_only=True)
    try:
        rows = con.execute(screen_sql(top_n, pe_min, pe_max), [as_of]).fetchall()
    except Exception as exc:  # noqa: BLE001 - 库 / 表缺失时给出可读信息而不是栈回溯
        logger.warning("粗筛失败（%s）：%s: %s", as_of, type(exc).__name__, exc)
        return []
    return sorted(str(r[0]).zfill(6) for r in rows)


def screen_snapshot(
    as_of: str,
    top_n: int | None = DEFAULT_TOP_N,
    pe_min: float | None = DEFAULT_PE_MIN,
    pe_max: float | None = DEFAULT_PE_MAX,
    db_path: str | None = None,
) -> pd.DataFrame:
    """返回粗筛明细（含每个条件的通过情况）。

    用于核对「为什么只剩这么点」—— 只有最终名单时无法区分「市值条件把
    大多数筛掉了」与「PE 条件把大多数筛掉了」。

    Args:
        as_of: 截面日期。
        top_n: 市值排名上限。
        pe_min: PE 下限（不含）。
        pe_max: PE 上限（含）。
        db_path: 数据库路径。

    Returns:
        pd.DataFrame: 列含 ``code`` / ``mv`` / ``PE`` / ``rk`` / ``pass_mv`` /
        ``pass_pe`` / ``selected``。
    """
    from quant1.data.database import connect

    n_sql = int(top_n) if (top_n is not None and int(top_n) > 0) else 10**9
    conds = []
    if pe_min is not None:
        conds.append(f"PE > {float(pe_min)}")
    if pe_max is not None:
        conds.append(f"PE <= {float(pe_max)}")
    pe_expr = (" AND ".join(conds)) if conds else "TRUE"

    con = connect(db_path, read_only=True)
    sql = f"""
        WITH snap AS (
            SELECT code, PE, {MARKET_CAP_COLUMN} AS mv,
                   ROW_NUMBER() OVER (ORDER BY {rank_expression()}) AS rk
            FROM stocks_data_all
            WHERE date = ?
        )
        SELECT code, mv, PE, rk,
               (rk <= {n_sql}) AS pass_mv,
               ({pe_expr}) AS pass_pe
        FROM snap
        ORDER BY rk
    """
    try:
        frame = con.execute(sql, [as_of]).fetchdf()
    except Exception as exc:  # noqa: BLE001
        logger.warning("粗筛明细失败（%s）：%s: %s", as_of, type(exc).__name__, exc)
        return pd.DataFrame(columns=["code", "mv", "PE", "rk", "pass_mv", "pass_pe"])
    if frame.empty:
        return frame
    frame["pass_mv"] = frame["pass_mv"].fillna(False).astype(bool)
    frame["pass_pe"] = frame["pass_pe"].fillna(False).astype(bool)
    frame["selected"] = frame["pass_mv"] & frame["pass_pe"]
    return frame


def screened_long_frame(
    start_date: str,
    end_date: str,
    top_n: int | None = DEFAULT_TOP_N,
    pe_min: float | None = DEFAULT_PE_MIN,
    pe_max: float | None = DEFAULT_PE_MAX,
    extra_columns: Sequence[str] | None = None,
    db_path: str | None = None,
) -> pd.DataFrame:
    """按**逐日滚动**的粗筛条件，返回 ``start_date~end_date`` 内的长表。

    Args:
        start_date: 起始日期（含）。
        end_date: 结束日期（含）。
        top_n: 每日取市值最大的 N 只；``None`` 或 ``<=0`` 不限。
        pe_min: PE 下限（不含）。
        pe_max: PE 上限（含）。
        extra_columns: 除基础行情外还要读的列。因子计算要什么列由调用方
            决定 —— 粗筛模块不该硬编码「因子需要哪些列」，否则加一个因子
            就要改两处。
        db_path: 数据库路径。

    Returns:
        pd.DataFrame: 只含入选 ``(date, code)`` 组合的长表，至少含 ``date`` /
        ``code`` / ``hfq_close`` / ``outstanding_market`` / ``PE``。

    Note:
        **不能用「最后一天的市值前 N 名」去回看历史。** 实测今日前 2000 名
        里有 911 只在 2015-06-30 还不存在 —— 那是纯粹的前视偏差，会让 IC
        系统性偏乐观。每天必须用当天可得的信息排名。

        另一个事实：2020 年之前全市场股票数本来就不到 2000（2015 年 1305
        只，2020 年 1877 只），所以这个粗筛在 2020 年前**等于不筛**。这不是
        bug，是「市场前 2000」这个口径在历史上的真实含义。

        逐日排名在 SQL 里用窗口函数完成，不走 Python 循环 —— 全市场 16 年
        约 600 万行，逐日在 Python 里筛会有 4000 次往返。

        缺列时**降级**（丢掉这一列并记 warning），而不是整张查询失败 ——
        「库缺财务列」与「因子全都没用」是两回事，但两者都表现为空表时无法
        区分。降级后能算的因子照算，缺列的那些自然没值。
    """
    from quant1.data.database import connect

    n_sql = int(top_n) if (top_n is not None and int(top_n) > 0) else 10**9
    pe_pred = pe_predicate(pe_min, pe_max)

    base = ["date", "code", "hfq_close", MARKET_CAP_COLUMN, "PE"]
    wanted: list[str] = list(base)
    for col in extra_columns or ():
        text = str(col)
        if text not in wanted:
            wanted.append(text)
    con = connect(db_path, read_only=True)
    try:
        have = {str(r[0]) for r in con.execute("DESCRIBE stocks_data_all").fetchall()}
        absent = [c for c in wanted if c not in have]
        if absent:
            logger.warning("stocks_data_all 缺少列 %s，相关因子本次不会有值", absent)
            wanted = [c for c in wanted if c in have]
    except Exception:  # noqa: BLE001 - DESCRIBE 失败不影响主查询
        pass
    if not wanted:
        logger.warning("stocks_data_all 无任何可用列")
        return pd.DataFrame()
    select_cols = ", ".join(wanted)

    try:
        frame = con.execute(
            f"""
            WITH ranked AS (
                SELECT {select_cols},
                       ROW_NUMBER() OVER (
                           PARTITION BY date
                           ORDER BY {rank_expression()}
                       ) AS rk
                FROM stocks_data_all
                WHERE date BETWEEN ? AND ?
            )
            SELECT {select_cols}
            FROM ranked
            WHERE rk <= {n_sql} AND {pe_pred}
            ORDER BY code, date
            """,
            [start_date, end_date],
        ).fetchdf()
    except Exception as exc:  # noqa: BLE001
        logger.warning("滚动粗筛失败（%s~%s）：%s: %s", start_date, end_date, type(exc).__name__, exc)
        return pd.DataFrame(columns=wanted)
    if not frame.empty:
        frame["date"] = pd.to_datetime(frame["date"])
    return frame


def resolve_screen_date(as_of: str | None = None, db_path: str | None = None) -> str | None:
    """把日期归一到「最近一个完整交易日」。

    为什么需要：库尾常常有几天的行数只有几百（增量入库的中间态）。拿这种
    日子做截面会得到一份几乎全空的名单，而它看起来完全正常 —— 选中 20 只
    和选中 2000 只在返回类型上没有区别，只会在几周后表现为「策略在那段
    时间突然只有 20 只股票」。

    Args:
        as_of: 想要的日子；``None`` 取库内最后完整日。
        db_path: 数据库路径。

    Returns:
        str | None: ``YYYY-MM-DD``；库空或表缺失时返回 ``None``。

    Note:
        **目标日本身残缺时返回 ``None``，不悄悄换成一个更早的日子** ——
        那会让「按 X 日选股」变成「按 X−3 日」，而调用方无从得知。
    """
    from quant1.data.database import connect
    from quant1.data.integrity import PARTIAL_DAY_RATIO

    con = connect(db_path, read_only=True)
    try:
        rows = con.execute("SELECT date, COUNT(*) AS n FROM stocks_data_all GROUP BY date ORDER BY date DESC LIMIT 20").fetchall()
    except Exception as exc:  # noqa: BLE001
        logger.warning("查询完整交易日失败：%s: %s", type(exc).__name__, exc)
        return None
    if not rows:
        return None

    # 近 20 个有数据日的中位数作为「典型规模」；除以 2 留出退市 / 停牌余量。
    median = float(np.median([int(r[1]) for r in rows]))
    threshold = median * PARTIAL_DAY_RATIO

    target = str(as_of) if as_of else None
    for date, count in rows:
        text = str(date)[:10]
        if int(count) >= threshold:
            if target is None or text <= target:
                return text
        elif target is not None and text <= target:
            logger.warning("%s 只有 %s 行（中位 %.0f），判定为残缺交易日", text, count, median)
            return None
    return None


__all__ = [
    "DEFAULT_PE_MAX",
    "DEFAULT_PE_MIN",
    "DEFAULT_TOP_N",
    "MARKET_CAP_COLUMN",
    "pe_predicate",
    "rank_expression",
    "resolve_screen_date",
    "screen_codes",
    "screen_snapshot",
    "screen_sql",
    "screened_long_frame",
]
