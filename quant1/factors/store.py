"""因子结果持久化：三张表 + 因子名迁移。

从旧项目 ``factors/factor_store.py``（1040 行）迁移。DDL 已收进
:mod:`quant1.data.schema`（唯一权威），本模块只负责读写语义。

三张表为什么不合成一张
----------------------
================================  ==================  ==========================
表                                 粒度                独有列
================================  ==================  ==========================
``factor_report``                 每因子一行            ``spread``/``top_excess``/``g1~g5``
``factor_ic_report``              每因子一行            ``ic_std``/``n_periods``/``ci_*``
``factor_redundancy``             每**对**因子一行       ``keep``/``drop``/``corr``
================================  ==================  ==========================

硬塞进一张表会让一半列永远为空，而 ``load_factor_reports`` 按
``top_excess DESC`` 排序 —— IC-only 行会全部排在末尾，看起来像
「这些因子很差」而不是「这些行没有回测数据」。

五条踩过的坑（全部保留在实现里）
--------------------------------
1. **``CREATE TABLE IF NOT EXISTS`` 不会给旧表加列。** 已有数据的库升级后
   会直接卡在 ``INSERT`` 的列数不匹配上。:func:`ensure_ic_columns` 按
   ``PRAGMA table_info`` 只补缺的列。

2. **``PRAGMA table_info`` 的列名在第 2 列。** 用 ``row[0]`` 会拿到序号
   0,1,2…，于是每一列都被判为「缺失」并触发
   ``Column with name "factor" already exists``。

3. **``INSERT`` 必须显式写列名。** 旧库升级时 CI 列是 ``ALTER TABLE``
   追加的，物理顺序排在 ``computed_at`` 之后，而行元组按字段表顺序组装。
   无列名的 ``INSERT ... VALUES`` 按位置绑定，会把 ``n_periods``(INTEGER)
   塞进 ``computed_at``(TIMESTAMP) —— 实测报
   ``Unimplemented type for cast (INTEGER -> TIMESTAMP)``。

4. **删除条件用 ``IS NOT DISTINCT FROM`` 而不是 ``=``。** ``train_end``
   为 NULL 时 ``NULL = NULL`` 是 NULL（不成立），样本内结果会永远删不掉，
   每重跑一次就多一批。

5. **NaN 必须写成 NULL。** DuckDB 的 DOUBLE 列能存 NaN，而 NaN 不等于
   NULL：``ORDER BY x DESC`` 把 NaN 排**最前**，``NULLS LAST`` 对 NaN
   无效。实测 ``factor_report`` 里 ``top_excess=NaN`` 的行排在 0.05 之前
   —— 算失败的因子看起来像「最强的因子」。旧项目也有这个 bug。

「只刷新 IC 不该抹掉 CI」
-------------------------
:func:`save_ic_table` 在输入不含 CI 列时**保留库内旧值**。曾经的实现是
「没有就写 NULL」，后果是：用户花一分钟算了 CI，下次只想刷新 IC 时
不带 ``--ci`` 重跑一次，119 行的 CI 全被抹成 NULL 且**没有任何提示**。

要清空请用 :func:`clear_ic_confidence` —— 显式操作才清空。
"""

from __future__ import annotations

import logging
import math
import os
from collections.abc import Iterable, Sequence
from datetime import date, datetime
from typing import TYPE_CHECKING, Any

import pandas as pd

from quant1.data.database import close_readonly, connect
from quant1.data.schema import (
    ALL_FACTOR_DDL,
    FACTOR_IC_CI_COLUMNS,
    FACTOR_IC_FIELDS,
    FACTOR_IC_PARAM_COLUMNS,
    FACTOR_REDUNDANCY_FIELDS,
    FACTOR_REPORT_FIELDS,
    FACTOR_REPORT_KEY_COLUMNS,
    TABLE_FACTOR_IC,
    TABLE_FACTOR_REDUNDANCY,
    TABLE_FACTOR_REPORT,
    quote_ident,
)

if TYPE_CHECKING:  # pragma: no cover
    pass

logger = logging.getLogger(__name__)

__all__ = [
    "IC_NAME_INDEX",
    "as_date",
    "canonical_factor",
    "clear_factor_reports",
    "clear_ic_confidence",
    "db_path_of",
    "drop_duplicate_reports",
    "ensure_factor_tables",
    "ensure_ic_columns",
    "latest_computed_at",
    "load_factor_reports",
    "load_ic_table",
    "load_redundant_pairs",
    "migrate_factor_names",
    "save_factor_reports",
    "save_ic_table",
    "save_redundant_pairs",
    "say_finite",
]

#: ``factor`` 在 IC 行元组里的下标（按行取值时用，避免写死数字）。
IC_NAME_INDEX = 0


def as_date(value: Any) -> date | None:
    """把 ``str``/``date``/``datetime``/``None`` 统一成 ``date`` 或 ``None``。

    Args:
        value: 待转换的值。

    Returns:
        ``date | None``: 空串与 ``None`` 都返回 ``None``。

    Note:
        只取前 10 个字符 —— ``"2024-01-02T15:30:00"`` 这类带时间的输入
        也能解析，不会因为多了个时区后缀就抛 ``ValueError``。
    """
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return datetime.strptime(str(value)[:10], "%Y-%m-%d").date()


def say_finite(value: Any) -> float | None:
    """把 NaN/inf 转成 ``None``（SQL NULL），正常数值原样返回。

    Args:
        value: 任意数值（或可转数值的字符串）。

    Returns:
        ``float | None``。

    Note:
        **这是本模块最重要的一道转换。** DuckDB 的 DOUBLE 列能存 NaN，
        而 NaN **不等于** NULL：

        * ``IS NULL`` 判不出 NaN；
        * **``ORDER BY x DESC`` 把 NaN 排在最前**，而 ``NULLS LAST``
          只影响 NULL，对 NaN 无效。

        后果：一个算失败的因子（IC = NaN）会被排到表头，看起来像
        「最强的因子」。实测 ``factor_report`` 里 ``top_excess=NaN`` 的行
        排在 0.05 之前。

        所以所有写库的浮点值都必须先过这里。pandas 的 ``float('nan')``
        会原样传进 DuckDB，不做这层转换就等于把「无结果」当成「最大值」。
    """
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


# 旧名保留（内部调用）。
_num = say_finite


def canonical_factor(name: Any) -> str:
    """把因子名归一成统一编号（``Alpha#69`` → ``f87``）；查不到时原样返回。

    Args:
        name: 因子名（新名或旧名）。

    Returns:
        str: 统一编号；注册表里没有该名字时返回原字符串。

    Note:
        三张表的写入路径都走这里，保证「同一因子在库里只有一个写法」。

        **查不到时原样写入而不是丢弃**：未登记的新因子照样要能落库，
        否则加一个因子得先改注册表才能存结果 —— 而「一个还没登记注册表的
        因子算出了 IC」本身是合法状态。
    """
    from quant1.factors.registry import migrate_name

    text = str(name)
    try:
        mapped = migrate_name(text)
    except (KeyError, ValueError):
        return text
    return mapped or text


def drop_duplicate_reports(reports: Iterable[Any]) -> list[Any]:
    """剔掉名字属于**已知重复因子**的报告。

    Args:
        reports: 报告对象序列（需有 ``.name`` 属性）。

    Returns:
        list: 过滤后的列表；被剔除的名字记一条 WARNING。

    Note:
        **为什么要剔掉而不是改名**：``rev_1m`` 逐位等于 ``-mom20``，而
        ``mom20`` 已映射到固定编号。两个名字同时归一成同一个编号会在
        ``factor_report`` 里产生两行主键相同、IC 互为相反数的记录，下游按
        主键读会随机取到一行，**而且表面上完全正常**。

        **少一行比多一行互相矛盾的更安全。**
    """
    from quant1.factors.registry import DROPPED_DUPLICATES

    kept: list[Any] = []
    for rep in reports:
        name = str(getattr(rep, "name", rep))
        if name in DROPPED_DUPLICATES:
            logger.warning(
                "跳过重复因子 %r —— 它等价于 %s，保留会让同一因子在库里出现两行",
                name,
                DROPPED_DUPLICATES[name],
            )
            continue
        kept.append(rep)
    return kept


def ensure_factor_tables(con: Any) -> None:
    """建三张因子表（幂等），并给旧 IC 表补新增列。

    Args:
        con: 写连接。

    Note:
        ``CREATE TABLE IF NOT EXISTS`` **不会**给旧表加列，所以还要跑
        :func:`ensure_ic_columns`。
    """
    for ddl in ALL_FACTOR_DDL:
        con.execute(ddl).fetchall()
    ensure_ic_columns(con)


def ensure_ic_columns(con: Any) -> None:
    """给已存在的 IC 表补上新列。

    Args:
        con: 写连接。

    Note:
        ``PRAGMA table_info`` 的列是 ``(cid, name, type, ...)`` ——
        **名字在第 2 列**。用 ``row[0]`` 会拿到序号 0,1,2…，于是每一列都被
        判为「缺失」并触发 ``Column with name "factor" already exists``。

        新增列必须**允许 NULL**：旧行没有置信区间，只能留空。要加
        ``NOT NULL`` 列需先 ``ALTER`` 成可空、回填、再改约束。
    """
    existing = {row[1] for row in con.execute(f"PRAGMA table_info('{TABLE_FACTOR_IC}')").fetchall()}
    for name, sql_type in FACTOR_IC_FIELDS:
        if name not in existing:
            # 只补可空列；NOT NULL 的列补上去会因为旧行为空而失败。
            nullable = sql_type.replace(" NOT NULL", "")
            logger.info("给 %s 补列 %s（%s）", TABLE_FACTOR_IC, name, nullable)
            con.execute(f"ALTER TABLE {TABLE_FACTOR_IC} ADD COLUMN {quote_ident(name)} {nullable}").fetchall()


def _open(db_path: str | None = None):
    """打开可写连接并确保三张因子表存在。

    Args:
        db_path: 数据库路径；``None`` 用项目默认库。

    Returns:
        duckdb connection: **不要关闭** —— 它是按路径缓存的单例，关掉会让
        下一次调用拿到已关闭的句柄。统一由 ``database.close_all()`` 释放。

    Raises:
        FileNotFoundError: 路径不存在（``db_path`` 显式给出且文件不存在时）。

    Note:
        写库前必须放掉**同一路径**的只读连接 —— DuckDB 不允许同一进程内
        以不同配置同时打开同一库文件。用 ``close_readonly(db_path)``
        而不是 ``close_all()``：后者会连写连接一起关掉。

        **显式 ``db_path`` 且文件不存在时抛错，不静默建空库。** 静默建成
        一个只有三张因子表的空库，后续 ``SELECT`` 会返回空表而不是报错 ——
        「我以为在写主库，其实写进了一个刚建的空文件」是最难发现的错误。
    """
    close_readonly(db_path)
    con = connect(db_path, read_only=False)
    ensure_factor_tables(con)
    return con


def _empty(columns: Sequence[str]) -> pd.DataFrame:
    """构造带固定列名的空表。

    Args:
        columns: 列名序列。

    Returns:
        pd.DataFrame: 空表但列名齐全 —— 调用方不必判空。
    """
    return pd.DataFrame(columns=list(columns))


# --------------------------------------------------------------------------
# 冗余表
# --------------------------------------------------------------------------


def save_redundant_pairs(
    pairs: Iterable[Any],
    *,
    start: Any,
    end: Any,
    threshold: float,
    sample_dates: int,
    db_path: str | None = None,
) -> int:
    """把高相关因子对落库。

    Args:
        pairs: ``(保留的, 建议剔除的, 相关系数)`` 三元组序列。
        start: 相关矩阵所用区间起始日。
        end: 区间结束日。
        threshold: 判定阈值（写进表里，便于回溯「当时用的是哪个门槛」）。
        sample_dates: 采样天数。
        db_path: 数据库路径。

    Returns:
        int: 写入行数。

    Note:
        **同区间同阈值重跑时先删旧行**，避免表随重跑膨胀。

        ``threshold`` 和 ``sample_dates`` 必须落库 —— 半年后回看「这两只
        因子相关 0.93」时，不知道当时用的是 0.9 还是 0.95 的门槛，就无法
        判断该不该合并。
    """
    now = datetime.now()
    start_d, end_d = as_date(start), as_date(end)
    field_names = [name for name, _ in FACTOR_REDUNDANCY_FIELDS]

    rows: list[tuple] = []
    for item in pairs or ():
        keep, drop, corr = (list(item) + [None, None, None])[:3]
        if keep is None or drop is None:
            continue
        values = {
            "keep": canonical_factor(keep),
            "drop": canonical_factor(drop),
            "corr": say_finite(corr),
            "threshold": say_finite(threshold),
            "start": start_d,
            "end": end_d,
            "sample_dates": int(sample_dates),
            "computed_at": now,
        }
        rows.append(tuple(values[name] for name in field_names))
    if not rows:
        return 0

    con = _open(db_path)
    insert_columns = ", ".join(quote_ident(n) for n in field_names)
    placeholders = ", ".join("?" for _ in field_names)
    con.execute("BEGIN TRANSACTION")
    try:
        con.execute(
            f"DELETE FROM {TABLE_FACTOR_REDUNDANCY} "
            f"WHERE {quote_ident('start')} IS NOT DISTINCT FROM ? "
            f"AND {quote_ident('end')} IS NOT DISTINCT FROM ? "
            "AND sample_dates = ? AND threshold = ?",
            [start_d, end_d, int(sample_dates), float(threshold)],
        ).fetchall()
        con.executemany(f"INSERT INTO {TABLE_FACTOR_REDUNDANCY} ({insert_columns}) VALUES ({placeholders})", rows)
        con.execute("COMMIT").fetchall()
    except Exception:
        con.execute("ROLLBACK").fetchall()
        raise
    return len(rows)


def load_redundant_pairs(db_path: str | None = None, *, latest_only: bool = True) -> pd.DataFrame:
    """读取因子冗余表。

    Args:
        db_path: 数据库路径。
        latest_only: 只返回 ``computed_at`` 最新那一批。

    Returns:
        pd.DataFrame: 表不存在或为空时返回空表（列名齐全）。

    Note:
        按 ``abs(corr) DESC`` 排序 —— 最该合并的排最前。用 ``ABS`` 是因为
        强负相关（``rev_1m`` 与 ``mom20`` 是 −1.0）同样冗余。
    """
    empty = _empty([name for name, _ in FACTOR_REDUNDANCY_FIELDS])
    con = connect(db_path)
    if not con.execute("SELECT count(*) FROM information_schema.tables WHERE table_name = ?", [TABLE_FACTOR_REDUNDANCY]).fetchone()[0]:
        return empty
    sql = f"SELECT * FROM {TABLE_FACTOR_REDUNDANCY}"
    if latest_only:
        sql += f" WHERE computed_at = (SELECT max(computed_at) FROM {TABLE_FACTOR_REDUNDANCY})"
    sql += " ORDER BY abs(corr) DESC"
    return con.execute(sql).fetch_df()


# --------------------------------------------------------------------------
# factor_report
# --------------------------------------------------------------------------


def save_factor_reports(
    reports: Iterable[Any],
    *,
    start: Any,
    end: Any,
    bench_cagr: float,
    hold: int,
    n_hold: int,
    train_end: Any = None,
    db_path: str | None = None,
) -> int:
    """把一批因子报告写入 ``factor_report`` 表。

    Args:
        reports: 报告对象序列（需有 ``name``/``coverage``/``ic``/… 属性）。
        start: 评估区间起始日。
        end: 评估区间结束日。
        bench_cagr: 评估期等权基准年化。
        hold: 调仓间隔（交易日）。
        n_hold: 持仓只数。
        train_end: 训练期最后一天；``None`` 表示样本内。
        db_path: 数据库路径。

    Returns:
        int: 实际写入行数。

    Note:
        同一 ``(factor, start, end, train_end, hold, n_hold)`` 的旧行会先被
        删除，因此重复跑同一组参数不会让表膨胀。

        **已知重复因子（``rev_1m``）会在构造行之前被剔掉**，因此写入行数
        可能少于 ``len(reports)``。理由见 :func:`drop_duplicate_reports`。

        行元组按**字段表**顺序组装，不写死 22 元组 —— 写死时加一列就要
        手动改建表语句、占位符数、空表列名三处，漏一处就是静默错位
        （数值写进别的列）。
    """
    reports = drop_duplicate_reports(reports)
    start_d, end_d, train_d = as_date(start), as_date(end), as_date(train_end)
    now = datetime.now()
    field_names = [name for name, _ in FACTOR_REPORT_FIELDS]

    shared = {
        "start": start_d,
        "end": end_d,
        "train_end": train_d,
        "hold": int(hold),
        "n_hold": int(n_hold),
        "bench_cagr": say_finite(bench_cagr),
        "computed_at": now,
    }

    rows: list[tuple] = []
    for rep in reports:
        values = dict(shared)
        values.update(
            {
                "factor": canonical_factor(rep.name),
                "coverage": say_finite(rep.coverage),
                "ic": say_finite(rep.ic),
                "icir": say_finite(rep.icir),
                "ic_pos_ratio": say_finite(rep.ic_pos_ratio),
                "g1_cagr": say_finite(rep.g1_cagr),
                "g5_cagr": say_finite(rep.g5_cagr),
                "spread": say_finite(rep.spread),
                "spread_median": say_finite(rep.spread_median),
                "top_cagr": say_finite(rep.top_cagr),
                "top_excess": say_finite(rep.top_excess),
                "monotonic": bool(rep.monotonic),
                "direction": int(rep.direction),
                "ic_first_half": say_finite(rep.ic_first_half),
                "ic_second_half": say_finite(rep.ic_second_half),
            }
        )
        rows.append(tuple(values[name] for name in field_names))

    if not rows:
        logger.info("没有因子报告可写入")
        return 0

    con = _open(db_path)
    # ``factor`` 用 ``IN`` 而不是 ``=``：一次写入包含多个因子，按「本批
    # 实际出现的因子名」删才能只覆盖本批。用 ``= ?`` 单值会只删掉第一个
    # 因子，其余因子的旧行留着 —— 表就膨胀了。
    factor_names = sorted({canonical_factor(getattr(r, "name", r)) for r in reports})
    scalar_keys = [c for c in FACTOR_REPORT_KEY_COLUMNS if c != "factor"]
    conditions = [f"factor IN ({', '.join(['?'] * len(factor_names))})"]
    conditions += [f"{quote_ident(c)} IS NOT DISTINCT FROM ?" for c in scalar_keys]
    delete_params: list[Any] = list(factor_names) + [shared[c] for c in scalar_keys]

    con.execute(f"DELETE FROM {TABLE_FACTOR_REPORT} WHERE {' AND '.join(conditions)}", delete_params).fetchall()
    placeholders = ", ".join(["?"] * len(field_names))
    insert_columns = ", ".join(quote_ident(n) for n in field_names)
    con.executemany(f"INSERT INTO {TABLE_FACTOR_REPORT} ({insert_columns}) VALUES ({placeholders})", rows)
    con.commit()
    logger.info("已写入 %d 条因子报告到 %s", len(rows), TABLE_FACTOR_REPORT)
    return len(rows)


def load_factor_reports(
    db_path: str | None = None,
    *,
    latest_only: bool = True,
    train_end: Any = None,
    hold: int | None = None,
) -> pd.DataFrame:
    """读取因子评估结果表。

    Args:
        db_path: 数据库路径。
        latest_only: 只返回 ``computed_at`` 最新那一批。表里会同时存在不同
            参数组合的结果，全读出来会让同一个因子出现多行。
        train_end: 只看某个训练期切分的结果。``None`` 表示不过滤 ——
            **注意这会把「样本内自洽」和「样本外」的结果混在一起**，
            两者数字不可直接比较。
        hold: 只看某个调仓间隔的结果。

    Returns:
        pd.DataFrame: 表不存在或为空时返回空表（列名齐全）。

    Note:
        表不存在时**不抛异常**，返回空表 —— 看板首次启动、库还没写过因子
        结果是正常状态，不该让窗口起不来。

        条件用列表拼，不靠手写 ``" AND "`` / ``" WHERE "`` 三目表达式 ——
        旧写法每加一个过滤条件就要重新推导一次前缀，漏掉时 SQL 语法错。
    """
    empty = _empty([name for name, _ in FACTOR_REPORT_FIELDS])
    con = connect(db_path)
    if not con.execute("SELECT count(*) FROM information_schema.tables WHERE table_name = ?", [TABLE_FACTOR_REPORT]).fetchone()[0]:
        return empty
    conditions: list[str] = []
    params: list[Any] = []
    if latest_only:
        conditions.append(f"computed_at = (SELECT max(computed_at) FROM {TABLE_FACTOR_REPORT})")
    if train_end is not None:
        conditions.append("train_end IS NOT DISTINCT FROM ?")
        params.append(as_date(train_end))
    if hold is not None:
        conditions.append("hold = ?")
        params.append(int(hold))
    sql = f"SELECT * FROM {TABLE_FACTOR_REPORT}"
    if conditions:
        sql += " WHERE " + " AND ".join(conditions)
    sql += " ORDER BY top_excess DESC NULLS LAST"
    return con.execute(sql, params).fetch_df()


# --------------------------------------------------------------------------
# IC 表
# --------------------------------------------------------------------------


def _text(value: Any) -> str | None:
    """取文本；NaN/None 变 ``None``。"""
    if value is None:
        return None
    if isinstance(value, float) and value != value:
        return None
    text = str(value)
    return None if text in ("", "nan", "None") else text


def _flag(value: Any) -> bool | None:
    """取布尔；NaN/NA/None 变 ``None``（SQL NULL）。

    Note:
        ``CI_显著`` 来自 :func:`quant1.factors.ic_confidence.ic_confidence_table`，
        可能是 ``numpy.bool_``。``pd.NA`` 直接 ``bool()`` 会抛 ``TypeError``，
        所以先看类型。
    """
    if value is None:
        return None
    if isinstance(value, float) and value != value:
        return None
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("", "nan", "none", "null"):
            return None
        return text in ("true", "1", "yes", "是")
    try:
        return bool(value)
    except (TypeError, ValueError):
        return None


def save_ic_table(
    table: pd.DataFrame,
    *,
    start: Any,
    end: Any,
    freq: int,
    step: int,
    top_n: int | None = None,
    pe_min: float | None = None,
    pe_max: float | None = None,
    db_path: str | None = None,
) -> int:
    """把 ``factor_ic_table`` 的输出落库。

    Args:
        table: 每因子一行的 IC 结果表。
        start: 区间起始日。
        end: 区间结束日。
        freq: 前向收益窗口。
        step: 调仓点间隔。
        top_n: 该次运行的市值排名上限；``None`` 表示不限。
        pe_min: PE 下限。
        pe_max: PE 上限。
        db_path: 数据库路径。

    Returns:
        int: 实际写入行数。

    Note:
        主键是 ``(factor, start, end, freq, step, top_n, pe_min, pe_max)``
        —— 同参数重跑覆盖旧行。**参数进主键是必要的**：同一因子在不同
        ``freq`` 或不同粗筛池上的 IC 是两个不同的数字，混在一起就无法回答
        「这个因子到底多强」。

        **输入不含 CI 列时保留库内已有值而不是写 NULL。** 见模块 docstring
        的「只刷新 IC 不该抹掉 CI」。

        ``has_ci`` 的判据是「列存在**且非全空**」而不是「列存在」：
        ``ic_confidence_table`` 若某因子样本不足也会给 NaN —— 那是
        「算了但没结果」，该如实写 NULL。
    """
    if not isinstance(table, pd.DataFrame) or table.empty:
        return 0

    start_d, end_d = as_date(start), as_date(end)
    now = datetime.now()
    key = {
        "start": start_d,
        "end": end_d,
        "freq": int(freq),
        "step": int(step),
        "top_n": None if top_n is None else int(top_n),
        "pe_min": say_finite(pe_min),
        "pe_max": say_finite(pe_max),
    }

    has_ci = "CI_low" in table.columns and bool(table["CI_low"].notna().any())

    rows: list[tuple] = []
    field_names = [name for name, _ in FACTOR_IC_FIELDS]
    for _, rec in table.iterrows():
        values = dict(key)
        n_periods = _num(rec.get("n_periods"))
        factor_name = _text(rec.get("factor"))
        values.update(
            {
                "factor": None if factor_name is None else canonical_factor(factor_name),
                "ic": _num(rec.get("IC")),
                "ic_std": _num(rec.get("IC_std")),
                "ic_ir": _num(rec.get("IC_IR")),
                "ic_pos_ratio": _num(rec.get("IC>0占比")),
                "ci_low": _num(rec.get("CI_low")),
                "ci_high": _num(rec.get("CI_high")),
                "ci_width": _num(rec.get("CI_width")),
                "ci_significant": _flag(rec.get("CI_显著")),
                "n_periods": None if n_periods is None else int(n_periods),
                "direction": _text(rec.get("方向")),
                "validity": _text(rec.get("有效性")),
                "stability": _text(rec.get("稳定性")),
                "computed_at": now,
            }
        )
        if values["factor"] is None:
            continue
        rows.append(tuple(values[name] for name in field_names))
    if not rows:
        return 0

    con = _open(db_path)
    placeholders = ", ".join("?" for _ in field_names)
    con.execute("BEGIN TRANSACTION")
    try:
        # 删除条件 = 参数列全部相同 + 因子名在本批名单里。
        # 逐行删会让 119 次 DELETE 变成 119 个事务；一次按名单删。
        param_conds = " AND ".join(f"{quote_ident(c)} IS NOT DISTINCT FROM ?" for c in FACTOR_IC_PARAM_COLUMNS)
        names = sorted({r[IC_NAME_INDEX] for r in rows})
        name_placeholders = ", ".join("?" for _ in names)
        delete_params = [key[c] for c in FACTOR_IC_PARAM_COLUMNS] + names

        # 本次没算 CI 时，先把旧行的四个 CI 列读出来，稍后填回。
        carried: dict = {}
        if not has_ci:
            old_rows = con.execute(
                f"SELECT factor, {', '.join(FACTOR_IC_CI_COLUMNS)} FROM {TABLE_FACTOR_IC} "
                f"WHERE {param_conds} AND factor IN ({name_placeholders})",
                delete_params,
            ).fetchall()
            carried = {str(r[0]): tuple(r[1:]) for r in old_rows}

        con.execute(f"DELETE FROM {TABLE_FACTOR_IC} WHERE {param_conds} AND factor IN ({name_placeholders})", delete_params).fetchall()

        if carried:
            ci_idx = [field_names.index(c) for c in FACTOR_IC_CI_COLUMNS]
            patched: list[tuple] = []
            for row in rows:
                saved = carried.get(str(row[IC_NAME_INDEX]))
                if saved is None:
                    patched.append(row)
                    continue
                mutable: list[Any] = list(row)
                for pos, value in zip(ci_idx, saved, strict=True):
                    mutable[pos] = value
                patched.append(tuple(mutable))
            rows = patched

        # **必须显式写列名**：旧库升级时 CI 列是 ALTER 追加的，物理顺序
        # 排在 computed_at 之后，而 rows 按字段表顺序组装。无列名的
        # INSERT ... VALUES 按位置绑定，会把 n_periods 塞进 computed_at。
        insert_columns = ", ".join(quote_ident(n) for n in field_names)
        con.executemany(f"INSERT INTO {TABLE_FACTOR_IC} ({insert_columns}) VALUES ({placeholders})", rows)
        con.execute("COMMIT").fetchall()
    except Exception:
        con.execute("ROLLBACK").fetchall()
        raise
    return len(rows)


def clear_ic_confidence(db_path: str | None = None, *, freq: int | None = None) -> int:
    """显式清空 IC 结果表里的置信区间列。

    Args:
        db_path: 数据库路径。
        freq: 只清某个前向窗口的结果；``None`` 表示全部。

    Returns:
        int: 被清空的行数。表不存在时返回 ``0``。

    Note:
        **为什么需要一个单独的函数**：:func:`save_ic_table` 在输入不含 CI 列
        时会保留库内旧值（否则一次「只刷新 IC」的重跑会静默抹掉花时间算出
        的区间）。于是「怎么清空」就成了一个必须显式回答的问题 ——
        这个函数就是那个答案。
    """
    con = _open(db_path)
    where = ""
    params: list[Any] = []
    if freq is not None:
        where = " WHERE freq = ?"
        params.append(int(freq))
    before = con.execute(f"SELECT count(*) FROM {TABLE_FACTOR_IC}{where}", params).fetchone()
    sets = ", ".join(f"{c} = NULL" for c in FACTOR_IC_CI_COLUMNS)
    con.execute(f"UPDATE {TABLE_FACTOR_IC} SET {sets}{where}", params).fetchall()
    con.commit()
    return int(before[0]) if before else 0


def load_ic_table(db_path: str | None = None, *, latest_only: bool = True, freq: int | None = None) -> pd.DataFrame:
    """读取 IC 结果表。

    Args:
        db_path: 数据库路径。
        latest_only: 只返回 ``computed_at`` 最新那一批。
        freq: 只看某个前向窗口的结果。

    Returns:
        pd.DataFrame: 表不存在或为空时返回空表（列名齐全）。

    Note:
        按 ``abs(ic) DESC NULLS LAST`` 排序。``NULLS LAST`` 是显式声明 ——
        DuckDB 的 ``DESC`` 默认也确实把 NULL 排最后，但**对 NaN 无效**，
        所以写入侧必须先把 NaN 转成 NULL（见 :func:`say_finite`）。
    """
    empty = _empty([name for name, _ in FACTOR_IC_FIELDS])
    con = connect(db_path)
    if not con.execute("SELECT count(*) FROM information_schema.tables WHERE table_name = ?", [TABLE_FACTOR_IC]).fetchone()[0]:
        return empty
    conditions: list[str] = []
    params: list[Any] = []
    if latest_only:
        conditions.append(f"computed_at = (SELECT max(computed_at) FROM {TABLE_FACTOR_IC})")
    if freq is not None:
        conditions.append("freq = ?")
        params.append(int(freq))
    sql = f"SELECT * FROM {TABLE_FACTOR_IC}"
    if conditions:
        sql += " WHERE " + " AND ".join(conditions)
    sql += " ORDER BY abs(ic) DESC NULLS LAST"
    return con.execute(sql, params).fetch_df()


# --------------------------------------------------------------------------
# 其它
# --------------------------------------------------------------------------


def latest_computed_at(db_path: str | None = None) -> datetime | None:
    """返回表里最新一批结果的写入时间。

    Args:
        db_path: 数据库路径。

    Returns:
        ``datetime | None``: 最新 ``computed_at``；表为空或不存在时 ``None``。
        看板用它显示「这批数字是什么时候算的」—— 用户据此判断要不要重算。
    """
    con = connect(db_path)
    if not con.execute("SELECT count(*) FROM information_schema.tables WHERE table_name = ?", [TABLE_FACTOR_REPORT]).fetchone()[0]:
        return None
    row = con.execute(f"SELECT max(computed_at) FROM {TABLE_FACTOR_REPORT}").fetchone()
    return row[0] if row is not None else None


def clear_factor_reports(db_path: str | None = None) -> int:
    """清空因子评估结果表（保留表结构）。

    Args:
        db_path: 数据库路径。

    Returns:
        int: 删除的行数。
    """
    con = _open(db_path)
    before = con.execute(f"SELECT count(*) FROM {TABLE_FACTOR_REPORT}").fetchone()[0]
    con.execute(f"DELETE FROM {TABLE_FACTOR_REPORT}").fetchall()
    con.commit()
    return int(before)


def _is_registered(name: str) -> bool:
    """该名字能否在因子注册表里查到。

    Args:
        name: 因子名（新名或旧名）。

    Returns:
        bool: 注册表里有这个名字时为 ``True``。

    Note:
        单独一个函数是为了让 :func:`migrate_factor_names` 能区分
        「查得到要改名」与「查不到要保留」—— :func:`canonical_factor` 在
        查不到时返回原字符串，光看返回值分不出这两种情况。
    """
    from quant1.factors.registry import by_name

    try:
        return by_name(name) is not None
    except (KeyError, ValueError):
        return False


def migrate_factor_names(db_path: str | None = None) -> dict:
    """把三张因子表里的**旧因子名**换算成统一编号（``MV20`` → ``f1``）。

    Args:
        db_path: 数据库路径。

    Returns:
        dict: ``{表名: {"before", "renamed", "dropped", "unknown"}}``。
        表不存在时该表不出现在结果里；库文件不存在时返回空 dict。

    Note:
        **只改名字，不重算任何数字。** 编号由因子名唯一确定（纯函数），
        所以「改 278 行历史」与「重跑一遍 IC 100s + 冗余 38s + 回测数分钟」
        在数据上完全等价，而后者还会给同一口径的结果打出两个
        ``computed_at``，让「这批数字是修复前还是修复后算的」重新变模糊。

        三张表都要处理，因为它们是**同一套因子名**的三个落点。漏掉冗余表
        最隐蔽 —— 它只在「高相关因子对」里出现，平时不查这张表。

        注册表里查不到的旧名（测试夹具写的 ``f0``、历史未登记项）
        **原样保留**并记进 ``unknown``，而不是删掉或塞个假编号 ——
        那会让「未登记」变成「已登记但编错了」。

        **例外是 :data:`quant1.factors.registry.DROPPED_DUPLICATES`**：
        ``rev_1m`` 等于 ``-mom20``，而 ``mom20`` 映射到固定编号。把它也改写成
        该编号会让 ``factor_report`` 出现两行主键相同、IC 互为相反数的记录，
        所以这类名字是**删除**而非改名。删之前先数行数，结果记进 ``dropped``。

        可重复执行：已经是新名的行不再有变化，第二次跑 ``renamed=0``。
    """
    from quant1.factors.registry import DROPPED_DUPLICATES

    # 库文件不存在时返回空 dict 而不是抛 —— 调用方（CLI 的 --migrate-names）
    # 会在首次装库时调到，抛异常会让整条命令失败，而「还没有库」是正常状态。
    if db_path is not None and not os.path.exists(db_path):
        return {}

    targets = {
        TABLE_FACTOR_IC: [("factor",)],
        TABLE_FACTOR_REPORT: [("factor",)],
        TABLE_FACTOR_REDUNDANCY: [("keep",), ("drop",)],
    }

    con = _open(db_path)
    report: dict = {}
    existing_tables = {r[0] for r in con.execute("SELECT table_name FROM information_schema.tables").fetchall()}
    for table, columns in targets.items():
        if table not in existing_tables:
            continue
        col_names = [c for group in columns for c in group]
        pairs: set = set()
        unknown: list[str] = []
        # 一次扫描同时得出三件事：要改名的对、要删除的重复名、查不到的名字。
        # 分开扫会把同一张表的 DISTINCT 查两遍（冗余表还有 keep/drop 两列）。
        for col in col_names:
            rows = con.execute(f"SELECT DISTINCT {quote_ident(col)} FROM {table} WHERE {quote_ident(col)} IS NOT NULL").fetchall()
            for (value,) in rows:
                text = str(value)
                if text in DROPPED_DUPLICATES:
                    continue
                if not _is_registered(text):
                    unknown.append(text)
                    continue
                new = canonical_factor(text)
                if new != text:
                    pairs.add((col, text, new))

        before = int(con.execute(f"SELECT count(*) FROM {table}").fetchone()[0])

        to_delete = [(col, dup) for col in col_names for dup in DROPPED_DUPLICATES]
        has_dups = any(con.execute(f"SELECT count(*) FROM {table} WHERE {quote_ident(col)} = ?", [dup]).fetchone()[0] for col, dup in to_delete)

        dropped = 0
        if pairs or has_dups:
            con.execute("BEGIN TRANSACTION")
            try:
                for col, old, new in sorted(pairs):
                    con.execute(f"UPDATE {table} SET {quote_ident(col)} = ? WHERE {quote_ident(col)} = ?", [new, old]).fetchall()
                # 重复因子的历史行必须**删掉**而不是改名，理由见 docstring
                for col, dup in to_delete:
                    n = int(con.execute(f"SELECT count(*) FROM {table} WHERE {quote_ident(col)} = ?", [dup]).fetchone()[0])
                    if n:
                        con.execute(f"DELETE FROM {table} WHERE {quote_ident(col)} = ?", [dup]).fetchall()
                        dropped += n
                con.execute("COMMIT").fetchall()
            except Exception:
                con.execute("ROLLBACK").fetchall()
                raise

        report[table] = {"before": before, "renamed": len(pairs), "dropped": dropped, "unknown": sorted(set(unknown))}
    return report


def db_path_of(db_path: str | None = None) -> str:
    """解析数据库路径（供测试断言用）。

    Args:
        db_path: 覆盖路径；``None`` 用项目默认库。

    Returns:
        str: 规范化后的路径。
    """
    from quant1.data.database import DEFAULT_DATA_DIR

    if db_path:
        return os.path.normpath(db_path)
    return os.path.normpath(str(DEFAULT_DATA_DIR))
