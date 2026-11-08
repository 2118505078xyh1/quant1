"""历史数据裁剪与空间回收。

从旧项目 ``data/compact_history.py``（321 行）+ ``data/compact_stocks_table.py``
（167 行）迁移。旧实现的两个关键坑全部保留：

1. **``CREATE TABLE AS SELECT`` 重建 + 改名，不用 ``DELETE``。**
   ``DELETE`` 会在文件里留下已删除行占用的空洞，只有 ``VACUUM`` 才回收；
   重建是一步到位。
2. **股本数据全缺失的股票默认**保留**（``keep_no_cap=True``）。**
   实测全库 2392 只里有 266 只（657,542 行，占 9.5%）的
   ``outstanding_shares``/``turnover``/``outstanding_market`` 整只 NULL ——
   股价与成交量齐全，只是新浪股本接口不给数据（如 ``000016``，最后交易日
   2026-09-03，仍在交易）。若把 NULL 当成「不满足门槛」，它们会被判成
   小盘股而**静默删除**，且删掉的是「有行情无股本」而非「真的小」。

新实现额外的改进
----------------
* 连接不再自建自关（走 :mod:`quant1.data.database`）；
* 统计与执行共用同一份 WHERE 条件（旧实现靠字符串替换 ``code IN (`` ->
  ``report_code IN (``，很脆）；
* ``dry_run`` 与真跑看到**完全同一份**数字。
"""

from __future__ import annotations

import logging
import os
from collections.abc import Sequence
from typing import Any

import pandas as pd

from quant1.data import database as db
from quant1.data.schema import TABLE_FINANCE, TABLE_STOCKS, TABLE_STOCKS_ALL

logger = logging.getLogger(__name__)

#: 默认保留起点。
DEFAULT_SINCE = "2010-01-01"
#: 默认市值门槛（元）：50 亿。
DEFAULT_MIN_MARKET_CAP = 5e9

#: 需要裁剪的表 -> 日期列名。
TRIMMABLE_TABLES: dict[str, str] = {
    TABLE_STOCKS: "date",
    TABLE_STOCKS_ALL: "date",
    TABLE_FINANCE: "report_date",
}
#: 财务表的代码列名与其它表不同。
CODE_COLUMN: dict[str, str] = {TABLE_FINANCE: "report_code"}


def file_size_mb(path: str) -> float:
    """数据库文件大小（MB）。

    Args:
        path: 文件路径。

    Returns:
        float: MB；文件不存在时为 0。

    Note:
        DuckDB 会有 ``.wal`` 伴随文件，也要算上 —— 只看主文件会低估
        实际占用（写操作后 WAL 可能远大于主文件）。
    """
    total = 0
    for suffix in ("", ".wal"):
        candidate = path + suffix
        if os.path.exists(candidate):
            total += os.path.getsize(candidate)
    return total / (1024 * 1024)


def qualifying_codes(
    con,
    min_market_cap: float | None = DEFAULT_MIN_MARKET_CAP,
    keep_no_cap: bool = True,
) -> dict[str, Any]:
    """按市值门槛筛出要保留的股票。

    Args:
        con: 连接。
        min_market_cap: 市值门槛（元）。``None`` 表示不筛。
        keep_no_cap: 股本数据全缺失的股票是否保留。

    Returns:
        dict: ``codes``（保留的代码列表；``None`` 表示不筛）/
        ``kept`` / ``dropped`` / ``no_cap``。

    Note:
        **判据是「该股票历史上任意一天市值达标即整只保留」** ——
        不是「最后一天达标」。用最后一天会让 2015 年是大盘股、2024 年
        因股价下跌跌出门槛的公司被整只删除，而它在样本期前段是有效的。
    """
    n_total = int(db.scalar(con, f"SELECT COUNT(DISTINCT code) FROM {TABLE_STOCKS}") or 0)
    if min_market_cap is None:
        return {"codes": None, "kept": n_total, "dropped": 0, "no_cap": 0}
    rows = db.run(
        con,
        f"""SELECT code,
                   MAX(outstanding_market) AS max_cap,
                   COUNT(outstanding_market) AS n_cap
            FROM {TABLE_STOCKS}
            GROUP BY code""",
    )
    kept: list[str] = []
    dropped: list[str] = []
    no_cap: list[str] = []
    for code, max_cap, n_cap in rows:
        code = str(code)
        if not n_cap:
            no_cap.append(code)
            if keep_no_cap:
                kept.append(code)
            else:
                dropped.append(code)
            continue
        if max_cap is not None and float(max_cap) >= min_market_cap:
            kept.append(code)
        else:
            dropped.append(code)
    return {
        "codes": sorted(kept),
        "kept": len(kept),
        "dropped": len(dropped),
        "no_cap": len(no_cap),
    }


def plan(
    con,
    since: str = DEFAULT_SINCE,
    min_market_cap: float | None = DEFAULT_MIN_MARKET_CAP,
    keep_no_cap: bool = True,
) -> dict[str, Any]:
    """统计将删除的行数（不修改数据）。

    Args:
        con: 连接。
        since: 保留起点（含）。
        min_market_cap: 市值门槛。
        keep_no_cap: 无股本数据的股票是否保留。

    Returns:
        dict: ``deleted``（各表删除行数）/ ``codes``（筛选统计）/
        ``tables``（各表 total/keep/delete）。

    Note:
        ``dry_run`` 与真跑**必须看到同一份数字** —— 旧实现在这点上踩过坑：
        市值筛会在统计之前额外删掉一批股票的全部行，两者能差几百万行。
        所以这里把「代码筛选」和「行数统计」都算完才返回。
    """
    cutoff = pd.Timestamp(since)
    selection = qualifying_codes(con, min_market_cap, keep_no_cap)
    keep_codes = selection["codes"]
    tables: dict[str, dict[str, int]] = {}
    for table, date_col in TRIMMABLE_TABLES.items():
        if not db.table_exists_quiet(con, table):
            tables[table] = {"total": 0, "keep": 0, "delete": 0}
            continue
        code_col = CODE_COLUMN.get(table, "code")
        total = int(db.scalar(con, f"SELECT COUNT(*) FROM {table}") or 0)
        sql = f"SELECT COUNT(*) FROM {table} WHERE {date_col} >= ?"
        params: list[Any] = [cutoff]
        if keep_codes is not None:
            placeholders = ", ".join("?" for _ in keep_codes)
            sql += f' AND "{code_col}" IN ({placeholders})'
            params.extend(keep_codes)
        keep = int(db.scalar(con, sql, params) or 0)
        tables[table] = {"total": total, "keep": keep, "delete": total - keep}
    return {
        "since": str(cutoff.date()),
        "deleted": {t: v["delete"] for t, v in tables.items()},
        "tables": tables,
        "codes": selection,
    }


def truncate(
    con,
    since: str = DEFAULT_SINCE,
    dry_run: bool = False,
    min_market_cap: float | None = DEFAULT_MIN_MARKET_CAP,
    keep_no_cap: bool = True,
    db_path: str | None = None,
) -> dict[str, Any]:
    """把行情表裁剪到 ``since`` 之后，可选按市值筛股，并回收空间。

    Args:
        con: **可写**连接。
        since: 保留起点（含），``YYYY-MM-DD``。
        dry_run: 只统计不修改。
        min_market_cap: 市值门槛（元）；``None`` 不筛。
        keep_no_cap: 无股本数据的股票是否保留。
        db_path: 库文件路径（用于报体积）；``None`` 时不报。

    Returns:
        dict: ``before_mb`` / ``after_mb`` / ``saved_mb`` / ``deleted`` /
        ``codes``（dry_run 时 after 与 before 相同、saved 为 0）。

    Note:
        **用 ``CREATE TABLE AS SELECT`` 重建再改名，不用 ``DELETE``。**
        ``DELETE`` 留下的空洞只有 ``VACUUM`` 才回收，而 DuckDB 的
        ``VACUUM`` 在老版本上不可用。

        每张表独立事务 —— 一张失败不影响已完成的表（旧实现是整体失败）。
    """
    result = plan(con, since, min_market_cap, keep_no_cap)
    before = file_size_mb(db_path) if db_path else 0.0
    cutoff = pd.Timestamp(since)
    keep_codes = result["codes"]["codes"]

    if dry_run:
        logger.info("dry-run：将删除 %s", result["deleted"])
        return {
            "before_mb": before,
            "after_mb": before,
            "saved_mb": 0.0,
            "deleted": result["deleted"],
            "codes": result["codes"],
        }

    for table, date_col in TRIMMABLE_TABLES.items():
        info = result["tables"].get(table)
        if not info or not db.table_exists_quiet(con, table):
            continue
        if info["delete"] == 0:
            continue
        code_col = CODE_COLUMN.get(table, "code")
        select = f"SELECT * FROM {table} WHERE {date_col} >= ?"
        params: list[Any] = [cutoff]
        if keep_codes is not None:
            placeholders = ", ".join("?" for _ in keep_codes)
            select += f' AND "{code_col}" IN ({placeholders})'
            params.extend(keep_codes)
        tmp = f"{table}__trim"
        db.run(con, "BEGIN TRANSACTION")
        try:
            db.run(con, f"DROP TABLE IF EXISTS {tmp}")
            db.run(con, f"CREATE TABLE {tmp} AS {select}", params)
            db.run(con, f"DROP TABLE {table}")
            db.run(con, f"ALTER TABLE {tmp} RENAME TO {table}")
            db.run(con, "COMMIT")
        except Exception:
            db.run(con, "ROLLBACK")
            raise
        logger.info("%s 裁剪完成（删 %s 行）", table, f"{info['delete']:,}")

    db.run(con, "CHECKPOINT")
    try:
        db.run(con, "VACUUM")
    except Exception as exc:  # noqa: BLE001 - 老版本 duckdb 无 VACUUM
        logger.info("VACUUM 不可用（%s），依赖 CHECKPOINT 回收", exc)

    after = file_size_mb(db_path) if db_path else 0.0
    if db_path:
        logger.info("体积：%.1f MB -> %.1f MB（省 %.1f MB）", before, after, before - after)
    return {
        "before_mb": before,
        "after_mb": after,
        "saved_mb": before - after,
        "deleted": result["deleted"],
        "codes": result["codes"],
    }


def optimize(con, db_path: str | None = None) -> dict[str, float]:
    """只做空间回收，不删数据。

    Args:
        con: 可写连接。
        db_path: 库文件路径。

    Returns:
        dict: ``before_mb`` / ``after_mb`` / ``saved_mb``。

    Note:
        对应旧项目 ``compact_stocks_table.compact()``。用于「写了很多次之后
        文件膨胀但不想删数据」的场景。
    """
    before = file_size_mb(db_path) if db_path else 0.0
    db.run(con, "CHECKPOINT")
    try:
        db.run(con, "VACUUM")
    except Exception as exc:  # noqa: BLE001
        logger.info("VACUUM 不可用（%s）", exc)
    after = file_size_mb(db_path) if db_path else 0.0
    return {"before_mb": before, "after_mb": after, "saved_mb": before - after}


def table_inventory(con) -> pd.DataFrame:
    """列出各表的行数与代码数（排查用）。

    Args:
        con: 连接。

    Returns:
        pd.DataFrame: 列 ``table`` / ``n_rows`` / ``n_codes`` / ``start`` / ``end``。
    """
    rows = []
    for table, date_col in {**TRIMMABLE_TABLES, "etf_data": "date"}.items():
        if not db.table_exists_quiet(con, table):
            rows.append({"table": table, "n_rows": 0, "n_codes": 0, "start": None, "end": None})
            continue
        code_col = CODE_COLUMN.get(table, "code")
        result = db.run(
            con,
            f"SELECT COUNT(*), COUNT(DISTINCT {code_col}), MIN({date_col}), MAX({date_col}) FROM {table}",
        )[0]
        rows.append(
            {
                "table": table,
                "n_rows": int(result[0] or 0),
                "n_codes": int(result[1] or 0),
                "start": str(result[2]) if result[2] else None,
                "end": str(result[3]) if result[3] else None,
            }
        )
    return pd.DataFrame(rows)


def main(argv: Sequence[str] | None = None) -> int:
    """命令行入口。

    Args:
        argv: 参数（``--since`` / ``--dry-run`` / ``--min-cap`` / ``--drop-no-cap``）。

    Returns:
        int: 退出码。
    """
    import argparse

    parser = argparse.ArgumentParser(description="裁剪历史数据并回收空间")
    parser.add_argument("--since", default=DEFAULT_SINCE, help="保留起点 YYYY-MM-DD")
    parser.add_argument("--dry-run", action="store_true", help="只统计不修改")
    parser.add_argument("--min-cap", type=float, default=DEFAULT_MIN_MARKET_CAP / 1e8, help="市值门槛（亿元），0 表示不筛")
    parser.add_argument("--drop-no-cap", action="store_true", help="删除无股本数据的股票（默认保留）")
    args = parser.parse_args(list(argv) if argv is not None else None)

    min_cap = args.min_cap * 1e8 if args.min_cap and args.min_cap > 0 else None
    con = db.connect(read_only=args.dry_run)
    try:
        result = truncate(
            con,
            since=args.since,
            dry_run=args.dry_run,
            min_market_cap=min_cap,
            keep_no_cap=not args.drop_no_cap,
        )
    finally:
        db.close_all()
    logger.info("完成：%s", {k: v for k, v in result.items() if k != "codes"})
    return 0


__all__ = [
    "CODE_COLUMN",
    "DEFAULT_MIN_MARKET_CAP",
    "DEFAULT_SINCE",
    "TRIMMABLE_TABLES",
    "file_size_mb",
    "main",
    "optimize",
    "plan",
    "qualifying_codes",
    "table_inventory",
    "truncate",
]
