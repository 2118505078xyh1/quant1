"""数据库 schema 集中定义。

旧项目把 DDL 散在 ``duckdb_database.py`` / ``create_big_table.py`` /
``update_etf.py`` 三处，改一处漏一处。本模块是**唯一权威**。

为什么用常量而不是 ORM
----------------------
DuckDB 的强项是列式扫描 + 向量化，ORM 会引入不必要的抽象层。
但「表结构」必须集中 —— 这是旧项目真实吃过亏的地方（``stocks_data`` 的
``hfq_*`` 列在三个文件里各定义一次，``etf_data`` 漏了 ``iopv``/``premium``
导致下游 pivot 报 KeyError）。
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

#: 价格列（所有行情表共有）。
PRICE_COLUMNS: tuple[str, ...] = (
    "open",
    "close",
    "high",
    "low",
    "hfq_open",
    "hfq_close",
    "hfq_high",
    "hfq_low",
    "volume",
    "value",
)
#: 额外行情列（可能缺失，用 ``FLOAT``）。
EXTRA_MARKET_COLUMNS: tuple[str, ...] = ("turnover", "outstanding_shares", "outstanding_market")
#: ETF 独有列。
ETF_EXTRA_COLUMNS: tuple[str, ...] = ("iopv", "premium")

#: 表名常量 —— 避免各模块拼字符串拼错。
TABLE_STOCKS = "stocks_data"
TABLE_STOCKS_ALL = "stocks_data_all"
TABLE_ETF = "etf_data"
TABLE_FINANCE = "stocks_data_finance"
TABLE_INDUSTRY_MAP = "industry_map"
TABLE_INDUSTRY_DICT = "industry_dict"

#: 财务表原始列（中文列名来自新浪，保留原名以便与数据源对齐）。
FINANCE_RAW_COLUMNS: tuple[str, ...] = (
    "营业总收入",
    "营业成本",
    "营业总收入增长率",
    "净利润",
    "扣非净利润",
    "归母净利润",
    "归属母公司净利润增长率",
    "股东权益合计(净资产)",
    "经营现金流量净额",
    "基本每股收益",
    "每股净资产",
    "每股现金流",
    "每股资本公积金",
    "每股盈余公积金",
    "每股公积金",
    "每股未分配利润",
    "每股经营现金流",
    "毛利率",
    "销售净利率",
    "净资产收益率(ROE)",
    "总资产报酬率(ROA)",
    "资产负债率",
)

#: 宽表专用的财务日期列（**DATE 类型，不是 DOUBLE**）。
#:
#: ``publish_date`` 是做 PIT 对齐的**唯一**依据 —— 用 ``report_date`` 会
#: 提前知道尚未公布的财报，是回测里最典型的未来函数。旧项目的
#: ``create_big_table`` 会写这两列，但 DDL 定义在另一个文件里，
#: 新项目第一版漏掉了它们（实测真实库 ``stocks_data_all`` 41 列，我只有 39）。
BIG_TABLE_DATE_COLUMNS: tuple[str, ...] = ("report_date", "publish_date")

#: 财务衍生列（宽表用）。
FINANCE_DERIVED_COLUMNS: tuple[str, ...] = (
    "PE",
    "PB",
    "NP",
    "NP_TTM",
    "Core_NP",
    "REV",
    "REV_TTM",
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
    "PEG",
)


def ddl_market(
    table: str,
    extra: tuple[str, ...] = (),
    date_extra: tuple[str, ...] = (),
) -> str:
    """生成行情表 DDL。

    Args:
        table: 表名。
        extra: 额外 ``DOUBLE`` 列（如 ETF 的 ``iopv``/``premium``）。
        date_extra: 额外 ``DATE`` 列（如宽表的 ``report_date``/``publish_date``）。

    Returns:
        str: ``CREATE TABLE IF NOT EXISTS`` 语句。

    Note:
        主键是 ``(date, code)`` —— 这保证 upsert 幂等。
        旧项目有表没建主键，导致重复数据只能靠事后 ``dedupe`` 清理。

        **``date_extra`` 不能并进 ``extra``**：把 ``publish_date`` 建成
        ``DOUBLE`` 会让 ``publish_date > date`` 这类比较在 DuckDB 里抛类型
        错误，插进去的日期也会变成一串数字。
    """
    cols = ["date DATE NOT NULL", "code VARCHAR NOT NULL"]
    cols += [f"{c} DOUBLE" for c in (*PRICE_COLUMNS, *EXTRA_MARKET_COLUMNS, *extra)]
    cols += [f"{c} DATE" for c in date_extra]
    body = ",\n    ".join(cols)
    return f"CREATE TABLE IF NOT EXISTS {table} (\n    {body},\n    PRIMARY KEY (date, code)\n)"


def ddl_finance_raw() -> str:
    """生成财务原始表 DDL。

    Returns:
        str: DDL 语句。

    Note:
        主键 ``(report_code, report_date)``，其中 ``report_code`` 是 6 位代码。
        ``publish_date`` 是**公布日** —— 做 PIT（Point-In-Time）对齐必须用它，
        不能用 ``report_date``（那会提前知道尚未公布的财报）。
    """
    cols = [
        "report_date DATE NOT NULL",
        "publish_date DATE",
        "report_code VARCHAR NOT NULL",
    ]
    cols += [f'"{c}" DOUBLE' for c in FINANCE_RAW_COLUMNS]
    body = ",\n    ".join(cols)
    return f"CREATE TABLE IF NOT EXISTS {TABLE_FINANCE} (\n    {body},\n    PRIMARY KEY (report_code, report_date)\n)"


def ddl_industry() -> tuple[str, str]:
    """生成行业两张表的 DDL。

    Returns:
        tuple[str, str]: ``(industry_map DDL, industry_dict DDL)``。
    """
    m = f"CREATE TABLE IF NOT EXISTS {TABLE_INDUSTRY_MAP} (\n    code VARCHAR NOT NULL,\n    industry_id INTEGER,\n    industry_name VARCHAR,\n    updated DATE,\n    PRIMARY KEY (code)\n)"
    d = f"CREATE TABLE IF NOT EXISTS {TABLE_INDUSTRY_DICT} (\n    industry_id INTEGER PRIMARY KEY,\n    industry_name VARCHAR\n)"
    return m, d


#: 全部 DDL（按建表顺序）。
ALL_DDL: dict[str, str] = {
    TABLE_STOCKS: ddl_market(TABLE_STOCKS),
    TABLE_ETF: ddl_market(TABLE_ETF, extra=ETF_EXTRA_COLUMNS),
    TABLE_STOCKS_ALL: ddl_market(
        TABLE_STOCKS_ALL,
        extra=FINANCE_DERIVED_COLUMNS,
        date_extra=BIG_TABLE_DATE_COLUMNS,
    ),
    TABLE_FINANCE: ddl_finance_raw(),
}


def init_schema(con, verbose: bool = False) -> None:
    """建全部表（幂等）。

    Args:
        con: DuckDB 连接。
        verbose: 是否打印建表语句。

    Note:
        ``CREATE TABLE IF NOT EXISTS`` 保证重复调用安全。
        旧项目的 ``init_schema`` 在改列时必须先 ``DROP``，导致数据丢失 ——
        现在用 ``ensure_columns`` 做增量加列。
    """
    for table, ddl in ALL_DDL.items():
        if verbose:
            logger.info("建表 %s", table)
        con.execute(ddl).fetchall()
    m, d = ddl_industry()
    con.execute(m).fetchall()
    con.execute(d).fetchall()


def ensure_columns(
    con,
    table: str,
    columns: tuple[str, ...],
    date_columns: tuple[str, ...] = (),
) -> list:
    """确保表有这些列，缺的用 ``ALTER TABLE ADD COLUMN`` 补上。

    Args:
        con: DuckDB 连接。
        table: 表名。
        columns: 需要的 ``DOUBLE`` 列。
        date_columns: 需要的 ``DATE`` 列。

    Returns:
        list[str]: 实际新增的列名。

    Note:
        **这是旧项目缺的能力。** 旧实现改 schema 时要么 ``DROP`` 重建
        （丢数据），要么静默忽略（下游 KeyError）。增量加列是唯一安全的做法。
    """
    try:
        existing = {r[0] for r in con.execute(f"DESCRIBE {table}").fetchall()}
    except Exception:  # noqa: BLE001 - 表不存在
        return []
    added = []
    wanted = [(c, "DOUBLE") for c in columns] + [(c, "DATE") for c in date_columns]
    for c, dtype in wanted:
        if c not in existing:
            con.execute(f'ALTER TABLE {table} ADD COLUMN "{c}" {dtype}').fetchall()
            added.append(c)
    if added:
        logger.info("表 %s 新增列: %s", table, ", ".join(added))
    return added


def table_exists(con, table: str) -> bool:
    """表是否存在。

    Args:
        con: DuckDB 连接。
        table: 表名。

    Returns:
        bool: 存在为 ``True``。
    """
    rows = con.execute("SELECT COUNT(*) FROM information_schema.tables WHERE table_name = ?", [table]).fetchone()
    return bool(rows and rows[0])


def has_primary_key(con, table: str) -> bool:
    """表是否有主键。

    Args:
        con: DuckDB 连接。
        table: 表名。

    Returns:
        bool: 有主键返回 ``True``。

    Note:
        DuckDB 用 ``duckdb_constraints()`` 查约束。有主键的表**不可能**有重复，
        所以 :func:`dedupe` 对它们直接跳过 —— 省一次全表重写。
    """
    try:
        rows = con.execute("SELECT constraint_type FROM duckdb_constraints() WHERE table_name = ?", [table]).fetchall()
    except Exception:  # noqa: BLE001 - 老版本 DuckDB 没有这个函数
        return False
    return any(r[0] == "PRIMARY KEY" for r in rows)


def dedupe(con, table: str, keys: str = "date, code") -> int:
    """按主键去重（保留任意一条）。

    Args:
        con: DuckDB 连接。
        table: 表名。
        keys: 主键列，逗号分隔。

    Returns:
        int: 删除的行数。

    Note:
        有主键的表不该产生重复；这个函数是给**无主键的历史表**兜底的。
        旧项目用它清理过一次，删了 3000+ 行。
    """
    if has_primary_key(con, table):
        # 有主键的表结构上不可能重复 —— 全表重写没有意义，直接返回。
        return 0
    before = int(con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
    con.execute(f"CREATE OR REPLACE TEMP TABLE _dd AS SELECT *, ROW_NUMBER() OVER (PARTITION BY {keys}) AS _rn FROM {table}").fetchall()
    con.execute(f"DELETE FROM {table}").fetchall()
    con.execute(f"INSERT INTO {table} SELECT * EXCLUDE (_rn) FROM _dd WHERE _rn = 1").fetchall()
    con.execute("DROP TABLE _dd").fetchall()
    after = int(con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
    removed = before - after
    if removed:
        logger.info("表 %s 去重：%d -> %d（删 %d 行）", table, before, after, removed)
    return removed


# --------------------------------------------------------------------------
# 因子结果表（3 张）
#
# 为什么三张表而不是一张：
#   * ``factor_report``    「每因子一行」，回测口径（spread / top_excess / g1~g5）
#   * ``factor_ic_report`` 「每因子一行」，IC 口径（ic_std / n_periods / 置信区间）
#   * ``factor_redundancy``「每**对**因子一行」，关系数据（keep / drop / corr）
#
# 硬塞进一张表会让一半列永远为空，而 ``load_factor_reports`` 按
# ``top_excess DESC`` 排序 —— IC-only 行会全部排在末尾（top_excess 是 NULL），
# 看起来像「这些因子很差」而不是「这些行没有回测数据」。
# --------------------------------------------------------------------------

#: 回测口径的因子评估表字段。
FACTOR_REPORT_FIELDS: tuple = (
    ("factor", "VARCHAR NOT NULL"),
    ("start", "DATE NOT NULL"),
    ("end", "DATE NOT NULL"),
    ("train_end", "DATE"),
    ("hold", "INTEGER NOT NULL"),
    ("n_hold", "INTEGER NOT NULL"),
    ("bench_cagr", "DOUBLE"),
    ("coverage", "DOUBLE"),
    ("ic", "DOUBLE"),
    ("icir", "DOUBLE"),
    ("ic_pos_ratio", "DOUBLE"),
    ("g1_cagr", "DOUBLE"),
    ("g5_cagr", "DOUBLE"),
    ("spread", "DOUBLE"),
    ("spread_median", "DOUBLE"),
    ("top_cagr", "DOUBLE"),
    ("top_excess", "DOUBLE"),
    ("monotonic", "BOOLEAN"),
    ("direction", "INTEGER"),
    ("ic_first_half", "DOUBLE"),
    ("ic_second_half", "DOUBLE"),
    ("computed_at", "TIMESTAMP NOT NULL"),
)

#: 回测表的自然主键（同参数重跑先按这些列删旧行）。
FACTOR_REPORT_KEY_COLUMNS: tuple = ("factor", "start", "end", "train_end", "hold", "n_hold")

#: IC 口径的因子评估表字段。
#:
#: ``ci_*`` 四列**允许为空**：不带 ``--ci`` 跑出来的结果没有区间，
#: 写成 NULL 而不是 0 —— 0 会被误读成「区间宽度为 0」。
FACTOR_IC_FIELDS: tuple = (
    ("factor", "VARCHAR NOT NULL"),
    ("start", "DATE NOT NULL"),
    ("end", "DATE NOT NULL"),
    ("freq", "INTEGER NOT NULL"),
    ("step", "INTEGER NOT NULL"),
    ("top_n", "INTEGER"),
    ("pe_min", "DOUBLE"),
    ("pe_max", "DOUBLE"),
    ("ic", "DOUBLE"),
    ("ic_std", "DOUBLE"),
    ("ic_ir", "DOUBLE"),
    ("ic_pos_ratio", "DOUBLE"),
    ("ci_low", "DOUBLE"),
    ("ci_high", "DOUBLE"),
    ("ci_width", "DOUBLE"),
    ("ci_significant", "BOOLEAN"),
    ("n_periods", "INTEGER"),
    ("direction", "VARCHAR"),
    ("validity", "VARCHAR"),
    ("stability", "VARCHAR"),
    ("computed_at", "TIMESTAMP NOT NULL"),
)

#: IC 表的**参数**列（不含 ``factor``）。
#:
#: 同参数重跑时按这些列 + 本批因子名删旧行。**不能**把 ``factor`` 放进来再
#: 整批当一组参数传：每行因子名不同，一个统一的值删不掉任何已有行。
FACTOR_IC_PARAM_COLUMNS: tuple = ("start", "end", "freq", "step", "top_n", "pe_min", "pe_max")

#: 四个置信区间列（``save_ic_table`` 在两处引用：读旧值 / 写回）。
FACTOR_IC_CI_COLUMNS: tuple = ("ci_low", "ci_high", "ci_width", "ci_significant")

#: 因子冗余（高相关对）表字段。
FACTOR_REDUNDANCY_FIELDS: tuple = (
    ("keep", "VARCHAR NOT NULL"),
    ("drop", "VARCHAR NOT NULL"),
    ("corr", "DOUBLE NOT NULL"),
    ("threshold", "DOUBLE NOT NULL"),
    ("start", "DATE NOT NULL"),
    ("end", "DATE NOT NULL"),
    ("sample_dates", "INTEGER NOT NULL"),
    ("computed_at", "TIMESTAMP NOT NULL"),
)

#: 冗余表的自然主键（不含 ``computed_at``）：同参数重跑覆盖旧行。
FACTOR_REDUNDANCY_KEY_COLUMNS: tuple = ("keep", "drop", "start", "end", "sample_dates")

#: 三张表名。
TABLE_FACTOR_REPORT = "factor_report"
TABLE_FACTOR_IC = "factor_ic_report"
TABLE_FACTOR_REDUNDANCY = "factor_redundancy"

#: SQL 关键字列名 —— 必须加双引号。
#:
#: ``end``/``drop`` 是 SQL 关键字。漏引号时**建表语句**会直接语法错，
#: 而那条路径只在真正写库时才走到 —— 不碰真实库的单元测试发现不了。
SQL_RESERVED_COLUMNS = frozenset({"end", "order", "group", "select", "drop", "from", "where"})


def quote_ident(name: str) -> str:
    """把列名包成 SQL 标识符（必要时加双引号）。

    Args:
        name: 列名。

    Returns:
        str: 关键字加引号，其余原样返回。
    """
    return f'"{name}"' if name in SQL_RESERVED_COLUMNS else name


def ddl_factor_table(table: str, fields: tuple) -> str:
    """生成因子结果表的建表语句。

    Args:
        table: 表名（**必须来自本模块的常量**，不接受外部输入）。
        fields: ``((列名, SQL 类型), ...)``。

    Returns:
        str: ``CREATE TABLE IF NOT EXISTS`` 语句。

    Note:
        列名走 :func:`quote_ident`，否则 ``end``/``drop`` 会让语句语法错。
    """
    body = ",\n".join(f"    {quote_ident(n)} {t}" for n, t in fields)
    return f"CREATE TABLE IF NOT EXISTS {table} (\n{body}\n)"


#: 三张因子表的 DDL。
DDL_FACTOR_REPORT = ddl_factor_table(TABLE_FACTOR_REPORT, FACTOR_REPORT_FIELDS)
DDL_FACTOR_IC = ddl_factor_table(TABLE_FACTOR_IC, FACTOR_IC_FIELDS)
DDL_FACTOR_REDUNDANCY = ddl_factor_table(TABLE_FACTOR_REDUNDANCY, FACTOR_REDUNDANCY_FIELDS)

#: 因子表的 DDL 列表（供 :func:`init_schema` 统一执行）。
ALL_FACTOR_DDL: tuple = (DDL_FACTOR_REPORT, DDL_FACTOR_IC, DDL_FACTOR_REDUNDANCY)


__all__ = [
    "ALL_DDL",
    "BIG_TABLE_DATE_COLUMNS",
    "ETF_EXTRA_COLUMNS",
    "EXTRA_MARKET_COLUMNS",
    "FINANCE_DERIVED_COLUMNS",
    "FINANCE_RAW_COLUMNS",
    "PRICE_COLUMNS",
    "TABLE_ETF",
    "TABLE_FINANCE",
    "TABLE_INDUSTRY_DICT",
    "TABLE_INDUSTRY_MAP",
    "TABLE_STOCKS",
    "TABLE_STOCKS_ALL",
    "ALL_FACTOR_DDL",
    "DDL_FACTOR_IC",
    "DDL_FACTOR_REDUNDANCY",
    "DDL_FACTOR_REPORT",
    "FACTOR_IC_CI_COLUMNS",
    "FACTOR_IC_FIELDS",
    "FACTOR_IC_PARAM_COLUMNS",
    "FACTOR_REDUNDANCY_FIELDS",
    "FACTOR_REDUNDANCY_KEY_COLUMNS",
    "FACTOR_REPORT_FIELDS",
    "FACTOR_REPORT_KEY_COLUMNS",
    "SQL_RESERVED_COLUMNS",
    "TABLE_FACTOR_IC",
    "TABLE_FACTOR_REDUNDANCY",
    "TABLE_FACTOR_REPORT",
    "ddl_factor_table",
    "ddl_finance_raw",
    "ddl_industry",
    "ddl_market",
    "dedupe",
    "has_primary_key",
    "quote_ident",
    "ensure_columns",
    "init_schema",
    "table_exists",
]
