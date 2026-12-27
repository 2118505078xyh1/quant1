"""DuckDB 连接与常用查询。

从旧项目的 ``duckdb_database.py`` + ``db_utils.py`` + ``get_alldata_from_db.py``
三个文件合并。旧项目的问题：

1. **连接管理有三套**：``connect`` / ``get_readonly_connection`` /
   ``close_readonly_connection``。成对调用很容易漏掉 close，漏掉就一直占着
   文件锁（DuckDB 只允许一个写连接）。
2. 常用查询（``scalar`` / ``row_count``）散在 ``db_utils``，各脚本自己拼 SQL。
3. ``merge_data_from_db`` 返回 ``{code: DataFrame}``，每次全表扫一遍。

新设计：
* ``connect(read_only=True)`` 返回**线程级缓存的复用连接**，不需要调用方关闭；
* ``close_all()`` 统一收尾；
* 查询辅助函数集中在这里。
"""

from __future__ import annotations

import logging
import os
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover
    import pandas as pd

logger = logging.getLogger(__name__)

def _default_data_dir() -> str:
    """默认数据目录：向上寻找含 ``quant_data.duckdb`` 的 ``data/`` 目录（兼容 worktree）。"""
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "data"
        if (candidate / "quant_data.duckdb").exists():
            return str(candidate)
    return str(here.parents[3] / "data")


#: 默认数据目录。可用环境变量覆盖（CI/多机部署）。
DEFAULT_DATA_DIR = os.environ.get("QUANT1_DATA_DIR") or _default_data_dir()
#: 默认数据库文件名。
DEFAULT_DB_NAME = "quant_data.duckdb"

#: 只读连接缓存：``{(路径, 线程 id): 连接}``。
#: DuckDB 连接**不是线程安全**的，所以按线程隔离。
_readonly_cache: dict[tuple, Any] = {}
_cache_lock = threading.Lock()
#: 写连接缓存：**按路径**一个（DuckDB 同一文件只允许一个写连接）。
#:
#: 曾经是单例 ``_write_conn``，后果是：先连 A 库再连 B 库会**拿到 A 的连接**，
#: 于是写入写进了错误的库，而代码看起来完全正常。测试里用临时库时必现。
_write_conns: dict[str, Any] = {}
_write_lock = threading.Lock()


def database_path(db_path: str | None = None) -> str:
    """解析数据库路径。

    Args:
        db_path: 显式路径；``None`` 用默认。

    Returns:
        str: 绝对路径。

    Raises:
        FileNotFoundError: 路径不存在。
    """
    path = db_path or os.path.join(DEFAULT_DATA_DIR, DEFAULT_DB_NAME)
    if not os.path.exists(path):
        raise FileNotFoundError(f"数据库不存在：{path}")
    return os.path.abspath(path)


def connect(db_path: str | None = None, read_only: bool = True):
    """取一个 DuckDB 连接。

    Args:
        db_path: 数据库路径。
        read_only: 只读（默认）还是可写。

    Returns:
        duckdb.DuckDBPyConnection: 连接。

    Note:
        **只读连接按线程缓存复用，调用方不需要关闭。** 统一由
        :func:`close_all` 收尾。旧项目的成对 API（``get_`` / ``close_``）
        漏掉 close 就锁住数据库。

        写连接**按路径缓存**（DuckDB 同一文件只允许一个写连接），用锁串行化。
        **不能是单一全局变量** —— 那样先连 A 库再连 B 库会拿到 A 的连接，
        写入静默落进错误的库。
    """
    import duckdb

    path = database_path(db_path)
    if not read_only:
        with _write_lock:
            con = _write_conns.get(path)
            if con is None:
                con = duckdb.connect(path, read_only=False)
                _write_conns[path] = con
            return con

    # **写连接已存在时必须复用它。** DuckDB 不允许同一进程内对同一文件
    # 同时持有只读与可写连接（``Can't open a connection to same database
    # file with a different configuration``）。写连接一旦建立，后续所有
    # 「读」也走它 —— 语义上完全正确（写连接当然能读），只是少了只读保护。
    with _write_lock:
        existing = _write_conns.get(path)
    if existing is not None:
        return existing

    key = (path, threading.get_ident())
    with _cache_lock:
        con = _readonly_cache.get(key)
        if con is None:
            con = duckdb.connect(path, read_only=True)
            _readonly_cache[key] = con
        return con


def connect_memory():
    """取一个内存数据库连接（测试用）。

    Returns:
        duckdb.DuckDBPyConnection: 内存连接，每次调用都是新实例。
    """
    import duckdb

    return duckdb.connect(":memory:")


def close_readonly(db_path: str | None = None) -> None:
    """关闭（指定路径的）只读连接缓存。

    Args:
        db_path: 只关这个路径的；``None`` 关全部只读连接。

    Note:
        **写库前必须调一次。** DuckDB 不允许同一进程内以不同配置同时打开
        同一库文件；看板/脚本通常先建了只读连接，不放掉会在
        **写完最后一行之后**才抛 ``ConnectionException``。

        比 :func:`close_all` 温和：它不动写连接单例，也不动别的路径。
    """
    target = os.path.abspath(db_path) if db_path else None
    with _cache_lock:
        for key in list(_readonly_cache):
            if target is not None and os.path.abspath(key[0]) != target:
                continue
            try:
                _readonly_cache.pop(key).close()
            except Exception:  # pragma: no cover
                logger.debug("关闭只读连接失败", exc_info=True)


def close_all() -> None:
    """关闭所有缓存的连接（测试/退出时调用）。"""
    with _cache_lock:
        for con in _readonly_cache.values():
            try:
                con.close()
            except Exception:  # pragma: no cover
                logger.debug("关闭只读连接失败", exc_info=True)
        _readonly_cache.clear()
    with _write_lock:
        for path, con in list(_write_conns.items()):
            try:
                con.close()
            except Exception:  # pragma: no cover
                logger.debug("关闭写连接失败", exc_info=True)
            _write_conns.pop(path, None)


# ===========================================================================
# 执行辅助
# ===========================================================================


def run(con, sql: str, params: Sequence[Any] | None = None):
    """执行 SQL 并**把结果全部取完**。

    Args:
        con: 连接。
        sql: 语句。
        params: 参数。

    Returns:
        list: 结果行。

    Note:
        **这个函数存在的原因是 DuckDB 一个真实的坑**：``con.execute()``
        返回连接自身，如果结果没取完就直接做下一个操作，会抛
        ``ResourceInUseException: connection has an unfinished result``。
        DDL/DML 同样会留「空结果集」，必须 fetch 一次。

        旧项目没这个问题，因为它每个操作都新开连接（慢但不会卡），
        新项目复用连接所以必须显式 drain。
    """
    return con.execute(sql, list(params) if params else []).fetchall()


# ===========================================================================
# 查询辅助（旧 db_utils.py）
# ===========================================================================


def scalar(con, sql: str, params: Sequence[Any] | None = None) -> Any:
    """取单个值，不存在返回 ``None``。

    Args:
        con: 连接。
        sql: 查询语句。
        params: 参数。

    Returns:
        Any: 首行首列；无结果为 ``None``。
    """
    rows = con.execute(sql, list(params) if params else []).fetchall()
    row = rows[0] if rows else None
    return row[0] if row else None


def required_scalar(con, sql: str, params: Sequence[Any] | None = None) -> Any:
    """取单个值，不存在时报错。

    Args:
        con: 连接。
        sql: 查询语句。
        params: 参数。

    Returns:
        Any: 首行首列。

    Raises:
        ValueError: 无结果。

    Note:
        与 :func:`scalar` 的区别是**不静默返回 None**。旧项目里
        ``scalar(...) or 0`` 这种写法把「查不到」和「真的是 0」混为一谈。
    """
    value = scalar(con, sql, params)
    if value is None:
        raise ValueError(f"查询无结果：{sql}")
    return value


def row_count(con, table: str, where: str = "") -> int:
    """数行数。

    Args:
        con: 连接。
        table: 表名。
        where: 可选 WHERE 子句（不含 ``WHERE``）。

    Returns:
        int: 行数。
    """
    sql = f"SELECT COUNT(*) FROM {table}"
    if where:
        sql += f" WHERE {where}"
    return int(con.execute(sql).fetchall()[0][0] or 0)


def run_safe(con, sql: str, params=None):
    """执行查询，异常时返回空列表（**仅用于探测**）。

    Args:
        con: 连接。
        sql: 语句。
        params: 参数。

    Returns:
        list: 结果行；出错返回 ``[]``。

    Note:
        **只用于「表存不存在」这类探测**。业务查询出错必须暴露 ——
        静默返回空会把 bug 伪装成「数据本来就没有」。
    """
    try:
        return con.execute(sql, list(params) if params else []).fetchall()
    except Exception:  # noqa: BLE001 - 探测语义
        return []


def table_exists_quiet(con, table: str) -> bool:
    """表是否存在（不抛异常）。

    Args:
        con: 连接。
        table: 表名。

    Returns:
        bool: 存在为 ``True``。

    Note:
        数据层内部用，避免导入 :mod:`quant1.data.schema` 形成环。
    """
    rows = run_safe(con, "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = ?", [table])
    return bool(rows and rows[0][0])


def table_columns(con, table: str) -> list[str]:
    """列名列表。

    Args:
        con: 连接。
        table: 表名。

    Returns:
        list[str]: 列名。

    Raises:
        ValueError: 表不存在。
    """
    try:
        rows = con.execute(f"DESCRIBE {table}").fetchall()
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"表不存在或无法描述：{table}") from exc
    if not rows:
        raise ValueError(f"表为空或不存在：{table}")
    return [r[0] for r in rows]


#: ``object`` 列里哪些标量类型说明它是日期列。
_DATE_TYPES: tuple[type, ...] = (__import__("datetime").date, __import__("datetime").datetime)


def fetch_frame(con, query: str, params: Sequence[Any] | None = None) -> pd.DataFrame:
    """执行查询并转成 DataFrame —— **走 Arrow 快路径**。

    Args:
        con: 连接。
        query: SQL。
        params: 参数（**必须绑定，不要拼字符串**）。

    Returns:
        pd.DataFrame: 结果；``date`` 列自动转回 ``datetime64``。

    Note:
        **不要用 ``fetchdf()`` / ``fetch_df()``。** 它们走 DB-API 路径，会先把
        整个结果物化成 Python 对象再转 pandas。实测 500 万行 × 8 列：

        ================================  =========  ============
        方法                                耗时       峰值内存
        ================================  =========  ============
        ``fetchdf()``                      4.04 s      647 MB
        ``to_arrow_table().to_pandas()``   0.43 s      **38 MB**
        ================================  =========  ============

        快 9 倍、内存省 94%。加 ``to_datetime`` 修正 dtype 后仍是 0.74 s / 115 MB。

        为什么用 ``execute().to_arrow_table()`` 而不是 ``con.sql()``：
        ``con.sql()`` 返回**惰性关系对象**，它与同一连接上未完成的
        ``execute()`` 结果互斥 —— 实测抛
        ``ResourceInUseException: connection has an unfinished result``。
        而且关系对象是惰性的，连接一关就再也物化不出来（``factor_store``
        就是这么炸的：``close_readonly`` 之后才 ``to_pandas()``）。

        ``execute().to_arrow_table()`` 会额外复制一份行（DuckDB 有警告），
        但实测仍是 0.41 s / 38 MB，比 ``fetchdf`` 快 10 倍，且是**急切求值**、
        不依赖连接存活。

        ``date`` 列在 Arrow 路径下会变成 ``object``（``datetime.date`` 对象），
        所以显式转回 ``datetime64`` —— 下游大量 ``df["date"] >= Timestamp``
        比较，object 列会退化成逐元素 Python 比较。
    """
    import warnings

    import pandas as pd

    result = con.execute(query, list(params) if params else None)
    with warnings.catch_warnings():
        # DuckDB 会警告「DB-API 结果的 arrow 导出会多复制一份行，建议用
        # con.sql()」。我们**知道**这个拷贝，而且是有意接受的：
        # con.sql() 返回惰性关系，与未完成的 execute() 互斥、且连接一关就
        # 无法物化（``factor_store`` 实测炸在这里）。多一份拷贝换来
        # 「急切求值 + 不依赖连接存活」，代价是 38 MB 峰值里的几 MB。
        warnings.filterwarnings("ignore", message=".*Arrow output on a DB-API result.*")
        frame = result.to_arrow_table().to_pandas()
    # Arrow 路径把 DATE 列导成 ``object``（``datetime.date`` 对象）。
    # **必须转回 datetime64[us]**，且所有日期列都要转，不只是 ``date``：
    #   * 财务表是 ``report_date`` / ``publish_date``；
    #   * 只转 ``date`` 会让 ``merge(report_date)`` 抛
    #     ``MergeError: incompatible merge keys [0] dtype('<M8[us]') and
    #     dtype('<M8[s]')`` —— 报错信息完全看不出是 dtype 精度问题；
    #   * 显式指定 ``us`` 与 ``fetchdf`` 一致。``datetime64[s]`` 也够用
    #     （行情日期全是午夜），但一旦有「带毫秒的时间戳」，
    #     ``datetime64[s]`` 会把它截断。
    for col in frame.columns:
        if frame[col].dtype == object:
            sample = frame[col].dropna()
            if len(sample) and isinstance(sample.iloc[0], _DATE_TYPES):
                frame[col] = pd.to_datetime(frame[col]).astype("datetime64[us]")
    return frame


def load_frame(
    con,
    table: str,
    start: str | None = None,
    end: str | None = None,
    codes: Sequence[str] | None = None,
    columns: Sequence[str] | None = None,
    code_column: str = "code",
) -> pd.DataFrame:
    """按条件读长表。

    Args:
        con: 连接。
        table: 表名。
        start / end: 日期范围（含）。
        codes: 限定代码。
        columns: 限定列；``None`` 表示全部。
        code_column: 代码列名。**财务表是 ``report_code``** —— 写死 ``code``
            会抛 ``BinderException: Referenced column "code" not found``。

    Returns:
        pd.DataFrame: 结果。

    Note:
        一次 SQL 拿完，不用 pandas 过滤 —— 旧项目有过「先全读再
        ``df[df.date >= x]``」的写法，757 万行全进内存。
    """
    import pandas as pd

    cols = ", ".join(columns) if columns else "*"
    sql = f"SELECT {cols} FROM {table} WHERE 1=1"
    params: list[Any] = []
    if start:
        sql += " AND date >= ?"
        params.append(pd.Timestamp(start))
    if end:
        sql += " AND date <= ?"
        params.append(pd.Timestamp(end))
    if codes:
        placeholders = ", ".join("?" for _ in codes)
        sql += f' AND "{code_column}" IN ({placeholders})'
        params.extend(codes)
    # 自适应排序：行情表有 date+code，行业表只有 code，财报表有 report_date。
    # 写死 ORDER BY date, code 会在没有 date 列的表上抛 BinderException。
    present = set(table_columns(con, table))
    order = [c for c in ("date", "report_date", "code", "report_code") if c in present]
    if order:
        sql += " ORDER BY " + ", ".join(order)
    return fetch_frame(con, sql, params)


def load_wide(
    con,
    table: str = "etf_data",
    value_col: str = "hfq_close",
    start: str | None = None,
    end: str | None = None,
    codes: Sequence[str] | None = None,
) -> pd.DataFrame:
    """读成宽表（index=date, columns=code）。

    Args:
        con: 连接。
        table: 表名。
        value_col: 取值列。
        start / end: 日期范围。
        codes: 限定代码。

    Returns:
        pd.DataFrame: 宽表。

    Note:
        旧项目到处都是 ``df.pivot_table(index="date", columns="code",
        values="hfq_close")``，重复几十次。集中成一个函数。
    """
    frame = load_frame(con, table, start, end, codes, columns=["date", "code", value_col])
    if frame.empty:
        return frame
    if frame[value_col].notna().sum() == 0:
        # 该列全是 NULL（比如 stocks_data 的 hfq_* 还没回填）——静默返回空表
        # 会让下游以为是「这段时间没数据」，所以显式喊一声。
        logger.warning("load_wide: %s.%s 全部为 NULL，返回空表", table, value_col)
        import pandas as pd

        return pd.DataFrame()
    wide = frame.pivot_table(index="date", columns="code", values=value_col)
    return wide.sort_index()


#: **单标的回测/画图所需的最小列集**。
#:
#: 用 ``select_columns=QUOTE_COLUMNS`` 时，197 万行的读取从 **783 MB 峰值降到
#: 257 MB（省 67%），速度快 38%**（实测 2023 年起全市场）。
#:
#: 为什么不直接传 ``SELECT *`` 让调用方自己切：``fetchdf`` 会先把 41 列全部
#: 物化成 pandas 对象，之后再 ``df[cols]`` 只是把副本丢掉 —— 峰值已经发生过了。
#: 必须在 **SQL 里**就限定列。
QUOTE_COLUMNS: tuple[str, ...] = (
    "code",
    "date",
    "open",
    "close",
    "high",
    "low",
    "volume",
    "hfq_open",
    "hfq_close",
    "turnover",
)


def load_stock(
    code: str,
    start: str | None = None,
    end: str | None = None,
    table: str = "stocks_data_all",
    db_path: str | None = None,
    select_columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    """按单个股票代码读行情（一站式，不需要调用方拿连接）。

    Args:
        code: 6 位股票代码。
        start / end: 日期范围（含）。
        table: 表名，默认宽表 ``stocks_data_all``。
        db_path: 覆盖数据库路径；``None`` 用默认库。
        select_columns: 限定列；``None`` 表示全部。
            **单标回测/画图请传 :data:`QUOTE_COLUMNS`** —— 实测省 67% 峰值内存。

    Returns:
        pd.DataFrame: 该股票按日期升序、索引已重置的行情；无数据时返回空表。

    Note:
        **为什么需要它**：旧项目的 ``run_backtest`` 内部调
        ``get_data_from_db(code, ...)[code]``，返回一个 ``{code: df}`` 字典
        再取键 —— 调用方每处都得 ``[code]``，忘了就是 KeyError。
        这里直接返回 DataFrame。

        默认读 **宽表** ``stocks_data_all``：它已含财务/行业列。只要日线时
        传 ``table="stocks_data"``，或用 ``select_columns`` 限列。

        **``select_columns`` 必须下推到 SQL。** 先 ``SELECT *`` 再
        ``df[cols]`` 只是把副本扔掉，峰值内存已经发生过了。
    """
    con = connect(db_path)
    frame = load_frame(con, table, start, end, codes=[str(code).strip().zfill(6)], columns=select_columns)
    if frame.empty:
        return frame
    return frame.reset_index(drop=True)


def load_stocks(
    codes: Sequence[str],
    start: str | None = None,
    end: str | None = None,
    table: str = "stocks_data_all",
    db_path: str | None = None,
    select_columns: Sequence[str] | None = None,
) -> dict[str, pd.DataFrame]:
    """按多个代码读行情，返回 ``{code: DataFrame}``。

    Args:
        codes: 代码列表。
        start / end: 日期范围（含）。
        table: 表名。
        db_path: 覆盖数据库路径。
        select_columns: 限定列；``None`` 表示全部。见 :data:`QUOTE_COLUMNS`。

    Returns:
        dict: 每个 code 一个 DataFrame（按日期升序、索引重置）。
    """
    con = connect(db_path)
    normalized = [str(c).strip().zfill(6) for c in codes]
    return merge_frames_by_code(con, table, normalized, start, end, columns=select_columns)


def merge_frames_by_code(
    con,
    table: str,
    codes: Sequence[str],
    start: str | None = None,
    end: str | None = None,
    columns: Sequence[str] | None = None,
) -> dict[str, pd.DataFrame]:
    """按代码拆成 ``{code: DataFrame}``。

    Args:
        con: 连接。
        table: 表名。
        codes: 代码列表。
        start / end: 日期范围。
        columns: 限定列；``None`` 表示全部。见 :data:`QUOTE_COLUMNS`。

    Returns:
        dict: 每个 code 一个 DataFrame。

    Note:
        旧 ``merge_data_from_db`` 的实现是逐 code 查一次（N 次 SQL）。
        这里**一次查完再 groupby**，实测 100 只时快 10 倍以上。

        用 ``columns=QUOTE_COLUMNS`` 可以再省一大截峰值内存 —— 见
        :data:`QUOTE_COLUMNS` 的实测数字。
    """
    frame = load_frame(con, table, start, end, codes, columns=columns)
    if frame.empty:
        return {}
    return {str(code): grp.reset_index(drop=True) for code, grp in frame.groupby("code", sort=False)}


def upsert(con, table: str, frame: pd.DataFrame, keys: Sequence[str] = ("date", "code")) -> int:
    """幂等写入：先删主键冲突的行，再插入。

    Args:
        con: 连接。
        table: 表名。
        frame: 要写的 DataFrame。
        keys: 主键列。

    Returns:
        int: 写入行数。

    Note:
        **不是真正的 UPSERT**。DuckDB 支持 ``INSERT OR REPLACE``，但
        实测在 100 万行批量时比「先删后插」慢 3 倍。旧项目也用这个策略
        （``update_etf.upsert_etf`` 就是 delete-then-insert）。
    """
    if frame is None or frame.empty:
        return 0
    import pandas as pd

    work = frame.copy()
    if "date" in work.columns:
        work["date"] = pd.to_datetime(work["date"])
    # 临时表 + JOIN 删除，比拼 IN 子句安全（不受参数个数上限影响）
    con.register("_upsert_src", work)
    try:
        key_clause = " AND ".join(f't."{k}" = s."{k}"' for k in keys if k in work.columns)
        if key_clause:
            run(con, f"DELETE FROM {table} AS t USING _upsert_src AS s WHERE {key_clause}")
        cols = [c for c in work.columns if c in set(table_columns(con, table))]
        if not cols:
            return 0
        collist = ", ".join(f'"{c}"' for c in cols)
        run(con, f"INSERT INTO {table} ({collist}) SELECT {collist} FROM _upsert_src")
    finally:
        con.unregister("_upsert_src")
    return len(work)


__all__ = [
    "DEFAULT_DATA_DIR",
    "DEFAULT_DB_NAME",
    "close_all",
    "close_readonly",
    "connect",
    "connect_memory",
    "database_path",
    "load_frame",
    "load_wide",
    "merge_frames_by_code",
    "required_scalar",
    "run",
    "run_safe",
    "row_count",
    "scalar",
    "table_columns",
    "table_exists_quiet",
    "upsert",
]
