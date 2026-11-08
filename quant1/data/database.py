"""DuckDB 连接层 —— 只读连接复用 + 路径集中管理。

学自 vnpy 的「路径与连接不散落在业务代码里」。旧项目有 100+ 处
``from quant_code.path_all import stocks_database_path``，改路径要动很多地方。
"""

from __future__ import annotations

import logging
import os
import threading

logger = logging.getLogger(__name__)

#: 默认数据目录（与旧项目共用同一份 DuckDB，避免重复下载）。
DEFAULT_DATA_DIR = os.environ.get("QUANT1_DATA_DIR", r"<code_root>\quant\data")
#: 默认数据库文件名。
DEFAULT_DB_NAME = "quant_data.duckdb"

#: 只读连接缓存（key = (路径, 线程 id)）—— DuckDB 连接不是线程安全的。
_readonly_cache: dict = {}
_cache_lock = threading.Lock()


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
    return path


def connect(db_path: str | None = None, read_only: bool = True):
    """取一个 DuckDB 连接。

    Args:
        db_path: 数据库路径。
        read_only: 是否只读。

    Returns:
        duckdb.DuckDBPyConnection: 连接。

    Note:
        ``read_only=True`` 时**按线程缓存并复用**。旧的
        ``get_readonly_connection`` / ``close_readonly_connection`` 成对调用
        很容易漏掉其中一个，漏掉就会一直占着文件锁。
        复用的连接**不需要调用方关闭** —— :func:`close_all` 统一收尾。
    """
    import duckdb

    path = database_path(db_path)
    if not read_only:
        return duckdb.connect(path, read_only=False)

    key = (path, threading.get_ident())
    with _cache_lock:
        con = _readonly_cache.get(key)
        if con is None:
            con = duckdb.connect(path, read_only=True)
            _readonly_cache[key] = con
        return con


def close_all() -> None:
    """关闭所有缓存的只读连接（测试/退出时调用）。"""
    with _cache_lock:
        for con in _readonly_cache.values():
            try:
                con.close()
            except Exception:  # pragma: no cover - 关闭失败不该影响退出
                logger.debug("关闭连接失败", exc_info=True)
        _readonly_cache.clear()


def table_columns(table: str, db_path: str | None = None) -> list:
    """列出表的列名。

    Args:
        table: 表名。
        db_path: 数据库路径。

    Returns:
        list[str]: 列名列表。

    Raises:
        ValueError: 表不存在。
    """
    con = connect(db_path, read_only=True)
    rows = con.execute(f"DESCRIBE {table}").fetchall()
    if not rows:
        raise ValueError(f"表不存在或为空：{table}")
    return [r[0] for r in rows]


def row_count(table: str, where: str = "", db_path: str | None = None) -> int:
    """数行数。

    Args:
        table: 表名。
        where: 可选 WHERE 子句（不含 ``WHERE`` 关键字）。
        db_path: 数据库路径。

    Returns:
        int: 行数。
    """
    con = connect(db_path, read_only=True)
    sql = f"SELECT COUNT(*) FROM {table}"
    if where:
        sql += f" WHERE {where}"
    return int(con.execute(sql).fetchone()[0])


__all__ = [
    "DEFAULT_DATA_DIR",
    "DEFAULT_DB_NAME",
    "close_all",
    "connect",
    "database_path",
    "row_count",
    "table_columns",
]
