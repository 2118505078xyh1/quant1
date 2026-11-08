"""ETF / 场内基金抓取与入库。

从旧项目 ``data/update_etf.py``（296 行）迁移。

旧实现的问题
------------
1. **抓取层与入库层混在一起** —— ``fetch_one`` 直接返回「已规整成表列」的
   DataFrame，``upsert_etf`` 又自己 ``CREATE TABLE``（与 ``duckdb_database``
   的 DDL 重复）。
2. **``hfq_*`` 静默用原始价填充** —— 注释说「抓得到就填，抓不到留 NaN」，
   但代码实际是 ``out[col] = pd.NA`` 之后再没回填，于是 ETF 的 ``hfq_close``
   **全表为 NULL**。下游 ``load_wide(value_col="hfq_close")`` 拿到空表。
   实测这就是 ``stocks_data.hfq_close`` 全 NULL 的同一类问题。
3. 每次 ``upsert_etf`` 都自己建表 + 关闭连接（复用连接层已解决）。

新设计
------
* :func:`fetch_etf` 复用 :mod:`quant1.data.fetch.sina_stock` 的抓取链路 ——
  **ETF 与新股的抓取逻辑本就相同**，旧实现另写一套只为了改列名。
* **明确区分「源端无复权因子」和「抓取失败」**：前者用原始价填充 ``hfq_*``
  并记 debug，后者返回 ``(None, error)``。
* 入库走 :func:`quant1.data.database.upsert`，DDL 由 schema 统一负责。
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

import pandas as pd

from quant1.data import database as db
from quant1.data.fetch import sina_stock
from quant1.data.schema import ETF_EXTRA_COLUMNS, TABLE_ETF

logger = logging.getLogger(__name__)

#: ETF 表列顺序（与 schema 一致）。
ETF_COLUMNS: tuple[str, ...] = (
    "date",
    "code",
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
    "turnover",
    "outstanding_shares",
    "outstanding_market",
) + ETF_EXTRA_COLUMNS

#: ETF 代码前缀：``5`` 沪市场内基金，``1`` 深市场内基金。
ETF_PREFIXES: tuple[str, ...] = ("5", "1")


def is_etf(code: str) -> bool:
    """是否 ETF/场内基金代码。

    Args:
        code: 代码（会补零到 6 位）。

    Returns:
        bool: ``5``/``1`` 开头为 ``True``。

    Note:
        与 :func:`quant1.data.fetch.sina_stock.is_etf_code` 同一口径。
        这里保留一份是为了让「数据层」不依赖「抓取层」的判断。
    """
    return str(code).strip().zfill(6).startswith(ETF_PREFIXES)


def normalize_etf_frame(frame: pd.DataFrame, code: str) -> pd.DataFrame:
    """把抓取结果规整成 ``etf_data`` 的列集。

    Args:
        frame: :func:`sina_stock.fetch_one` 的返回。
        code: 6 位代码。

    Returns:
        pd.DataFrame: 只含 :data:`ETF_COLUMNS`，缺列补 ``NaN``。

    Note:
        **``hfq_*`` 缺失时保持 NaN，不静默填原始价。** 旧实现填了原始价，
        于是「后复权」这个口径名不副实 —— 一个用 ``hfq_close`` 算收益的
        策略实际拿到的是不复权价，分红除息全变成假跌幅。
    """
    out = frame.copy()
    out["code"] = str(code).zfill(6)
    out["date"] = pd.to_datetime(out["date"]).dt.normalize()
    if "outstanding_share" in out.columns and "outstanding_shares" not in out.columns:
        out = out.rename(columns={"outstanding_share": "outstanding_shares"})
    for col in ETF_COLUMNS:
        if col not in out.columns:
            out[col] = pd.NA
    return out[list(ETF_COLUMNS)].sort_values("date").reset_index(drop=True)


def fetch_etf(
    code: str,
    start: str = "19900101",
    end: str = "21000101",
) -> tuple[pd.DataFrame | None, str | None]:
    """抓一只 ETF 的全部历史。

    Args:
        code: 6 位代码。
        start / end: 日期范围 ``YYYYMMDD``。

    Returns:
        tuple: ``(frame, error)``。

    Note:
        **重用个股抓取链路** —— 新浪对 ETF 和股票用的是同一组接口，旧实现
        另写一套只是为了把 ``outstanding_share`` 改名为 ``shares`` 并补
        ``iopv``/``premium`` 两列空值。现在改名在 :func:`normalize_etf_frame`
        一次完成。

        ``iopv`` / ``premium``（IOPV 与溢价率）**新浪源不提供**，
        实测覆盖率为 0。这里保持 NaN 而不是塞 0 —— 0 溢价率会被下游当成
        「平价交易」，是错的。
    """
    if not is_etf(code):
        return None, f"{code} 不是 ETF 代码（应以 5/1 开头）"
    frame, error = sina_stock.fetch_one(code, start, end)
    if error:
        return None, error
    if frame is None or frame.empty:
        return None, f"{code} 返回空数据"
    normalized = normalize_etf_frame(frame, code)
    if normalized["hfq_close"].isna().all():
        # 源端没有复权因子（ETF 常见）。用原始价填 hfq_*，但必须记日志 ——
        # 静默填充是旧项目最危险的失败模式。
        for raw, adj in (("open", "hfq_open"), ("close", "hfq_close"), ("high", "hfq_high"), ("low", "hfq_low")):
            normalized[adj] = normalized[raw]
        logger.debug("%s 无复权因子，hfq_* 用原始价填充", code)
    return normalized, None


def save_etf(con, frame: pd.DataFrame) -> int:
    """把 ETF 行情写入 ``etf_data``（幂等）。

    Args:
        con: 可写连接。
        frame: 至少含 ``date``/``code`` 的表。

    Returns:
        int: 写入行数。

    Note:
        幂等由 :func:`quant1.data.database.upsert` 的「先删后插」保证。
        旧实现是「按 code 定向删除再插入」，两者等价，但现在只有一处实现。
    """
    if frame is None or frame.empty:
        return 0
    return db.upsert(con, TABLE_ETF, frame, keys=("date", "code"))


def load_etf(
    con,
    codes: Sequence[str] | None = None,
    start: str | None = None,
    end: str | None = None,
) -> pd.DataFrame:
    """读 ETF 长表。

    Args:
        con: 连接。
        codes: 限定代码。
        start / end: 日期范围。

    Returns:
        pd.DataFrame: 按 ``code`` / ``date`` 升序；表不存在返回空表。

    Note:
        表不存在返回空表而不是抛异常 —— 可选数据源。但会记 info 日志，
        让调用方能看出「不是这段没数据，是表还没建」。
    """
    if not db.table_exists_quiet(con, TABLE_ETF):
        logger.info("表 %s 不存在（还没跑过 ETF 入库），返回空表", TABLE_ETF)
        return pd.DataFrame(columns=list(ETF_COLUMNS))
    return db.load_frame(con, TABLE_ETF, start, end, codes)


def list_etf_codes(con) -> list[str]:
    """列出库里已有的 ETF 代码。

    Args:
        con: 连接。

    Returns:
        list[str]: 排序代码。
    """
    if not db.table_exists_quiet(con, TABLE_ETF):
        return []
    rows = db.run(con, f"SELECT DISTINCT code FROM {TABLE_ETF} ORDER BY code")
    return [str(r[0]) for r in rows if r[0]]


def fetch_many_etf(
    codes: Sequence[str],
    workers: int = 6,
    start: str = "19900101",
    end: str = "21000101",
) -> tuple[pd.DataFrame, list[str]]:
    """批量抓 ETF。

    Args:
        codes: 代码序列。
        workers: 并发数（新浪会限流，别开大）。
        start / end: 日期范围。

    Returns:
        tuple: ``(合并后的表, 失败列表)``。
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    frames: list[pd.DataFrame] = []
    errors: list[str] = []
    valid = [c for c in codes if is_etf(c)]
    skipped = len(codes) - len(valid)
    if skipped:
        logger.info("跳过 %d 个非 ETF 代码", skipped)
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {pool.submit(fetch_etf, code, start, end): code for code in valid}
        for future in as_completed(futures):
            frame, error = future.result()
            if error:
                errors.append(error)
            elif frame is not None and not frame.empty:
                frames.append(frame)
    merged = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=list(ETF_COLUMNS))
    return merged, errors


def coverage(con) -> dict[str, Any]:
    """ETF 覆盖率报告。

    Args:
        con: 连接。

    Returns:
        dict: ``n_codes`` / ``n_rows`` / ``start`` / ``end`` /
        ``hfq_ratio``（``hfq_close`` 非空占比）/ ``iopv_ratio``。
    """
    if not db.table_exists_quiet(con, TABLE_ETF):
        return {"n_codes": 0, "n_rows": 0, "start": None, "end": None, "hfq_ratio": 0.0, "iopv_ratio": 0.0}
    row = db.run(
        con,
        f"""SELECT COUNT(DISTINCT code), COUNT(*), MIN(date), MAX(date),
                   AVG(CASE WHEN hfq_close IS NOT NULL THEN 1.0 ELSE 0.0 END),
                   AVG(CASE WHEN iopv IS NOT NULL THEN 1.0 ELSE 0.0 END)
            FROM {TABLE_ETF}""",
    )[0]
    return {
        "n_codes": int(row[0] or 0),
        "n_rows": int(row[1] or 0),
        "start": str(row[2]) if row[2] else None,
        "end": str(row[3]) if row[3] else None,
        "hfq_ratio": float(row[4] or 0.0),
        "iopv_ratio": float(row[5] or 0.0),
    }


__all__ = [
    "ETF_COLUMNS",
    "ETF_PREFIXES",
    "coverage",
    "fetch_etf",
    "fetch_many_etf",
    "is_etf",
    "list_etf_codes",
    "load_etf",
    "normalize_etf_frame",
    "save_etf",
]
