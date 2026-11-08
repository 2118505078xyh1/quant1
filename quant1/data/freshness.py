"""数据新鲜度：回答「数据有多新」。

从旧项目 ``data/freshness.py``（383 行）迁移。

与 :mod:`quant1.data.integrity` 的分工
--------------------------------------
* ``freshness`` 回答「数据**有多新**」—— 最新日期、落后几天、财务到哪一期、
  哪些股票掉队了；
* ``integrity`` 回答「数据**有多可信**」—— 幸存者偏差、面板密度、断层、
  涨跌停越界、未来函数。

两者都保留，因为使用场景不同：``freshness`` 是每天开盘前看一眼的
「运维面板」，``integrity`` 是研究开始前跑的「假设体检」。

旧实现的问题
------------
1. **6 个 dataclass 各自定义 ``_scalar`` / ``_table_exists`` 辅助函数** ——
   现在统一走 :mod:`quant1.data.database`。
2. **``_last_complete_date`` 与 ``get_code.latest_trade_date`` 逻辑重复** ——
   现在共用 :func:`quant1.data.codes.latest_complete_date`。
3. **``load_freshness`` 每次都新建连接** —— 复用连接层已解决。
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from typing import Any

import pandas as pd

from quant1.data import database as db
from quant1.data.codes import latest_complete_date
from quant1.data.schema import TABLE_ETF, TABLE_FINANCE, TABLE_STOCKS

logger = logging.getLogger(__name__)

#: 行情落后多少自然日算「不新鲜」。
MARKET_STALE_DAYS = 3
#: 财务落后多少天算「不新鲜」（财报按季度公布，容忍 120 天）。
FINANCE_STALE_DAYS = 120
#: 个股落后全库最新日多少自然日算「掉队」。
STOCK_STALE_DAYS = 30


@dataclass(frozen=True)
class MarketFreshness:
    """行情表新鲜度。

    Attributes:
        table: 表名。
        latest: 最新日期（``YYYY-MM-DD``）。
        lag_days: 距今天的自然日数。
        n_codes: 代码数。
        n_rows: 总行数。
        is_fresh: 是否在容忍范围内。
    """

    table: str
    latest: str | None = None
    lag_days: int | None = None
    n_codes: int = 0
    n_rows: int = 0
    is_fresh: bool = False

    def to_dict(self) -> dict[str, Any]:
        """转 dict。"""
        return asdict(self)


@dataclass(frozen=True)
class FinanceFreshness:
    """财务表新鲜度。

    Attributes:
        latest_report: 最新报告期（``YYYY-MM-DD``）。
        latest_publish: 最新公告日。
        lag_days: 最新报告期距今自然日数。
        n_codes: 报告期内的代码数。
        is_fresh: 是否在容忍范围内。
    """

    latest_report: str | None = None
    latest_publish: str | None = None
    lag_days: int | None = None
    n_codes: int = 0
    is_fresh: bool = False

    def to_dict(self) -> dict[str, Any]:
        """转 dict。"""
        return asdict(self)


@dataclass(frozen=True)
class StaleStock:
    """一只掉队的股票。

    Attributes:
        code: 6 位代码。
        last_date: 该股最后交易日。
        lag_days: 落后全库最新日的自然日数。
    """

    code: str
    last_date: str
    lag_days: int

    def to_dict(self) -> dict[str, Any]:
        """转 dict。"""
        return asdict(self)


@dataclass(frozen=True)
class FreshnessSnapshot:
    """整体新鲜度快照。

    Attributes:
        as_of: 生成时间。
        market: 行情新鲜度。
        etf: ETF 新鲜度（表不存在时 ``latest`` 为 ``None``）。
        finance: 财务新鲜度。
        stale_stocks: 掉队的个股。
    """

    as_of: str = ""
    market: MarketFreshness = field(default_factory=lambda: MarketFreshness(table=TABLE_STOCKS))
    etf: MarketFreshness = field(default_factory=lambda: MarketFreshness(table=TABLE_ETF))
    finance: FinanceFreshness = field(default_factory=FinanceFreshness)
    stale_stocks: list[StaleStock] = field(default_factory=list)

    @property
    def is_all_fresh(self) -> bool:
        """全部新鲜。"""
        return self.market.is_fresh and self.finance.is_fresh

    @property
    def text(self) -> str:
        """纯文本报告（终端友好）。"""
        lines = [f"数据新鲜度 {self.as_of}", ""]
        for label, item in (("A 股行情", self.market), ("ETF 行情", self.etf)):
            mark = "OK  " if item.is_fresh else "STALE"
            lines.append(f"[{mark}] {label}（{item.table}）")
            if item.latest is None:
                lines.append("       表不存在或为空")
            else:
                lines.append(f"       最新 {item.latest}，落后 {item.lag_days} 天，{item.n_codes} 只 / {item.n_rows:,} 行")
        mark = "OK  " if self.finance.is_fresh else "STALE"
        lines.append(f"[{mark}] 财务")
        lines.append(
            f"       最新报告期 {self.finance.latest_report}（公告 {self.finance.latest_publish}），"
            f"落后 {self.finance.lag_days} 天，{self.finance.n_codes} 只"
        )
        if self.stale_stocks:
            lines.append(f"[INFO] {len(self.stale_stocks)} 只股票落后超过 {STOCK_STALE_DAYS} 天")
            for item in self.stale_stocks[:10]:
                lines.append(f"       {item.code}: 最后 {item.last_date}，落后 {item.lag_days} 天")
            if len(self.stale_stocks) > 10:
                lines.append(f"       ...另有 {len(self.stale_stocks) - 10} 只")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        """转 dict。"""
        return {
            "as_of": self.as_of,
            "is_all_fresh": self.is_all_fresh,
            "market": self.market.to_dict(),
            "etf": self.etf.to_dict(),
            "finance": self.finance.to_dict(),
            "stale_stocks": [s.to_dict() for s in self.stale_stocks],
        }

    def to_frame(self) -> pd.DataFrame:
        """转成表（便于写 CSV）。"""
        rows = [
            {"part": "market", **self.market.to_dict()},
            {"part": "etf", **self.etf.to_dict()},
        ]
        return pd.DataFrame(rows)


def load_market_freshness(
    con,
    table: str = TABLE_STOCKS,
    today: str | None = None,
    max_lag_days: int = MARKET_STALE_DAYS,
) -> MarketFreshness:
    """读行情表新鲜度。

    Args:
        con: 连接。
        table: 表名。
        today: 基准日；``None`` 用今天。
        max_lag_days: 容忍的自然日滞后。

    Returns:
        MarketFreshness: 结果。

    Note:
        **``latest`` 用「完整交易日」而不是 ``MAX(date)``。** 增量入库是逐只
        股票写的，写完最后一只之前库里已有「当天」的行。实测库里最新 7 天
        都是残缺的（最少 325 行 vs 中位数 2118 行）—— 拿 ``MAX(date)``
        会显示「数据很新」，实际根本没法用。
    """
    if not db.table_exists_quiet(con, table):
        return MarketFreshness(table=table)
    n_rows = int(db.scalar(con, f"SELECT COUNT(*) FROM {table}") or 0)
    if n_rows == 0:
        return MarketFreshness(table=table)
    latest_str = latest_complete_date(con, table)
    n_codes = int(db.scalar(con, f"SELECT COUNT(DISTINCT code) FROM {table}") or 0)
    if latest_str is None:
        return MarketFreshness(table=table, n_codes=n_codes, n_rows=n_rows)
    latest = pd.Timestamp(latest_str)
    base = pd.Timestamp(today) if today else pd.Timestamp.today()
    lag = int((base.normalize() - latest.normalize()).days)
    return MarketFreshness(
        table=table,
        latest=str(latest.date()),
        lag_days=lag,
        n_codes=n_codes,
        n_rows=n_rows,
        is_fresh=lag <= max_lag_days,
    )


def load_finance_freshness(
    con,
    today: str | None = None,
    max_lag_days: int = FINANCE_STALE_DAYS,
) -> FinanceFreshness:
    """读财务表新鲜度。

    Args:
        con: 连接。
        today: 基准日。
        max_lag_days: 容忍的自然日滞后（财报按季公布，默认 120 天）。

    Returns:
        FinanceFreshness: 结果。
    """
    if not db.table_exists_quiet(con, TABLE_FINANCE):
        return FinanceFreshness()
    row = db.run(
        con,
        f"""SELECT MAX(report_date), MAX(publish_date), COUNT(DISTINCT report_code)
            FROM {TABLE_FINANCE}""",
    )
    if not row or row[0][0] is None:
        return FinanceFreshness()
    latest_report, latest_publish, n_codes = row[0]
    report_ts = pd.Timestamp(latest_report)
    base = pd.Timestamp(today) if today else pd.Timestamp.today()
    lag = int((base.normalize() - report_ts.normalize()).days)
    return FinanceFreshness(
        latest_report=str(report_ts.date()),
        latest_publish=str(pd.Timestamp(latest_publish).date()) if latest_publish else None,
        lag_days=lag,
        n_codes=int(n_codes or 0),
        is_fresh=lag <= max_lag_days,
    )


def load_stale_stocks(
    con,
    table: str = TABLE_STOCKS,
    limit: int | None = None,
    max_lag_days: int = STOCK_STALE_DAYS,
) -> list[StaleStock]:
    """找出落后全库最新日超过 ``max_lag_days`` 的个股。

    Args:
        con: 连接。
        table: 表名。
        limit: 最多返回多少条（按落后天数降序）。
        max_lag_days: 容忍的自然日滞后。

    Returns:
        list[StaleStock]: 掉队的股票。

    Note:
        **基准用「完整交易日」** —— 拿 ``MAX(date)`` 会让所有正常股票都被
        算成「落后」，因为最后一天只有几百只股票。
    """
    if not db.table_exists_quiet(con, table):
        return []
    latest_str = latest_complete_date(con, table)
    if latest_str is None:
        return []
    latest = pd.Timestamp(latest_str)
    # **不能用 HAVING 里带参数**：DuckDB 对 HAVING + 位置参数的组合会静默
    # 返回空结果集（实测 `HAVING date_diff('day', MAX(date), ?) > ?` 恒为空，
    # 不报错）。改成子查询 + 外层过滤，行为可预期。
    sql = f"""SELECT code, last_date FROM (
                  SELECT code, MAX(date) AS last_date FROM {table} GROUP BY code
              ) WHERE date_diff('day', last_date, ?) > ?
              ORDER BY last_date"""
    rows = db.run(con, sql, [latest, int(max_lag_days)])
    if limit is not None:
        rows = rows[: int(limit)]
    out = []
    for code, last_date in rows:
        last_ts = pd.Timestamp(last_date)
        out.append(
            StaleStock(
                code=str(code),
                last_date=str(last_ts.date()),
                lag_days=int((latest.normalize() - last_ts.normalize()).days),
            )
        )
    return out


def load_freshness(
    con,
    today: str | None = None,
    stale_limit: int | None = 50,
) -> FreshnessSnapshot:
    """读完整新鲜度快照。

    Args:
        con: 连接。
        today: 基准日。
        stale_limit: 掉队个股最多列多少条；``None`` 不限。

    Returns:
        FreshnessSnapshot: 快照。
    """
    return FreshnessSnapshot(
        as_of=pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
        market=load_market_freshness(con, TABLE_STOCKS, today),
        etf=load_market_freshness(con, TABLE_ETF, today),
        finance=load_finance_freshness(con, today),
        stale_stocks=load_stale_stocks(con, TABLE_STOCKS, limit=stale_limit),
    )


__all__ = [
    "FINANCE_STALE_DAYS",
    "MARKET_STALE_DAYS",
    "STOCK_STALE_DAYS",
    "FinanceFreshness",
    "FreshnessSnapshot",
    "MarketFreshness",
    "StaleStock",
    "load_finance_freshness",
    "load_freshness",
    "load_market_freshness",
    "load_stale_stocks",
]
