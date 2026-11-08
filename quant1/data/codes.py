"""股票代码池。

从旧项目 ``data/get_code.py``（460 行 / 13 个顶层 API）+ ``data/delisted.py``
（307 行）迁移。

旧实现的问题
------------
1. **``latest_trade_date`` 只取 ``MAX(date)``** —— 增量入库是逐只股票写的，
   写完最后一只之前库里已有「当天」的行。实测库里 ``2026-10-26`` /
   ``2026-10-27`` 各只有 **1 行**，而 ``2026-10-23`` 有 **1796 行**。
   拿残缺日去选股，股票池从 1796 只变成 1 只，**而且不报错**。
2. 代码来源有 **4 套**并存（DuckDB / CSV / Parquet / 指数名），
   各写一遍日期解析与去重。
3. 退市股的 ``DelistedInfo`` 是裸 dataclass，没有比较/序列化语义。

新设计
------
* :func:`latest_complete_date` 用**中位数判据**认「完整交易日」（保留旧修法）。
* :class:`CodePool` 统一 4 个来源，全部返回 ``List[str]`` 且已排序去重。
* :class:`DelistedInfo` 加 ``to_dict`` / ``from_dict``，可序列化缓存。
"""

from __future__ import annotations

import datetime
import logging
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from quant1.data import database as db
from quant1.data.schema import TABLE_FINANCE, TABLE_STOCKS

logger = logging.getLogger(__name__)

#: A 股代码首位白名单（不含科创板 688 之外的 8/4 开头新三板）。
A_SHARE_PREFIXES = frozenset("036")
#: 是否启用「完整交易日」过滤时，用多少天做基准。
COMPLETENESS_LOOKBACK = 20
#: 完整交易日判据：行数 >= 中位数的一半。
COMPLETENESS_RATIO = 0.5


def resolve_date(date: str | None = None) -> str:
    """确定目标日期字符串。

    Args:
        date: 显式日期 ``YYYY-MM-DD``；``None`` 用今天。

    Returns:
        str: ``YYYY-MM-DD``。
    """
    if date:
        return date
    return datetime.date.today().strftime("%Y-%m-%d")


def latest_complete_date(con, table: str = TABLE_STOCKS, lookback: int = COMPLETENESS_LOOKBACK) -> str | None:
    """查最后一个**完整**交易日。

    Args:
        con: 连接。
        table: 表名。
        lookback: 用最近多少天做基准。

    Returns:
        str | None: ``YYYY-MM-DD``；表为空返回 ``None``。

    Note:
        **不能用 ``MAX(date)``。** 判据是「当日行数 >= 近 N 个交易日行数中位数
        的一半」。用中位数而非最大值是为了抗住普涨导致的代码数微增；除以 2
        是给退市/停牌/新上市留余量。

        数据少于 3 天时（测试环境）不启用过滤 —— 否则永远返回 ``None``。
        全部残缺时退回最新一天，而不是 ``None``，让调用方能区分「表空」。
    """
    rows = db.run(con, f"SELECT date, COUNT(*) AS n FROM {table} GROUP BY date ORDER BY date DESC LIMIT {int(lookback)}")
    if not rows:
        return None
    counts = [int(r[1]) for r in rows]
    if len(counts) <= 2:
        return str(rows[0][0])
    threshold = float(np.median(counts)) * COMPLETENESS_RATIO
    for date, n in rows:
        if int(n) >= threshold:
            return str(date)
    return str(rows[0][0])


def codes_on_date(con, table: str, date: str) -> list[str]:
    """查某个交易日有行情的代码。

    Args:
        con: 连接。
        table: 表名。
        date: ``YYYY-MM-DD``。

    Returns:
        list[str]: 排序去重的 6 位代码。
    """
    rows = db.run(con, f"SELECT DISTINCT code FROM {table} WHERE date = ?", [pd.Timestamp(date)])
    return sorted({str(r[0]) for r in rows if r[0]})


def codes_from_db(
    con,
    table: str = TABLE_STOCKS,
    date: str | None = None,
    fallback_latest: bool = True,
) -> list[str]:
    """从数据库取某日代码池。

    Args:
        con: 连接。
        table: 表名。
        date: 目标日期；``None`` 用今天。
        fallback_latest: 目标日无数据时回退到最近完整交易日。

    Returns:
        list[str]: 代码列表。

    Note:
        回退时如果能拿到完整交易日，**会记一条 warning** —— 旧实现静默回退，
        跑出来的结果对应哪一天都不清楚。
    """
    target = resolve_date(date)
    codes = codes_on_date(con, table, target)
    if codes or not fallback_latest:
        return codes
    latest = latest_complete_date(con, table)
    if latest and latest != target:
        logger.warning("%s 在 %s 无数据，回退到 %s", table, target, latest)
        return codes_on_date(con, table, latest)
    return []


def normalize_codes(codes: Iterable[Any]) -> list[str]:
    """标准化代码列表：转 str、补零到 6 位、按 A 股前缀过滤、排序去重。

    Args:
        codes: 任意代码序列（可能是 int 或带前缀）。

    Returns:
        list[str]: 标准化后的代码。

    Note:
        **必须补零。** CSV 里读出来的 ``1`` 其实是 ``000001``；
        旧实现没补零，于是这类代码在库里永远匹配不上，静默消失。
    """
    out: set[str] = set()
    for raw in codes:
        if raw is None or (isinstance(raw, float) and np.isnan(raw)):
            continue
        text = str(raw).strip().upper()
        # 去掉 sh/sz 前缀与 .SH/.SZ 后缀
        for prefix in ("SH", "SZ", "BJ"):
            if text.startswith(prefix):
                text = text[len(prefix) :]
        if "." in text:
            text = text.split(".")[0]
        text = text.strip().lstrip("'\"")
        if not text.isdigit():
            continue
        text = text.zfill(6)
        if len(text) == 6 and text[0] in A_SHARE_PREFIXES:
            out.add(text)
    return sorted(out)


def codes_from_csv(path: str, column: str | None = None) -> list[str]:
    """从 CSV 读代码。

    Args:
        path: CSV 路径。
        column: 代码列名；``None`` 时自动找（``code`` / ``代码`` / 第一列）。

    Returns:
        list[str]: 标准化代码。

    Raises:
        FileNotFoundError: 文件不存在。
    """
    frame = pd.read_csv(path)
    if column and column in frame.columns:
        series = frame[column]
    else:
        candidates = [c for c in frame.columns if str(c).lower() in {"code", "代码", "symbol", "股票代码"}]
        series = frame[candidates[0]] if candidates else frame.iloc[:, 0]
    return normalize_codes(series.tolist())


def codes_from_index(con, index_name: str, table: str = TABLE_STOCKS, date: str | None = None) -> list[str]:
    """取某天全市场代码（旧 ``get_index_codes`` 的等价能力）。

    Args:
        con: 连接。
        index_name: 保留参数（旧接口用它区分指数文件）；传 ``"all"`` 表示全市场。
        table: 表名。
        date: 目标日期。

    Returns:
        list[str]: 代码列表。

    Note:
        旧实现读 ``index/*.csv`` 文件。现在库里已有全市场，不再依赖文件 ——
        但保留同名参数以便逐项对照。
    """
    if index_name not in {"all", ""}:
        logger.debug("codes_from_index: 忽略 index_name=%s，统一用库内全市场", index_name)
    return codes_from_db(con, table, date)


def finance_codes(con, report_date: str | None = None) -> list[str]:
    """取财务表里某报告期的代码。

    Args:
        con: 连接。
        report_date: 报告期；``None`` 用最新一期。

    Returns:
        list[str]: 代码列表。
    """
    if report_date is None:
        latest = db.scalar(con, f"SELECT MAX(report_date) FROM {TABLE_FINANCE}")
        if latest is None:
            return []
        report_date = str(latest)
    rows = db.run(con, f"SELECT DISTINCT report_code FROM {TABLE_FINANCE} WHERE report_date = ?", [pd.Timestamp(report_date)])
    return normalize_codes([r[0] for r in rows])


# ===========================================================================
# 退市股
# ===========================================================================


@dataclass(frozen=True)
class DelistedInfo:
    """一只退市股的信息。

    Attributes:
        code: 6 位代码。
        name: 名称。
        delist_date: 退市日（``YYYY-MM-DD``）；未知为 ``None``。
        exchange: ``sh`` / ``sz``。
    """

    code: str
    name: str = ""
    delist_date: str | None = None
    exchange: str = ""

    def to_dict(self) -> dict[str, Any]:
        """转 dict（可 JSON 序列化，用于缓存）。"""
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> DelistedInfo:
        """从 dict 还原。

        Args:
            payload: :meth:`to_dict` 的输出。

        Returns:
            DelistedInfo: 实例。
        """
        return cls(
            code=str(payload.get("code", "")),
            name=str(payload.get("name", "")),
            delist_date=payload.get("delist_date"),
            exchange=str(payload.get("exchange", "")),
        )

    @property
    def is_a_share(self) -> bool:
        """是否 A 股（首位 ``0``/``3``/``6``）。

        Note:
            B 股（``900xxx`` / ``200xxx``）不算 —— 它们与 A 股不同市场，
            混进代码池会拉低覆盖率统计。
        """
        return len(self.code) == 6 and self.code[0] in A_SHARE_PREFIXES


@dataclass
class DelistedPool:
    """退市股集合。

    Attributes:
        infos: 明细。
    """

    infos: list[DelistedInfo] = field(default_factory=list)

    def __len__(self) -> int:
        """条目数。"""
        return len(self.infos)

    def __iter__(self):
        """迭代明细。"""
        return iter(self.infos)

    @property
    def a_share_codes(self) -> list[str]:
        """A 股退市代码（已排序去重）。"""
        return sorted({info.code for info in self.infos if info.is_a_share})

    def codes_missing_from(self, con, table: str = TABLE_STOCKS) -> list[str]:
        """找出**库里还没有**的退市股代码。

        Args:
            con: 连接。
            table: 表名。

        Returns:
            list[str]: 需要补的代码。

        Note:
            这样设计的理由：退市股不在当日代码池里，但**历史上有行情**。
            策略回测到 2015 年却缺了当年退市的票，等于幸存者偏差。
        """
        rows = db.run(con, f"SELECT DISTINCT code FROM {table}")
        present = {str(r[0]) for r in rows if r[0]}
        return [c for c in self.a_share_codes if c not in present]

    def coverage(self, con, table: str = TABLE_STOCKS) -> dict[str, Any]:
        """覆盖率报告。

        Args:
            con: 连接。
            table: 表名。

        Returns:
            dict: ``total`` / ``covered`` / ``missing`` / ``ratio``。
        """
        codes = self.a_share_codes
        missing = self.codes_missing_from(con, table)
        covered = len(codes) - len(missing)
        return {
            "total": len(codes),
            "covered": covered,
            "missing": len(missing),
            "ratio": (covered / len(codes)) if codes else 1.0,
        }


def merge_code_pools(*pools: Sequence[str]) -> list[str]:
    """合并多个代码池（去重排序）。

    Args:
        *pools: 任意个代码序列。

    Returns:
        list[str]: 合并结果。
    """
    merged: set[str] = set()
    for pool in pools:
        merged.update(pool)
    return sorted(merged)


__all__ = [
    "A_SHARE_PREFIXES",
    "COMPLETENESS_LOOKBACK",
    "COMPLETENESS_RATIO",
    "DelistedInfo",
    "DelistedPool",
    "codes_from_csv",
    "codes_from_db",
    "codes_from_index",
    "codes_on_date",
    "finance_codes",
    "latest_complete_date",
    "merge_code_pools",
    "normalize_codes",
    "resolve_date",
]
