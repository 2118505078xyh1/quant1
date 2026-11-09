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
    "clear_delisted_cache",
    "codes_from_csv",
    "codes_from_db",
    "codes_from_index",
    "codes_on_date",
    "fetch_delisted_codes",
    "finance_codes",
    "latest_complete_date",
    "merge_code_pools",
    "missing_delisted_codes",
    "normalize_codes",
    "resolve_date",
]


#: 退市名单的进程内缓存（``{"key": 是否含 B 股, "value": 名单}``）。
#:
#: 退市名单**一天最多变一次**（交易所发公告），而拉一次要 **5 秒**
#: （两个 HTTP 请求）。一键更新每次全市场都要调 :func:`fetch_delisted_codes`
#: 判「是否已齐」，不缓存就是每次白花 5 秒。
_DELISTED_CACHE: dict[str, Any] = {}


def _to_date_text(value: Any) -> str | None:
    """把源端的日期字段统一成 ``YYYY-MM-DD`` 或 ``None``。

    Args:
        value: 源端原始值（可能是 ``Timestamp`` / 字符串 / ``NaN``）。

    Returns:
        str | None: 规范化日期文本。

    Note:
        **无法解析时返回 ``None`` 而不是原样字符串。** 原样返回会让缓存里
        混进 ``"NaT"`` / ``"--"`` 这类值，下游 ``sorted`` 或日期比较时才炸，
        而那时已经离根因很远了。
    """
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    try:
        return pd.Timestamp(value).strftime("%Y-%m-%d")
    except (TypeError, ValueError, OverflowError):
        return None


def fetch_delisted_codes(include_b_share: bool = False, use_cache: bool = True) -> list[DelistedInfo]:
    """拉取沪深两市退市股名单。

    Args:
        include_b_share: 是否保留 B 股（``900xxx`` / ``200xxx``）。
            默认 ``False`` —— B 股不在 A 股面板口径内。
        use_cache: 是否用进程内缓存，默认 ``True``。

    Returns:
        list[DelistedInfo]: 按代码排序；两个源都失败时返回**空列表**。

    Note:
        **`akshare` 惰性导入**（可选依赖）。缺依赖时返回空列表并记 warning，
        而不是抛异常 —— 调用方（数据面板）应该能继续显示其他信息。

        **只在成功拿到数据时缓存。** 源端挂了返回空列表，不该把「空」也
        缓存一天 —— 那会让当天的所有更新都误以为「没有退市股」。

        为什么要拉退市名单：退市股不在当日代码池里，但**历史上有行情**。
        策略回测到 2015 年却缺了当年退市的票，等于幸存者偏差。
    """
    key = bool(include_b_share)
    if use_cache and _DELISTED_CACHE.get("key") == key:
        return list(_DELISTED_CACHE["value"])
    result = _fetch_delisted_uncached(include_b_share)
    if use_cache and result:
        _DELISTED_CACHE.update({"key": key, "value": list(result)})
    return result


def clear_delisted_cache() -> None:
    """清空退市名单缓存（测试与手动刷新用）。"""
    _DELISTED_CACHE.clear()


def _fetch_delisted_uncached(include_b_share: bool) -> list[DelistedInfo]:
    """真正去拉名单的实现（不带缓存）。

    Args:
        include_b_share: 是否保留 B 股。

    Returns:
        list[DelistedInfo]: 按代码排序。

    Note:
        两个源端**列名不一致**（沪：``公司代码``/``公司简称``/``暂停上市日期``；
        深：``证券代码``/``证券简称``/``终止上市日期``），这里统一成
        :class:`DelistedInfo`。

        **单个市场失败不拖垮另一个** —— 沪市偶发超时不该让整个退市名单为空。
    """
    try:
        import akshare as ak
    except ImportError:  # pragma: no cover - 依赖缺失
        logger.warning("未安装 akshare，无法拉取退市名单。pip install akshare")
        return []

    sources = (
        ("sh", lambda: ak.stock_info_sh_delist(), {"code": "公司代码", "name": "公司简称", "delist": "暂停上市日期"}),
        ("sz", lambda: ak.stock_info_sz_delist(symbol="终止上市公司"), {"code": "证券代码", "name": "证券简称", "delist": "终止上市日期"}),
    )
    out: list[DelistedInfo] = []
    for market, fetch, cols in sources:
        try:
            frame = fetch()
        except Exception as exc:  # noqa: BLE001 - akshare 异常类型不稳定
            logger.warning("拉取 %s 退市名单失败：%s: %s", market, type(exc).__name__, exc)
            continue
        if frame is None or getattr(frame, "empty", True):
            continue
        if cols["code"] not in frame.columns:
            logger.warning("%s 退市名单缺列 %r（实际列 %r）", market, cols["code"], list(frame.columns)[:8])
            continue
        for row in frame.to_dict("records"):
            raw = row.get(cols["code"])
            if raw is None or pd.isna(raw):
                continue
            # 源端有时给 int(600001)，有时给 str；统一成 6 位字符串。
            text = str(raw).strip().split(".")[0]
            # 空串/纯符号先剔除再 zfill —— 否则 ``"".zfill(6)`` 得到
            # ``"000000"``，能通过「6 位数字」检查，变成一个假的退市股。
            if not text or not text.lstrip("-").isdigit():
                continue
            code = text.zfill(6)
            if len(code) != 6:
                continue
            if not include_b_share and code[0] not in A_SHARE_PREFIXES:
                continue
            out.append(
                DelistedInfo(
                    code=code,
                    name=str(row.get(cols["name"], "") or "").strip(),
                    delist_date=_to_date_text(row.get(cols["delist"])),
                    exchange=market,
                )
            )
    # 两个源理论上不重叠，但去重成本极低，且能防源端改版后重复。
    seen: dict[str, DelistedInfo] = {}
    for info in out:
        seen.setdefault(info.code, info)
    result = sorted(seen.values(), key=lambda x: x.code)
    logger.info("退市名单：%d 只（含 B 股=%s）", len(result), include_b_share)
    return result


def missing_delisted_codes(infos: list[DelistedInfo] | None = None, con: Any = None) -> list[str]:
    """找出退市名单里**还没入库**的代码。

    Args:
        infos: 退市名单；``None`` 时现拉。
        con: DuckDB 连接；``None`` 时取默认只读连接。

    Returns:
        list[str]: 缺失的代码（升序）。
    """
    if infos is None:
        infos = fetch_delisted_codes()
    if not infos:
        return []
    if con is None:
        con = db.connect(None, read_only=True)
    return DelistedPool(infos=list(infos)).codes_missing_from(con)
