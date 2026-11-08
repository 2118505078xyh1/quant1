"""市场时钟：交易日历 + 更新闸门。

从旧项目 ``data/market_clock.py`` 迁移并重构。

旧实现的三个问题（本次重构修复）
--------------------------------
1. **模块级可变全局**（``_CALENDAR_DATES`` / ``_CALENDAR_AT`` / ``_CALENDAR_LOCK``）
   让测试之间互相污染 —— 一次测试加载了日历，另一次测试就从缓存里读到。
2. ``load_trade_dates`` 的 ``refresh`` 参数与全局缓存耦合，语义不清：
   「刷新」到底是清内存还是清磁盘？
3. 闸门逻辑（``quote_update_window``）与日历获取纠缠在一个函数族里，
   没法单独测闸门。

新设计：``TradeCalendar`` 是**实例**，缓存挂在实例上；闸门是纯函数，
只接收日历与当前时间。
"""

from __future__ import annotations

import json
import logging
import threading
import time as _time
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

#: 北京时间（不依赖运行机器的系统时区 —— 服务器常是 UTC）。
BEIJING_TZ = timezone(timedelta(hours=8), name="Asia/Shanghai")
#: A 股收盘时间。
MARKET_CLOSE = time(15, 0)
#: 收盘后给数据源留的落库缓冲，之后才认为当日行情可用。
DAILY_READY_TIME = time(15, 10)
#: 交易日历数据源（新浪）。
TRADE_CALENDAR_URL = "https://finance.sina.com.cn/realstock/company/klc_td_sh.txt"
#: 请求超时 ``(连接, 读取)`` 秒。
TRADE_CALENDAR_TIMEOUT = (10.0, 30.0)
#: 日历内存缓存有效期（秒）。一个自然年内交易日基本不变，10 分钟足够
#: 避免单次更新流程里的重复请求（实测每次 HTTP 0.6~0.8s）。
CALENDAR_TTL_SECONDS = 600.0


def beijing_now() -> datetime:
    """当前北京时间。

    Returns:
        datetime: 带 ``Asia/Shanghai`` 时区。
    """
    return datetime.now(BEIJING_TZ)


@dataclass(frozen=True)
class UpdateWindow:
    """一次「能否更新行情」的判定结果。

    Args:
        allowed: 是否允许更新当天行情。
        reason: 人可读的原因（无论允许与否都给）。
        now: 判定时的北京时间。
        is_trade_date: 今天是否交易日。
        calendar_source: 日历来源，``"sina"`` / ``"cache"`` / ``"weekday_fallback"``。

    Note:
        ``calendar_source`` 是新增字段。旧实现只在日志里说「退化为周一至周五」，
        但**调用方拿不到这个信息** —— 于是退化的结果会被当成真实交易日历使用。
        春节/国庆会被当成交易日，闸门放行、抓到不完整的当天 K 线。
    """

    allowed: bool
    reason: str
    now: datetime
    is_trade_date: bool
    calendar_source: str = "unknown"


class TradeCalendar:
    """交易日历（带内存与磁盘两级缓存）。

    Args:
        cache_path: 磁盘缓存路径；``None`` 表示只用内存缓存。
        ttl_seconds: 内存缓存有效期。

    Note:
        **实例化而不是模块级全局** —— 测试可以各自建独立日历，互不干扰。
        旧实现的全局变量导致测试之间互相污染（一次测试加载后，另一次从
        缓存读到，于是「网络失败时如何退化」这条路径永远测不到）。
    """

    def __init__(self, cache_path: Path | None = None, ttl_seconds: float = CALENDAR_TTL_SECONDS) -> None:
        """保存缓存配置。"""
        self.cache_path = Path(cache_path) if cache_path else None
        self.ttl_seconds = float(ttl_seconds)
        self._dates: set[date] | None = None
        self._at: float = 0.0
        self._source: str = "unknown"
        self._lock = threading.Lock()
        self._warned_fallback = False

    # -- 缓存 --------------------------------------------------------------

    @property
    def source(self) -> str:
        """最近一次加载的日历来源。"""
        return self._source

    def clear(self) -> None:
        """清空内存缓存（**不删磁盘**）。"""
        with self._lock:
            self._dates = None
            self._at = 0.0
            self._source = "unknown"

    def _fresh(self) -> bool:
        """内存缓存是否仍有效。"""
        return self._dates is not None and (_time.monotonic() - self._at) < self.ttl_seconds

    def _load_disk(self) -> set[date] | None:
        """读磁盘缓存。"""
        if not self.cache_path or not self.cache_path.exists():
            return None
        try:
            payload = json.loads(self.cache_path.read_text(encoding="utf-8"))
            raw = payload.get("dates") or []
            dates = {date.fromisoformat(str(d)) for d in raw}
            return dates or None
        except (OSError, ValueError, TypeError) as exc:
            logger.warning("读取交易日历磁盘缓存失败（%s），将重新联网", exc)
            return None

    def _save_disk(self, dates: set[date]) -> None:
        """写磁盘缓存（失败不影响主流程）。"""
        if not self.cache_path:
            return
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(
                json.dumps({"updated": beijing_now().isoformat(timespec="seconds"), "dates": sorted(d.isoformat() for d in dates)}),
                encoding="utf-8",
            )
        except OSError as exc:
            logger.warning("写入交易日历磁盘缓存失败（%s）", exc)

    def _fetch(self) -> set[date] | None:
        """从新浪拉交易日历。"""
        from quant1.data.http import http_get

        try:
            resp = http_get(TRADE_CALENDAR_URL, timeout=TRADE_CALENDAR_TIMEOUT)
        except Exception as exc:  # noqa: BLE001 - 网络问题种类多，统一退化
            logger.warning("拉取交易日历失败（%s: %s）", type(exc).__name__, exc)
            return None
        text = getattr(resp, "text", "") or ""
        # 新浪格式: 每行一段 js，含形如 (2024,01,02,...) 的元组
        dates: set[date] = set()
        for chunk in text.replace("\n", "|").split("|"):
            idx = chunk.find("(")
            if idx < 0:
                continue
            body = chunk[idx + 1 : chunk.find(")", idx)]
            parts = [p.strip() for p in body.split(",")]
            if len(parts) < 3:
                continue
            try:
                y, m, d = int(parts[0]), int(parts[1]), int(parts[2])
                dates.add(date(y, m, d))
            except ValueError:
                continue
        if not dates:
            logger.warning("交易日历解析出 0 个日期（数据格式可能变了）")
            return None
        return dates

    def dates(self, refresh: bool = False) -> set[date] | None:
        """取交易日集合。

        Args:
            refresh: 是否强制跳过内存缓存。

        Returns:
            set[date] | None: 交易日集合；``None`` 表示拿不到（调用方须退化）。

        Note:
            优先级：内存缓存 → 磁盘缓存 → 联网 → ``None``。
            磁盘缓存放在联网**之前**：网络不可用时它比「周一至周五」准得多。
        """
        with self._lock:
            if not refresh and self._fresh():
                return self._dates
            dates = self._load_disk()
            source = "cache"
            if dates is None:
                dates = self._fetch()
                source = "sina"
                if dates is not None:
                    self._save_disk(dates)
            if dates is None:
                # **不缓存失败结果** —— 下一次调用应重试网络。
                self._source = "unavailable"
                return None
            self._dates = dates
            self._at = _time.monotonic()
            self._source = source
            return dates

    def is_trade_date(self, day: date) -> bool | None:
        """某日是否交易日。

        Args:
            day: 日期。

        Returns:
            bool | None: ``None`` 表示日历不可用。
        """
        dates = self.dates()
        if dates is None:
            return None
        return day in dates


def quote_update_window(
    now: datetime | None = None,
    calendar: TradeCalendar | None = None,
    ready_time: time = DAILY_READY_TIME,
) -> UpdateWindow:
    """判定当前是否允许更新「当天」的行情。

    Args:
        now: 判定时刻；``None`` 用当前北京时间。
        calendar: 交易日历；``None`` 表示不用日历（只按周末判断）。
        ready_time: 收盘后多久认为当日行情可抓。

    Returns:
        UpdateWindow: 判定结果。

    Note:
        **纯函数**（除了读日历缓存），不修改任何状态 —— 旧实现里这个逻辑
        与日历获取纠缠，没法单独测。现在可以传任意 ``now`` 做单元测试。

        规则：
          * 周末 → 允许（休市，没有当天行情要等）
          * 非交易日 → 允许
          * 交易日：
            * 未到 ``ready_time`` → **禁止**（当天 K 线还没落库）
            * 已过 → 允许
          * 日历不可用 → **按「周一至周五」退化并明确标注**，
            调用方能从 ``calendar_source`` 看出这是退化结果
    """
    moment = now or beijing_now()
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=BEIJING_TZ)
    else:
        moment = moment.astimezone(BEIJING_TZ)

    cal = calendar or TradeCalendar()
    today = moment.date()
    known = cal.is_trade_date(today)

    if known is None:
        # 日历拿不到 —— 退化成周一至周五，并**在返回值里标明**
        is_trade = today.weekday() < 5
        source = "weekday_fallback"
        if is_trade and moment.time() < ready_time:
            return UpdateWindow(
                allowed=False,
                reason=f"日历不可用（退化为工作日判断）：今天可能是交易日，{ready_time.strftime('%H:%M')} 前不更新当天行情",
                now=moment,
                is_trade_date=True,
                calendar_source=source,
            )
        return UpdateWindow(
            allowed=True,
            reason="日历不可用（退化为工作日判断），允许更新",
            now=moment,
            is_trade_date=is_trade,
            calendar_source=source,
        )

    if not known:
        return UpdateWindow(
            allowed=True,
            reason="今天不是交易日，允许更新（只会拉到已有历史）",
            now=moment,
            is_trade_date=False,
            calendar_source=cal.source,
        )

    if moment.time() < ready_time:
        return UpdateWindow(
            allowed=False,
            reason=f"今天是交易日，但 {moment.strftime('%H:%M')} 早于 {ready_time.strftime('%H:%M')}（收盘 {MARKET_CLOSE.strftime('%H:%M')} 后需留落库缓冲）",
            now=moment,
            is_trade_date=True,
            calendar_source=cal.source,
        )

    return UpdateWindow(
        allowed=True,
        reason=f"今天是交易日且已过 {ready_time.strftime('%H:%M')}，允许更新",
        now=moment,
        is_trade_date=True,
        calendar_source=cal.source,
    )


__all__ = [
    "BEIJING_TZ",
    "CALENDAR_TTL_SECONDS",
    "DAILY_READY_TIME",
    "MARKET_CLOSE",
    "TRADE_CALENDAR_TIMEOUT",
    "TRADE_CALENDAR_URL",
    "TradeCalendar",
    "UpdateWindow",
    "beijing_now",
    "quote_update_window",
]
