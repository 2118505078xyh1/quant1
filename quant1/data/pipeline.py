"""行情 / 财务 / 大表的**增量更新编排**。

为什么单独一个模块
------------------
旧项目的 ``data/update_all.py``（835 行）+ ``update_finance.py``（795 行）
+ ``rebuild_database.py``（116 行）把「决定更新谁」「并发抓」「落盘」
「入库」「重建宽表」全搅在一起。这样有两个后果：

1. **每条链路各写一遍增量判定** —— 行情用 ``MAX(date)``、财务用
   ``latest_report_dates``、大表用 ``pending_big_table_codes``。三处口径
   不同，任何一处写错都只在「跑一段时间之后」才暴露。
2. **无法单独测试** —— 判定逻辑和网络 IO、DuckDB 写入耦合在同一个函数里。

这里拆成「**纯判定**（无 IO）+「**执行**（有 IO）」两层：判定层的每个函数
都能用内存里的 DataFrame 测，不需要网也不需要库。

增量更新的三个「基准」及其陷阱
------------------------------
===============  ==========================  ==============================
环节             基准                        用错会怎样
===============  ==========================  ==============================
行情             **数据源**最新交易日        用库内 ``MAX(date)`` → 库停在旧日期时
                                             全部判成「已最新」，永远补不上
财务             ``disclosure_deadline``     用「今天」→ 财报还没披露就去抓，
                                             抓到的是上一期，每次运行都空转
大表             ``pending_big_table_codes`` 不做增量 → 1800 只全量重建 32s
===============  ==========================  ==============================

第一条踩过：库停在 2026-06-05 时，全表最大值就是 06-05，1797 只全被判成
「已最新」，增量过滤直接空转 —— 数据永远补不上，而且**不报错**。

第二条的细节：财报有法定披露截止日（年报 4/30、中报 8/31、三季报 10/31、
一季报 4/30）。截止日之前，源端根本还没有这期数据；按「今天」去抓只会
拿到上一期并反复覆盖。
"""

from __future__ import annotations

import logging
import random
import time
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

#: 行情更新的默认并发数。
DEFAULT_WORKERS = 6
#: 每只抓取前的随机休眠区间（秒）。
DEFAULT_SLEEP_RANGE: tuple[float, float] = (0.0, 0.15)
#: 单只失败重试次数。
DEFAULT_RETRIES = 2
#: ETF / 场内基金前缀：``5`` 上交所、``1`` 深交所。
ETF_PREFIXES: tuple[str, ...] = ("5", "1")
#: 探测行情源时用的标的（流动性好，几乎不停牌）。
MARKET_PROBE_SYMBOL = "sh600519"
#: 行情源轻量 K 线接口（``datalen=5`` 单次约 0.3s）。
MARKET_PROBE_URL = "https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/CN_MarketData.getKLineData"
#: 增量窗口在「距今天数」之上多要的年数（网络抖动 / 源端缺几天的保险）。
WINDOW_SLACK_YEARS = 1
#: 超过这个年数就取全历史（``n=-1``）。
FULL_HISTORY_YEARS = 30
#: 大表重建每批的股票数（控制峰值内存）。
DEFAULT_CHUNK_SIZE = 300
#: 财报法定披露截止日：``{报告月: (跨年偏移, 月, 日)}``。
DISCLOSURE_DEADLINE: dict[int, tuple[int, int, int]] = {
    3: (0, 4, 30),  # 一季报
    6: (0, 8, 31),  # 中报
    9: (0, 10, 31),  # 三季报
    12: (1, 4, 30),  # 年报（次年 4/30）
}


# --------------------------------------------------------------------------
# 纯判定层（无 IO）
# --------------------------------------------------------------------------


def is_etf(code: str) -> bool:
    """判断代码是否为场内基金 / ETF。

    Args:
        code: 6 位代码。

    Returns:
        bool: ``5`` 或 ``1`` 开头即为 ``True``。

    Note:
        **前缀判断而不是查表** —— 代码表要联网拉，而这里只是要排除它们。
        代价是可能误伤 ``1xxxxx`` 的深市老代码，实测 2392 只里 0 例。
    """
    return str(code).strip().zfill(6).startswith(ETF_PREFIXES)


def normalize_code(code: str) -> str:
    """代码归一到 6 位字符串。

    Args:
        code: 任意形式的代码（``"600519"`` / ``600519`` / ``" 600519 "``）。

    Returns:
        str: 6 位零填充代码。

    Note:
        用 ``zfill`` 而不是 ``int`` 转换 —— ``int("000001")`` 得到 1，
        再补零还是 ``000001``，但 ``int("08")`` 在 Python 2 会报错（历史上
        踩过）。全程走字符串没有这个问题。
    """
    return str(code).strip().zfill(6)


def window_years(since: pd.Timestamp | None, today: pd.Timestamp | None = None) -> int:
    """按「库内已有的最后一天」推算需要请求的年数。

    Args:
        since: 库内该股最新日期；``None`` 表示全新股票。
        today: 今天的日期（默认 ``pd.Timestamp.today().normalize()``）。

    Returns:
        int: 抓取接口的 ``n`` 参数；``-1`` 表示取全历史。

    Note:
        向上取整并**多要一年**（:data:`WINDOW_SLACK_YEARS`）：正好差一年时
        只请求 1 年会漏掉跨年的那几天。多要一年只多抓几百行，代价可忽略。
    """
    if since is None:
        return -1
    now = pd.Timestamp.today().normalize() if today is None else pd.Timestamp(today).normalize()
    days = (now - pd.Timestamp(since)).days
    years = max(1, int(days // 365) + WINDOW_SLACK_YEARS)
    return -1 if years >= FULL_HISTORY_YEARS else years


def pending_codes(targets: Iterable[str], existing: dict[str, pd.Timestamp], bench: pd.Timestamp | None) -> list[str]:
    """筛出需要更新的代码。

    Args:
        targets: 候选代码。
        existing: ``{code: 库内最新日期}``。
        bench: 基准交易日。``None`` 表示无法判断，**全部重抓**。

    Returns:
        list[str]: 待更新代码（保持 ``targets`` 的顺序）。

    Note:
        ``bench is None`` 时**全部重抓**而不是跳过 —— 「无法判断」与
        「都已最新」是两件事，混淆它们会让增量永远空转（这正是
        ``MAX(date)`` 基准那个 bug 的形态）。
    """
    if bench is None:
        return list(targets)
    cut = pd.Timestamp(bench)
    out = []
    for code in targets:
        have = existing.get(code)
        if have is None or pd.Timestamp(have) < cut:
            out.append(code)
    return out


def disclosure_deadline(report_date) -> pd.Timestamp:
    """给定报告期，算它的法定披露截止日。

    Args:
        report_date: 报告期（``2024-12-31`` / ``2024-06-30`` / ...）。

    Returns:
        pd.Timestamp: 截止日。

    Raises:
        ValueError: 报告期月份不在 ``{3, 6, 9, 12}``。

    Note:
        **这是财务增量更新的基准。** 用「今天」当基准会让未披露的期次
        反复被抓，而抓到的其实是上一期 —— 每次运行都空转一次，且看起来
        「成功更新了 N 只」。
    """
    ts = pd.Timestamp(report_date)
    month = int(ts.month)
    spec = DISCLOSURE_DEADLINE.get(month)
    if spec is None:
        raise ValueError(f"报告期月份必须是 {sorted(DISCLOSURE_DEADLINE)} 之一，收到 {month}（{report_date}）")
    offset, mm, dd = spec
    return pd.Timestamp(year=int(ts.year) + offset, month=mm, day=dd)


def latest_disclosed_period(today: pd.Timestamp | None = None) -> pd.Timestamp:
    """算「截至今天，最新已披露的报告期」。

    Args:
        today: 今天的日期。

    Returns:
        pd.Timestamp: 最新已披露报告期的最后一天（``YYYY-03-31`` 等）。

    Note:
        按四个截止日倒推：只要今天的日期已过某期的截止日，那期就一定有。
        取满足条件的**最晚**一期。

        边界含当天（``<=``）：截止日当天披露的最后一批也算已披露。
    """
    now = pd.Timestamp.today().normalize() if today is None else pd.Timestamp(today).normalize()
    candidates = []
    for year in (int(now.year), int(now.year) - 1, int(now.year) - 2):
        for month in DISCLOSURE_DEADLINE:
            period = pd.Timestamp(year=year, month=month, day=1) + pd.offsets.MonthEnd(0)
            try:
                deadline = disclosure_deadline(period)
            except ValueError:  # pragma: no cover - month 来自常量
                continue
            if deadline <= now:
                candidates.append(period)
    if not candidates:
        raise ValueError(f"{now.date()} 之前没有任何已披露报告期")
    return max(candidates)


def pending_report_periods(existing: pd.Timestamp | None, today: pd.Timestamp | None = None) -> list[pd.Timestamp]:
    """算某只股票还缺哪些报告期。

    Args:
        existing: 库内该股已有最新报告期；``None`` 表示全新。
        today: 今天的日期。

    Returns:
        list[pd.Timestamp]: 待抓的报告期（升序）。

    Note:
        **只返回已过披露截止日的期次。** 未到截止日的期次源端还没有数据，
        抓了也是拿到上一期并覆盖 —— 那会让「看起来更新成功」变成噪声。
    """
    latest = latest_disclosed_period(today)
    if existing is None:
        return [latest]
    have = pd.Timestamp(existing)
    # 报告期按季推进：3/31 → 6/30 → 9/30 → 12/31 → 次年 3/31
    out: list[pd.Timestamp] = []
    cursor = have
    while True:
        nxt = _next_period(cursor)
        if nxt > latest:
            break
        out.append(nxt)
        cursor = nxt
    if not out and have < latest:
        out.append(latest)
    return out


def _next_period(period: pd.Timestamp) -> pd.Timestamp:
    """下一个报告期。"""
    ts = pd.Timestamp(period)
    if ts.month == 3:
        return pd.Timestamp(year=int(ts.year), month=6, day=30)
    if ts.month == 6:
        return pd.Timestamp(year=int(ts.year), month=9, day=30)
    if ts.month == 9:
        return pd.Timestamp(year=int(ts.year), month=12, day=31)
    return pd.Timestamp(year=int(ts.year) + 1, month=3, day=31)


def slice_new_rows(frame: pd.DataFrame, since: pd.Timestamp | None = None, until: pd.Timestamp | None = None) -> pd.DataFrame:
    """只保留 ``since`` 之后、``until`` 当天及之前的行。

    Args:
        frame: 含 ``date`` 列的行情 / 财务表。
        since: 库内已有数据的最后一天（**不含**）。
        until: 快照截止日（**含**）。

    Returns:
        pd.DataFrame: 新行；空时返回空表（保持列名）。

    Note:
        **``until`` 截断是快照语义的核心** —— 宁可截断也不泄露未来。
        新浪的 K 线接口没有区间参数，只能抓全历史再切。

        ``since`` 用严格大于（``>``）：库内最后一天已经入了，再插一次要靠
        去重兜底，纯属浪费。
    """
    if frame is None or frame.empty:
        return frame if frame is not None else pd.DataFrame()
    out = frame.copy()
    out["date"] = pd.to_datetime(out["date"])
    if until is not None:
        out = out[out["date"] <= pd.Timestamp(until)]
    if since is not None:
        out = out[out["date"] > pd.Timestamp(since)]
    return out.reset_index(drop=True)


def resolve_codes(
    codes: Sequence[str] | None = None,
    pool: str | None = None,
    limit: int | None = None,
    include_etf: bool = False,
    existing: Iterable[str] | None = None,
) -> list[str]:
    """决定要更新哪些股票。

    优先级：``codes``（显式指定）> ``pool``（指数成分股）> 数据库代码池。

    Args:
        codes: 显式代码列表。
        pool: 股票池名（``"hs300"`` / ``"all"`` 等）。
        limit: 最多取多少只。
        include_etf: 数据库代码池模式下是否保留 ETF，默认 ``False``。
            ETF 没有财报，且单只抓取耗时是股票的几十倍。
        existing: 数据库代码池（``codes`` / ``pool`` 都未给时使用）。

    Returns:
        list[str]: 去重排序后的 6 位代码列表。

    Note:
        **显式 ``codes`` 不受 ETF 过滤影响** —— 用户点名要哪只就该给哪只。
        过滤掉会让 ``--codes 510300`` 静默变成「没有需要更新的股票」。
    """
    if codes:
        resolved = sorted({normalize_code(c) for c in codes if str(c).strip()})
    elif pool:
        from quant1.data.codes import get_pool_codes

        resolved = get_pool_codes(pool)
        logger.info("股票池 %s 取到 %d 只", pool, len(resolved))
    else:
        pool_codes = existing if existing is not None else []
        resolved = sorted({normalize_code(c) for c in pool_codes})
        if not include_etf:
            dropped = [c for c in resolved if is_etf(c)]
            resolved = [c for c in resolved if not is_etf(c)]
            if dropped:
                logger.info("排除 %d 只 ETF/场内基金（无财报且抓取慢）：%s", len(dropped), dropped[:10])
        logger.info("从数据库代码池取到 %d 只", len(resolved))
    if limit is not None:
        resolved = resolved[: int(limit)]
    return resolved


def summarize_quotes(result: dict[str, object]) -> str:
    """把 ``update_quotes`` 的返回值排成一行可读文本。

    Args:
        result: ``update_quotes`` 的返回值。

    Returns:
        str: 汇总文本。
    """
    if result.get("blocked"):
        return f"行情更新被时段闸门拦下：{result.get('reason')}"
    return (
        f"行情：目标 {result.get('targets', 0)} / 待更新 {result.get('pending', 0)} / "
        f"成功 {result.get('ok', 0)} / 空 {result.get('empty', 0)} / 失败 {result.get('fail', 0)} / "
        f"新增 {int(result.get('rows', 0)):,} 行 / 耗时 {float(result.get('elapsed', 0.0)):.1f}s"
    )


# --------------------------------------------------------------------------
# 执行层（有 IO）
# --------------------------------------------------------------------------


def market_latest_date(symbol: str = MARKET_PROBE_SYMBOL, timeout: float = 10.0) -> pd.Timestamp | None:
    """探测行情源当前可提供的最新交易日。

    Args:
        symbol: 探测标的，默认贵州茅台（流动性好，几乎不停牌）。
        timeout: 请求超时秒数。

    Returns:
        pd.Timestamp | None: 源端最新交易日；失败时 ``None``。

    Note:
        **这是增量更新的正确基准**，不是库内 ``MAX(date)``。库停在
        2026-06-05 时，全表最大值就是 06-05，1797 只全被判成「已最新」，
        增量过滤直接空转 —— 数据永远补不上，而且不报错。

        实现用 ``datalen=5`` 的轻量接口（单次约 0.3s），而不是拖一份完整
        历史（单次约 4.6s）。
    """
    import json

    from quant1.data.http import FetchError, http_get

    try:
        res = http_get(MARKET_PROBE_URL, params={"symbol": symbol, "scale": "240", "ma": "no", "datalen": "5"}, timeout=timeout, retries=0)
        rows = json.loads(res.text)
    except (FetchError, ValueError) as exc:  # 网络不可用 / 源改版 / 返回 HTML
        logger.warning("探测行情源最新交易日失败：%s: %s", type(exc).__name__, exc)
        return None
    if not isinstance(rows, list) or not rows:
        logger.warning("行情源返回空数据：%r", str(rows)[:120])
        return None
    days = [pd.Timestamp(r["day"]) for r in rows if isinstance(r, dict) and r.get("day")]
    return max(days) if days else None


def latest_dates(table: str = "stocks_data", db_path: str | None = None) -> dict[str, pd.Timestamp]:
    """查每只股票在库里的最新日期。

    Args:
        table: 表名，默认 ``stocks_data``。
        db_path: 数据库路径。

    Returns:
        dict: ``{6 位代码: 最新日期}``；表不存在或为空时返回空 dict。

    Note:
        **表不存在时返回空 dict 而不是抛异常** —— 首次使用时表确实不存在，
        此时「全部都不在库里」正是空 dict 的正确含义。
    """
    from quant1.data.database import database_path
    from quant1.data.schema import quote_ident

    path = db_path or database_path(None)
    con = _try_connect(path)
    if con is None:
        return {}
    try:
        rows = con.execute(f"SELECT code, MAX(date) FROM {quote_ident(table)} GROUP BY code").fetchall()
    except Exception as exc:  # noqa: BLE001 - 表不存在 / 库被占用
        logger.warning("查询 %s 最新日期失败（退化为全量抓取）：%s: %s", table, type(exc).__name__, exc)
        return {}
    return {normalize_code(code): pd.Timestamp(d) for code, d in rows if d is not None}


def _try_connect(path: str):
    """尝试取只读连接；库文件不存在时返回 ``None``。

    Args:
        path: 数据库路径。

    Returns:
        连接或 ``None``。

    Note:
        **不用 ``connect()``** —— 它在文件不存在时会抛
        ``FileNotFoundError``（这是刻意的：静默建空库是最坏的失败模式）。
        但增量更新需要一个「库里什么都没有」的可判定状态，所以这里自己
        判一次 ``exists()``。
    """
    import os

    from quant1.data.database import connect

    if not os.path.exists(path):
        logger.info("数据库不存在（%s），视为全部待更新", path)
        return None
    return connect(path, read_only=True)


def fetch_quote(code: str, since: pd.Timestamp | None = None, until: pd.Timestamp | None = None) -> pd.DataFrame | None:
    """抓单只股票日线，只保留 ``since`` 之后、``until`` 当天及之前的行。

    Args:
        code: 6 位股票代码。
        since: 库内已有数据的最后一天；``None`` 表示全新。
        until: 快照截止日（含）；``None`` 表示不截断。

    Returns:
        pd.DataFrame | None: 新增行；无新增或抓取失败时 ``None``。

    Note:
        **不抛异常** —— 单只股票失败不该拖垮整批。调用方据 ``None`` 与
        「空表」区分「失败」与「源端可达但无新增」（停牌 / 已退市）。
    """
    from quant1.data.fetch.sina_stock import fetch_sina_daily

    try:
        frame = fetch_sina_daily(code, n=window_years(since))
    except Exception as exc:  # noqa: BLE001 - 单只失败不影响整批
        logger.warning("抓取 %s 失败：%s: %s", code, type(exc).__name__, exc)
        return None
    if frame is None or frame.empty:
        return None
    out = slice_new_rows(frame, since=since, until=until)
    return out if not out.empty else None


def update_quotes(
    codes: Sequence[str] | None = None,
    pool: str | None = None,
    limit: int | None = None,
    workers: int = DEFAULT_WORKERS,
    sleep_range: tuple[float, float] | None = DEFAULT_SLEEP_RANGE,
    retries: int = DEFAULT_RETRIES,
    ingest: bool = True,
    dry_run: bool = False,
    include_etf: bool = False,
    allow_intraday: bool = False,
    as_of=None,
    progress: Callable[[int, int, str], None] | None = None,
    db_path: str | None = None,
    out_dir: str | None = None,
) -> dict[str, object]:
    """行情增量更新：时段检查 → 增量筛选 → 并发抓取 → 落 parquet → 入库。

    Args:
        codes: 指定代码；缺省看 ``pool`` / 数据库代码池。
        pool: 股票池名。
        limit: 最多处理多少只。
        workers: 并发线程数。
        sleep_range: 每只抓取前的随机休眠区间。
        retries: 单只失败重试次数。
        ingest: 是否在抓完后入库。
        dry_run: 只统计待更新只数，不发请求。
        include_etf: 数据库代码池模式下是否保留 ETF。
        allow_intraday: 允许交易日 15:10 前更新，默认 ``False``。
        as_of: 历史快照截止日。给定后只回填到该交易日（含），且**跳过时段
            闸门** —— 历史日期不可能包含「未收盘的当天 K 线」。
        progress: ``(已完成, 总数, 文本)`` 回调。
        db_path: 数据库路径。
        out_dir: parquet 落盘目录。

    Returns:
        dict: ``targets / pending / ok / empty / fail / rows / failed_codes /
        ingested / elapsed / retried``。

    Note:
        **``fail`` 与 ``empty`` 必须分开计。** 抓不到新行时再探一次「源端
        到底有没有这只股票的历史」：退市股的最后一天就是退市日，之后永远
        没有新行 —— 它不该被计成「抓取失败」，否则每次更新都会把它们报成
        失败（实测 3 只退市股回补时 3/3 全被判 fail）。

        **``n == 0`` 与 ``n == -1`` 语义不同**：``0`` = 源端可达但无新增行，
        ``-1`` = 抓取失败。合并成一个数就分不清「退市」和「网络挂了」。
    """
    from quant1.data.clock import load_trade_dates, quote_update_window
    from quant1.data.database import database_path

    path = db_path or database_path(None)
    snapshot_until = _resolve_as_of(as_of) if as_of is not None else None

    if snapshot_until is None and not dry_run and not allow_intraday:
        window = quote_update_window(trade_dates=load_trade_dates())
        if not window.allowed:
            logger.warning("跳过行情更新：%s。可用 --allow-intraday 显式覆盖", window.reason)
            return {
                "targets": 0,
                "pending": 0,
                "ok": 0,
                "empty": 0,
                "fail": 0,
                "rows": 0,
                "failed_codes": [],
                "ingested": 0,
                "elapsed": 0.0,
                "blocked": True,
                "reason": window.reason,
            }
        logger.info("行情更新时间检查：%s", window.reason)

    existing = latest_dates(db_path=path)
    targets = resolve_codes(codes, pool, limit, include_etf=include_etf, existing=existing.keys())
    if not targets:
        logger.warning("没有需要更新的股票")
        return {
            "targets": 0,
            "pending": 0,
            "ok": 0,
            "empty": 0,
            "fail": 0,
            "rows": 0,
            "failed_codes": [],
            "ingested": 0,
            "elapsed": 0.0,
            "retried": 0,
        }

    # 快照模式下基准必须是目标日而不是源端最新日：否则库已更新的股票会被
    # 当成「已最新」而跳过，但它们在目标日之前恰恰可能缺数据。
    bench = snapshot_until if snapshot_until is not None else market_latest_date()
    if bench is None and snapshot_until is None:
        logger.warning("数据源探活失败，回退到库内 MAX(date) —— 该基准可能已经过期")
        bench = max(existing.values()) if existing else None
    pending = pending_codes(targets, existing, bench)
    logger.info("基准交易日 %s：%d 只待更新 / %d 只已最新", bench.date() if bench is not None else "N/A", len(pending), len(targets) - len(pending))

    if dry_run:
        return {
            "targets": len(targets),
            "pending": len(pending),
            "ok": 0,
            "empty": 0,
            "fail": 0,
            "rows": 0,
            "failed_codes": [],
            "ingested": 0,
            "elapsed": 0.0,
            "pending_codes": pending,
            "retried": 0,
        }

    out_path = Path(out_dir or _default_quote_dir())
    out_path.mkdir(parents=True, exist_ok=True)

    ok = empty = fail = 0
    rows = 0
    retried = 0
    failed: list[str] = []
    written: list[str] = []
    t0 = time.time()
    total = len(pending)

    def _job(code: str) -> tuple[str, int, str | None, int, bool]:
        """抓一只并立刻落盘 —— 边抓边写，中断也只丢一只。

        Returns:
            tuple: ``(code, 行数, 路径, 重试次数, 源端可达)``。行数 ``-1``
            表示失败，``0`` 表示无新增行（停牌 / 已退市 / 已最新）。
        """
        tried = 0
        for attempt in range(int(retries) + 1):
            if attempt:
                tried += 1
            if sleep_range is not None:
                low, high = sleep_range
                if high > 0:
                    time.sleep(random.uniform(low, high))
            frame = fetch_quote(code, existing.get(code), until=snapshot_until)
            if frame is not None:
                target = out_path / f"{code}.parquet"
                frame.to_parquet(target, index=False)
                return code, len(frame), str(target), tried, True
            if attempt < int(retries):
                time.sleep(2**attempt)
        # 抓不到新增行时，再探一次「源端到底有没有这只股票的历史」。
        try:
            full = fetch_quote(code, None, until=snapshot_until)
            reachable = full is not None and not full.empty
        except Exception:  # noqa: BLE001 - 探测失败不影响主结论
            reachable = False
        return code, 0 if reachable else -1, None, tried, reachable

    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool_ex:
        futures = {pool_ex.submit(_job, code): code for code in pending}
        for i, fut in enumerate(as_completed(futures), 1):
            code = futures[fut]
            try:
                _, n, file_path, tried, reachable = fut.result()
            except Exception as exc:  # noqa: BLE001 - 兜底
                logger.warning("任务 %s 异常：%s: %s", code, type(exc).__name__, exc)
                n, file_path, tried, reachable = -1, None, 0, False
            retried += tried
            if n > 0:
                ok += 1
                rows += n
                if file_path:
                    written.append(file_path)
            elif n == 0 or reachable:
                empty += 1
            else:
                fail += 1
                failed.append(code)
            if progress is not None:
                status = "ok" if n > 0 else ("empty" if (n == 0 or reachable) else "fail")
                progress(i, total, f"[{i}/{total}] {code} {status}")
            if i % 100 == 0 or i == total:
                logger.info("进度 %d/%d（新增 %d 只 / 空 %d / 失败 %d，累计 %s 行）", i, total, ok, empty, fail, f"{rows:,}")

    ingested = 0
    if ingest and written:
        ingested = _ingest_quotes(written, path)

    elapsed = time.time() - t0
    logger.info("行情更新完成：待更新 %d，成功 %d，失败 %d，新增 %s 行，耗时 %.1fs", total, ok, fail, f"{rows:,}", elapsed)
    return {
        "targets": len(targets),
        "pending": total,
        "ok": ok,
        "empty": empty,
        "fail": fail,
        "rows": rows,
        "failed_codes": failed,
        "ingested": ingested,
        "elapsed": elapsed,
        "retried": retried,
    }


def _default_quote_dir() -> str:
    """行情 parquet 的默认落盘目录。"""
    from quant1.data.database import DEFAULT_DATA_DIR

    return str(Path(DEFAULT_DATA_DIR) / "stocks")


def _resolve_as_of(as_of) -> pd.Timestamp | None:
    """把 ``--as-of`` 归一到「不晚于该日的最后一个交易日」。

    Args:
        as_of: 目标日期；``None`` 表示不做快照。

    Returns:
        pd.Timestamp | None: 归一后的交易日。

    Raises:
        ValueError: 日期不可解析，或落在未来。

    Note:
        **必须归一**，否则 ``--as-of`` 指到周末 / 节假日时，源端当天本来就
        没有 K 线，该股 ``MAX(date)`` 永远小于基准 → 每次运行都被判成
        「待更新」并重复抓取。

        日历不可用时退化为「原样返回」并只警告一次，不阻断更新。
    """
    if as_of is None:
        return None
    try:
        target = pd.Timestamp(as_of).normalize()
    except Exception as exc:
        raise ValueError(f"--as-of 日期无法解析：{as_of!r}") from exc
    today = pd.Timestamp.today().normalize()
    if target > today:
        raise ValueError(f"--as-of 不能是未来日期：{target.date()} > {today.date()}")

    try:
        from quant1.data.clock import load_trade_dates

        dates = load_trade_dates()
    except Exception as exc:  # noqa: BLE001 - 网络 / 解析失败都不该阻断历史回填
        logger.warning("交易日历不可用（%s: %s），--as-of 按原样使用 %s", type(exc).__name__, exc, target.date())
        return target
    if dates is None or len(dates) == 0:
        logger.warning("交易日历为空，--as-of 按原样使用 %s", target.date())
        return target

    eligible = [pd.Timestamp(d) for d in dates if pd.Timestamp(d) <= target]
    if not eligible:
        raise ValueError(f"--as-of {target.date()} 早于交易日历起点 {min(dates)}")
    resolved = max(eligible)
    if resolved != target:
        logger.info("--as-of %s 非交易日，归一为 %s", target.date(), resolved.date())
    return resolved


def _ingest_quotes(files: Sequence[str], db_path: str) -> int:
    """把 parquet 文件入库。

    Args:
        files: 本次新写的文件。
        db_path: 数据库路径。

    Returns:
        int: 入库行数。

    Note:
        **入库前必须先关掉本线程的只读连接。** DuckDB 不允许同一进程内以
        不同配置（``read_only=True`` vs ``False``）同时打开同一个库 ——
        而上面的 ``latest_dates`` 已经留下了一条线程本地只读连接（按设计
        不关闭）。实测后果：327 只股票全部抓完（1,221,773 行）之后才抛
        ``ConnectionException: Can't open a connection to same database file
        with a different configuration`` —— 白抓一趟。
    """
    from quant1.data.database import close_readonly, connect
    from quant1.data.fetch.sina_stock import ingest_quotes as _ingest
    from quant1.data.schema import init_schema

    close_readonly(db_path)
    con = connect(db_path, read_only=False)
    init_schema(con)
    return int(_ingest(con, files=list(files)))


def rebuild_big_table(
    codes: Sequence[str] | None = None,
    pool: str | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    incremental: bool = True,
    db_path: str | None = None,
) -> dict[str, object]:
    """重建 ``stocks_data_all`` 大表（行情 + 财务衍生列）。

    Args:
        codes: 指定代码；缺省为库里全部代码。
        pool: 股票池名。
        chunk_size: 分批大小。``create_big_table`` 会把整批股票的行情一次
            读进 pandas —— 1800 只 ≈ 680 万行 × 19 列，峰值内存上 GB。
        incremental: **默认 True** —— 只重建行情或财务有变化的股票。
            日常增量时 1800 只里真正要重算的往往只有几十只，耗时从约 32 秒
            降到 1~2 秒。
        db_path: 数据库路径。

    Returns:
        dict: ``{"codes", "rows", "missing", "skipped"}``。

    Note:
        分批不改变最终结果 —— ``create_big_table`` 本身是「先按 code 删旧行
        再插新行」的幂等实现。
    """
    from quant1.data.big_table import create_big_table, pending_big_table_codes

    resolved = list(codes) if codes is not None else []
    if not resolved and pool:
        from quant1.data.codes import get_pool_codes

        resolved = get_pool_codes(pool)
    if not resolved:
        resolved = sorted(latest_dates(db_path=db_path).keys())

    skipped = 0
    if incremental:
        before = len(resolved)
        resolved = pending_big_table_codes(resolved)
        skipped = before - len(resolved)
        if not resolved:
            logger.info("大表已是最新，跳过重建（%d 只无变化）", skipped)
            return {"codes": 0, "rows": 0, "missing": [], "skipped": skipped}
        logger.info("增量重建：%d 只有变化，%d 只无变化已跳过", len(resolved), skipped)

    step = max(1, int(chunk_size))
    total_codes = total_rows = 0
    missing: list[str] = []
    for start in range(0, len(resolved), step):
        chunk = resolved[start : start + step]
        result = create_big_table(chunk)
        total_codes += int(result["codes"])
        total_rows += int(result["rows"])
        missing.extend(result["missing"])
        logger.info(
            "重建大表进度 %d/%d（累计写入 %s 行，缺数据 %d 只）", min(start + step, len(resolved)), len(resolved), f"{total_rows:,}", len(missing)
        )
    return {"codes": total_codes, "rows": total_rows, "missing": missing, "skipped": skipped}


def update_all(
    codes: Sequence[str] | None = None,
    pool: str | None = None,
    limit: int | None = None,
    workers: int = DEFAULT_WORKERS,
    sleep_range: tuple[float, float] | None = DEFAULT_SLEEP_RANGE,
    retries: int = DEFAULT_RETRIES,
    finance: bool = True,
    finance_sleep: float = 0.2,
    finance_workers: int = 12,
    rebuild: bool = True,
    incremental: bool = True,
    include_etf: bool = False,
    allow_intraday: bool = False,
    as_of=None,
    dry_run: bool = False,
    progress: Callable[[int, int, str], None] | None = None,
    db_path: str | None = None,
) -> dict[str, object]:
    """完整链路：时段检查 → 行情增量 → 入库 → 财务增量 → 重建大表。

    Args:
        codes: 指定代码。
        pool: 股票池名。
        limit: 最多处理多少只。
        workers: 行情抓取并发。
        sleep_range: 行情抓取休眠区间。
        retries: 行情抓取重试次数。
        finance: 是否更新财务。
        finance_sleep: 财务每只之间的间隔秒数。
        finance_workers: 财务抓取并发数，默认 12。
        rebuild: 是否重建大表。**漏掉这一步会让 ``stocks_data_all`` 停在
            旧日期**。
        incremental: 大表是否走增量重建。
        include_etf: 行情更新是否包含 ETF。
        allow_intraday: 是否允许交易日收盘前抓行情。
        as_of: 历史快照截止日。
        dry_run: 只统计，不发抓取请求。
        progress: 进度回调。
        db_path: 数据库路径。

    Returns:
        dict: ``{"quotes": ..., "finance": ..., "big_table": ...}``。

    Note:
        **``rebuild`` 不能省。** 行情入库只写 ``stocks_data``；所有因子 /
        回测读的是 ``stocks_data_all``。不重建大表会让后续所有分析停在
        旧日期，而更新日志看起来完全成功。
    """
    result: dict[str, object] = {}
    result["quotes"] = update_quotes(
        codes=codes,
        pool=pool,
        limit=limit,
        workers=workers,
        sleep_range=sleep_range,
        retries=retries,
        ingest=True,
        dry_run=dry_run,
        include_etf=include_etf,
        allow_intraday=allow_intraday,
        as_of=as_of,
        progress=progress,
        db_path=db_path,
    )
    quotes = result["quotes"]
    if dry_run or (isinstance(quotes, dict) and quotes.get("blocked")):
        return result

    if finance:
        from quant1.data.finance_pipeline import update_finance

        result["finance"] = update_finance(
            codes=codes,
            limit=limit,
            pool=pool,
            ingest=True,
            sleep=finance_sleep,
            progress=progress,
            workers=finance_workers,
            db_path=db_path,
        )
    else:
        result["finance"] = None

    result["big_table"] = rebuild_big_table(codes=codes, pool=pool, incremental=incremental, db_path=db_path) if rebuild else None
    return result


def rebuild_database(db_path: str | None = None, keep_backup: bool = True) -> dict[str, object]:
    """重建数据库文件以真正回收空间。

    Args:
        db_path: 数据库路径。
        keep_backup: 是否保留旧文件（改名成 ``.pre-rebuild-<ts>``）。

    Returns:
        dict: ``before_mb`` / ``after_mb`` / ``saved_mb`` / ``tables``。

    Raises:
        RuntimeError: 导入后的行数与导出前不一致。

    Note:
        **DuckDB 的 ``DROP`` 不会缩小文件。** 它是追加式存储：
        ``DROP TABLE`` / ``DELETE`` 只标记块可复用，文件大小不变；甚至
        ``CREATE TABLE AS`` 重建也会在同一个文件里追加新块，反而变大
        （实测 756 MB → 1215 MB）。

        真正回收的办法只有两个：
        1. ``EXPORT DATABASE`` 导出成 parquet，再 ``IMPORT`` 到**新文件**；
        2. 把每张表 ``COPY TO`` parquet，删旧文件，重新建库并导入。

        这里用 ``EXPORT/IMPORT``（DuckDB 原生，保留 schema 与索引）。

        **行数校验是必须的** —— 导入失败时若不校验就直接替换，会得到一个
        「看起来正常但少了几百万行」的库。宁可报错保留旧库。
    """
    import os
    import shutil
    import tempfile
    import time
    from pathlib import Path

    import duckdb

    from quant1.data.compact import file_size_mb
    from quant1.data.database import database_path, row_count

    path = str(db_path or database_path(None))
    before = file_size_mb(path)
    tmpdir = Path(tempfile.mkdtemp(prefix="duck_export_"))
    export_dir = tmpdir / "export"
    new_path = f"{path}.rebuilding"

    tables: dict[str, int] = {}
    try:
        # 1) 导出（含 schema.sql + 每表一个 parquet）
        con = duckdb.connect(path, read_only=True)
        try:
            rows = con.execute("SELECT table_name FROM information_schema.tables WHERE table_schema = 'main' ORDER BY table_name").fetchall()
            for (name,) in rows:
                tables[str(name)] = row_count(con, str(name))
            con.execute(f"EXPORT DATABASE '{export_dir.as_posix()}' (FORMAT PARQUET)")
        finally:
            con.close()
        logger.info("已导出 %d 张表到 %s", len(tables), export_dir)

        # 2) 导入到全新文件
        if os.path.exists(new_path):
            os.remove(new_path)
        con2 = duckdb.connect(new_path)
        try:
            con2.execute(f"IMPORT DATABASE '{export_dir.as_posix()}'")
            con2.execute("CHECKPOINT")
        finally:
            con2.close()

        # 3) 校验行数（导入前后必须一致，否则不替换）
        con3 = duckdb.connect(new_path, read_only=True)
        try:
            for name, expected in tables.items():
                got = row_count(con3, name)
                if got != expected:
                    raise RuntimeError(f"表 {name} 行数不一致：导出 {expected:,}，导入 {got:,}")
        finally:
            con3.close()
        logger.info("新库校验通过：%d 张表行数一致", len(tables))

        # 4) 替换
        if keep_backup:
            bak = f"{path}.pre-rebuild-{time.strftime('%Y%m%d-%H%M%S')}"
            os.replace(path, bak)
            logger.info("旧库已改名为 %s（%.1f MB）", bak, file_size_mb(bak))
        else:
            os.remove(path)
        os.replace(new_path, path)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    after = file_size_mb(path)
    logger.info("体积：%.1f MB -> %.1f MB（省 %.1f MB）", before, after, before - after)
    return {"before_mb": before, "after_mb": after, "saved_mb": before - after, "tables": tables}


def main(argv: Sequence[str] | None = None) -> int:
    """CLI 入口。

    Args:
        argv: 参数（``None`` 时读 ``sys.argv``）。

    Returns:
        int: 退出码。
    """
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description="全量数据更新（行情 + 财务 + 大表）")
    ap.add_argument("--codes", nargs="*", help="指定代码")
    ap.add_argument("--pool", help="股票池名")
    ap.add_argument("--limit", type=int, help="最多处理多少只")
    ap.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    ap.add_argument("--no-finance", action="store_true", help="不更新财务")
    ap.add_argument("--no-rebuild", action="store_true", help="不重建大表")
    ap.add_argument("--full-rebuild", action="store_true", help="大表全量重建")
    ap.add_argument("--include-etf", action="store_true")
    ap.add_argument("--allow-intraday", action="store_true")
    ap.add_argument("--as-of", help="历史快照截止日")
    ap.add_argument("--dry-run", action="store_true", help="只统计待更新只数")
    ap.add_argument("--rebuild-db", action="store_true", help="重建数据库文件回收空间")
    ap.add_argument("--no-backup", action="store_true", help="重建库时不保留旧文件")
    args = ap.parse_args(argv)

    if args.rebuild_db:
        stats = rebuild_database(db_path=args.db if hasattr(args, "db") else None, keep_backup=not args.no_backup)
        print(f"重建完成：{stats['before_mb']:.1f} MB -> {stats['after_mb']:.1f} MB（省 {stats['saved_mb']:.1f} MB）")
        return 0

    out = update_all(
        codes=args.codes,
        pool=args.pool,
        limit=args.limit,
        workers=args.workers,
        finance=not args.no_finance,
        rebuild=not args.no_rebuild,
        incremental=not args.full_rebuild,
        include_etf=args.include_etf,
        allow_intraday=args.allow_intraday,
        as_of=args.as_of,
        dry_run=args.dry_run,
    )
    print(summarize_quotes(out["quotes"]))  # type: ignore[arg-type]
    if out.get("finance"):
        print(f"财务：{out['finance']}")  # type: ignore[index]
    if out.get("big_table"):
        bt = out["big_table"]
        print(f"大表：{bt['codes']} 只 / {bt['rows']:,} 行 / 跳过 {bt['skipped']} 只 / 缺数据 {len(bt['missing'])} 只")  # type: ignore[index]
    return 0


__all__ = [
    "DEFAULT_CHUNK_SIZE",
    "DEFAULT_RETRIES",
    "DEFAULT_SLEEP_RANGE",
    "DEFAULT_WORKERS",
    "DISCLOSURE_DEADLINE",
    "ETF_PREFIXES",
    "FULL_HISTORY_YEARS",
    "MARKET_PROBE_SYMBOL",
    "MARKET_PROBE_URL",
    "WINDOW_SLACK_YEARS",
    "disclosure_deadline",
    "fetch_quote",
    "is_etf",
    "latest_dates",
    "latest_disclosed_period",
    "main",
    "market_latest_date",
    "normalize_code",
    "pending_codes",
    "pending_report_periods",
    "rebuild_big_table",
    "rebuild_database",
    "resolve_codes",
    "slice_new_rows",
    "summarize_quotes",
    "update_all",
    "update_quotes",
    "window_years",
]
