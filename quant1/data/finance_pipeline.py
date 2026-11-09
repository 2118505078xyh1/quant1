"""财务数据更新：增量判定 → 并发抓取 → 分区落盘 → 入库。

为什么单独一个模块
------------------
财务更新与行情更新的取舍完全不同：

==================  ==========================  ============================
                  行情                        财务
==================  ==========================  ============================
增量基准          数据源最新**交易日**        报告期的**法定披露截止日**
失败重试          2 次 + 指数退避             2 次 + 指数退避
长停顿            不需要（新浪容忍度高）      每 100 只停 3~15 秒（同花顺风控）
落盘方式          一股票一文件                按 ``report_date`` 分区
单只耗时          约 0.3s                     约 2.56s
==================  ==========================  ============================

合并成「一个通用更新器」会让这些差异全部变成参数，参数一多就没人敢改。
所以分开，但把**共用的纯判定逻辑**（代码归一、增量筛选）留在
:mod:`quant1.data.pipeline`。

增量判定的两个陷阱
------------------
1. **基准必须是法定披露截止日，不是「今天」。** 截止日之前源端根本还没有
   这期数据；按「今天」去抓只会拿到上一期并反复覆盖 —— 每次运行都空转，
   日志却显示「成功更新 N 只」。

2. **「最新报告期」不等于「数据完整」。** 同花顺会给最新一期的骨架，但
   ``扣非净利润`` 这类列可能还是空的（实测 2021 年前后的补发数据）。只判
   报告期会让这些股票永久缺列。所以要再查一次「最新期里关键列为空的」。

落盘的两个 pyarrow 坑
---------------------
1. **整列 NA 必须丢。** pyarrow 会把整列 NA 写成 Arrow ``null`` 类型，于是
   同一批分区之间、以及和目录里历史文件之间出现 ``double`` / ``null`` 的
   schema 冲突，入库直接报
   ``ArrowNotImplementedError: Unsupported cast from double to null``。

2. **分区列必须从文件里去掉。** 它由目录名 ``report_date=...`` 提供。若文件
   里也留一列，读回时 pyarrow 会拿「文件里的类型」与「目录推断的类型」比对，
   一旦不一致（``large_string`` vs ``string``）就报
   ``Unable to merge: Field report_date has incompatible types``。
"""

from __future__ import annotations

import logging
import random
import time
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

#: 每只之间的默认间隔秒数。
DEFAULT_SLEEP = 0.2
#: 默认并发线程数。
DEFAULT_WORKERS = 12
#: 单只失败重试次数。
DEFAULT_RETRIES = 2
#: 每多少次**抓取请求**做一次长停顿（一只股票一次请求）。
BATCH_REQUESTS = 100
#: 长停顿的随机区间（秒）。
#:
#: **同花顺对连续请求有风控。** 每只间隔 1 秒只能应付小样本；连续抓 300 只
#: 以上时中途常出现空页 / 超时。每 100 只停 3~15 秒能显著降低被限流的概率。
#: 用随机而非固定间隔，是因为固定节奏更像脚本。
BATCH_PAUSE_RANGE: tuple[float, float] = (3.0, 15.0)
#: 最新的判定容差天数（约一个季度）。
#:
#: 库里的最新报告期距今不超过这么多天才跳过；超过则重新抓（可能漏了新股 /
#: 补发）。
MAX_REPORT_AGE_DAYS = 100
#: 「数据完整」必须非空的关键列。
#:
#: 只查最新报告期还不够 —— 还得这一期的关键列真的有值。
REQUIRED_FINANCE_COLUMNS: tuple[str, ...] = ("扣非净利润",)
#: 分区文件名。
PART_FILE_NAME = "data.parquet"


# --------------------------------------------------------------------------
# 纯判定层
# --------------------------------------------------------------------------


def fresh_cutoff(today: pd.Timestamp | None = None, max_age_days: int = MAX_REPORT_AGE_DAYS) -> pd.Timestamp:
    """算「算作最新」的报告期下界。

    Args:
        today: 今天的日期。
        max_age_days: 容差天数。

    Returns:
        pd.Timestamp: 报告期 >= 它才算「最新」。

    Note:
        100 天 ≈ 一个季度：跨越一期财报的时间窗。设太小会让上一期刚入库的
        股票被反复重抓；设太大（比如 200 天）会漏掉整整一期。
    """
    now = pd.Timestamp.today().normalize() if today is None else pd.Timestamp(today).normalize()
    return now - pd.Timedelta(days=int(max_age_days))


def select_pending(
    targets: Sequence[str],
    existing: dict[str, pd.Timestamp | None],
    incomplete: set[str],
    today: pd.Timestamp | None = None,
    max_age_days: int = MAX_REPORT_AGE_DAYS,
) -> tuple[list[str], int]:
    """筛出还需要抓的股票。

    Args:
        targets: 候选代码。
        existing: ``{code: 库内最新报告期}``。
        incomplete: 最新报告期里关键列缺值的代码集合。
        today: 今天的日期。
        max_age_days: 容差天数。

    Returns:
        tuple: ``(待抓列表, 跳过数)``。

    Note:
        **必须在 ``limit`` 之后过滤。** 否则「limit=100 但前 90 只都最新」
        只会抓 10 只，用户以为更新了 100 只。

        ``incomplete`` 里的股票即使报告期是最新的也要重抓 —— 报告期对不代表
        数据全。实测 2021 年前后的补发数据常有这种情况。
    """
    cut = fresh_cutoff(today, max_age_days)
    pending: list[str] = []
    skipped = 0
    for code in targets:
        latest = existing.get(code)
        if latest is not None and pd.Timestamp(latest) >= cut and code not in incomplete:
            skipped += 1
            continue
        pending.append(code)
    return pending, skipped


def drop_all_na_columns(frame: pd.DataFrame, keep: Sequence[str] = ("report_date",)) -> tuple[pd.DataFrame, list[str]]:
    """丢掉**整列为 NA** 的列。

    Args:
        frame: 待落盘的表。
        keep: 即使全空也要保留的列（分区键）。

    Returns:
        tuple: ``(新表, 被丢掉的列名)``。

    Note:
        pyarrow 会把整列 NA 写成 Arrow ``null`` 类型，于是同一批分区之间、
        以及和目录里历史文件之间出现 ``double`` / ``null`` 的 schema 冲突，
        ``ds.dataset(..., partitioning="hive").to_table()`` 直接报
        ``ArrowNotImplementedError: Unsupported cast from double to null``
        —— 入库整批失败。

        这些列入不进库本来也没损失：入库侧会用库内既有值回填。
    """
    dropped = [c for c in frame.columns if c not in keep and not frame[c].notna().any()]
    if dropped:
        logger.info("落盘前丢弃 %d 个全空列：%s", len(dropped), dropped)
    return (frame.drop(columns=dropped) if dropped else frame), dropped


def partition_by_report_date(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """按 ``report_date`` 切成 ``{"YYYY-MM-DD": 子表}``（子表已去掉该列）。

    Args:
        frame: 含 ``report_date`` 的表。

    Returns:
        dict: 分区结果。

    Note:
        **分区列必须从文件里去掉** —— 它由目录名 ``report_date=...`` 提供。
        若文件里也留一列，读回时 pyarrow 会拿「文件里的类型」与「目录推断的
        类型」比对，一旦不一致（``large_string`` vs ``string``）就报
        ``Unable to merge: Field report_date has incompatible types``。
    """
    out: dict[str, pd.DataFrame] = {}
    if frame.empty:
        return out
    work = frame.copy()
    work["report_date"] = pd.to_datetime(work["report_date"]).dt.strftime("%Y-%m-%d")
    for report_date, group in work.groupby("report_date", sort=True):
        out[str(report_date)] = group.drop(columns=["report_date"])
    return out


# --------------------------------------------------------------------------
# 执行层
# --------------------------------------------------------------------------


def latest_finance_dates(codes: Iterable[str] | None = None, db_path: str | None = None) -> dict[str, pd.Timestamp]:
    """查每只股票在库里的最新报告期。

    Args:
        codes: 限定代码；``None`` 表示全部。
        db_path: 数据库路径。

    Returns:
        dict: ``{code: 最新报告期}``；表不存在时返回空 dict。

    Note:
        **表不存在时返回空 dict 而不是抛异常** —— 首次使用时表确实不存在，
        「全部都不在库里」正是空 dict 的正确含义。
    """
    from quant1.data.database import database_path
    from quant1.data.pipeline import _try_connect, normalize_code
    from quant1.data.schema import TABLE_FINANCE, quote_ident

    con = _try_connect(db_path or database_path(None))
    if con is None:
        return {}
    sql = f"SELECT report_code, MAX(report_date) FROM {quote_ident(TABLE_FINANCE)} GROUP BY report_code"
    params: list = []
    if codes is not None:
        wanted = [normalize_code(c) for c in codes]
        if not wanted:
            return {}
        placeholders = ", ".join(["?"] * len(wanted))
        sql = f"SELECT report_code, MAX(report_date) FROM {quote_ident(TABLE_FINANCE)} WHERE report_code IN ({placeholders}) GROUP BY report_code"
        params = wanted
    try:
        rows = con.execute(sql, params).fetchall()
    except Exception as exc:  # noqa: BLE001 - 表不存在 / 列名对不上
        logger.warning("查询财务最新报告期失败（退化为全量抓取）：%s: %s", type(exc).__name__, exc)
        return {}
    return {normalize_code(code): pd.Timestamp(d) for code, d in rows if d is not None}


def incomplete_report_codes(report_date: str, columns: Sequence[str] = REQUIRED_FINANCE_COLUMNS, db_path: str | None = None) -> set[str]:
    """查出在指定报告期**关键列缺值**的股票代码。

    Args:
        report_date: 报告期，形如 ``"2026-09-30"``。
        columns: 要求非空的列名。
        db_path: 数据库路径。

    Returns:
        set[str]: 该报告期下任一 ``columns`` 为空的代码集合。查询失败时返回
        空 set（退化为「都完整」，不影响正确性）。

    Note:
        **列名必须加双引号** —— 可能是中文或含括号（如 ``总资产报酬率(ROA)``）。
    """
    cols = [c for c in columns if c]
    if not cols:
        return set()
    from quant1.data.database import database_path
    from quant1.data.pipeline import _try_connect, normalize_code
    from quant1.data.schema import TABLE_FINANCE, quote_ident

    con = _try_connect(db_path or database_path(None))
    if con is None:
        return set()
    conds = " OR ".join(f'"{c}" IS NULL' for c in cols)
    sql = f"SELECT report_code FROM {quote_ident(TABLE_FINANCE)} WHERE report_date = ? AND ({conds})"
    try:
        rows = con.execute(sql, [str(report_date)]).fetchall()
    except Exception as exc:  # noqa: BLE001 - 表不存在 / 列名对不上
        logger.warning("查询关键列完整性失败（退化为都完整）：%s: %s", type(exc).__name__, exc)
        return set()
    return {normalize_code(code) for (code,) in rows}


def fetch_finance(code: str, retries: int = DEFAULT_RETRIES) -> pd.DataFrame | None:
    """抓单只股票的财务三表 + 关键指标。

    Args:
        code: 6 位代码。
        retries: 重试次数。

    Returns:
        pd.DataFrame | None: 财务表；失败时 ``None``。

    Note:
        **不抛异常** —— 单只失败不该拖垮整批。调用方据 ``None`` 统计失败数。
    """
    from quant1.data.finance import fetch_all as fetch_finance_all

    last: Exception | None = None
    for attempt in range(int(retries) + 1):
        if attempt:
            time.sleep(2**attempt)
        try:
            frame = fetch_finance_all(code)
        except Exception as exc:  # noqa: BLE001 - 单只失败不影响整批
            last = exc
            continue
        if frame is not None and not frame.empty:
            return frame
    if last is not None:
        logger.warning("抓取 %s 财务失败：%s: %s", code, type(last).__name__, last)
    return None


def write_partitioned(frame: pd.DataFrame, root: str | Path | None = None) -> tuple[Path, list[str]]:
    """把财务数据写成 ``report_date=YYYY-MM-DD/`` 的 hive 分区 parquet。

    Args:
        frame: 已整理的数据（含 ``report_date``）。
        root: 输出根目录。

    Returns:
        tuple: ``(实际目录, 写入的文件路径列表)``。

    Note:
        按 ``report_date`` 分区而不是 ``report_code``：一次更新的报告期数量
        （几十期）远少于股票数（上千只），目录数更少。

        **固定文件名** ``data.parquet``，同一报告期直接覆盖。pyarrow 默认的
        文件名是随机 uuid，重复更新同一批股票时分区文件数线性增长，而内容
        全是重复行。
    """
    from quant1.data.database import DEFAULT_DATA_DIR

    base = Path(root) if root is not None else Path(DEFAULT_DATA_DIR) / "finance"
    base.mkdir(parents=True, exist_ok=True)
    clean, _dropped = drop_all_na_columns(frame)
    parts = partition_by_report_date(clean)

    written: list[str] = []
    for report_date, group in parts.items():
        part_dir = base / f"report_date={report_date}"
        part_dir.mkdir(parents=True, exist_ok=True)
        target = part_dir / PART_FILE_NAME
        group.to_parquet(target, index=False, engine="pyarrow")
        written.append(str(target))
    dates = sorted(parts)
    logger.info("写入 %d 个分区：%s ~ %s", len(parts), dates[0] if dates else "-", dates[-1] if dates else "-")
    return base, written


def update_finance(
    codes: Iterable[str] | None = None,
    limit: int | None = None,
    ingest: bool = True,
    sleep: float = DEFAULT_SLEEP,
    progress: Callable[[int, int, str], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
    pool: str | None = None,
    batch_requests: int = BATCH_REQUESTS,
    batch_pause: tuple[float, float] | None = None,
    skip_fresh: bool = True,
    max_report_age_days: int = MAX_REPORT_AGE_DAYS,
    workers: int = DEFAULT_WORKERS,
    db_path: str | None = None,
    out_dir: str | None = None,
) -> dict[str, object]:
    """抓取财务数据 → 写 parquet → 入库。

    Args:
        codes: 指定股票；``None`` 时看 ``pool``。
        limit: 最多处理多少只。
        ingest: 是否在写盘后入库。
        sleep: 每只股票之间的间隔秒数，缓解反爬。
        progress: ``(已完成, 总数, 文本)`` 回调。
        should_stop: 每只抓取前调用，返回 ``True`` 则提前结束。
        pool: 股票池名。
        batch_requests: 每多少次抓取请求做一次长停顿，``0`` 表示不停。
        batch_pause: 长停顿的随机区间，默认 :data:`BATCH_PAUSE_RANGE`。
        skip_fresh: 跳过「已经是最新报告期」的股票。
        max_report_age_days: 判定「最新」的容差天数。
        workers: 并发线程数。``>1`` 时按 ``batch_requests`` 切块，块内并发、
            块间仍做长停顿 —— 限流语义不变，只是块内并行。
        db_path: 数据库路径。
        out_dir: parquet 输出目录。

    Returns:
        dict: ``codes / ok / fail / rows / parquet_dir / ingested / stopped /
        skipped / failed_codes``。

    Note:
        **``workers=1`` 时完全走串行逻辑**，行为与历史一致（排查限流时用）。

        实测单只 2.56s，1800 只串行 + 1s 间隔要 110 分钟；4 并发 + 批间冷却
        降到约 25 分钟，平均请求速率仍被长停顿压在可接受范围（约 1.4 req/s）。

        **长停顿期间也要响应停止**：分段睡（每段 <= 0.2 秒），用倒计时而非
        ``time.monotonic()`` 截止时刻 —— 后者一旦 ``sleep`` 被替换（测试里
        mock）就会因为时钟不前进而变成死循环。
    """
    from quant1.data.codes import get_pool_codes
    from quant1.data.pipeline import normalize_code

    if codes is not None:
        targets = sorted({normalize_code(c) for c in codes if str(c).strip()})
    elif pool:
        targets = get_pool_codes(pool)
    else:
        targets = sorted(latest_finance_dates(db_path=db_path).keys())
    if limit is not None:
        targets = targets[: int(limit)]
    if not targets:
        logger.warning("没有需要更新的股票")
        return _empty_result()

    skipped = 0
    if skip_fresh:
        existing = latest_finance_dates(targets, db_path=db_path)
        cut = fresh_cutoff(None, max_report_age_days)
        by_date: dict[str, set[str]] = {}
        for code, latest in existing.items():
            if latest is not None and pd.Timestamp(latest) >= cut:
                by_date.setdefault(str(latest)[:10], set()).add(code)
        incomplete: set[str] = set()
        for report_date in by_date:
            incomplete |= incomplete_report_codes(report_date, db_path=db_path)
        targets, skipped = select_pending(targets, existing, incomplete, max_report_age_days=max_report_age_days)
        if incomplete:
            logger.info("其中 %d 只最新报告期缺关键列（%s），需重抓补齐", len(incomplete), ", ".join(REQUIRED_FINANCE_COLUMNS))
        if skipped:
            logger.info("跳过 %d 只已是最新报告期的股票，待抓 %d 只", skipped, len(targets))
        if not targets:
            logger.info("股票池内所有股票都已是新数据，无需抓取")
            out = _empty_result()
            out["skipped"] = skipped
            return out

    frames: list[pd.DataFrame] = []
    ok = fail = 0
    stopped = False
    failed: list[str] = []
    total = len(targets)

    if int(workers) > 1:
        chunk = max(1, int(batch_requests)) if batch_requests else total
        done = 0

        def _one(code: str) -> pd.DataFrame | None:
            """抓单只（在 worker 线程内），先睡 ``sleep`` 秒再做请求。"""
            if sleep:
                time.sleep(sleep)
            return fetch_finance(code)

        for start in range(0, total, chunk):
            if should_stop is not None and should_stop():
                stopped = True
                logger.info("收到停止请求，在 %d/%d 处中止", done, total)
                break
            batch = targets[start : start + chunk]
            with ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
                results = list(ex.map(_one, batch))
            for code, frame in zip(batch, results, strict=False):
                done += 1
                if frame is None:
                    fail += 1
                    failed.append(code)
                else:
                    frames.append(frame)
                    ok += 1
                if progress is not None:
                    progress(done, total, f"[{done}/{total}] {code} {'ok' if frame is not None else 'fail'}（成功 {ok}，失败 {fail}）")
            logger.info("进度 %d/%d（成功 %d，失败 %d）", done, total, ok, fail)
            if batch_requests > 0 and done < total:
                if _pause(batch_pause, should_stop, progress, done, total):
                    stopped = True
                    break
    else:
        for i, code in enumerate(targets, 1):
            if should_stop is not None and should_stop():
                stopped = True
                logger.info("收到停止请求，在 %d/%d 处中止", i - 1, total)
                break
            frame = fetch_finance(code)
            if frame is None:
                fail += 1
                failed.append(code)
            else:
                frames.append(frame)
                ok += 1
            if progress is not None:
                progress(i, total, f"[{i}/{total}] {code} {'ok' if frame is not None else 'fail'}（成功 {ok}，失败 {fail}）")
            if i % 50 == 0 or i == total:
                logger.info("进度 %d/%d（成功 %d，失败 %d）", i, total, ok, fail)
            time.sleep(sleep)
            if batch_requests > 0 and i % batch_requests == 0 and i < total:
                if _pause(batch_pause, should_stop, progress, i, total):
                    stopped = True
                    break

    if not frames:
        logger.error("全部失败，未写入任何数据")
        out = _empty_result()
        out.update({"codes": len(targets), "fail": fail, "stopped": stopped, "skipped": skipped, "failed_codes": failed})
        return out

    merged = pd.concat(frames, ignore_index=True)
    parquet_dir, written = write_partitioned(merged, root=out_dir)
    logger.info("已写入 %d 行到 %s", len(merged), parquet_dir)

    ingested = _ingest_finance(written, db_path) if ingest else 0
    return {
        "codes": len(targets),
        "ok": ok,
        "fail": fail,
        "rows": len(merged),
        "parquet_dir": str(parquet_dir),
        "ingested": ingested,
        "stopped": stopped,
        "skipped": skipped,
        "failed_codes": failed,
    }


def _pause(
    batch_pause: tuple[float, float] | None,
    should_stop: Callable[[], bool] | None,
    progress: Callable[[int, int, str], None] | None,
    done: int,
    total: int,
) -> bool:
    """风控长停顿（分段睡，期间响应停止）。

    Args:
        batch_pause: 随机区间。
        should_stop: 停止回调。
        progress: 进度回调。
        done: 已完成数。
        total: 总数。

    Returns:
        bool: 是否因停止请求而中断。
    """
    low, high = batch_pause if batch_pause is not None else BATCH_PAUSE_RANGE
    pause = random.uniform(low, high)
    logger.info("已抓 %d/%d，风控暂停 %.1f 秒...", done, total, pause)
    if progress is not None:
        progress(done, total, f"已抓 {done}/{total}，风控暂停 {pause:.1f} 秒...")
    remaining = pause
    while remaining > 0:
        if should_stop is not None and should_stop():
            logger.info("长停顿期间收到停止请求")
            return True
        step = min(0.2, remaining)
        time.sleep(step)
        remaining -= step
    return False


def _empty_result() -> dict[str, object]:
    """空结果模板。"""
    return {
        "codes": 0,
        "ok": 0,
        "fail": 0,
        "rows": 0,
        "parquet_dir": None,
        "ingested": 0,
        "stopped": False,
        "skipped": 0,
        "failed_codes": [],
    }


def _ingest_finance(files: Sequence[str], db_path: str | None) -> int:
    """把分区 parquet 入库。

    Args:
        files: 本次新写的文件。
        db_path: 数据库路径。

    Returns:
        int: 入库行数。

    Note:
        **只入库本次新写的分区文件。** 以前不传 ``files``，于是「只补 3 只
        股票」也会把目录里 153 个文件 / 40,013 行全部重读重插一遍，再由
        dedupe 删掉重复行（实测 167,261 → 127,395）。

        入库前要先关掉本线程的只读连接 —— DuckDB 不允许同一进程内以不同
        配置同时打开同一个库。
    """
    from quant1.data.database import close_readonly, connect, database_path
    from quant1.data.finance import ingest_finance as _ingest
    from quant1.data.schema import init_schema

    path = db_path or database_path(None)
    close_readonly(path)
    con = connect(path, read_only=False)
    init_schema(con)
    return int(_ingest(con, files=list(files) or None))


def summarize(result: dict[str, object], pool: str | None = None) -> str:
    """把 ``update_finance`` 的返回值排成可读文本。

    Args:
        result: ``update_finance`` 的返回值。
        pool: 股票池名（仅用于显示）。

    Returns:
        str: 汇总文本。
    """
    lines = [
        "=" * 50,
        f"股票池     : {pool or '(数据库代码池)'}",
        f"目标股票   : {result.get('codes', 0)}  (跳过已最新 {result.get('skipped', 0)} 只)",
        f"成功 / 失败: {result.get('ok', 0)} / {result.get('fail', 0)}",
        f"抓取行数   : {result.get('rows', 0):,}",
        f"parquet 目录: {result.get('parquet_dir')}",
        f"入库行数   : {result.get('ingested', 0):,}",
    ]
    failed = result.get("failed_codes") or []
    if failed:
        tail = " ..." if len(failed) > 20 else ""
        lines.append(f"失败名单   : {', '.join(failed[:20])}{tail}")  # type: ignore[arg-type]
    lines.append("=" * 50)
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI 入口。

    Args:
        argv: 参数（``None`` 时读 ``sys.argv``）。

    Returns:
        int: 退出码。全部失败返回 1，否则 0。
    """
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    ap = argparse.ArgumentParser(description="财务数据增量更新（抓取 → parquet → 入库）")
    ap.add_argument("--codes", help="逗号分隔的股票代码")
    ap.add_argument("--limit", type=int, help="最多处理多少只")
    ap.add_argument("--pool", help="股票池名")
    ap.add_argument("--no-ingest", action="store_true")
    ap.add_argument("--sleep", type=float, default=DEFAULT_SLEEP)
    ap.add_argument("--batch-requests", type=int, default=BATCH_REQUESTS)
    ap.add_argument("--no-skip-fresh", action="store_true")
    ap.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    args = ap.parse_args(argv)

    codes = [c for c in args.codes.split(",")] if args.codes else None
    stats = update_finance(
        codes=codes,
        limit=args.limit,
        ingest=not args.no_ingest,
        sleep=args.sleep,
        pool=args.pool,
        batch_requests=args.batch_requests,
        skip_fresh=not args.no_skip_fresh,
        workers=args.workers,
    )
    print()
    print(summarize(stats, args.pool))
    return 0 if stats["ok"] > 0 else 1


__all__ = [
    "BATCH_PAUSE_RANGE",
    "BATCH_REQUESTS",
    "DEFAULT_RETRIES",
    "DEFAULT_SLEEP",
    "DEFAULT_WORKERS",
    "MAX_REPORT_AGE_DAYS",
    "PART_FILE_NAME",
    "REQUIRED_FINANCE_COLUMNS",
    "drop_all_na_columns",
    "fetch_finance",
    "fresh_cutoff",
    "incomplete_report_codes",
    "latest_finance_dates",
    "main",
    "partition_by_report_date",
    "select_pending",
    "summarize",
    "update_finance",
    "write_partitioned",
]
