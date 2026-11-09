"""参数扫描：全市场单 / 双均线网格 + 公平对照。

为什么需要「公平对照」
----------------------
纳指数据实际只有 11.9 年（新浪 ``^NDX`` 从 2015 起），而 A 股回测最长
35 年。拿「上市 0.34 年的新股」和「11.9 年纳指」比年化**毫无意义** ——
短样本的年化被少数几根 K 线放大，一只上市半年翻倍的股票年化上千。

所以报告里必须单独切出「回测年数 >= 纳指年数 − 2」的子集。实测这个
切分非常关键：全样本的「跑赢率」比公平子集高出几十个百分点，而那部分
差额**全部来自短样本**。

另一个陷阱：`时长分组` 里 ``<1年`` 那一档的跑赢率总是高得离谱。这不是
策略厉害，是数学必然 —— 年化 = (1+总收益)^(1/年数) − 1，年数趋于 0 时
年化趋于无穷。所以报告把这一档显式打出来，而不是藏在汇总里。
"""

from __future__ import annotations

import logging
import time
from collections import OrderedDict
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

#: 回测区间：全部历史。
START_DATE = "1990-01-01"
END_DATE = "2025-12-31"
#: 读库预热：250 日均线需要 250 个交易日，900 自然日足够。
WARMUP_DAYS = 900
#: 单均线周期。
SMA_PERIODS: tuple[int, ...] = (5, 10, 20, 30, 60, 120, 250)
#: 双均线组合（快线, 慢线）。
DMA_PAIRS: tuple[tuple[int, int], ...] = ((5, 20), (5, 60), (10, 20), (10, 30), (10, 60), (20, 60), (20, 120))
#: 并行进程数。
MAX_WORKERS = 20
#: 纳指的可用年数（新浪 ``^NDX`` 从 2015 起）。
NDX_YEARS = 11.9
#: 公平对照的容差：回测年数 >= NDX_YEARS - 这个值。
FAIR_YEARS_TOLERANCE = 1.9
#: 进程内行情缓存的条目上限。
CACHE_MAX = 32
#: 少于这么多根 bar 直接判「数据不足」（旧实现的内联阀值）。
MIN_BARS = 30
#: 结果行的固定键（含数值列，保证 DataFrame 列结构稳定）。
RESULT_COLUMNS: tuple[str, ...] = ("code", "label", "cagr", "total_return", "sharpe", "max_dd", "trades", "win_ratio", "years", "error")
#: 年数分档（用于暴露短样本假象）。
YEAR_BUCKETS: tuple[float, ...] = (0, 1, 2, 3, 5, 10, 100)
YEAR_BUCKET_LABELS: tuple[str, ...] = ("<1年", "1-2年", "2-3年", "3-5年", "5-10年", ">10年")

#: 汇总表列名（顺序固定，下游按名取）。
SUMMARY_AGGREGATES: OrderedDict[str, tuple[str, str]] = OrderedDict(
    [
        ("股票数", ("code", "count")),
        ("年化中位数", ("cagr", "median")),
        ("年化均值", ("cagr", "mean")),
        ("年化最大", ("cagr", "max")),
        ("夏普中位数", ("sharpe", "median")),
        ("最大回撤中位数", ("max_dd", "median")),
        ("交易次数中位数", ("trades", "median")),
    ]
)


def sma_label(period: int) -> str:
    """单均线组合的展示名。

    Args:
        period: 均线周期。

    Returns:
        str: 形如 ``SMA(20)``。
    """
    return f"SMA({period})"


def dma_label(short: int, long: int) -> str:
    """双均线组合的展示名。

    Args:
        short: 快线周期。
        long: 慢线周期。

    Returns:
        str: 形如 ``DMA(5,20)``。
    """
    return f"DMA({short},{long})"


def build_jobs() -> list[dict[str, Any]]:
    """列出全部参数组合。

    Returns:
        list[dict]: 每项含 ``label`` / ``kind`` / ``params``。

    Note:
        ``kind`` 用 ``"sma"`` / ``"dma"`` 而不是中文 —— 后面要用它拼策略名，
        中文匹配（``"单" in n``）在策略名改文案时会静默失配。

        校验在**构建时**就做（调用 :func:`pick_strategy_name`），而不是等
        14,000 个任务跑完才发现策略名找不到 —— 那时数据库里已经有 14,000 行
        一模一样的错误记录。
    """
    jobs: list[dict[str, Any]] = []
    for period in SMA_PERIODS:
        jobs.append({"label": sma_label(period), "kind": "sma", "params": {"period": period}})
    for short, long in DMA_PAIRS:
        jobs.append({"label": dma_label(short, long), "kind": "dma", "params": {"short_period": short, "long_period": long}})
    for job in jobs:
        pick_strategy_name(job["kind"])
    return jobs


def fair_subset(frame: pd.DataFrame, ndx_years: float = NDX_YEARS, tolerance: float = FAIR_YEARS_TOLERANCE) -> pd.DataFrame:
    """切出「回测年数与纳指同量级」的公平对照子集。

    Args:
        frame: 含 ``years`` 列的结果表。
        ndx_years: 纳指的可用年数。
        tolerance: 年数容差。

    Returns:
        pd.DataFrame: 子集；缺 ``years`` 列时返回空表。

    Note:
        **这一步不能省。** 全样本的「跑赢率」比公平子集高出几十个百分点，
        而那部分差额全部来自短样本 —— 一只上市半年翻倍的股票年化上千，
        当然「跑赢纳指」。
    """
    if "years" not in frame.columns or frame.empty:
        return pd.DataFrame()
    years = pd.to_numeric(frame["years"], errors="coerce")
    return frame[years >= (ndx_years - tolerance)].copy()


def summarize_by_label(frame: pd.DataFrame, ndx: float | None = None) -> pd.DataFrame:
    """按参数组合汇总（中位数 / 均值 / 最大 + 跑赢纳指比例）。

    Args:
        frame: 结果表，需含 ``label`` / ``code`` / ``cagr`` / ``sharpe`` /
            ``max_dd`` / ``trades``。
        ndx: 纳指年化；给了就加 ``跑赢纳指只数`` / ``跑赢纳指比例`` /
            ``纳指年化`` 三列。

    Returns:
        pd.DataFrame: 按 ``年化中位数`` 降序。

    Note:
        用**中位数**作主排序而不是均值 —— 年化分布的右尾极长（短样本的
        上千个百分点），均值会被少数极端值主导。
    """
    if frame.empty:
        return pd.DataFrame(columns=["label", *SUMMARY_AGGREGATES])
    agg = {name: pd.NamedAgg(column=col, aggfunc=fn) for name, (col, fn) in SUMMARY_AGGREGATES.items()}
    summary = frame.groupby("label").agg(**agg).reset_index()
    if ndx is not None and "beats_ndx" in frame.columns:
        beats = frame.groupby("label")["beats_ndx"].sum().rename("跑赢纳指只数")
        summary = summary.merge(beats, on="label", how="left")
        summary["跑赢纳指比例"] = summary["跑赢纳指只数"] / summary["股票数"]
        summary["纳指年化"] = float(ndx)
    return summary.sort_values("年化中位数", ascending=False).reset_index(drop=True)


def bucket_by_years(frame: pd.DataFrame) -> pd.DataFrame:
    """按回测年数分档统计跑赢率（暴露短样本假象）。

    Args:
        frame: 含 ``years`` / ``beats_ndx`` / ``cagr`` 的结果表。

    Returns:
        pd.DataFrame: 列 ``年数档`` / ``条数`` / ``跑赢率`` / ``年化中位数``。

    Note:
        ``<1年`` 那一档的跑赢率总是高得离谱。**这不是策略厉害，是数学必然**：
        年化 = ``(1+总收益)^(1/年数) − 1``，年数趋于 0 时年化趋于无穷。
        报告把这一档显式打出来，而不是藏在汇总里。
    """
    empty = pd.DataFrame(columns=["年数档", "条数", "跑赢率", "年化中位数"])
    if frame.empty or "years" not in frame.columns:
        return empty
    work = frame.copy()
    work["_years"] = pd.to_numeric(work["years"], errors="coerce")
    work = work[work["_years"].notna() & (work["_years"] >= 0)]
    if work.empty:
        return empty
    work["_bucket"] = pd.cut(work["_years"], list(YEAR_BUCKETS), labels=list(YEAR_BUCKET_LABELS))
    out = (
        work.groupby("_bucket", observed=True)
        .agg(条数=("code", "count"), 跑赢率=("beats_ndx", "mean"), 年化中位数=("cagr", "median"))
        .reset_index()
        .rename(columns={"_bucket": "年数档"})
    )
    out["年数档"] = out["年数档"].astype(str)
    return out


def annualize(total_return: float, years: float) -> float:
    """把总收益按年数年化。

    Args:
        total_return: 总收益率（``0.5`` 表示 +50%）。
        years: 年数。

    Returns:
        float: 年化收益率；``years <= 0`` 或总收益 <= -1 时 ``nan``。

    Note:
        这是 :func:`bucket_by_years` 想暴露的那个公式：
        ``(1+r)^(1/y) - 1``。``y`` 趋于 0 时结果趋于无穷 —— 这就是短样本
        年化虚高的数学根源。
    """
    if years is None or not np.isfinite(years) or years <= 0:
        return float("nan")
    if total_return <= -1.0:
        return float("-inf") if total_return < -1.0 else -1.0
    return float((1.0 + total_return) ** (1.0 / years) - 1.0)


def pick_strategy_name(kind: str) -> str:
    """按 ``kind`` 取策略名。

    Args:
        kind: ``"sma"`` 或 ``"dma"``。

    Returns:
        str: 策略注册表里的名字。

    Raises:
        KeyError: 注册表里没有对应策略。

    Note:
        **不能靠中文包含匹配**（旧实现写 ``"单" in n``）—— 策略名改文案时
        会静默失配，而失配的结果是「跑错策略」，数字看起来仍然正常。

        也不能「非 ``sma`` 即双均线」—— 拼错 ``kind``（``"macd_cross"``）
        会被当成双均线静默跑起来。
    """
    from quant1.strategy.runner import available_strategies

    if kind not in ("sma", "dma"):
        raise KeyError(f"未知 kind {kind!r}，只支持 'sma' / 'dma'")
    names = list(available_strategies())
    want = "单均线" if kind == "sma" else "双均线"
    for name in names:
        if want in name:
            return name
    raise KeyError(f"策略注册表里找不到 {kind!r} 对应的策略（期望名字含 {want!r}）；现有：{names}")


def write_workbook(
    out: Path,
    summary: pd.DataFrame,
    all_rows: pd.DataFrame,
    errors: pd.DataFrame,
    fair: pd.DataFrame,
    fair_summary: pd.DataFrame,
) -> Path:
    """把各表写进一个 xlsx（每个非空表一个 sheet）。

    Args:
        out: 输出路径。
        summary: 全样本汇总。
        all_rows: 全部成功记录。
        errors: 失败记录。
        fair: 公平对照子集。
        fair_summary: 公平对照汇总。

    Returns:
        Path: 实际写入路径。
    """
    out.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(out, engine="openpyxl") as writer:
        summary.to_excel(writer, sheet_name="Summary", index=False)
        if not fair_summary.empty:
            fair_summary.to_excel(writer, sheet_name="FairCompare_ge10y", index=False)
            fair.sort_values("cagr", ascending=False).to_excel(writer, sheet_name="FairCompare_All", index=False)
        if not all_rows.empty:
            all_rows.sort_values(["code", "label"]).to_excel(writer, sheet_name="All", index=False)
        beats = all_rows[all_rows["beats_ndx"] == True] if "beats_ndx" in all_rows.columns else pd.DataFrame()  # noqa: E712
        if not beats.empty:
            beats.sort_values("cagr", ascending=False).to_excel(writer, sheet_name="BeatsNDX", index=False)
        if not errors.empty:
            errors.to_excel(writer, sheet_name="Errors", index=False)
    logger.info("已写入 %s", out)
    return out


# --------------------------------------------------------------------------
# 进程池
# --------------------------------------------------------------------------

_G: dict[str, Any] = {"db": "", "cache": OrderedDict(), "start": START_DATE, "end": END_DATE}


def init_worker(db_path: str, start: str, end: str) -> None:
    """进程池初始化：记录库路径与区间。

    Args:
        db_path: DuckDB 路径。
        start: 回测起始日。
        end: 回测结束日。
    """
    _G["db"] = db_path
    _G["start"] = start
    _G["end"] = end
    _G["cache"] = OrderedDict()


def load_code(code: str) -> pd.DataFrame | None:
    """按需读入单只股票的行情（含预热窗口），进程内 FIFO 缓存。

    Args:
        code: 6 位代码。

    Returns:
        pd.DataFrame | None: 行情；无数据时 ``None``。

    Note:
        **缓存用 ``OrderedDict`` 做 FIFO**，任务按 code 排序提交，淘汰最老的
        不会命中正在跑的股票。旧的 ``dict.pop(next(iter(cache)))`` 依赖
        「插入序 = 迭代序」这一实现细节，在 Python 3.7+ 成立但不是契约。

        **不能写成 ``with get_readonly_connection(...)``** —— 那个连接是
        线程本地长生命周期的，退出上下文会 ``close()``，之后同线程再取到的
        是已关闭的连接（实测 ``Connection already closed!``）。
    """
    cached = _G["cache"].get(code)
    if cached is not None:
        _G["cache"].move_to_end(code)
        return cached
    from quant1.data.database import connect, fetch_frame

    warm = (pd.Timestamp(_G["start"]) - pd.Timedelta(days=WARMUP_DAYS)).strftime("%Y-%m-%d")
    con = connect(_G["db"], read_only=True)
    frame = fetch_frame(
        con,
        """
        SELECT * FROM stocks_data_all
        WHERE code = ? AND date BETWEEN CAST(? AS DATE) AND CAST(? AS DATE)
        ORDER BY date
        """,
        [code, warm, _G["end"]],
    )
    if frame.empty:
        return None
    frame["date"] = pd.to_datetime(frame["date"])
    cache: OrderedDict = _G["cache"]
    if len(cache) >= CACHE_MAX:
        cache.popitem(last=False)
    cache[code] = frame
    return frame


def empty_result(code: str, label: str) -> dict[str, Any]:
    """结果行的「空」骨架。

    Args:
        code: 股票代码。
        label: 参数组合名。

    Returns:
        dict: 数值列全 ``None``、``error`` 为空串。

    Note:
        键集合必须覆盖 :data:`RESULT_COLUMNS`。全部任务都失败时，
        ``pd.DataFrame(rows)`` 的列就来自这里 —— 少了 ``cagr`` 列，
        下游 ``ok["cagr"]`` 会直接 KeyError。
    """
    return dict.fromkeys(RESULT_COLUMNS, None) | {"code": code, "label": label, "error": ""}


def run_one(args: tuple[str, dict[str, Any]]) -> dict[str, Any]:
    """跑单只股票 × 单个参数组合。

    Args:
        args: ``(code, job)``。

    Returns:
        dict: 结果行；数据不足或回测报错时数值列为 ``None`` 且带 ``error``。

    Note:
        **出错也返回一行**（带 ``error``），而不是 ``None`` —— 调用方靠它
        统计失败率。返回 ``None`` 会让「失败 100 次」看起来像「只跑了 0 次」。

        **返回的 dict 键集合固定**（用 :func:`empty_result` 垫底）—— 否则
        全部失败时 ``pd.DataFrame(rows)`` 里根本没有 ``cagr`` 列，
        下游 ``ok["cagr"]`` 直接 KeyError。
    """
    code, job = args
    out = empty_result(code, job["label"])
    try:
        frame = load_code(code)
    except Exception as exc:  # noqa: BLE001 - 读库失败不该中断整批
        out["error"] = f"读库失败 {type(exc).__name__}: {exc}"[:200]
        return out
    if frame is None or len(frame) < MIN_BARS:
        out["error"] = "数据不足"
        return out
    from quant1.strategy.runner import run_backtest

    try:
        name = pick_strategy_name(job["kind"])
        res = run_backtest(code=code, strategy_name=name, params=job["params"], start_date=START_DATE, end_date=END_DATE, bench=None, frame=frame)
    except Exception as exc:  # noqa: BLE001 - 单只失败不影响整批
        out["error"] = f"{type(exc).__name__}: {exc}"[:200]
        return out
    m = res.metrics
    out.update(
        {
            "cagr": m.get("strategy_cagr"),
            "total_return": m.get("strategy_return"),
            "sharpe": m.get("strategy_sharpe"),
            "max_dd": m.get("strategy_max_dd"),
            "trades": m.get("tot_trades"),
            "win_ratio": m.get("win_ratio"),
            "years": m.get("duration_years"),
        }
    )
    return out


def scan(
    codes: Sequence[str],
    jobs: Sequence[dict[str, Any]],
    workers: int = MAX_WORKERS,
    db_path: str | None = None,
    progress_every: int = 500,
) -> list[dict[str, Any]]:
    """并发跑完整网格。

    Args:
        codes: 股票代码。
        jobs: :func:`build_jobs` 的输出。
        workers: 并行进程数。
        db_path: 数据库路径。
        progress_every: 每多少条打一次进度。

    Returns:
        list[dict]: 全部结果行（含失败行）。
    """
    from quant1.data.database import database_path

    path = db_path or database_path(None)
    tasks = [(code, job) for code in codes for job in jobs]
    rows: list[dict[str, Any]] = []
    done = 0
    with ProcessPoolExecutor(max_workers=max(1, int(workers)), initializer=init_worker, initargs=(path, START_DATE, END_DATE)) as pool:
        futures = [pool.submit(run_one, task) for task in tasks]
        for fut in as_completed(futures):
            rows.append(fut.result())
            done += 1
            if progress_every and done % progress_every == 0:
                logger.info("进度 %d/%d（%.0f%%）", done, len(tasks), done / len(tasks) * 100)
    return rows


def render_console(
    summary: pd.DataFrame,
    fair: pd.DataFrame,
    fair_summary: pd.DataFrame,
    buckets: pd.DataFrame,
    ndx: float | None,
    n_codes: int,
    n_jobs: int,
) -> str:
    """渲染控制台结论。

    Args:
        summary: 全样本汇总。
        fair: 公平对照子集。
        fair_summary: 公平对照汇总。
        buckets: 年数分档统计。
        ndx: 纳指年化。
        n_codes: 股票数。
        n_jobs: 组合数。

    Returns:
        str: 可直接 ``print`` 的文本。
    """
    lines = ["=" * 72, f"参数组合 {n_jobs} 个 × 股票 {n_codes} 只 = {n_jobs * n_codes} 次回测"]
    if ndx is None:
        lines.append("未取到纳指基准，只输出年化统计")
        lines.append("=" * 72)
        return "\n".join(lines)

    n_ok = int(summary["股票数"].sum()) if not summary.empty else 0
    n_beat = int(summary["跑赢纳指只数"].sum()) if "跑赢纳指只数" in summary.columns else 0
    lines.append(f"纳指(^NDX) 年化：{ndx * 100:.2f}%")
    lines.append(f"跑赢纳指的（股票, 组合）：{n_beat} / {n_ok} = {(n_beat / n_ok * 100) if n_ok else float('nan'):.2f}%")
    lines.append("")
    lines.append("按组合统计（跑赢纳指的只数）：")
    for _, row in summary.iterrows():
        lines.append(
            f"  {row['label']:>14}  中位年化 {row['年化中位数'] * 100:>7.2f}%   "
            f"跑赢 {int(row['跑赢纳指只数']):>4}/{int(row['股票数'])} ({row['跑赢纳指比例'] * 100:>5.1f}%)"
        )

    if not fair.empty:
        lines.append("")
        lines.append(f"公平对照（只保留回测年数 >= {NDX_YEARS - FAIR_YEARS_TOLERANCE:.1f} 年，与纳指 {NDX_YEARS} 年同量级）：")
        lines.append(f"  记录 {len(fair)} 条 / 股票 {fair['code'].nunique()} 只")
        n_fair = len(fair)
        n_beat_fair = int(fair["beats_ndx"].sum())
        lines.append(f"  跑赢纳指：{n_beat_fair} / {n_fair} = {(n_beat_fair / n_fair * 100) if n_fair else float('nan'):.2f}%")
    if not buckets.empty:
        lines.append("")
        lines.append("  按回测年数分组（看短样本假象有多严重）：")
        for _, row in buckets.iterrows():
            rate = float(row["跑赢率"]) * 100 if np.isfinite(row["跑赢率"]) else float("nan")
            med = float(row["年化中位数"]) * 100 if np.isfinite(row["年化中位数"]) else float("nan")
            lines.append(f"    {row['年数档']:>7}: {int(row['条数']):>6} 条，跑赢率 {rate:>5.2f}%，中位年化 {med:>6.2f}%")
    lines.append("=" * 72)
    del fair_summary
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """入口。

    Args:
        argv: 命令行参数。

    Returns:
        int: 进程退出码。
    """
    import argparse

    from quant1.data.database import database_path

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    ap = argparse.ArgumentParser(description="全市场单/双均线参数扫描")
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 只股票（0 = 全量）")
    ap.add_argument("--workers", type=int, default=MAX_WORKERS)
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args(argv)

    t0 = time.time()
    codes = load_tradable_codes(args.limit, db_path=database_path(None))
    logger.info("共 %d 只股票，耗时 %.1fs", len(codes), time.time() - t0)
    jobs = build_jobs()
    logger.info("共 %d 只股票 × %d 组合 = %d 次回测", len(codes), len(jobs), len(codes) * len(jobs))

    rows = scan(codes, jobs, workers=args.workers, db_path=database_path(None))
    frame = pd.DataFrame(rows)
    errors = frame[frame["error"].astype(bool)] if "error" in frame.columns else pd.DataFrame()
    ok = frame[~frame["error"].astype(bool)].copy() if "error" in frame.columns else frame
    logger.info("完成 %d 条，其中失败 %d 条，耗时 %.1fs", len(frame), len(errors), time.time() - t0)

    ndx = ndx_cagr(START_DATE, END_DATE)
    if ndx is not None:
        logger.info("纳指(^NDX) 年化 %.2f%%", ndx * 100)
        ok["beats_ndx"] = pd.to_numeric(ok["cagr"], errors="coerce") > ndx
    else:
        ok["beats_ndx"] = pd.NA

    summary = summarize_by_label(ok, ndx)
    fair = fair_subset(ok)
    fair_summary = summarize_by_label(fair, ndx)
    buckets = bucket_by_years(ok)

    out = Path(args.out) if args.out else Path("outputs") / f"param_sweep_{datetime.now():%Y%m%d_%H%M%S}.xlsx"
    write_workbook(out, summary, ok, errors, fair, fair_summary)
    print()
    print(render_console(summary, fair, fair_summary, buckets, ndx, len(codes), len(jobs)))
    return 0


def load_tradable_codes(limit: int = 0, db_path: str | None = None) -> list[str]:
    """取区间内有数据的股票代码。

    Args:
        limit: 最多取多少只（0 = 全部）。
        db_path: 数据库路径。

    Returns:
        list[str]: 升序代码。
    """
    from quant1.data.database import connect

    con = connect(db_path, read_only=True)
    rows = con.execute("SELECT DISTINCT code FROM stocks_data_all WHERE date <= CAST(? AS DATE) ORDER BY code", [END_DATE]).fetchall()
    codes = [str(r[0]).zfill(6) for r in rows]
    return codes[: int(limit)] if limit else codes


def ndx_cagr(start: str, end: str) -> float | None:
    """取纳指（``^NDX``）在指定区间的年化收益率。

    Args:
        start: 起始日期。
        end: 结束日期。

    Returns:
        float | None: 年化；取不到时 ``None``。

    Note:
        纳指只用于**对照**，不进策略库 —— 它是基准不是候选。取不到时
        调用方应显式说「未取到纳指基准」而不是静默用 0 代替。
    """
    from quant1.data.index_source import ndx_cagr as _impl

    return _impl(start, end)


def ndx_series(start: str, end: str) -> pd.Series | None:
    """取纳指收盘价序列。

    Args:
        start: 起始日期。
        end: 结束日期。

    Returns:
        pd.Series | None: 序列；取不到时 ``None``。

    Note:
        委托给 :mod:`quant1.data.index_source`。**不要用
        ``bench/纳指100.parquet``** —— 那是场内 ETF 513100 的人民币行情，
        含汇率与折溢价，与「纳指指数年化」不是一回事。
    """
    from quant1.data.index_source import ndx_series as _impl

    return _impl(start, end)


__all__ = [
    "CACHE_MAX",
    "DMA_PAIRS",
    "END_DATE",
    "FAIR_YEARS_TOLERANCE",
    "MAX_WORKERS",
    "MIN_BARS",
    "NDX_YEARS",
    "RESULT_COLUMNS",
    "SMA_PERIODS",
    "START_DATE",
    "SUMMARY_AGGREGATES",
    "WARMUP_DAYS",
    "YEAR_BUCKETS",
    "YEAR_BUCKET_LABELS",
    "annualize",
    "bucket_by_years",
    "build_jobs",
    "dma_label",
    "empty_result",
    "fair_subset",
    "init_worker",
    "load_code",
    "load_tradable_codes",
    "main",
    "ndx_cagr",
    "ndx_series",
    "pick_strategy_name",
    "render_console",
    "run_one",
    "scan",
    "sma_label",
    "summarize_by_label",
    "write_workbook",
]
