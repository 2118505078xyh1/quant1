"""粗筛池上的因子研究：IC/ICIR 表 + 置信区间 + 冗余对 + 数据补缺。

为什么把这些合成一个模块
------------------------
旧项目有 4 个独立脚本（``ic_on_screen`` 314 / ``backfill_gap`` 222 /
``clean_outputs`` 89 / ``export_strategy_library`` 115），共 740 行。它们的
共同点是「**围绕粗筛池做的一次性动作**」：

* ``ic_on_screen`` —— 粗筛 → 造因子 → 算 IC → 落库；
* ``backfill_gap`` —— 补上「行业映射里有、行情库里没有」的代码；
* ``clean_outputs`` —— 清理输出目录；
* ``export_strategy_library`` —— 把策略库渲染成 markdown。

合并的理由不是省行数，而是**它们共享同一套前置**：都要先解析日期、都要
先确认库的状态。合并后这些前置只有一份。

IC 粗筛的三个统计陷阱
---------------------
1. **``CI_显著`` 只回答「IC 与 0 有区别」，不回答「比其他因子强」。**
   比较两个因子要用配对自助法 —— 区间重叠不代表无差异，这是统计学的
   经典陷阱（两个都显著为正的因子完全可能没有差别）。
2. **重叠窗口下 IC_IR 不能当 t 统计量。** ``step=1`` 时相邻 IC 高度自相关，
   ``IC_IR`` 只是一个稳定的「均值 / 离散度」比率。
3. **冗余相关矩阵必须逐日截面算完再平均。** 把整个长表混在一起算会把
   「不同股票之间的水平差异」当成相关性，得到的数字没有意义。
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

#: IC 粗筛的默认区间与频率。
DEFAULT_START = "2024-01-01"
DEFAULT_FREQ = 5
#: 判定冗余的默认 ``|ρ|`` 阈值。
DEFAULT_CORR_THRESHOLD = 0.7
#: 冗余矩阵默认采样多少个交易日。
DEFAULT_CORR_SAMPLE_DATES = 60
#: 行情源能抓的代码前缀（北交所无行情来源）。
SUPPORTED_PREFIXES: tuple[str, ...] = ("00", "30", "60", "68")
#: 补缺每批只数。
#:
#: 300 只 × 0.6s/只 ÷ 6 并发 ≈ 30s 抓取 + 入库时间，落在「被打断也只损失
#: 几十秒」的量级。
DEFAULT_BATCH = 300
#: 清理输出目录时的默认后缀。
DEFAULT_SUFFIXES: tuple[str, ...] = ("*.xlsx", "*.html", "*.png", "*.txt")


# --------------------------------------------------------------------------
# IC 粗筛
# --------------------------------------------------------------------------


def compute_ic(
    start: str,
    end: str,
    top_n: int | None = 2000,
    pe_min: float | None = 0.0,
    pe_max: float | None = 30.0,
    freq: int = DEFAULT_FREQ,
    step: int = 1,
    include_alphas: bool = True,
    include_zoo: bool = False,
    progress: bool = True,
    with_ci: bool = False,
    n_boot: int = 2000,
    with_redundancy: bool = True,
    corr_threshold: float = DEFAULT_CORR_THRESHOLD,
    db_path: str | None = None,
) -> pd.DataFrame:
    """粗筛 → 构造因子 → 算 IC/ICIR 表。

    Args:
        start: 起始日期。
        end: 结束日期。
        top_n: 每日市值前 N 名；``None`` 不限。
        pe_min: PE 下限（不含）。
        pe_max: PE 上限（**含**）。
        freq: 前向收益窗口（交易日）。
        step: 调仓点间隔；``1`` 为逐日重叠。
        include_alphas: 是否把 101 个 Formulaic Alphas 也算进来。
        include_zoo: 是否把经典因子（价值 / 质量 / 成长 / 动量 / 波动 /
            流动性）也算进来。它们比 101 个论文 alpha 更贴近 A 股实务
            （EP/BP/动量是经典异象）。默认 ``False`` 因为要多读 ``PEG`` /
            ``NP_TTM`` / ``ROA`` 等财务列，而多数库没有。
        progress: 是否打印分阶段耗时。
        with_ci: 是否附加块自助法置信区间列。
        n_boot: 自助法重采样次数。
        with_redundancy: 是否顺带算因子**截面秩相关矩阵**并找出高相关对。
            多因子合成前必须知道哪些因子在讲同一件事 —— 实测
            ``ma20``/``bbic`` 秩相关 +0.94、``Alpha#5``/``Alpha#41`` −0.999，
            把它们当独立因子会严重高估分散效果。
        corr_threshold: 判定冗余的 ``|ρ|`` 阈值。
        db_path: 数据库路径。

    Returns:
        pd.DataFrame: ``factor_ic_table`` 的输出（每因子一行）；
        ``with_ci=True`` 时在右侧追加置信区间列。
        ``attrs["redundant"]`` 与 ``attrs["corr_threshold"]`` 携带冗余信息。

    Raises:
        ValueError: 粗筛后无数据。

    Note:
        **``CI_显著`` 只回答「IC 与 0 有区别」，不回答「比其他因子强」。**
        比较两个因子要用配对自助法 —— 区间重叠不代表无差异。
    """
    from quant1.data.screen import screened_long_frame
    from quant1.factors import dashboard as fd
    from quant1.factors.dashboard_specs import default_factor_specs, spec_columns

    specs = default_factor_specs(include_alphas=include_alphas, include_zoo=include_zoo)
    # 需要读哪些列由因子定义决定 —— 不在本脚本里硬编码。
    needed = spec_columns(specs)

    t0 = time.perf_counter()
    frame = screened_long_frame(start, end, top_n=top_n, pe_min=pe_min, pe_max=pe_max, extra_columns=needed, db_path=db_path)
    if frame.empty:
        raise ValueError(f"{start}~{end} 粗筛后无数据：检查日期区间或粗筛条件")
    if progress:
        per_day = frame.groupby("date").size()
        logger.info(
            "① 粗筛取数 %.1fs：%d 行 / %d 只 / %d 日（每日中位 %d 只）",
            time.perf_counter() - t0,
            len(frame),
            frame["code"].nunique(),
            frame["date"].nunique(),
            int(per_day.median()),
        )

    t1 = time.perf_counter()
    built = fd.build_factor_dataframe(frame, specs, db_path=db_path)
    if progress:
        usable = [s.key for s in specs if s.key in built.columns and built[s.key].notna().any()]
        logger.info("② 构造 %d 个因子 %.1fs：有值 %d 个", len(specs), time.perf_counter() - t1, len(usable))

    t2 = time.perf_counter()
    result = fd.factor_ic_table(built, specs, freq=freq, step=step, end_date=end, return_series=with_ci)
    if progress:
        logger.info("③ IC/ICIR（freq=%d, step=%d）%.1fs", freq, step, time.perf_counter() - t2)

    if with_ci:
        table, series = result
        from quant1.factors.ic_confidence import ic_confidence_table

        t3 = time.perf_counter()
        ci = ic_confidence_table(series, freq=freq, n_boot=n_boot).rename(columns={"IC": "_ci_IC", "显著": "CI_显著", "n": "CI_n", "IC_IR": "_ci_IR"})
        # 只带置信区间相关的列，其余仍以 factor_ic_table 为准（它还有方向 /
        # 有效性 / 稳定性）。
        table = table.merge(ci[["factor", "CI_low", "CI_high", "CI_width", "CI_显著"]], on="factor", how="left")
        if progress:
            significant = int(table["CI_显著"].fillna(False).sum())
            logger.info("④ 块自助法置信区间 %.1fs：%d/%d 个因子与 0 有显著区别", time.perf_counter() - t3, significant, len(table))
    else:
        table = result

    if with_redundancy:
        t4 = time.perf_counter()
        corr = fd.factor_correlation(built, specs, sample_dates=DEFAULT_CORR_SAMPLE_DATES)
        redundant = fd.find_redundant_factors(corr, threshold=corr_threshold)
        if progress:
            logger.info("⑤ 因子冗余（|ρ|>%.2f）%.1fs：%d 组", corr_threshold, time.perf_counter() - t4, len(redundant))
        table.attrs["redundant"] = redundant
        table.attrs["corr_threshold"] = corr_threshold

    del built, frame  # 及早释放：全市场 16 年的长表是 GB 级
    return table


def summarize_ic(table: pd.DataFrame, top: int = 20, with_ci: bool = False) -> str:
    """把 IC 表整理成可读文本（按 ``|IC|`` 降序取前 ``top`` 个）。

    Args:
        table: :func:`compute_ic` 的返回值。
        top: 显示多少个。
        with_ci: 表里是否有 ``CI_low`` / ``CI_high`` / ``CI_显著`` 列。

    Returns:
        str: 多行文本。
    """
    if not isinstance(table, pd.DataFrame) or table.empty:
        return "(空表)"
    ranked = table.assign(_abs=table["IC"].abs()).sort_values("_abs", ascending=False).head(top)
    lines: list[str] = []

    def _num(value, fmt: str) -> str:
        """``NaN`` 显示为 ``-``。"""
        return "-" if pd.isna(value) else format(value, fmt)

    if with_ci and "CI_low" in ranked.columns:
        lines.append(f"{'因子':<8}{'IC':>9}{'95% CI':>20}{'显著':>6}{'IC_IR':>8}{'n':>7}")
        for _, row in ranked.iterrows():
            lo, hi = row.get("CI_low"), row.get("CI_high")
            ci_text = "-" if pd.isna(lo) or pd.isna(hi) else f"[{lo:+.4f}, {hi:+.4f}]"
            sig = "是" if bool(row.get("CI_显著") is True) else "否"
            lines.append(
                f"{str(row['factor']):<8}{_num(row['IC'], '+.4f'):>9}{ci_text:>20}{sig:>6}"
                f"{_num(row['IC_IR'], '+.3f'):>8}{int(row['n_periods']):>7}"
            )
        lines.append("")
        lines.append("注：显著 = 95% 区间不含 0（与「IC=0」有区别），不代表比其他因子强。")
        lines.append("    区间重叠 ≠ 无差异；比较两个因子请用 paired_difference_ci。")
        return "\n".join(lines)

    lines.append(f"{'因子':<8}{'IC':>10}{'IC_IR':>9}{'IC>0':>8}{'n':>7}  {'有效性':<6}{'稳定性'}")
    for _, row in ranked.iterrows():
        lines.append(
            f"{str(row['factor']):<8}{_num(row['IC'], '+.4f'):>10}{_num(row['IC_IR'], '+.3f'):>9}"
            f"{_num(row['IC>0占比'], '.2f'):>8}{int(row['n_periods']):>7}  {str(row['有效性']):<6}{row['稳定性']}"
        )
    return "\n".join(lines)


def short_name(name) -> str:
    """把因子名显示成统一编号。

    Args:
        name: 因子名。

    Returns:
        str: 统一编号；查不到时返回原字符串。
    """
    from quant1.factors.registry import migrate_name

    return migrate_name(str(name)) or str(name)


# --------------------------------------------------------------------------
# 数据补缺
# --------------------------------------------------------------------------


def gap_codes(db_path: str | None = None) -> list[str]:
    """列出「行业映射里有、行情库里没有」的代码。

    Args:
        db_path: 数据库路径。

    Returns:
        list[str]: 升序代码列表（**含**北交所代码，由调用方决定是否过滤）。
    """
    from quant1.data.database import connect

    con = connect(db_path, read_only=True)
    rows = con.execute("""
        SELECT DISTINCT code FROM industry_map
        WHERE code NOT IN (SELECT DISTINCT code FROM stocks_data_all)
        ORDER BY code
        """).fetchall()
    return [str(r[0]).zfill(6) for r in rows]


def supported_codes(codes: Sequence[str]) -> list[str]:
    """筛出行情源能抓的代码，剔除北交所等无行情来源的代码。

    Args:
        codes: 候选代码。

    Returns:
        list[str]: 前缀在 :data:`SUPPORTED_PREFIXES` 里的代码，保持原顺序。
    """
    return [c for c in codes if c.startswith(SUPPORTED_PREFIXES)]


def backfill_batch(codes: Sequence[str], with_finance: bool = True, workers: int = 6, db_path: str | None = None) -> dict:
    """抓一批股票（行情 + 财务）并重建大表。

    走既有链路 ``update_quotes`` / ``update_finance`` / ``create_big_table``，
    不另造一套抓取逻辑 —— 这些股票和普通股票用的是同一个接口。

    Args:
        codes: 本批要抓的代码。
        with_finance: 是否同时抓财务。默认 ``True``，关掉会让这些股票在大表里
            静默消失（大表是行情 join 财务，缺财务就没有衍生列）。
        workers: 并发线程数。
        db_path: 数据库路径。

    Returns:
        dict: ``{"requested", "quotes", "finance", "ingested", "big_table",
        "failed"}``。

    Note:
        **每写一步之前都要放掉只读连接。** DuckDB 不允许同一进程内以不同
        配置（``read_only=True`` vs ``False``）同时打开同一个库 —— 而
        ``update_quotes`` 内部的 ``latest_dates`` 会留下一条线程本地只读
        连接（按设计不关闭）。不释放就会在**全部抓完之后**才抛
        ``ConnectionException``，白跑一趟。

        **``skip_fresh=False`` 是必需的。** 这些代码从没入库过，
        「已最新」判定会把它们当「不用抓」跳过 —— 因为 ``latest_finance_dates``
        里没有它们的记录，而那个分支的默认行为是「不在库里 = 全新 = 抓最新
        一期」。听起来对，但实测会漏掉 2021 年之前的历史期次。
    """
    from quant1.data.database import close_readonly
    from quant1.data.finance_pipeline import update_finance
    from quant1.data.pipeline import update_quotes

    codes = [str(c).zfill(6) for c in codes]
    if not codes:
        return {"requested": 0, "quotes": {}, "finance": {}, "ingested": 0, "big_table": {}, "failed": []}

    close_readonly(db_path)
    quotes = update_quotes(codes=codes, workers=workers, allow_intraday=True, ingest=True, db_path=db_path)
    failed = list(quotes.get("failed_codes", []))
    ok_codes = [c for c in codes if c not in set(failed)]
    if not ok_codes:
        return {"requested": len(codes), "quotes": quotes, "finance": {}, "ingested": 0, "big_table": {}, "failed": failed}

    finance: dict = {}
    if with_finance:
        close_readonly(db_path)
        finance = update_finance(codes=ok_codes, workers=workers, skip_fresh=False, db_path=db_path)

    close_readonly(db_path)
    big = _rebuild_big(ok_codes, db_path)
    return {
        "requested": len(codes),
        "quotes": quotes,
        "finance": finance,
        "ingested": quotes.get("ingested", 0),
        "big_table": big,
        "failed": failed,
    }


def _rebuild_big(codes: Sequence[str], db_path: str | None) -> dict:
    """重建指定代码的大表行。"""
    from quant1.data.big_table import create_big_table

    try:
        return create_big_table(list(codes))
    except Exception as exc:  # noqa: BLE001 - 大表失败不该让已入库的行情白费
        logger.warning("重建大表失败：%s: %s", type(exc).__name__, exc)
        return {}


# --------------------------------------------------------------------------
# 输出清理 / 策略库导出
# --------------------------------------------------------------------------


def clean_directory(directory: Path, suffixes: Sequence[str] | None = None, dry_run: bool = False) -> int:
    """删除指定目录下匹配后缀的文件（不递归子目录）。

    Args:
        directory: 目标目录。
        suffixes: glob 后缀列表。
        dry_run: 为 ``True`` 时只打印将要删除的文件。

    Returns:
        int: 删除（或将要删除）的文件数。

    Raises:
        NotADirectoryError: ``directory`` 不存在或不是目录。

    Note:
        **不递归子目录** —— 输出目录下的子目录可能是别的任务的产物，递归删
        会误伤。只清理本层。
    """
    if not directory.is_dir():
        raise NotADirectoryError(f"目录不存在：{directory}")
    patterns = list(suffixes) if suffixes else list(DEFAULT_SUFFIXES)
    removed = 0
    for pattern in patterns:
        for file in sorted(directory.glob(pattern)):
            if not file.is_file():
                continue
            removed += 1
            if dry_run:
                logger.info("[dry-run] 将删除 %s", file)
            else:
                file.unlink()
                logger.info("已删除 %s", file)
    return removed


#: 策略库 markdown 的固定表头。
LIBRARY_HEADER = """# 策略库 —— 综合最好的 10 个策略

> **自动生成，请勿手改**：由 `quant1/metrics/strategy_library.py` 维护。
> 重生成：`python -m quant1.scripts.screen export-library`
> 数据源：`outputs/strategy_library/library.json`（JSON 才是权威，本文件是渲染结果）。
>
> **排序规则**：`score = 0.45*夏普 + 0.25*卡玛 + 0.20*年化 + 0.10*回撤`
> （各项归一化到 [0,1]；夏普以 2.0 为满分线、年化 20%、回撤 40%）。
> **不用纯夏普排序**：夏普对低频高波动策略有利，会把「一年涨 80%、其余年份
> 横盘」排到前面；卡玛（CAGR/|MaxDD|）能惩罚这种形态。
"""


def export_library(output: str | Path, root: str | Path | None = None) -> Path:
    """把策略库渲染成 markdown 文件。

    Args:
        output: 输出路径。
        root: 策略库根目录（``None`` 用默认）。

    Returns:
        Path: 实际写入的路径。

    Note:
        **JSON 才是权威，markdown 是渲染结果。** 手改 markdown 会在下次
        重生成时被覆盖 —— 所以文件头有明确警告。
    """
    from quant1.metrics.strategy_library import load_entries, render_markdown

    # ``render_markdown(root, top)`` **自己读库** —— 不要先 ``load_entries``
    # 再传进去：它收的是 ``root`` 不是 DataFrame，传 DataFrame 会得到
    # ``ValueError: The truth value of a DataFrame is ambiguous``，
    # 而报错点在内层 ``library_path`` 的 ``root or default_root()`` 上，
    # 完全看不出是「参数类型错了」。
    root_arg = None if root is None else str(root)
    body = render_markdown(root=root_arg)
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(LIBRARY_HEADER + "\n" + body, encoding="utf-8")
    logger.info("已写入 %s（%d 个策略）", path, len(load_entries(root=root_arg)))
    return path


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def _cmd_ic(argv: Sequence[str] | None) -> int:
    """``ic`` 子命令。"""
    import argparse

    from quant1.data.screen import resolve_screen_date
    from quant1.factors.store import save_ic_table, save_redundant_pairs

    ap = argparse.ArgumentParser(description="粗筛池上的因子 IC/ICIR")
    ap.add_argument("--start", default=DEFAULT_START)
    ap.add_argument("--end", default=None, help="缺省取库内最后完整交易日")
    ap.add_argument("--top-n", type=int, default=2000, help="每日市值前 N 名；-1 表示不限")
    ap.add_argument("--pe-min", type=float, default=0.0, help="PE 下限（不含）；-1 表示不限")
    ap.add_argument("--pe-max", type=float, default=30.0, help="PE 上限（含）；-1 表示不限")
    ap.add_argument("--freq", type=int, default=DEFAULT_FREQ)
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--no-alphas", action="store_true")
    ap.add_argument("--zoo", action="store_true")
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--out", default=None, help="导出 Excel 路径")
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--ci", action="store_true", help="附加块自助法置信区间")
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args(argv)

    end = args.end or resolve_screen_date()
    if end is None:
        print("没有可用的完整交易日")
        return 1
    top_n = None if args.top_n < 0 else args.top_n
    pe_min = None if args.pe_min < 0 else args.pe_min
    pe_max = None if args.pe_max < 0 else args.pe_max

    table = compute_ic(
        args.start,
        end,
        top_n=top_n,
        pe_min=pe_min,
        pe_max=pe_max,
        freq=args.freq,
        step=args.step,
        include_alphas=not args.no_alphas,
        include_zoo=args.zoo,
        with_ci=args.ci,
        n_boot=args.n_boot,
    )

    print()
    print(f"区间 {args.start} ~ {end}，freq={args.freq}，step={args.step}")
    print(f"共 {len(table)} 个因子")
    print()
    print(summarize_ic(table, top=args.top, with_ci=args.ci))

    if args.out:
        table.to_excel(args.out, index=False, sheet_name="IC")
        print(f"\n已导出 -> {args.out}")

    if not args.no_save:
        written = save_ic_table(table, start=args.start, end=end, freq=args.freq, step=args.step, top_n=top_n, pe_min=pe_min, pe_max=pe_max)
        print(f"\n已写入 factor_ic_report：{written} 行")
        redundant = table.attrs.get("redundant") or []
        if redundant:
            n_red = save_redundant_pairs(
                redundant,
                start=args.start,
                end=end,
                threshold=float(table.attrs.get("corr_threshold", DEFAULT_CORR_THRESHOLD)),
                sample_dates=DEFAULT_CORR_SAMPLE_DATES,
            )
            print(f"已写入 factor_redundancy：{n_red} 组高相关因子对")
            print("\n高相关因子对（|ρ| 最大 10 组）—— 多因子合成前需先处理：")
            for keep, drop, value in sorted(redundant, key=lambda x: -abs(x[2]))[:10]:
                print(f"  保留 {short_name(keep):<8} 剔除 {short_name(drop):<8} ρ={value:+.3f}")
    return 0


def _cmd_backfill(argv: Sequence[str] | None) -> int:
    """``backfill`` 子命令。"""
    import argparse

    ap = argparse.ArgumentParser(description="补上「行业映射里有、行情库里没有」的代码")
    ap.add_argument("--batch", type=int, default=DEFAULT_BATCH)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--no-finance", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    gaps = gap_codes()
    todo = supported_codes(gaps)
    unsupported = [c for c in gaps if c not in set(todo)]
    print(f"缺口 {len(gaps)} 只 / 可抓 {len(todo)} 只 / 不支持 {len(unsupported)} 只")
    if args.dry_run or not todo:
        return 0

    done = failed = 0
    for start in range(0, len(todo), max(1, args.batch)):
        batch = todo[start : start + args.batch]
        out = backfill_batch(batch, with_finance=not args.no_finance, workers=args.workers)
        done += len(batch) - len(out["failed"])
        failed += len(out["failed"])
        logger.info("进度 %d/%d（失败 %d 只累计）", min(start + args.batch, len(todo)), len(todo), failed)
    print(f"完成：成功 {done} 只 / 失败 {failed} 只")
    return 0


def _cmd_clean(argv: Sequence[str] | None) -> int:
    """``clean`` 子命令。"""
    import argparse

    ap = argparse.ArgumentParser(description="清理输出目录下的产物文件（不递归）")
    ap.add_argument("directory", help="目标目录")
    ap.add_argument("--suffix", nargs="*", default=None, help=f"glob 后缀，默认 {list(DEFAULT_SUFFIXES)}")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    n = clean_directory(Path(args.directory), args.suffix, dry_run=args.dry_run)
    print(f"{'将删除' if args.dry_run else '已删除'} {n} 个文件")
    return 0


def _cmd_export(argv: Sequence[str] | None) -> int:
    """``export-library`` 子命令。"""
    import argparse

    from quant1.paths import project_root

    ap = argparse.ArgumentParser(description="把策略库渲染成 markdown")
    ap.add_argument("--out", default=None, help="输出路径")
    args = ap.parse_args(argv)

    out = args.out or str(Path(project_root()) / "docs" / "strategy-library.md")
    path = export_library(out)
    print(f"已写入 {path}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI 入口。

    Args:
        argv: 参数（``None`` 时读 ``sys.argv``）。

    Returns:
        int: 退出码。
    """
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    ap = argparse.ArgumentParser(description="粗筛池上的因子研究")
    ap.add_argument("cmd", choices=["ic", "backfill", "clean", "export-library"])
    args, rest = ap.parse_known_args(argv)
    table = {"ic": _cmd_ic, "backfill": _cmd_backfill, "clean": _cmd_clean, "export-library": _cmd_export}
    return table[args.cmd](rest)


__all__ = [
    "DEFAULT_BATCH",
    "DEFAULT_CORR_SAMPLE_DATES",
    "DEFAULT_CORR_THRESHOLD",
    "DEFAULT_FREQ",
    "DEFAULT_START",
    "DEFAULT_SUFFIXES",
    "LIBRARY_HEADER",
    "SUPPORTED_PREFIXES",
    "backfill_batch",
    "clean_directory",
    "compute_ic",
    "export_library",
    "gap_codes",
    "main",
    "short_name",
    "summarize_ic",
    "supported_codes",
]
