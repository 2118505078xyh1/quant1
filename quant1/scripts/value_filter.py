"""价值过滤器实验：过滤器到底帮忙还是砍收益？

用户的方案是「先用价值投资过滤，再走多因子选股」。这个模块把它拆成可验证的
多层对照，因为「过滤器有效」有**两种完全相反**的机制，只能靠数据区分：

1. **降噪**：剔掉基本面差的垃圾股，让多因子在更干净的池子里发挥 —— 应有效；
2. **砍 beta**：如果高 ROE 组本身跑输，过滤器就是在系统性剔除收益。

两者会叠加，净效果必须先量化再决定要不要用。

前视偏差：本模块唯一的难点
--------------------------
财务数据带 ``publish_date``（披露日）。过滤器在 day-``t`` 只能用
``publish_date <= t`` 的**最近一期**财报 —— 用 ``report_date`` 会偷看未来
（年报 12-31 的报告实际要到次年 4 月底才披露）。

所以贴财务**必须用 ``merge_asof`` 按日期向后找**，不能按报告期等值 join。
这一条是整个模块最容易写错、也最容易静默生效的地方：

* 等值 join + ``ffill``：看起来对，但 ``ffill`` 会把「下一期的财报」带到
  上一期去（因为 join 之后行序已经乱了）。
* ``merge_asof`` 默认 ``direction="backward"``：找 ``<= date`` 的最后一条，
  正是我们要的。

另一个坑是**列名**：库里的财务列是中文（``净资产收益率(ROE)``），且 ROE 存的是
**小数**（``0.0604`` 而非 ``6.04``）。阈值必须按小数写 —— 写成
``roe > 10`` 会筛出 0 只，而报告里只会显示「数据不足」。
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

#: 财务表里的原始列名 -> 内部名。
#:
#: **ROE / 负债率 / 毛利率在库里存的是小数**（``0.0604`` 而非 ``6.04``），
#: 过滤器阈值必须按小数写，否则 ``roe > 10`` 会筛出 0 只 —— 而报告里只会
#: 显示「数据不足」，看不出是单位错了。
FIN_COLUMNS: dict[str, str] = {
    "净资产收益率(ROE)": "roe",
    "资产负债率": "debt",
    "毛利率": "gpm",
    "每股净资产": "bvps",
    "基本每股收益": "eps",
    "每股经营现金流": "cfps",
}
#: 内部财务列名。
FIN_FIELDS: tuple[str, ...] = tuple(FIN_COLUMNS.values())
#: 财务面板要向前多取的天数（约两期财报）。
FINANCE_WARMUP_DAYS = 800
#: 一个格子里至少要有的股票数与交易日数。
MIN_CELL_CODES_FACTOR = 3
MIN_CELL_DAYS = 300


@dataclass
class FilterSpec:
    """一个价值过滤器：名称 + 逐行布尔条件。

    Attributes:
        name: 报告里显示的名字。
        cond: 输入含 :data:`FIN_FIELDS` 列的 DataFrame，返回布尔 Series。
    """

    name: str
    cond: Callable[[pd.DataFrame], pd.Series]


#: 默认的四层对照。
DEFAULT_FILTERS: tuple[FilterSpec, ...] = (
    FilterSpec("无过滤(全市场)", lambda d: pd.Series(True, index=d.index)),
    FilterSpec("ROE>10%", lambda d: d["roe"] > 0.10),
    FilterSpec("ROE>10% & 负债率<60%", lambda d: (d["roe"] > 0.10) & (d["debt"] < 0.60)),
    FilterSpec("ROE>12% & 负债率<70% & 毛利>25%", lambda d: (d["roe"] > 0.12) & (d["debt"] < 0.70) & (d["gpm"] > 0.25)),
)


@dataclass
class Cell:
    """对照表里的一个格子。

    Attributes:
        label: 行名。
        n_codes: 该格子里出现过多少只股票。
        n_days: 有多少个交易日有信号。
        groups: 各分组末值净值。
        annual: 各分组年化。
        best_group: 该格子里最好的分组号。
    """

    label: str
    n_codes: int
    n_days: int
    groups: dict[str, float] = field(default_factory=dict)
    annual: dict[str, float] = field(default_factory=dict)
    best_group: int = 0


# --------------------------------------------------------------------------
# 取数与贴财务
# --------------------------------------------------------------------------


def load_finance_panel(start: str, end: str, db_path: str | None = None) -> pd.DataFrame:
    """读取财务面板，只保留过滤器需要的列。

    Args:
        start: 起始日期（会向前多取 :data:`FINANCE_WARMUP_DAYS` 天，保证区间
            开始时已有可用财报）。
        end: 结束日期。
        db_path: 数据库路径。

    Returns:
        pd.DataFrame: 含 ``code`` / ``publish_date`` 与内部名财务列的长表，
        按 ``code`` / ``publish_date`` 升序。

    Raises:
        ValueError: 库里没有任何可用财务行。

    Note:
        日期一律**参数绑定**；列名是模块常量，但为统一风格也一并绑定 ——
        中文列名含括号，拼进 SQL 必须加双引号，绑定能彻底绕开这个问题。

        **``publish_date IS NOT NULL`` 是必须的** —— 少了这个条件，那些没有
        披露日的行会在 ``merge_asof`` 里参与匹配，把「不知道什么时候披露」
        当成「很早就披露了」。
    """
    from quant1.data.database import connect, fetch_frame

    quoted = ", ".join(f'"{src}" AS {dst}' for src, dst in FIN_COLUMNS.items())
    warm = (pd.Timestamp(start) - pd.Timedelta(days=FINANCE_WARMUP_DAYS)).strftime("%Y-%m-%d")
    query = f"""
        SELECT report_code AS code, publish_date, {quoted}
        FROM stocks_data_finance
        WHERE publish_date IS NOT NULL
          AND publish_date >= ?
          AND publish_date <= ?
    """
    con = connect(db_path, read_only=True)
    frame = fetch_frame(con, query, [warm, end])
    if frame.empty:
        raise ValueError("stocks_data_finance 在给定区间没有可用行")
    frame["code"] = frame["code"].astype(str)
    frame["publish_date"] = pd.to_datetime(frame["publish_date"])
    return frame.sort_values(["code", "publish_date"]).reset_index(drop=True)


def attach_latest_finance(panel: pd.DataFrame, finance: pd.DataFrame) -> pd.DataFrame:
    """把「截至当日已披露的最近一期财报」贴到每行行情上（**无前视**）。

    做法是 ``merge_asof`` 按 ``(code, date)`` 找 ``publish_date <= date`` 的
    最后一行。

    Args:
        panel: 行情长表，需含 ``date`` / ``code``。
        finance: :func:`load_finance_panel` 的输出。

    Returns:
        pd.DataFrame: ``panel`` 加上财务列（找不到财报的行填 NaN）。

    Raises:
        ValueError: ``panel`` 缺 ``date`` 或 ``code``。

    Note:
        **不能直接按 ``report_date`` 对齐。** 年报 12-31 的报告实际要到次年
        4 月底才披露，按报告期对齐等于提前 4 个月知道业绩 —— 这是最典型的
        财务前视偏差。

        **也不能用「等值 join + ffill」代替 ``merge_asof``。** 等值 join
        之后再 ``ffill`` 会把「下一期的财报」填到上一期去（join 后行序已经
        变了），而且它不报错、结果看起来也合理。

        ``merge_asof`` 要求两侧都按 ``on`` 键排序 —— 所以这里显式排序并保留
        原始行序（用 ``_row`` 影子列还原），否则贴完财务的长表行序会被打乱，
        下游所有「按行位置对齐」的代码都会静默错位。
    """
    missing = [c for c in ("date", "code") if c not in panel.columns]
    if missing:
        raise ValueError(f"attach_latest_finance 需要 date/code 列，缺少：{missing}")
    left = panel[["date", "code"]].copy()
    left["date"] = pd.to_datetime(left["date"])
    left["_row"] = np.arange(len(left))
    left = left.sort_values(["date", "code"])
    right = finance.rename(columns={"publish_date": "date"}).sort_values(["date", "code"])
    merged = pd.merge_asof(left, right, on="date", by="code", direction="backward")
    merged = merged.sort_values("_row").drop(columns=["_row"])
    out = panel.copy()
    for col in FIN_FIELDS:
        out[col] = merged[col].to_numpy()
    return out


def apply_filter(panel: pd.DataFrame, spec: FilterSpec, min_codes_per_day: int = 2) -> pd.DataFrame:
    """按过滤器裁剪股票池。

    Args:
        panel: 已贴财务列的行情长表。
        spec: 过滤器。
        min_codes_per_day: 裁剪后每日至少要有这么多只（否则整日丢弃）。

    Returns:
        pd.DataFrame: 通过过滤的行（保留原列）。

    Note:
        **条件可能是布尔列，也可能是浮点分数（含 NaN）。** 统一先转 bool 再
        填 False —— 直接 ``fillna(False)`` 对 float64 列在 pandas 4 会告警
        并可能报错。

        **每日样本不足就整日丢弃。** 只剩 1 只股票的截面无法分组，留着会让
        下游在 ``np.array_split`` 里得到空组，而那不会报错。
    """
    cond = spec.cond(panel)
    if cond.dtype != bool:
        cond = cond.notna() & cond.astype(bool)
    mask = cond.to_numpy(dtype=bool)
    kept = panel.loc[mask].copy()
    if kept.empty:
        return kept
    counts = kept.groupby("date")["code"].transform("size")
    return kept.loc[counts >= int(min_codes_per_day)].reset_index(drop=True)


# --------------------------------------------------------------------------
# 跑格子
# --------------------------------------------------------------------------


def run_cell(
    panel: pd.DataFrame,
    label: str,
    specs: Sequence,
    freq: int = 20,
    n_groups: int = 5,
    lookback_years: int = 2,
    max_factors: int = 5,
) -> Cell:
    """在一个股票池上跑走前多因子，返回各分组表现。

    Args:
        panel: 该格子的行情面板（已裁剪）。
        label: 格子名。
        specs: 候选因子。
        freq: 调仓间隔。
        n_groups: 分组数。
        lookback_years: 走前选择的回看年数。
        max_factors: 每年最多选几个因子。

    Returns:
        Cell: 结果；数据不足时各字典为空。

    Note:
        **股票数不足 ``n_groups × 3`` 或天数不足 300 时直接跳过。**
        分组回测在股票数太少时每组只有 1~2 只，净值是纯噪声，而它看起来
        完全正常。
    """
    from quant1.factors.composite_backtest import walk_forward_composite

    cell = Cell(label=label, n_codes=int(panel["code"].nunique()), n_days=int(panel["date"].nunique()))
    if cell.n_codes < n_groups * MIN_CELL_CODES_FACTOR or cell.n_days < MIN_CELL_DAYS:
        logger.warning("%s：股票 %d 只 / %d 天，太少跳过", label, cell.n_codes, cell.n_days)
        return cell
    try:
        res = walk_forward_composite(panel, list(specs), freq=freq, lookback_years=lookback_years, max_factors=max_factors, n_groups=n_groups)
    except ValueError as exc:
        logger.warning("%s：跑不通（%s）", label, exc)
        return cell

    values = res["values"]
    if not isinstance(values, pd.DataFrame) or values.empty:
        return cell
    idx = pd.to_datetime(values.index)
    years = (idx[-1] - idx[0]).days / 365.25
    for col in values.columns:
        last = float(values.iloc[-1][col])
        cell.groups[col] = last
        cell.annual[col] = float(last ** (1.0 / years) - 1.0) if years > 0 and last > 0 else float("nan")
    if cell.annual:
        cell.best_group = int(max(cell.annual, key=lambda k: cell.annual[k]).split("_")[-1])
    return cell


# --------------------------------------------------------------------------
# 报告
# --------------------------------------------------------------------------


def build_report(cells: Sequence[Cell], bench: dict[str, float], meta: dict[str, object]) -> str:
    """把对照表渲染成纯文本（**不含 emoji**，Windows GBK 可直接打印）。

    Args:
        cells: 所有格子。
        bench: 基准的年化 / 回撤 / 累计。
        meta: 区间、成本等元信息。

    Returns:
        str: 报告文本。
    """
    n_groups = int(meta["n_groups"])  # type: ignore[arg-type]
    lines: list[str] = [
        "=" * 96,
        "价值过滤器 x 多因子：过滤器到底帮忙还是砍收益？",
        "=" * 96,
        f"区间 {meta['start']} ~ {meta['end']}   调仓 {meta['freq']} 日   "
        f"成本 买 {meta['buy']:.4%} / 卖 {meta['sell']:.4%} + 最低 {meta['min_comm']:.0f} 元佣金",
        f"基准（全市场等权买入持有）：年化 {bench['annual']:+.2%}  最大回撤 {bench['max_dd']:+.2%}  累计 {bench['total']:+.2%}",
        "",
    ]
    header = f"{'格子':<34}{'股票':>6}{'天数':>6}" + "".join(f"{f'g{g}':>9}" for g in range(1, n_groups + 1)) + f"{'最好':>7}"
    lines.append(header)
    lines.append("-" * len(header))
    for cell in cells:
        if not cell.annual:
            lines.append(f"{cell.label:<34}{cell.n_codes:>6}{cell.n_days:>6}   数据不足")
            continue
        row = f"{cell.label:<34}{cell.n_codes:>6}{cell.n_days:>6}"
        for g in range(1, n_groups + 1):
            key = f"group_{g}"
            row += f"{cell.annual[key]:>8.2%} " if key in cell.annual and np.isfinite(cell.annual[key]) else f"{'-':>9}"
        row += f"{f'g{cell.best_group}':>7}"
        lines.append(row)
    lines += [
        "",
        "读法：",
        "  1. 每一行内部看「最好的是第几组」—— 若各组都接近，说明因子在裁剪后的池子里没有区分度；",
        "  2. 行与行之间比同一组 —— 若过滤后 group_N 反而更低，说明过滤器在砍 beta 而非降噪；",
        "  3. 必须和基准比 —— 过滤后跑不过等权买入持有，就只是把 beta 换成了负 alpha。",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    """命令行入口。

    Args:
        argv: 参数（``None`` 时读 ``sys.argv``）。

    Returns:
        int: 退出码。
    """
    import argparse

    from quant1.config import DEFAULT_BUY_COMM, DEFAULT_SELL_COMM, MIN_COMMISSION
    from quant1.factors.dashboard_specs import default_factor_specs
    from quant1.metrics.attribution import cagr, max_drawdown

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    ap = argparse.ArgumentParser(description="价值过滤器 + 多因子选股对照实验")
    ap.add_argument("--start", default="2018-01-01")
    ap.add_argument("--end", default="2025-12-31")
    ap.add_argument("--freq", type=int, default=20)
    ap.add_argument("--n-groups", type=int, default=5)
    ap.add_argument("--max-codes", type=int, default=0, help="0 表示全市场")
    ap.add_argument("--db", default=None)
    args = ap.parse_args(argv)

    from quant1.factors.zoo import equal_weight_benchmark as _ew
    from quant1.factors.zoo import load_panel

    specs = list(default_factor_specs())
    logger.info("载入行情面板 ...")
    zpanel = load_panel(args.start, args.end, max_codes=args.max_codes, db_path=args.db)
    panel = zpanel.frame
    logger.info("行情 %d 行 / %d 只", len(panel), panel["code"].nunique())

    bench_stats = _ew(zpanel)
    bench = {"annual": float(bench_stats["cagr"]), "max_dd": float(bench_stats["max_dd"]), "total": float(bench_stats["total"])}

    logger.info("载入财务面板 ...")
    finance = load_finance_panel(args.start, args.end, args.db)
    logger.info("财务 %d 行 / %d 只", len(finance), finance["code"].nunique())
    enriched = attach_latest_finance(panel, finance)
    logger.info("财务覆盖率 %.1f%%（roe 非空）", float(enriched["roe"].notna().mean()) * 100)

    cells: list[Cell] = []
    for spec in DEFAULT_FILTERS:
        logger.info("跑 %s ...", spec.name)
        sub = apply_filter(enriched, spec)
        if sub.empty:
            cells.append(Cell(label=spec.name, n_codes=0, n_days=0))
            continue
        cells.append(run_cell(sub, spec.name, specs, freq=args.freq, n_groups=args.n_groups))

    meta: dict[str, object] = {
        "start": args.start,
        "end": args.end,
        "freq": args.freq,
        "n_groups": args.n_groups,
        "buy": DEFAULT_BUY_COMM,
        "sell": DEFAULT_SELL_COMM,
        "min_comm": MIN_COMMISSION,
    }
    print(build_report(cells, bench, meta))
    del cagr, max_drawdown  # 仅用于类型提示的导入，实际基准指标走 zoo
    return 0


__all__ = [
    "DEFAULT_FILTERS",
    "FIN_COLUMNS",
    "FIN_FIELDS",
    "FINANCE_WARMUP_DAYS",
    "MIN_CELL_CODES_FACTOR",
    "MIN_CELL_DAYS",
    "Cell",
    "FilterSpec",
    "apply_filter",
    "attach_latest_finance",
    "build_report",
    "load_finance_panel",
    "main",
    "run_cell",
]
