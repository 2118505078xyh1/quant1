"""因子研究的**验收层**：IS/OOS 一致性 + CAPM 归因。

为什么是一个独立模块
--------------------
:mod:`quant1.factors.dashboard` 回答「这个因子的 IC 是多少」；
:mod:`quant1.factors.composite_backtest` 回答「组合起来能赚多少」。
本模块回答**第三个、也是最重要的问题**：

* 这个结论在样本外还成立吗？（IS/OOS）
* 超额收益是真的选股能力，还是只是承担了 beta？（CAPM alpha）

两者都不产生新的因子或策略，只对既有结果做**统计验收** —— 而验收口径
本身很容易写错，所以值得单独一个模块 + 单独的回归测试。

CAPM alpha 为什么必须回归
-------------------------
**不能用两个年化直接相减。** 直接相减把「承担了多少 beta」和「真正的选股
能力」混在一起：一个纯 ``beta=1.5`` 的杠杆组合在牛市里年化会高出基准
一大截，但它的 alpha 应该是 0 —— 那部分超额只是加杠杆买来的，任何人都
能做，不构成选股能力。

回归式（无风险利率取 0）：``r_strat = alpha + beta * r_bench + e``。
alpha 是日频截距，乘以年化因子；beta 无量纲。

IS/OOS 为什么必须分两段
-----------------------
用全样本 IC 挑出来的因子，其 IC 本身就已经包含「它在这段样本里表现好」
的信息 —— 再拿同一段样本回测等于自己考自己。分段后：

* **IS 段**用来「发现」（挑因子、定方向、调参数）；
* **OOS 段**只用来「验证」，任何调整都要退回 IS 重做。

``同号率`` 是最有用的单一指标：IS 与 OOS 的 IC 同号的因子占比。实测随机
因子的期望同号率是 50%，所以「60% 同号」并不比抛硬币好多少 —— 这一点
经常被误读成「稳定」。
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np
import pandas as pd

from quant1.config import TRADING_DAYS_PER_YEAR

logger = logging.getLogger(__name__)

#: 样本内默认区间。
IS_START = "2010-01-01"
IS_END = "2020-12-31"
#: 样本外默认区间。
OOS_START = "2021-01-01"
OOS_END = "2025-12-31"
#: 默认前向收益窗口与调仓步长。
DEFAULT_FREQ = 20
DEFAULT_STEP = 1
#: 每日截面中位数低于它就不做 IC（样本过少，IC 会失真）。
MIN_MEDIAN_CROSS_SECTION = 100
#: CAPM 回归的最少样本数。
MIN_CAPM_SAMPLES = 30
#: 年化因子（日频）。统一来自 :mod:`quant1.config`。
PERIODS_PER_YEAR = float(TRADING_DAYS_PER_YEAR)

#: IS/OOS 表里要对比的列：``(列名, 中文标签)``。
IS_OOS_COMPARE_COLUMNS: tuple[tuple[str, str], ...] = (
    ("IC", "IC"),
    ("IC_IR", "IC_IR"),
    ("IC>0占比", "IC 正号占比"),
    ("n_periods", "有效日数"),
)


# --------------------------------------------------------------------------
# CAPM 归因
# --------------------------------------------------------------------------


def align_to_common_index(*series: pd.Series | None) -> list[pd.Series]:
    """把多条净值曲线对齐到公共日期区间并重新归一化。

    Args:
        *series: 若干净值序列。

    Returns:
        list[pd.Series]: 起点都归一化为 1 的序列；无法对齐的被丢掉。

    Note:
        对比年化必须从**同一天**起算。否则「策略从 2005 开始、纳指从 2015
        开始」的对比毫无意义 —— 两个数字都对，但它们不是同一时期的。

        用 ``max(起点)`` 与 ``min(终点)` 取交集，而不是往前填充 —— 填充
        会把「策略没有数据的年份」当成「策略持平」，凭空压低波动率、
        抬高夏普。
    """
    valid = [s.dropna() for s in series if s is not None and len(s) > 1]
    if not valid:
        return []
    start = max(s.index.min() for s in valid)
    end = min(s.index.max() for s in valid)
    out: list[pd.Series] = []
    for s in valid:
        sub = s.loc[(s.index >= start) & (s.index <= end)]
        if len(sub) < 2:
            continue
        out.append(sub / sub.iloc[0])
    return out


def annualized_sharpe(nav: pd.Series, periods_per_year: float = PERIODS_PER_YEAR) -> float:
    """年化夏普（**无风险利率取 0**）。

    Args:
        nav: 归一化净值。
        periods_per_year: 年化因子。

    Returns:
        float: 夏普；样本不足或波动为 0 时 ``nan``。

    Note:
        **不扣无风险利率**，与 :func:`capm_alpha` 的 ``rf=0`` 一致。
        混用（一个扣一个不扣）会让 alpha 与夏普讲两个不同的事。
    """
    if nav is None or len(nav) < 3:
        return float("nan")
    ret = nav.pct_change().dropna()
    sd = float(ret.std(ddof=1))
    if sd <= 1e-12:
        return float("nan")
    return float(ret.mean() / sd * np.sqrt(periods_per_year))


def capm_alpha(strat_nav: pd.Series, bench_nav: pd.Series, periods_per_year: float = PERIODS_PER_YEAR) -> dict[str, float]:
    """CAPM 回归：``r_strat = alpha + beta * r_bench + e``（rf = 0）。

    Args:
        strat_nav: 策略净值（归一化）。
        bench_nav: 基准净值（归一化）。
        periods_per_year: 年化因子。

    Returns:
        dict: ``alpha_annual`` / ``beta`` / ``r2`` / ``t_alpha`` / ``n``；
        样本不足时各项 ``nan``（``n`` 为 0）。

    Note:
        **alpha 必须回归得出，不能拿两个年化直接相减。** 直接相减把
        「承担了多少 beta」和「真正的选股能力」混在一起：一个纯
        ``beta=1.5`` 的杠杆组合在牛市里年化会高出基准一大截，但 alpha
        应该是 0。

        两条曲线**必须先对齐到公共日期再算收益**，否则 ``pct_change`` 会把
        「不同交易日的价格」当成一天的涨跌。

        t 统计量用**朴素 OLS 标准误**：日频收益有自相关，朴素 t 值偏大，
        这里只用它做「是否显著异于 0」的粗判，**不当精确 p 值**。
        要精确判断请用 ``ic_confidence`` 的块自助法。
    """
    nan = float("nan")
    out = {"alpha_annual": nan, "beta": nan, "r2": nan, "t_alpha": nan, "n": 0.0}
    if strat_nav is None or bench_nav is None:
        return out
    df = pd.DataFrame({"s": strat_nav, "b": bench_nav}).dropna()
    if len(df) < MIN_CAPM_SAMPLES:
        return out
    rs = df["s"].pct_change().dropna()
    rb = df["b"].pct_change().dropna()
    idx = rs.index.intersection(rb.index)
    rs, rb = rs.loc[idx], rb.loc[idx]
    n = len(rs)
    if n < MIN_CAPM_SAMPLES or float(rb.var(ddof=1)) <= 1e-18:
        return out

    x = rb.to_numpy(dtype=float)
    y = rs.to_numpy(dtype=float)
    xm, ym = float(x.mean()), float(y.mean())
    sxx = float(((x - xm) ** 2).sum())
    if sxx <= 1e-18:
        return out
    beta = float(((x - xm) * (y - ym)).sum() / sxx)
    alpha_daily = float(ym - beta * xm)

    resid = y - (alpha_daily + beta * x)
    ss_res = float((resid**2).sum())
    ss_tot = float(((y - ym) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-18 else nan
    # 朴素 OLS 标准误：se(alpha) = sqrt(sigma^2 * (1/n + xm^2/Sxx))
    dof = max(n - 2, 1)
    sigma2 = ss_res / dof
    se_alpha = float(np.sqrt(sigma2 * (1.0 / n + xm**2 / sxx)))
    t_alpha = alpha_daily / se_alpha if se_alpha > 1e-18 else nan

    out.update({"alpha_annual": alpha_daily * periods_per_year, "beta": beta, "r2": r2, "t_alpha": t_alpha, "n": float(n)})
    return out


def attribution_table(
    strategy: pd.Series, benchmark: pd.Series, equal_weight: pd.Series | None = None, periods_per_year: float = PERIODS_PER_YEAR
) -> pd.DataFrame:
    """对策略 / 基准（可选等权）做 CAPM 归因并排成表。

    Args:
        strategy: 策略净值。
        benchmark: 基准净值（纳指等）。
        equal_weight: 等权基准净值（可选；给了就额外算一列）。
        periods_per_year: 年化因子。

    Returns:
        pd.DataFrame: 每行一个被归因对象，列 ``对象`` / ``年化`` / ``夏普``
        / ``最大回撤`` / ``alpha`` / ``beta`` / ``R2`` / ``t(alpha)`` / ``n``。

    Note:
        等权基准与主基准**都对齐到同一起点** —— 三条曲线各自算年化时若起点
        不同，把它们的 alpha 放在同一张表里比较没有意义。
    """
    from quant1.metrics.attribution import cagr, max_drawdown

    series = [strategy, benchmark] + ([equal_weight] if equal_weight is not None else [])
    aligned = align_to_common_index(*series)
    if len(aligned) < 2:
        return pd.DataFrame(columns=["对象", "年化", "夏普", "最大回撤", "alpha", "beta", "R2", "t(alpha)", "n"])
    bench = aligned[1]

    rows = []
    # 用 **ASCII 名字**：中文名的 ``len`` 是 1/字而显示宽度是 2，与定宽拼接
    # 的表头对不齐（实测表头 75 字符、数据行 73 字符 —— 差在中文名占了两格）。
    names = ["strategy", "bench"] + (["equal"] if len(aligned) > 2 else [])
    for name, nav in zip(names, aligned, strict=False):
        if name == "bench":
            stats = {"alpha_annual": float("nan"), "beta": 1.0, "r2": float("nan"), "t_alpha": float("nan"), "n": float(len(nav))}
        else:
            stats = capm_alpha(nav, bench, periods_per_year)
        rows.append(
            {
                "对象": name,
                "年化": float(cagr(nav)),
                "夏普": annualized_sharpe(nav, periods_per_year),
                "最大回撤": float(max_drawdown(nav)),
                "alpha": stats["alpha_annual"],
                "beta": stats["beta"],
                "R2": stats["r2"],
                "t(alpha)": stats["t_alpha"],
                "n": int(stats["n"]),
            }
        )
    return pd.DataFrame(rows)


def format_attribution(table: pd.DataFrame) -> str:
    """把归因表排成对齐文本。

    Args:
        table: :func:`attribution_table` 的输出。

    Returns:
        str: 可直接 ``print`` 的文本。
    """
    if table.empty:
        return "(无数据)"
    # 用 ASCII 表头：中文的**显示宽度**是 2 而 ``len`` 是 1，与数据行的
    # 百分比 / 浮点宽度对不齐（实测表头 75 字符、数据行 76 字符）。
    # 用 ASCII 后 ``len`` 与显示宽度一致，定宽拼接才是真的对齐。
    lines = [f"{'name':<9}{'CAGR':>8}{'Sharpe':>8}{'MaxDD':>9}{'alpha':>9}{'beta':>7}{'R2':>7}{'t(alpha)':>10}{'n':>7}"]

    def _pct(value, width: int, digits: int) -> str:
        """百分比单元格；``width`` 是**含 ``%`` 的总宽**。

        Note:
            两个坑：

            1. 早先写成 ``_num(...) + "%"``，``NaN`` 时得到 ``-%`` —— 多出
               一格，而定宽拼接会让后面所有列串位（对照脚本里撞上了
               ``-50.9%-%``）。
            2. 数值部分按 ``width`` 对齐再加 ``%`` 也会多一格：``%`` 本身
               要占一位。所以数字部分用 ``width - 1``。
        """
        if value is None or not np.isfinite(value):
            return f"{'-':>{width}}"
        return f"{value * 100.0:>{width - 1}.{digits}f}%"

    def _raw(value, width: int, digits: int) -> str:
        """普通数值单元格。"""
        if value is None or not np.isfinite(value):
            return f"{'-':>{width}}"
        return f"{value:>{width}.{digits}f}"

    for _, row in table.iterrows():
        lines.append(
            f"{str(row['对象']):<9}{_pct(row['年化'], 8, 2)}{_raw(row['夏普'], 8, 3)}"
            f"{_pct(row['最大回撤'], 9, 1)}{_pct(row['alpha'], 9, 2)}"
            f"{_raw(row['beta'], 7, 2)}{_raw(row['R2'], 7, 3)}{_raw(row['t(alpha)'], 10, 2)}{int(row['n']):>7}"
        )
    return "\n".join(lines)


# --------------------------------------------------------------------------
# IS / OOS
# --------------------------------------------------------------------------


def segment_ic_table(
    frame: pd.DataFrame,
    specs: Sequence,
    start: str,
    end: str,
    freq: int = DEFAULT_FREQ,
    step: int = DEFAULT_STEP,
) -> tuple[pd.DataFrame, dict[str, pd.Series]]:
    """在给定区间上算一批因子的 IC 表与 IC 序列。

    Args:
        frame: 长表，已含因子所需的原始列。
        specs: ``FactorSpec`` 序列。
        start: 区间起点（仅用于日志）。
        end: 区间终点。
        freq: 前向收益窗口。
        step: 调仓点间隔。

    Returns:
        tuple: ``(IC 表, {因子: IC 序列})``。

    Note:
        ``end_date=end`` 是**数据截断**而不是先切片再传 —— 前向收益不会越过
        ``end`` 去读样本外价格。区间起点靠外层的取数保证。
    """
    from quant1.factors import dashboard as fd

    built = fd.build_factor_dataframe(frame, specs)
    table, series = fd.factor_ic_table(built, specs, freq=freq, step=step, end_date=end, by_year=True, return_series=True)
    del built
    return table, series


def compare_segments(
    is_table: pd.DataFrame,
    oos_table: pd.DataFrame,
    is_label: str = "IS",
    oos_label: str = "OOS",
) -> pd.DataFrame:
    """把 IS / OOS 两张 IC 表按因子名拼成对比表。

    Args:
        is_table: 样本内 IC 表。
        oos_table: 样本外 IC 表。
        is_label: IS 列前缀。
        oos_label: OOS 列前缀。

    Returns:
        pd.DataFrame: 列含 ``factor`` / ``{is}_IC`` / ``{oos}_IC`` /
        ``{is}_IC_IR`` / ``{oos}_IC_IR`` / ``IC_同号`` / ``衰减`` / ``n_IS``
        / ``n_OOS``。按 ``|IS_IC|`` 降序。

    Note:
        **只保留两段都算得出的因子。** 只在一段出现的因子无法验证 ——
        把它留在表里会让人以为「OOS 没值 = 不显著」，而实际是「没算」。
    """
    if is_table is None or is_table.empty or oos_table is None or oos_table.empty:
        return pd.DataFrame(columns=["factor", f"{is_label}_IC", f"{oos_label}_IC"])
    left = is_table[["factor", "IC", "IC_IR", "n_periods"]].rename(
        columns={"IC": f"{is_label}_IC", "IC_IR": f"{is_label}_IC_IR", "n_periods": f"n_{is_label}"}
    )
    right = oos_table[["factor", "IC", "IC_IR", "n_periods"]].rename(
        columns={"IC": f"{oos_label}_IC", "IC_IR": f"{oos_label}_IC_IR", "n_periods": f"n_{oos_label}"}
    )
    merged = left.merge(right, on="factor", how="inner")
    if merged.empty:
        return merged
    ic_is = merged[f"{is_label}_IC"].to_numpy(dtype=float)
    ic_oos = merged[f"{oos_label}_IC"].to_numpy(dtype=float)
    with np.errstate(invalid="ignore"):
        merged["IC_同号"] = np.sign(ic_is) == np.sign(ic_oos)
        merged["衰减"] = np.where(np.abs(ic_is) > 1e-12, 1.0 - np.abs(ic_oos) / np.abs(ic_is), np.nan)
    merged = merged.assign(_abs=np.abs(ic_is)).sort_values("_abs", ascending=False).drop(columns="_abs")
    return merged.reset_index(drop=True)


def same_sign_rate(table: pd.DataFrame, column: str = "IC_同号") -> float:
    """算同号率。

    Args:
        table: :func:`compare_segments` 的输出。
        column: 同号列名。

    Returns:
        float: 同号占比；空表返回 ``nan``。

    Note:
        **随机因子的期望同号率是 50%。** 所以「60% 同号」并不比抛硬币好
        多少 —— 这一点经常被误读成「稳定」。要做判断必须同时看
        ``|IC|`` 的水平：一个 IC=0.005 的因子同号率 80% 也没有交易价值。
    """
    if table is None or table.empty or column not in table.columns:
        return float("nan")
    values = table[column].to_numpy(dtype=bool)
    return float(values.mean()) if len(values) else float("nan")


def summarize_is_oos(table: pd.DataFrame, is_label: str = "IS", oos_label: str = "OOS", top: int = 20) -> str:
    """把 IS/OOS 对比表排成可读文本。

    Args:
        table: :func:`compare_segments` 的输出。
        is_label: IS 列前缀。
        oos_label: OOS 列前缀。
        top: 显示多少个。

    Returns:
        str: 多行文本。
    """
    if table is None or table.empty:
        return "(无数据)"
    lines = [f"{'因子':<10}{is_label + '_IC':>10}{oos_label + '_IC':>10}{'同号':>6}{'衰减':>9}{is_label + '_IR':>10}{oos_label + '_IR':>10}"]
    for _, row in table.head(top).iterrows():
        ic_is, ic_oos = row[f"{is_label}_IC"], row[f"{oos_label}_IC"]
        ir_is, ir_oos = row[f"{is_label}_IC_IR"], row[f"{oos_label}_IC_IR"]
        same = "是" if bool(row["IC_同号"]) else "**否**"
        decay = row["衰减"]
        lines.append(
            f"{str(row['factor']):<10}"
            f"{('-' if not np.isfinite(ic_is) else f'{ic_is:+.4f}'):>10}"
            f"{('-' if not np.isfinite(ic_oos) else f'{ic_oos:+.4f}'):>10}"
            f"{same:>6}"
            f"{('-' if not np.isfinite(decay) else f'{decay:.1%}'):>9}"
            f"{('-' if not np.isfinite(ir_is) else f'{ir_is:+.3f}'):>10}"
            f"{('-' if not np.isfinite(ir_oos) else f'{ir_oos:+.3f}'):>10}"
        )
    rate = same_sign_rate(table)
    if np.isfinite(rate):
        lines.append("")
        lines.append(f"同号率 {rate:.1%}（{int(table['IC_同号'].sum())}/{len(table)}）；随机因子的期望值是 50%。")
        lines.append("同号率高但 |IC| 小仍没有交易价值 —— 两个数字必须一起看。")
    return "\n".join(lines)


def load_research_frame(
    start: str,
    end: str,
    specs: Sequence,
    extra_columns: Sequence[str] | None = None,
    db_path: str | None = None,
    min_median_cross_section: int = MIN_MEDIAN_CROSS_SECTION,
) -> pd.DataFrame:
    """粗筛取数并做截面规模校验。

    Args:
        start: 区间起点。
        end: 区间终点。
        specs: 决定要读哪些原始列。
        extra_columns: 额外的原始列。
        db_path: 数据库路径。
        min_median_cross_section: 每日截面中位数下限。

    Returns:
        pd.DataFrame: 长表。

    Raises:
        ValueError: 无数据，或每日截面中位数低于下限。

    Note:
        **截面太小会让 IC 失真。** 每日只有 30 只股票时，秩相关的标准误是
        每日 2000 只的好几倍 —— 算出来的 IC 看起来正常，实际是噪声。
        宁可报错也不用小截面。
    """
    from quant1.data.screen import screened_long_frame
    from quant1.factors.dashboard_specs import spec_columns

    needed = sorted(set(spec_columns(specs)) | set(extra_columns or ()))
    frame = screened_long_frame(start, end, top_n=None, pe_min=None, pe_max=None, extra_columns=needed, db_path=db_path)
    if frame.empty:
        raise ValueError(f"{start}~{end} 粗筛后无数据")
    median_per_day = int(frame.groupby("date").size().median())
    if median_per_day < min_median_cross_section:
        raise ValueError(f"{start}~{end} 每日截面中位仅 {median_per_day} 只 < {min_median_cross_section}：IC 会因样本过少而失真")
    return frame


def run_is_oos(
    specs: Sequence,
    is_range: tuple[str, str] = (IS_START, IS_END),
    oos_range: tuple[str, str] = (OOS_START, OOS_END),
    freq: int = DEFAULT_FREQ,
    step: int = DEFAULT_STEP,
    extra_columns: Sequence[str] | None = None,
    db_path: str | None = None,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """跑完整的 IS/OOS 对比。

    Args:
        specs: 候选因子。
        is_range: ``(起点, 终点)`` 样本内。
        oos_range: ``(起点, 终点)`` 样本外。
        freq: 前向收益窗口。
        step: 调仓点间隔。
        extra_columns: 额外原始列。
        db_path: 数据库路径。

    Returns:
        tuple: ``(对比表, {"is_table", "oos_table", "same_sign_rate", "text"})``。

    Raises:
        ValueError: 任一段取数失败或截面不足。

    Note:
        两段**各自取数、各自算 IC**，不共用中间结果 —— 共用会让某段的因子
        列带上另一段的信息（例如按全样本算的行业中位数）。
    """
    is_start, is_end = is_range
    oos_start, oos_end = oos_range
    frame_is = load_research_frame(is_start, is_end, specs, extra_columns, db_path)
    is_table, _is_series = segment_ic_table(frame_is, specs, is_start, is_end, freq, step)
    del frame_is

    frame_oos = load_research_frame(oos_start, oos_end, specs, extra_columns, db_path)
    oos_table, _oos_series = segment_ic_table(frame_oos, specs, oos_start, oos_end, freq, step)
    del frame_oos

    table = compare_segments(is_table, oos_table)
    meta: dict[str, object] = {
        "is_table": is_table,
        "oos_table": oos_table,
        "same_sign_rate": same_sign_rate(table),
        "text": summarize_is_oos(table),
    }
    return table, meta


def main(argv: Sequence[str] | None = None) -> int:
    """CLI 入口。

    Args:
        argv: 参数（``None`` 时读 ``sys.argv``）。

    Returns:
        int: 退出码。
    """
    import argparse

    from quant1.data.screen import resolve_screen_date
    from quant1.factors.dashboard_specs import default_factor_specs

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    ap = argparse.ArgumentParser(description="因子 IS/OOS 一致性检验")
    ap.add_argument("--is-start", default=IS_START)
    ap.add_argument("--is-end", default=IS_END)
    ap.add_argument("--oos-start", default=OOS_START)
    ap.add_argument("--oos-end", default=OOS_END)
    ap.add_argument("--freq", type=int, default=DEFAULT_FREQ)
    ap.add_argument("--step", type=int, default=DEFAULT_STEP)
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--zoo", action="store_true")
    ap.add_argument("--no-alphas", action="store_true")
    ap.add_argument("--out", default=None, help="导出 Excel 路径")
    args = ap.parse_args(argv)

    oos_end = args.oos_end or resolve_screen_date() or args.oos_end
    specs = default_factor_specs(include_alphas=not args.no_alphas, include_zoo=args.zoo)
    table, meta = run_is_oos(
        specs,
        is_range=(args.is_start, args.is_end),
        oos_range=(args.oos_start, oos_end),
        freq=args.freq,
        step=args.step,
    )
    print()
    print(f"IS {args.is_start} ~ {args.is_end}  /  OOS {args.oos_start} ~ {oos_end}  (freq={args.freq}, step={args.step})")
    print(f"共 {len(table)} 个因子在两段都算得出")
    print()
    print(meta["text"])
    if args.out:
        table.to_excel(args.out, index=False, sheet_name="IS_OOS")
        print(f"\n已导出 -> {args.out}")
    return 0


__all__ = [
    "DEFAULT_FREQ",
    "DEFAULT_STEP",
    "IS_END",
    "IS_OOS_COMPARE_COLUMNS",
    "IS_START",
    "MIN_CAPM_SAMPLES",
    "MIN_MEDIAN_CROSS_SECTION",
    "OOS_END",
    "OOS_START",
    "PERIODS_PER_YEAR",
    "align_to_common_index",
    "annualized_sharpe",
    "attribution_table",
    "capm_alpha",
    "compare_segments",
    "format_attribution",
    "load_research_frame",
    "main",
    "run_is_oos",
    "same_sign_rate",
    "segment_ic_table",
    "summarize_is_oos",
]
