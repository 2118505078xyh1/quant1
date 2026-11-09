"""归因：按自然年 / 滚动窗口切分净值曲线。

从旧项目 ``metrics/attribution.py``（451 行）迁移。**5 条实测教训全部保留**。

与 :mod:`quant1.metrics.performance` 的分工
-------------------------------------------
* ``performance`` 回答「整段回测赚了多少、风险多大」；
* ``attribution`` 回答「**哪一年**赚的、**任意起点持有 N 年**的分布如何」。

关键性质
--------
``prod(1 + 各年收益) - 1`` **精确等于**整段回测的总收益，因为这里只是把同一
条净值曲线按年切开再几何链接，没有重新撮合。
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from quant1.config import TRADING_DAYS_PER_YEAR

logger = logging.getLogger(__name__)

#: 年化交易日数。统一来自 :mod:`quant1.config`；保留模块级别名兼容旧调用方。

#: 总收益的对数绝对值小于此值时，不报「年度贡献占比」。
CONTRIBUTION_MIN_LOG = 0.05

#: 判定「完整年」的覆盖天数下限。
FULL_YEAR_MIN_DAYS = 300


def _to_series(value_df: pd.DataFrame, column: str = "strategy_value") -> pd.Series:
    """从净值表取出一列并校验。

    Args:
        value_df: 净值表（index 为日期）。
        column: 列名。

    Returns:
        pd.Series: 净值序列，索引为 ``DatetimeIndex``。

    Raises:
        ValueError: 缺列，或索引不是日期。

    Note:
        ``value_df`` 也接受直接传 Series（历史调用方会这么用）。
    """
    if isinstance(value_df, pd.Series):
        series = value_df.copy()
    else:
        if column not in value_df.columns:
            raise ValueError(f"净值表缺少列 {column!r}；实际列：{list(value_df.columns)}")
        series = value_df[column].copy()
    if not isinstance(series.index, pd.DatetimeIndex):
        series.index = pd.to_datetime(series.index)
    return series.sort_index()


def max_drawdown(nav: pd.Series) -> float:
    """最大回撤（负数）。

    Args:
        nav: 净值序列。

    Returns:
        float: 最大回撤；空序列或含 0 时返回 ``nan``。

    Note:
        用 ``np.maximum.accumulate`` 算滚动峰值，不用 ``cummax()`` ——
        后者在 pandas 里对 NaN 的处理与 numpy 不同。
    """
    values = np.asarray(nav, dtype=float)
    if values.size == 0:
        return float("nan")
    peak = np.maximum.accumulate(values)
    with np.errstate(divide="ignore", invalid="ignore"):
        drawdown = (values - peak) / peak
    if not np.isfinite(drawdown).any():
        return float("nan")
    return float(np.nanmin(drawdown))


def cagr(nav: pd.Series) -> float:
    """年化复合增长率。

    Args:
        nav: 净值序列（**必须以 1.0 为基准**，不是以首值为基准）。

    Returns:
        float: CAGR；年数 <= 0 时返回 ``nan``。

    Note:
        **年数按实际日历天数算，不按净值点数。** 少交易日的一年
        （如 2015 年熔断）不该被当成完整一年，否则年化会虚高。

        **总收益用 ``nav[-1] / nav[0]``，不是 ``nav[-1] - 1.0``。**
        后者隐含假设「净值起点恰好是 1.0」，而这是**调用方不一定满足**的
        约定：把一段价格直接归一化后的大多满足，但把「某只 ETF 的收盘价」
        或「已归一化净值再截一段」传进来就不满足。

        实测反例：``513100`` 2021-11-08~2026-11-06 的收盘价序列首值 0.660、
        末值 1.359 —— 两种算法给出 **61.75% vs 15.56%**，差 46.2pp。
        比值形式对任何起点都正确。

        起点 <= 0 时返回 ``nan`` 而不是硬算 —— 负净值取分数次幂是复数。
    """
    if nav is None or len(nav) < 2:
        return float("nan")
    years = (nav.index[-1] - nav.index[0]).days / 365.25
    if years <= 0:
        return float("nan")
    first = float(nav.iloc[0])
    if first <= 0:
        return float("nan")
    return float((float(nav.iloc[-1]) / first) ** (1.0 / years) - 1.0)


def _annualized_sharpe(daily: np.ndarray, risk_free_annual: float = 0.03) -> float:
    """年化夏普。

    Args:
        daily: 日收益率数组。
        risk_free_annual: 年化无风险利率。

    Returns:
        float: 夏普；样本 < 2 或标准差退化时返回 ``nan``。

    Note:
        **无风险利率日频化用几何** ``(1+rf)^(1/N)-1``，不用 ``rf/N``。
        两者在 3% 水平下差 0.04 个基点，但和年化口径差叠在一起就无法归因了。

        分母退化时返回 ``nan`` 而不是天文数字 —— 见
        :func:`quant1.metrics.performance.safe_ratio` 的说明。
    """
    arr = np.asarray(daily, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size < 2:
        return float("nan")
    rf_daily = (1 + risk_free_annual) ** (1 / TRADING_DAYS_PER_YEAR) - 1
    std = float(arr.std(ddof=1))
    if std <= 0 or not np.isfinite(std):
        return float("nan")
    scale = abs(float(arr.mean())) or 1.0
    if std < scale * 1e-6:
        return float("nan")
    return float((arr.mean() - rf_daily) / std * np.sqrt(TRADING_DAYS_PER_YEAR))


def yearly_attribution(value_df: Any, column: str = "strategy_value") -> pd.DataFrame:
    """按自然年切分净值，输出每年的收益贡献与风险指标。

    Args:
        value_df: 连续回测的净值表（索引为日期），或直接是 Series。
        column: 净值列名。

    Returns:
        pd.DataFrame: 每年一行，列见下方 Note。

    Note:
        **基准点是 1.0（初始资金），不是 ``series[0]``。**
        ``value_df`` 是引擎用 ``total_value / init_cash`` 算出来的：首日若已
        建仓且收盘上涨，``series[0]`` 会是 ``1.09`` 这种大于 1 的值。用
        ``series[0]`` 作基准会凭空丢掉首日收益 —— 实测 601898 因此差
        **8.9 个百分点**。

        每年收益以**上一年末净值**为链接点（首年以 1.0 为基准），因此
        ``prod(1 + 各年 return) - 1`` **严格等于** ``series[-1] - 1``。

        ``contribution`` 用**对数空间**份额（``log(1+r_y) / log(1+总收益)``），
        因为算术份额在总收益接近 0 时会爆炸（实测出现 +360% / −697% 这种
        无意义的数字）。总收益的对数绝对值小于
        :data:`CONTRIBUTION_MIN_LOG` 时该列整体置 ``NaN`` —— 此时「哪年贡献
        多少」本身就不是一个稳定可回答的问题。

        列：``year``/``start_date``/``end_date``/``start_value``/``end_value``/
        ``return``/``contribution``/``max_dd``/``sharpe``/``volatility``/
        ``days``/``is_partial``。
    """
    series = _to_series(value_df, column)
    if series.empty:
        return pd.DataFrame()
    years = series.index.year
    unique_years = sorted(set(years))

    # 链接点：每年**最后一个**净值。首年基准是初始资金 1.0。
    year_end = {int(y): float(series[years == y].iloc[-1]) for y in unique_years}

    rows: list[dict[str, Any]] = []
    prev_value = 1.0
    for idx, year in enumerate(unique_years):
        block = series[years == year]
        end_value = year_end[int(year)]

        if len(block) < 2 and idx > 0:
            # 只有 1 个净值点且不是首年：无法算内部波动，但收益仍可算
            rows.append(
                {
                    "year": int(year),
                    "start_date": block.index[0].strftime("%Y-%m-%d"),
                    "end_date": block.index[-1].strftime("%Y-%m-%d"),
                    "start_value": prev_value,
                    "end_value": end_value,
                    "return": float(end_value / prev_value - 1.0) if prev_value else np.nan,
                    "max_dd": np.nan,
                    "sharpe": np.nan,
                    "volatility": np.nan,
                    "days": int(len(block)),
                    "is_partial": True,
                }
            )
            prev_value = end_value
            continue

        # 内部曲线以「上一年末净值」开头，使回撤/波动率跨年连续
        values = np.concatenate(([prev_value], block.to_numpy(dtype=float)))
        daily = values[1:] / values[:-1] - 1.0
        rows.append(
            {
                "year": int(year),
                "start_date": block.index[0].strftime("%Y-%m-%d"),
                "end_date": block.index[-1].strftime("%Y-%m-%d"),
                "start_value": prev_value,
                "end_value": end_value,
                "return": float(end_value / prev_value - 1.0) if prev_value else np.nan,
                "max_dd": max_drawdown(pd.Series(values)),
                "sharpe": _annualized_sharpe(daily),
                "volatility": float(np.std(daily, ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR)) if len(daily) > 1 else np.nan,
                "days": int(len(block)),
                "is_partial": False,
            }
        )
        prev_value = end_value

    table = pd.DataFrame(rows)
    if table.empty:
        return table

    # 首/尾年份若不足整年，标记出来 —— 否则读者会把它和完整年份直接比较。
    #
    # 判据用「该年实际跨度是否满 12 个月」，而不是看首末日是不是 1 月/12 月：
    # 2022 年只有 12-30 一个净值点时，首末月都是 12 月，只看月份会误判为完整年。
    first_year = int(table["year"].iloc[0])
    last_year = int(table["year"].iloc[-1])
    for idx, row in table.iterrows():
        year = int(row["year"])
        begin = pd.Timestamp(row["start_date"])
        finish = pd.Timestamp(row["end_date"])
        covered = (finish - begin).days
        partial = False
        # 首年：起点晚于 1 月 8 日（避开元旦假期）视为不完整
        if year == first_year and begin > pd.Timestamp(year=year, month=1, day=8):
            partial = True
        # 尾年：终点早于 12 月 24 日（避开年末最后一周）视为不完整
        if year == last_year and finish < pd.Timestamp(year=year, month=12, day=24):
            partial = True
        # 中间年份：跨度不足也算不完整
        if covered < FULL_YEAR_MIN_DAYS and not (year == first_year and begin <= pd.Timestamp(year=year, month=1, day=8)):
            partial = True
        table.at[idx, "is_partial"] = partial

    total_return = float(series.iloc[-1] - 1.0)
    total_log = float(np.log1p(total_return)) if total_return > -1 else np.nan
    if np.isfinite(total_log) and abs(total_log) > CONTRIBUTION_MIN_LOG:
        table["contribution"] = np.log1p(table["return"]) / total_log
    else:
        # 总收益接近 0 时「份额」不稳定（分母趋于 0），不如明确留空
        table["contribution"] = np.nan
    table.attrs["total_return"] = total_return
    table.attrs["contribution_unstable"] = not (np.isfinite(total_log) and abs(total_log) > CONTRIBUTION_MIN_LOG)

    ordered = [
        "year",
        "start_date",
        "end_date",
        "start_value",
        "end_value",
        "return",
        "contribution",
        "max_dd",
        "sharpe",
        "volatility",
        "days",
        "is_partial",
    ]
    return table[ordered].reset_index(drop=True)


def rolling_windows(
    value_df: Any,
    window_years: int = 3,
    column: str = "strategy_value",
    step_years: int = 1,
) -> pd.DataFrame:
    """按固定年数滚动切窗，评估「任意起点持有 N 年」的收益分布。

    Args:
        value_df: 净值表或 Series。
        window_years: 窗口长度（年）。
        column: 净值列名。
        step_years: 窗口起点间隔（年）。

    Returns:
        pd.DataFrame: 每窗一行，列 ``start``/``end``/``years``/``return``/
        ``cagr``/``max_dd``/``sharpe``/``volatility``。

    Raises:
        ValueError: ``window_years`` 或 ``step_years`` 非正。

    Note:
        **为什么需要它**：单年只有约 243 个交易日，双均线 ``2/23`` 一年才
        20 笔交易 —— 单年夏普的置信区间宽到几乎没有判别力。滚动窗口把
        「任意起点持有 N 年」的分布摊开，比单个数字更诚实。

        **起点取「该年第一个净值日」，终点取「起点 + N 年 − 1 天」之前的
        最后一个净值日。** 相邻窗口因此**有重叠** —— 这是滚动评估的预期
        行为，但重叠窗口的样本不独立，**不要据此算显著性检验**。

        ``actual_years < window_years - 0.5`` 的窗口被丢弃。没有这道闸，
        末尾会产出「1.2 年」这种伪窗口，和真 3 年窗口混在一起算中位数。
    """
    if window_years <= 0:
        raise ValueError(f"window_years 必须为正，收到 {window_years}")
    if step_years <= 0:
        raise ValueError(f"step_years 必须为正，收到 {step_years}")

    series = _to_series(value_df, column)
    if series.empty:
        return pd.DataFrame()

    start_year = series.index[0].year
    end_year = series.index[-1].year

    rows: list[dict[str, Any]] = []
    for year in range(start_year, end_year + 1, step_years):
        window_start = series.index[series.index.year == year]
        if len(window_start) == 0:
            continue
        begin = window_start[0]
        # 窗口终点：起点 + N 年，再回退 1 天，保证恰好覆盖 N 个自然年
        limit = begin + pd.DateOffset(years=window_years) - pd.Timedelta(days=1)
        block = series[(series.index >= begin) & (series.index <= limit)]
        if len(block) < 2:
            continue
        # 窗口必须真正跨满 N 年，否则末尾会产出「1.2 年」这种伪窗口
        actual_years = (block.index[-1] - begin).days / 365.25
        if actual_years < window_years - 0.5:
            continue

        values = block.to_numpy(dtype=float)
        daily = values[1:] / values[:-1] - 1.0
        total = float(values[-1] / values[0] - 1.0)
        rows.append(
            {
                "start": begin.strftime("%Y-%m-%d"),
                "end": block.index[-1].strftime("%Y-%m-%d"),
                "years": round(actual_years, 2),
                "return": total,
                "cagr": float((1 + total) ** (1 / actual_years) - 1) if actual_years > 0 else np.nan,
                "max_dd": max_drawdown(block),
                "sharpe": _annualized_sharpe(daily),
                "volatility": float(np.std(daily, ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR)) if len(daily) > 1 else np.nan,
            }
        )
    return pd.DataFrame(rows)


def attribution_as_text(yearly: pd.DataFrame, rolling: pd.DataFrame | None = None) -> str:
    """把归因表格式化成可读文本。

    Args:
        yearly: :func:`yearly_attribution` 的返回。
        rolling: :func:`rolling_windows` 的返回（可选）。

    Returns:
        str: 多行文本。

    Note:
        **不完整年份要标记出来**，否则读者会把它和完整年份直接比较 ——
        首尾年通常只有几个月，收益自然小。
    """
    if yearly is None or yearly.empty:
        return "年度归因：无数据"
    lines = ["年度归因", ""]
    lines.append(f"{'年份':<6}{'收益':>10}{'贡献':>10}{'回撤':>10}{'夏普':>8}{'天数':>7}  ")
    for _, row in yearly.iterrows():
        year = int(row["year"])
        mark = " *" if bool(row.get("is_partial")) else "  "
        ret = f"{row['return']:.2%}" if np.isfinite(row["return"]) else "n/a"
        contrib = f"{row['contribution']:.1%}" if np.isfinite(row.get("contribution", np.nan)) else "n/a"
        dd = f"{row['max_dd']:.2%}" if np.isfinite(row["max_dd"]) else "n/a"
        sharpe = f"{row['sharpe']:.2f}" if np.isfinite(row["sharpe"]) else "n/a"
        lines.append(f"{year:<6}{ret:>10}{contrib:>10}{dd:>10}{sharpe:>8}{int(row['days']):>7}{mark}")

    total = yearly.attrs.get("total_return")
    if total is not None:
        lines.append("")
        lines.append(f"整段总收益 {total:.2%}（= prod(1+各年) - 1）")
    if yearly.attrs.get("contribution_unstable"):
        lines.append("注：总收益接近 0，年度贡献占比不稳定，已置空。")
    if any(yearly["is_partial"]):
        lines.append("注：* 表示该年不完整（首尾年份或数据缺口）。")

    if rolling is not None and not rolling.empty:
        lines.append("")
        lines.append("滚动窗口")
        bad = rolling[~np.isfinite(rolling["sharpe"])]
        lines.append(
            f"  {len(rolling)} 个窗口，收益 {rolling['return'].min():.2%} ~ {rolling['return'].max():.2%}，" f"中位 {rolling['return'].median():.2%}"
        )
        if len(bad):
            lines.append(f"  其中 {len(bad)} 个窗口无法计算夏普（波动退化）")
    return "\n".join(lines)


__all__ = [
    "CONTRIBUTION_MIN_LOG",
    "FULL_YEAR_MIN_DAYS",
    "TRADING_DAYS_PER_YEAR",
    "attribution_as_text",
    "cagr",
    "max_drawdown",
    "rolling_windows",
    "yearly_attribution",
]
