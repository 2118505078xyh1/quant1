"""ETF 组合层**纯计算内核**：再平衡回测、指标、相关性。

为什么从 ``scripts/etf.py`` 拆出来
----------------------------------
``scripts/etf.py`` 原本 1,124 行、23 个顶层定义，混着五类职责：

1. **数据读取**（DuckDB 查询 → 宽表，需要 IO）；
2. **纯计算内核**（再平衡循环、净值 → 指标、相关矩阵 —— 只吃 DataFrame）；
3. **时点选池与配权**（依赖上面两者）；
4. **走前编排**（把 1~3 串起来）；
5. **CLI 与报告**（argparse、打印表格）。

第 2 类是**纯函数**、无 IO、无配置依赖，是最该独立出来的一段：它被测得最多
（10 个测试直接调 ``backtest``），也最容易被别处复用。混在脚本里意味着
「只想算个再平衡净值」也要把 argparse 与 DuckDB 拉进来。

分工：

* 本模块 —— 只有 ``numpy`` / ``pandas``，**不读库、不打印、不解析参数**；
* :mod:`quant1.scripts.etf` —— 取数、选池、配权、走前、CLI，并**重新导出**
  本模块的全部符号（向后兼容 ``E.backtest`` 这类访问方式）。

关键口径（旧项目的血泪教训，随代码一起搬过来）
-----------------------------------------------
1. **按份额持有、期末重置金额**，不是「每天按权重加权收益率」—— 后者等价于
   **每日再平衡**，会把波动率压低、夏普虚高（实测差异可达 0.1 以上）。
2. **再平衡日必须自己按整数月分组**：``to_period("6M")`` 里的 ``M`` 是**月**，
   会把「半年」静默变成「每月」；``to_period("3Q")`` 会退化成 ``2Q``。
   两个别名都不报错。
3. **期频净值不能按 252 天年化**：年度调仓只有 5 个净值点，按 252 天放大后
   夏普变成 3.98 / −6.99 这种荒谬数字。
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import pandas as pd

#: 调仓频率 -> 每个月数。``1Y`` 是 12 个月，**不是** ``1M``。
FREQ_MONTHS: dict[str, int] = {"1M": 1, "3M": 3, "6M": 6, "12M": 12, "1Y": 12}

#: 年化用的自然日基数（含闰年）。
DAYS_PER_YEAR = 365.25


# --------------------------------------------------------------------------
# 再平衡日
# --------------------------------------------------------------------------


def rebalance_dates(index: pd.DatetimeIndex, freq: str = "6M") -> list:
    """算出再平衡日（每个周期的**最后一个**交易日）。

    Args:
        index: 交易日序列。
        freq: ``"1M"`` / ``"3M"`` / ``"6M"`` / ``"12M"`` / ``"1Y"``。

    Returns:
        list: 再平衡日列表（**含首日**）。

    Raises:
        ValueError: ``freq`` 不支持。

    Note:
        用「该期间内最后一个交易日」而不是固定日历日 —— 6/30 或 12/31 可能是
        周末 / 节假日，固定日历日会拿到一个不存在的价格。

        **不能靠 pandas 的 period 别名**：``to_period("6M")`` 里的 ``M`` 是
        **月**，它会把 6M 解析成**月度** period（实测输出 2021-11/2021-12/…，
        即每月再平衡）；而 ``to_period("3Q")`` / ``"4Q"`` 会**静默退化成
        ``2Q``（实测三者输出完全相同）。这两个别名都不报错 —— 前者让
        「半年再平衡」偷偷变成「每月再平衡」，后者让「年度再平衡」变「半年」。
        所以这里自己按 ``月序号 // 周期月数`` 分组。

        以 **2020-01** 为锚点做整数分组（跨年也不会断）。

        **首日单独加进去**（``out = [idx[0]]``）：建仓回测需要第 0 天作为起点。
        第一个周期的末日本身可能是当月末，与首日不同，所以首日要显式补。
    """
    if freq not in FREQ_MONTHS:
        raise ValueError(f"freq 只支持 {sorted(FREQ_MONTHS)}，收到 {freq!r}")
    if len(index) == 0:
        return []
    step = FREQ_MONTHS[freq]
    idx = pd.DatetimeIndex(index)
    grp = (idx.year * 12 + idx.month - 1 - (2020 * 12)) // step
    out = [idx[0]]
    for _, pos in pd.Series(range(len(idx)), index=grp).groupby(level=0):
        last = idx[int(pos.iloc[-1])]
        if last not in out:
            out.append(last)
    return sorted(out)


def rebalance_points(index: pd.DatetimeIndex, freq: str) -> list:
    """算出调仓**时点**（每个周期的最后一个交易日）—— **不含首日**。

    Args:
        index: 交易日序列。
        freq: 同 :func:`rebalance_dates`。

    Returns:
        list: 调仓时点。

    Raises:
        ValueError: ``freq`` 不支持。

    Note:
        **不含首日** —— 直接按周期分组取每个周期的最后一个交易日，第一个周期
        只取到它自己的末日（可能是当月末，不是 ``index[0]``）。而
        :func:`rebalance_dates` 是「首日 + 各周期末日」。

        两者必须区分：建仓回测需要首日作为起点（第一笔买入发生在第 0 天），
        走前选股不需要（第一期必须先有回看窗口，且首日不可能同时是调仓点）。
    """
    if freq not in FREQ_MONTHS:
        raise ValueError(f"freq 只支持 {sorted(FREQ_MONTHS)}，收到 {freq!r}")
    if len(index) == 0:
        return []
    step = FREQ_MONTHS[freq]
    idx = pd.DatetimeIndex(index)
    grp = (idx.year * 12 + idx.month - 1 - (2020 * 12)) // step
    out = []
    for _, pos in pd.Series(range(len(idx)), index=grp).groupby(level=0):
        out.append(idx[int(pos.iloc[-1])])
    return sorted(out)


# --------------------------------------------------------------------------
# 回测
# --------------------------------------------------------------------------


def _target_weights(cols: Sequence[str], weights: dict[str, float] | None, equal: bool = True) -> np.ndarray:
    """把 ``{code: 权重}`` 归一化成与 ``cols`` 对齐的数组。

    Args:
        cols: 列顺序。
        weights: 权重字典；``None`` 且 ``equal`` 时等权。
        equal: ``weights is None`` 时是否等权；``False`` 则报错。

    Returns:
        np.ndarray: 归一化权重，和 = 1。

    Raises:
        ValueError: 权重和为 0，或 ``weights is None`` 且 ``equal=False``。
    """
    n = len(cols)
    if weights is None:
        if not equal:
            raise ValueError("weights 不能为 None")
        return np.full(n, 1.0 / n)
    raw = np.array([float(weights.get(c, 0.0)) for c in cols], dtype=float)
    total = float(raw.sum())
    if total <= 0:
        raise ValueError("权重和必须 > 0")
    return raw / total


def _run_rebalance(
    px: pd.DataFrame,
    weights: dict[str, float] | None = None,
    rebalance: str = "6M",
    *,
    record_weights: bool = False,
) -> tuple[pd.Series, pd.DataFrame | None]:
    """再平衡回测内核 —— :func:`backtest` 与 :func:`backtest_with_weights` 共用。

    Args:
        px: 复权收盘价宽表（index=date，columns=code）。
        weights: ``code -> 权重``；``None`` 表示等权。
        rebalance: 再平衡频率，``"none"`` 表示不再平衡。
        record_weights: 是否记录每次再平衡后的实际权重。

    Returns:
        tuple: ``(净值, 权重表或 None)``。净值起点归一化为 1.0。

    Raises:
        ValueError: 有效价格不足 2 只。

    Note:
        **按份额持有，只在再平衡日把金额拉回目标权重。** 旧项目为此写了两个
        几乎相同的循环（``backtest`` 与 ``backtest_with_weights``），差别只有
        「记不记权重」—— 两个循环各自演化就会出现「加权的和不加权的净值
        不一样」这种无法解释的差异。

        ``px.dropna()`` 会**丢掉任何一列缺失的整行** —— 这是有意的：组合
        回测要求所有标的同时有价，否则「某只停牌期间净值不变」会被当成
        真实收益。代价是历史最短的那只决定了共同区间。
    """
    work = px.dropna()
    if work.empty or work.shape[1] < 2:
        raise ValueError("有效价格不足（至少 2 只）")
    cols = list(work.columns)
    w = _target_weights(cols, weights)

    dates = work.index
    reb = set() if rebalance == "none" else set(rebalance_dates(dates, rebalance))
    prices0 = work.iloc[0].to_numpy(dtype=float)
    shares = np.where(prices0 > 0, w / prices0, 0.0)

    nav_vals: list[float] = []
    rows: list[dict] = []
    for di, d in enumerate(dates):
        p = work.iloc[di].to_numpy(dtype=float)
        reb_today = di > 0 and d in reb
        if reb_today:
            total = float(np.sum(shares * p))
            shares = np.where(p > 0, w * total / p, 0.0)
        value = float(np.sum(shares * p))
        nav_vals.append(value)
        if record_weights and d in reb:
            # **两层判据必须分开**（旧实现的行为，逐字保留）：
            #
            # * 外层 ``d in reb`` 含**首日** —— 首日虽然不是「再平衡」，但它
            #   确定了建仓后的初始权重，所以也写一行权重；
            # * 内层 ``reb_today`` 才写事件标记行（首日只是建仓，不是再平衡）。
            #
            # 合并成一个 ``if reb_today`` 会让权重表少一行（实测 9 vs 10），
            # 与历史报告对不上。事件行的 code 列全是 NaN，看起来像坏数据 ——
            # 那是旧实现 concat 的产物，保留是为了对照。
            if reb_today:
                rows.append({"date": d, "rebalanced": True})
            vals = shares * p
            tot = float(vals.sum())
            rows.append({"date": d, **{c: (float(v / tot) if tot > 0 else float("nan")) for c, v in zip(cols, vals, strict=True)}})

    nav = pd.Series(nav_vals, index=dates)
    nav = nav / nav.iloc[0]
    if not record_weights:
        return nav, None
    return nav, pd.DataFrame(rows)


def backtest(px: pd.DataFrame, weights: dict[str, float] | None = None, rebalance: str = "6M") -> pd.Series:
    """按份额持有 + 定期重置金额的组合回测。

    Args:
        px: 复权收盘价宽表（index=date，columns=code）。
        weights: ``code -> 权重``；``None`` 表示等权。权重会归一化。
        rebalance: ``"1M"`` / ``"3M"`` / ``"6M"`` / ``"12M"`` / ``"1Y"`` / ``"none"``。

    Returns:
        pd.Series: 净值（起点 1.0）。

    Raises:
        ValueError: 有效价格不足 2 只。

    Note:
        **不是每日按权重加权收益率** —— 后者等价于每日再平衡，会把波动率
        压低、夏普虚高。详见 :func:`_run_rebalance`。
    """
    nav, _ = _run_rebalance(px, weights, rebalance, record_weights=False)
    return nav


def backtest_with_weights(
    px: pd.DataFrame, weights: dict[str, float] | None = None, rebalance: str = "6M", *, _rebalance_first: bool = False
) -> tuple[pd.Series, pd.DataFrame]:
    """同 :func:`backtest`，但**额外返回每次再平衡后的实际权重表**。

    Args:
        px: 复权收盘价宽表。
        weights: ``code -> 权重``；``None`` 等权。
        rebalance: 再平衡频率。
        _rebalance_first: 保留参数（历史调用方按位置传过），当前无行为差异。

    Returns:
        tuple: ``(净值, 权重表)``。权重表列含 ``date`` 与各 code。
    """
    del _rebalance_first
    nav, table = _run_rebalance(px, weights, rebalance, record_weights=True)
    return nav, table if table is not None else pd.DataFrame()


# --------------------------------------------------------------------------
# 指标
# --------------------------------------------------------------------------


def metrics(nav: pd.Series) -> dict[str, float]:
    """净值 → 年化 / 夏普 / 最大回撤 / 卡玛 / 累计。

    Args:
        nav: 归一化净值（起点 1.0，**日频**）。

    Returns:
        dict: ``cagr`` / ``sharpe`` / ``max_dd`` / ``calmar`` / ``total``。
        样本不足 3 个点时全部为 ``nan``。

    Note:
        夏普**不扣无风险利率**（与旧脚本一致，报告里要说明）。要扣 rf 请用
        :func:`~quant1.metrics.performance` 的口径。

        ``TRADING_DAYS_PER_YEAR`` 从 :mod:`quant1.metrics.performance` 取
        （**244**），不写死 252 —— 旧项目有 244 与 252 两个值在同时使用，
        同一个夏普换个模块就变 1.6%。
    """
    from quant1.metrics.attribution import cagr, max_drawdown
    from quant1.metrics.performance import TRADING_DAYS_PER_YEAR

    s = nav.dropna()
    nan = float("nan")
    if len(s) < 3:
        return {"cagr": nan, "sharpe": nan, "max_dd": nan, "calmar": nan, "total": nan}
    c = float(cagr(s))
    dd = float(max_drawdown(s))
    r = s.pct_change(fill_method=None).dropna()
    sd = float(r.std(ddof=1))
    sharpe = float(r.mean() / sd * math.sqrt(TRADING_DAYS_PER_YEAR)) if sd > 1e-12 else nan
    return {
        "cagr": c,
        "sharpe": sharpe,
        "max_dd": dd,
        "calmar": c / abs(dd) if abs(dd) > 1e-9 else nan,
        "total": float(s.iloc[-1] / s.iloc[0] - 1),
    }


def period_stats(nav: pd.Series, periods: pd.DataFrame) -> dict[str, float]:
    """按期净值计算年化 / 夏普 / 回撤 —— **按实际持有天数**年化。

    Args:
        nav: 每期一个点的净值序列（index 是调仓日）。
        periods: 走前回测的 ``periods`` 表（含 ``ret`` 列）。

    Returns:
        dict: ``cagr`` / ``sharpe`` / ``max_dd`` / ``calmar`` / ``n_days`` /
        ``per_year``。

    Note:
        **不能直接套 :func:`metrics`** —— 它假设序列每个点是一天，用
        ``sqrt(244)`` 年化。而走前净值只有 5~23 个点（年度调仓 5 期），
        按 244 天放大后夏普会变成 3.98 / −6.99 这种荒谬数字。

        这是**期频夏普**，与日频夏普**不可直接比较** —— 报告里必须说明。

        年化期数要用**整个回测区间的天数**，不能用净值首末点：净值序列
        只有「每期一个点」，首末相隔 = (期数−1) 个周期，会系统性低估
        （年度 5 期会算成 4 年 → ``per_year`` = 1.25 而非 1.0）。
    """
    from quant1.metrics.attribution import cagr, max_drawdown

    s = nav.dropna()
    nan = float("nan")
    if len(s) < 2 or periods is None or periods.empty:
        return dict.fromkeys(["cagr", "sharpe", "max_dd", "calmar", "n_days", "per_year"], nan)
    c = float(cagr(s))
    dd = float(max_drawdown(s))
    span_days = (s.index[-1] - s.index[0]).days
    n = len(periods)
    per_year = n / (span_days / DAYS_PER_YEAR) if span_days > 0 else 1.0
    r = periods["ret"].to_numpy(dtype=float)
    sd = float(r.std(ddof=1)) if len(r) > 1 else 0.0
    sharpe = float(r.mean() / sd * math.sqrt(per_year)) if sd > 1e-12 else nan
    return {
        "cagr": c,
        "sharpe": sharpe,
        "max_dd": dd,
        "calmar": c / abs(dd) if abs(dd) > 1e-9 else nan,
        "n_days": float(span_days),
        "per_year": float(per_year),
    }


def corr_table(px: pd.DataFrame) -> pd.DataFrame:
    """日收益相关矩阵。"""
    return px.pct_change(fill_method=None).dropna().corr()


__all__ = [
    "DAYS_PER_YEAR",
    "FREQ_MONTHS",
    "_run_rebalance",
    "_target_weights",
    "backtest",
    "backtest_with_weights",
    "corr_table",
    "metrics",
    "period_stats",
    "rebalance_dates",
    "rebalance_points",
]
