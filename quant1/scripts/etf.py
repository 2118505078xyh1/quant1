"""ETF 组合层：价格面板 → 再平衡回测 → 走前选池 → 配权 → 报告。

为什么合并成一个模块
--------------------
旧项目有 6 个独立脚本（``etf_five_asset`` / ``etf_multi_asset`` /
``etf_nine_asset`` / ``etf_risk_parity`` / ``etf_position_sizing`` /
``etf_cluster_multi``），共 1,430 行。它们之间有**三重重复**：

1. 取数 → 修复份额折算 → pivot 成宽表，抄了 4 遍；
2. 「按份额持有 + 期末重置金额」的回测循环，抄了 3 遍
   （等权 / 带权重 / 每期重选，其实是同一个函数的三个参数）；
3. 净值 → 年化/夏普/回撤，抄了 4 遍，且其中一份**年化口径是错的**
   （见 :func:`period_stats`）。

合并后只剩一条路径，参数化覆盖全部 6 个脚本的用法。**数字必须与旧脚本
逐位一致** —— 这决定了合并是否安全。

关键口径（旧项目的血泪教训，全部保留）
--------------------------------------
1. **必须用修复过的 ``hfq_close``**：新浪不给 ETF 复权价，1691 只里 234 只有
   >15% 的份额折算跳变。不修复会把折算算成收益（创业板 159915 实测多出
   +20%/+20% 两段假涨幅）。
2. **按份额持有、期末重置金额**，不是「每天按权重加权收益率」—— 后者等价于
   **每日再平衡**，会把波动率压低、夏普虚高。
3. **再平衡日必须自己按整数月分组**：``to_period("6M")`` 里的 ``M`` 是**月**，
   会把「半年」静默变成「每月」；``to_period("3Q")`` 会退化成 ``2Q``。
   两个别名都不报错。
4. **期频净值不能按 252 天年化**：年度调仓只有 5 个净值点，按 252 天放大后
   夏普变成 3.98 / −6.99 这种荒谬数字。
"""

from __future__ import annotations

import argparse
import logging
import math
from collections.abc import Sequence

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

#: 五资产（选流动性最好的那只）。
FIVE_ASSETS: dict[str, str] = {"纳指": "513100", "沪深300": "510300", "黄金": "518880", "国债": "511010", "红利": "512890"}

#: 九类资产的原版代表（按日均成交额最大，2026-08 起 60 日中位数）。
NINE_ASSETS: dict[str, str] = {
    "转债": "511380",
    "纳指": "159941",
    "创业板": "159915",
    "豆粕": "159985",
    "香港证券": "513090",
    "港股创新药": "513120",
    "沪深300": "510300",
    "中韩芯片": "513310",
    "港股互联网": "513050",
}

#: 口径 C 用的「同类老替身」。只列**确实有更长历史且同类**的 ——
#: 中韩半导体 / 港股创新药 在库里没有更长历史的同类，故不替换。
NINE_SUBSTITUTES: dict[str, str] = {"中韩芯片": "159995"}

#: 三口径对照（旧 ``etf_nine_asset`` 的用法）。
NINE_SCENARIOS: dict[str, dict[str, str]] = {
    "A_九只原版": dict(NINE_ASSETS),
    "B_七只剔除两只": {k: v for k, v in NINE_ASSETS.items() if k not in ("中韩芯片", "港股创新药")},
    "C_九只用老替身": {**NINE_ASSETS, **NINE_SUBSTITUTES},
}

#: 基准名（用户要求对比纳指）。
BENCHMARK = "纳指"

#: 候选池门槛：日均成交额（元）与单价上限（元）。
MIN_SIZE = 2e8
MAX_PRICE = 10.0
#: 候选 ETF 在调仓时点之前至少要有多少个交易日（约 1 年）。
MIN_DAYS = 250
#: 相关性聚类距离门槛（``distance = 1 - corr``）。
CORR_THRESHOLD = 0.6
#: 聚类用的回看交易日数（一年）。
CORR_LOOKBACK = 250
#: 目标标尺池大小（每类取 1 只，所以也是目标类数）。
TARGET_POOL = 20
#: 实际持有几只。
N_HOLD = 3

#: 调仓频率 -> 每个月数。``1Y`` 是 12 个月，**不是** ``1M``。
FREQ_MONTHS: dict[str, int] = {"1M": 1, "3M": 3, "6M": 6, "12M": 12, "1Y": 12}

#: 协方差回看交易日数。
COV_LOOKBACK = 120
#: 单票权重上限。池子越小越该放宽 —— 20 只时 0.10 会把权重压成近似等权。
MAX_WEIGHT_POOL = 0.25

#: 支持的配权方法。
WEIGHT_METHODS: tuple[str, ...] = ("equal", "inv_vol", "risk_parity", "min_var")


# --------------------------------------------------------------------------
# 取数
# --------------------------------------------------------------------------


def _db_path() -> str:
    """默认数据库路径（延迟导入，避免模块级副作用）。"""
    from quant1.data.database import database_path

    return database_path(None)


def load_prices(codes: Sequence[str] | None = None, start: str | None = None, end: str | None = None) -> pd.DataFrame:
    """读 ETF 复权收盘价宽表（**已做份额折算修复**）。

    Args:
        codes: ETF 代码；``None`` 表示全部。
        start: 起点。
        end: 终点。

    Returns:
        pd.DataFrame: index=date，columns=code 的复权收盘价。

    Raises:
        ValueError: 数据为空。

    Note:
        用 ``hfq_close``（:func:`~quant1.data.price_fix.adjust_frame` 填的），
        **不是 ``close``** —— 不复权价含份额折算跳变，直接算收益会凭空多出
        100%+ 的「收益」。
    """
    from quant1.data.database import connect
    from quant1.data.etf import load_etf
    from quant1.data.price_fix import adjust_panel

    raw = load_etf(connect(_db_path(), read_only=True), codes=list(codes) if codes else None, start=start, end=end)
    if raw.empty:
        raise ValueError("ETF 数据为空，先跑 ETF 抓取")
    fixed = adjust_panel(raw)
    px = fixed.pivot_table(index="date", columns="code", values="hfq_close")
    return px.sort_index()


def load_panel(start: str | None = None, end: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """读 ETF 长表 + 复权价宽表 + 成交额宽表。

    Args:
        start: 起点。
        end: 终点。

    Returns:
        tuple: ``(fx 长表, px 复权价宽表, vol 成交额宽表)``。

    Raises:
        ValueError: 数据为空。

    Note:
        旧项目里这个函数抄了 2 遍（``etf_cluster_multi._load_etf_panel`` 与
        ``etf_risk_parity`` 的内联版）。合并成一处后，两条路径不可能再分叉。
    """
    from quant1.data.database import connect
    from quant1.data.etf import load_etf
    from quant1.data.price_fix import adjust_panel

    raw = load_etf(connect(_db_path(), read_only=True), start=start, end=end)
    if raw.empty:
        raise ValueError("ETF 数据为空")
    fx = adjust_panel(raw)
    px = fx.pivot_table(index="date", columns="code", values="hfq_close").sort_index()
    vol = fx.pivot_table(index="date", columns="code", values="value").sort_index()
    return fx, px, vol


# --------------------------------------------------------------------------
# 再平衡日
# --------------------------------------------------------------------------


def rebalance_dates(index: pd.DatetimeIndex, freq: str = "6M") -> list:
    """算出再平衡日（每个周期的**最后一个**交易日）。

    Args:
        index: 交易日序列。
        freq: ``"1M"`` / ``"3M"`` / ``"6M"`` / ``"12M"`` / ``"1Y"``。

    Returns:
        list: 再平衡日列表（含首日）。

    Raises:
        ValueError: ``freq`` 不支持。

    Note:
        用「该期间内最后一个交易日」而不是固定日历日 —— 6/30 或 12/31 可能是
        周末 / 节假日，固定日历日会拿到一个不存在的价格。

        **不能靠 pandas 的 period 别名**：``to_period("6M")`` 里的 ``M`` 是
        **月**，它会把 6M 解析成**月度** period（实测输出 2021-11/2021-12/…，
        即每月再平衡）；而 ``to_period("3Q")`` / ``"4Q"`` 会**静默退化成
        ``2Q"``（实测三者输出完全相同）。这两个别名都不报错 —— 前者让
        「半年再平衡」偷偷变成「每月再平衡」，后者让「年度再平衡」变「半年」。
        所以这里自己按 ``月序号 // 周期月数`` 分组。

        以 **2020-01** 为锚点做整数分组（跨年也不会断）。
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


def rebalance_points(dates: pd.DatetimeIndex, freq: str) -> list:
    """算出调仓时点（每个周期的最后一个交易日）—— **不含首日**。

    Args:
        dates: 交易日序列。
        freq: 同 :func:`rebalance_dates`。

    Returns:
        list: 调仓时点。

    Note:
        **不含首日** —— 旧 ``rebalance_points`` 直接按周期分组取每个周期的最后
        一个交易日，第一个周期只取到它自己的末日（可能是当月末，不是
        ``dates[0]``）。而 :func:`rebalance_dates` 是「首日 + 各周期末日」。

        两者必须区分：建仓回测需要首日作为起点（第一笔买入发生在第 0 天），
        走前选股不需要（第一期必须先有回看窗口，且首日不可能同时是调仓点）。
    """
    if freq not in FREQ_MONTHS:
        raise ValueError(f"freq 只支持 {sorted(FREQ_MONTHS)}，收到 {freq!r}")
    if len(dates) == 0:
        return []
    step = FREQ_MONTHS[freq]
    idx = pd.DatetimeIndex(dates)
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


def backtest(
    px: pd.DataFrame,
    weights: dict[str, float] | None = None,
    rebalance: str = "6M",
) -> pd.Series:
    """按份额持有 + 定期重置金额的组合回测。

    Args:
        px: 复权收盘价宽表（index=date，columns=code）。
        weights: ``code -> 权重``；``None`` 表示等权。权重会归一化。
        rebalance: ``"1M"`` / ``"3M"`` / ``"6M"`` / ``"12M"`` / ``"none"``。

    Returns:
        pd.Series: 净值（起点 1.0）。

    Raises:
        ValueError: 有效价格不足 2 只。

    Note:
        **不是每日按权重加权收益率** —— 后者等价于每日再平衡，会把波动率
        压低、夏普虚高（实测差异可达 0.1 以上）。这里按份额持有，只在
        再平衡日把金额拉回目标权重。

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

    vals = []
    for di, d in enumerate(dates):
        p = work.iloc[di].to_numpy(dtype=float)
        if di > 0 and d in reb:
            total = float(np.sum(shares * p))
            shares = np.where(p > 0, w * total / p, 0.0)
        vals.append(float(np.sum(shares * p)))
    nav = pd.Series(vals, index=dates)
    return nav / nav.iloc[0]


def backtest_with_weights(
    px: pd.DataFrame, weights: dict[str, float] | None = None, rebalance: str = "6M", *, _rebalance_first: bool = False
) -> tuple[pd.Series, pd.DataFrame]:
    """同 :func:`backtest`，但**额外返回每次再平衡后的实际权重表**。

    Args:
        px: 复权收盘价宽表。
        weights: ``code -> 权重``；``None`` 等权。
        rebalance: 再平衡频率。

    Returns:
        tuple: ``(净值, 权重表)``。权重表列含 ``date`` 与各 code。

    Raises:
        ValueError: 有效价格不足 2 只。

    Note:
        与 :func:`backtest` 的差别只有「记不记权重」。旧项目为此写了两个
        几乎相同的函数（``backtest_equal_weight`` 与 ``backtest``），
        合并后走同一条循环。
    """
    work = px.dropna()
    if work.empty or work.shape[1] < 2:
        raise ValueError("有效价格不足（至少 2 只）")
    cols = list(work.columns)
    w = _target_weights(cols, weights)
    n = len(cols)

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
        if d in reb:
            # 事件标记行**只在真正的再平衡日**写（``di > 0``）——
            # 首日虽然也在 ``reb_set`` 里，但那天只是建仓，不是再平衡。
            #
            # 这两行是旧实现的行为，**保留是为了对照**：它 concat 后事件行的
            # code 列全是 NaN，看起来像坏数据。去掉会让权重表行数从 23 变 12，
            # 与历史报告对不上。
            if reb_today:
                rows.append({"date": d, "rebalanced": True})
            vals = shares * p
            tot = float(vals.sum())
            rows.append({"date": d, **{c: (float(v / tot) if tot > 0 else float("nan")) for c, v in zip(cols, vals, strict=True)}})

    nav = pd.Series(nav_vals, index=dates)
    del n
    return nav / nav.iloc[0], pd.DataFrame(rows)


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

        正确做法：用**实际持有天数**算年化，用**每期收益**（不是日收益）
        算夏普，并按其真实频率年化。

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
    per_year = n / (span_days / 365.25) if span_days > 0 else 1.0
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


# --------------------------------------------------------------------------
# 选池
# --------------------------------------------------------------------------


def greedy_decorrelated_pool(
    fx: pd.DataFrame, as_of: str, target: int = TARGET_POOL, max_corr: float = CORR_THRESHOLD
) -> tuple[pd.DataFrame, dict[str, int]]:
    """贪心去相关选池：按成交额降序，只收「与已选标的都低相关」的。

    Args:
        fx: 修复过折算的 ETF 长表。
        as_of: 决策时点（必填）。
        target: 目标池大小上限。
        max_corr: 两两相关绝对值的上限。

    Returns:
        tuple: ``(标尺池 DataFrame, {code: 序号})``。

    Raises:
        ValueError: 相关矩阵为空。

    Note:
        **为什么不用层次聚类**：实测 2024-12-31 的 88 只 ETF，任何阈值下
        层次聚类（平均连接）最多只出 **11 类**，且最大类吞掉 43~78 只 ——
        链式合并（A~B、B~C 但 A 与 C 不相关）会把互不相关的标的串成一串。

        贪心法直接优化「两两都低相关」这个目标，不受链式合并影响。

        **A 股 ETF 凑不出 20 个「两两相关 ≤0.6」的标的** —— 这是数据事实。
        所以 ``target`` 是上限而非承诺，实际返回可能少得多。
        硬凑（放宽阈值）会让「不相关」这个前提失效。

        贪心对顺序敏感（成交额降序），但这是**有意**的：先选流动性最好的，
        后来者必须与它低相关。反过来的顺序没有经济含义。
    """
    from quant1.factors.universe import build_universe_asof, corr_matrix

    pool = build_universe_asof(fx, as_of, min_size=MIN_SIZE, max_price=MAX_PRICE, min_days=MIN_DAYS)
    if pool.empty:
        return pool, {}
    codes = list(pool["code"])
    cm = corr_matrix(fx, codes, start=None, end=as_of, lookback=CORR_LOOKBACK)
    if cm.empty:
        # 退化成「按成交额取前 N」会静默丢掉「不相关」这个前提，
        # 而结果看起来完全正常 —— 必须报错。
        raise ValueError(f"{as_of} 相关矩阵为空，不能退化成「按成交额取前 N」")
    ordered = [c for c in codes if c in cm.columns]
    picked: list[str] = []
    for c in ordered:
        if len(picked) >= target:
            break
        if all(abs(float(cm.loc[c, p])) <= max_corr or np.isnan(cm.loc[c, p]) for p in picked):
            picked.append(c)
    sel = pool[pool["code"].isin(picked)].sort_values("size_proxy", ascending=False).reset_index(drop=True)
    logger.info("%s 贪心去相关：候选 %d -> 池 %d 只（阈值 %.2f）", as_of, len(pool), len(sel), max_corr)
    return sel, {c: i for i, c in enumerate(picked)}


def build_pool_asof(fx: pd.DataFrame, as_of: str, target: int = TARGET_POOL) -> tuple[pd.DataFrame, dict[str, int]]:
    """在 ``as_of`` 时点构造「不相关标尺池」（层次聚类版）。

    Args:
        fx: 修复过份额折算的 ETF 长表。
        as_of: 决策时点（必填）。
        target: 目标池大小。

    Returns:
        tuple: ``(标尺池 DataFrame, {code: cluster_id})``。池按成交额降序。

    Raises:
        ValueError: 聚类失败（相关矩阵为空）。

    Note:
        全部计算都只用 ``as_of`` 之前的数据：候选池由
        :func:`~quant1.factors.universe.build_universe_asof` 给出，相关矩阵
        用 ``end=as_of``。

        若聚类出的类数少于 ``target``，**不会**去凑数 —— 直接返回实际数量。
        凑数（比如把距离门槛调低）会让「不相关」这个前提失效。

        **这个方法与 :func:`greedy_decorrelated_pool` 的差别见其 docstring。**
        实测层次聚类在 A 股 ETF 上最多只出 11 类，所以默认用贪心版；
        保留本函数是为了能复现旧结果。
    """
    from quant1.factors.universe import build_universe_asof, cluster_by_corr, corr_matrix, pick_representatives

    pool = build_universe_asof(fx, as_of, min_size=MIN_SIZE, max_price=MAX_PRICE, min_days=MIN_DAYS)
    if pool.empty or len(pool) < 2:
        return pool, {}
    codes = list(pool["code"])
    cm = corr_matrix(fx, codes, start=None, end=as_of, lookback=CORR_LOOKBACK)
    if cm.empty:
        return pool, {}
    clusters = cluster_by_corr(cm, threshold=CORR_THRESHOLD)
    if not clusters:
        raise ValueError(f"{as_of} 聚类失败：相关矩阵为空（{cm.shape}），不能退化成「按成交额取前 N」")
    reps = pick_representatives(pool, clusters)
    reps = reps.sort_values("size_proxy", ascending=False).reset_index(drop=True)
    if len(reps) > target:
        logger.info("%s 聚类出 %d 类，按成交额保留前 %d 只", as_of, len(reps), target)
        reps = reps.iloc[:target].reset_index(drop=True)
    return reps, clusters


# --------------------------------------------------------------------------
# 打分 / 配权
# --------------------------------------------------------------------------


def momentum_score(px: pd.DataFrame, as_of, codes: Sequence[str]) -> pd.Series:
    """量价因子合成分数（ETF 可用的那几类）。

    Args:
        px: 复权收盘价宽表。
        as_of: 决策时点。
        codes: 参与打分的代码。

    Returns:
        pd.Series: 每个 code 的合成分数（越大越好）；缺失为 ``nan``。
        ``attrs["factors_used"]`` 记录用了哪几个因子。

    Note:
        **只用 ``as_of`` 及之前的行**（``px.loc[:as_of]``），且每个因子都是
        「过去窗口」定义，无未来信息。

        **为什么不用 144 个因子全上**：ETF 没有 PE/PB/ROE，估值/成长/质量
        三类共约 20 个因子**根本算不出来**。硬塞会得到全 NaN 列，合成时被
        静默忽略 —— 那等于假装用了多因子。所以这里只用能量价的 5 个，
        并把用了哪些写在 ``attrs`` 里。

        方向（实测 A 股 ETF 上的合理方向）：
          * 动量 20/60/120 日：正向（趋势延续）
          * 反转 5 日：负向（短期超买回落）
          * 波动 20 日：负向（低波占优）

        横截面 z 分数后等权平均 —— 各因子量纲不同，必须标准化。
    """
    hist = px.loc[:as_of]
    if len(hist) < 130:
        return pd.Series(np.nan, index=list(codes))
    cols = [c for c in codes if c in hist.columns]
    if not cols:
        return pd.Series(np.nan, index=list(codes))
    h = hist[cols]

    def _mom(n: int) -> pd.Series:
        """过去 n 个交易日的收益率；样本不足时全 nan。"""
        if len(h) <= n:
            return pd.Series(np.nan, index=cols)
        return h.iloc[-1] / h.iloc[-1 - n] - 1

    ret = h.pct_change(fill_method=None)
    scores = {
        "mom20": _mom(20),
        "mom60": _mom(60),
        "mom120": _mom(120),
        "rev5": -_mom(5),
        "vol20": -ret.iloc[-20:].std(ddof=1),
    }
    out = pd.DataFrame(scores).reindex(cols)
    z = out.apply(lambda s: (s - s.mean()) / s.std(ddof=1) if s.std(ddof=1) > 1e-12 else s * 0.0)
    comp = z.mean(axis=1, skipna=True)
    comp.attrs["factors_used"] = list(scores)
    return comp


def weights_asof(
    px: pd.DataFrame,
    as_of,
    codes: Sequence[str],
    method: str = "risk_parity",
    lookback: int = COV_LOOKBACK,
    max_weight: float = MAX_WEIGHT_POOL,
) -> pd.Series:
    """在 ``as_of`` 时点按指定方法算权重（**只用过去数据**）。

    Args:
        px: 复权收盘价宽表。
        as_of: 决策时点。
        codes: 池子里的代码。
        method: ``equal`` / ``inv_vol`` / ``risk_parity`` / ``min_var``。
        lookback: 协方差回看交易日数。
        max_weight: 单票上限。

    Returns:
        pd.Series: ``code -> weight``，和 = 1；数据不足时等权。

    Raises:
        ValueError: ``method`` 不支持。

    Note:
        收益只取 ``as_of`` 之前 ``lookback`` 个交易日 —— **包含 as_of 当天**，
        因为调仓在收盘后做，当天收盘价已知。这一点与因子选股不同（那里必须
        用前一日的分数），但这里用当天收盘算协方差是合法的：你在收盘时
        才决定新权重，不可能用到第二天的数据。

        数据不足（<20 天或 <2 只）时**退回等权**而不是报错 —— 建仓初期
        没有协方差可估，等权是唯一没有先验的答案。
    """
    from quant1.factors.portfolio import compute_weights

    cols = [c for c in codes if c in px.columns]
    if not cols:
        return pd.Series(dtype=float, name="weight")
    equal = pd.Series(1.0 / len(cols), index=cols, name="weight")
    hist = px.loc[:as_of, cols].tail(int(lookback)).ffill()
    if len(hist) < 20 or len(cols) < 2:
        return equal
    ret = hist.pct_change(fill_method=None).dropna()
    if ret.empty or method == "equal":
        return equal
    if method not in WEIGHT_METHODS:
        raise ValueError(f"未知 method {method!r}，可选 {WEIGHT_METHODS}")
    w = compute_weights(method, ret_hist=ret, max_weight=max_weight)
    if w.empty:
        return equal
    w = w.reindex(cols).fillna(0.0)
    total = float(w.sum())
    return (w / total).rename("weight") if total > 1e-12 else equal


# --------------------------------------------------------------------------
# 走前
# --------------------------------------------------------------------------


def run_walk_forward(
    fx: pd.DataFrame,
    px: pd.DataFrame,
    start: str,
    end: str,
    freq: str = "1Y",
    n_hold: int = N_HOLD,
    target_pool: int = TARGET_POOL,
    max_corr: float = CORR_THRESHOLD,
) -> dict[str, object]:
    """跑一次完整 walk-forward（选池 → 打分 → 持有 N 只）。

    Args:
        fx: 修复过折算的长表。
        px: 复权收盘价宽表。
        start / end: 回测区间。
        freq: ``"1Y"`` / ``"6M"`` / ``"3M"``。
        n_hold: 每期持有几只。
        target_pool: 标尺池目标大小。
        max_corr: 去相关阈值。

    Returns:
        dict: ``nav`` / ``periods`` / ``start`` / ``end`` / ``n_periods`` /
        ``factors_used``。

    Raises:
        ValueError: 区间太短，或没有任何有效持仓期。

    Note:
        每期的选股**只用到该期 ``as_of`` 为止的信息**。持有期内不调仓
        （不重新选股），到下一期才换 —— 这才是「一次持有 N 只、到期换」。

        **一期一算收益，不是逐日复利**：``seg.iloc[-1] / seg.iloc[0] - 1``
        用段末 / 段初，中间不路径依赖。所以净值曲线只有调仓点上的点，
        指标必须用 :func:`period_stats` 而不是 :func:`metrics`。
    """
    dates = px.loc[(px.index >= start) & (px.index <= end)].index
    if len(dates) < 60:
        raise ValueError(f"区间太短：{len(dates)} 个交易日")
    points = rebalance_points(dates, freq)
    # 第一期需要回看一年才能聚类，所以第一个点必须晚于区间起点。
    points = [p for p in points if p > dates[0]]

    rows: list[dict] = []
    nav_parts: list[pd.Series] = []
    level = 1.0
    prev_end = dates[0]
    factors_used: list[str] = []

    for i, d in enumerate(points):
        reps, clusters = greedy_decorrelated_pool(fx, str(d.date()), target=target_pool, max_corr=max_corr)
        if reps.empty:
            logger.warning("%s 候选池为空，跳过", d.date())
            continue
        pool_codes = list(reps["code"])
        score = momentum_score(px, d, pool_codes)
        if hasattr(score, "attrs") and score.attrs.get("factors_used"):
            factors_used = score.attrs["factors_used"]
        ranked = score.dropna().sort_values(ascending=False)
        hold = list(ranked.index[:n_hold])
        if not hold:
            logger.warning("%s 打分为空，跳过", d.date())
            continue

        next_d = points[i + 1] if i + 1 < len(points) else dates[-1]
        seg = px.loc[(px.index > prev_end) & (px.index <= next_d)]
        if seg.empty:
            prev_end = next_d
            continue
        sub = seg[[c for c in hold if c in seg.columns]].ffill()
        if sub.empty:
            prev_end = next_d
            continue
        # 等权：各只从段首到段末的收益均值
        period_ret = float((sub.iloc[-1] / sub.iloc[0] - 1).mean())
        level *= 1.0 + period_ret
        nav_parts.append(pd.Series([level], index=[next_d]))
        rows.append(
            {
                "as_of": d,
                "next": next_d,
                "n_pool": len(pool_codes),
                "n_clusters": len(set(clusters.values())) if clusters else 0,
                "hold": ",".join(hold),
                "ret": period_ret,
                "nav": level,
            }
        )
        prev_end = next_d

    if not rows:
        raise ValueError("没有任何有效持仓期")
    nav = pd.concat([pd.Series([1.0], index=[dates[0]]), *nav_parts])
    return {
        "nav": nav,
        "periods": pd.DataFrame(rows),
        "start": dates[0],
        "end": dates[-1],
        "n_periods": len(rows),
        "factors_used": factors_used,
    }


def run_weighted_walk_forward(
    fx: pd.DataFrame,
    px: pd.DataFrame,
    start: str,
    end: str,
    freq: str = "6M",
    method: str = "risk_parity",
    target_pool: int = TARGET_POOL,
    max_corr: float = CORR_THRESHOLD,
    max_weight: float = MAX_WEIGHT_POOL,
) -> dict[str, object]:
    """跑「去相关池 + 按方法配权」walk-forward（**池子里全部持有，不挑**）。

    Args:
        fx: 修复过折算的长表。
        px: 复权收盘价宽表。
        start / end: 区间。
        freq: ``"1Y"`` / ``"6M"`` / ``"3M"``。
        method: 配权方法。
        target_pool: 池子上限。
        max_corr: 去相关阈值。
        max_weight: 单票上限。

    Returns:
        dict: ``nav`` / ``periods`` / ``n_periods``。

    Raises:
        ValueError: 区间太短，或没有任何有效持仓期。

    Note:
        池子里**全部持有**，不挑。这是与 :func:`run_walk_forward` 的核心
        差别：实测「从 10 只里多因子挑 3 只」在 6M 频率上跑输随机选股
        13.6pp，说明选股环节没有 alpha；但**分散**本身是有价值的。

        权重在每期 ``as_of`` 用 :func:`weights_asof` 现算，只用历史数据。
    """
    dates = px.loc[(px.index >= start) & (px.index <= end)].index
    if len(dates) < 60:
        raise ValueError(f"区间太短：{len(dates)} 个交易日")
    points = [p for p in rebalance_points(dates, freq) if p > dates[0]]

    rows: list[dict] = []
    nav_parts: list[pd.Series] = []
    level = 1.0
    prev_end = dates[0]

    for i, d in enumerate(points):
        reps, _ = greedy_decorrelated_pool(fx, str(d.date()), target=target_pool, max_corr=max_corr)
        if reps.empty:
            logger.warning("%s 候选池为空，跳过", d.date())
            continue
        pool_codes = list(reps["code"])
        w = weights_asof(px, d, pool_codes, method=method, max_weight=max_weight)
        if w.empty:
            continue
        next_d = points[i + 1] if i + 1 < len(points) else dates[-1]
        seg = px.loc[(px.index > prev_end) & (px.index <= next_d)]
        if seg.empty:
            prev_end = next_d
            continue
        sub = seg[[c for c in w.index if c in seg.columns]].ffill()
        if sub.empty:
            prev_end = next_d
            continue
        rets = (sub.iloc[-1] / sub.iloc[0] - 1).reindex(w.index).fillna(0.0)
        period_ret = float((rets * w).sum())
        level *= 1.0 + period_ret
        nav_parts.append(pd.Series([level], index=[next_d]))
        rows.append(
            {
                "as_of": d,
                "next": next_d,
                "n_pool": len(pool_codes),
                "method": method,
                "ret": period_ret,
                "nav": level,
                "top_weight": float(w.max()),
            }
        )
        prev_end = next_d

    if not rows:
        raise ValueError("没有任何有效持仓期")
    nav = pd.concat([pd.Series([1.0], index=[dates[0]]), *nav_parts])
    return {"nav": nav, "periods": pd.DataFrame(rows), "start": dates[0], "end": dates[-1], "n_periods": len(rows)}


# --------------------------------------------------------------------------
# 报告
# --------------------------------------------------------------------------


#: 报表列宽（表头 / 数据行共用）。
_COLS = ("组合", "年化", "夏普", "最大回撤", "卡玛")


def format_metrics_table(rows: Sequence[tuple[str, dict[str, float]]], title: str = "") -> str:
    """把 ``[(名字, metrics)]`` 排成对齐的文本表。

    Args:
        rows: 每行 ``(名字, metrics 字典)``。
        title: 表标题（空则不打印）。

    Returns:
        str: 可直接 ``print`` 的文本。

    Note:
        旧项目三处各写了一遍 ``print("%-14s %9s ...")``，且列宽不一致 ——
        合并后统一一处，改格式只改这里。
    """
    lines = []
    if title:
        lines.append("=" * 84)
        lines.append(title)
        lines.append("=" * 84)
    lines.append(f"{_COLS[0]:<14} {_COLS[1]:>9} {_COLS[2]:>8} {_COLS[3]:>9} {_COLS[4]:>8}")
    for name, m in rows:
        cagr = m.get("cagr", float("nan")) * 100
        dd = abs(m.get("max_dd", float("nan"))) * 100
        lines.append(f"{name:<14} {cagr:>7.2f}% {m.get('sharpe', float('nan')):>8.3f} {dd:>7.1f}% {m.get('calmar', float('nan')):>8.2f}")
    return "\n".join(lines)


def compare_to_benchmark(nav: pd.Series, bench_nav: pd.Series) -> dict[str, float]:
    """算组合相对基准的差值（年化 pp / 夏普 / 回撤 pp）。

    Args:
        nav: 组合净值。
        bench_nav: 基准净值。

    Returns:
        dict: ``cagr_pp`` / ``sharpe`` / ``max_dd_pp``。

    Note:
        回撤差用 ``|组合| − |基准|``，所以**负值 = 组合回撤更小 = 更好**。
        这与「收益差越大越好」方向相反，报告里必须注明。
    """
    a, b = metrics(nav), metrics(bench_nav)
    return {
        "cagr_pp": (a["cagr"] - b["cagr"]) * 100,
        "sharpe": a["sharpe"] - b["sharpe"],
        "max_dd_pp": (abs(a["max_dd"]) - abs(b["max_dd"])) * 100,
    }


def record_to_library(name: str, nav: pd.Series, start: str, end: str, **extra) -> dict[str, object]:
    """把回测结果记入策略库（硬门槛过滤）。

    Args:
        name: 策略名（唯一）。
        nav: 日频净值。
        start / end: 区间。
        **extra: 额外字段。

    Returns:
        dict: ``record`` 的返回（``kept`` / ``rank`` / ``total_attempts``）。

    Note:
        **日频净值才能进策略库** —— 走前净值只有几个点，``MIN_DAYS=250``
        的门槛会直接拒掉它，这是对的：期频夏普与日频夏普不可比。
    """
    from quant1.metrics.strategy_library import record

    m = metrics(nav)
    return record(name, cagr=m["cagr"], sharpe=m["sharpe"], max_dd=m["max_dd"], start=start, end=end, **extra)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def _run_equal(argv: Sequence[str] | None) -> int:
    """五资产 / 九资产等权 + 定期再平衡。"""
    ap = argparse.ArgumentParser(description="ETF 等权 + 定期再平衡回测")
    ap.add_argument("--assets", default="five", choices=["five", "nine"])
    ap.add_argument("--start", default="2021-11-08")
    ap.add_argument("--end", default="2026-11-06")
    ap.add_argument("--rebalance", default="6M", choices=["1M", "3M", "6M", "12M", "none"])
    ap.add_argument("--no-record", action="store_true")
    args = ap.parse_args(argv)

    universe = FIVE_ASSETS if args.assets == "five" else NINE_ASSETS
    codes = list(universe.values())
    px = load_prices(codes, args.start, args.end)
    print(f"价格面板：{len(px)} 日 × {px.shape[1]} 只（{px.index[0].date()} ~ {px.index[-1].date()}）")

    nav, _ = backtest_with_weights(px, rebalance=args.rebalance)
    rows = [(f"{args.assets}资产等权", metrics(nav))]
    for name, code in universe.items():
        if code not in px.columns:
            continue
        s = px[code].dropna()
        rows.append((name, metrics(s / s.iloc[0])))
    print()
    print(format_metrics_table(rows, f"等权 + {args.rebalance} 再平衡（{args.start} ~ {args.end}）"))

    bench = dict(rows).get(BENCHMARK)
    if bench:
        diff = compare_to_benchmark(nav, px[universe[BENCHMARK]].dropna())
        print()
        print(f"--- 对比基准（{BENCHMARK}）---")
        print(f"  年化    {diff['cagr_pp']:+7.2f} pp")
        print(f"  夏普    {diff['sharpe']:+7.3f}")
        print(f"  最大回撤 {diff['max_dd_pp']:+7.1f} pp（负值=回撤更小更好）")

    if not args.no_record:
        res = record_to_library(f"{args.assets}资产等权_{args.rebalance}再平衡", nav, args.start, args.end, rebalance=args.rebalance)
        print()
        verdict = "保留" if res["kept"] else "淘汰"
        print(f"策略库：{verdict}（rank {res['rank']}，累计尝试 {res['total_attempts']}）")
    return 0


def _run_walk_forward(argv: Sequence[str] | None) -> int:
    """聚类选池 + 走前。"""
    ap = argparse.ArgumentParser(description="ETF 聚类选池 + 多因子选股 walk-forward")
    ap.add_argument("--start", default="2021-01-01")
    ap.add_argument("--end", default="2026-11-06")
    ap.add_argument("--freq", default="1Y", choices=["1Y", "6M", "3M"])
    ap.add_argument("--hold", type=int, default=N_HOLD)
    ap.add_argument("--pool", type=int, default=TARGET_POOL)
    ap.add_argument("--max-corr", type=float, default=CORR_THRESHOLD)
    ap.add_argument("--weighted", action="store_true", help="不挑股，池内全部按方法配权")
    ap.add_argument("--method", default="risk_parity", choices=list(WEIGHT_METHODS))
    args = ap.parse_args(argv)

    fx, px, _ = load_panel(args.start, args.end)
    print(f"ETF 面板：{px.shape[1]} 只 × {px.shape[0]} 日")

    if args.weighted:
        out = run_weighted_walk_forward(
            fx, px, args.start, args.end, freq=args.freq, method=args.method, target_pool=args.pool, max_corr=args.max_corr
        )
        label = f"去相关池 + {args.method}"
    else:
        out = run_walk_forward(fx, px, args.start, args.end, freq=args.freq, n_hold=args.hold, target_pool=args.pool, max_corr=args.max_corr)
        label = f"池内挑 {args.hold} 只"
    st = period_stats(out["nav"], out["periods"])
    print()
    print("=" * 84)
    print(f"{label}（{args.freq} 调仓，{out['n_periods']} 期，{out['start'].date()} ~ {out['end'].date()}）")
    print("=" * 84)
    print(
        f"年化 {st['cagr'] * 100:+.2f}%  期频夏普 {st['sharpe']:.3f}  "
        f"最大回撤 {abs(st['max_dd']) * 100:.1f}%  卡玛 {st['calmar']:.2f}  "
        f"（per_year {st['per_year']:.2f}）"
    )
    print()
    print(out["periods"].to_string(index=False))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI 入口。

    Args:
        argv: 参数（``None`` 时读 ``sys.argv``）。

    Returns:
        int: 退出码。
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description="ETF 组合层")
    ap.add_argument("cmd", choices=["equal", "walk"], help="equal=等权再平衡，walk=走前选池")
    args, rest = ap.parse_known_args(argv)
    return _run_equal(rest) if args.cmd == "equal" else _run_walk_forward(rest)


__all__ = [
    "BENCHMARK",
    "CORR_LOOKBACK",
    "CORR_THRESHOLD",
    "COV_LOOKBACK",
    "FIVE_ASSETS",
    "FREQ_MONTHS",
    "MAX_PRICE",
    "MAX_WEIGHT_POOL",
    "MIN_DAYS",
    "MIN_SIZE",
    "NINE_ASSETS",
    "NINE_SCENARIOS",
    "NINE_SUBSTITUTES",
    "N_HOLD",
    "TARGET_POOL",
    "WEIGHT_METHODS",
    "backtest",
    "backtest_with_weights",
    "build_pool_asof",
    "compare_to_benchmark",
    "corr_table",
    "format_metrics_table",
    "greedy_decorrelated_pool",
    "load_panel",
    "load_prices",
    "main",
    "metrics",
    "momentum_score",
    "period_stats",
    "rebalance_dates",
    "rebalance_points",
    "record_to_library",
    "run_walk_forward",
    "run_weighted_walk_forward",
    "weights_asof",
]
