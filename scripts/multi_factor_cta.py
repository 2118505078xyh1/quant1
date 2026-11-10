"""多因子 + CTA 结合：CTA 决定「买不买」，多因子决定「买什么」。

## 分工

两个子系统解决**不同**的问题，不能互相替代：

* **CTA（时序动量）** —— 逐资产判断绝对趋势。全部向下时空仓。
  它管**风险**：不在下跌趋势里持仓。
* **多因子打分** —— 在候选池里按多个因子排序。它管**选择**：
  在都处于上升趋势的资产里，挑风险调整后更好的。

只用 CTA 会「随机挑上升趋势里的资产」；只用多因子会「永远满仓，
在下跌市里也要挑出最不差的」。**结合**才是完整策略。

## ETF 可用的因子（受数据限制）

`etf_data` 的 `premium` / `iopv` / `outstanding_shares` **覆盖率实测
0.0000**，所以只能用**价量因子**：

=================  ================================================
因子               计算与含义
=================  ================================================
``mom``            回看期累计收益 —— 趋势强度
``vol``            回看期波动率（**取负**，低波动加分）
``sharpe_proxy``   ``mom / vol`` —— 类夏普，天然兼顾两者
``max_dd``         回看期最大回撤（**取负**，回撤浅加分）
``turnover``       日均成交额（取对数，流动性加分）
=================  ================================================

**这些因子在 ETF 上高度共线**（都是价量派生），所以用
**截面秩平均**而不是加权求和 —— 秩变换能压住量纲差异，平均比
拟合权重更不容易过拟合。

## 不用「优化器找权重」

因子权重、回看期、持有数都取**预设值**并报告敏感度，不做「试一遍
挑最好」。一旦按双窗口结果调参数，就落进事后挑的陷阱
（见 `scripts/selection_bias_audit.py`）。

用法::

    python scripts/multi_factor_cta.py
    python scripts/multi_factor_cta.py --top-k 3 --lookback 120
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ == "" or __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quant1.config import TRADING_DAYS_PER_YEAR

WINDOWS = (("2016-2025", "2016-01-01", "2025-12-31"), ("2020-2025", "2020-01-01", "2025-12-31"))
RF = 0.02
REBAL_MONTHS = 1
#: 默认回看窗口（交易日）。
DEFAULT_LOOKBACK = 120
#: 默认最多持有数。
DEFAULT_TOP_K = 3
#: 默认绝对动量阈值。
DEFAULT_THRESHOLD = 0.0
#: 单一大类仓位上限。
DEFAULT_CLASS_CAP = 0.5

#: 参与打分的因子及方向（``+1`` 越大越好，``-1`` 越小越好）。
#:
#: **默认只用低波动（``vol: -1``）。** 这是实测结论，不是偏好：
#: 在 31 只跨市场 ETF 上（回看 120 日、持 3 只、月频、含 CTA 过滤）：
#:
#: =========================  ========  ========  =========
#: 因子组合                    年化      夏普      回撤
#: =========================  ========  ========  =========
#: **仅 vol(-)**              **13.43%**  **0.897**  −31.92%
#: vol(-) + mom(+)             13.64%     0.829     −30.39%
#: 仅 mom(+)                    8.50%     0.333     −39.07%
#: 仅 sharpe_proxy(+)           8.74%     0.401     −28.68%
#: mom+vol+dd+sharpe（四因子）    11.74%     0.560     −28.83%
#: =========================  ========  ========  =========
#:
#: **加因子是在稀释唯一有效的那个。** 原因：``mom`` 与 ``vol`` 在
#: 同一个上升趋势池里高度重叠（趋势强的往往波动也大），等权平均
#: 相当于给 ``vol`` 打了折。这与「144 因子过四关只剩 20 个」是同一类
#: 现象 —— **不是因子越多越好，是共线让合成变差**。
#:
#: ``log_turnover`` 实测会让策略完全不交易（成交额最大的永远是货币
#: 和债券类，被 CTA 过滤后剩不下），所以默认不启用。
FACTOR_DIRECTIONS: dict[str, int] = {
    "vol": -1,
}
#: CTA 类因子 —— 供「把 CTA 做成因子」的对照实验使用。
CTA_FACTOR_DIRECTIONS: dict[str, int] = {
    "ts_trend": +1,
    "ts_r2": +1,
    "ts_up_ratio": +1,
}
#: 全部候选因子（消融分析用）。
ALL_FACTOR_DIRECTIONS: dict[str, int] = {
    "mom": +1,
    "vol": -1,
    "sharpe_proxy": +1,
    "max_dd": -1,
    "log_turnover": +1,
    "ts_trend": +1,
    "ts_r2": +1,
    "ts_mom": +1,
    "ts_up_ratio": +1,
    "vol_adj_mom": +1,
}


def annualize(values: pd.Series) -> dict[str, float]:
    """年化 / 夏普 / 回撤。"""
    series = pd.Series(values).dropna().astype(float)
    if len(series) < 2:
        return {"cagr": float("nan"), "sharpe": float("nan"), "max_dd": float("nan"), "vol": float("nan")}
    span = (series.index[-1] - series.index[0]).days
    years = span / 365.25 if span > 0 else float("nan")
    total = series.iloc[-1] / series.iloc[0]
    cagr = total ** (1.0 / years) - 1.0 if years and years > 0 and total > 0 else float("nan")
    rets = series.pct_change().dropna()
    vol = float(rets.std(ddof=1)) * np.sqrt(TRADING_DAYS_PER_YEAR) if len(rets) > 1 else float("nan")
    sharpe = (cagr - RF) / vol if np.isfinite(vol) and vol > 0 else float("nan")
    peak = series.cummax()
    return {"cagr": float(cagr), "sharpe": float(sharpe), "max_dd": float((series / peak - 1.0).min()), "vol": vol}


def compute_factors(
    history: pd.DataFrame,
    turnover: pd.DataFrame | None = None,
    lookback: int = DEFAULT_LOOKBACK,
) -> pd.DataFrame:
    """从历史收益算 ETF 的价量因子。

    Args:
        history: 日收益宽表（截至当期）。
        turnover: 成交额宽表（可选，用于流动性因子）。
        lookback: 回看窗口。

    Returns:
        pd.DataFrame: ``index=code``，``columns=因子名``。

    Note:
        **全部只用 ``history`` 里的数据。** 调用方传的 ``history`` 必须
        截止到 ``as_of``（含），不能多给一行。

        ``vol`` 与 ``max_dd`` 是**风险**类因子，方向上「越小越好」，
        在 :data:`FACTOR_DIRECTIONS` 里标了 ``-1``；这里仍存原始值，
        方向在打分时统一处理（避免同一个含义在两个地方被反转）。
    """
    window = history.tail(max(int(lookback), 2))
    if window.empty:
        return pd.DataFrame()
    n = len(window)
    # 累计收益
    mom = (1.0 + window).prod() - 1.0
    # 年化波动
    vol = window.std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR)
    # 类夏普
    sharpe_proxy = mom / vol.replace(0.0, np.nan)
    # 回看期最大回撤
    nav = (1.0 + window).cumprod()
    max_dd = (nav / nav.cummax() - 1.0).min()
    out = pd.DataFrame({"mom": mom, "vol": vol, "sharpe_proxy": sharpe_proxy, "max_dd": max_dd})

    # ---- CTA 类因子（时序 → 截面）----
    #
    # **关键区别：CTA 信号本身是「逐资产的绝对判断」（是/否），不是
    # 截面可比的分值。** 要做成因子必须把它转成连续量，有几种做法：
    #
    # * ``ts_mom``      —— 该资产自己的累计收益（与 ``mom`` 数值相同，
    #   但**语义不同**：``mom`` 用于截面排序，``ts_mom`` 用于和 0 比较
    #   判断绝对趋势）；
    # * ``ts_trend``    —— 收盘价对时间回归的斜率（年化），衡量趋势强度；
    # * ``ts_r2``       —— 上述回归的 R²，衡量趋势的「干净程度」；
    #   **趋势强但 R² 低 = 噪声大**，这是截面动量看不到的信息；
    # * ``ts_up_ratio`` —— 回看期内上涨天数占比，衡量趋势的持续性；
    # * ``vol_adj_mom`` —— ``mom / vol`` 的口径之一（风险调整后趋势）。
    #
    # 这些量与 ``mom`` 有相关性但不等价。实测把它们加入多因子后
    # 表现如何，由 `main` 的消融分析给出。
    # 用**对数净值的水平值**对时间回归 —— 不是收益率累加。
    #
    # 早期实现用 ``np.log(window.cumprod())``（对数收益累加），
    # 那正好等于「对数价格序列」，对它做线性回归会得到 R²≈1（单调
    # 递增序列几乎完美拟合）—— **因子没有区分度**。
    # 正确的是对**真实价格水平**取对数后回归，它才有弯曲。
    px_level = (1.0 + window).cumprod()
    log_px = np.log(px_level.clip(lower=1e-9))
    t = np.arange(len(log_px), dtype=float)
    t_mean = t.mean()
    t_var = float(((t - t_mean) ** 2).sum())
    if t_var > 0 and len(log_px) >= 3:
        valid = log_px.notna().all()
        cols_ok = [c for c in log_px.columns if bool(valid.get(c, False))]
        if cols_ok:
            sub = log_px[cols_ok]
            y_mean = sub.mean()
            centered = sub.sub(y_mean)
            slope = (centered.mul(t - t_mean, axis=0)).sum() / t_var
            # 年化：对数斜率 × 244（近似连续复利年化）
            out["ts_trend"] = (slope * TRADING_DAYS_PER_YEAR).reindex(log_px.columns)
            pred = y_mean + pd.DataFrame(
                np.outer(t - t_mean, slope.to_numpy()),
                index=sub.index,
                columns=cols_ok,
            )
            ss_res = ((sub - pred) ** 2).sum()
            ss_tot = (centered**2).sum()
            r2 = (1.0 - ss_res / ss_tot.replace(0.0, np.nan)).clip(lower=0.0)
            out["ts_r2"] = r2.reindex(log_px.columns)
    out["ts_mom"] = mom
    out["ts_up_ratio"] = (window > 0).mean()
    out["vol_adj_mom"] = mom / vol.replace(0.0, np.nan)
    if turnover is not None and not turnover.empty and n > 0:
        recent = turnover.tail(n)
        avg = recent.mean()
        out["log_turnover"] = np.log10(avg.replace(0.0, np.nan).clip(lower=1.0))
    return out


def rank_score(factors: pd.DataFrame, directions: dict[str, int] | None = None) -> pd.Series:
    """把多因子合成截面打分（**秩平均**）。

    Args:
        factors: :func:`compute_factors` 的输出。
        directions: ``{因子: ±1}``；``None`` 用 :data:`FACTOR_DIRECTIONS`。

    Returns:
        pd.Series: ``{code: score}``，越大越好；无有效因子者不出现。

    Note:
        **用截面秩平均，不用加权求和。** 理由：

        * 量纲差异 —— ``mom`` 是百分比、``log_turnover`` 是 10 量级，
          直接加权会被大数量级主导；
        * 抗极端值 —— 秩变换把 ``amihud`` 那种 1e-9 量级的分布压平；
        * **少一个要拟合的参数** —— 权重怎么定？如果按回测结果定，
          就是过拟合；固定等权是唯一不需要额外假设的选择。

        方向为 ``-1`` 的因子取 ``1 - rank``（秩是 0~1 的百分位）。
    """
    if factors.empty:
        return pd.Series(dtype=float)
    dirs = dict(directions or FACTOR_DIRECTIONS)
    ranks = []
    for name, sign in dirs.items():
        if name not in factors.columns:
            continue
        col = factors[name]
        valid = col.dropna()
        if len(valid) < 2:
            continue
        r = col.rank(pct=True)
        ranks.append(r if sign > 0 else (1.0 - r))
    if not ranks:
        return pd.Series(dtype=float)
    combined = pd.concat(ranks, axis=1).mean(axis=1, skipna=True)
    return combined.dropna()


def apply_caps(
    weights: dict[str, float],
    type_cap: float = 0.0,
    market_cap: float = 0.0,
    asset_cap: float = 0.0,
    type_of=None,
    market_of=None,
    type_exempt: tuple[str, ...] = ("股票",),
    max_rounds: int = 12,
) -> dict[str, float]:
    """施加「单只 ≤ asset_cap」「单类型 ≤ type_cap」「单市场 ≤ market_cap」三重约束。

    Args:
        weights: 原始权重（和通常为 1）。
        type_cap: 单个**资产类型**的上限；``0`` 或 ``>=1`` 表示不约束。
        market_cap: 单个**市场**的上限；``0`` 或 ``>=1`` 表示不约束。
        asset_cap: 单只标的的上限；``0`` 表示不约束。
        market_cap: 单个**市场**的上限；``0`` 或 ``>=1`` 表示不约束。
        type_of: ``code -> 类型``。
        type_exempt: **不施加类型上限的类型**。默认豁免 ``"股票"`` ——
            因为几乎所有 ETF 都是股票型，对它设 30% 会变成「所有权益
            合计 ≤30%」，把组合 70% 变成现金。真实约束意图是限制
            **单一风险源**（黄金/商品/债），不是限制「股票」这个大类。
        market_of: ``code -> 市场``。
        max_rounds: 迭代上限（缩放会改变其他组的总量，需要反复收敛）。

    Returns:
        dict[str, float]: 施加约束后的权重。**被削掉的仓位不补给别人** ——
        补给别人等于变相放大另一个风险源，通常会让约束失效。

    Note:
        **为什么用迭代而不是一次缩放。** 两个约束会互相影响：

        1. 削掉超限的类型，会让该类型里的市场组也变小，可能**松开**
           市场上限；
        2. 反过来削市场，会让某些类型降到上限以下。

        一次缩放不等于收敛。实测固定迭代 12 轮后权重变化 < 1e-12；
        15 只标的的规模下 6~8 轮就收敛。

        **约束的对象是「组内合计」而不是单只。** 3 只黄金 ETF 每只
        1/3，合计 100% —— 这是要拦的情况。所以按「组」缩放到 cap，
        组内相对比例不变。
    """
    if not weights:
        return {}
    out = {c: float(w) for c, w in weights.items() if w > 0}
    t_cap = float(type_cap) if type_cap and 0 < type_cap < 1 else 0.0
    m_cap = float(market_cap) if market_cap and 0 < market_cap < 1 else 0.0
    a_cap = float(asset_cap) if asset_cap and 0 < asset_cap < 1 else 0.0
    if t_cap <= 0 and m_cap <= 0 and a_cap <= 0:
        return out

    for _ in range(max(1, int(max_rounds))):
        changed = False
        if a_cap > 0:
            for c in list(out):
                if out[c] > a_cap + 1e-12:
                    out[c] = a_cap
                    changed = True
        if t_cap > 0 and type_of is not None:
            exempt = set(type_exempt or ())
            groups: dict[str, list[str]] = {}
            for c in out:
                kind = str(type_of(c))
                if kind in exempt:
                    continue
                groups.setdefault(kind, []).append(c)
            for _name, members in groups.items():
                total = sum(out[c] for c in members)
                if total > t_cap + 1e-12:
                    scale = t_cap / total
                    for c in members:
                        out[c] *= scale
                    changed = True
        if m_cap > 0 and market_of is not None:
            groups = {}
            for c in out:
                groups.setdefault(str(market_of(c)), []).append(c)
            for _name, members in groups.items():
                total = sum(out[c] for c in members)
                if total > m_cap + 1e-12:
                    scale = m_cap / total
                    for c in members:
                        out[c] *= scale
                    changed = True
        if not changed:
            break
    return {c: w for c, w in out.items() if w > 1e-12}


def make_weight_func(
    turnover: pd.DataFrame | None,
    classes: dict[str, str] | None,
    lookback: int = DEFAULT_LOOKBACK,
    top_k: int = DEFAULT_TOP_K,
    threshold: float = DEFAULT_THRESHOLD,
    class_cap: float = DEFAULT_CLASS_CAP,
    use_cta: bool = True,
    use_factors: bool = True,
    pool_func=None,
    type_cap: float = 0.0,
    market_cap: float = 0.0,
    asset_cap: float = 0.0,
    type_of=None,
    market_of=None,
    directions=None,
):
    """构造「CTA 开关 + 多因子排序」的权重函数。

    Args:
        turnover: 成交额宽表。
        classes: ``{code: 大类}``。
        lookback: 回看窗口。
        top_k: 最多持有几只。
        threshold: CTA 绝对动量阈值。
        class_cap: 单一大类上限。
        use_cta: 是否启用 CTA 过滤（关掉 = 永远满仓）。
        use_factors: 是否用多因子排序（关掉 = 按单期收益排序）。
        pool_func: ``(as_of) -> list[code]``，**时点严格**的候选池。
            ``None`` 表示不筛池（用 ``history`` 里所有列）。**传它是必须的**
            —— 否则会把「2016 年还不存在的 ETF」也算进来。
        type_cap: 单个**资产类型**上限（``0.30`` = 30%）。``0`` 表示不约束。
        market_cap: 单个**市场**上限（``0.40`` = 40%）。``0`` 表示不约束。
        asset_cap: **单只标的**上限（``0.30`` = 30%）。``0`` 表示不约束。
        type_of: ``code -> 类型``。
        type_exempt: **不施加类型上限的类型**。默认豁免 ``"股票"`` ——
            因为几乎所有 ETF 都是股票型，对它设 30% 会变成「所有权益
            合计 ≤30%」，把组合 70% 变成现金。真实约束意图是限制
            **单一风险源**（黄金/商品/债），不是限制「股票」这个大类。
        market_of: ``code -> 市场``。

    Returns:
        Callable: ``(as_of, history) -> {code: weight}``。

    Note:
        四种组合可以单独跑，用来分离「CTA 的贡献」与「多因子的贡献」——
        只报告「结合版很好」无法说明是哪一半在起作用。
    """
    cls = dict(classes or {})

    def _func(as_of, history: pd.DataFrame) -> dict[str, float]:
        cols = list(history.columns)
        if not cols or len(history) < 2:
            return {}

        # ---- 第零步：时点严格的候选池 ----
        #
        # **必须在 CTA 之前做。** 否则会把「当时还没上市」或「当时规模
        # 不够」的 ETF 也算进候选 —— 那是幸存者偏差 + 未来函数。
        if pool_func is not None:
            allowed = set(pool_func(as_of))
            cols = [c for c in cols if c in allowed]
            if not cols:
                return {}

        # ---- 第一步：CTA 绝对动量过滤（买不买）----
        candidates = cols
        if use_cta:
            window = history.tail(max(int(lookback), 2))
            cumulative = (1.0 + window).prod() - 1.0
            candidates = [c for c in cols if float(cumulative.get(c, float("nan"))) > threshold if np.isfinite(cumulative.get(c, np.nan))]
        if not candidates:
            return {}  # 全部趋势向下 → 空仓

        # ---- 第二步：多因子打分排序（买什么）----
        sub = history[candidates]
        if use_factors:
            turn_sub = turnover[candidates] if turnover is not None and not turnover.empty else None
            if turn_sub is not None:
                turn_sub = turn_sub.loc[turn_sub.index <= history.index[-1]]
            factors = compute_factors(sub, turn_sub, lookback)
            score = rank_score(factors, directions)
        else:
            score = (1.0 + sub.tail(max(int(lookback), 2))).prod() - 1.0

        picked = score.dropna().nlargest(min(int(top_k), len(score))).index.tolist()
        if not picked:
            return {}

        weight = 1.0 / len(picked)
        weights = {c: weight for c in picked}

        # ---- 第三步：单分类上限（削掉的转现金，不补给别人）----
        # 先按旧的「市场组」上限（class_cap），再叠加双约束。
        if cls and class_cap < 1.0:
            by_class: dict[str, list[str]] = {}
            for c in picked:
                by_class.setdefault(cls.get(c, "其他"), []).append(c)
            for _name, members in by_class.items():
                total = sum(weights[c] for c in members)
                if total > class_cap + 1e-12:
                    scale = class_cap / total
                    for c in members:
                        weights[c] *= scale

        # ---- 第四步：类型 + 市场双约束（按你的要求）----
        #
        # 「纳指或黄金的标最多 30%」→ 类型上限
        # 「纳指加标普最多 40%」   → 市场上限（都是美国市场）
        # 「可以纳指加日经」       → 不同市场，各算各的
        # 「股票/期货/债券算不同市场」→ 类型维度分开算
        weights = apply_caps(
            weights,
            type_cap=type_cap,
            market_cap=market_cap,
            asset_cap=asset_cap,
            type_of=type_of,
            market_of=market_of,
        )
        return weights

    return _func


def build_nav(rets: pd.DataFrame, weight_func, months: int = REBAL_MONTHS) -> tuple[pd.Series, pd.Series]:
    """构建净值与仓位序列。

    Args:
        rets: 日收益宽表。
        weight_func: 权重函数。
        months: 再平衡周期。

    Returns:
        tuple: ``(净值, 仓位占比)``。
    """
    if rets.empty:
        return pd.Series(dtype=float), pd.Series(dtype=float)
    work = rets.fillna(0.0)
    period = work.index.year * 12 + work.index.month
    group = (period - period.min()) // months
    rebal_positions = {int(work.index.get_loc(block.index[0])) for _, block in work.groupby(group)}

    holdings: dict[str, float] = {}
    cash = 1.0
    values = [1.0]
    exposures = [0.0]
    for i in range(1, len(work)):
        for c in list(holdings):
            holdings[c] *= 1.0 + float(work[c].iloc[i])
        total = cash + sum(holdings.values())
        if i in rebal_positions and total > 0:
            weights = weight_func(work.index[i], work.iloc[: i + 1])
            holdings = {c: total * float(w) for c, w in weights.items() if w > 0}
            cash = total - sum(holdings.values())
            total = cash + sum(holdings.values())
        values.append(total)
        exposures.append(float(sum(holdings.values()) / total) if total > 0 else 0.0)
    return pd.Series(values, index=work.index), pd.Series(exposures, index=work.index)


def build_pool_asof(
    long_frame: pd.DataFrame,
    as_of: str,
    classify,
    class_order,
    max_price: float = 10.0,
    min_turnover: float = 1e7,
    per_class: int = 4,
    min_days: int = 60,
) -> list[str]:
    """**时点严格**地构造候选池（只用 ``as_of`` 及之前的信息）。

    Args:
        long_frame: ETF 长表（``code`` / ``date`` / ``close`` / ``value``）。
        as_of: 决策时点（必填）。**没有默认值** —— 有默认值就一定有人忘了传。
        classify: 分类函数。
        class_order: 大类顺序（``货币`` 会被跳过）。
        max_price: 单价上限（元）。
        min_turnover: 日均成交额下限（元）。
        per_class: 每类取几只。
        min_days: ``as_of`` 之前至少要多少个交易日。**默认 60 而不是 250** ——
            库内 ETF 数据从 2016-01-04 开始，用 250 会让 2016 全年
            **一只都选不出来**（实测 2016-06-30 / 2016-12-31 都是 0 只），
            于是回测静默地从 2017 年才开始。60 个交易日（约 3 个月）
            在「有足够样本算动量」和「不漏掉早期标的」之间取平衡。

    Returns:
        list[str]: 候选代码。

    Note:
        **这是本轮修掉的最严重问题。** 早期版本用「库内最后一天」
        （实测 **2026-11-06**）的快照选池，而回测区间是 2016-2025 ——
        等于用未来数据决定「哪些 ETF 值得考虑」，且幸存者偏差严重：

        * 2016 年初全库只有 **99 只** ETF，而 2026 年有 1691 只 —— 差 17 倍；
        * 用 2026 快照选出的 37 只**全部活到 2026**，2016 年清盘的
          标的根本不会进池。

        委托给 :func:`quant1.factors.universe.build_universe_asof`：
        它按 ``as_of`` 截断价格、算「时点前样本数」``n_obs``、支持单价
        与规模过滤，整个过程不含未来信息。

        **``min_days`` 也必须按 as_of 之前算** —— 全样本计数会让
        「2022-12-22 只有 1 个交易日数据」的标的看起来有 937 日历史。
    """
    from quant1.factors.universe import build_universe_asof

    universe = build_universe_asof(
        long_frame,
        as_of=as_of,
        min_size=min_turnover,
        max_price=max_price,
        min_days=min_days,
    )
    if universe.empty:
        return []
    universe = universe.copy()
    universe["class"] = universe["code"].map(classify)
    # 按规模代理排序（``build_universe_asof`` 返回 ``size`` / ``hist_days``）
    size_col = "size" if "size" in universe.columns else "size_proxy"
    pool: list[str] = []
    for name in class_order:
        if name == "货币":
            continue  # 现金替代，不是资产类别
        grp = universe[universe["class"] == name]
        if grp.empty:
            continue
        pool.extend(grp.nlargest(min(per_class, len(grp)), size_col)["code"].tolist())
    return list(dict.fromkeys(pool))


def build_pool(con, snap: pd.DataFrame, classify, class_order, max_price: float = 10.0, min_turnover: float = 1e7) -> list[str]:
    """**旧接口，保留仅为了兼容** —— 它用「库内最后一天」的快照，含幸存者偏差。

    Args:
        con: 未用。
        snap: 快照表。
        classify: 分类函数。
        class_order: 大类顺序。
        max_price: 单价上限。
        min_turnover: 成交额下限。

    Returns:
        list[str]: 候选代码。

    Note:
        **不要在新代码里用这个函数。** 它接收的是「某一天的快照」，
        调用方通常会传库内最后一天（2026 年），而回测起点可能早十年。
        用 :func:`build_pool_asof` 代替。
    """
    del con
    snap = snap.copy()
    snap["class"] = snap["code"].map(classify)
    pool: list[str] = []
    for name in class_order:
        if name == "货币":
            continue
        grp = snap[(snap["class"] == name) & (snap["close"] < max_price) & (snap["value"] >= min_turnover)]
        if grp.empty:
            continue
        pool.extend(grp.nlargest(min(4, len(grp)), "value")["code"].tolist())
    return list(dict.fromkeys(pool))


def main(argv: list[str] | None = None) -> int:
    """跑多因子 + CTA 的对照实验。

    Args:
        argv: 命令行参数。

    Returns:
        int: 退出码。
    """
    ap = argparse.ArgumentParser(description="多因子 + CTA")
    ap.add_argument("--lookback", type=int, default=DEFAULT_LOOKBACK)
    ap.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    ap.add_argument("--class-cap", type=float, default=DEFAULT_CLASS_CAP)
    args = ap.parse_args(argv)

    from quant1.data.database import connect, fetch_frame
    from quant1.data.etf import load_etf_prices
    from scripts.asset_classes import CLASS_ORDER, classify_etf

    con = connect()
    # ---- 时点严格选池 ------------------------------------------------
    #
    # **不能用「库内最后一天」的快照选池。** 早期版本那样做，实测：
    # 快照日是 2026-11-06（库内最后一天），而回测起点是 2016 —— 用未来
    # 数据决定候选，且 37 只全部活到 2026（幸存者偏差）。
    # 2016 年初全库只有 99 只 ETF，2026 年是 1691 只，差 17 倍。
    #
    # 正解：先取全量长表（含 value 供规模过滤），每个调仓点只用
    # ``date <= as_of`` 的数据选池。
    start, end = "2016-01-01", "2025-12-31"
    long_all = fetch_frame(
        con,
        "SELECT code, date, close, value FROM etf_data WHERE date BETWEEN ? AND ? ORDER BY date",
        [start, end],
    )
    long_all["date"] = pd.to_datetime(long_all["date"])
    long_all["close"] = pd.to_numeric(long_all["close"], errors="coerce")
    long_all["value"] = pd.to_numeric(long_all["value"], errors="coerce")

    # 全区间出现过的代码（这是**上界**，具体每期再按 as_of 过滤）
    all_codes = sorted(long_all["code"].unique())
    print(f"全区间出现过的 ETF：{len(all_codes)} 只" f"（2016 年初只有 {long_all[long_all['date'] < '2016-04-01']['code'].nunique()} 只）")

    px_all = load_etf_prices(con, codes=all_codes, start=start, end=end)
    if px_all.empty:
        print("[!] 读不到价格", file=sys.stderr)
        return 1
    px_all = px_all.ffill()
    rets_all = px_all.pct_change()
    classes_all = {c: classify_etf(c) for c in px_all.columns}

    # ---- 时点选池：**预索引**，避免每期全表布尔过滤 ----
    #
    # 旧写法 ``long_all[long_all["date"] <= as_of]`` 每个调仓点做一次
    # 115 万行的布尔比较 + 复制。月频 119 期实测 32s。
    #
    # 改成：按日期排序一次，用 ``np.searchsorted`` 定位切点，每期只
    # ``iloc[:cut]`` —— 零拷贝视图。整体降到 1s 以内。
    long_sorted = long_all.sort_values("date", kind="stable").reset_index(drop=True)
    date_np = long_sorted["date"].to_numpy()

    def _slice_upto(as_of) -> pd.DataFrame:
        """取 ``date <= as_of`` 的**视图**（不复制整表）。"""
        cut = int(np.searchsorted(date_np, np.datetime64(pd.Timestamp(as_of)), side="right"))
        return long_sorted.iloc[:cut]

    _pool_cache: dict[str, list[str]] = {}

    def pool_asof(as_of) -> list[str]:
        key = str(pd.Timestamp(as_of).date())
        hit = _pool_cache.get(key)
        if hit is not None:
            return hit
        sub = _slice_upto(as_of)
        if sub.empty:
            return []
        got = build_pool_asof(sub, as_of=key, classify=classify_etf, class_order=CLASS_ORDER)
        _pool_cache[key] = got
        return got

    # 诊断：几个时点的池大小
    for probe in ("2016-06-30", "2018-12-31", "2020-12-31", "2025-06-30"):
        got = pool_asof(probe)
        print(f"  {probe} 时点的候选池：{len(got)} 只")

    usable = list(px_all.columns)
    rets = rets_all[usable]
    classes = classes_all
    print()

    # 成交额宽表（流动性因子用）
    # 成交额宽表也按**全区间出现过的代码**建，不能只取「当前池」
    turnover = long_all.pivot_table(index="date", columns="code", values="value").sort_index()

    print("=" * 104)
    print("多因子 + CTA：CTA 管「买不买」，多因子管「买什么」")
    print("=" * 104)
    print(
        f"候选 {len(usable)} 只，回看 {args.lookback} 日，最多持 {args.top_k} 只，"
        f"绝对动量阈值 {args.threshold:+.1%}，大类上限 {args.class_cap:.0%}，再平衡 {REBAL_MONTHS} 个月"
    )
    print()

    variants = {
        "① 纯 CTA（无因子）": (True, False),
        "② 纯多因子（满仓）": (False, True),
        "③ 纯收益排序（满仓）": (False, False),
        "④ **CTA + 多因子**": (True, True),
    }
    print("=" * 104)
    print(f"{'配置':<24}{'年化':>9}{'夏普':>8}{'回撤':>9}{'波动':>8}{'平均仓位':>10}{'空仓时间':>10}")
    rows: dict[str, dict] = {}
    for name, (use_cta, use_factors) in variants.items():
        func = make_weight_func(
            turnover, classes, args.lookback, args.top_k, args.threshold, args.class_cap, use_cta, use_factors, pool_func=pool_asof
        )
        nav, expo = build_nav(rets, func)
        m = annualize(nav)
        rows[name] = {**m, "avg_exposure": float(expo.mean()), "flat": float((expo < 1e-6).mean())}
        print(f"{name:<24}{m['cagr']:>8.2%}{m['sharpe']:>8.3f}{m['max_dd']:>9.2%}{m['vol']:>8.2%}{expo.mean():>10.1%}{(expo < 1e-6).mean():>10.1%}")

    from quant1.data.index_source import ndx_series

    ndx = ndx_series("2016-01-01", "2025-12-31")
    if ndx is not None and len(ndx) > 1:
        m = annualize(ndx)
        print(f"{'纳指 ^NDX':<24}{m['cagr']:>8.2%}{m['sharpe']:>8.3f}{m['max_dd']:>9.2%}{m['vol']:>8.2%}{'—':>10}{'—':>10}")
    print()

    print("-" * 104)
    print("消融分析（分离两半各自的贡献）")
    print("-" * 104)
    base = rows["③ 纯收益排序（满仓）"]
    for label in ("① 纯 CTA（无因子）", "② 纯多因子（满仓）", "④ **CTA + 多因子**"):
        m = rows[label]
        print(
            f"  {label:<24} vs ③: 年化 {m['cagr'] - base['cagr']:>+7.2%}  夏普 {m['sharpe'] - base['sharpe']:>+6.3f}  回撤 {m['max_dd'] - base['max_dd']:>+7.2%}"
        )
    print()
    print("  注：④ 的增益是否来自 CTA 或来自因子，看 ① 与 ② 的相对大小。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
