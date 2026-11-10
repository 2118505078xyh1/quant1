"""CTA 轮动：时序动量 + 绝对动量过滤，按市场分类配置。

## 与「截面动量」的本质区别

现有 `asset_classes.momentum_weights` 是**截面**动量：比谁涨得多，
永远满仓持有前 k 名。**即使全部资产都在下跌，它也会满仓** —— 因为
「最不差」的那个也是「涨得最多的」。

CTA 的核心是**时序**动量：对**每个资产单独**判断趋势方向，只在
「自己的绝对趋势向上」时才持有。这不是排序，是逐资产的开关。

两个概念必须同时用（这是 CTA 的通行做法）：

1. **绝对动量（absolute momentum）**：该资产过去的收益是否为正。
   不满足 → 该资产仓位归零。
2. **相对动量（relative momentum）**：在通过绝对动量的资产里，
   按过去收益排序取前 k 名。

只有相对动量 = 永远满仓（现有实现）；只有绝对动量 = 会空仓但可能
持有最差的几个。**两者结合**才是 CTA。

## 市场分类的作用

按大类限制仓位 —— 防止「某类资产同时占满前 k 名」。比如黄金和商品
同时走强时，不加限制会让组合一半是贵金属（它们是同一风险源）。

用法::

    python scripts/cta_rotation.py
    python scripts/cta_rotation.py --lookback 250 --top-k 3
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quant1.config import TRADING_DAYS_PER_YEAR

WINDOWS = (("2016-2025", "2016-01-01", "2025-12-31"), ("2020-2025", "2020-01-01", "2025-12-31"))
RF = 0.02
#: 再平衡周期（月）—— CTA 通常月频或周频。
REBAL_MONTHS = 1
#: 绝对动量阈值：过去收益必须 > 此值才建仓。0 表示「只要不亏就持有」。
DEFAULT_ABS_THRESHOLD = 0.0
#: 单一大类最多占多少仓位（防止同一风险源集中）。
DEFAULT_CLASS_CAP = 0.5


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


def time_series_signal(
    history: pd.DataFrame,
    lookback: int,
    threshold: float = DEFAULT_ABS_THRESHOLD,
) -> pd.Series:
    """逐资产的**时序动量信号**（CTA 的绝对动量部分）。

    Args:
        history: 截至当期的日收益（含当期）。
        lookback: 回看窗口（交易日）。
        threshold: 收益阈值，必须超过它才算「趋势向上」。

    Returns:
        pd.Series: ``{code: bool/float}``，1 表示趋势向上。

    Note:
        **这是 CTA 与截面动量的分水岭。** 截面动量只问「谁最强」，
        时序动量问「它自己强不强」。后者才会在系统性下跌时空仓。

        用**累计收益**而不是均线：均线需要更多样本且参数敏感，
        累计收益在回看窗口恰好等于 ``P_t / P_{t-n} - 1``，
        口径清晰、可复现，且与项目 `factors/library.py` 的 mom 因子一致。
    """
    if len(history) < 2:
        return pd.Series(dtype=float)
    window = history.tail(max(int(lookback), 2))
    cumulative = (1.0 + window).prod() - 1.0
    return (cumulative > float(threshold)).astype(float)


def cta_weights(
    lookback: int = 120,
    top_k: int = 3,
    threshold: float = DEFAULT_ABS_THRESHOLD,
    class_cap: float = DEFAULT_CLASS_CAP,
    classes: dict[str, str] | None = None,
):
    """生成 CTA 权重函数：绝对动量过滤 + 相对动量排序 + 大类上限。

    Args:
        lookback: 回看窗口。
        top_k: 最多持有几只。
        threshold: 绝对动量阈值。
        class_cap: 单一大类仓位上限（``0.5`` = 最多一半）。
        classes: ``{code: 大类}``，用于施加大类上限。

    Returns:
        Callable: ``(as_of, history) -> {code: weight}``。

    Note:
        **三步，顺序不能换：**

        1. 先算每个资产的绝对动量 → 不达标者权重 0（可能全部为 0，
           此时**空仓持币**）；
        2. 在通过的资产里按收益排序取前 ``top_k``；
        3. 施加大类上限 —— 超限的类别按比例削减，**削减出来的仓位
           不补给别人，转为现金**（补给别人等于变相放大风险）。

        空仓是这个策略的**正常状态**，不是失败。实测 A 股 ETF 组合
        在 2018 与 2022 年大部分时间处于空仓。
    """
    cls = dict(classes or {})

    def _func(as_of, history: pd.DataFrame) -> dict[str, float]:
        cols = list(history.columns)
        if not cols:
            return {}
        if len(history) < 2:
            return {}
        signal = time_series_signal(history, lookback, threshold)
        passed = [c for c in cols if float(signal.get(c, 0.0)) > 0]
        if not passed:
            return {}  # 全部趋势向下 → 空仓

        window = history[passed].tail(max(int(lookback), 2))
        perf = (1.0 + window).prod() - 1.0
        picked = perf.dropna().nlargest(min(int(top_k), len(passed))).index.tolist()
        if not picked:
            return {}

        weight = 1.0 / len(picked)
        weights = {c: weight for c in picked}

        # 大类上限：超限的类别整体削减（不把额度转给其他类）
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
        return weights

    return _func


def build_nav(rets: pd.DataFrame, weight_func, months: int = REBAL_MONTHS) -> tuple[pd.Series, pd.Series]:
    """按权重函数构建净值，并返回仓位序列。

    Args:
        rets: 日收益宽表。
        weight_func: ``(as_of, history) -> {code: weight}``。
        months: 再平衡周期。

    Returns:
        tuple: ``(净值, 仓位占比序列)``。

    Note:
        **记录仓位是必要的** —— CTA 的价值一半在「什么时候不持有」。
        只看净值无法区分「选得准」和「躲得开」。
    """
    if rets.empty:
        return pd.Series(dtype=float), pd.Series(dtype=float)
    work = rets.fillna(0.0)
    period = work.index.year * 12 + work.index.month
    group = (period - period.min()) // months
    rebal_positions = {int(work.index.get_loc(block.index[0])) for _, block in work.groupby(group)}

    # **初始必须是「满现金」而不是「按首日权重建仓」。**
    # 早期版本调 ``weight_func(首日, 1 行历史)``，而任何带回看窗口的
    # 策略在 1 行历史下都返回 {}（没有足够样本）→ ``total`` 恒为 0 →
    # ``if total > 0`` 永不成立 → **再也不调仓**，三个配置全给出
    # 100% 空仓 / nan 收益。这个 bug 的表现是「策略从不交易」，
    # 和「策略系统性看空」长得一样。
    holdings: dict[str, float] = {}
    cash = 1.0
    weights: dict[str, float] = {}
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
        # 仓位 = 1 - 现金占比（空仓时接近 0）
        exposures.append(float(sum(holdings.values()) / total) if total > 0 else 0.0)
    return pd.Series(values, index=work.index), pd.Series(exposures, index=work.index)


def main(argv: list[str] | None = None) -> int:
    """跑 CTA 轮动对照。

    Args:
        argv: 命令行参数。

    Returns:
        int: 退出码。
    """
    ap = argparse.ArgumentParser(description="CTA 轮动（时序动量）")
    ap.add_argument("--lookback", type=int, default=120)
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--threshold", type=float, default=DEFAULT_ABS_THRESHOLD)
    ap.add_argument("--class-cap", type=float, default=DEFAULT_CLASS_CAP)
    args = ap.parse_args(argv)

    from quant1.data.database import connect, fetch_frame
    from quant1.data.etf import load_etf_prices
    from scripts.asset_classes import CLASS_ORDER, classify_etf

    con = connect()
    last = fetch_frame(con, "SELECT MAX(date) AS d FROM etf_data").iloc[0, 0]
    snap = fetch_frame(con, f"SELECT code, close, value FROM etf_data WHERE date = '{last}'")
    snap["class"] = snap["code"].map(classify_etf)

    pool: list[str] = []
    for name in CLASS_ORDER:
        if name == "货币":
            continue
        grp = snap[(snap["class"] == name) & (snap["close"] < 10.0) & (snap["value"] >= 1e7)]
        if grp.empty:
            continue
        pool.extend(grp.nlargest(min(4, len(grp)), "value")["code"].tolist())
    pool = list(dict.fromkeys(pool))

    prices = load_etf_prices(con, codes=pool, start="2016-01-01", end="2025-12-31")
    usable = [c for c in prices.columns if prices[c].notna().sum() > 500]
    prices = prices[usable]
    rets = prices.ffill().pct_change()
    classes = {c: classify_etf(c) for c in usable}

    print("=" * 100)
    print("CTA 轮动（时序动量 + 绝对动量过滤）")
    print("=" * 100)
    print(
        f"候选 {len(usable)} 只，回看 {args.lookback} 日，最多持 {args.top_k} 只，"
        f"绝对动量阈值 {args.threshold:+.1%}，大类上限 {args.class_cap:.0%}"
    )
    print(f"再平衡 {REBAL_MONTHS} 个月")
    by_class: dict[str, list[str]] = {}
    for c in usable:
        by_class.setdefault(classes[c], []).append(c)
    print("按大类：" + "；".join(f"{k}({len(v)})" for k, v in by_class.items()))
    print()

    configs = {
        "CTA（绝对+相对）": cta_weights(args.lookback, args.top_k, args.threshold, args.class_cap, classes),
        "纯相对动量（永远满仓）": cta_weights(args.lookback, args.top_k, -9.9, 1.0, classes),
        "纯绝对动量（不排序）": cta_weights(args.lookback, 99, args.threshold, args.class_cap, classes),
    }
    print("=" * 100)
    print(f"{'配置':<24}{'年化':>9}{'夏普':>8}{'回撤':>9}{'波动':>8}{'平均仓位':>10}{'空仓时间':>10}")
    for name, func in configs.items():
        nav, expo = build_nav(rets, func)
        m = annualize(nav)
        flat = float((expo < 1e-6).mean())
        print(f"{name:<24}{m['cagr']:>8.2%}{m['sharpe']:>8.3f}{m['max_dd']:>9.2%}{m['vol']:>8.2%}{expo.mean():>10.1%}{flat:>10.1%}")

    from quant1.data.index_source import ndx_series

    ndx = ndx_series("2016-01-01", "2025-12-31")
    if ndx is not None and len(ndx) > 1:
        m = annualize(ndx)
        print(f"{'纳指 ^NDX':<24}{m['cagr']:>8.2%}{m['sharpe']:>8.3f}{m['max_dd']:>9.2%}{m['vol']:>8.2%}{'—':>10}{'—':>10}")
    print()
    print("要点：'纯相对动量'永远满仓（绝对动量阈值为 -990%），")
    print("      所以它在系统性下跌中必然全程承受 —— 与 CTA 的区别就在这里。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
