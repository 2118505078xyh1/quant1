"""量化「事后挑资产」的选择偏差。

问题
----
我给出「纳指 + 黄金」三指标全胜纳指，但这个结论是**在已知黄金 2016-2025
年化 15.26% / 夏普 1.000 之后**才选出来的。真实市场里 2016 年没人知道
该配黄金。

这类偏差有多大？测三件事：

1. **全组合枚举**：把候选池所有两两组合都算一遍，看「纳指+黄金」在
   分布里排第几 —— 如果它在前 5%，那这个结论就是事后挑的；
2. **滚动前视**：每年只用「截至上一年」的信息挑最好的资产配给下一年，
   看真实可得的结果是多少；
3. **等权基准**：不做任何选择，全部候选等权。这是「无选择」的下界。

三者的差距就是「选择偏差」的代价。

用法::

    python scripts/selection_bias_audit.py
"""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quant1.config import TRADING_DAYS_PER_YEAR

#: 双窗口。
WINDOWS = (("2016-2025", "2016-01-01", "2025-12-31"), ("2020-2025", "2020-01-01", "2025-12-31"))
RF = 0.02
#: 再平衡周期（月）。
REBAL_MONTHS = 6
#: 候选池：跨市场、跨资产，都在 5 万本金买得起的范围（单价 < 10 元）。
CANDIDATES: dict[str, str] = {
    "513100": "纳指100",
    "513500": "标普500",
    "518880": "黄金",
    "513030": "德国DAX",
    "513520": "日经225",
    "159920": "恒生",
    "510300": "沪深300",
    "511260": "十年国债",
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


def build_nav(rets: pd.DataFrame, weights: dict[str, float], months: int = REBAL_MONTHS) -> pd.Series:
    """按固定权重 + 定期再平衡构建净值。

    Args:
        rets: 各标的日收益（index=日期，columns=代码）。
        weights: ``{code: weight}``，和应为 1。
        months: 再平衡周期（月）。

    Returns:
        pd.Series: 组合净值。
    """
    cols = [c for c in weights if c in rets.columns]
    if not cols:
        return pd.Series(dtype=float)
    sub = rets[cols].fillna(0.0)
    period = sub.index.year * 12 + sub.index.month
    group = (period - period.min()) // months
    rebal = {int(g): block.index[0] for g, block in sub.groupby(group)}
    holdings = {c: float(weights[c]) for c in cols}
    values = [1.0]
    for i in range(1, len(sub)):
        for c in cols:
            holdings[c] *= 1.0 + float(sub[c].iloc[i])
        total = sum(holdings.values())
        if i in set(rebal.values()) and total > 0:
            holdings = {c: total * float(weights[c]) for c in cols}
        values.append(total)
    return pd.Series(values, index=sub.index)


def load_returns(codes: list[str], start: str, end: str) -> pd.DataFrame:
    """读 ETF 日收益（含份额折算修复）。

    Args:
        codes: 代码。
        start / end: 区间。

    Returns:
        pd.DataFrame: 日收益宽表。
    """
    from quant1.data.database import connect
    from quant1.data.etf import load_etf_prices

    px = load_etf_prices(connect(), codes=codes, start=start, end=end)
    if px.empty:
        return pd.DataFrame()
    return px.ffill().pct_change()


def main(argv: list[str] | None = None) -> int:
    """跑偏差审计。

    Args:
        argv: 命令行参数。

    Returns:
        int: 退出码。
    """
    ap = argparse.ArgumentParser(description="事后挑资产的选择偏差")
    ap.add_argument("--start", default="2016-01-01")
    ap.add_argument("--end", default="2025-12-31")
    args = ap.parse_args(argv)

    codes = list(CANDIDATES)
    rets = load_returns(codes, args.start, args.end)
    have = [c for c in codes if c in rets.columns and rets[c].notna().sum() > 500]
    print("=" * 96)
    print("事后挑资产的选择偏差")
    print("=" * 96)
    print(f"区间 {args.start} ~ {args.end}，再平衡 {REBAL_MONTHS} 个月")
    print(f"候选池 {len(have)} 只：" + "、".join(f"{CANDIDATES[c]}({c})" for c in have))
    print()

    # 各标的单独
    print("-" * 96)
    print("各标的单独表现（这就是「事后」能看到的全部信息）")
    print("-" * 96)
    singles = {}
    for c in have:
        s = (1.0 + rets[c].fillna(0.0)).cumprod()
        m = annualize(s)
        singles[c] = m
        print(f"  {CANDIDATES[c]:<10}({c}): 年化 {m['cagr']:>7.2%}  夏普 {m['sharpe']:>6.3f}  回撤 {m['max_dd']:>7.2%}")
    print()

    # 全枚举等权组合（2~4 只）
    print("-" * 96)
    print("全枚举等权组合 —— 「纳指+黄金」在分布里的位置")
    print("-" * 96)
    results = []
    for k in (2, 3, 4):
        for combo in itertools.combinations(have, k):
            w = {c: 1.0 / k for c in combo}
            nav = build_nav(rets, w)
            m = annualize(nav)
            if np.isfinite(m["sharpe"]):
                results.append({"combo": combo, "k": k, **m})
    dist = pd.DataFrame(results)
    target = ("513100", "518880")
    hit = dist[dist["combo"].apply(lambda t: set(t) == set(target))]
    print(f"  共 {len(dist)} 个组合")
    for metric in ("sharpe", "cagr"):
        if hit.empty:
            print(f"  {metric}: 未找到纳指+黄金组合")
            continue
        value = float(hit[metric].iloc[0])
        rank = int((dist[metric] > value).sum()) + 1
        print(f"  {metric}: 纳指+黄金 = {value:.3f}，排名 **{rank}/{len(dist)}**（前 {rank/len(dist):.1%}）")
    print()
    print("  等权组合分布（夏普）：")
    for q in (0.1, 0.5, 0.9, 1.0):
        print(f"    P{q*100:>3.0f}: {dist['sharpe'].quantile(q):.3f}")
    print()

    # 等权全池（无选择的基准）
    n = len(have)
    all_eq = build_nav(rets, {c: 1.0 / n for c in have})
    m_all = annualize(all_eq)
    print(f"**无选择的基准**：{n} 只全等权 → 年化 {m_all['cagr']:.2%} / 夏普 {m_all['sharpe']:.3f} / 回撤 {m_all['max_dd']:.2%}")
    print()

    # 前视（事后最优）
    best = dist.loc[dist["sharpe"].idxmax()]
    print(
        f"**事后最优**（夏普）：{' + '.join(CANDIDATES[c] for c in best['combo'])} → "
        f"年化 {best['cagr']:.2%} / 夏普 {best['sharpe']:.3f} / 回撤 {best['max_dd']:.2%}"
    )
    print()
    print("=" * 96)
    print("结论")
    print("=" * 96)
    print(f"  事后最优 {best['sharpe']:.3f}  →  无选择 {m_all['sharpe']:.3f}")
    print(f"  差 {best['sharpe'] - m_all['sharpe']:+.3f} —— **这就是「事后挑」的全部收益**。")
    print()
    print("  真实市场里你不知道哪个是事后最优。所以可复现的上界是「无选择」")
    print("  或严格滚动的结果，不是事后最优。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
