"""组合层实验：A 股 alpha 组合 + 纳指，能否在双窗口都超越纳指？

为什么这是**唯一**有依据的方向
------------------------------
`scripts/composite_vs_ashare.py` 已经把事实拆清楚了（300 只 / freq=20 / group_4）：

| 窗口 | 策略年化 | hs300 | **超额** | 策略夏普 | hs300 夏普 | **超额** |
|---|---|---|---|---|---|---|
| 2016-2025 | 7.60% | 3.32% | **+4.28%** | 0.268 | 0.077 | **+0.190** |
| 2020-2025 | 13.89% | 1.73% | **+12.17%** | 0.580 | -0.016 | **+0.596** |

**A 股选股是有效的**（双窗口超额同号）。输给纳指不是选股问题，是
A 股 beta 只有 3.32%/1.73%，而纳指 18.85%/19.06% —— **选错市场**。

所以「组合含全球资产超越纳指」的正确解法是**资产配置**，不是继续调因子：
A 股 alpha 提供与纳指低相关的收益流，两者按某个权重组合，风险调整后
收益才可能同时超过纳指。

本脚本只做一件事：**在双窗口上枚举 A 股策略权重，找出同时满足
「年化 ≥ 纳指」与「夏普 ≥ 纳指」的区间**，并报告它对权重的敏感度
（区间越宽越可信，越窄越是过拟合）。

用法::

    python scripts/portfolio_ndx.py --max-codes 300
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quant1.config import DAYS_PER_YEAR, TRADING_DAYS_PER_YEAR

#: 双窗口验收（项目硬规则）。
WINDOWS = (("2016-2025", "2016-01-01", "2025-12-31"), ("2020-2025", "2020-01-01", "2025-12-31"))
#: 无风险利率。
RF = 0.02
#: 预置调仓频率。
FREQ = 20
#: 预置代表分位。
BEST_GROUP = 4
#: 滚动选因子回看年数。
LOOKBACK_YEARS = 2
#: 每年最多选几个因子。
MAX_FACTORS = 5
#: 枚举的 A 股权重（0 = 纯纳指，1 = 纯 A 股）。
WEIGHT_GRID = np.round(np.arange(0.0, 1.0001, 0.05), 2)
#: 纳指侧标的：513100（人民币计价，与 A 股同一资金池，可直接相加）。
NDX_ETF = Path("bench/纳指100.parquet")


def annualize(values: pd.Series) -> dict[str, float]:
    """从净值序列算年化 / 夏普 / 最大回撤。"""
    series = pd.Series(values).dropna().astype(float)
    if len(series) < 2:
        return {"cagr": float("nan"), "sharpe": float("nan"), "max_dd": float("nan"), "vol": float("nan"), "n_days": len(series)}
    span_days = (series.index[-1] - series.index[0]).days
    years = span_days / DAYS_PER_YEAR if span_days > 0 else float("nan")
    total = float(series.iloc[-1] / series.iloc[0])
    cagr = total ** (1.0 / years) - 1.0 if years and years > 0 and total > 0 else float("nan")
    returns = series.pct_change().dropna()
    vol = float(returns.std(ddof=1)) * np.sqrt(TRADING_DAYS_PER_YEAR) if len(returns) > 1 else float("nan")
    sharpe = (cagr - RF) / vol if np.isfinite(vol) and vol > 0 else float("nan")
    peak = series.cummax()
    max_dd = float((series / peak - 1.0).min())
    return {"cagr": float(cagr), "sharpe": float(sharpe), "max_dd": max_dd, "vol": vol, "n_days": int(len(series))}


def load_ndx_etf(start: str, end: str) -> pd.Series | None:
    """读 513100 场内价格序列（人民币计价）。"""
    if not NDX_ETF.is_file():
        return None
    frame = pd.read_parquet(NDX_ETF)
    date_col = "日期" if "日期" in frame.columns else "date"
    close_col = "收盘" if "收盘" in frame.columns else "close"
    work = frame[[date_col, close_col]].copy()
    work.columns = ["date", "close"]
    work["date"] = pd.to_datetime(work["date"])
    work["close"] = pd.to_numeric(work["close"], errors="coerce")
    work = work.dropna().sort_values("date")
    sub = work.loc[(work["date"] >= pd.Timestamp(start)) & (work["date"] <= pd.Timestamp(end))]
    if len(sub) < 2:
        return None
    return pd.Series(sub["close"].to_numpy(dtype=float), index=pd.DatetimeIndex(sub["date"]), name="ndx_etf")


def blend(a: pd.Series, b: pd.Series, weight_a: float) -> pd.Series:
    """按日收益加权组合两条净值，返回归一化净值。

    Args:
        a: 净值序列 A。
        b: 净值序列 B。
        weight_a: A 的权重（0~1）。

    Returns:
        pd.Series: 组合净值（起点 1.0），索引为两者共同交易日。

    Note:
        **必须按日收益加权，不能按净值直接相加。** 两条净值起点 / 量纲不同时
        直接相加会让权重隐含成「按净值水平分配」，与设定的 ``weight_a`` 无关。
        而且必须**先对齐交易日再求收益** —— 用 ``ffill`` 对齐后算收益，等价于
        「非交易日照常持有」。
    """
    left = a.dropna().astype(float)
    right = b.dropna().astype(float)
    joined = pd.concat([left.rename("a"), right.rename("b")], axis=1).sort_index()
    # 交易日并集上对齐：非交易日沿用上一个价格（持有不动）
    joined = joined.ffill().dropna()
    if len(joined) < 2:
        return pd.Series(dtype=float)
    ret_a = joined["a"].pct_change().fillna(0.0)
    ret_b = joined["b"].pct_change().fillna(0.0)
    ret = weight_a * ret_a + (1.0 - weight_a) * ret_b
    return (1.0 + ret).cumprod()


def main(argv: list[str] | None = None) -> int:
    """跑权重枚举实验。

    Args:
        argv: 命令行参数。

    Returns:
        int: 退出码。
    """
    from quant1.factors import composite_backtest as cb
    from quant1.factors import dashboard as fd
    from quant1.factors.gate import TradabilityGate, build_gate_table

    ap = argparse.ArgumentParser(description="A 股 alpha + 纳指 的组合层实验")
    ap.add_argument("--max-codes", type=int, default=300)
    args = ap.parse_args(argv)

    specs = list(fd.default_factor_specs())
    print("=" * 96)
    print("组合层：A 股 alpha 组合 + 纳指，双窗口能否同时赢在年化与夏普")
    print("=" * 96)

    summary: list[dict] = []
    for label, start, end in WINDOWS:
        print(f"\n[{label}] 构造 A 股策略净值 …", flush=True)
        warm = str(pd.Timestamp(start) - pd.DateOffset(years=LOOKBACK_YEARS + 1))[:10]
        raw = fd.load_cross_section(warm, end, specs, max_codes=args.max_codes)
        data = fd.build_factor_dataframe(raw, specs, inplace=True)
        data["date"] = pd.to_datetime(data["date"])
        del raw

        candidates = [s.key for s in specs if s.key in data.columns]
        table = build_gate_table(data, candidates, freq=FREQ)
        pool = TradabilityGate().apply(table).passed["factor"].tolist()
        print(f"  闸门通过 {len(pool)}: {pool}")

        pool_specs = [s for s in specs if s.key in pool]
        out = cb.walk_forward_composite(
            data, pool_specs, freq=FREQ, lookback_years=LOOKBACK_YEARS, max_factors=min(MAX_FACTORS, len(pool_specs)), best_group=BEST_GROUP
        )
        panel = out["values"]
        panel = panel.loc[(panel.index >= start) & (panel.index <= end)]
        alpha = panel[f"group_{BEST_GROUP}"]
        ndx = load_ndx_etf(start, end)
        if ndx is None:
            print("  [!] 缺纳指 ETF 数据", file=sys.stderr)
            continue

        base_a = annualize(alpha)
        base_n = annualize(ndx)
        print(
            f"  A 股策略 : 年化 {base_a['cagr']:>7.2%} / 夏普 {base_a['sharpe']:>6.3f} / 波动 {base_a['vol']:>6.2%} / 回撤 {base_a['max_dd']:>7.2%}"
        )
        print(
            f"  纳指 513100: 年化 {base_n['cagr']:>7.2%} / 夏普 {base_n['sharpe']:>6.3f} / 波动 {base_n['vol']:>6.2%} / 回撤 {base_n['max_dd']:>7.2%}"
        )
        print()
        print(f"  {'A 股权重':>8} {'组合年化':>9} {'组合夏普':>9} {'组合回撤':>9}  达标")
        for w in WEIGHT_GRID:
            nav = blend(alpha, ndx, float(w))
            if len(nav) < 250:
                continue
            got = annualize(nav)
            win_cagr = got["cagr"] >= base_n["cagr"]
            win_sharpe = got["sharpe"] >= base_n["sharpe"]
            flags = ("年化" if win_cagr else "    ") + ("+夏普" if win_sharpe else "     ")
            mark = "  <<< 双赢" if (win_cagr and win_sharpe) else ""
            print(f"  {w:>8.0%} {got['cagr']:>8.2%} {got['sharpe']:>9.3f} {got['max_dd']:>8.2%}  {flags}{mark}")
            summary.append({"window": label, "weight": float(w), "cagr": got["cagr"], "sharpe": got["sharpe"], "max_dd": got["max_dd"]})

    if not summary:
        print("[!] 没有产出", file=sys.stderr)
        return 1

    frame = pd.DataFrame(summary)
    print()
    print("=" * 96)
    print("双窗口同时达标（年化 ≥ 纳指 且 夏普 ≥ 纳指）的权重区间")
    print("=" * 96)

    # 每个权重在**所有窗口**都达标才算
    piv_c = frame.pivot(index="weight", columns="window", values="cagr")
    piv_s = frame.pivot(index="weight", columns="window", values="sharpe")
    if piv_c.shape[1] < len(WINDOWS):
        print("[!] 窗口不足，无法做双窗口判定", file=sys.stderr)
        return 1
    ndx_c = {}
    ndx_s = {}
    for label, start, end in WINDOWS:
        series = load_ndx_etf(start, end)
        m = annualize(series) if series is not None else {"cagr": float("nan"), "sharpe": float("nan")}
        ndx_c[label], ndx_s[label] = m["cagr"], m["sharpe"]
    all_ok = []
    for w in piv_c.index:
        if all(piv_c.loc[w, lb] >= ndx_c[lb] and piv_s.loc[w, lb] >= ndx_s[lb] for lb, _, _ in WINDOWS if lb in piv_c.columns):
            all_ok.append(float(w))
    if all_ok:
        print(f"  通过权重：{min(all_ok):.0%} ~ {max(all_ok):.0%}（共 {len(all_ok)} 个刻度，区间宽度 {max(all_ok) - min(all_ok):.0%}）")
    else:
        print("  **不存在**同时达标的权重 —— 结论是「资产配置也救不了」，而不是「换个权重就好」。")
        print("  各窗口的最优权重（仅供诊断，不得作为结论）：")
        for label, _, _ in WINDOWS:
            sub = frame[frame["window"] == label]
            best = sub.loc[sub["sharpe"].idxmax()]
            print(f"    {label}: 夏普最高在 A 股权重 {best['weight']:.0%}（夏普 {best['sharpe']:.3f} vs 纳指 {ndx_s[label]:.3f}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
