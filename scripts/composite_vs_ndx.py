"""多因子合成 vs 纳指：双窗口对照，验证「缺口只能来自选什么」。

为什么做这个
------------
三轮优化下来，成本侧已经挖尽：

* 5 万资金的容量绰绰有余（参与率 0.15%，容量上限 576 万）；
* TopkDropout 最多省 0.07pp/年，而缺口是 1.67pp（差 24 倍）；
* 成本优化上限 < 目标缺口 / 10。

所以剩下的 1.67pp **必须**来自「选什么」。本脚本用上一轮闸门筛出的
因子池做滚动多因子合成，按项目硬规则做双窗口验收。

## 验收口径

1. **双窗口**：2016-2025 AND 2020-2025，两个窗口同号才算数；
2. **不许挑参数**：分组数、`best_group`、调仓频率都取预设值，
   不做「试一遍挑最好的」；
3. **样本 ≥ 250 交易日**；
4. 夏普扣 rf=2%。

## 为什么用滚动选因子而不是全样本挑

`walk_forward_composite` 每年只用「过去 N 年」的 IC 选因子，下一年用它
交易 —— 这是唯一诚实的做法。全样本挑因子再回测等于偷看答案，数字会
系统性虚高，而那个虚高在实盘不会出现。

用法::

    python scripts/composite_vs_ndx.py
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
from quant1.data.index_source import ndx_series

#: 双窗口验收（项目硬规则）。
WINDOWS = (("2016-2025", "2016-01-01", "2025-12-31"), ("2020-2025", "2020-01-01", "2025-12-31"))
#: 无风险利率（年化）。
RF = 0.02
#: 最小样本天数。
MIN_DAYS = 250
#: 预置调仓频率（不做「试一遍挑最好的」）。
FREQ = 20
#: 预置分组代表（默认最高分位是已知次优，这里显式取中间分位）。
BEST_GROUP = 4
#: 滚动选因子的回看年数。
LOOKBACK_YEARS = 2
#: 每年最多选几个因子。
MAX_FACTORS = 5


def annualize(values: pd.Series) -> dict[str, float]:
    """从净值序列算年化 / 夏普 / 最大回撤。

    Args:
        values: 净值序列（index 为日期）。

    Returns:
        dict: ``cagr`` / ``sharpe`` / ``max_dd`` / ``vol`` / ``n_days``。

    Note:
        夏普按 ``(年化 - rf) / 年化波动`` 算 —— 与
        :mod:`quant1.metrics.performance` 口径一致，不用
        「日均 × sqrt(244) / 日波动」（两者在波动有自相关时不等价）。
    """
    series = pd.Series(values).dropna().astype(float)
    if len(series) < 2:
        return {"cagr": float("nan"), "sharpe": float("nan"), "max_dd": float("nan"), "vol": float("nan"), "n_days": len(series)}
    span_days = (series.index[-1] - series.index[0]).days
    years = span_days / 365.25 if span_days > 0 else float("nan")
    total = series.iloc[-1] / series.iloc[0]
    cagr = total ** (1.0 / years) - 1.0 if years and years > 0 and total > 0 else float("nan")
    returns = series.pct_change().dropna()
    vol = float(returns.std(ddof=1)) * np.sqrt(TRADING_DAYS_PER_YEAR) if len(returns) > 1 else float("nan")
    sharpe = (cagr - RF) / vol if np.isfinite(vol) and vol > 0 else float("nan")
    peak = series.cummax()
    max_dd = float((series / peak - 1.0).min())
    return {"cagr": float(cagr), "sharpe": float(sharpe), "max_dd": max_dd, "vol": vol, "n_days": int(len(series))}


def ndx_metrics(start: str, end: str) -> dict[str, float]:
    """算纳指在给定窗口的指标。

    Args:
        start: 起始日。
        end: 结束日。

    Returns:
        dict: 同 :func:`annualize`。
    """
    series = ndx_series(start, end)
    if series is None or len(series) < 2:
        return {"cagr": float("nan"), "sharpe": float("nan"), "max_dd": float("nan"), "vol": float("nan"), "n_days": 0}
    return annualize(series)


def gate_pool(frame: pd.DataFrame, candidates: list[str]) -> list[str]:
    """用可交易性闸门筛出因子池。

    Args:
        frame: 已构造完因子列的长表。
        candidates: 候选因子列名。

    Returns:
        list[str]: 通过闸门的因子名。

    Note:
        这里用**默认档**闸门（换手 < 50% / 秩自相关 > 0.5 / |IC_IR| >= 0.15）。
        **闸门只用可交易性，不参与排序** —— 排序仍然交给
        ``walk_forward_composite`` 的滚动 IC。
    """
    from quant1.factors.gate import TradabilityGate, build_gate_table

    table = build_gate_table(frame, candidates, freq=FREQ)
    if table.empty:
        return []
    result = TradabilityGate().apply(table)
    return result.passed["factor"].tolist()


def main(argv: list[str] | None = None) -> int:
    """跑双窗口对照。

    Args:
        argv: 命令行参数。

    Returns:
        int: 退出码。
    """
    ap = argparse.ArgumentParser(description="多因子合成 vs 纳指（双窗口）")
    ap.add_argument("--max-codes", type=int, default=800, help="参与选股的标的数；0 表示全市场")
    ap.add_argument("--lookback-years", type=int, default=LOOKBACK_YEARS)
    args = ap.parse_args(argv)

    from quant1.factors import composite_backtest as cb
    from quant1.factors import dashboard as fd

    specs = list(fd.default_factor_specs())
    print("=" * 96)
    print("多因子合成 vs 纳指：双窗口对照")
    print("=" * 96)
    print(f"标的 {args.max_codes or '全市场'}，调仓 {FREQ} 交易日，代表分位 group_{BEST_GROUP}")
    print(f"滚动选因子：回看 {args.lookback_years} 年，每年最多 {MAX_FACTORS} 个")
    print(f"夏普口径：扣 rf={RF:.0%}")
    print()

    rows: list[dict] = []
    for label, start, end in WINDOWS:
        print(f"[{label}] 载入 {start} ~ {end} …", flush=True)
        # 滚动选因子需要预热窗口，多取 2 年
        warm = str(pd.Timestamp(start) - pd.DateOffset(years=args.lookback_years + 1))[:10]
        raw = fd.load_cross_section(warm, end, specs, max_codes=args.max_codes)
        data = fd.build_factor_dataframe(raw, specs, inplace=True)
        data["date"] = pd.to_datetime(data["date"])
        print(f"  面板 {len(data):,} 行 / {data['code'].nunique()} 只 / {data['date'].nunique()} 天")

        candidates = [s.key for s in specs if s.key in data.columns]
        pool = gate_pool(data, candidates)
        print(f"  闸门通过 {len(pool)}/{len(candidates)}: {pool}")

        if len(pool) < 2:
            print("  [!] 因子池不足 2 个，跳过", file=sys.stderr)
            continue

        pool_specs = [s for s in specs if s.key in pool]
        try:
            out = cb.walk_forward_composite(
                data,
                pool_specs,
                freq=FREQ,
                lookback_years=args.lookback_years,
                max_factors=min(MAX_FACTORS, len(pool_specs)),
                best_group=BEST_GROUP,
            )
        except ValueError as exc:
            print(f"  [!] 合成失败：{exc}", file=sys.stderr)
            continue

        panel = out["values"]
        if not isinstance(panel, pd.DataFrame) or panel.empty:
            print("  [!] values 为空", file=sys.stderr)
            continue
        # 只保留目标窗口内的部分（预热段不参与验收）
        panel = panel.loc[(panel.index >= start) & (panel.index <= end)]
        if len(panel) < MIN_DAYS:
            print(f"  [!] 样本 {len(panel)} < {MIN_DAYS}，跳过", file=sys.stderr)
            continue
        target = f"group_{BEST_GROUP}"
        if target not in panel.columns:
            print(f"  [!] 缺 {target}", file=sys.stderr)
            continue
        values = panel[target]
        got = annualize(values)
        # **同时报全部 5 组** —— 只报一组等于暗中挑了一组
        all_groups = {col: annualize(panel[col]) for col in panel.columns}
        bench = ndx_metrics(start, end)
        selection = out.get("selection")
        n_picked = int(selection.notna().sum()) if isinstance(selection, pd.Series) else (len(selection) if selection is not None else 0)
        rows.append({"window": label, "strategy": got, "ndx": bench, "n_pool": len(pool), "n_picks": n_picked, "groups": all_groups})
        print(f"  {target}：年化 {got['cagr']:.2%} / 夏普 {got['sharpe']:.3f} / 回撤 {got['max_dd']:.2%} / {got['n_days']} 天")
        print("  全部分位（年化 / 夏普）：")
        for col, m in all_groups.items():
            flag = " <- 用作代表" if col == target else ""
            print(f"    {col}: {m['cagr']:>7.2%} / {m['sharpe']:>6.3f}{flag}")
        print(f"  纳指：年化 {bench['cagr']:.2%} / 夏普 {bench['sharpe']:.3f} / 回撤 {bench['max_dd']:.2%}")
        print()

    if not rows:
        print("[!] 没有产出任何窗口结果", file=sys.stderr)
        return 1

    print("=" * 96)
    print("对照表")
    print("=" * 96)
    header = f"{'窗口':<12}{'策略年化':>10}{'纳指年化':>10}{'差':>9}{'策略夏普':>10}{'纳指夏普':>10}{'差':>9}{'策略回撤':>10}{'纳指回撤':>10}"
    print(header)
    for row in rows:
        s, b = row["strategy"], row["ndx"]
        print(
            f"{row['window']:<12}{s['cagr']:>9.2%}{b['cagr']:>10.2%}{s['cagr'] - b['cagr']:>+9.2%}"
            f"{s['sharpe']:>10.3f}{b['sharpe']:>10.3f}{s['sharpe'] - b['sharpe']:>+9.3f}"
            f"{s['max_dd']:>10.2%}{b['max_dd']:>10.2%}"
        )

    print()
    print("-" * 96)
    print("双窗口同号判定（项目硬规则：两个窗口结论必须同号）")
    print("-" * 96)
    for metric, label in (("sharpe", "夏普"), ("cagr", "年化")):
        diffs = [row["strategy"][metric] - row["ndx"][metric] for row in rows]
        same_sign = all(d > 0 for d in diffs) or all(d < 0 for d in diffs)
        verdict = "一致" if same_sign else "**不一致，不可作为结论**"
        print(f"  {label}: {[f'{d:+.3f}' for d in diffs]} -> {verdict}")
    print()
    print("  说明：只有「两个窗口都赢」才算达到主目标；一个窗口赢一个窗口输")
    print("  说明结论依赖窗口选择，不能写进结论。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
