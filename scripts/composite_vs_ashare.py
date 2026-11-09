"""A 股多因子选股 vs **A 股基准**：把「相对收益」这件事量清。

为什么要单独这个脚本
--------------------
项目硬规则把两个目标分开写：

* **组合层**（含全球资产）在夏普 / 年化 / 回撤上超越**纳指**；
* **A 股多因子选股**负责**跑赢 A 股指数**（相对收益）。

而 ``scripts/composite_vs_ndx.py`` 直接拿 A 股纯多头选股去比纳指 —— 那是
**跨市场比较**：A 股指数本身 2016-2025 年化就远低于纳指，所以「输给纳指」
里面混着 beta 差（选错市场）与 alpha 差（选股无效）两件事，无法归因。

本脚本把两件事拆开：

* ``策略 vs A 股基准`` —— 这才是「选股有没有用」；
* ``A 股基准 vs 纳指`` —— 这是「市场选择」的贡献，与选股无关。

用法::

    python scripts/composite_vs_ashare.py --max-codes 300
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
from quant1.data.index_source import ndx_series

#: 双窗口验收（项目硬规则）。
WINDOWS = (("2016-2025", "2016-01-01", "2025-12-31"), ("2020-2025", "2020-01-01", "2025-12-31"))
#: 无风险利率（年化）。
RF = 0.02
#: 最小样本天数。
MIN_DAYS = 250
#: 预置调仓频率。
FREQ = 20
#: 预置代表分位（默认最高分位是已知次优，见 composite_backtest 的说明）。
BEST_GROUP = 4
#: 滚动选因子的回看年数。
LOOKBACK_YEARS = 2
#: 每年最多选几个因子。
MAX_FACTORS = 5
#: A 股基准：``bench/`` 下的指数 ETF 行情（含分红前价格，口径见下方说明）。
A_BENCHMARKS = {"hs300": "bench/hs300.parquet", "hs500": "bench/hs500.parquet", "hs1000": "bench/hs1000.parquet"}


def annualize(values: pd.Series) -> dict[str, float]:
    """从净值序列算年化 / 夏普 / 最大回撤。

    Args:
        values: 净值序列（index 为日期）。

    Returns:
        dict: ``cagr`` / ``sharpe`` / ``max_dd`` / ``vol`` / ``n_days``。

    Note:
        夏普按 ``(年化 - rf) / 年化波动``，与
        :mod:`quant1.metrics.performance` 口径一致。
    """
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


def index_series(path: str, start: str, end: str) -> pd.Series | None:
    """读 ``bench/`` 下的指数 ETF 行情，返回收盘价序列。

    Args:
        path: parquet 路径。
        start: 起始日。
        end: 结束日。

    Returns:
        pd.Series | None: 收盘价序列；文件缺失或区间内不足 2 点时 ``None``。

    Note:
        **这是 ETF 场内价格，不是指数本身。** 两者在长区间会差出分红（ETF 的
        净值含分红再投资，场内价格含折溢价）。这里只用它做**同市场对照**，
        两边（策略 / 基准）都不含股息，所以相对结论不受影响；但**不能**拿它
        与纳指指数直接比绝对年化。
    """
    file = Path(path)
    if not file.is_file():
        return None
    frame = pd.read_parquet(file)
    date_col = "日期" if "日期" in frame.columns else "date"
    close_col = "收盘" if "收盘" in frame.columns else "close"
    frame = frame[[date_col, close_col]].copy()
    frame.columns = ["date", "close"]
    frame["date"] = pd.to_datetime(frame["date"])
    frame["close"] = pd.to_numeric(frame["close"], errors="coerce")
    frame = frame.dropna().sort_values("date")
    lo, hi = pd.Timestamp(start), pd.Timestamp(end)
    sub = frame.loc[(frame["date"] >= lo) & (frame["date"] <= hi)]
    if len(sub) < 2:
        return None
    return pd.Series(sub["close"].to_numpy(dtype=float), index=pd.DatetimeIndex(sub["date"]), name="close")


def ndx_metrics(start: str, end: str) -> dict[str, float]:
    """算纳指在给定窗口的指标。"""
    series = ndx_series(start, end)
    if series is None or len(series) < 2:
        return {"cagr": float("nan"), "sharpe": float("nan"), "max_dd": float("nan"), "vol": float("nan"), "n_days": 0}
    return annualize(series)


def gate_pool(frame: pd.DataFrame, candidates: list[str]) -> list[str]:
    """用可交易性闸门筛出因子池。"""
    from quant1.factors.gate import TradabilityGate, build_gate_table

    table = build_gate_table(frame, candidates, freq=FREQ)
    if table.empty:
        return []
    return TradabilityGate().apply(table).passed["factor"].tolist()


def _check_dual_window(rows: list[dict], key: str, label: str) -> None:
    """打印双窗口同号判定。

    Args:
        rows: 每个窗口的结果行。
        key: 指标名（``sharpe`` / ``cagr``）。
        label: 中文标签。
    """
    diffs = [row["strategy"][key] - row["bench"][key] for row in rows]
    same_sign = all(d > 0 for d in diffs) or all(d < 0 for d in diffs)
    verdict = "**一致**" if same_sign else "**不一致，不可作为结论**"
    print(f"  {label}: {[f'{d:+.3f}' for d in diffs]} -> {verdict}")


def main(argv: list[str] | None = None) -> int:
    """跑 A 股基准对照。

    Args:
        argv: 命令行参数。

    Returns:
        int: 退出码。
    """
    ap = argparse.ArgumentParser(description="A 股多因子选股 vs A 股基准（相对收益）")
    ap.add_argument("--max-codes", type=int, default=300, help="参与选股的标的数；0 表示全市场")
    ap.add_argument("--bench", default="hs300", choices=sorted(A_BENCHMARKS), help="A 股基准指数 ETF")
    ap.add_argument("--lookback-years", type=int, default=LOOKBACK_YEARS)
    args = ap.parse_args(argv)

    from quant1.factors import composite_backtest as cb
    from quant1.factors import dashboard as fd

    specs = list(fd.default_factor_specs())
    print("=" * 92)
    print(f"A 股多因子选股 vs {args.bench}（相对收益口径）")
    print("=" * 92)
    print(f"标的 {args.max_codes or '全市场'}，调仓 {FREQ} 交易日，代表分位 group_{BEST_GROUP}，夏普扣 rf={RF:.0%}")
    print()

    for label, start, end in WINDOWS:
        print(f"[{label}] 载入 {start} ~ {end} …", flush=True)
        warm = str(pd.Timestamp(start) - pd.DateOffset(years=args.lookback_years + 1))[:10]
        raw = fd.load_cross_section(warm, end, specs, max_codes=args.max_codes)
        data = fd.build_factor_dataframe(raw, specs, inplace=True)
        data["date"] = pd.to_datetime(data["date"])
        del raw

        candidates = [s.key for s in specs if s.key in data.columns]
        pool = gate_pool(data, candidates)
        print(f"  面板 {len(data):,} 行 / {data['code'].nunique()} 只；闸门通过 {len(pool)}/{len(candidates)}: {pool}")

        rows: list[dict] = []
        for bench_name, path in A_BENCHMARKS.items():
            series = index_series(path, start, end)
            if series is None:
                print(f"  [!] {bench_name} 区间内无数据，跳过")
                continue
            bench = annualize(series)
            rows.append({"window": label, "name": bench_name, "strategy": None, "bench": bench})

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
        panel = panel.loc[(panel.index >= start) & (panel.index <= end)]
        if len(panel) < MIN_DAYS:
            print(f"  [!] 样本 {len(panel)} < {MIN_DAYS}，跳过", file=sys.stderr)
            continue
        target = f"group_{BEST_GROUP}"
        if target not in panel.columns:
            print(f"  [!] 缺 {target}", file=sys.stderr)
            continue
        strategy = annualize(panel[target])
        ndx = ndx_metrics(start, end)

        print(f"  策略 group_{BEST_GROUP}: 年化 {strategy['cagr']:>7.2%} / 夏普 {strategy['sharpe']:>6.3f} / 回撤 {strategy['max_dd']:>7.2%}")
        for row in rows:
            b = row["bench"]
            row["strategy"] = strategy
            excess_cagr = strategy["cagr"] - b["cagr"]
            excess_sharpe = strategy["sharpe"] - b["sharpe"]
            print(
                f"  vs {row['name']:<7}: 基准年化 {b['cagr']:>7.2%} / 夏普 {b['sharpe']:>6.3f}"
                f"  -> 超额年化 {excess_cagr:>+7.2%} / 超额夏普 {excess_sharpe:>+.3f}"
            )
        for row in rows:
            if row["name"] == args.bench:
                _check_dual_window([row], "cagr", f"超额年化 vs {args.bench}")
                _check_dual_window([row], "sharpe", f"超额夏普 vs {args.bench}")
        print(f"  （参照）纳指 {label}: 年化 {ndx['cagr']:>7.2%} / 夏普 {ndx['sharpe']:>6.3f} / 回撤 {ndx['max_dd']:>7.2%}")
        print()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
