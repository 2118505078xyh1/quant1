"""ETF 择时 CLI：回测 / 当前信号 / 参数扫描 / 容量 / 多标的对比。

用法
----
::

    python -m quant1.scripts.etf_timing signal
    python -m quant1.scripts.etf_timing backtest --code 159901 --period 44
    python -m quant1.scripts.etf_timing scan --code 159901 --start 2016-01-04
    python -m quant1.scripts.etf_timing compare
    python -m quant1.scripts.etf_timing capacity --capital 1000000

为什么单独一个 CLI
------------------
:mod:`quant1.scripts.etf` 是**组合层**（选池 → 配权 → 定期再平衡），
本模块是**单标的择时层**（0/1 仓位 → 满仓进出）。两者的成本假设、信号
语义、执行规则都不同，混在一起会出现「用组合的费率算择时」这类静默偏差。
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from quant1.data.etf_quote import ETF_INDEX, ETF_NAMES, load_etf_quote
from quant1.strategy.etf_backtest import run_etf_timing
from quant1.strategy.etf_timing import DEFAULT_CODE, DEFAULT_PERIOD, current_signal

logger = logging.getLogger(__name__)

#: 参与对比的 ETF（按流动性与数据质量筛过）。
UNIVERSE: tuple[str, ...] = ("159901", "510500", "512500", "159922", "159943", "510580", "159935")

#: 流动性门槛（日成交额中位数，元）。低于它回测再漂亮也执行不了。
MIN_TURNOVER = 1e7


def _fmt_pct(value: float) -> str:
    """把小数格式化成百分比字符串。"""
    if value is None or not np.isfinite(value):
        return "-"
    return f"{value * 100:+.2f}%"


def _load(code: str, check: bool = True) -> tuple[pd.DataFrame, Any]:
    """抓取并校验一只 ETF 的行情。"""
    return load_etf_quote(code, check=check)


def cmd_signal(args: argparse.Namespace) -> int:
    """打印**当前**的择时信号（回答「今天该不该买」）。"""
    quotes, quality = _load(args.code, check=not args.no_check)
    state = current_signal(quotes, args.period)
    print(f"标的      : {args.code} {ETF_NAMES.get(args.code, '')}（{ETF_INDEX.get(args.code, '?')}）")
    print(f"数据      : {quality.n_bars} 根 bar，{quotes.index[0].date()} → {quotes.index[-1].date()}")
    print(
        f"数据质量  : corr {quality.corr:.4f}  跟踪误差 {quality.tracking_error:+.2%}  "
        f"折算 {quality.n_splits} 次  分红 {quality.n_dividends} 次  "
        f"日成交额中位数 {quality.median_turnover / 1e8:.2f} 亿"
    )
    print(f"均线      : MA({state['period']}) = {state['ma']:.4f}")
    print(f"收盘      : {state['close']:.4f}（相对均线 {state['distance_pct']:+.2%}）")
    print(f"最新 bar  : {pd.Timestamp(state['last_date']).date()}")
    print(f"上次翻转  : {pd.Timestamp(state['changed_on']).date() if state['changed_on'] is not None else '-'}")
    print(f"当前信号  : {state['signal']} → {state['state']}")
    if state["signal"] == 1:
        print("\n→ **持仓中**。信号未变则无需操作。")
    else:
        print("\n→ **空仓**。信号未变则无需操作；下一个交易日开盘若价格上穿均线则建仓。")
    if args.json:
        print(json.dumps({k: (str(v) if isinstance(v, (pd.Timestamp,)) else v) for k, v in state.items()}, ensure_ascii=False, indent=2))
    return 0


def cmd_backtest(args: argparse.Namespace) -> int:
    """跑一次回测并打印绩效。"""
    quotes, quality = _load(args.code, check=not args.no_check)
    res = run_etf_timing(
        quotes,
        period=args.period,
        code=args.code,
        start_date=args.start,
        end_date=args.end,
        cash=args.cash,
        quality=quality,
    )
    m = res.metrics
    print(f"=== {args.code} {ETF_NAMES.get(args.code, '')}  MA({args.period})  {res.start_date} ~ {res.end_date} ===")
    print(
        f"成本      : 佣金 {res.cost['buy']:.4%}/边  滑点 {res.cost['slippage']:.4%}  "
        f"冲击系数 {res.cost['impact_coeff']}  最低佣金 {res.cost['min_commission']} 元"
    )
    print(f"规则      : 涨跌停 {res.rule['limit_pct']}  成交量上限 {res.rule['volume_limit_pct']}  T+{0 if not res.rule['t_plus_one'] else 1}")
    print()
    print(
        f"  年化      {m['strategy_cagr']:.2%}      夏普 {m['strategy_sharpe']:.3f}      "
        f"最大回撤 {m['strategy_max_dd']:.2%}      Calmar {m['strategy_calmar']:.3f}"
    )
    print(
        f"  年化波动  {m['strategy_volatility']:.2%}      索提诺 {m['sortino_ratio']:.3f}      "
        f"交易 {m['tot_trades']} 笔（{m['trade_frequency']:.2f} 次/年）"
    )
    print(f"  仓位暴露  {m['equity_exposure']:.2%}      胜率 {m['win_ratio']:.1%}")
    print()
    print(f"  基准（买入持有）: 年化 {m['bench_cagr']:.2%}  夏普 {m['bench_sharpe']:.3f}  回撤 {m['bench_max_dd']:.2%}")
    print(
        f"  超额            : 年化 {m['excess_cagr']:.2%}  IR {m.get('information_ratio', float('nan')):.3f}  "
        f"Alpha {m['alpha']:.2%}  Beta {m['beta']:.2f}"
    )

    if not args.no_trades:
        trades = res.trade_df
        print(f"\n--- 最近 10 笔成交（共 {len(trades)} 笔）---")
        tail = trades.tail(10)[["date", "action", "size", "price", "commission", "impact"]]
        print(tail.to_string(index=False))
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        res.value_df.to_csv(out / f"nav_{args.code}_ma{args.period}.csv", encoding="utf-8-sig")
        res.trade_df.to_csv(out / f"trades_{args.code}_ma{args.period}.csv", index=False, encoding="utf-8-sig")
        print(f"\n已写出 {out}")
    return 0


def cmd_scan(args: argparse.Namespace) -> int:
    """扫描均线周期。"""
    quotes, quality = _load(args.code, check=not args.no_check)
    rows = []
    for n in range(args.min_period, args.max_period + 1):
        try:
            res = run_etf_timing(
                quotes,
                period=n,
                code=args.code,
                start_date=args.start,
                end_date=args.end,
                cash=args.cash,
                quality=quality,
            )
        except ValueError:
            continue
        m = res.metrics
        rows.append(
            {
                "n": n,
                "cagr": m["strategy_cagr"],
                "vol": m["strategy_volatility"],
                "sharpe": m["strategy_sharpe"],
                "max_dd": m["strategy_max_dd"],
                "calmar": m["strategy_calmar"],
                "trades": m["tot_trades"],
            }
        )
    frame = pd.DataFrame(rows)
    if frame.empty:
        print("无可用结果")
        return 1
    best = frame.loc[frame["sharpe"].idxmax()]
    smooth = frame.sort_values("n").copy()
    smooth["sh_smooth"] = smooth["sharpe"].rolling(11, center=True, min_periods=6).mean()
    plateau = smooth.loc[smooth["sh_smooth"].idxmax()]
    print(f"=== {args.code} 参数扫描 {args.start} ~ {args.end}（成本 5bp/边，quant1 口径 rf=3%/244d）===")
    print(f"argmax   : n={int(best['n']):3d}  夏普 {best['sharpe']:.3f}  年化 {best['cagr']:.2%}  回撤 {best['max_dd']:.2%}")
    print(f"邻域平滑 : n={int(plateau['n']):3d}  夏普 {plateau['sh_smooth']:.3f}")
    show = [n for n in (10, 15, 20, 25, 30, 35, 40, 44, 45, 50, 55, 60, 70, 80, 100, 120, 150, 200) if args.min_period <= n <= args.max_period]
    print("\n" + frame[frame["n"].isin(show)].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    """多标的对比（同一参数、同一成本、同一区间）。"""
    rows = []
    for code in UNIVERSE:
        try:
            quotes, quality = _load(code, check=False)
        except Exception as exc:  # noqa: BLE001 - 单只失败不中断整批
            print(f"{code}: 抓取失败 {type(exc).__name__}: {exc}")
            continue
        liquid = quality.median_turnover >= MIN_TURNOVER
        if not liquid:
            rows.append(
                {
                    "code": code,
                    "name": ETF_NAMES.get(code, ""),
                    "index": ETF_INDEX.get(code, ""),
                    "corr": quality.corr,
                    "turnover_yi": quality.median_turnover / 1e8,
                    "status": "流动性不足",
                    "sharpe": np.nan,
                }
            )
            continue
        res = run_etf_timing(
            quotes,
            period=args.period,
            code=code,
            start_date=args.start,
            end_date=args.end,
            cash=args.cash,
            quality=quality,
        )
        m = res.metrics
        rows.append(
            {
                "code": code,
                "name": ETF_NAMES.get(code, ""),
                "index": ETF_INDEX.get(code, ""),
                "corr": quality.corr,
                "turnover_yi": quality.median_turnover / 1e8,
                "status": "OK",
                "cagr": m["strategy_cagr"],
                "vol": m["strategy_volatility"],
                "sharpe": m["strategy_sharpe"],
                "max_dd": m["strategy_max_dd"],
                "bh_sharpe": m["bench_sharpe"],
                "trades": m["tot_trades"],
            }
        )
    frame = pd.DataFrame(rows)
    cols = ["code", "name", "index", "corr", "turnover_yi", "status", "cagr", "vol", "sharpe", "max_dd", "bh_sharpe", "trades"]
    frame = frame[[c for c in cols if c in frame.columns]]
    print(f"=== 多标的对比 MA({args.period})  {args.start} ~ {args.end} ===")
    print(frame.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    ok = frame[frame["status"] == "OK"]
    if not ok.empty:
        best = ok.loc[ok["sharpe"].idxmax()]
        print(f"\n最优: {best['code']} {best['name']}  夏普 {best['sharpe']:.3f}")
    return 0


def cmd_capacity(args: argparse.Namespace) -> int:
    """容量测算：不同资金规模下的夏普（含二次冲击成本）。"""
    quotes, quality = _load(args.code, check=not args.no_check)
    print(f"=== {args.code} {ETF_NAMES.get(args.code, '')} MA({args.period}) 容量测算 ===")
    print(f"日成交额中位数 {quality.median_turnover / 1e8:.2f} 亿")
    print()
    rows = []
    for capital in (1e5, 5e5, 1e6, 5e6, 1e7, 3e7, 1e8):
        try:
            res = run_etf_timing(
                quotes,
                period=args.period,
                code=args.code,
                start_date=args.start,
                end_date=args.end,
                cash=capital,
                quality=quality,
            )
        except ValueError as exc:
            print(f"  {capital / 1e4:>8.0f} 万: 失败（{exc}）")
            continue
        m = res.metrics
        part = capital / quality.median_turnover if quality.median_turnover > 0 else float("nan")
        rows.append(
            {
                "capital_wan": capital / 1e4,
                "participation": part,
                "cagr": m["strategy_cagr"],
                "sharpe": m["strategy_sharpe"],
                "max_dd": m["strategy_max_dd"],
                "n_trades": m["tot_trades"],
                "skipped_buys": res.timing.skipped_buys,
            }
        )
    frame = pd.DataFrame(rows)
    print(frame.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    if not frame.empty:
        best = frame.loc[frame["sharpe"].idxmax()]
        print(f"\n夏普最优规模: {best['capital_wan']:.0f} 万（夏普 {best['sharpe']:.3f}）")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI 入口。"""
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description="ETF 单标的择时")
    ap.add_argument("cmd", choices=["signal", "backtest", "scan", "compare", "capacity"])
    ap.add_argument("--code", default=DEFAULT_CODE)
    ap.add_argument("--period", type=int, default=DEFAULT_PERIOD)
    ap.add_argument("--start", default="2016-01-04")
    ap.add_argument("--end", default=None)
    ap.add_argument("--cash", type=float, default=1_000_000.0)
    ap.add_argument("--min-period", type=int, default=10)
    ap.add_argument("--max-period", type=int, default=150)
    ap.add_argument("--out", default=None)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--no-trades", action="store_true")
    ap.add_argument("--no-check", action="store_true", help="跳过数据质量闸门（调试用）")
    args, _rest = ap.parse_known_args(argv)
    return {
        "signal": cmd_signal,
        "backtest": cmd_backtest,
        "scan": cmd_scan,
        "compare": cmd_compare,
        "capacity": cmd_capacity,
    }[
        args.cmd
    ](args)


__all__ = ["MIN_TURNOVER", "UNIVERSE", "main"]


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
