"""纯多因子 ETF 配置：双窗口验证 + 「是不是只靠黄金」的对照。

## 背景

对照实验（`scripts/multi_factor_cta.py`）显示「纯多因子（低波动）」夏普
0.923 / 回撤 −9.28%，明显好于 CTA 过滤版与 CTA 当因子版。所以本脚本
专门把**纯多因子**当主线做严格验证。

## 必须回答的两个问题

**一、低波动因子是真的有效，还是只是选到了黄金？**

实测 A 的持仓里「全球商品」（黄金为主）占投入部分的 67%。如果低波动
只是「黄金代理」，那这个策略没有可推广性 —— 黄金 2016-2025 年化
15.26% 是**事后才知道**的。

对照办法：**把黄金/商品从候选池剔除，重跑**。若因子仍有效，说明它
捕捉的是「低波动」这个一般性质；若失效，说明只是黄金代理。

**二、约束把仓位逼成现金，代价多大？**

`asset_cap=30%` + `market_cap=40%` + 持 3 只 → 若三只同属一类，
总仓位被压到 30%。实测平均仓位只有 43.8% —— **56% 是现金**，
而现金收益为 0（夏普却按 rf=2% 扣），这是实实在在的拖累。

对照：跑「无约束」版本，看收益/夏普/回撤怎么变。

## 双窗口（项目硬规则）

2016-2025 与 2020-2025 **都要报**，且结论必须同号。只报一个窗口
是过拟合的温床（黄金在 2020 后涨幅远大于 2016 前段）。

用法::

    python scripts/pure_multifactor.py
    python scripts/pure_multifactor.py --no-caps      # 看约束的代价
    python scripts/pure_multifactor.py --exclude-gold # 剔除黄金/商品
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

#: 双窗口验收（项目硬规则）。
WINDOWS = (("2016-2025", "2016-01-01", "2025-12-31"), ("2020-2025", "2020-01-01", "2025-12-31"))
RF = 0.02
REBAL_MONTHS = 1
DEFAULT_LOOKBACK = 120
DEFAULT_TOP_K = 3
#: 约束（用户指定）。
DEFAULT_TYPE_CAP = 0.30
DEFAULT_MARKET_CAP = 0.40
DEFAULT_ASSET_CAP = 0.30
#: 被剔除的「非股票」类型（用于 --exclude-gold 对照）。
NON_EQUITY_TYPES = ("黄金", "商品")

#: 候选池缓存：``{(id(long_frame), excluded_types): {as_of: [codes]}}``。
#:
#: **这个缓存是必须的。** `main` 里每个因子变体各建一个 weight_func，
#: 而**候选池与因子无关** —— 不缓存就对同一批 as_of 重复算 5 次。
#: 实测 119 个时点单次 14.6s，5 个变体 = 73s；缓存后 ≈ 14.6s。
_POOL_CACHE: dict[tuple, dict[str, list[str]]] = {}


def annualize(values: pd.Series) -> dict[str, float]:
    """年化 / 夏普 / 回撤 / 波动。"""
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
    return {
        "cagr": float(cagr),
        "sharpe": float(sharpe),
        "max_dd": float((series / peak - 1.0).min()),
        "vol": vol,
        "years": float(years) if np.isfinite(years) else float("nan"),
    }


def load_all(start: str = "2016-01-01", end: str = "2025-12-31"):
    """读全量 ETF 长表 + 宽表价格 + 成交额。

    Args:
        start / end: 区间。

    Returns:
        tuple: ``(long_frame, prices_wide, turnover_wide)``。

    Note:
        价格走 :func:`quant1.data.etf.load_etf_prices`（含份额折算修复）。
        **不要自己 SELECT close** —— 那会让 513100 显示回撤 −85%。
    """
    from quant1.data.database import connect, fetch_frame
    from quant1.data.etf import load_etf_prices

    con = connect()
    long_frame = fetch_frame(
        con,
        "SELECT code, date, close, value FROM etf_data WHERE date BETWEEN ? AND ? ORDER BY date",
        [start, end],
    )
    long_frame["date"] = pd.to_datetime(long_frame["date"])
    for col in ("close", "value"):
        long_frame[col] = pd.to_numeric(long_frame[col], errors="coerce")

    codes = sorted(long_frame["code"].unique())
    prices = load_etf_prices(con, codes=codes, start=start, end=end).ffill()
    turnover = long_frame.pivot_table(index="date", columns="code", values="value").sort_index()
    return long_frame, prices, turnover


def make_runner(
    long_frame: pd.DataFrame,
    prices: pd.DataFrame,
    turnover: pd.DataFrame,
    *,
    lookback: int,
    top_k: int,
    directions: dict[str, int],
    use_caps: bool,
    excluded_types: tuple[str, ...] = (),
):
    """构造「纯多因子 + 时点严格选池」的权重函数。

    Args:
        long_frame: ETF 长表（供时点选池）。
        prices: 价格宽表。
        turnover: 成交额宽表。
        lookback: 回看窗口。
        top_k: 持有数。
        directions: ``{因子: ±1}``。
        use_caps: 是否施加三重约束。
        excluded_types: 从候选池剔除的资产类型。

    Returns:
        Callable: ``(as_of, history) -> {code: weight}``。
    """
    from scripts.asset_classes import CLASS_ORDER, asset_type, classify_etf, market_of
    from scripts.multi_factor_cta import build_pool_asof, make_weight_func

    # 预先剔除被排除的类型（按代码集合，避免每期重复算）
    all_codes = set(prices.columns)
    if excluded_types:
        drop = {c for c in all_codes if asset_type(c) in excluded_types}
        all_codes -= drop

    def pool_func(as_of) -> list[str]:
        sub = long_frame[long_frame["date"] <= pd.Timestamp(as_of)]
        if sub.empty:
            return []
        got = build_pool_asof(
            sub,
            as_of=str(pd.Timestamp(as_of).date()),
            classify=classify_etf,
            class_order=CLASS_ORDER,
        )
        return [c for c in got if c in all_codes]

    caps = (
        {
            "type_cap": DEFAULT_TYPE_CAP,
            "market_cap": DEFAULT_MARKET_CAP,
            "asset_cap": DEFAULT_ASSET_CAP,
            "type_of": asset_type,
            "market_of": market_of,
        }
        if use_caps
        else {}
    )
    return make_weight_func(
        turnover,
        None,
        lookback,
        top_k,
        0.0,  # threshold 不启用（纯多因子，不做绝对动量过滤）
        1.0,  # class_cap 不启用（改用 type/market cap）
        use_cta=False,
        use_factors=True,
        pool_func=pool_func,
        directions=directions,
        **caps,
    )


def run_window(
    long_frame: pd.DataFrame,
    prices: pd.DataFrame,
    turnover: pd.DataFrame,
    start: str,
    end: str,
    **kwargs,
) -> dict[str, float]:
    """在单个窗口上跑一次并返回指标。

    Args:
        long_frame / prices / turnover: 数据。
        start / end: 窗口。
        **kwargs: 传给 :func:`make_runner`。

    Returns:
        dict: 指标 + ``avg_exposure``。
    """
    from scripts.multi_factor_cta import build_nav

    px = prices.loc[(prices.index >= start) & (prices.index <= end)]
    turn = turnover.loc[(turnover.index >= start) & (turnover.index <= end)]
    rets = px.pct_change()
    func = make_runner(long_frame, px, turn, **kwargs)
    nav, expo = build_nav(rets, func, REBAL_MONTHS)
    out = annualize(nav)
    out["avg_exposure"] = float(expo.mean())
    out["flat_ratio"] = float((expo < 1e-6).mean())
    return out


def main(argv: list[str] | None = None) -> int:
    """跑纯多因子的双窗口验证。

    Args:
        argv: 命令行参数。

    Returns:
        int: 退出码。
    """
    ap = argparse.ArgumentParser(description="纯多因子 ETF 配置（双窗口）")
    ap.add_argument("--lookback", type=int, default=DEFAULT_LOOKBACK)
    ap.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    ap.add_argument("--no-caps", action="store_true", help="不加三重约束（看约束的代价）")
    ap.add_argument("--exclude-gold", action="store_true", help="剔除黄金/商品（看是不是只靠黄金）")
    args = ap.parse_args(argv)

    from scripts.multi_factor_cta import FACTOR_DIRECTIONS

    long_frame, prices, turnover = load_all()
    print("=" * 104)
    print("纯多因子 ETF 配置（双窗口）")
    print("=" * 104)
    print(f"候选池**每期按 as_of 重算**；回看 {args.lookback} 日，持 {args.top_k} 只，月频再平衡")
    if args.no_caps:
        print("约束：**无**（对照）")
    else:
        print(f"约束：单只 ≤{DEFAULT_ASSET_CAP:.0%}，单类型 ≤{DEFAULT_TYPE_CAP:.0%}，单市场 ≤{DEFAULT_MARKET_CAP:.0%}")
    if args.exclude_gold:
        print(f"候选池**剔除**：{NON_EQUITY_TYPES}")
    print()

    excluded = NON_EQUITY_TYPES if args.exclude_gold else ()
    variants = {
        "低波动（vol）": FACTOR_DIRECTIONS,
        "动量（mom）": {"mom": +1},
        "类夏普（sharpe_proxy）": {"sharpe_proxy": +1},
        "低波动+动量": {"vol": -1, "mom": +1},
        "四因子": {"vol": -1, "mom": +1, "sharpe_proxy": +1, "max_dd": -1},
    }

    print("=" * 104)
    print(f"{'因子':<20}{'窗口':<11}{'年化':>9}{'夏普':>8}{'回撤':>9}{'波动':>8}{'平均仓位':>10}{'空仓':>8}")
    table: dict[str, dict[str, dict[str, float]]] = {}
    for name, dirs in variants.items():
        table[name] = {}
        for label, start, end in WINDOWS:
            m = run_window(
                long_frame,
                prices,
                turnover,
                start,
                end,
                lookback=args.lookback,
                top_k=args.top_k,
                directions=dirs,
                use_caps=not args.no_caps,
                excluded_types=excluded,
            )
            table[name][label] = m
            print(
                f"{name:<20}{label:<11}{m['cagr']:>8.2%}{m['sharpe']:>8.3f}{m['max_dd']:>9.2%}"
                f"{m['vol']:>8.2%}{m['avg_exposure']:>10.1%}{m['flat_ratio']:>8.1%}"
            )
        print()

    # 纳指基准
    from quant1.data.index_source import ndx_series

    print("-" * 104)
    for label, start, end in WINDOWS:
        ndx = ndx_series(start, end)
        if ndx is not None and len(ndx) > 1:
            m = annualize(ndx)
            print(f"{'纳指 ^NDX':<20}{label:<11}{m['cagr']:>8.2%}{m['sharpe']:>8.3f}{m['max_dd']:>9.2%}{m['vol']:>8.2%}{'—':>10}{'—':>8}")
    print()

    print("=" * 104)
    print("双窗口一致性（项目硬规则：两个窗口结论必须同号）")
    print("=" * 104)
    for name, windows in table.items():
        s = [windows["2016-2025"]["sharpe"], windows["2020-2025"]["sharpe"]]
        same = all(x > 0 for x in s) or all(x < 0 for x in s)
        best = max(s)
        print(f"  {name:<20} 夏普 {s[0]:>6.3f} / {s[1]:>6.3f}  最好 {best:>6.3f}  {'同号' if same else '**不同号**'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
