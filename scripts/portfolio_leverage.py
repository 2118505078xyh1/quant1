"""组合层的第三个问题：年化缺口能否用**杠杆**补上，且不毁掉夏普与回撤？

上一轮（``scripts/portfolio_ndx.py``）的结论
---------------------------------------------
A 股 alpha 组合与纳指按权重混合后：

| 窗口 | A 股权重 | 组合夏普 | 纳指夏普 | 组合回撤 | 纳指回撤 | 组合年化 | 纳指年化 |
|---|---|---|---|---|---|---|---|
| 2016-2025 | 25% | **0.738** | 0.724 | **-24.6%** | -31.1% | 15.75% | 18.40% |
| 2020-2025 | 25% | **0.731** | 0.630 | **-24.2%** | -31.1% | 16.95% | 18.20% |

**夏普与回撤双窗口都赢，年化都输。** 年化缺口是结构性的：纳指 18.4%
的 beta 换不来，混入 7.6% 的资产必然稀释收益。

那能不能加杠杆？
----------------
能，但必须**诚实地建融资成本**，否则「杠杆提高收益」是个恒真的废话。
本脚本按日扣融资成本：

.. math::

    r_p = L \\cdot r_{blend} - (L-1) \\cdot \\frac{rf}{244}

并且特地检验一件容易被忽略的事：**杠杆会不会把回撤优势吃掉**。
夏普不变时杠杆按比例放大回撤，而纳指的回撤是 -31.1% —— 如果加杠杆后
回撤反而比纳指深，那这个方案只是「用更多风险换更多收益」，不构成优势。

不做的事
--------
**不搜最优 ``(w, L)``。** 搜出来的最优是样本内拟合，写进文档就是自欺。
这里固定几个先验候选（``w`` 取区间中点、``L`` 取整数档），报出全部结果，
让人看到「哪一档在双窗口都成立」，而不是「最漂亮的那一格」。

用法::

    python scripts/portfolio_leverage.py --max-codes 300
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

#: 双窗口验收。
WINDOWS = (("2016-2025", "2016-01-01", "2025-12-31"), ("2020-2025", "2020-01-01", "2025-12-31"))
#: 无风险利率：既用于夏普，也用作融资成本（券商两融约 5~8%，这里取最乐观的 2%）。
RF = 0.02
#: 预置参数（不做网格搜索）。
FREQ = 20
#: 代表分位。
BEST_GROUP = 4
#: 滚动选因子回看年数。
LOOKBACK_YEARS = 2
#: 每年最多选几个因子。
MAX_FACTORS = 5
#: **先验** A 股权重候选：双窗口夏普双赢区间是 10%~35%，取其中点与端点。
WEIGHT_CANDIDATES = (0.10, 0.20, 0.25, 0.35)
#: **先验** 杠杆候选：1.0（不加杠杆）到 1.5（两融上限附近）。
LEVERAGE_CANDIDATES = (1.0, 1.2, 1.3, 1.4, 1.5)
#: 纳指侧标的（人民币计价）。
NDX_ETF = Path("bench/纳指100.parquet")


def annualize(values: pd.Series) -> dict[str, float]:
    """从净值序列算年化 / 夏普 / 最大回撤 / 波动。

    Args:
        values: 净值序列（index 为日期）。

    Returns:
        dict: ``cagr`` / ``sharpe`` / ``max_dd`` / ``vol`` / ``n_days``。

    Raises:
        TypeError: 索引不是日期类型（无法把点数换算成年数）。

    Note:
        **索引非日期时显式报错，不静默退回「按点数当交易日」。** 后者会把
        5 个点的净值序列算成 5 个交易日、年化放大到荒谬量级（旧项目就这样
        算出过夏普 3.98）。调用方必须传真实的日期索引。
    """
    series = pd.Series(values).dropna().astype(float)
    if len(series) < 2:
        return {"cagr": float("nan"), "sharpe": float("nan"), "max_dd": float("nan"), "vol": float("nan"), "n_days": len(series)}
    if not isinstance(series.index, pd.DatetimeIndex):
        raise TypeError(f"净值序列的索引必须是 DatetimeIndex（当前 {type(series.index).__name__}），否则无法把点数换算成年数")
    span_days = (series.index[-1] - series.index[0]).days
    years = span_days / DAYS_PER_YEAR if span_days > 0 else float("nan")
    total = float(series.iloc[-1] / series.iloc[0])
    cagr = total ** (1.0 / years) - 1.0 if years and years > 0 and total > 0 else float("nan")
    returns = series.pct_change().dropna()
    vol = float(returns.std(ddof=1)) * np.sqrt(TRADING_DAYS_PER_YEAR) if len(returns) > 1 else float("nan")
    sharpe = (cagr - RF) / vol if np.isfinite(vol) and vol > 0 else float("nan")
    max_dd = float((series / series.cummax() - 1.0).min())
    return {"cagr": float(cagr), "sharpe": float(sharpe), "max_dd": max_dd, "vol": vol, "n_days": int(len(series))}


def load_ndx_etf(start: str, end: str) -> pd.Series | None:
    """读 513100 场内价格序列。"""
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


def blend_returns(a: pd.Series, b: pd.Series, weight_a: float) -> pd.Series:
    """按日收益加权，返回组合日收益序列（已对齐交易日）。

    Note:
        **不能把净值直接相加** —— 两条净值起点 / 量纲不同时，权重会变成
        「按净值水平分配」，与设定的 ``weight_a`` 无关。

        **对齐后必须裁到「两条腿都有真实报价」的区间。** 一开始用 ``ffill``
        对齐就直接算收益，但 513100 的数据止于 2025-08-01 而窗口写到
        2025-12-31 —— ``ffill`` 会把纳指腿冻结 5 个月变成**零收益资产**，
        等于让组合的 75% 变成现金，结论被静默污染。这里改成只保留
        **两边原始报价都覆盖**的交易日。
    """
    left = a.dropna().astype(float)
    right = b.dropna().astype(float)
    joined = pd.concat([left.rename("a"), right.rename("b")], axis=1).sort_index()
    # 先各自用 ffill 补自己的交易空隙（同一标的停牌/节假日），
    # 再要求「两边都在原始覆盖区间内」，超出覆盖的部分直接丢弃。
    joined = joined.ffill()
    lo = max(left.index.min(), right.index.min())
    hi = min(left.index.max(), right.index.max())
    joined = joined.loc[lo:hi].dropna()
    if len(joined) < 2:
        return pd.Series(dtype=float)
    ret_a = joined["a"].pct_change().fillna(0.0)
    ret_b = joined["b"].pct_change().fillna(0.0)
    return weight_a * ret_a + (1.0 - weight_a) * ret_b


def lever_returns(ret: pd.Series, leverage: float) -> pd.Series:
    """加杠杆并按日扣融资成本。

    Args:
        ret: 组合日收益。
        leverage: 杠杆倍数（1.0 = 不加）。

    Returns:
        pd.Series: 杠杆后日收益。融资成本按 ``(L-1) × RF / 244`` 每日计提。

    Note:
        **融资成本必须扣。** 不扣的话「杠杆放大收益」是恒真的废话 ——
        任何正收益序列乘以 1.5 都会得到更高的年化，那个数字没有意义。
        这里取 ``RF=2%`` 是**最乐观**假设（实际两融 5~8%），所以结论
        在真实成本下只会更差，不会更好。
    """
    daily_cost = (leverage - 1.0) * RF / TRADING_DAYS_PER_YEAR
    return leverage * ret - daily_cost


def to_nav(ret: pd.Series) -> pd.Series:
    """日收益序列转净值（起点 1.0）。"""
    return (1.0 + ret).cumprod()


def main(argv: list[str] | None = None) -> int:
    """跑杠杆实验。

    Args:
        argv: 命令行参数。

    Returns:
        int: 退出码。
    """
    from quant1.factors import composite_backtest as cb
    from quant1.factors import dashboard as fd
    from quant1.factors.gate import TradabilityGate, build_gate_table

    ap = argparse.ArgumentParser(description="A 股 alpha + 纳指 + 杠杆：三指标双窗口")
    ap.add_argument("--max-codes", type=int, default=300)
    args = ap.parse_args(argv)

    specs = list(fd.default_factor_specs())
    print("=" * 100)
    print("组合层：A 股 alpha + 纳指 + 杠杆（融资成本按 rf=2%/年扣），三指标双窗口")
    print("=" * 100)

    rows: list[dict] = []
    baselines: dict[str, dict] = {}
    for label, start, end in WINDOWS:
        print(f"\n[{label}] 构造 A 股策略净值 …", flush=True)
        warm = str(pd.Timestamp(start) - pd.DateOffset(years=LOOKBACK_YEARS + 1))[:10]
        raw = fd.load_cross_section(warm, end, specs, max_codes=args.max_codes)
        data = fd.build_factor_dataframe(raw, specs, inplace=True)
        data["date"] = pd.to_datetime(data["date"])
        del raw

        candidates = [s.key for s in specs if s.key in data.columns]
        pool = TradabilityGate().apply(build_gate_table(data, candidates, freq=FREQ)).passed["factor"].tolist()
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

        base = annualize(ndx)
        baselines[label] = base
        print(f"  纳指 513100: 年化 {base['cagr']:>7.2%} / 夏普 {base['sharpe']:>6.3f} / 回撤 {base['max_dd']:>7.2%} / 波动 {base['vol']:>6.2%}")

        # **基准必须与组合用同一有效区间**。513100 只到 2025-08-01，而窗口写到
        # 2025-12-31：若基准按整段算、组合按交集算，两者的年化不在同一段时间上，
        # 对比就失去意义。这里显式裁到交集并重新算基准。
        eff_lo = max(alpha.dropna().index.min(), ndx.dropna().index.min())
        eff_hi = min(alpha.dropna().index.max(), ndx.dropna().index.max())
        ndx_eff = ndx.dropna().loc[eff_lo:eff_hi]
        base = annualize(ndx_eff)
        print(f"  有效区间 {str(eff_lo)[:10]} ~ {str(eff_hi)[:10]}（{len(ndx_eff)} 个交易日；" f"受 513100 数据止于 2025-08-01 限制）")
        print(f"  纳指基准（同区间）: 年化 {base['cagr']:>7.2%} / 夏普 {base['sharpe']:>6.3f} / 回撤 {base['max_dd']:>7.2%}")
        print()
        print()
        print(f"  {'A 股权重':>8} {'杠杆':>5} {'年化':>8} {'夏普':>7} {'回撤':>8} {'波动':>7}  三指标")
        for w in WEIGHT_CANDIDATES:
            ret = blend_returns(alpha, ndx, float(w))
            if ret.empty:
                continue
            for lev in LEVERAGE_CANDIDATES:
                got = annualize(to_nav(lever_returns(ret, lev)))
                if not np.isfinite(got["cagr"]):
                    continue
                ok_c = got["cagr"] >= base["cagr"]
                ok_s = got["sharpe"] >= base["sharpe"]
                ok_d = got["max_dd"] >= base["max_dd"]
                marks = ("年化✓" if ok_c else "年化✗") + (" 夏普✓" if ok_s else " 夏普✗") + (" 回撤✓" if ok_d else " 回撤✗")
                allthree = "  <<< 三指标全胜" if (ok_c and ok_s and ok_d) else ""
                print(
                    f"  {w:>8.0%} {lev:>5.1f} {got['cagr']:>7.2%} {got['sharpe']:>7.3f} {got['max_dd']:>7.2%} {got['vol']:>6.2%}  {marks}{allthree}"
                )
                rows.append(
                    {
                        "window": label,
                        "weight": float(w),
                        "leverage": float(lev),
                        "cagr": got["cagr"],
                        "sharpe": got["sharpe"],
                        "max_dd": got["max_dd"],
                        "win_cagr": bool(ok_c),
                        "win_sharpe": bool(ok_s),
                        "win_dd": bool(ok_d),
                    }
                )

    if not rows:
        print("[!] 没有产出", file=sys.stderr)
        return 1

    frame = pd.DataFrame(rows)
    print()
    print("=" * 100)
    print("双窗口**三指标全胜**的 (A 股权重, 杠杆) 组合")
    print("=" * 100)
    winners = []
    for (w, lev), sub in frame.groupby(["weight", "leverage"]):
        if len(sub) < len(WINDOWS):
            continue
        if sub["win_cagr"].all() and sub["win_sharpe"].all() and sub["win_dd"].all():
            winners.append((float(w), float(lev), float(sub["cagr"].min()), float(sub["sharpe"].min()), float(sub["max_dd"].min())))
    if winners:
        for w, lev, c, s, d in sorted(winners, key=lambda t: (-t[3], -t[2])):
            print(f"  A 股 {w:>5.0%} + 杠杆 {lev:.1f}: 最差窗口年化 {c:>7.2%} / 夏普 {s:>6.3f} / 回撤 {d:>7.2%}")
    else:
        print("  **不存在**双窗口三指标全胜的组合。")
        print("  双窗口都赢夏普与回撤、只差年化的组合：")
        for (w, lev), sub in frame.groupby(["weight", "leverage"]):
            if len(sub) < len(WINDOWS):
                continue
            if sub["win_sharpe"].all() and sub["win_dd"].all() and not sub["win_cagr"].any():
                print(f"    A 股 {w:>5.0%} + 杠杆 {lev:.1f}: 夏普最低 {sub['sharpe'].min():.3f} / 回撤最深 {sub['max_dd'].min():.2%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
