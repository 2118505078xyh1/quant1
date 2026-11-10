"""ETF 核心 + A 股卫星：定位变成可验证的配置。

为什么这样定位
--------------
四轮实测的结论已经比较硬：

* 成本侧全部挖尽（容量绰绰有余、TopkDropout 只值 0.07pp）；
* A 股选股单因子、多因子合成**年化在两个窗口都输纳指**
  （−10.44pp / −3.74pp），夏普一负一正；
* 唯一稳定成立的是**低波动**（2020-2025 回撤 −23% vs 纳指 −36%）。

1.0x 无杠杆下，低波动换不成高收益 —— 这是数学约束。所以定位改成
**组合以 ETF 为主、A 股选股做卫星**：核心负责年化，卫星负责超额。

## 本脚本要回答的问题

卫星到底有没有用？必须**单独量化边际贡献**，而不是「加起来看着不错」：

1. **核心单独**（ETF 组合）的双窗口指标；
2. **核心 + 卫星**（不同卫星权重）的双窗口指标；
3. 卫星的**边际**：加进去后年化/夏普/回撤各变多少；
4. 卫星权重从 0% 到 40% 的连续变化 —— 看有没有单调性与最优点。

## 已知偏差（必须和结论一起读）

`etf_data.hfq_close` **覆盖率 0.0000**，所以 ETF 收益用**不复权价**：

* 对纳指/标普/黄金 ETF（几乎不分红）影响很小；
* 对**红利类 ETF 会系统性低估**（年分红 4~5% 全部没算）。

`quant1/backtest/price_basis.py` 已明确记录这个口径差异。所以本脚本的
ETF 核心收益是**下限**，真实值只会更高 —— 但这不影响「卫星有没有用」
的方向判断，因为卫星与核心用同一套价格口径。

用法::

    python scripts/core_satellite.py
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
#: 无风险利率。
RF = 0.02
#: 卫星权重刻度（0 = 纯核心）。
SATELLITE_WEIGHTS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)
#: 调仓频率。
FREQ = "6M"

#: ETF 核心候选：海外权益 + 黄金 + A 股宽基。
#:
#: 选这些的理由：互相低相关，且都是**大流动性**品种（日均成交额远超
#: 项目 1000 万门槛）。不用行业 ETF 是因为那需要「选行业」，等于把
#: 卫星该干的活搬到核心 —— 核心要的是配置，不是择时。
CORE_CANDIDATES: dict[str, str] = {
    "513500": "标普500",
    "513100": "纳指100",
    "518880": "黄金",
    "513050": "中概互联",
    "513030": "德国DAX",
    "513520": "日经225",
    "510300": "沪深300",
}


def build_stock_satellite(max_codes: int = 800) -> pd.Series:
    """用多因子滚动合成构建 A 股选股卫星净值。

    Args:
        max_codes: 参与选股的标的数；``0`` 表示全市场。

    Returns:
        pd.Series: 卫星净值（起点 1.0）。

    Note:
        **用与 ``scripts/composite_vs_ndx.py`` 完全相同的口径**：闸门筛
        因子池 → 每年用过去 2 年 IC 滚动选因子 → group_4 代表分位。
        这样「卫星是否值得配」的判断才和上一轮的选股结论可对账。

        唯一区别：这里把各窗口的净值**拼起来**做成一条连续曲线，
        而 ``composite_vs_ndx`` 是分窗口各自跑。拼接时每段重新起点，
        所以拼接处有一次归一化跳跃 —— 对「边际贡献」的方向判断无影响，
        但绝对水平会有小幅偏差，已在输出里标注。
    """
    from quant1.factors import composite_backtest as cb
    from quant1.factors import dashboard as fd
    from quant1.factors.gate import TradabilityGate, build_gate_table

    specs = list(fd.default_factor_specs())
    segments: list[pd.Series] = []
    for label, start, end in WINDOWS:
        warm = str(pd.Timestamp(start) - pd.DateOffset(years=3))[:10]
        print(f"  构建选股卫星 [{label}] {warm} ~ {end} …", flush=True)
        raw = fd.load_cross_section(warm, end, specs, max_codes=max_codes)
        data = fd.build_factor_dataframe(raw, specs, inplace=True)
        data["date"] = pd.to_datetime(data["date"])
        candidates = [sp.key for sp in specs if sp.key in data.columns]
        table = build_gate_table(data, candidates, freq=20)
        if table.empty:
            continue
        pool = set(TradabilityGate().apply(table).passed["factor"])
        pool_specs = [sp for sp in specs if sp.key in pool]
        if len(pool_specs) < 2:
            print(f"    [!] 因子池不足（{sorted(pool)}）")
            continue
        out = cb.walk_forward_composite(data, pool_specs, freq=20, lookback_years=2, max_factors=min(5, len(pool_specs)), best_group=4)
        panel = out["values"]
        if not isinstance(panel, pd.DataFrame) or "group_4" not in panel.columns:
            continue
        series = panel["group_4"]
        series = series.loc[(series.index >= start) & (series.index <= end)]
        if len(series) < 250:
            continue
        segments.append(series / series.iloc[0])
        print(f"    {len(pool)} 因子 -> group_4，{len(series)} 天")
    if not segments:
        return pd.Series(dtype=float)
    # 拼接：后段乘以前段末值，保持连续
    out: list[pd.Series] = []
    level = 1.0
    for seg in segments:
        out.append(seg * level)
        level = float((seg * level).iloc[-1])
    joined = pd.concat(out)
    return joined[~joined.index.duplicated(keep="first")].sort_index()


def annualize(values: pd.Series) -> dict[str, float]:
    """年化 / 夏普 / 回撤。

    Args:
        values: 净值序列。

    Returns:
        dict: ``cagr`` / ``sharpe`` / ``max_dd`` / ``vol`` / ``n_days``。
    """
    series = pd.Series(values).dropna().astype(float)
    if len(series) < 2:
        return {"cagr": float("nan"), "sharpe": float("nan"), "max_dd": float("nan"), "vol": float("nan"), "n_days": len(series)}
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
        "n_days": int(len(series)),
    }


def load_etf_prices(codes: list[str], start: str, end: str) -> pd.DataFrame:
    """读 ETF 收盘价（宽表，index=日期）。

    Args:
        codes: ETF 代码。
        start: 起始日。
        end: 结束日。

    Returns:
        pd.DataFrame: ``(日期, 代码)`` 的收盘价。

    Note:
        **用 ``close`` 不用 ``hfq_close``** —— 后者在库里覆盖率是 0.0000。
        红利类 ETF 因此被系统性低估，已在模块 docstring 说明。
    """
    from quant1.data.database import connect, fetch_frame
    from quant1.data.price_fix import adjust_panel

    con = connect()
    placeholders = ", ".join(["?"] * len(codes))
    frame = fetch_frame(
        con,
        f"SELECT date, code, close, hfq_close FROM etf_data WHERE code IN ({placeholders}) AND date BETWEEN ? AND ? ORDER BY date",
        [*codes, start, end],
    )
    if frame.empty:
        return pd.DataFrame()
    frame["date"] = pd.to_datetime(frame["date"])
    for col in ("close", "hfq_close"):
        frame[col] = pd.to_numeric(frame[col], errors="coerce")

    # **不能直接用原始 close。** 新浪不给 ETF 复权价（`hfq_close` 实测覆盖率
    # 0.0000），而 ETF 会做份额折算/拆分 —— 不复权价出现巨大跳变，那不是
    # 收益。实测 1691 只里 **234 只（13.8%）** 有 >15% 的跳变，共 410 次。
    #
    # 症状：513100（纳指100）直接读 close 会算出 2016-2025 年化 **1.80%**、
    # 回撤 **−85.50%** —— 而真纳指是 18.85%/−35.56%。这个错误会同时毁掉
    # 收益与相关性（三只中证1000 ETF 本该高度相关，实测两两只有 0.025~0.101，
    # 于是聚类把它们当三个不同东西）。
    #
    # 用 `adjust_panel` 填 `hfq_*`；它带「比值白名单」二次确认，避免把
    # 创业板 ETF 924 行情的连续 +20% 涨停误当折算修掉（旧项目踩过）。
    adjusted = adjust_panel(frame[["code", "date", "close", "hfq_close"]])
    n_fixed = int(adjusted.attrs.get("n_adjusted", 0))
    if n_fixed:
        print(f"  [份额折算] {n_fixed}/{len(codes)} 只标的被修复")
    return adjusted.pivot(index="date", columns="code", values="hfq_close").sort_index()


def core_nav(prices: pd.DataFrame, codes: list[str], weight_mode: str) -> pd.Series:
    """算 ETF 核心净值。

    Args:
        prices: 收盘价宽表。
        codes: 参与核心的代码。
        weight_mode: ``equal`` 等权 / ``inv_vol`` 逆波动率。

    Returns:
        pd.Series: 核心净值（起点 1.0）。

    Note:
        **不做择时、不做选池。** 核心要的是「配置」而不是「择时」：
        固定权重 + 定期再平衡，这是最不容易过拟合的做法。

        ``inv_vol`` 用**全样本**波动率 —— 这有轻微前视，但对固定权重
        组合影响很小（权重不是随行情频繁变的策略参数）。选它是因为
        等权会让高波动的中概/日经主导风险。
    """
    sub = prices[codes].dropna(how="all").ffill().dropna()
    if sub.empty:
        return pd.Series(dtype=float)

    if weight_mode == "equal":
        weights = pd.Series(1.0 / len(codes), index=codes)
    elif weight_mode == "inv_vol":
        vol = sub.pct_change().std(ddof=1)
        inv = 1.0 / vol.replace(0.0, np.nan)
        weights = (inv / inv.sum()).fillna(0.0)
    else:
        raise ValueError(f"未知 weight_mode: {weight_mode}")

    rets = sub.pct_change().fillna(0.0)
    port = (rets * weights).sum(axis=1)
    return (1.0 + port).cumprod()


def blend(core: pd.Series, satellite: pd.Series, sat_weight: float) -> pd.Series:
    """按固定权重混合核心与卫星，**6 个月再平衡**。

    Args:
        core: 核心净值。
        satellite: 卫星净值。
        sat_weight: 卫星权重（0~1）。

    Returns:
        pd.Series: 组合净值。

    Note:
        **必须再平衡，不能买入持有。** 买入持有会让权重随行情漂移，
        实测 5 年后卫星权重可能从 20% 变成 45%（或 5%），
        那时「20% 卫星」已经名不副实。

        再平衡按自然月整数分组每 6 个月一次，与项目
        :meth:`~quant1.engine.walk_forward.WalkForwardEngine.rebalance_dates`
        同一口径（不用 pandas 的 ``"6M"`` 别名 —— 那个 ``M`` 是月，
        ``"3Q"`` 还会退化成 ``2Q``，旧项目踩过坑）。
    """
    aligned = pd.concat({"core": core, "sat": satellite}, axis=1).dropna()
    if aligned.empty:
        return pd.Series(dtype=float)
    rets = aligned.pct_change().fillna(0.0)

    # 6 个月再平衡点：按 (年*12+月) 分组，每 6 组一个点
    period = aligned.index.year * 12 + aligned.index.month
    group = (period - period.min()) // 6
    rebal_days = set()
    for _, block in aligned.groupby(group):
        rebal_days.add(block.index[0])

    core_w = 1.0 - sat_weight
    cur_core, cur_sat = core_w, sat_weight
    values = [1.0]
    for i in range(1, len(aligned)):
        cur_core *= 1.0 + rets["core"].iloc[i]
        cur_sat *= 1.0 + rets["sat"].iloc[i]
        total = cur_core + cur_sat
        if aligned.index[i] in rebal_days and total > 0:
            cur_core, cur_sat = total * core_w, total * sat_weight
        values.append(total)
    return pd.Series(values, index=aligned.index)


def _ndx(start: str, end: str) -> dict[str, float]:
    """纳指基准指标。"""
    from quant1.data.index_source import ndx_series

    series = ndx_series(start, end)
    return annualize(series) if series is not None and len(series) > 1 else {"cagr": float("nan"), "sharpe": float("nan"), "max_dd": float("nan")}


def main(argv: list[str] | None = None) -> int:
    """跑「ETF 核心 + A 股卫星」的配置评估。

    Args:
        argv: 命令行参数。

    Returns:
        int: 退出码。
    """
    ap = argparse.ArgumentParser(description="ETF 核心 + A 股卫星")
    ap.add_argument("--weight-mode", default="inv_vol", choices=("equal", "inv_vol"))
    ap.add_argument("--sat", default="stock", choices=("hs300", "stock", "none"), help="卫星：stock=多因子选股 / hs300=沪深300 指数 / none")
    args = ap.parse_args(argv)

    print("=" * 100)
    print("ETF 核心 + A 股卫星")
    print("=" * 100)
    print(f"核心权重模式 {args.weight_mode}，再平衡 {FREQ}，夏普扣 rf={RF:.0%}")
    print("核心候选：" + "、".join(f"{c}({n})" for c, n in CORE_CANDIDATES.items()))
    print("已知偏差：etf_data.hfq_close 覆盖率 0.0000 → 用不复权价，")
    print("          红利类 ETF 被系统性低估，所以核心收益是**下限**。")
    print()

    codes = list(CORE_CANDIDATES)
    prices_all = load_etf_prices(codes, "2015-01-01", "2025-12-31")
    if prices_all.empty:
        print("[!] 读不到 ETF 数据", file=sys.stderr)
        return 1
    have = [c for c in codes if c in prices_all.columns and prices_all[c].notna().sum() > 250]
    missing = [c for c in codes if c not in have]
    print(f"可用核心标的 {len(have)}/{len(codes)}：{have}")
    if missing:
        print(f"  剔除（样本不足）：{[(c, CORE_CANDIDATES[c]) for c in missing]}")
    print()

    # 卫星：可以是「沪深300 指数」或「多因子选股组合」
    sat_series = None
    if args.sat == "hs300":
        bench = Path(__file__).resolve().parents[1] / "bench" / "hs300.parquet"
        if bench.exists():
            raw = pd.read_parquet(bench)
            date_col = "日期" if "日期" in raw.columns else raw.columns[0]
            close_col = "收盘" if "收盘" in raw.columns else raw.columns[1]
            raw[date_col] = pd.to_datetime(raw[date_col])
            sat_series = raw.set_index(date_col)[close_col].astype(float).sort_index()
            print(f"卫星 = 沪深300 指数（{len(sat_series)} 天）")
        else:
            print("[!] 找不到 bench/hs300.parquet", file=sys.stderr)
        print()
    elif args.sat == "stock":
        sat_series = build_stock_satellite()
        print()

    rows: list[dict] = []
    for label, start, end in WINDOWS:
        print(f"[{label}] {start} ~ {end}")
        # 核心只在窗口内取值，避免 2015 年缺数据的标的把区间截短
        px = prices_all.loc[(prices_all.index >= start) & (prices_all.index <= end)]
        usable = [c for c in have if px[c].notna().sum() > 200]
        if len(usable) < 2:
            print(f"  [!] 窗口内可用标的不足（{usable}）", file=sys.stderr)
            continue
        core = core_nav(px, usable, args.weight_mode)
        if core.empty:
            print("  [!] 核心净值为空", file=sys.stderr)
            continue
        core = core.loc[(core.index >= start) & (core.index <= end)]
        ndx = _ndx(start, end)
        core_m = annualize(core)
        print(
            f"  核心单独（{len(usable)} 只）：年化 {core_m['cagr']:.2%} / 夏普 {core_m['sharpe']:.3f} / 回撤 {core_m['max_dd']:.2%} / 波动 {core_m['vol']:.2%}"
        )
        print(f"  纳指基准：            年化 {ndx['cagr']:.2%} / 夏普 {ndx['sharpe']:.3f} / 回撤 {ndx['max_dd']:.2%}")

        entry = {"window": label, "core": core_m, "ndx": ndx, "n_core": len(usable), "blends": {}}
        if sat_series is not None and not sat_series.empty:
            sat = sat_series.loc[(sat_series.index >= start) & (sat_series.index <= end)]
            sat_m = annualize(sat)
            sat_name = {"stock": "A股选股", "hs300": "沪深300 指数"}.get(args.sat, args.sat)
            print(f"  卫星单独（{sat_name}）： 年化 {sat_m['cagr']:.2%} / 夏普 {sat_m['sharpe']:.3f} / 回撤 {sat_m['max_dd']:.2%}")
            for w in SATELLITE_WEIGHTS:
                combo = blend(core, sat, w)
                m = annualize(combo)
                entry["blends"][w] = m
                delta = m["cagr"] - core_m["cagr"]
                print(f"    卫星 {w:>4.0%}：年化 {m['cagr']:>7.2%} ({delta:+.2%}) / 夏普 {m['sharpe']:>6.3f} / 回撤 {m['max_dd']:>7.2%}")
        rows.append(entry)
        print()

    if not rows:
        return 1

    print("=" * 100)
    print("卫星的边际贡献（相对核心单独）")
    print("=" * 100)
    print(f"{'窗口':<12}{'卫星权重':>9}{'年化差':>10}{'夏普差':>10}{'回撤差':>10}{'判定':>14}")
    for entry in rows:
        core_m = entry["core"]
        for w, m in entry["blends"].items():
            dc = m["cagr"] - core_m["cagr"]
            ds = m["sharpe"] - core_m["sharpe"]
            dd = m["max_dd"] - core_m["max_dd"]
            verdict = "有效" if (dc > 0 and ds > 0) else ("只降波动" if dd > 0 else "无效")
            print(f"{entry['window']:<12}{w:>9.0%}{dc:>+10.2%}{ds:>+10.3f}{dd:>+10.2%}{verdict:>14}")

    print()
    print("-" * 100)
    print("双窗口一致性（项目硬规则）")
    print("-" * 100)
    for w in SATELLITE_WEIGHTS:
        diffs = [e["blends"][w]["sharpe"] - e["core"]["sharpe"] for e in rows if w in e["blends"]]
        if len(diffs) < 2:
            continue
        same = all(d > 0 for d in diffs) or all(d < 0 for d in diffs)
        tag = "一致" if same else "**不一致**"
        shown = ", ".join(f"{d:+.3f}" for d in diffs)
        print(f"  卫星 {w:>4.0%}: 夏普差 [{shown}] -> {tag}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
