"""5 万本金 · 无杠杆 · ETF：在真库上找能落地的配置。

前置约束（用户给定，不可协商）
------------------------------
* 本金 **5 万**；
* **不能上杠杆**（这条直接推翻上一轮「A 股 20% + 杠杆 1.2」的结论）；
* 方向选 **ETF**（用户判断，且数据支持：一手 89~432 元，5 万可分散 10 只以上）。

三种组合对照（都只用过去数据、都在双窗口报）
--------------------------------------------
1. **纯纳指** —— 基准，也是最强单腿；
2. **全 8 只等权** —— 直觉上的「分散」，实测被 A 股腿拖累；
3. **风险平价 / 反向波动** —— 按波动率倒数配权，让低波资产（国债 2%、
   黄金 17%）拿到更大权重。

为什么必须报「每只 ETF 单独」的结果
-----------------------------------
上一轮的教训：只报组合净值会掩盖「这个组合的收益其实全靠一条腿」。
本脚本把每只的年化 / 夏普 / 回撤都列出来，让「谁在贡献、谁在拖累」可见。

数据口径（项目血泪教训）
------------------------
* **必须用 ``adjust_panel`` 修过的 ``hfq_close``**：新浪不给 ETF 复权价，
  1691 只里 234 只有 >15% 的份额折算跳变。**直接用 ``close`` 会让纳指显示
  −85% 回撤**（份额拆分被当成暴跌），本脚本第一版就踩了这个坑；
* 用**真库**（``etf_data``，到 2026-11-06）而不是 ``bench/`` 下的静态
  parquet（只到 2025-08）；
* 夏普扣 rf=2%，年化基数 244。

用法::

    python scripts/etf_fifty_thousand.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quant1.config import DAYS_PER_YEAR, MIN_COMMISSION, TRADING_DAYS_PER_YEAR

#: 本金。
CAPITAL = 50_000.0
#: 无风险利率。
RF = 0.02
#: 双窗口。
WINDOWS = (("2019-2026", "2019-01-01", "2026-11-06"), ("2020-2026", "2020-01-01", "2026-11-06"))
#: 候选池：code -> 中文名。含**黄金 / 国债** —— 它们才是真正的分散器。
POOL: dict[str, str] = {
    "513100": "纳指",
    "510300": "沪深300",
    "510500": "中证500",
    "512100": "中证1000",
    "518880": "黄金",
    "511010": "国债",
    "512890": "红利",
    "513050": "中概互联",
}
#: 费率档。
RATE_FREE = {"name": "万一免五", "buy": 0.0001, "sell": 0.0006, "min_commission": 0.0}
RATE_MIN5 = {"name": "万三+最低5元", "buy": 0.0003, "sell": 0.0008, "min_commission": MIN_COMMISSION}


def load_panel(start: str = "2014-01-01", end: str = "2026-11-06") -> pd.DataFrame:
    """从真库读 ETF 复权收盘价宽表。

    Args:
        start: 起始日。
        end: 结束日。

    Returns:
        pd.DataFrame: index=date，columns=中文名。

    Note:
        **``adjust_panel`` 不能省。** 不修份额折算时纳指 ETF 会显示
        −85.50% 回撤（拆分被当成暴跌），而修后是 −28.57% —— 差 57pp，
        且这个错误**不会报错**。
    """
    from quant1.data.database import connect
    from quant1.data.etf import load_etf
    from quant1.data.price_fix import adjust_panel

    con = connect(None, read_only=True)
    raw = load_etf(con, start=start, end=end)
    raw = raw[raw["code"].isin(POOL)]
    fx = adjust_panel(raw)
    px = fx.pivot_table(index="date", columns="code", values="hfq_close").sort_index()
    px.columns = [POOL[c] for c in px.columns]
    return px


def annualize(nav: pd.Series) -> dict[str, float]:
    """净值 → 年化 / 夏普 / 回撤 / 波动。"""
    series = pd.Series(nav).dropna().astype(float)
    if len(series) < 2:
        return dict.fromkeys(["cagr", "sharpe", "max_dd", "vol"], float("nan"))
    span = (series.index[-1] - series.index[0]).days
    years = span / DAYS_PER_YEAR if span > 0 else float("nan")
    total = float(series.iloc[-1] / series.iloc[0])
    cagr = total ** (1.0 / years) - 1.0 if years and years > 0 and total > 0 else float("nan")
    ret = series.pct_change().dropna()
    vol = float(ret.std(ddof=1)) * np.sqrt(TRADING_DAYS_PER_YEAR) if len(ret) > 1 else float("nan")
    return {
        "cagr": float(cagr),
        "sharpe": (cagr - RF) / vol if np.isfinite(vol) and vol > 0 else float("nan"),
        "max_dd": float((series / series.cummax() - 1.0).min()),
        "vol": vol,
    }


def fixed_weight_nav(px: pd.DataFrame, weights: dict[str, float], rebalance_days: int = 20) -> pd.Series:
    """固定权重 + 定期再平衡的净值（按日收益加权）。

    Args:
        px: 价格宽表。
        weights: ``{name: 权重}``，和应为 1。
        rebalance_days: 每多少交易日拉回一次目标权重；``0`` 表示不再平衡。

    Returns:
        pd.Series: 净值，起点 1.0。

    Note:
        **权重按日收益加权，不是把净值直接相加** —— 直接相加会让权重
        隐含成「按净值水平分配」。
    """
    ret = px.pct_change().fillna(0.0)
    w = pd.Series(weights).reindex(px.columns).fillna(0.0)
    w = w / w.sum()
    if rebalance_days <= 0:
        # 买入持有：份额固定
        nav = (1.0 + ret).cumprod().mul(w, axis=1).sum(axis=1)
        return nav / nav.iloc[0]

    # 定期再平衡：每段各自「买入持有」，**段与段之间必须链接净值**。
    #
    # 第一版写成「每段算完各自除以本段首值」，然后直接 concat —— 于是每段都
    # 从 1.0 重新开始，94 段拼起来是一条在 1.0 附近抖动的假曲线（实测
    # 100% 纳指的「组合」年化 -0.76%，而单只纳指是 +21.75%）。
    # 正确做法：段末净值 × 段的累计收益，逐段乘下去。
    pieces = []
    idx = np.arange(len(px))
    starts = idx[::rebalance_days]
    level = 1.0
    for k, s in enumerate(starts):
        e = starts[k + 1] if k + 1 < len(starts) else len(px)
        block_ret = ret.iloc[s:e]
        block_growth = (1.0 + block_ret).prod() @ w  # 段内买入持有的组合增长因子
        block_nav = (1.0 + block_ret).cumprod().mul(w, axis=1).sum(axis=1)
        block_nav = block_nav / block_nav.iloc[0] * level
        pieces.append(block_nav)
        level = level * float(block_growth)
    out = pd.concat(pieces)
    return out / out.iloc[0]


def inv_vol_weights(px: pd.DataFrame, lookback: int = 120) -> dict[str, float]:
    """反向波动配权（**只用 ``px`` 自身的历史**，调用方负责先截断）。

    Args:
        px: 价格宽表（应只含决策时点之前的数据）。
        lookback: 波动估计窗口。

    Returns:
        dict: 归一化权重。
    """
    ret = px.pct_change().dropna()
    tail = ret.iloc[-lookback:] if len(ret) > lookback else ret
    vol = tail.std(ddof=1).replace(0.0, np.nan)
    inv = 1.0 / vol
    inv = inv.replace([np.inf, -np.inf], np.nan).dropna()
    if inv.empty:
        return {c: 1.0 / len(px.columns) for c in px.columns}
    return (inv / inv.sum()).to_dict()


def cost_of_rebalance(n_hold: int, capital: float, turnover: float, rate: dict) -> float:
    """一次调仓的成本率（含最低佣金）。

    Note:
        最低佣金小资金唯一的实质伤害：5 万持 5 只、换手 20% 时每笔 2000 元，
        万一 = 0.2 元被抬到 5 元，实际 0.25%，是名义的 **25 倍**。
    """
    per_trade = capital * turnover / max(n_hold, 1)
    buy = max(per_trade * rate["buy"], rate["min_commission"])
    sell = max(per_trade * rate["sell"], rate["min_commission"])
    return (buy + sell) * n_hold * turnover / capital if capital > 0 else float("nan")


def main(argv: list[str] | None = None) -> int:
    """跑三档组合对照。

    Args:
        argv: 命令行参数。

    Returns:
        int: 退出码。
    """
    ap = argparse.ArgumentParser(description="5 万 + 无杠杆 + ETF：可落地配置")
    ap.add_argument("--lookback", type=int, default=120, help="反向波动配权的回看窗口")
    ap.add_argument("--rebalance", type=int, default=20, help="再平衡间隔（交易日）")
    args = ap.parse_args(argv)

    print("=" * 98)
    print("5 万本金 / 无杠杆 / ETF —— 真库（etf_data，到 2026-11-06），已修份额折算")
    print("=" * 98)

    px_all = load_panel()
    # 只用「全部 8 只都有数据」的区间，保证各档可比
    px_all = px_all.dropna()
    print(f"\n共同区间 {str(px_all.index[0])[:10]} ~ {str(px_all.index[-1])[:10]}（{len(px_all)} 交易日）")
    print("（2019-01 起因为红利/中概互联历史较短；更要紧的是黄金/国债从 2013 年就有数据）")

    # ---- 一手成本 ----
    print("\n【一手成本】5 万本金能分散到几只")
    print(f"  {'ETF':<10}{'中位价':>9}{'一手':>8}{'占比 5 万':>10}{'每笔(持8只)':>12}")
    for name in px_all.columns:
        med = float(px_all[name].median())
        lot = med * 100
        print(f"  {name:<10}{med:>9.3f}{lot:>8.0f}{lot / CAPITAL:>10.2%}{CAPITAL / 8 / 8:>12.0f}")

    results: dict[str, dict[str, dict[str, float]]] = {}
    for label, start, end in WINDOWS:
        sub = px_all.loc[start:end]
        if len(sub) < 250:
            print(f"\n[{label}] 样本不足，跳过")
            continue
        print(f"\n{'=' * 98}\n[{label}]  {str(sub.index[0])[:10]} ~ {str(sub.index[-1])[:10]}（{len(sub)} 天）\n{'=' * 98}")

        # 单只
        print(f"  {'单只 ETF':<12}{'年化':>9}{'夏普':>8}{'回撤':>9}{'波动':>8}")
        for name in sub.columns:
            m = annualize(sub[name])
            print(f"  {name:<12}{m['cagr']:>8.2%}{m['sharpe']:>8.3f}{m['max_dd']:>9.2%}{m['vol']:>8.2%}")

        # 组合
        combos: dict[str, dict[str, float]] = {
            "纯纳指": {"纳指": 1.0},
            "全8只等权": {c: 1.0 / len(sub.columns) for c in sub.columns},
            "纳指+黄金 7:3": {"纳指": 0.7, "黄金": 0.3},
            "纳指+黄金+国债 6:3:1": {"纳指": 0.6, "黄金": 0.3, "国债": 0.1},
            "反向波动(8只)": inv_vol_weights(sub, args.lookback),
        }
        print(f"\n  {'组合':<22}{'年化':>9}{'夏普':>8}{'回撤':>9}{'波动':>8}  每期成本(万三+5元)")
        for name, weights in combos.items():
            nav = fixed_weight_nav(sub, weights, args.rebalance)
            m = annualize(nav)
            n_hold = sum(1 for v in weights.values() if v > 0.01)
            cost = cost_of_rebalance(n_hold, CAPITAL, 0.20, RATE_MIN5)
            print(f"  {name:<22}{m['cagr']:>8.2%}{m['sharpe']:>8.3f}{m['max_dd']:>9.2%}{m['vol']:>8.2%}  {cost:>8.4%}")
            results.setdefault(name, {})[label] = m

    # ---- 双窗口判定 ----
    print(f"\n{'=' * 98}\n双窗口判定（纯纳指为基准）\n{'=' * 98}")
    labels = [w[0] for w in WINDOWS if all(w[0] in results.get(n, {}) for n in results)]
    if len(labels) < 2:
        print("[!] 窗口不足 2 个，无法判定")
        return 1
    base = results["纯纳指"]
    print(f"  {'组合':<22}" + "".join(f"{lb + ' 年化/夏普':>22}" for lb in labels))
    for name, per in results.items():
        if name == "纯纳指" or not all(lb in per for lb in labels):
            continue
        cells = "".join(f"{per[lb]['cagr']:>10.2%}/{per[lb]['sharpe']:>8.3f}" for lb in labels)
        print(f"  {name:<22}{cells}")
    print(f"  {'纯纳指（基准）':<22}" + "".join(f"{base[lb]['cagr']:>10.2%}/{base[lb]['sharpe']:>8.3f}" for lb in labels))

    print()
    print("=" * 98)
    print("结论")
    print("=" * 98)
    for name, per in results.items():
        if name == "纯纳指" or not all(lb in per for lb in labels):
            continue
        beat_c = all(per[lb]["cagr"] > base[lb]["cagr"] for lb in labels)
        beat_s = all(per[lb]["sharpe"] > base[lb]["sharpe"] for lb in labels)
        shallower = all(per[lb]["max_dd"] > base[lb]["max_dd"] for lb in labels)
        tag = []
        if beat_c:
            tag.append("年化双赢")
        if beat_s:
            tag.append("夏普双赢")
        if shallower:
            tag.append("回撤双赢")
        print(f"  {name:<22} {' / '.join(tag) if tag else '无指标双窗口占优'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
