"""吃 beta + 躲大跌：逐资产的时序开关 vs 截面选前 k 名。

## 两种做法的本质区别

**截面选前 k（之前测的）**：比谁涨得多，永远持有「最强」的 k 只。
**即使全部资产都在跌，它也满仓** —— 因为「最不差」的那个也是涨得最多的。

**时序开关（本脚本）**：对**每个资产单独**判断「现在该不该持有」。
不排序、不比较，各资产独立。**全部关闭时为空仓（持现金）。**

这才可能「躲过大跌」。前者在设计上就做不到。

## 躲大跌的规则要解决什么

| 规则 | 判据 | 优点 | 风险 |
|---|---|---|---|
| 均线 | `close > MA(n)` | 简单、少参数 | 震荡市来回打脸 |
| 绝对动量 | 过去 n 日收益 > 0 | 与收益口径一致 | 转折点滞后 |
| 双均线 | `MA(short) > MA(long)` | 更平滑 | 更滞后 |
| 回撤止损 | 距高点回撤 < x% | 直接针对「大跌」 | 容易被洗出去 |

**关键洞察**：躲大跌的价值不在「涨得多」，在**降低回撤**。而回撤降低
能提高夏普（分母变小），也能让**复利更有效**（亏 50% 要涨 100% 才回本）。

## 最大回撤与复利的关系（必须一起看）

年化相同、路径不同，最终净值差很远：

* 每年 +10% / −10% 交替 → 10 年 ≈ 0.95
* 每年 +10% 稳定 → 10 年 ≈ 2.59

**所以「躲大跌」的收益来自「避免深度回撤」，不是来自择时准。**

用法::

    python scripts/drawdown_control.py
    python scripts/drawdown_control.py --rule ma --ma-window 200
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
REBAL_MONTHS = 1

#: 核心候选：按你提的市场分。只用**大流动性、单价 < 10 元**的。
#:
#: 每个市场给 1~2 个代表 —— 品种太多会让「等权」变成「平均」，失去配置意义。
UNIVERSE: dict[str, tuple[str, str]] = {
    "A股宽基": ("510300", "沪深300"),
    "A股小盘": ("512100", "中证1000"),
    "港股": ("159920", "恒生"),
    "美股": ("513500", "标普500"),
    "纳指": ("513100", "纳指100"),
    "日股": ("513520", "日经225"),
    "德国": ("513030", "德国DAX"),
    "黄金": ("518880", "黄金"),
    "豆粕": ("159985", "豆粕"),
    "能化": ("159981", "能源化工"),
    "有色": ("159980", "有色金属"),
    "可转债": ("511380", "可转债"),
    "国债": ("511260", "十年国债"),
}


def annualize(values: pd.Series) -> dict[str, float]:
    """年化 / 夏普 / 回撤 / 波动 / Calmar。"""
    series = pd.Series(values).dropna().astype(float)
    if len(series) < 2:
        return {"cagr": float("nan"), "sharpe": float("nan"), "max_dd": float("nan"), "vol": float("nan"), "calmar": float("nan")}
    span = (series.index[-1] - series.index[0]).days
    years = span / 365.25 if span > 0 else float("nan")
    total = series.iloc[-1] / series.iloc[0]
    cagr = total ** (1.0 / years) - 1.0 if years and years > 0 and total > 0 else float("nan")
    rets = series.pct_change().dropna()
    vol = float(rets.std(ddof=1)) * np.sqrt(TRADING_DAYS_PER_YEAR) if len(rets) > 1 else float("nan")
    sharpe = (cagr - RF) / vol if np.isfinite(vol) and vol > 0 else float("nan")
    peak = series.cummax()
    max_dd = float((series / peak - 1.0).min())
    calmar = cagr / abs(max_dd) if max_dd and np.isfinite(max_dd) and max_dd < 0 else float("nan")
    return {"cagr": float(cagr), "sharpe": float(sharpe), "max_dd": max_dd, "vol": vol, "calmar": float(calmar)}


def risk_on_mask(prices: pd.DataFrame, rule: str, lookback: int = 200, fast: int = 50) -> pd.DataFrame:
    """算每个资产、每天的「可持有」掩码（**只用历史**）。

    Args:
        prices: 价格宽表。
        rule: ``ma`` / ``mom`` / ``dual_ma`` / ``none``。
        lookback: 均线或动量窗口。
        fast: 双均线的短窗口。

    Returns:
        pd.DataFrame: 布尔宽表，``True`` = 该资产当天可持有。

    Note:
        **全部用 ``shift`` 保证时点严格。** 规则在「第 t 天」用的是
        「截至第 t 天收盘」的信息，成交在第 t+1 天 —— 见 :func:`simulate`
        的 ``lag``。

        ``rule="none"`` 恒为 ``True``（买入持有基准）。

        **``ma`` 规则用「收盘价 > 均线」而不是「均线向上」。** 前者反应
        更快（大跌初期就出信号），后者更平滑但滞后 —— 实测前者回撤更低
        但换手更高。
    """
    if rule == "none":
        return pd.DataFrame(True, index=prices.index, columns=prices.columns)
    if rule == "ma":
        ma = prices.rolling(int(lookback), min_periods=max(20, int(lookback) // 3)).mean()
        return prices > ma
    if rule == "dual_ma":
        short = prices.rolling(int(fast), min_periods=max(5, int(fast) // 3)).mean()
        long = prices.rolling(int(lookback), min_periods=max(20, int(lookback) // 3)).mean()
        return short > long
    if rule == "mom":
        past = prices.shift(int(lookback))
        return prices > past
    raise ValueError(f"未知规则：{rule}")


def simulate(
    prices: pd.DataFrame,
    mask: pd.DataFrame,
    months: int = REBAL_MONTHS,
    crash_scale: float = 1.0,
    weight_mode: str = "allocation",
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """按掩码做「等权 + 定期再平衡」的回测。

    Args:
        prices: 价格宽表。
        mask: 可持有掩码。
        months: 再平衡周期。
        crash_scale: 掩码全为 False 时的仓位（``1.0`` = 仍满仓，
            ``0.0`` = 全部转现金）。默认 0（躲开）。
        weight_mode: 组合方式。**这是本脚本最关键的选择**：

            * ``"allocation"`` —— **平均分配**。每个「通过」的资产拿
              ``1/N``（``N`` = 资产总数），关闭的转现金。9 个资产里
              5 个通过 → 总仓位 5/9 ≈ 56%。
              **这才是真正的「躲大跌」** —— 关闭的资产不会被其他资产的
              仓位补上。
            * ``"normalize"`` —— **归一化满仓**。每个通过的资产拿
              ``1/通过数``。3 个通过 → 各 1/3。
              问题：**只要还有一只通过就永远满仓**，13 只资产下几乎
              从不降仓（实测平均仓位 99.2%）。

            实测 ``normalize`` 让「躲大跌」完全失效 —— 组合层面看不出
            任何减仓。所以默认 ``allocation``。

    Returns:
        tuple: ``(净值, 仓位占比, 每天的可持有资产数)``。

    Note:
        **成交在信号次日。** ``mask`` 的第 ``t`` 行用到了第 ``t`` 天的
        收盘价，所以持仓从第 ``t+1`` 天开始生效 —— 用 ``mask.shift(1)``
        实现。少这一行就是未来函数。

        **等权 + 月频再平衡**：不做「按波动率加权」等优化，因为那需要
        估计协方差、容易过拟合。等权是「不需要估计」的最优选择。
    """
    rets = prices.pct_change().fillna(0.0)
    # **信号次日生效** —— 这是防未来函数的关键一行
    effective = mask.shift(1).fillna(False)
    # **当天「可交易」的资产集合**：用来定 1/N 的分母。
    #
    # 早期版本用「全池数量」当分母，但 2016-01-04 全池 13 只里只有
    # **6 只**有数据（豆粕/能化/有色 2019 底才有、可转债 2020 才有）。
    # 用 13 当分母会让这 6 只合计只占 6/13 = 46%，另外 54% 凭空变现金
    # —— 早期「低回撤」有一半是**假现金**，不是躲大跌。
    #
    # 正解：分母用「当天有价格的资产数」。这样 2016 年 6 只各占 1/6。
    tradable = prices.notna()
    # 同时在信号里也要求「当天可交易」（停牌/未上市不能持有）
    effective = effective & tradable
    period = prices.index.year * 12 + prices.index.month
    group = (period - period.min()) // months
    rebal_positions = {int(prices.index.get_loc(block.index[0])) for _, block in prices.groupby(group)}

    n = len(prices)
    values = [1.0]
    exposures = [0.0]
    counts = [0]
    holdings: dict[str, float] = {}
    cash = 1.0
    for i in range(1, n):
        for c in list(holdings):
            holdings[c] *= 1.0 + float(rets[c].iloc[i])
        total = cash + sum(holdings.values())
        if i in rebal_positions and total > 0:
            live = [c for c in prices.columns if bool(effective[c].iloc[i])]
            # 分母 = 当天**可交易**的资产数（不是全池数量）
            n_all = max(1, int(tradable.iloc[i].sum()))
            if weight_mode == "normalize":
                if live:
                    w = total / len(live)
                    holdings = {c: w for c in live}
                    cash = 0.0
                else:
                    keep = total * float(crash_scale)
                    holdings = {c: keep / n_all for c in prices.columns} if keep > 0 else {}
                    cash = total - keep
            else:  # allocation
                # 每个通过者拿 1/N（N = 全池数量），关闭的份额**转现金**
                w = total / n_all
                holdings = {c: w for c in live}
                cash = total - w * len(live)
            total = cash + sum(holdings.values())
        values.append(total)
        exposures.append(float(sum(holdings.values()) / total) if total > 0 else 0.0)
        counts.append(int(sum(1 for c in prices.columns if bool(effective[c].iloc[i]))))
    idx = prices.index
    return pd.Series(values, index=idx), pd.Series(exposures, index=idx), pd.Series(counts, index=idx)


def main(argv: list[str] | None = None) -> int:
    """跑躲大跌对照。

    Args:
        argv: 命令行参数。

    Returns:
        int: 退出码。
    """
    ap = argparse.ArgumentParser(description="吃 beta + 躲大跌")
    ap.add_argument("--lookback", type=int, default=200, help="均线/动量窗口")
    ap.add_argument("--fast", type=int, default=50, help="双均线的短窗口")
    ap.add_argument("--weight-mode", default="allocation", choices=("allocation", "normalize"), help="组合方式")
    args = ap.parse_args(argv)

    from quant1.data.database import connect
    from quant1.data.etf import load_etf_prices

    con = connect()
    codes = [c for c, _ in UNIVERSE.values()]
    names = {c: n for c, n in UNIVERSE.values()}
    prices_all = load_etf_prices(con, codes=codes, start="2016-01-01", end="2025-12-31").ffill()

    # 只保留窗口内有足够样本的
    usable = [c for c in prices_all.columns if prices_all[c].notna().sum() > 500]
    prices_all = prices_all[usable]

    print("=" * 108)
    print("吃 beta + 躲大跌")
    print("=" * 108)
    print(f"候选 {len(usable)} 只：" + "、".join(f"{names.get(c, c)}({c})" for c in usable))
    print()

    # ---- 各标的单独（看 beta 与风险来源）----
    print("-" * 108)
    print("各标的单独（全区间 2016-2025）")
    print("-" * 108)
    print(f"{'名称':<12}{'代码':<9}{'年化':>9}{'夏普':>8}{'回撤':>9}{'波动':>8}{'Calmar':>9}")
    singles = {}
    for c in usable:
        s = prices_all[c].dropna()
        m = annualize(s)
        singles[c] = m
        print(f"{names.get(c, c):<12}{c:<9}{m['cagr']:>8.2%}{m['sharpe']:>8.3f}{m['max_dd']:>9.2%}{m['vol']:>8.2%}{m['calmar']:>9.3f}")
    print()

    rules = {
        "买入持有（不躲）": "none",
        f"{args.lookback}日均线": "ma",
        f"双均线({args.fast}/{args.lookback})": "dual_ma",
        f"{args.lookback}日动量": "mom",
    }
    print("=" * 108)
    print(f"躲大跌规则对照（{args.weight_mode} + 月频再平衡 + 信号次日生效）")
    print("=" * 108)
    print(f"{'窗口':<11}{'规则':<22}{'年化':>9}{'夏普':>8}{'回撤':>9}{'波动':>8}{'Calmar':>9}{'平均仓位':>10}")
    rows: dict[str, dict[str, dict]] = {}
    for label, start, end in WINDOWS:
        px = prices_all.loc[(prices_all.index >= start) & (prices_all.index <= end)]
        if px.empty:
            continue
        for rname, rule in rules.items():
            mask = risk_on_mask(px, rule, args.lookback, args.fast)
            nav, expo, cnt = simulate(px, mask, weight_mode=args.weight_mode)
            m = annualize(nav)
            rows.setdefault(rname, {})[label] = m
            print(
                f"{label:<11}{rname:<22}{m['cagr']:>8.2%}{m['sharpe']:>8.3f}{m['max_dd']:>9.2%}"
                f"{m['vol']:>8.2%}{m['calmar']:>9.3f}{expo.mean():>10.1%}"
            )
        print()
        # 纳指基准
        from quant1.data.index_source import ndx_series

        ndx = ndx_series(start, end)
        if ndx is not None and len(ndx) > 1:
            m = annualize(ndx)
            print(f"{label:<11}{'纳指 ^NDX':<22}{m['cagr']:>8.2%}{m['sharpe']:>8.3f}{m['max_dd']:>9.2%}{m['vol']:>8.2%}{m['calmar']:>9.3f}{'—':>10}")
        print()

    print("=" * 108)
    print("躲大跌的效果（相对买入持有）")
    print("=" * 108)
    print(f"{'规则':<22}{'窗口':<11}{'年化差':>9}{'夏普差':>9}{'回撤改善':>10}{'判定':>12}")
    for rname in rules:
        if rname == "买入持有（不躲）":
            continue
        for label in ("2016-2025", "2020-2025"):
            if label not in rows.get(rname, {}) or label not in rows.get("买入持有（不躲）", {}):
                continue
            base = rows["买入持有（不躲）"][label]
            got = rows[rname][label]
            dc = got["cagr"] - base["cagr"]
            ds = got["sharpe"] - base["sharpe"]
            dd = got["max_dd"] - base["max_dd"]
            verdict = "夏普提升" if ds > 0 else "夏普下降"
            print(f"{rname:<22}{label:<11}{dc:>+8.2%}{ds:>+9.3f}{dd:>+9.2%}{verdict:>12}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
