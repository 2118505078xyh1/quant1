"""量化「全卖全买」的代价：保留+替换到底能省多少钱。

为什么先量化再改
----------------
有分析建议把 walk-forward 从「全卖全买」改成 qlib 式 TopkDropout
（保留仍在榜的、只替换掉榜的），并称之为「净收益改善最大的一项」。

这个说法**可能对，但必须先量出来**：

1. 全卖全买只影响**成本**，不影响选股结果 —— 毛收益完全一样；
2. 能省多少 = 每期成分重合率 × 成本率。重合率高才省得多；
3. 如果策略每期就换掉全部成分（低频因子的 6 个月调仓），
   改成保留+替换**一点都省不到**。

所以本脚本只测一件事：**相邻调仓期的成分重合率**。
它直接决定这项改造值不值得做。

用法::

    python scripts/rebalance_overlap.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quant1.core.types import CostProfile
from quant1.factors import dashboard as fd

START = "2021-01-01"
END = "2025-12-31"
MAX_CODES = 300
N_HOLD = 5

#: 万一免五：买 0.0001 + 卖 0.0006（含印花 0.05%）。
COST = CostProfile(name="万一免五", buy=0.0001, sell=0.0006, min_commission=0.0)


def overlap_rate(holdings_seq: list[set]) -> list[float]:
    """相邻两期的成分重合率。

    Args:
        holdings_seq: 每期持仓代码集合。

    Returns:
        list[float]: 每对相邻期的重合率（0~1）。
    """
    out = []
    for prev, cur in zip(holdings_seq, holdings_seq[1:], strict=False):
        if not prev or not cur:
            continue
        out.append(len(prev & cur) / len(cur))
    return out


def main() -> int:
    """跑对比。

    Returns:
        int: 退出码。
    """
    print("=" * 90)
    print("「全卖全买」的代价量化")
    print("=" * 90)

    specs = list(fd.default_factor_specs())
    raw = fd.load_cross_section(START, END, specs, max_codes=MAX_CODES)
    data = fd.build_factor_dataframe(raw, specs, inplace=True)
    data["date"] = pd.to_datetime(data["date"])
    dates = sorted(data["date"].unique())
    print(f"面板 {len(data):,} 行 / {data['code'].nunique()} 只 / {len(dates)} 天")
    print()

    #: 候选打分因子：覆盖了低换手（基本面）到高换手（量价）的谱系。
    factor_names = ["ROE_TTM", "PB", "value", "MV60", "ma20", "boll_down20"]
    factor_names = [f for f in factor_names if f in data.columns]

    print("-" * 90)
    print(f"相邻调仓期成分重合率（持仓 {N_HOLD} 只，取分数最高）")
    print("-" * 90)
    print(f"{'因子':<14}{'调仓':<8}{'期数':>5}{'重合率':>9}{'全卖全买年成本':>16}{'保留替换年成本':>16}{'差额':>10}")

    rows = []
    for freq, freq_label in ((1, "每月"), (6, "6 个月")):
        for key in factor_names:
            wide = data.pivot(index="date", columns="code", values=key).sort_index()
            wide = wide.dropna(axis=1, how="all")
            # 按 freq 个月取每段最后一个交易日
            idx = pd.DatetimeIndex(wide.index)
            period_key = idx.year * 12 + idx.month
            groups = (period_key - period_key.min()) // freq
            picks: list[set] = []
            for _, block in wide.groupby(groups):
                last = block.iloc[-1].dropna()
                if len(last) < N_HOLD:
                    continue
                picks.append(set(last.nlargest(N_HOLD).index))
            if len(picks) < 3:
                continue
            overlaps = overlap_rate(picks)
            mean_overlap = float(np.mean(overlaps)) if overlaps else float("nan")
            # 全卖全买：每期把全部 N_HOLD 只换一遍 → 换手 100%
            # 保留+替换：只换掉 (1 - 重合率) 的部分 → 换手 (1 - 重合率)
            periods_per_year = 12.0 / freq
            cost_full = N_HOLD * (COST.buy + COST.sell) * periods_per_year
            # 每只标的的平均金额占比 = 1/N_HOLD，所以按组合算成本是
            # 「换手比例 × 双边费率」，与 N_HOLD 无关
            cost_dropout = (1.0 - mean_overlap) * (COST.buy + COST.sell) * periods_per_year
            rows.append(
                {
                    "factor": key,
                    "freq": freq_label,
                    "n": len(picks),
                    "overlap": mean_overlap,
                    "cost_full": (COST.buy + COST.sell) * periods_per_year,
                    "cost_dropout": cost_dropout,
                    "saving": (COST.buy + COST.sell) * periods_per_year - cost_dropout,
                }
            )
            print(
                f"{key:<14}{freq_label:<8}{len(picks):>5}{mean_overlap:>8.0%}"
                f"{(COST.buy + COST.sell) * periods_per_year:>15.2%}{cost_dropout:>16.2%}"
                f"{(COST.buy + COST.sell) * periods_per_year - cost_dropout:>10.2%}"
            )
        del cost_full

    print()
    print("-" * 90)
    print("判读")
    print("-" * 90)
    table = pd.DataFrame(rows)
    if table.empty:
        print("  （无有效数据）")
        return 1
    low = table[table["overlap"] >= 0.5]
    high = table[table["overlap"] < 0.2]
    if not low.empty:
        print(f"  重合率 ≥ 50% 的组合（{len(low)} 个）：改保留+替换每年省 {low['saving'].median():.2%}（中位）")
    if not high.empty:
        print(f"  重合率 < 20% 的组合（{len(high)} 个）：改保留+替换每年省 {high['saving'].median():.2%}（中位）")
    print()
    print(
        f"  最大可省：{table['saving'].max():.2%}/年（{table.loc[table['saving'].idxmax(), 'factor']} / {table.loc[table['saving'].idxmax(), 'freq']}）"
    )
    print(f"  最小可省：{table['saving'].min():.2%}/年")
    print()
    print("  结论：**这项改造的收益完全取决于成分重合率**。")
    print("  重合率高的因子（基本面类）值得做；重合率低的（量价类）")
    print("  本来每期就全换，改不改没区别 —— 真正该做的是别用这类因子。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
