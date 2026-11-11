"""全因子池的可交易性审查：把「换手」作为第一道闸门。

为什么需要这个
--------------
项目规则里因子筛选有四关（IC / ICIR / 多重检验 / 容量），**缺了换手这一关**。
而实测证明换手才是决定性的：

================  =======  =======  =========  ========
因子                IC      IC_IR    秩自相关    换手
================  =======  =======  =========  ========
``boll_down20``     0.070    0.429     0.176     76.5%
``ROE_TTM``        -0.062   -0.534     0.983      5.0%
================  =======  =======  =========  ========

``boll_down20`` 的 IC_IR 是**全池最高**，但换手 76.5% —— 扣费后归零。
只看 IC/ICIR 会把它选成最优因子。

本脚本用真实数据把 160 个因子全过一遍，输出：
1. 每类的可交易比例（哪一类因子系统性地不可交易）；
2. 「IC 排名 vs 可交易性」的错位程度（有多少因子会被 IC 误选）；
3. 通过「可交易 + IC 显著」双闸门的因子清单。

用法::

    python scripts/tradability_audit.py            # 默认 300 只 / 2 年
    python scripts/tradability_audit.py --max-codes 500 --start 2021-01-01
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quant1.factors import dashboard as fd
from quant1.factors import registry as R
from quant1.factors.gate import TradabilityGate, gate_factors

#: 可交易判据（与 :func:`quant1.factors.ic.tradability_table` 一致）。
MAX_TURNOVER = 0.5
MIN_RANK_AUTOCORR = 0.5
#: IC 显著性门槛（|IC_IR|）。
MIN_ABS_ICIR = 0.15


def build_all_specs() -> list:
    """构造全池的因子规格（default + alpha + zoo）。

    Returns:
        list: ``FactorSpec`` 列表（已去重）。
    """
    specs = list(fd.default_factor_specs())
    seen = {s.key for s in specs}
    for extra in (fd.zoo_factor_specs(), fd.alpha_factor_specs()):
        for spec in extra:
            if spec.key not in seen:
                specs.append(spec)
                seen.add(spec.key)
    return specs


def main(argv: list[str] | None = None) -> int:
    """跑全池审查。

    Args:
        argv: 命令行参数。

    Returns:
        int: 退出码。
    """
    ap = argparse.ArgumentParser(description="全因子池可交易性审查")
    ap.add_argument("--start", default="2023-01-01")
    ap.add_argument("--end", default="2024-12-31")
    ap.add_argument("--max-codes", type=int, default=300)
    ap.add_argument("--freq", type=int, default=20, help="调仓周期（交易日）")
    args = ap.parse_args(argv)

    specs = build_all_specs()
    print("=" * 92)
    print(f"全因子池可交易性审查：{len(specs)} 个因子")
    print("=" * 92)
    print(f"区间 {args.start} ~ {args.end}，{args.max_codes} 只，调仓 {args.freq} 交易日")
    print(f"可交易判据：换手 < {MAX_TURNOVER:.0%} 且 秩自相关 > {MIN_RANK_AUTOCORR:.1f}")
    print()

    print("[1/3] 载入行情 + 构造因子 …", flush=True)
    raw = fd.load_cross_section(args.start, args.end, specs, max_codes=args.max_codes)
    data = fd.build_factor_dataframe(raw, specs, inplace=True)
    print(f"      面板 {len(data):,} 行 / {data['code'].nunique()} 只 / {data['date'].nunique()} 天")

    print("[2/3] 计算 IC …", flush=True)
    table = fd.factor_ic_table(data, specs, freq=args.freq, with_tradability=True)
    if table.empty:
        print("[!] IC 表为空", file=sys.stderr)
        return 1

    print("[3/3] 分类统计 …", flush=True)
    cat = {f.legacy: f.category for f in R.load_registry()}
    table["category"] = table["factor"].map(cat).fillna("未知")
    table["abs_icir"] = table["IC_IR"].abs()

    # ---- 1. 按类别的可交易比例 ----
    print()
    print("-" * 92)
    print("按类别的可交易性")
    print("-" * 92)
    print(f"{'类别':<12}{'因子数':>7}{'可交易':>8}{'比例':>8}{'换手中位':>10}{'秩自相关中位':>13}")
    by_cat = (
        table.groupby("category")
        .agg(
            因子数=("factor", "count"),
            可交易=("可交易", "sum"),
            换手中位=("换手", "median"),
            秩自相关中位=("秩自相关", "median"),
        )
        .sort_values("换手中位")
    )
    for name, row in by_cat.iterrows():
        ratio = row["可交易"] / row["因子数"] if row["因子数"] else 0.0
        print(f"{name:<12}{int(row['因子数']):>7}{int(row['可交易']):>8}{ratio:>7.0%}{row['换手中位']:>10.1%}{row['秩自相关中位']:>13.3f}")

    # ---- 2. IC 排名 vs 可交易性的错位 ----
    print()
    print("-" * 92)
    print("IC 排名 vs 可交易性：有多少因子会被 IC 误选")
    print("-" * 92)
    ranked = table.dropna(subset=["abs_icir"]).sort_values("abs_icir", ascending=False)
    for k in (10, 20, 30):
        top = ranked.head(k)
        bad = int((~top["可交易"]).sum())
        print(f"  按 |IC_IR| 取前 {k:>2}：其中 **{bad}** 个不可交易（{bad/k:.0%}）")
    print()
    print("  前 10 名明细：")
    print(f"  {'因子':<16}{'IC':>8}{'IC_IR':>8}{'秩自相关':>10}{'换手':>8}  可交易")
    for _, r in ranked.head(10).iterrows():
        flag = "OK  " if r["可交易"] else "**不可交易**"
        print(f"  {str(r['factor']):<16}{r['IC']:>8.4f}{r['IC_IR']:>8.3f}{r['秩自相关']:>10.3f}{r['换手']:>8.1%}  {flag}")

    # ---- 3. 双闸门清单 ----
    print()
    print("-" * 92)
    print(f"通过双闸门（可交易 + |IC_IR| ≥ {MIN_ABS_ICIR}）的因子")
    print("-" * 92)
    passed = table[(table["可交易"]) & (table["abs_icir"] >= MIN_ABS_ICIR)].sort_values("abs_icir", ascending=False)
    if passed.empty:
        print("  （无）")
    else:
        print(f"  {'因子':<16}{'类别':<10}{'IC':>8}{'IC_IR':>8}{'换手':>8}{'年化摩擦':>10}")
        for _, r in passed.iterrows():
            print(f"  {str(r['factor']):<16}{str(r['category']):<10}{r['IC']:>8.4f}{r['IC_IR']:>8.3f}{r['换手']:>8.1%}{r['年化摩擦']:>10.2%}")

    # ---- 4. 用正式闸门跑一遍（与上面的内联逻辑互为校验）----
    print()
    print("-" * 92)
    print("正式闸门（quant1.factors.gate）")
    print("-" * 92)
    gate_input = table.rename(columns={"换手": "turnover", "秩自相关": "rank_autocorr"})
    for label, gate in (("默认档", TradabilityGate()), ("严格档", TradabilityGate.strict())):
        result = gate_factors(gate_input, gate)
        print(f"  {label}：{result.n_passed} 通过 / {result.n_rejected} 被拒")
        for reason, count in result.reject_summary().items():
            print(f"    拒因 {reason}: {count}")

    print()
    print("=" * 92)
    print(f"合计：{len(table)} 个因子中 {int(table['可交易'].sum())} 个可交易" f"（{table['可交易'].mean():.0%}），双闸门通过 {len(passed)} 个")
    print("=" * 92)
    print("结论要点：")
    print("* 「IC 高」不等于「能用」。量价类因子换手常年 70%+，扣费后归零。")
    print("* 筛选必须把**换手**当第一道闸门，而不是最后才发现的问题。")
    print("* 基本面类（估值/质量/成长）换手个位数，是真正的可交易 alpha 来源。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
