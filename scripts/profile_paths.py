"""对当前项目做性能剖面，找出真实瓶颈（不猜）。

覆盖三条主路径：
1. 因子计算（37 个算子全上）
2. 因子 IC 表（含可交易性）
3. walk-forward 回测
"""

from __future__ import annotations

import cProfile
import io
import pstats
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def profile(label: str, fn, *args, **kwargs):
    """跑一次并打印耗时 + top 热点。"""
    t0 = time.perf_counter()
    out = fn(*args, **kwargs)
    elapsed = time.perf_counter() - t0
    print(f"\n{label}: {elapsed:.2f}s")
    return out, elapsed


def main() -> int:
    """跑三条路径的剖面。"""
    import pandas as pd

    from quant1.factors import dashboard as fd

    pd.set_option("display.width", 140)

    print("=" * 88)
    print("性能剖面")
    print("=" * 88)

    specs = list(fd.default_factor_specs())

    # ---- 1. 载入 ----
    raw, t_load = profile("load_cross_section (300 只 / 2 年)", fd.load_cross_section, "2023-01-01", "2024-12-31", specs, max_codes=300)
    print(f"  {len(raw):,} 行 / {raw['code'].nunique()} 只")

    # ---- 2. 因子构造 ----
    pr = cProfile.Profile()
    pr.enable()
    data, t_build = profile("build_factor_dataframe (18 因子)", fd.build_factor_dataframe, raw, specs, inplace=True)
    pr.disable()
    stream = io.StringIO()
    pstats.Stats(pr, stream=stream).sort_stats("cumulative").print_stats(18)
    print("\n  --- build_factor_dataframe 热点 ---")
    for line in stream.getvalue().splitlines()[4:22]:
        print("  " + line)

    # ---- 3. IC 表 ----
    pr2 = cProfile.Profile()
    pr2.enable()
    _, t_ic = profile("factor_ic_table (18 因子 + 可交易性)", fd.factor_ic_table, data, specs, freq=20, with_tradability=True)
    pr2.disable()
    stream2 = io.StringIO()
    pstats.Stats(pr2, stream=stream2).sort_stats("cumulative").print_stats(18)
    print("\n  --- factor_ic_table 热点 ---")
    for line in stream2.getvalue().splitlines()[4:22]:
        print("  " + line)

    print()
    print("=" * 88)
    print(f"合计: 载入 {t_load:.2f}s + 构造 {t_build:.2f}s + IC {t_ic:.2f}s")
    print("=" * 88)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
