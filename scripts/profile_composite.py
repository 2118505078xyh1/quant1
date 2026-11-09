"""对「多因子合成 → 分组回测」这条**完整**路径做剖面，找出真实瓶颈。

与 :mod:`scripts.profile_paths` 的分工
-------------------------------------
``profile_paths`` 只剖面「取数 / 造列 / IC 表」三段，覆盖不到分组回测
引擎。而实测缺口最大的一段恰恰在引擎里：``GroupEngine._rebalance_with_signal``
每个调仓日都要 ``self._frame[self._frame["date"] == date]`` 全表扫描一次，
3.36M 行面板 × 125 个调仓日 = 4.2 亿行比较，纯开销。

用法::

    python scripts/profile_composite.py --max-codes 300
"""

from __future__ import annotations

import argparse
import cProfile
import io
import pstats
import sys
import time
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

#: 双窗口里较短的那个（剖面用，不需要跑满 10 年）。
START = "2020-01-01"
END = "2025-12-31"
#: 调仓间隔，与 `scripts/composite_vs_ndx.py` 一致。
FREQ = 20
#: 预热的年数（滚动选因子要回看 2 年）。
WARM_YEARS = 3


def _stage(label: str, fn, *args, **kwargs):
    """跑一段并打印耗时；返回 ``(结果, 秒数)``。"""
    t0 = time.perf_counter()
    out = fn(*args, **kwargs)
    elapsed = time.perf_counter() - t0
    print(f"  {label}: {elapsed:.2f}s", flush=True)
    return out, elapsed


def _print_hot(profile: cProfile.Profile, label: str, top: int = 15) -> None:
    """打印累计耗时最高的若干行。"""
    stream = io.StringIO()
    pstats.Stats(profile, stream=stream).sort_stats("cumulative").print_stats(top)
    print(f"  --- {label} 热点（cumulative） ---")
    for line in stream.getvalue().splitlines()[4 : 4 + top]:
        print("  " + line)


def main(argv: list[str] | None = None) -> int:
    """跑完整路径的剖面。

    Args:
        argv: 命令行参数。

    Returns:
        int: 退出码。
    """
    import pandas as pd

    from quant1.factors import composite_backtest as cb
    from quant1.factors import dashboard as fd

    ap = argparse.ArgumentParser(description="多因子合成路径剖面")
    ap.add_argument("--max-codes", type=int, default=300)
    ap.add_argument("--top", type=int, default=15)
    args = ap.parse_args(argv)

    specs = list(fd.default_factor_specs())
    warm = str(pd.Timestamp(START) - pd.DateOffset(years=WARM_YEARS))[:10]
    print("=" * 88)
    print(f"多因子合成路径剖面：{args.max_codes} 只 / {warm} ~ {END} / freq={FREQ}")
    print("=" * 88)

    raw, t_load = _stage("load_cross_section", fd.load_cross_section, warm, END, specs, max_codes=args.max_codes)
    print(f"  面板 {len(raw):,} 行 / {raw['code'].nunique()} 只 / {raw['date'].nunique()} 天")

    data, t_build = _stage("build_factor_dataframe", fd.build_factor_dataframe, raw, specs, inplace=True)
    del raw

    pr = cProfile.Profile()
    pr.enable()
    out, t_wf = _stage(
        "walk_forward_composite",
        cb.walk_forward_composite,
        data,
        specs,
        freq=FREQ,
        lookback_years=2,
        max_factors=5,
        best_group=4,
    )
    pr.disable()
    _print_hot(pr, "walk_forward_composite", args.top)

    values = out["values"]
    print(f"  净值 {len(values)} 行 / 列 {list(values.columns)}")

    print()
    print("=" * 88)
    print(f"合计 {t_load + t_build + t_wf:.2f}s（取数 {t_load:.2f} + 造列 {t_build:.2f} + 走前 {t_wf:.2f}）")
    print("=" * 88)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
