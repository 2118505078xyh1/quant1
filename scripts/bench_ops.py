"""101-alpha 算子层的时间分解：哪个算子才是真的慢。

只有先量出来才能决定优化谁。这里逐个算子计时（同一面板），
并给出「被多少个 alpha 用到」的权重。

用法::

    python scripts/bench_ops.py --codes 300 --days 1200
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(argv: list[str] | None = None) -> int:
    """逐算子计时。

    Args:
        argv: 命令行参数。

    Returns:
        int: 退出码。
    """
    import numpy as np
    import pandas as pd

    from quant1.factors import ops
    from quant1.factors.alphas import ALPHA_BODIES

    ap = argparse.ArgumentParser(description="alpha 算子计时")
    ap.add_argument("--codes", type=int, default=300)
    ap.add_argument("--days", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    rng = np.random.default_rng(args.seed)
    dates = pd.bdate_range("2018-01-02", periods=args.days)
    codes = [f"{600000 + i:06d}" for i in range(args.codes)]
    close = pd.DataFrame(100 * np.cumprod(1 + rng.normal(0, 0.02, (args.days, args.codes)), axis=0), index=dates, columns=codes)
    # 2% 停牌，让稀疏路径也被覆盖
    close = close.mask(rng.random(close.shape) < 0.02)
    volume = pd.DataFrame(rng.lognormal(12, 1, (args.days, args.codes)), index=dates, columns=codes)
    vwap = (close + volume / volume.mean()) / 2
    industry = pd.Series({c: str(i % 20) for i, c in enumerate(codes)})

    #: 每个算子在 ALPHA_BODIES 里被引用的次数（决定优先优化谁）。
    usage: dict[str, int] = {}
    for body in ALPHA_BODIES.values():
        for name in (
            "rank",
            "scale",
            "indneutralize",
            "delay",
            "delta",
            "ts_sum",
            "ts_mean",
            "ts_min",
            "ts_max",
            "ts_std",
            "ts_rank",
            "ts_argmax",
            "ts_argmin",
            "ts_product",
            "decay_linear",
            "correlation",
            "covariance",
            "safe_div",
            "signed_power",
            "log",
            "sqrt",
        ):
            if f"{name}(" in body:
                usage[name] = usage.get(name, 0) + 1

    single = {
        "rank": lambda: ops.rank(close),
        "scale": lambda: ops.scale(close),
        "indneutralize": lambda: ops.indneutralize(close, industry),
        "delay": lambda: ops.delay(close, 5),
        "delta": lambda: ops.delta(close, 5),
        "ts_sum": lambda: ops.ts_sum(close, 10),
        "ts_mean": lambda: ops.ts_mean(close, 10),
        "ts_min": lambda: ops.ts_min(close, 10),
        "ts_max": lambda: ops.ts_max(close, 10),
        "ts_std": lambda: ops.ts_std(close, 10),
        "ts_rank": lambda: ops.ts_rank(close, 10),
        "ts_argmax": lambda: ops.ts_argmax(close, 10),
        "ts_argmin": lambda: ops.ts_argmin(close, 10),
        "ts_product": lambda: ops.ts_product(close, 5),
        "decay_linear": lambda: ops.decay_linear(close, 10),
        "correlation": lambda: ops.correlation(close, volume, 10),
        "covariance": lambda: ops.covariance(close, volume, 10),
        "safe_div": lambda: ops.safe_div(close, volume),
        "signed_power": lambda: ops.signed_power(close, 2.0),
        "log": lambda: ops.safe_log(close),
        "sqrt": lambda: ops.safe_sqrt(close),
    }
    del vwap

    print("=" * 72)
    print(f"面板 {args.days} 天 × {args.codes} 只（含 2% 停牌）/ 窗口 10")
    print("=" * 72)
    print(f"{'算子':<16}{'耗时':>10}{'alpha 引用数':>14}")
    rows = []
    for name, fn in single.items():
        fn()  # 预热（首次会分配缓冲）
        t0 = time.perf_counter()
        fn()
        elapsed = time.perf_counter() - t0
        rows.append((elapsed, name, usage.get(name, 0)))
    for elapsed, name, count in sorted(rows, reverse=True):
        print(f"{name:<16}{elapsed:>9.3f}s{count:>14}")

    total = sum(r[0] for r in rows)
    print()
    print(f"合计 {total:.3f}s；最慢三个占 {100 * sum(r[0] for r in sorted(rows, reverse=True)[:3]) / total:.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
