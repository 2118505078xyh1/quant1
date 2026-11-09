"""端到端对照：101 个 alpha 在「优化前 / 优化后」两版 ``ops`` 上的耗时与输出。

不用 ``git stash``（在并发工作区里那是有风险的操作）。做法是把 HEAD 版本
的 ``ops.py`` 导出成一个独立模块，再把 ``quant1.factors.alphas.op`` 指过去，
同一个进程里跑两遍。

用法::

    python scripts/bench_alpha_ops_ab.py --before "$env:TEMP\\ops_before\\ops_before.py"
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _load_module(path: Path, name: str):
    """按路径加载一个模块。

    Args:
        path: ``.py`` 文件。
        name: 模块名。

    Returns:
        module: 已加载模块。
    """
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载 {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _make_panel(n_days: int, n_codes: int, seed: int = 0):
    """构造 alpha 面板。"""
    import numpy as np
    import pandas as pd

    from quant1.factors.alphas import AlphaPanel

    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2018-01-02", periods=n_days)
    codes = [f"{600000 + i:06d}" for i in range(n_codes)]
    close = pd.DataFrame(100 * np.cumprod(1 + rng.normal(0, 0.02, (n_days, n_codes)), axis=0), index=dates, columns=codes)
    volume = pd.DataFrame(rng.lognormal(12, 1, (n_days, n_codes)), index=dates, columns=codes)
    return AlphaPanel.from_wide(
        close=close,
        open_=close * (1 + rng.normal(0, 0.003, close.shape)),
        high=close * 1.01,
        low=close * 0.99,
        volume=volume,
        value=close * volume,
    )


def _run_all(panel, n_sample: int) -> tuple[float, dict]:
    """跑全部 alpha，返回耗时与取样输出（用于对拍）。

    Args:
        panel: 面板。
        n_sample: 抽多少个 alpha 的完整输出做对拍。

    Returns:
        tuple: ``(秒数, {alpha 编号: 数组})``。
    """
    from quant1.factors.alphas import ALPHA_BODIES, compute_alpha

    numbers = sorted(ALPHA_BODIES)
    t0 = time.perf_counter()
    captured: dict[int, object] = {}
    for i, no in enumerate(numbers):
        out = compute_alpha(no, panel)
        if i % max(1, len(numbers) // n_sample) == 0:
            captured[no] = out.to_numpy(dtype=float)
    elapsed = time.perf_counter() - t0
    return elapsed, captured


def main(argv: list[str] | None = None) -> int:
    """跑 A/B 对照。

    Args:
        argv: 命令行参数。

    Returns:
        int: 0 = 输出逐位一致。
    """
    import numpy as np

    ap = argparse.ArgumentParser(description="101 alpha 优化前后对照")
    ap.add_argument("--before", required=True, help="HEAD 版 ops.py 的路径")
    ap.add_argument("--days", type=int, default=600)
    ap.add_argument("--codes", type=int, default=120)
    ap.add_argument("--checks", type=int, default=25, help="抽多少个 alpha 做逐位对拍")
    args = ap.parse_args(argv)

    from quant1.factors import alphas

    panel = _make_panel(args.days, args.codes)
    after_module = alphas.op

    # ---- 优化后 ----
    after_time, after_out = _run_all(panel, args.checks)

    # ---- 优化前（把 alphas 的 ops 指到 HEAD 版本）----
    before_module = _load_module(Path(args.before), "_ops_before")
    alphas.op = before_module
    try:
        before_time, before_out = _run_all(panel, args.checks)
    finally:
        alphas.op = after_module

    print()
    print("=" * 68)
    print(f"{args.days} 天 × {args.codes} 只，101 个 alpha")
    print(f"  优化前 {before_time:8.2f}s")
    print(f"  优化后 {after_time:8.2f}s   -> {before_time / after_time:.1f}x")
    print("=" * 68)

    bad: list[str] = []
    for no, old in before_out.items():
        new = after_out[no]
        if old.shape != new.shape:
            bad.append(f"Alpha#{no}: 形状 {old.shape} -> {new.shape}")
            continue
        if not np.array_equal(old, new, equal_nan=True):
            diff = np.nanmax(np.abs(old - new))
            nan_gap = int(np.count_nonzero(np.isnan(old) != np.isnan(new)))
            bad.append(f"Alpha#{no}: maxdiff={diff:.3e}, NaN 位置差 {nan_gap}")
    if bad:
        print(f"[FAIL] {len(bad)}/{len(before_out)} 个 alpha 输出不一致")
        for line in bad[:10]:
            print("  " + line)
        return 1
    print(f"[OK] 抽样 {len(before_out)} 个 alpha 输出逐位一致（含 NaN 位置）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
