"""对拍：``etf.py`` 拆分前后，回测内核输出是否**逐位相同**。

做法：从 ``git show <rev>:quant1/scripts/etf.py`` 取出拆分前的整份模块，
按路径加载成独立模块，与当前的 ``quant1.factors.etf_core`` 在同一份
输入上跑，逐函数比对。

用法::

    python scripts/verify_etf_core_equal.py [--rev HEAD]
"""

from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys
import tempfile
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _load_module(path: Path, name: str):
    """按路径加载一个模块。"""
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载 {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _make_prices(n_days: int, n_codes: int, seed: int = 0):
    """构造价格宽表（含个别缺失与停牌）。"""
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n_days)
    codes = [f"5100{i:02d}" for i in range(n_codes)]
    close = 3.0 * np.cumprod(1 + rng.normal(0.0003, 0.012, (n_days, n_codes)), axis=0)
    frame = pd.DataFrame(close, index=dates, columns=codes)
    # 少量缺失，让 dropna 的共同区间逻辑也被覆盖（单列时跳过）
    if n_codes > 1:
        frame.iloc[5:8, 1] = np.nan
    return frame


def main(argv: list[str] | None = None) -> int:
    """跑对拍。

    Args:
        argv: 命令行参数。

    Returns:
        int: 0 = 全部逐位相同。
    """
    import numpy as np

    ap = argparse.ArgumentParser(description="etf 内核拆分前后对拍")
    ap.add_argument("--rev", default="HEAD", help="取出旧版 etf.py 的 git 版本")
    args = ap.parse_args(argv)

    repo = Path(__file__).resolve().parents[1]
    source = subprocess.run(
        ["git", "-C", str(repo), "show", f"{args.rev}:quant1/scripts/etf.py"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    if source.returncode != 0:
        print(f"[!] 取不到 {args.rev}:quant1/scripts/etf.py：{source.stderr.strip()}", file=sys.stderr)
        return 1

    with tempfile.TemporaryDirectory() as tmp:
        # 旧版模块里 `from quant1.factors...` 仍可解析（新包已在 sys.path 上）
        old_path = Path(tmp) / "_etf_before.py"
        old_path.write_text(source.stdout, encoding="utf-8")
        old = _load_module(old_path, "_etf_before")

    from quant1.factors import etf_core as new

    failures: list[str] = []

    def _cmp(label: str, a, b) -> None:
        """逐位比对两个对象（数值用 array_equal，其它用 ==）。"""
        if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
            same = np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True)
        elif hasattr(a, "equals"):
            same = a.equals(b)
        elif isinstance(a, dict):
            same = a.keys() == b.keys() and all(
                np.array_equal(np.asarray(a[k]), np.asarray(b[k]), equal_nan=True) if isinstance(a[k], np.ndarray) else a[k] == b[k] for k in a
            )
        else:
            same = a == b
        if not same:
            failures.append(label)
            print(f"  [X] {label}")

    # ---- 再平衡日 ----
    idx = _make_prices(1500, 3).index
    for freq in ("1M", "3M", "6M", "12M", "1Y"):
        _cmp(f"rebalance_dates[{freq}]", old.rebalance_dates(idx, freq), new.rebalance_dates(idx, freq))
        _cmp(f"rebalance_points[{freq}]", old.rebalance_points(idx, freq), new.rebalance_points(idx, freq))
        print(f"  {freq}: {len(new.rebalance_dates(idx, freq))} / {len(new.rebalance_points(idx, freq))} 点")
    _cmp("rebalance_dates[empty]", old.rebalance_dates(idx[:0], "6M"), new.rebalance_dates(idx[:0], "6M"))

    # ---- 回测 ----
    for seed in (0, 7, 11):
        px = _make_prices(700, 4, seed=seed)
        for rebalance in ("1M", "3M", "6M", "none"):
            _cmp(f"backtest[seed={seed},{rebalance}]", old.backtest(px, rebalance=rebalance), new.backtest(px, rebalance=rebalance))
            a_nav, a_w = old.backtest_with_weights(px, rebalance=rebalance)
            b_nav, b_w = new.backtest_with_weights(px, rebalance=rebalance)
            _cmp(f"btw.nav[seed={seed},{rebalance}]", a_nav, b_nav)
            _cmp(f"btw.weights[seed={seed},{rebalance}]", a_w, b_w)

        # 指定权重（含 0 权重与不等权）
        weights = {c: float(i + 1) for i, c in enumerate(px.columns)}
        _cmp(f"backtest[weighted,seed={seed}]", old.backtest(px, weights=weights, rebalance="6M"), new.backtest(px, weights=weights, rebalance="6M"))

    # ---- 指标 ----
    for seed in (0, 7):
        px = _make_prices(500, 3, seed=seed)
        nav = old.backtest(px, rebalance="6M")
        _cmp(f"metrics[seed={seed}]", old.metrics(nav), new.metrics(nav))
        _cmp(f"corr_table[seed={seed}]", old.corr_table(px), new.corr_table(px))

    # ---- 报错文案（测试按文案匹配，属于契约）----
    for fname in ("rebalance_dates", "rebalance_points"):
        try:
            getattr(old, fname)(idx, "2Y")
        except ValueError as exc:
            old_msg = str(exc)
        else:
            old_msg = "<no raise>"
        try:
            getattr(new, fname)(idx, "2Y")
        except ValueError as exc:
            new_msg = str(exc)
        else:
            new_msg = "<no raise>"
        _cmp(f"{fname} 报错文案", old_msg, new_msg)

    # ---- 有效价格不足的报错 ----
    tiny = _make_prices(20, 1)
    for fname in ("backtest",):
        try:
            getattr(old, fname)(tiny)
        except ValueError as exc:
            old_msg = str(exc)
        else:
            old_msg = "<no raise>"
        try:
            getattr(new, fname)(tiny)
        except ValueError as exc:
            new_msg = str(exc)
        else:
            new_msg = "<no raise>"
        _cmp(f"{fname} 单只报错文案", old_msg, new_msg)

    print()
    if failures:
        print(f"[FAIL] {len(failures)} 项不一致")
        return 1
    print("[OK] 全部逐位相同（净值 / 权重表 / 再平衡日 / 指标 / 相关矩阵 / 报错文案）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
