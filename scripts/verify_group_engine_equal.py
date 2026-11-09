"""逐位对拍：``GroupEngine.run`` 的「按日取截面」优化是否改变了任何数字。

做法不是「看起来一样」，而是把**旧写法**（布尔掩码 ``frame[frame.date == d]``）
原样复制到本脚本里跑一遍，再与新实现逐列 ``array_equal``。

用法::

    python scripts/verify_group_engine_equal.py
"""

from __future__ import annotations

import sys
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    sys.path.insert(0, str(Path(__file__).resolve().parent))


def _legacy_run(engine, cash: float, start_index: int = 0):
    """**旧实现**的 run：每次调仓日都做一遍布尔掩码全表扫描。

    Args:
        engine: 已 ``add_frame`` 的 :class:`~quant1.factors.groups.GroupEngine`。
        cash: 初始资金。
        start_index: 起始索引。

    Returns:
        dict: ``{组号: 净值 list}`` 与日期列表。
    """
    import numpy as np
    import pandas as pd

    engine.cash_per_group = cash / engine.n_groups
    group_cash = [engine.cash_per_group] * engine.n_groups
    holdings: list[dict[str, int]] = [{} for _ in range(engine.n_groups)]
    nav_history: list[list[float]] = [[] for _ in range(engine.n_groups)]
    nav_dates: list[pd.Timestamp] = []
    code_to_index = {c: i for i, c in enumerate(engine.codes)}
    n_days = len(engine.dates)

    for i in range(start_index, n_days):
        date = engine.dates[i]
        if i % engine.frequency == 0 and i + 1 < n_days:
            # **旧写法**：布尔掩码
            day_frame = engine._frame[engine._frame["date"] == date]
            if not day_frame.empty and engine.score_func is not None:
                engine._rebalance_with_signal(i + 1, day_frame, group_cash, holdings)
        close_row = engine._close[i]
        for k in range(engine.n_groups):
            value = group_cash[k]
            for code, shares in holdings[k].items():
                j = code_to_index.get(code, -1)
                if j >= 0 and np.isfinite(close_row[j]):
                    value += shares * float(close_row[j])
            nav_history[k].append(value)
        nav_dates.append(date)
    return {k + 1: v for k, v in enumerate(nav_history)}, nav_dates


def main() -> int:
    """跑对拍。

    Returns:
        int: 0 = 全部逐位相同；1 = 有差异。
    """
    import numpy as np
    import pandas as pd
    from bench_group_engine import _make_frame

    from quant1.factors import groups

    def _score(cross: pd.DataFrame) -> pd.DataFrame:
        """按因子值排序。"""
        return cross[["code", "factor"]].rename(columns={"factor": "score"}).sort_values("score")

    cases = [
        {"days": 200, "codes": 30, "freq": 20, "n_groups": 3, "cash": 100_000.0, "adjusted": True},
        {"days": 400, "codes": 60, "freq": 5, "n_groups": 5, "cash": 50_000.0, "adjusted": True},
        {"days": 300, "codes": 45, "freq": 1, "n_groups": 4, "cash": 1_000_000.0, "adjusted": True},
        {"days": 250, "codes": 20, "freq": 60, "n_groups": 2, "cash": 20_000.0, "adjusted": False},
    ]

    failures = 0
    for case in cases:
        frame = _make_frame(case["days"], case["codes"], seed=case["days"])
        if not case["adjusted"]:
            frame = frame.drop(columns=["hfq_open", "hfq_close"])

        # 两次独立构造引擎：一次走新实现，一次走旧循环。
        new_engine = groups.GroupEngine(n_groups=case["n_groups"], freq=case["freq"], score_func=_score, adjusted=case["adjusted"])
        new_engine.add_frame(frame)
        new_result = new_engine.run(cash=case["cash"])

        old_engine = groups.GroupEngine(n_groups=case["n_groups"], freq=case["freq"], score_func=_score, adjusted=case["adjusted"])
        old_engine.add_frame(frame)
        old_nav, old_dates = _legacy_run(old_engine, case["cash"])

        same = True
        for k in sorted(new_result.nav):
            a = new_result.nav[k].to_numpy(dtype=float)
            b = np.asarray(old_nav[k], dtype=float)
            if a.shape != b.shape or not np.array_equal(a, b):
                same = False
                diff = float(np.max(np.abs(a - b))) if a.shape == b.shape else float("inf")
                print(f"  [!] {case} 组 {k} 不一致，maxdiff={diff:.3e}")
        dates_same = list(new_result.dates) == list(old_dates)
        print(f"  {case['days']}d/{case['codes']}只/freq={case['freq']}/g={case['n_groups']}: " f"净值逐位相同={same} 日期相同={dates_same}")
        if not (same and dates_same):
            failures += 1

    print()
    if failures:
        print(f"[X] {failures} 组不一致")
        return 1
    print("[OK] 全部逐位相同")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
