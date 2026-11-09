"""分组回测引擎的时间分解（用于判断该优化哪一段）。

``GroupEngine.run`` 由三段构成，耗时结构完全不同：

1. **取当日截面** —— ``self._frame[self._frame["date"] == date]``，每个调仓日
   对整张长表扫一遍；
2. **调仓算账** —— ``_rebalance_with_signal``；
3. **每日估值** —— 逐组、逐持仓累加市值。

只测总时间看不出该动哪一段，所以这里分别计时。

用法::

    python scripts/bench_group_engine.py --codes 295 --days 2187
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _make_frame(n_days: int, n_codes: int, seed: int = 0):
    """构造「看起来像真数据」的长表：含 NaN 停牌与一字板。"""
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2016-01-04", periods=n_days)
    codes = [f"{600000 + i:06d}" for i in range(n_codes)]
    close = np.cumprod(1 + rng.normal(0.0003, 0.02, (n_days, n_codes)), axis=0) * 20
    open_ = close * np.exp(rng.normal(0, 0.004, (n_days, n_codes)))
    high = np.maximum(open_, close) * 1.01
    low = np.minimum(open_, close) * 0.99
    factor = rng.normal(size=(n_days, n_codes))
    # 2% 停牌（当日前复权价全 NaN）
    halted = rng.random((n_days, n_codes)) < 0.02
    close[halted] = np.nan
    open_[halted] = np.nan

    flat = []
    for i, date in enumerate(dates):
        for j, code in enumerate(codes):
            flat.append(
                {
                    "date": date,
                    "code": code,
                    "open": open_[i, j],
                    "high": high[i, j],
                    "low": low[i, j],
                    "close": close[i, j],
                    "hfq_open": open_[i, j],
                    "hfq_close": close[i, j],
                    "factor": factor[i, j],
                }
            )
    return pd.DataFrame(flat)


def main(argv: list[str] | None = None) -> int:
    """分别计时三段。

    Args:
        argv: 命令行参数。

    Returns:
        int: 退出码。
    """
    import pandas as pd

    from quant1.factors import groups

    ap = argparse.ArgumentParser(description="分组回测引擎时间分解")
    ap.add_argument("--codes", type=int, default=295)
    ap.add_argument("--days", type=int, default=2187)
    ap.add_argument("--freq", type=int, default=20)
    args = ap.parse_args(argv)

    frame = _make_frame(args.days, args.codes)
    print(f"面板 {len(frame):,} 行 / {args.codes} 只 / {args.days} 天 / freq={args.freq}")

    t0 = time.perf_counter()

    def _score(cross: pd.DataFrame) -> pd.DataFrame:
        """按因子值排序（与 composite 路径的 score_func 同形）。"""
        return cross[["code", "factor"]].rename(columns={"factor": "score"}).sort_values("score")

    engine = groups.GroupEngine(n_groups=5, freq=args.freq, score_func=_score)
    engine.add_frame(frame)
    t_load = time.perf_counter() - t0

    # 把 run() 的三段分别计时：这里复制一份逻辑，只为测时间分布。
    t_filter = 0.0
    t_rebalance = 0.0
    t_value = 0.0
    n_rebalance = 0

    n_days = len(engine.dates)
    code_to_index = {c: i for i, c in enumerate(engine.codes)}
    holdings: list[dict[str, int]] = [{} for _ in range(5)]
    group_cash = [100_000.0 / 5] * 5

    for i in range(n_days):
        date = engine.dates[i]
        if i % engine.frequency == 0 and i + 1 < n_days:
            t1 = time.perf_counter()
            day_frame = engine._frame[engine._frame["date"] == date]
            t_filter += time.perf_counter() - t1
            if not day_frame.empty:
                t1 = time.perf_counter()
                engine._rebalance_with_signal(i + 1, day_frame, group_cash, holdings)
                t_rebalance += time.perf_counter() - t1
                n_rebalance += 1
        t1 = time.perf_counter()
        close_row = engine._close[i]
        for k in range(5):
            value = group_cash[k]
            for code, shares in holdings[k].items():
                j = code_to_index.get(code, -1)
                if j >= 0 and close_row[j] == close_row[j]:
                    value += shares * float(close_row[j])
        t_value += time.perf_counter() - t1

    t1 = time.perf_counter()
    engine2 = groups.GroupEngine(n_groups=5, freq=args.freq, score_func=_score)
    engine2.add_frame(frame)
    engine2.run(cash=100_000.0)
    t_total = time.perf_counter() - t1

    print()
    print(f"add_frame        {t_load:8.3f}s")
    print(f"run() 总计       {t_total:8.3f}s（{n_rebalance} 次调仓）")
    print(f"  ├ 取当日截面   {t_filter:8.3f}s")
    print(f"  ├ 调仓算账     {t_rebalance:8.3f}s")
    print(f"  └ 每日估值     {t_value:8.3f}s")
    print(f"  └ 未归因       {t_total - t_filter - t_rebalance - t_value:8.3f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
