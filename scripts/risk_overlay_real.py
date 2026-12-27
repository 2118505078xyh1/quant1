"""风险覆盖层真实双窗口验证：把 ``bench/`` 的真实日净值喂进 overlay。

回答一个问题：**波动率目标（和可选回撤降仓）在真实标的上到底有没有用？**
按项目硬规则：2016-2025 与 2020-2025 **两个窗口同号才算数**。

只做「时序敞口」这一件事：输入一串真实日收益（买入持有或任意策略的
``daily_nav`` 都行），输出打折后的日收益，用 :func:`overlay_summary` 对照。

跑法::

    PYTHONPATH=. PYTHONIOENCODING=utf-8 python scripts/risk_overlay_real.py

口径与坑：
* 用 ``bench/<name>.parquet`` 的 ``收盘``（场内 ETF 价格，含分红前价格口径，
  与项目既有 ``bench`` 用法一致）；
* 每个窗口的敞口在**整段历史上连续计算**再切片，避免切片边界重新预热；
* ``avg_exposure`` 接近 1 = 目标波动高于实际波动 = 机制空转（要警惕）。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from quant1.engine.risk_overlay import DEFAULT_DD_TIERS, OverlayParams, overlay_summary  # noqa: E402

WINDOWS = (("2016-2025", "2016-01-01"), ("2020-2025", "2020-01-01"))
INSTRUMENTS = ["纳指100", "hs300", "hs500", "hs1000", "红利低波", "中概互联网", "芯片", "酒"]

#: 主方案：只用波动率目标（回撤层默认关闭）。
BASE_PARAMS = OverlayParams(target_vol=0.15, vol_lookback=60, cost_bps=5.0)
#: 对照：额外开回撤降仓（验证是否会拖累）。
DD_PARAMS = OverlayParams(target_vol=0.15, vol_lookback=60, dd_tiers=DEFAULT_DD_TIERS, cost_bps=5.0)


def load_close(name: str) -> pd.Series:
    """读 ``bench/<name>.parquet`` 的收盘价（日期索引）。"""
    frame = pd.read_parquet(ROOT / "bench" / f"{name}.parquet")
    return pd.Series(frame["收盘"].astype(float).to_numpy(), index=pd.to_datetime(frame["日期"]))


def _fmt(v: float, pct: bool = False) -> str:
    if v != v:  # NaN
        return "   nan"
    return f"{v * 100:6.2f}%" if pct else f"{v:6.3f}"


def evaluate(close: pd.Series, params: OverlayParams) -> dict:
    """对单个标的、按各窗口算 base / overlay 指标。"""
    r_full = close.pct_change(fill_method=None).dropna()
    nav = close.reindex(r_full.index)
    exposure = params.build_exposure(r_full, nav)
    adjusted = params.apply(r_full, nav)
    rows = {}
    for label, start in WINDOWS:
        mask = r_full.index >= pd.Timestamp(start)
        s = overlay_summary(r_full[mask], adjusted[mask], exposure=exposure[mask])
        rows[label] = s
    return rows


def main() -> None:
    """逐个标的打印双窗口对照，并给同号判定。"""
    header = f"{'标的':<10}{'窗口':<10}{'策略cagr':>9}{'覆盖cagr':>9}{'策略shp':>8}{'覆盖shp':>8}{'策略dd':>8}{'覆盖dd':>8}{'均敞口':>8}"
    print(header)
    print("-" * len(header.encode("gbk", "ignore")))
    all_rows: dict[str, dict] = {}
    for name in INSTRUMENTS:
        try:
            close = load_close(name)
        except FileNotFoundError:
            print(f"{name:<10}  （缺文件，跳过）")
            continue
        rows = evaluate(close, BASE_PARAMS)
        all_rows[name] = rows
        for label in ("2016-2025", "2020-2025"):
            s = rows[label]
            print(
                f"{name:<10}{label:<10}"
                f"{_fmt(s['base_cagr'], True):>9}{_fmt(s['overlay_cagr'], True):>9}"
                f"{_fmt(s['base_sharpe']):>8}{_fmt(s['overlay_sharpe']):>8}"
                f"{_fmt(s['base_max_dd'], True):>8}{_fmt(s['overlay_max_dd'], True):>8}"
                f"{_fmt(s['avg_exposure']):>8}"
            )
        print()

    print("=== 双窗口判定（波动率目标 15% / 60d / 5bp；改善 = delta > 0）===")
    for name, rows in all_rows.items():
        s1, s2 = rows["2016-2025"], rows["2020-2025"]
        shp_up = s1["sharpe_delta"] > 0 and s2["sharpe_delta"] > 0
        shp_dn = s1["sharpe_delta"] < 0 and s2["sharpe_delta"] < 0
        dd_up = s1["max_dd_delta"] > 0 and s2["max_dd_delta"] > 0
        if shp_up and dd_up:
            tag = "✅ sharpe+回撤两窗都改善"
        elif shp_dn:
            tag = "❌ sharpe两窗都变差（回撤或改善）"
        else:
            tag = "混合（不稳定）"
        print(f"  {name:<10} {tag}")

    # 对照：加回撤降仓是否更好（在纳指100 与 hs300 上示例）
    print("\n=== 对照：只波动率目标 vs 再加回撤降仓（纳指100）===")
    close = load_close("纳指100")
    for label, params in (("仅波动目标", BASE_PARAMS), ("+回撤降仓", DD_PARAMS)):
        rows = evaluate(close, params)
        s1, s2 = rows["2016-2025"], rows["2020-2025"]
        print(
            f"  {label:<10} 2016-25 shp {_fmt(s1['overlay_sharpe'])} dd {_fmt(s1['overlay_max_dd'], True)}"
            f" | 2020-25 shp {_fmt(s2['overlay_sharpe'])} dd {_fmt(s2['overlay_max_dd'], True)}"
            f" | 均敞口 {_fmt(s1['avg_exposure'])}/{_fmt(s2['avg_exposure'])}"
        )


if __name__ == "__main__":
    main()
