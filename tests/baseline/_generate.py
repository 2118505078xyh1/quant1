"""生成「与旧项目一致」的冻结基线。

背景
----
新项目有 6 处测试直接 ``importorskip("quant_code.*")`` 调旧实现做逐位比对。
删掉旧项目后这些测试会**自动 skip** —— 不失败，但「与旧项目逐位一致」这个
证明链就永久断了。

做法
----
用旧项目在**确定性合成数据 + 固定 seed** 上跑一遍，把输出存成二进制基线
（``tests/baseline/*.npz``）。测试改成读基线比对，于是：

* 删旧项目后测试仍然**真跑**（不再是 skip）；
* 基线是旧项目的**实际输出**，所以「逐位一致」的结论依然成立；
* 基线随代码入库，任何人 checkout 都能复现验证。

**道具函数直接从现有测试文件 import**，不在这里重写 —— 重写会让「基线用的
输入」和「测试用的输入」悄悄分叉，那比没有基线更糟。

用法::

    python tests/baseline/_generate.py            # 生成全部
    python tests/baseline/_generate.py alphas     # 只生成某一项
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
TESTS = HERE.parent
REPO = TESTS.parent
OUT = HERE


def _bootstrap() -> None:
    """把旧项目与新项目都放进 ``sys.path``。"""
    sys.path.insert(0, "/d/code/quant")
    sys.path.insert(0, str(REPO))


def _check_legacy() -> None:
    """确认旧项目可导入，否则无法生成基线。"""
    try:
        import quant_code  # noqa: F401
    except ImportError as exc:  # pragma: no cover
        raise SystemExit(f"需要旧项目在 PYTHONPATH 上：{exc}") from exc


def _load_test_module(name: str):
    """按文件路径加载 ``tests/<name>.py``（避免依赖 tests 是包）。"""
    path = TESTS / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_baseline_{name}", path)
    if spec is None or spec.loader is None:  # pragma: no cover
        raise RuntimeError(f"无法加载 {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# 各基线
# ---------------------------------------------------------------------------


def gen_alphas() -> None:
    """101 个 alpha 的旧实现输出（2 个 seed）。"""
    from quant_code.factors import formula_alphas as legacy_alphas
    from quant_code.factors import formula_panel as legacy_panel_mod

    from quant1.factors import ops as new_ops

    mod = _load_test_module("test_alphas")
    for seed in (7, 11):
        data = mod._wide(seed=seed)
        panel = legacy_panel_mod.AlphaPanel(
            close=data["close"],
            open=data["open_"],
            high=data["high"],
            low=data["low"],
            volume=data["volume"],
            vwap=new_ops.safe_div(data["value"], data["volume"]),
            returns=data["close"].pct_change(),
            amount=data["value"],
            cap=data["close"] * 1e8,
            industry=data["industry"],
        )
        payload = {}
        for num in range(1, 102):
            arr = legacy_alphas.ALPHA_FUNCS[num](panel).to_numpy(dtype=float)
            payload[f"alpha_{num}"] = arr
        np.savez_compressed(OUT / f"alphas_seed{seed}.npz", **payload)
        print(f"  alphas seed={seed} -> {len(payload)} 个 alpha")


def gen_ic() -> None:
    """IC 序列的旧实现输出（3 个 seed）。"""
    from quant_code.factors import factor_ic as legacy

    mod = _load_test_module("test_ic")
    for seed in (0, 7, 99):
        frame = mod._panel(n_codes=25, n_days=150, seed=seed)
        series = legacy._ic_series(frame.copy(), "factor", freq=10, step=1)
        np.savez_compressed(OUT / f"ic_seed{seed}.npz", ic=series.to_numpy(dtype=float))
        print(f"  ic seed={seed} -> {len(series)} 个点")


def gen_multiple_testing() -> None:
    """多重检验的旧实现输出（固定 p 值列表）。"""
    from quant_code.factors import multiple_testing as legacy

    rng = np.random.default_rng(3)
    ps = list(rng.random(60))
    thr_b, rej_b = legacy.bonferroni(ps)
    _, rej_h = legacy.holm(ps)
    cut_y, rej_y = legacy.bhy(ps)
    np.savez_compressed(
        OUT / "multiple_testing.npz",
        ps=np.asarray(ps, dtype=float),
        bonferroni_threshold=thr_b,
        bonferroni_rejects=np.asarray(rej_b, dtype=bool),
        holm_rejects=np.asarray(rej_h, dtype=bool),
        bhy_cutoff=cut_y,
        bhy_rejects=np.asarray(rej_y, dtype=bool),
    )
    print(f"  multiple_testing -> {len(ps)} 个 p 值")


def gen_indicators() -> None:
    """技术指标的旧实现输出（3 个 seed）。"""
    from quant_code.backtest.data_handler import calculate_indicators, standardize_dataframe

    mod = _load_test_module("test_indicators")
    for seed in (0, 42, 123):
        frame = mod._ohlcv(seed=seed)
        # 旧 ``standardize_dataframe`` 需要 ``Date`` 列；测试道具只造了 OHLCV。
        frame["Date"] = pd.bdate_range("2022-01-03", periods=len(frame))
        out = calculate_indicators(standardize_dataframe(frame.copy()), None)
        # 只保留**指标列**：旧实现把原始 OHLCV 也留在表里（``Open``/``Close``…），
        # 新实现统一成小写。原始价格不是「计算结果」，不该进基线。
        raw_cols = {"Open", "High", "Low", "Close", "Volume", "Date"}
        numeric = out.select_dtypes(include="number").drop(columns=[c for c in raw_cols if c in out.columns], errors="ignore")
        # 列名另存 JSON —— object 数组进 npz 会强制 allow_pickle=True，
        # 那等于让「读数据文件」变成「执行任意代码」。
        (OUT / f"indicators_seed{seed}.columns.json").write_text(json.dumps(list(numeric.columns), ensure_ascii=False), encoding="utf-8")
        np.savez_compressed(OUT / f"indicators_seed{seed}.npz", values=numeric.to_numpy(dtype=float))
        print(f"  indicators seed={seed} -> {numeric.shape[1]} 列")


def gen_performance() -> None:
    """绩效指标的旧实现输出（3 个 seed）。

    入口与道具都从现有测试拿：``_inputs(seed)`` 返回
    ``(dates, hold, strat, bench, pnls)`` 五元组。
    """
    from quant_code.metrics import performance_multi as legacy

    mod = _load_test_module("test_registry_performance")
    entry = legacy.calculate_performance_metrics_multi
    for seed in (0, 7, 42):
        dates, hold, strat, bench, pnls = mod._inputs(seed=seed)
        got = entry(dates, hold, strat, bench, pnls, 100000.0, "t")
        # 指标里混着字符串（``start_date`` / ``end_date``），不能一律转 float。
        # 用 JSON 保留原类型，测试侧按类型分别比对。
        clean = {}
        for k, v in got.items():
            if isinstance(v, (bool, np.bool_)):
                clean[k] = bool(v)
            elif isinstance(v, (int, np.integer)):
                clean[k] = int(v)
            elif isinstance(v, (float, np.floating)):
                clean[k] = None if not np.isfinite(float(v)) else float(v)
            else:
                clean[k] = str(v)
        (OUT / f"performance_seed{seed}.json").write_text(json.dumps(clean, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
        print(f"  performance seed={seed} -> {len(clean)} 个指标")


def gen_trend_exit() -> None:
    """``test_engine`` 里 trend_exit 用的 hs300 锚点（bench 文件已搬进新项目）。"""
    import pandas as pd

    from quant1.engine.sizing import trend_exit_position

    bench = REPO / "bench" / "hs300.parquet"
    frame = pd.read_parquet(bench)
    prices = pd.Series(frame["收盘"].astype(float).to_numpy(), index=pd.to_datetime(frame["日期"]))
    pos = trend_exit_position(prices, "a_share_index")
    np.savez_compressed(
        OUT / "trend_exit_hs300.npz",
        n_bars=len(pos),
        flat_ratio=float((pos == 0).mean()),
    )
    print(f"  trend_exit hs300 -> {len(pos)} 根 bar，空仓 {float((pos == 0).mean()):.4f}")


GENERATORS = {
    "alphas": gen_alphas,
    "ic": gen_ic,
    "multiple_testing": gen_multiple_testing,
    "indicators": gen_indicators,
    "performance": gen_performance,
    "trend_exit": gen_trend_exit,
}


def main(argv: list[str] | None = None) -> int:
    """入口。

    Args:
        argv: 要生成的项；空表示全部。

    Returns:
        int: 退出码。
    """
    _bootstrap()
    _check_legacy()
    wanted = list(argv) if argv else list(GENERATORS)
    for name in wanted:
        if name not in GENERATORS:
            print(f"未知项 {name!r}；可选：{sorted(GENERATORS)}", file=sys.stderr)
            return 1
        print(f"[{name}]")
        GENERATORS[name]()
    files = sorted(OUT.glob("*.npz"))
    total = sum(p.stat().st_size for p in files)
    print(f"\n共 {len(files)} 个基线文件，{total / 1024:.1f} KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
