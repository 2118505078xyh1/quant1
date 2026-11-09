"""冻结基线：把「与旧项目逐位一致」从运行时比对改成读文件比对。

为什么需要这个
--------------
迁移验收的核心证据是「新实现与旧项目输出逐位一致」。这需要旧项目在
``PYTHONPATH`` 上 —— 于是**删掉旧项目，这层证明就没了**。

做法：在删之前用旧项目在**确定性合成数据 + 固定 seed** 上跑一遍，把输出
存成 ``tests/baseline/*.npz``（生成器见 ``_generate.py``，随仓库入库）。
测试改成读基线比对：

* 删旧项目后测试仍然**真跑**，不再是 ``importorskip`` 静默跳过；
* 基线是旧项目的**实际输出**，所以「逐位一致」的结论依然成立；
* 任何人 checkout 都能复现 —— 不需要旧项目、不需要网络。

代价
----
基线文件共 **1.4 MB**（``alphas_*.npz`` 各 580 KB，占绝大部分）。
考虑过转 float32 压到一半，但相对误差 ~5e-8，会把「逐位一致」
降级成「rel 5e-8 一致」—— 那正是这个项目一直在防的那类模糊。不压。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

BASELINE = Path(__file__).resolve().parent / "baseline"

#: 浮点比对的绝对容差。
#:
#: 基线是旧项目 float64 输出的原样存盘，所以「逐位一致」意味着 diff 恰好 0。
#: 留 1e-12 只是给「同样算法、不同执行顺序」一点点余量（例如 pandas 的
#: nanops 成对求和与 np.mean 差 1~2 ulp）。
ATOL = 1e-12


def _load(name: str) -> dict:
    """加载一个 npz 基线。

    Args:
        name: 文件名（不含扩展名）。

    Returns:
        dict: 键 -> 数组。

    Raises:
        pytest.skip: 基线文件不存在（未生成）。
    """
    path = BASELINE / f"{name}.npz"
    if not path.is_file():
        pytest.skip(f"缺少基线 {path.name}；运行 python tests/baseline/_generate.py")
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def _load_json(name: str) -> dict:
    """加载一个 json 基线。"""
    path = BASELINE / f"{name}.json"
    if not path.is_file():
        pytest.skip(f"缺少基线 {path.name}")
    return json.loads(path.read_text(encoding="utf-8"))


def _assert_array_equal(baseline: np.ndarray, actual: np.ndarray, label: str) -> None:
    """比对两个数组：NaN 位置必须一致，非 NaN 值必须逐位相等。

    Args:
        baseline: 旧项目输出。
        actual: 新实现输出。
        label: 失败信息里显示的名字。

    Raises:
        AssertionError: 形状、NaN 位置或数值不一致。
    """
    assert baseline.shape == actual.shape, f"{label} 形状 {actual.shape} != 基线 {baseline.shape}"
    base_nan = np.isnan(baseline)
    act_nan = np.isnan(actual)
    assert np.array_equal(base_nan, act_nan), f"{label} 的 NaN 位置与基线不一致（{int((base_nan != act_nan).sum())} 处）"
    if base_nan.all():
        return
    diff = np.nanmax(np.abs(np.where(base_nan, 0.0, baseline - actual)))
    assert diff <= ATOL, f"{label} 最大差异 {diff:.3e} > {ATOL:g}"


# ===========================================================================
# 101 个 alpha
# ===========================================================================


class TestAlphasAgainstBaseline:
    @pytest.mark.parametrize("seed", [7, 11])
    def test_all_101_alphas_bitwise(self, seed: int) -> None:
        """**验收**：101 个 alpha 与旧项目基线逐位一致。

        基线由 ``tests/baseline/_generate.py`` 用旧项目的
        ``formula_alphas.ALPHA_FUNCS`` 在 ``test_alphas._wide(seed)`` 上生成。
        """
        from quant1.factors import alphas, ops

        mod = _load_alpha_inputs()
        data = mod._wide(seed=seed)
        panel = alphas.AlphaPanel(
            close=data["close"],
            open=data["open_"],
            high=data["high"],
            low=data["low"],
            volume=data["volume"],
            vwap=ops.safe_div(data["value"], data["volume"]),
            returns=data["close"].pct_change(),
            amount=data["value"],
            cap=data["close"] * 1e8,
            industry=data["industry"],
        )
        expected = _load(f"alphas_seed{seed}")
        assert len(expected) == 101, f"基线应含 101 个 alpha，实际 {len(expected)}"
        bad: list[tuple[int, str]] = []
        for num in range(1, 102):
            got = alphas.compute_alpha(num, panel).to_numpy(dtype=float)
            want = expected[f"alpha_{num}"]
            try:
                _assert_array_equal(want, got, f"Alpha#{num}")
            except AssertionError as exc:
                bad.append((num, str(exc)))
        assert bad == [], f"与基线不一致：{bad[:5]}"


def _load_alpha_inputs():
    """加载 ``test_alphas`` 模块以复用它的 ``_wide`` 道具。

    Returns:
        module: 已导入的测试模块。
    """
    import importlib.util

    path = Path(__file__).resolve().parents[0] / "test_alphas.py"
    spec = importlib.util.spec_from_file_location("_baseline_alpha_inputs", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ===========================================================================
# IC 序列
# ===========================================================================


class TestICAgainstBaseline:
    @pytest.mark.parametrize("seed", [0, 7, 99])
    def test_ic_series_bitwise(self, seed: int) -> None:
        """**验收**：IC 序列与旧项目基线逐位一致。"""
        from quant1.factors import ic

        frame = _panel(seed=seed)
        got = ic.ic_series(frame.copy(), "factor", freq=10, step=1).to_numpy(dtype=float)
        want = _load(f"ic_seed{seed}")["ic"]
        _assert_array_equal(want, got, f"IC(seed={seed})")
        assert len(want) > 100, f"基线只有 {len(want)} 个点"


def _panel(seed: int = 0, n_codes: int = 25, n_days: int = 150) -> pd.DataFrame:
    """与 ``test_ic._panel`` 同构的长表（参数取基线生成时用的值）。"""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n_days, freq="D")
    codes = [f"{i:06d}" for i in range(n_codes)]
    rows = []
    for code in codes:
        prices = 10.0 * np.cumprod(1 + rng.normal(0, 0.01, n_days))
        factor = rng.normal(0, 1, n_days)
        for i, date in enumerate(dates):
            rows.append((date, code, prices[i], factor[i]))
    frame = pd.DataFrame(rows, columns=["date", "code", "hfq_close", "factor"])
    mask = rng.random(len(frame)) < 0.05
    frame.loc[mask, "factor"] = np.nan
    return frame


# ===========================================================================
# 多重检验
# ===========================================================================


class TestMultipleTestingAgainstBaseline:
    def test_all_methods_bitwise(self) -> None:
        """**验收**：Bonferroni / Holm / BHY 与旧项目基线一致。"""
        import math

        from quant1.factors import multiple_testing as mt

        base = _load("multiple_testing")
        ps = list(base["ps"])
        assert len(ps) == 60

        thr, rej = mt.bonferroni(ps)
        assert thr == pytest.approx(float(base["bonferroni_threshold"]))
        assert np.array_equal(np.asarray(rej, dtype=bool), base["bonferroni_rejects"])

        _, holm = mt.holm(ps)
        assert np.array_equal(np.asarray(holm, dtype=bool), base["holm_rejects"])

        cut, bhy = mt.bhy(ps)
        want_cut = float(base["bhy_cutoff"])
        if math.isnan(want_cut):
            assert math.isnan(cut)
        else:
            assert cut == pytest.approx(want_cut)
        assert np.array_equal(np.asarray(bhy, dtype=bool), base["bhy_rejects"])


# ===========================================================================
# 技术指标
# ===========================================================================


class TestIndicatorsAgainstBaseline:
    @pytest.mark.parametrize("seed", [0, 42, 123])
    def test_all_columns_bitwise(self, seed: int) -> None:
        """**验收**：33+ 列技术指标与旧项目基线逐位一致（含 NaN 位置）。"""
        import importlib.util

        from quant1.factors import indicators as ind

        path = Path(__file__).resolve().parents[0] / "test_indicators.py"
        spec = importlib.util.spec_from_file_location("_baseline_ind_inputs", path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        frame = module._ohlcv(seed=seed)
        frame["Date"] = pd.bdate_range("2022-01-03", periods=len(frame))
        base = _load(f"indicators_seed{seed}")
        columns = json.loads((BASELINE / f"indicators_seed{seed}.columns.json").read_text(encoding="utf-8"))
        values = base["values"]

        got = ind.calculate_indicators(frame)
        missing = [c for c in columns if c not in got.columns]
        assert not missing, f"新实现缺列：{missing[:5]}"
        actual = got[columns].to_numpy(dtype=float)
        _assert_array_equal(values, actual, f"indicators(seed={seed})")
        assert len(columns) >= 30


# ===========================================================================
# 绩效指标
# ===========================================================================


class TestPerformanceAgainstBaseline:
    @pytest.mark.parametrize("seed", [0, 7, 42])
    def test_all_keys_bitwise(self, seed: int) -> None:
        """**验收**：绩效指标 key 与数值都与旧项目基线一致。"""
        import importlib.util
        import math

        from quant1.metrics import performance as P

        path = Path(__file__).resolve().parents[0] / "test_registry_performance.py"
        spec = importlib.util.spec_from_file_location("_baseline_perf_inputs", path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        dates, hold, strat, bench, pnls = module._inputs(seed=seed)
        got = P.calculate_metrics(dates, hold, strat, bench, pnls, 100000.0, "t")
        base = _load_json(f"performance_seed{seed}")

        assert set(got) == set(base), f"key 不一致：{set(got) ^ set(base)}"
        for key, want in base.items():
            actual = got[key]
            if want is None:
                assert actual is None or (isinstance(actual, float) and math.isnan(actual)), key
            elif isinstance(want, bool):
                assert bool(actual) is want, key
            elif isinstance(want, (int, float)):
                assert float(actual) == pytest.approx(float(want), rel=1e-12, abs=1e-15), key
            else:
                assert str(actual) == want, key


# ===========================================================================
# 趋势退出（hs300 锚点）
# ===========================================================================


class TestTrendExitAgainstBaseline:
    def test_hs300_flat_ratio(self) -> None:
        """**验收**：hs300 趋势退出的空仓比例与基线一致（30.92%）。"""
        from quant1.engine.sizing import trend_exit_position

        bench = Path(__file__).resolve().parents[1] / "bench" / "hs300.parquet"
        if not bench.is_file():
            pytest.skip("缺少 bench/hs300.parquet")
        frame = pd.read_parquet(bench)
        prices = pd.Series(frame["收盘"].astype(float).to_numpy(), index=pd.to_datetime(frame["日期"]))
        pos = trend_exit_position(prices, "a_share_index")
        base = _load("trend_exit_hs300")
        assert len(pos) == int(base["n_bars"])
        assert float((pos == 0).mean()) == pytest.approx(float(base["flat_ratio"]), abs=1e-12)
