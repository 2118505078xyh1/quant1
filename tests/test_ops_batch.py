"""滚动算子「向量化实现 vs 旧标量实现」的逐位对拍。

为什么这样测
------------
``correlation`` / ``ts_rank`` / ``ts_argmax`` / ``decay_linear`` 的语义都带一个
反直觉的约束：**窗口必须完整，但窗口内允许 NaN**。这类语义极容易被「顺手
向量化」成「含 NaN 即整格 NaN」，而差异只落在少数格子上 —— 用随机数据肉眼
比不出来，也不会让别的测试变红。

所以本文件把**旧的逐窗口标量实现原样搬进来**当参考实现，断言新实现逐位相同
（含 NaN 位置）。参考实现不图快，只图「就是当初那份代码」。

另一个必须钉住的不变量：**浮点求和顺序**。``np.dot``/``cumsum`` 的结合顺序与
标量循环不同，会差 1e-16；本身无害，但下游 ``rank`` 会把两个几乎相等的值排出
不同名次 —— 实测 Alpha#31 因此差 0.04（正好是 1/25 的名次步长）。
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from quant1.factors import ops

# ===========================================================================
# 参考实现（旧版逐窗口标量循环，原样保留）
# ===========================================================================


def _legacy_corr_cov(xv: np.ndarray, yv: np.ndarray, w: int, want_corr: bool) -> np.ndarray:
    """旧版「两遍标量循环」的滚动相关 / 协方差。

    Args:
        xv: 左矩阵。
        yv: 右矩阵。
        w: 窗口。
        want_corr: ``True`` 相关，``False`` 样本协方差。

    Returns:
        np.ndarray: 与输入同形状，前 ``w-1`` 行为 NaN。
    """
    n_rows, n_cols = xv.shape
    out = np.full((n_rows, n_cols), np.nan)
    if n_rows < w or w < 2:
        return out
    for col in range(n_cols):
        for row in range(w - 1, n_rows):
            s_cnt = 0
            sx = 0.0
            sy = 0.0
            for k in range(row - w + 1, row + 1):
                a = xv[k, col]
                b = yv[k, col]
                if np.isfinite(a) and np.isfinite(b):
                    s_cnt += 1
                    sx += a
                    sy += b
            if s_cnt < 2:
                continue
            mx = sx / s_cnt
            my = sy / s_cnt
            vx = 0.0
            vy = 0.0
            vxy = 0.0
            for k in range(row - w + 1, row + 1):
                a = xv[k, col]
                b = yv[k, col]
                if np.isfinite(a) and np.isfinite(b):
                    da = a - mx
                    db = b - my
                    vx += da * da
                    vy += db * db
                    vxy += da * db
            if vx > 0 and vy > 0:
                out[row, col] = vxy / math.sqrt(vx * vy) if want_corr else vxy / (s_cnt - 1)
            elif not want_corr and vx == 0 and s_cnt >= 2:
                out[row, col] = 0.0
    return out


def _legacy_pct_rank_last(values: np.ndarray) -> float:
    """旧版「末值在窗口内的分位秩」。"""
    if np.all(np.isnan(values)):
        return np.nan
    last = values[-1]
    if not np.isfinite(last):
        return np.nan
    valid = values[np.isfinite(values)]
    if valid.size == 0:
        return np.nan
    less = int((valid < last).sum())
    eq = int((valid == last).sum())
    return (less + (eq + 1) * 0.5) / valid.size


def _legacy_arg_last(values: np.ndarray, want_max: bool) -> float:
    """旧版「极值距今天数」。"""
    if np.all(np.isnan(values)):
        return np.nan
    idx = np.nanargmax(values) if want_max else np.nanargmin(values)
    return float(len(values) - 1 - idx)


def _legacy_decay(values: np.ndarray, w: int) -> float:
    """旧版线性衰减加权均值（按有效点重新归一化）。"""
    weights = np.arange(1, w + 1, dtype=float)
    mask = np.isfinite(values)
    if mask.sum() < max(1, w // 2):
        return np.nan
    total = 0.0
    wsum = 0.0
    for k in range(w):
        if mask[k]:
            total += float(values[k]) * float(weights[k])
            wsum += float(weights[k])
    return total / wsum if wsum > 0 else np.nan


def _legacy_rolling(x: pd.DataFrame, w: int, func) -> np.ndarray:
    """旧版：按位置切窗口 + 逐窗口标量调用。

    Args:
        x: 宽表。
        w: 窗口。
        func: 接收长度 ``w`` 的一维数组，返回标量。

    Returns:
        np.ndarray: 前 ``w-1`` 行为 NaN。
    """
    values = x.to_numpy(dtype=float)
    n_rows, n_cols = values.shape
    out = np.full((n_rows, n_cols), np.nan)
    if n_rows < w or w <= 0:
        return out
    windows = np.lib.stride_tricks.sliding_window_view(values, w, axis=0)
    flat = windows.reshape(-1, w)
    computed = np.array([func(row) for row in flat], dtype=float)
    out[w - 1 :] = computed.reshape(n_rows - w + 1, n_cols)
    return out


# ===========================================================================
# 面板：必须覆盖所有边界
# ===========================================================================


@pytest.fixture(scope="module")
def panels():
    """四类面板：稠密 / 含 NaN / 大量并列 / 常数段。

    Returns:
        dict: ``{名字: (x, y)}``。
    """
    rng = np.random.default_rng(20261109)
    n_days, n_codes = 90, 12
    dates = pd.bdate_range("2023-01-03", periods=n_days)
    codes = [f"{600000 + i:06d}" for i in range(n_codes)]

    dense = pd.DataFrame(rng.normal(size=(n_days, n_codes)).cumsum(axis=0), index=dates, columns=codes)
    dense_y = pd.DataFrame(rng.normal(size=(n_days, n_codes)).cumsum(axis=0), index=dates, columns=codes)

    sparse = dense.mask(rng.random(dense.shape) < 0.10)
    sparse.iloc[:5, :] = np.nan
    sparse_y = dense_y.mask(rng.random(dense_y.shape) < 0.10)

    tied = pd.DataFrame(rng.integers(0, 3, (n_days, n_codes)).astype(float), index=dates, columns=codes)
    tied_y = pd.DataFrame(rng.integers(0, 3, (n_days, n_codes)).astype(float), index=dates, columns=codes)

    flat = dense.copy()
    flat.iloc[:, :4] = 7.0
    flat_y = dense_y.copy()
    flat_y.iloc[:, :4] = 3.0

    return {"dense": (dense, dense_y), "sparse": (sparse, sparse_y), "tied": (tied, tied_y), "flat": (flat, flat_y)}


# ===========================================================================
# 逐位对拍
# ===========================================================================


@pytest.mark.parametrize("w", [2, 3, 5, 10, 20])
@pytest.mark.parametrize("name", ["dense", "sparse", "tied", "flat"])
def test_correlation_matches_legacy(panels, name, w):
    """``correlation`` 与旧标量循环**逐位**一致（含 NaN 位置）。

    这是本文件最重要的一条：101 个 alpha 里 58 个用 ``correlation``，
    改错一格就会让整批 alpha 数字漂移。
    """
    x, y = panels[name]
    got = ops.correlation(x, y, w).to_numpy(dtype=float)
    expected = _legacy_corr_cov(x.to_numpy(dtype=float), y.to_numpy(dtype=float), w, want_corr=True)
    np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("w", [2, 3, 5, 10])
@pytest.mark.parametrize("name", ["dense", "sparse", "flat"])
def test_covariance_matches_legacy(panels, name, w):
    """``covariance`` 与旧标量循环逐位一致（含 ``vx == 0`` 的 0.0 分支）。"""
    x, y = panels[name]
    got = ops.covariance(x, y, w).to_numpy(dtype=float)
    expected = _legacy_corr_cov(x.to_numpy(dtype=float), y.to_numpy(dtype=float), w, want_corr=False)
    np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("w", [2, 3, 5, 10, 20])
@pytest.mark.parametrize("name", ["dense", "sparse", "tied", "flat"])
def test_ts_rank_matches_legacy(panels, name, w):
    """``ts_rank`` 逐位一致。

    **分母是窗口内有效值个数**，不是窗口长度 —— 有 NaN 的窗口秩可以等于 1。
    并列时 ``(less + (eq+1)/2)/n_valid`` 的平均秩语义也必须保住。
    """
    x, _ = panels[name]
    got = ops.ts_rank(x, w).to_numpy(dtype=float)
    expected = _legacy_rolling(x, w, _legacy_pct_rank_last)
    np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("w", [2, 3, 5, 10, 20])
@pytest.mark.parametrize("name", ["dense", "sparse", "tied", "flat"])
def test_ts_argmax_matches_legacy(panels, name, w):
    """``ts_argmax`` 逐位一致（``0`` = 今天，``w-1`` = 最早）。"""
    x, _ = panels[name]
    got = ops.ts_argmax(x, w).to_numpy(dtype=float)
    expected = _legacy_rolling(x, w, lambda v: _legacy_arg_last(v, want_max=True))
    np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("w", [2, 3, 5, 10])
@pytest.mark.parametrize("name", ["dense", "sparse", "tied", "flat"])
def test_ts_argmin_matches_legacy(panels, name, w):
    """``ts_argmin`` 逐位一致。"""
    x, _ = panels[name]
    got = ops.ts_argmin(x, w).to_numpy(dtype=float)
    expected = _legacy_rolling(x, w, lambda v: _legacy_arg_last(v, want_max=False))
    np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("w", [2, 3, 5, 10, 20])
@pytest.mark.parametrize("name", ["dense", "sparse", "flat"])
def test_decay_linear_matches_legacy(panels, name, w):
    """``decay_linear`` 逐位一致。

    这条特别容易踩：写成 ``windows @ weights``（BLAS 点积）会差 1e-16，
    而下游 ``rank`` 会把两个几乎相等的值排出不同名次。
    """
    x, _ = panels[name]
    got = ops.decay_linear(x, w).to_numpy(dtype=float)
    expected = _legacy_rolling(x, w, lambda v: _legacy_decay(v, w))
    np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("w", [2, 3, 5, 10])
def test_ts_product_matches_legacy(panels, w):
    """``ts_product`` 与 ``rolling(w).apply(np.prod)`` 逐位一致。"""
    x, _ = panels["dense"]
    got = ops.ts_product(x, w).to_numpy(dtype=float)
    expected = x.rolling(w).apply(np.prod, raw=True).to_numpy(dtype=float)
    np.testing.assert_array_equal(got, expected)


# ===========================================================================
# 语义边界（与实现无关，锁住「这套语义本身」）
# ===========================================================================


def test_partial_window_is_nan_not_prefix_value():
    """**窗口不完整时是 NaN** —— 不是「用已有数据先算一个」。

    pandas 的 ``min_periods=1`` 会给前 ``w-1`` 行也算出值，旧项目那里是 NaN。
    写成后者会让 alpha 的前几行凭空多出信号。
    """
    x = pd.DataFrame({"a": np.arange(10, dtype=float)})
    out = ops.ts_rank(x, 4).to_numpy(dtype=float)
    assert np.isnan(out[:3]).all(), "前 3 行必须是 NaN"
    assert np.isfinite(out[3:]).all()


def test_nan_inside_window_still_computes():
    """**窗口内含 NaN 仍要算出值** —— 这是与 ``rolling.apply`` 默认行为的分歧点。

    pandas 的 ``rolling(w).apply`` 默认「含 NaN 即 NaN」，实测会少算 24 个格子。
    """
    x = pd.DataFrame({"a": [1.0, np.nan, 3.0, 4.0, 5.0, 6.0]})
    out = ops.ts_argmax(x, 4).to_numpy(dtype=float)
    assert np.isfinite(out[3]), "窗口 [1, nan, 3, 4] 应算出值"


def test_all_nan_window_is_nan():
    """全 NaN 窗口返回 NaN，不抛异常。"""
    x = pd.DataFrame({"a": [np.nan] * 8})
    assert np.isnan(ops.ts_rank(x, 3).to_numpy(dtype=float)).all()
    assert np.isnan(ops.ts_argmax(x, 3).to_numpy(dtype=float)).all()
    assert np.isnan(ops.correlation(x, x, 3).to_numpy(dtype=float)).all()


def test_ts_rank_denominator_is_valid_count():
    """``ts_rank`` 的分母是**有效值个数**：只剩 1 个有效值时秩为 1.0。"""
    x = pd.DataFrame({"a": [np.nan, np.nan, np.nan, 5.0]})
    out = ops.ts_rank(x, 4).to_numpy(dtype=float)
    assert out[3] == pytest.approx(1.0)


def test_argmax_returns_days_ago_not_one_based():
    """``ts_argmax`` 是**距今天数**（``0`` = 今天），不是 1-based 位置。"""
    x = pd.DataFrame({"a": [1.0, 2.0, 3.0, 9.0, 5.0]})
    out = ops.ts_argmax(x, 4).to_numpy(dtype=float)
    # 第 3 行窗口 [1,2,3,9]：最大值 9 在窗口末位 -> 距今 0 天
    assert out[3] == pytest.approx(0.0)


def test_decay_linear_weights_recent_more():
    """线性衰减：最近的点权重最大。"""
    x = pd.DataFrame({"a": [1.0, 1.0, 1.0, 10.0]})
    got = ops.decay_linear(x, 4).to_numpy(dtype=float)[3]
    # 权重 1,2,3,4 -> (1*1+1*2+1*3+10*4) / 10 = 4.6
    assert got == pytest.approx(4.6)
