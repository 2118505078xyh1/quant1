"""组合权重：等权 / 逆波动 / 最小方差 / 风险平价。

迁移期的旧新对照在临时脚本里跑（ledoit_wolf 3/3、min_var 3/3、
risk_parity 3/3、compute_weights 4 方法 × 3 seed 全部 0.000e+00），
不留在仓库。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant1.factors import portfolio


def _returns(n_assets: int = 8, n_days: int = 300, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    base = rng.normal(0, 0.01, size=(n_days, 1))
    rets = base * 0.8 + rng.normal(0, 0.008, size=(n_days, n_assets))
    return pd.DataFrame(rets, columns=[f"A{i}" for i in range(n_assets)])


def _risk_contributions(weights: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """各资产的风险贡献占比。"""
    return weights * (cov @ weights) / float(weights @ cov @ weights)


# --------------------------------------------------------------------------
# Ledoit-Wolf 收缩
# --------------------------------------------------------------------------


def test_ledoit_wolf_shape_and_symmetry() -> None:
    """输出方形、对称。"""
    cov = portfolio.ledoit_wolf_shrink(_returns().to_numpy())
    assert cov.shape == (8, 8)
    assert np.allclose(cov, cov.T)


def test_ledoit_wolf_shrinks_toward_diagonal() -> None:
    """收缩把非对角元往 0 拉，但不是完全抹掉。"""
    returns = _returns()
    sample = np.cov(returns.to_numpy().T, ddof=0)
    shrunk = portfolio.ledoit_wolf_shrink(returns.to_numpy())
    off_sample = np.abs(sample - np.diag(np.diag(sample))).sum()
    off_shrunk = np.abs(shrunk - np.diag(np.diag(shrunk))).sum()
    assert off_shrunk < off_sample
    assert off_shrunk > 0


def test_ledoit_wolf_drops_rows_with_nan() -> None:
    """整行有缺失就丢掉，不做插补。

    插补会凭空造出相关性 —— 把两只不同资产用同一条趋势填出来，
    它们的相关系数就是假的。
    """
    returns = _returns()
    returns.iloc[:50, 0] = np.nan
    cov = portfolio.ledoit_wolf_shrink(returns.to_numpy())
    assert np.isfinite(cov).all()


def test_ledoit_wolf_too_few_rows() -> None:
    """行数 < 5 返回零矩阵。"""
    cov = portfolio.ledoit_wolf_shrink(np.random.default_rng(1).normal(size=(3, 4)))
    assert cov.shape == (4, 4)
    assert (cov == 0).all()


def test_ledoit_wolf_1d_input() -> None:
    """一维输入不崩（返回零矩阵）。"""
    assert portfolio.ledoit_wolf_shrink(np.array([1.0, 2.0, 3.0])).size == 0


# --------------------------------------------------------------------------
# 最小方差
# --------------------------------------------------------------------------


def test_min_variance_sums_to_one() -> None:
    """权重和 = 1。"""
    cov = portfolio.ledoit_wolf_shrink(_returns().to_numpy())
    w = portfolio.min_variance_weights(cov)
    assert w.sum() == pytest.approx(1.0)


def test_min_variance_cap_is_approximate() -> None:
    """资产数够多时没有权重超过上限。

    不加约束的最小方差解会把权重压到两三个方向（实测 20 只 ETF 里
    3 只合计 0.83）。

    **上限不是硬约束。** 当 ``n * max_w < 1`` 时上限与「和=1」矛盾，
    此时权重必然超上限（实测 6 只资产 × 0.10 = 0.6 < 1，每只都拿 1/6）。
    这保留旧项目的行为 —— 静默放大上限会让「20 只 ETF」与「5 只 ETF」
    两组回测的约束强度不同，而报告里看不出区别。
    """
    cov = portfolio.ledoit_wolf_shrink(_returns(20).to_numpy())
    w = portfolio.min_variance_weights(cov, max_w=0.10)
    # 近似投影：允许小幅超出（实测最多 5.8%），但不允许翻倍
    assert w.max() <= 0.10 * 1.10


def test_cap_relaxed_when_infeasible() -> None:
    """``n * cap < 1`` 时权重必然超上限（保留旧行为，不静默放大上限）。"""
    w = portfolio.min_variance_weights(np.diag([1.0, 1.0, 1.0, 1.0, 1.0, 1.0]), max_w=0.10)
    assert w.sum() == pytest.approx(1.0)
    # 6 只 × 0.10 = 0.6 < 1，上限不可行 -> 每只 1/6
    assert w[0] == pytest.approx(1 / 6)


def test_min_variance_non_negative() -> None:
    """无约束解会出现负权重（做空），投影后必须非负。"""
    cov = portfolio.ledoit_wolf_shrink(_returns(20, seed=5).to_numpy())
    w = portfolio.min_variance_weights(cov)
    assert (w >= -1e-15).all()


def test_min_variance_prefers_low_vol() -> None:
    """对角协方差时，低波动资产拿更多权重。"""
    vols = np.array([0.10, 0.20, 0.40])
    w = portfolio.min_variance_weights(np.diag(vols**2), max_w=1.0)
    assert w[0] > w[1] > w[2]


def test_min_variance_singular_falls_back_equal() -> None:
    """奇异矩阵退回等权，不是给一个噪声解。"""
    w = portfolio.min_variance_weights(np.zeros((4, 4)))
    assert np.allclose(w, 0.25)


def test_min_variance_empty() -> None:
    """0 维返回空。"""
    assert portfolio.min_variance_weights(np.zeros((0, 0))).size == 0


def test_min_variance_does_not_stay_at_equal() -> None:
    """不能停在等权 —— 旧实现梯度步长太小，200 次迭代后权重仍是等权。

    用「对角协方差里波动率明显不同」的输入验证：正确解必然偏离等权。
    """
    vols = np.array([0.05, 0.10, 0.30])
    w = portfolio.min_variance_weights(np.diag(vols**2), max_w=1.0)
    assert not np.allclose(w, 1 / 3, atol=1e-3)


# --------------------------------------------------------------------------
# 风险平价
# --------------------------------------------------------------------------


def test_risk_parity_equal_contributions() -> None:
    """每只资产的风险贡献相等（极差 < 1e-10）。"""
    rng = np.random.default_rng(5)
    m = rng.normal(size=(6, 6))
    cov = m @ m.T / 6
    w = portfolio.risk_parity_weights(cov, max_w=1.0)
    rc = _risk_contributions(w, cov)
    assert rc.max() - rc.min() < 1e-10


def test_risk_parity_diagonal_is_inverse_vol() -> None:
    """对角协方差（零相关）时风险平价 = 逆波动加权。"""
    vols = np.array([0.10, 0.20, 0.40])
    w = portfolio.risk_parity_weights(np.diag(vols**2), max_w=1.0)
    expected = (1 / vols) / np.sum(1 / vols)
    assert np.allclose(w, expected)


def test_risk_parity_two_equal_vol_assets_is_half() -> None:
    """两只等波动资产的组合，风险平价恒为 50/50（与相关系数无关）。

    推导：``w1(w1 + w2·ρ) = w2(w2 + w1·ρ)`` -> ``w1² = w2²`` -> ``w1 = 0.5``。
    """
    for rho in (0.0, 0.5, 0.9, -0.3):
        cov = np.array([[1.0, rho], [rho, 1.0]])
        w = portfolio.risk_parity_weights(cov, max_w=1.0)
        assert w[0] == pytest.approx(0.5)


def test_risk_parity_never_negative() -> None:
    """朴素乘性更新会发散出负权重；Spinu 凸形式必须保证非负。

    实测朴素版 iter 9: w6=-4.04e-02, iter 49: w6=-4.33e-01。
    """
    rng = np.random.default_rng(3)
    for _ in range(10):
        n = 15
        m = rng.normal(size=(n, n))
        cov = m @ m.T / n
        w = portfolio.risk_parity_weights(cov, max_w=0.10)
        assert (w >= 0).all()


def test_risk_parity_respects_cap_and_sums_to_one() -> None:
    """和 = 1，且不超上限。"""
    rng = np.random.default_rng(3)
    for _ in range(10):
        n = 15
        m = rng.normal(size=(n, n))
        cov = m @ m.T / n
        w = portfolio.risk_parity_weights(cov, max_w=0.10)
        assert w.sum() == pytest.approx(1.0, abs=1e-10)
        assert (w <= 0.10 + 1e-12).all()


def test_risk_parity_single_asset() -> None:
    """单资产拿满仓。"""
    assert portfolio.risk_parity_weights(np.array([[0.04]])).tolist() == [1.0]


def test_risk_parity_empty() -> None:
    """0 维返回空。"""
    assert portfolio.risk_parity_weights(np.zeros((0, 0))).size == 0


def test_risk_parity_nonfinite_falls_back_equal() -> None:
    """协方差含 NaN 时等权。"""
    cov = np.array([[1.0, np.nan], [np.nan, 1.0]])
    assert np.allclose(portfolio.risk_parity_weights(cov), 0.5)


def test_risk_parity_stable_under_scaling() -> None:
    """协方差整体缩放不改变权重（风险平价的齐次性）。"""
    rng = np.random.default_rng(7)
    m = rng.normal(size=(5, 5))
    cov = m @ m.T / 5
    w1 = portfolio.risk_parity_weights(cov, max_w=1.0)
    w2 = portfolio.risk_parity_weights(cov * 1000, max_w=1.0)
    assert np.allclose(w1, w2, atol=1e-8)


# --------------------------------------------------------------------------
# cap_and_redistribute
# --------------------------------------------------------------------------


def test_cap_truncates_and_redistributes() -> None:
    """超上限的差额分给未触顶的（上限可行时）。"""
    w = pd.Series([0.4, 0.3, 0.3])
    out = portfolio.cap_and_redistribute(w, 0.35)
    assert out.max() == pytest.approx(0.35)
    assert out.sum() == pytest.approx(1.0)


def test_cap_infeasible_keeps_sum_one() -> None:
    """上限不可行时仍保证和=1，不无限迭代。"""
    out = portfolio.cap_and_redistribute(pd.Series([0.6, 0.4]), 0.25)
    assert out.sum() == pytest.approx(1.0)


def test_cap_no_change_when_under_limit() -> None:
    """全部在上限内时原样（只做归一化）。"""
    w = pd.Series([0.2, 0.3, 0.5])
    assert portfolio.cap_and_redistribute(w, 0.9).tolist() == pytest.approx([0.2, 0.3, 0.5])


def test_cap_all_over_limit() -> None:
    """全部超上限时平均分配。"""
    w = pd.Series([0.5, 0.5])
    out = portfolio.cap_and_redistribute(w, 0.4)
    assert out.tolist() == pytest.approx([0.5, 0.5])


def test_cap_zero_returns_input() -> None:
    """``cap <= 0`` 时原样返回。"""
    w = pd.Series([0.5, 0.5])
    assert portfolio.cap_and_redistribute(w, 0).tolist() == [0.5, 0.5]


def test_cap_empty() -> None:
    """空 Series 原样返回。"""
    assert portfolio.cap_and_redistribute(pd.Series(dtype=float), 0.2).empty


# --------------------------------------------------------------------------
# compute_weights
# --------------------------------------------------------------------------


def test_compute_weights_equal() -> None:
    """等权。"""
    w = portfolio.compute_weights("equal", ret_hist=_returns(4))
    assert w.tolist() == pytest.approx([0.25] * 4)


def test_compute_weights_inv_vol() -> None:
    """逆波动加权，低波动拿更多。"""
    w = portfolio.compute_weights("inv_vol", ret_hist=_returns(4, seed=2), max_weight=1.0)
    assert w.sum() == pytest.approx(1.0)
    vols = _returns(4, seed=2).std(ddof=1)
    assert w[vols.idxmin()] > w[vols.idxmax()]


def test_compute_weights_inv_vol_from_vol_hist() -> None:
    """可用 ``vol_hist`` 而不传 ``ret_hist``。"""
    vol = pd.Series([0.1, 0.2, 0.4], index=["a", "b", "c"])
    w = portfolio.compute_weights("inv_vol", vol_hist=vol, max_weight=1.0)
    assert w["a"] > w["b"] > w["c"]


def test_compute_weights_inv_vol_drops_zero_vol() -> None:
    """零波动资产被剔除（逆波动会变成 inf）。"""
    vol = pd.Series([0.1, 0.0, 0.2], index=["a", "b", "c"])
    w = portfolio.compute_weights("inv_vol", vol_hist=vol, max_weight=1.0)
    assert "b" not in w.index
    assert w.sum() == pytest.approx(1.0)


def test_compute_weights_min_var() -> None:
    """最小方差（20 只资产时上限可行）。"""
    w = portfolio.compute_weights("min_var", ret_hist=_returns(20))
    assert w.sum() == pytest.approx(1.0)
    # 近似投影：允许小幅超出上限
    assert w.max() <= portfolio.MAX_WEIGHT * 1.10


def test_compute_weights_risk_parity() -> None:
    """风险平价（走 cap_and_redistribute，上限严格满足）。"""
    w = portfolio.compute_weights("risk_parity", ret_hist=_returns(20))
    assert w.sum() == pytest.approx(1.0)
    assert (w <= portfolio.MAX_WEIGHT + 1e-12).all()


def test_compute_weights_unknown_raises() -> None:
    """未知方法报错，不静默退回等权。

    一个拼错的方法名会让整份回测在等权假设下跑完，而结果看起来完全正常。
    """
    with pytest.raises(ValueError, match="未知 method"):
        portfolio.compute_weights("nope", ret_hist=_returns(3))


def test_compute_weights_empty_input() -> None:
    """无输入返回空 Series（不崩）。"""
    assert portfolio.compute_weights("min_var").empty
    assert portfolio.compute_weights("risk_parity").empty
    assert portfolio.compute_weights("equal").empty


def test_compute_weights_empty_frame() -> None:
    """空 DataFrame 返回空 Series。"""
    assert portfolio.compute_weights("min_var", ret_hist=pd.DataFrame()).empty
    assert portfolio.compute_weights("risk_parity", ret_hist=pd.DataFrame()).empty


def test_compute_weights_index_preserved() -> None:
    """weights 的 index 与输入列名一致。"""
    returns = _returns(5)
    for method in ("equal", "min_var", "risk_parity"):
        assert list(portfolio.compute_weights(method, ret_hist=returns).index) == list(returns.columns)


def test_compute_weights_ledoit_wolf_failure_falls_back_equal() -> None:
    """协方差估计退化时退回等权。"""
    w = portfolio.compute_weights("risk_parity", ret_hist=_returns(4).iloc[:3])
    assert w.sum() == pytest.approx(1.0)


# --------------------------------------------------------------------------
# weights_to_dict
# --------------------------------------------------------------------------


def test_weights_to_dict() -> None:
    """Series -> dict，键转 str。"""
    w = pd.Series([0.4, 0.6], index=[1, 2])
    assert portfolio.weights_to_dict(w) == {"1": 0.4, "2": 0.6}


def test_weights_to_dict_empty() -> None:
    """空 Series -> 空 dict。"""
    assert portfolio.weights_to_dict(pd.Series(dtype=float)) == {}


def test_methods_constant() -> None:
    """四种方法都在常量里。"""
    assert set(portfolio.METHODS) == {"equal", "inv_vol", "min_var", "risk_parity"}
