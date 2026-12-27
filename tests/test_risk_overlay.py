"""组合级风险覆盖层：波动率目标 + 渐进式回撤降仓。

重点覆盖三件最容易出错、且后果最严重的事：

* **无未来函数** —— 篡改未来收益不能改变过去的敞口；
* **回撤降仓不清仓 + 有滞后恢复** —— 直接归零是旧项目最差的一档；
* **调仓计成本** —— 不加成本会把「降仓」误判成稳赚。
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from quant1.engine import risk_overlay as ro


def _rand_returns(n: int = 300, seed: int = 7, mu: float = 0.0004, sigma: float = 0.01) -> pd.Series:
    rng = np.random.default_rng(seed)
    return pd.Series(rng.normal(mu, sigma, n))


# --------------------------------------------------------------------------
# 已实现波动率
# --------------------------------------------------------------------------


def test_realized_vol_matches_manual() -> None:
    """与 pandas 滚动样本标准差 * sqrt(244) 逐点一致，前 lookback-1 个为 NaN。"""
    r = _rand_returns(200, seed=0)
    v = ro.realized_vol(r, 20)
    manual = r.rolling(20, min_periods=20).std(ddof=1) * math.sqrt(244)
    pd.testing.assert_series_equal(v, manual, check_names=False)
    assert v.iloc[:19].isna().all()
    assert math.isfinite(v.iloc[-1])


def test_realized_vol_rejects_bad_lookback() -> None:
    """lookback < 2 直接报错（否则 std 无意义）。"""
    with pytest.raises(ValueError):
        ro.realized_vol(_rand_returns(50), 1)


# --------------------------------------------------------------------------
# 波动率目标
# --------------------------------------------------------------------------


def test_vol_target_lowers_exposure_when_vol_rises() -> None:
    """高波动段的平均敞口应显著低于低波动段。"""
    rng = np.random.default_rng(1)
    low = rng.normal(0, 0.005, 200)
    high = rng.normal(0, 0.02, 200)
    r = pd.Series(np.concatenate([low, high]))
    e = ro.vol_target_exposure(r, 0.10, lookback=40, cap=1.0, lag=0)
    assert e.iloc[240:].mean() < e.iloc[40:200].mean()


def test_vol_target_respects_cap_and_floor() -> None:
    """敞口恒在 [floor, cap] 内。"""
    r = _rand_returns(400, sigma=0.02)
    e = ro.vol_target_exposure(r, 0.10, lookback=40, cap=0.9, floor=0.2, lag=0)
    assert e.max() <= 0.9 + 1e-12
    assert e.min() >= 0.2 - 1e-12


def test_vol_target_warmup_is_full_exposure() -> None:
    """预热期（波动不可算）给 cap，而不是 0（0 会凭空空仓）。"""
    r = _rand_returns(200)
    e = ro.vol_target_exposure(r, 0.10, lookback=50, cap=0.8, lag=1)
    assert (e.iloc[:50] == 0.8).all()


def test_vol_target_no_lookahead() -> None:
    """篡改第 k 天之后的收益，前 k 天的敞口必须一字不变。"""
    r = _rand_returns(300, seed=3)
    e1 = ro.vol_target_exposure(r, 0.12, lookback=50, lag=1)
    r2 = r.copy()
    k = 150
    r2.iloc[k:] = r2.iloc[k:] * 10.0 + 0.05  # 未来剧烈变化
    e2 = ro.vol_target_exposure(r2, 0.12, lookback=50, lag=1)
    assert np.allclose(e1.iloc[:k].to_numpy(), e2.iloc[:k].to_numpy())


# --------------------------------------------------------------------------
# 回撤降仓
# --------------------------------------------------------------------------


def test_drawdown_tiers_mapping() -> None:
    """回撤每越过一档，敞口取对应的递减档位。"""
    # 峰 120，回撤到 -6% / -12% / -18%
    nav = pd.Series([100.0, 110.0, 120.0, 112.8, 105.6, 98.4])
    e = ro.drawdown_exposure(nav, lag=0)
    assert e.iloc[0] == 1.0 and e.iloc[1] == 1.0 and e.iloc[2] == 1.0
    assert e.iloc[3] == pytest.approx(0.85)  # -6%  -> 第一档
    assert e.iloc[4] == pytest.approx(0.65)  # -12% -> 第二档
    assert e.iloc[5] == pytest.approx(0.45)  # -18% -> 第三档


def test_drawdown_never_fully_cashes_out() -> None:
    """再深的回撤也保留下限敞口（>0），绝不清仓。"""
    nav = pd.Series([100.0, 60.0])  # -40%
    e = ro.drawdown_exposure(nav, lag=0)
    assert e.iloc[-1] == pytest.approx(0.45)
    assert e.iloc[-1] > 0.0


def test_drawdown_hysteresis_requires_recovery() -> None:
    """降档后可小幅回升但不加仓；只有收窄到阈值-recover 以内才加回。"""
    # 峰 100：-8% 降第一档；回到 -4% 仍在带宽外 -> 保持 0.85；回到 -3% 才回 1.0
    nav = pd.Series([100.0, 92.0, 96.0, 97.0])
    e = ro.drawdown_exposure(nav, recover=0.02, lag=0)
    assert e.iloc[0] == 1.0
    assert e.iloc[1] == pytest.approx(0.85)  # -8% 降档
    assert e.iloc[2] == pytest.approx(0.85)  # -4%：5%-2%=3%，4% 还在外面 -> 不加
    assert e.iloc[3] == pytest.approx(1.0)  # -3% <= 3% -> 加回


def test_drawdown_no_lookahead() -> None:
    """篡改未来净值，不改变历史敞口。"""
    rng = np.random.default_rng(5)
    nav = pd.Series(100 * np.cumprod(1 + rng.normal(0.0005, 0.01, 300)))
    e1 = ro.drawdown_exposure(nav, lag=1)
    nav2 = nav.copy()
    k = 150
    nav2.iloc[k:] = nav2.iloc[k:] * 0.5
    e2 = ro.drawdown_exposure(nav2, lag=1)
    assert np.allclose(e1.iloc[:k].to_numpy(), e2.iloc[:k].to_numpy())


def test_drawdown_rejects_non_ascending_tiers() -> None:
    """档位阈值必须升序，否则报错（乱序会静默按错档位）。"""
    nav = pd.Series([100.0, 90.0])
    with pytest.raises(ValueError):
        ro.drawdown_exposure(nav, tiers=((0.10, 0.6), (0.05, 0.8)))


# --------------------------------------------------------------------------
# 合成 / 应用 / 汇总
# --------------------------------------------------------------------------


def test_combine_exposures_takes_min_and_clips() -> None:
    """多条约束取最小，再裁剪到 [floor, cap]。"""
    a = pd.Series([1.0, 0.8, 0.6])
    b = pd.Series([0.9, 0.9, 0.5])
    c = ro.combine_exposures(a, b, cap=1.0, floor=0.0)
    assert list(c) == pytest.approx([0.9, 0.8, 0.5])


def test_combine_exposures_empty() -> None:
    """没有输入时返回空 Series，不抛异常。"""
    assert ro.combine_exposures().empty


def test_apply_exposure_scales_without_cost() -> None:
    """无成本时净收益 = 敞口 * 收益。"""
    r = pd.Series([0.01, -0.02, 0.03])
    e = pd.Series([1.0, 0.5, 0.5])
    out = ro.apply_exposure(r, e, cost_bps=0.0)
    assert list(out) == pytest.approx([0.01, -0.01, 0.015])


def test_apply_exposure_charges_cost_on_turnover() -> None:
    """敞口变化的那一天要被扣成本；不变时为 0。"""
    r = pd.Series([0.0, 0.0, 0.0])
    e = pd.Series([1.0, 0.5, 0.5])
    out = ro.apply_exposure(r, e, cost_bps=10.0)
    assert out.iloc[0] == pytest.approx(0.0)
    assert out.iloc[1] == pytest.approx(-0.5 * 10.0 / 1e4)  # 换手 0.5 * 10bp
    assert out.iloc[2] == pytest.approx(0.0)


def test_overlay_summary_reports_both_and_deltas() -> None:
    """summary 同时给出原始/覆盖后指标、平均敞口与差值，且数值有限。"""
    r = _rand_returns(400, sigma=0.012)
    params = ro.OverlayParams(target_vol=0.08, vol_lookback=40, cost_bps=5.0)
    adj = params.apply(r)
    exposure = params.build_exposure(r)
    s = ro.overlay_summary(r, adj, exposure=exposure)
    for key in (
        "base_cagr",
        "base_sharpe",
        "overlay_cagr",
        "overlay_sharpe",
        "avg_exposure",
        "total_turnover",
        "est_cost",
        "sharpe_delta",
        "max_dd_delta",
    ):
        assert key in s
    assert 0.0 < s["avg_exposure"] <= 1.0
    assert math.isfinite(s["sharpe_delta"])


def test_overlay_params_default_is_vol_only() -> None:
    """默认不启用回撤层（dd_tiers=None）——回撤降仓必须显式打开。"""
    assert ro.OverlayParams().dd_tiers is None


def test_overlay_params_dd_requires_nav() -> None:
    """开了回撤层但没传 nav，必须报错而不是静默跳过。"""
    params = ro.OverlayParams(target_vol=None, dd_tiers=ro.DEFAULT_DD_TIERS)
    with pytest.raises(ValueError):
        params.build_exposure(_rand_returns(100))


def test_public_exports_from_engine_package() -> None:
    """关键符号能从 ``quant1.engine`` 直接导入（__init__ 已导出）。"""
    import quant1.engine as eng

    for name in ("OverlayParams", "vol_target_exposure", "drawdown_exposure", "overlay_summary"):
        assert hasattr(eng, name)
