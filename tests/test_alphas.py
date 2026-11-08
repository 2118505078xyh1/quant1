"""101 Formulaic Alphas 与算子层测试。

**核心约束**：与旧项目 ``formula_alphas`` 逐位一致 —— 已用 101 个因子
全量验证。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant1.factors import alphas, ops


def _wide(n_days=120, n_codes=20, seed=7):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=n_days)
    cols = [f"{i:06d}" for i in range(n_codes)]
    close = pd.DataFrame(np.cumprod(1 + rng.normal(0, 0.02, (n_days, n_codes)), axis=0) * 20, index=idx, columns=cols)
    open_ = close.shift(1).fillna(close.iloc[0])
    high = np.maximum(open_, close) * 1.005
    low = np.minimum(open_, close) * 0.995
    volume = pd.DataFrame(rng.integers(100_000, 1_000_000, (n_days, n_codes)).astype(float), index=idx, columns=cols)
    value = volume * close
    industry = pd.Series({c: float((i % 5) + 1) for i, c in enumerate(cols)})
    return dict(close=close, open_=open_, high=high, low=low, volume=volume, value=value, industry=industry)


def _panel(**kwargs):
    return alphas.AlphaPanel.from_wide(**{**_wide(), **kwargs})


# ===========================================================================
# 算子：语义
# ===========================================================================


class TestOpsWindow:
    @pytest.mark.parametrize(("d", "expected"), [(20, 20), (4.16783, 4), (0.5, 1), (0.0, 1), (8.999, 8)])
    def test_floor_at_least_one(self, d, expected):
        assert ops.window(d) == expected


class TestOpsRank:
    def test_percentile_0_to_1(self):
        """``rank`` 是分位秩（0~1），不是 1..N —— 常数项 ``-0.5`` 才量纲合理。"""
        frame = pd.DataFrame([[1.0, 2.0, 3.0, 4.0]])
        out = ops.rank(frame)
        assert out.iloc[0].tolist() == [0.25, 0.5, 0.75, 1.0]

    def test_inf_treated_as_missing(self):
        """**关键**：inf 必须当缺失。实测 Alpha#84 会溢出 308 个 inf，
        若不清掉会被排成第 1 名，分位最大值达 1.0188 > 1。"""
        frame = pd.DataFrame([[1.0, 2.0, np.inf, 3.0]])
        out = ops.rank(frame)
        assert np.isnan(out.iloc[0, 2])
        assert out.iloc[0, 3] == 1.0, "3.0 应是最大的有效值"

    def test_never_exceeds_one(self):
        rng = np.random.default_rng(0)
        frame = pd.DataFrame(rng.normal(0, 1e300, (20, 30)))
        out = ops.rank(frame)
        assert out.max().max() <= 1.0 + 1e-12

    def test_nan_stays_nan(self):
        frame = pd.DataFrame([[1.0, np.nan, 3.0]])
        out = ops.rank(frame)
        assert np.isnan(out.iloc[0, 1])


class TestOpsScale:
    def test_abs_sum_equals_a(self):
        frame = pd.DataFrame([[-2.0, 1.0, 3.0]])
        out = ops.scale(frame, a=2.0)
        assert out.abs().sum(axis=1).iloc[0] == pytest.approx(2.0)

    def test_all_zero_row_gives_nan(self):
        frame = pd.DataFrame([[0.0, 0.0]])
        assert ops.scale(frame).isna().all().all()


class TestOpsSafeDiv:
    def test_zero_denominator_is_nan(self):
        """**关键**：分母 0 必须 NaN，不能 inf —— inf 会污染 rank。"""
        a = pd.DataFrame([[1.0, 2.0, 3.0]])
        b = pd.DataFrame([[0.0, 2.0, np.inf]])
        out = ops.safe_div(a, b)
        assert np.isnan(out.iloc[0, 0])
        assert out.iloc[0, 1] == 1.0
        assert np.isnan(out.iloc[0, 2])

    def test_tiny_denominator_is_nan(self):
        a = pd.DataFrame([[1.0]])
        b = pd.DataFrame([[1e-20]])
        assert np.isnan(ops.safe_div(a, b).iloc[0, 0])


class TestOpsSignedPower:
    def test_basic(self):
        frame = pd.DataFrame([[-2.0, 2.0, 0.0]])
        out = ops.signed_power(frame, 2.0)
        assert out.iloc[0, 0] == pytest.approx(-4.0)
        assert out.iloc[0, 1] == pytest.approx(4.0)
        assert out.iloc[0, 2] == pytest.approx(0.0)

    def test_overflow_becomes_nan(self):
        """**关键**：Alpha#84 的指数达 ±6800，直接算会溢出 inf；
        inf 会被 rank 当有效值排第 1 名。必须在对数域算并转 NaN。"""
        frame = pd.DataFrame([[2.0]])
        out = ops.signed_power(frame, 6800.0)
        assert np.isnan(out.iloc[0, 0]), "溢出应转 NaN"

    def test_panel_exponent(self):
        frame = pd.DataFrame([[2.0, 4.0]])
        exp = pd.DataFrame([[2.0, 0.5]])
        out = ops.signed_power(frame, exp)
        assert out.iloc[0, 0] == pytest.approx(4.0)
        assert out.iloc[0, 1] == pytest.approx(2.0)


class TestOpsTsArgmax:
    def test_zero_means_today(self):
        """``0`` = 今天，``w-1`` = 最早 —— 不是 1-based 位置。"""
        frame = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0]})
        out = ops.ts_argmax(frame, 4)
        assert out.iloc[-1, 0] == 0.0, "最大值在今天"

    def test_earliest_gives_w_minus_one(self):
        frame = pd.DataFrame({"a": [4.0, 1.0, 2.0, 3.0]})
        out = ops.ts_argmax(frame, 4)
        assert out.iloc[-1, 0] == 3.0, "最大值在 3 天前"

    def test_first_w_minus_1_rows_nan(self):
        frame = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0]})
        out = ops.ts_argmax(frame, 3)
        assert out.iloc[:2, 0].isna().all()

    def test_nan_in_window_skipped(self):
        """**关键**：窗口含 NaN 仍要算（旧版 numba 用 nanargmax）。

        pandas 默认「含 NaN 即 NaN」会让 24 个格子变 NaN，与旧项目不一致。
        """
        frame = pd.DataFrame({"a": [1.0, np.nan, 3.0, 2.0]})
        out = ops.ts_argmax(frame, 4)
        assert out.iloc[-1, 0] == 1.0, "3.0 在 1 天前（跳过 NaN）"


class TestOpsTsRank:
    def test_matches_pct_position_of_last(self):
        frame = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0]})
        out = ops.ts_rank(frame, 4)
        assert out.iloc[-1, 0] == pytest.approx(1.0)

    def test_nan_in_window_computes(self):
        frame = pd.DataFrame({"a": [1.0, np.nan, 3.0, 2.0]})
        out = ops.ts_rank(frame, 4)
        assert not np.isnan(out.iloc[-1, 0])


class TestOpsDecayLinear:
    def test_weights_favor_recent(self):
        frame = pd.DataFrame({"a": [0.0, 0.0, 0.0, 10.0]})
        out = ops.decay_linear(frame, 4)
        # 权重 1,2,3,4 -> 4*10/10 = 4.0
        assert out.iloc[-1, 0] == pytest.approx(4.0)

    def test_requires_half_valid_points(self):
        """**关键**：有效点 < w//2 时返回 NaN。

        严格版（有 NaN 就 NaN）会让长窗口因子几乎全空 —— 实测 Alpha#97
        （窗口 20.45 天）覆盖率只有 5.26%。
        """
        frame = pd.DataFrame({"a": [np.nan, np.nan, np.nan, np.nan, 10.0]})
        out = ops.decay_linear(frame, 5)
        assert np.isnan(out.iloc[-1, 0]), "5 窗口只有 1 个有效点 -> NaN"

    def test_half_valid_passes(self):
        frame = pd.DataFrame({"a": [np.nan, np.nan, 3.0, np.nan, 10.0]})
        out = ops.decay_linear(frame, 5)
        assert not np.isnan(out.iloc[-1, 0])


class TestOpsCorrelation:
    def test_perfect_positive(self):
        x = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0, 5.0]})
        out = ops.correlation(x, x * 2, 5)
        assert out.iloc[-1, 0] == pytest.approx(1.0)

    def test_perfect_negative(self):
        x = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0, 5.0]})
        out = ops.correlation(x, -x, 5)
        assert out.iloc[-1, 0] == pytest.approx(-1.0)

    def test_constant_series_gives_nan(self):
        x = pd.DataFrame({"a": [1.0, 1.0, 1.0, 1.0]})
        out = ops.correlation(x, x, 4)
        assert np.isnan(out.iloc[-1, 0])

    def test_pairwise_nan_deletion(self):
        x = pd.DataFrame({"a": [1.0, np.nan, 3.0, 4.0, 5.0]})
        out = ops.correlation(x, x, 5)
        assert not np.isnan(out.iloc[-1, 0])


class TestOpsIndNeutralize:
    def test_group_mean_is_zero(self):
        frame = pd.DataFrame([[1.0, 2.0, 3.0, 6.0]])
        industry = pd.Series({"0": 1, "1": 1, "2": 2, "3": 2}, index=["0", "1", "2", "3"])
        frame = frame.rename(columns={0: "0", 1: "1", 2: "2", 3: "3"})
        out = ops.indneutralize(frame, industry)
        assert out.iloc[0, 0] == pytest.approx(-0.5)
        assert out.iloc[0, 1] == pytest.approx(0.5)
        assert out.iloc[0, 0] + out.iloc[0, 1] == pytest.approx(0.0)

    def test_missing_industry_own_group(self):
        """行业缺失的股票自成一组，不丢弃 —— 丢弃等于给了它们未解释的暴露。"""
        frame = pd.DataFrame([[1.0, 3.0]], columns=["a", "b"])
        industry = pd.Series({"a": 1})  # b 缺失
        out = ops.indneutralize(frame, industry)
        assert pd.notna(out.iloc[0, 1])


# ===========================================================================
# Panel
# ===========================================================================


class TestAlphaPanel:
    def test_adv_is_volume_mean(self):
        """**关键**：adv 是成交量均值，不是成交额。

        用成交额会让 volume/adv20 带上 1/价格 量纲，实测中位数约 0.1，
        导致 Alpha#7 的 adv20 < volume 恒为假、Alpha#21 退化成两档。
        """
        panel = _panel()
        adv = panel.adv(20)
        expected = panel.volume.rolling(20).mean()
        pd.testing.assert_frame_equal(adv, expected)

    def test_adv_cached(self):
        panel = _panel()
        a = panel.adv(20)
        b = panel.adv(20)
        assert a is b

    def test_from_wide_defaults(self):
        close = pd.DataFrame({"a": [1.0, 2.0]}, index=pd.date_range("2024-01-01", periods=2))
        panel = alphas.AlphaPanel.from_wide(close)
        assert panel.open is close
        assert panel.high is close
        assert panel.n_dates == 2
        assert panel.n_codes == 1

    def test_vwap_from_value_volume(self):
        panel = _panel()
        expected = ops.safe_div(panel.amount, panel.volume)
        pd.testing.assert_frame_equal(panel.vwap, expected)


# ===========================================================================
# Alpha 表
# ===========================================================================


class TestAlphaBodies:
    def test_all_101_present(self):
        assert len(alphas.ALPHA_BODIES) == 101
        assert alphas.alpha_numbers() == list(range(1, 102))

    def test_body_has_result_assignment(self):
        """每段公式体最后必须给 ``_result`` 赋值（exec 不能用 return）。"""
        for num in alphas.alpha_numbers():
            assert "_result" in alphas.alpha_body(num), f"Alpha#{num} 没有 _result"

    def test_body_compiles(self):
        for num in alphas.alpha_numbers():
            compile(alphas.alpha_body(num), f"<alpha_{num}>", "exec")

    def test_alpha_name(self):
        assert alphas.alpha_name(7) == "Alpha#7"

    def test_unknown_number_raises(self):
        with pytest.raises(KeyError):
            alphas.compute_alpha(999, _panel())


class TestComputeAlpha:
    def test_all_compute(self):
        panel = _panel()
        for num in alphas.alpha_numbers():
            out = alphas.compute_alpha(num, panel)
            assert isinstance(out, pd.DataFrame), f"Alpha#{num}"
            assert out.shape == panel.close.shape, f"Alpha#{num} 形状不对"

    def test_no_inf_output(self):
        """任何 alpha 都不该产出 inf —— 会污染下游 rank。"""
        panel = _panel()
        for num in alphas.alpha_numbers():
            out = alphas.compute_alpha(num, panel)
            values = out.to_numpy(dtype=float)
            assert not np.isinf(values).any(), f"Alpha#{num} 含 inf"

    def test_compute_many(self):
        panel = _panel()
        out = alphas.compute_many(panel, indices=[1, 2, 3])
        assert set(out) == {1, 2, 3}

    def test_iter_alphas(self):
        panel = _panel()
        seen = [num for num, _ in alphas.iter_alphas(panel, indices=[5, 6])]
        assert seen == [5, 6]

    def test_compute_many_progress_callback(self):
        panel = _panel()
        calls = []
        alphas.compute_many(panel, indices=[1, 2], progress=lambda k, n, name: calls.append((k, n, name)))
        assert calls == [(1, 2, "Alpha#1"), (2, 2, "Alpha#2")]


class TestIndNeutralizeInAlphas:
    def test_ind_alphas_run(self):
        """``_ind`` 的签名必须是 ``(x, p)`` —— 旧版公式体都写成 ``_ind(p.vwap, p)``。

        省略第二个参数会让 18 个 alpha 报
        ``TypeError: <lambda>() takes 1 positional argument but 2 were given``。
        """
        panel = _panel()
        for num in (48, 58, 59, 63, 67, 69, 70, 76, 79, 80, 82, 87, 88, 89, 90, 91, 93, 97):
            out = alphas.compute_alpha(num, panel)
            assert out.shape == panel.close.shape, f"Alpha#{num}"


# ===========================================================================
# 与旧项目一致性（101 个因子全量）
# ===========================================================================


class TestAgainstLegacy:
    @pytest.mark.parametrize("seed", [7, 11])
    def test_all_101_alphas_identical(self, seed):
        """**迁移验收**：101 个 alpha 必须与旧项目逐位一致。"""
        legacy_panel_mod = pytest.importorskip("quant_code.factors.formula_panel")
        legacy_alphas = pytest.importorskip("quant_code.factors.formula_alphas")

        data = _wide(seed=seed)
        old_panel = legacy_panel_mod.AlphaPanel(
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
        new_panel = alphas.AlphaPanel(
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
        bad = []
        for num in range(1, 102):
            old = legacy_alphas.ALPHA_FUNCS[num](old_panel)
            new = alphas.compute_alpha(num, new_panel)
            av = old.to_numpy(dtype=float)
            bv = new.to_numpy(dtype=float)
            both_nan = pd.isna(av) & pd.isna(bv)
            diff = np.nanmax(np.abs(np.where(both_nan, 0, av - bv))) if (~both_nan).any() else 0.0
            nan_ok = bool((pd.isna(av) == pd.isna(bv)).all())
            if diff > 1e-9 or not nan_ok:
                bad.append((num, diff, nan_ok))
        assert bad == [], f"与旧项目不一致：{bad[:5]}"
