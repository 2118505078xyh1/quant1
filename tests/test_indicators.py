"""技术指标测试。

**核心约束**：所有指标必须与旧项目 ``backtest/data_handler.calculate_indicators``
逐值一致 —— 迁移不是重写算法，指标算错会让所有历史结论失效。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant1.factors import indicators as ind


def _ohlcv(n=300, seed=42):
    """造一段有趋势有波动的 OHLCV。"""
    rng = np.random.default_rng(seed)
    close = pd.Series(10 + np.cumsum(rng.normal(0, 0.1, n)))
    return pd.DataFrame(
        {
            "Open": close.shift(1).fillna(10),
            "High": close * 1.01,
            "Low": close * 0.99,
            "Close": close,
            "Volume": rng.integers(1000, 5000, n),
        }
    )


# ===========================================================================
# 列标准化
# ===========================================================================


class TestStandardizeColumns:
    def test_lowercase(self):
        out = ind.standardize_columns(_ohlcv(10))
        assert set(ind.REQUIRED_COLUMNS) <= set(out.columns)

    def test_accepts_uppercase(self):
        out = ind.standardize_columns(_ohlcv(10))
        assert "close" in out.columns
        assert "Close" not in out.columns

    def test_accepts_hfq_prefix(self):
        """复权列也能直接当输入 —— 省掉一层手工改名。"""
        frame = _ohlcv(10).rename(columns=lambda c: f"hfq_{c.lower()}" if c != "Volume" else "volume")
        out = ind.standardize_columns(frame)
        assert set(ind.REQUIRED_COLUMNS) <= set(out.columns)

    def test_rejects_missing(self):
        frame = pd.DataFrame({"open": [1.0], "close": [1.0]})
        with pytest.raises(ValueError, match="缺少必需列"):
            ind.standardize_columns(frame)

    def test_raw_and_hfq_do_not_collide(self):
        """**回归测试**：同时有原始列与复权列时不能重命名出重复列。

        宽表 ``stocks_data_all`` 同时有 ``open`` 与 ``hfq_open``。早前的
        实现把两者都映射成 ``open``，重命名出 2 个 ``open`` 列，于是
        ``work["sma_5"] = close.rolling(...)`` 抛
        ``ValueError: Cannot set a DataFrame with multiple columns to the
        single column sma_5`` —— 报错指向指标赋值，根因在列名映射。
        """
        frame = pd.DataFrame(
            {
                "date": pd.bdate_range("2024-01-01", periods=12),
                "open": np.linspace(10, 11, 12),
                "high": np.linspace(10.5, 11.5, 12),
                "low": np.linspace(9.5, 10.5, 12),
                "close": np.linspace(10.2, 11.2, 12),
                "volume": np.full(12, 1000),
            }
        )
        for c in ("open", "high", "low", "close"):
            frame[f"hfq_{c}"] = frame[c] * 2.0
        out = ind.standardize_columns(frame)
        assert list(out.columns).count("open") == 1
        assert list(out.columns).count("close") == 1
        # 原始列优先（与旧项目口径一致：指标算不复权价）
        assert out["close"].tolist() == frame["close"].tolist()
        # 关键：能真的算完指标，不抛重复列错误
        assert "sma_5" in ind.calculate_indicators(frame).columns

    def test_hfq_fallback_when_no_raw(self):
        """只有复权列时回退到复权列，不报「缺少必需列」。"""
        frame = pd.DataFrame(
            {
                "hfq_open": np.linspace(10, 11, 12),
                "hfq_high": np.linspace(10.5, 11.5, 12),
                "hfq_low": np.linspace(9.5, 10.5, 12),
                "hfq_close": np.linspace(10.2, 11.2, 12),
                "volume": np.full(12, 1000),
            }
        )
        out = ind.standardize_columns(frame)
        assert set(ind.REQUIRED_COLUMNS) <= set(out.columns)
        assert out["close"].tolist() == frame["hfq_close"].tolist()

    def test_keeps_turnover(self):
        frame = _ohlcv(10)
        frame["turnover"] = 0.01
        out = ind.standardize_columns(frame)
        assert "turnover" in out.columns


# ===========================================================================
# 参数
# ===========================================================================


class TestNormalizeParams:
    def test_defaults(self):
        p = ind.normalize_params(None)
        assert p["sma_periods"] == [5, 10, 20, 60]
        assert p["macd_fast"] == 12

    def test_flat_override(self):
        p = ind.normalize_params({"macd_fast": 5})
        assert p["macd_fast"] == 5
        assert p["macd_slow"] == 26, "未覆盖的保持默认"

    def test_nested_override(self):
        """旧项目 HTTP 层用扁平键、脚本用嵌套键，两种都要支持。"""
        p = ind.normalize_params({"macd_params": {"fast": 5, "slow": 40}})
        assert p["macd_fast"] == 5
        assert p["macd_slow"] == 40

    def test_unknown_key_raises(self):
        """**关键**：旧实现静默忽略未知参数，用户以为改了实际没改。"""
        with pytest.raises(ValueError, match="未知指标参数"):
            ind.normalize_params({"macd_fastt": 10})

    def test_zero_period_raises(self):
        with pytest.raises(ValueError, match="必须 > 0"):
            ind.normalize_params({"rsi_n": 0})

    def test_empty_period_list_raises(self):
        with pytest.raises(ValueError, match="非空列表"):
            ind.normalize_params({"sma_periods": []})

    def test_does_not_mutate_defaults(self):
        """改参数不能污染模块级默认值。"""
        before = list(ind.DEFAULT_PARAMS["sma_periods"])
        p = ind.normalize_params({"sma_periods": [3]})
        p["sma_periods"].append(999)
        assert ind.DEFAULT_PARAMS["sma_periods"] == before


# ===========================================================================
# 各指标
# ===========================================================================


class TestIndicators:
    @pytest.fixture(scope="class")
    @classmethod
    def out(cls):
        return ind.calculate_indicators(_ohlcv(300))

    def test_all_declared_columns_present(self, out):
        """声明的列必须全部算出 —— 旧项目 ``tests/test_indicators.py`` 就查这个。"""
        expected = ind.all_output_columns()
        missing = [c for c in expected if c not in out.columns]
        assert missing == [], f"缺少 {missing}"

    def test_sma_matches_rolling_mean(self, out):
        close = out["close"]
        assert out["sma_20"].iloc[-1] == pytest.approx(close.iloc[-20:].mean())

    def test_ema_recursive(self, out):
        close = out["close"]
        expected = close.ewm(span=12, adjust=False).mean()
        assert out["ema_12"].iloc[-1] == pytest.approx(expected.iloc[-1])

    def test_boll_band_order(self, out):
        """上轨 >= 中轨 >= 下轨，且 BBW > 0。"""
        valid = out["boll_mid"].notna()
        assert (out.loc[valid, "boll_upper"] >= out.loc[valid, "boll_mid"]).all()
        assert (out.loc[valid, "boll_mid"] >= out.loc[valid, "boll_lower"]).all()
        assert (out.loc[valid, "bbw"] > 0).all()

    def test_boll_width_formula(self, out):
        valid = out["boll_mid"].notna() & (out["boll_mid"] != 0)
        expected = (out.loc[valid, "boll_upper"] - out.loc[valid, "boll_lower"]) / out.loc[valid, "boll_mid"]
        pd.testing.assert_series_equal(out.loc[valid, "bbw"], expected, check_names=False)

    def test_donchian_band_order(self, out):
        valid = out["donchian_mid"].notna()
        assert (out.loc[valid, "donchian_upper"] >= out.loc[valid, "donchian_mid"]).all()
        assert (out.loc[valid, "donchian_mid"] >= out.loc[valid, "donchian_lower"]).all()

    def test_macd_hist_relationship(self, out):
        """hist = macd - signal，恒成立。"""
        valid = out["macd"].notna() & out["signal"].notna()
        pd.testing.assert_series_equal(
            out.loc[valid, "hist"],
            out.loc[valid, "macd"] - out.loc[valid, "signal"],
            check_names=False,
        )

    def test_rsi_in_range(self, out):
        valid = out["rsi"].dropna()
        assert len(valid) > 0
        assert valid.min() >= 0.0
        assert valid.max() <= 100.0

    def test_rsi_is_100_when_only_rising(self):
        """**回归**：只涨不跌时 RSI 必须是 100，不能是 NaN。

        ``loss=0`` 时 ``rs`` 为 inf，``100 - 100/(1+inf)`` 会得到 NaN。
        """
        n = 60
        frame = pd.DataFrame(
            {
                "open": np.arange(1, n + 1, dtype=float),
                "high": np.arange(1, n + 1, dtype=float) + 0.5,
                "low": np.arange(1, n + 1, dtype=float) - 0.5,
                "close": np.arange(1, n + 1, dtype=float),
                "volume": [1000] * n,
            }
        )
        out = ind.calculate_indicators(frame, rsi_n=5)
        assert out["rsi"].iloc[-1] == pytest.approx(100.0)

    def test_rsi_is_nan_when_flat(self):
        """完全不动时 RSI 无定义 -> NaN。"""
        n = 60
        frame = pd.DataFrame(
            {
                "open": [10.0] * n,
                "high": [10.0] * n,
                "low": [10.0] * n,
                "close": [10.0] * n,
                "volume": [1000] * n,
            }
        )
        out = ind.calculate_indicators(frame, rsi_n=5)
        assert pd.isna(out["rsi"].iloc[-1])

    def test_kdj_j_formula(self, out):
        valid = out["kdj_k"].notna() & out["kdj_d"].notna()
        pd.testing.assert_series_equal(
            out.loc[valid, "kdj_j"],
            3 * out.loc[valid, "kdj_k"] - 2 * out.loc[valid, "kdj_d"],
            check_names=False,
        )

    def test_wr_in_range(self, out):
        valid = out["wr"].dropna()
        assert valid.min() >= -100.0 - 1e-9
        assert valid.max() <= 0.0 + 1e-9

    def test_adx_non_negative(self, out):
        valid = out["adx"].dropna()
        assert (valid >= 0).all()

    def test_obv_cumsum_starts_zero(self, out):
        assert out["obv"].iloc[0] == 0.0

    def test_mfi_in_range(self, out):
        valid = out["mfi"].dropna()
        assert valid.min() >= 0.0
        assert valid.max() <= 100.0

    def test_bias_roc_are_percent(self, out):
        """BIAS/ROC 是百分比数值（×100），不是小数。"""
        valid = out["bias"].dropna()
        assert valid.abs().max() < 100, "应该是百分比量级"
        assert valid.abs().max() > 0.01, "不应该全是 0"

    def test_atr_positive(self, out):
        valid = out["atr"].dropna()
        assert (valid > 0).all()

    def test_sma_diff(self, out):
        valid = out["sma_5"].notna() & out["sma_10"].notna()
        pd.testing.assert_series_equal(
            out.loc[valid, "sma_diff"],
            out.loc[valid, "sma_5"] - out.loc[valid, "sma_10"],
            check_names=False,
        )

    def test_sma_diff_is_zero_with_one_ma(self):
        """**回归**：只有一条均线时 sma_diff 给 0（不是 NaN）。

        「差」在数学上就是 0，给 NaN 会让副图整条消失，用户以为指标坏了。
        """
        out = ind.calculate_indicators(_ohlcv(50), sma_periods=[5])
        assert (out["sma_diff"] == 0.0).all()

    def test_turnover_pct(self):
        frame = _ohlcv(50)
        frame["turnover"] = 0.01
        out = ind.calculate_indicators(frame)
        assert out["turnover_pct"].iloc[0] == pytest.approx(1.0)

    def test_no_inf_in_output(self, out):
        """**关键**：任何指标都不该产出 inf —— inf 会污染后续所有计算。"""
        for col in out.columns:
            if out[col].dtype.kind == "f":
                assert not np.isinf(out[col]).any(), f"{col} 含 inf"

    def test_input_not_mutated(self):
        frame = _ohlcv(50)
        before = list(frame.columns)
        ind.calculate_indicators(frame)
        assert list(frame.columns) == before


# ===========================================================================
# MACD 交叉
# ===========================================================================


class TestFindMacdCross:
    def test_golden_cross(self):
        macd = pd.Series([1.0, 0.5, -1.0, 1.0, 2.0])
        signal = pd.Series([2.0, 1.0, 0.0, 0.0, 0.0])
        out = ind.find_macd_cross(macd, signal)
        # idx2: diff=-1 (<0)；idx3: diff=1 (>0) -> 金叉
        assert out["golden"].tolist() == [False, False, False, True, False]

    def test_dead_cross(self):
        macd = pd.Series([1.0, 2.0, 0.5])
        signal = pd.Series([0.0, 0.0, 1.0])
        out = ind.find_macd_cross(macd, signal)
        assert out["dead"].tolist() == [False, False, True]

    def test_no_cross_when_same_side(self):
        """**关键**：连续同侧不算交叉 —— 用 ``<=``/``>=`` 会把每天都算成交叉。"""
        macd = pd.Series([1.0, 2.0, 3.0, 4.0])
        signal = pd.Series([0.0, 0.0, 0.0, 0.0])
        out = ind.find_macd_cross(macd, signal)
        assert out["golden"].sum() == 0
        assert out["dead"].sum() == 0

    def test_touching_zero_is_not_cross(self):
        """正好相等（diff=0）不是交叉。"""
        macd = pd.Series([1.0, 0.0, 1.0])
        signal = pd.Series([0.0, 0.0, 0.0])
        out = ind.find_macd_cross(macd, signal)
        assert out["golden"].tolist() == [False, False, False]


# ===========================================================================
# 与旧项目一致性（真实对比）
# ===========================================================================


class TestAgainstLegacy:
    """需要旧项目在 ``PYTHONPATH`` 上。缺了就跳过 —— 这是迁移验收用的。"""

    @pytest.mark.parametrize("seed", [0, 42, 123])
    def test_values_match_legacy(self, seed):
        legacy = pytest.importorskip("quant_code.backtest.data_handler")

        rng = np.random.default_rng(seed)
        n = 300
        close = pd.Series(10 + np.cumsum(rng.normal(0, 0.1, n)))
        frame = pd.DataFrame(
            {
                "Date": pd.date_range("2024-01-01", periods=n),
                "Open": close.shift(1).fillna(10),
                "High": close * 1.01,
                "Low": close * 0.99,
                "Close": close,
                "Volume": rng.integers(1000, 5000, n),
            }
        )
        old = legacy.calculate_indicators(legacy.standardize_dataframe(frame.copy()), None)
        new = ind.calculate_indicators(frame.copy())

        common = [c for c in old.columns if c in new.columns and old[c].dtype.kind in "fi" and new[c].dtype.kind in "fi"]
        assert len(common) >= 30, f"可比列太少：{len(common)}"
        for col in common:
            a = old[col].astype(float)
            b = new[col].astype(float)
            if a.notna().any():
                assert np.nanmax(np.abs(a - b)) < 1e-9, f"{col} 与旧项目不一致"
            assert (a.isna() == b.isna()).all(), f"{col} 的 NaN 位置与旧项目不一致"


# ===========================================================================
# _div 的安全除法契约
# ===========================================================================


class TestSafeDiv:
    def test_series_denominator(self):
        """分母为 0 / NaN 的位置返回 NaN，不是 inf。"""
        num = pd.Series([1.0, 2.0, 3.0])
        den = pd.Series([0.0, 2.0, np.nan])
        got = ind._div(num, den)
        assert got.tolist()[:1] == [np.nan] or pd.isna(got.iloc[0])
        assert got.iloc[1] == 1.0
        assert pd.isna(got.iloc[2])

    def test_scalar_denominator(self):
        """**回归测试**：标量分母必须支持。

        旧实现显式分支处理标量（``np.nan if not denominator else denominator``）。
        新实现曾只写 ``denominator.where(...)`` —— 传标量直接
        ``AttributeError: 'float' object has no attribute 'where'``。当前调用点
        恰好都是 Series 所以没暴露，但契约是错的。
        """
        num = pd.Series([1.0, 2.0, 3.0])
        assert ind._div(num, 2.0).tolist() == [0.5, 1.0, 1.5]
        assert ind._div(num, -1.0).tolist() == [-1.0, -2.0, -3.0]
        # 分母 0（含 int 0）→ 全 NaN，不是 inf
        assert ind._div(num, 0.0).isna().all()
        assert ind._div(num, 0).isna().all()

    def test_no_inf_leaks(self):
        """结果里不能出现 inf —— inf 会污染后续 rolling 计算。"""
        num = pd.Series([1.0, 0.0, -1.0])
        den = pd.Series([0.0, 0.0, 1.0])
        got = ind._div(num, den)
        assert not np.isinf(got.to_numpy(dtype=float, na_value=np.nan)).any()
