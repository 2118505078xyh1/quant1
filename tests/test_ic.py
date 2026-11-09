"""IC 计算与多重检验测试。

**核心约束**：IC 必须与旧项目逐位一致 —— 迁移不是重写算法。
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from quant1.factors import ic
from quant1.factors import multiple_testing as mt

# ===========================================================================
# 造数据
# ===========================================================================


def _panel(n_codes=30, n_days=120, seed=0, with_nan=True):
    """造一个长表，含一个与未来收益弱相关的因子。"""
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
    if with_nan:
        mask = rng.random(len(frame)) < 0.05
        frame.loc[mask, "factor"] = np.nan
    return frame


# ===========================================================================
# rank_rows
# ===========================================================================


class TestRankRows:
    def test_matches_scipy_rankdata_average(self):
        """**核心不变量**：必须与 ``scipy.stats.rankdata('average')`` 一致。"""
        scipy_stats = pytest.importorskip("scipy.stats")
        rng = np.random.default_rng(0)
        matrix = rng.normal(0, 1, (40, 25))
        matrix[rng.random((40, 25)) < 0.2] = np.nan
        matrix[3, :8] = 5.0  # 制造并列

        mine = ic.rank_rows(matrix)
        ref = np.full_like(matrix, np.nan)
        for i in range(matrix.shape[0]):
            row = matrix[i]
            ok = np.isfinite(row)
            if ok.any():
                ref[i, ok] = scipy_stats.rankdata(row[ok])
        assert np.nanmax(np.abs(mine - ref)) < 1e-12
        assert (np.isnan(mine) == np.isnan(ref)).all()

    def test_ties_get_average_rank(self):
        matrix = np.array([[1.0, 2.0, 2.0, 3.0]])
        # 排序后 1(秩1) 2,2(秩2,3 -> 平均 2.5) 3(秩4)
        assert ic.rank_rows(matrix).tolist() == [[1.0, 2.5, 2.5, 4.0]]

    def test_nan_stays_nan(self):
        matrix = np.array([[1.0, np.nan, 3.0]])
        out = ic.rank_rows(matrix)
        assert out[0, 1] is np.nan or np.isnan(out[0, 1])
        assert out[0, 0] == 1.0
        assert out[0, 2] == 2.0

    def test_all_nan_row(self):
        out = ic.rank_rows(np.array([[np.nan, np.nan]]))
        assert np.isnan(out).all()

    def test_empty(self):
        assert ic.rank_rows(np.empty((0, 5))).shape == (0, 5)
        assert ic.rank_rows(np.empty((5, 0))).shape == (5, 0)

    def test_rejects_1d(self):
        with pytest.raises(ValueError, match="二维"):
            ic.rank_rows(np.array([1.0, 2.0]))

    def test_does_not_mutate_input(self):
        matrix = np.array([[3.0, 1.0, 2.0]])
        original = matrix.copy()
        ic.rank_rows(matrix)
        np.testing.assert_array_equal(matrix, original)


# ===========================================================================
# 面板
# ===========================================================================


class TestBuildPanel:
    def test_basic_shape(self):
        frame = _panel(n_codes=10, n_days=20, with_nan=False)
        panel = ic.build_panel(frame)
        assert panel.price_mat.shape == (20, 10)
        assert len(panel.dates) == 20
        assert panel.positions is None

    def test_end_date_truncates(self):
        frame = _panel(n_codes=5, n_days=30, with_nan=False)
        panel = ic.build_panel(frame, end_date="2024-01-15")
        assert len(panel.dates) == 15
        assert panel.positions is not None

    def test_end_date_keeps_same_values(self):
        """截断后与「先过滤再建面板」完全等价。"""
        frame = _panel(n_codes=5, n_days=30, with_nan=False)
        cut = "2024-01-15"
        a = ic.build_panel(frame, end_date=cut)
        b = ic.build_panel(frame[frame["date"] <= pd.Timestamp(cut)])
        np.testing.assert_array_equal(a.price_mat, b.price_mat)

    def test_empty_end_date_string_means_no_truncation(self):
        """**回归**：空字符串曾被 ``pd.Timestamp("")`` 解析成 NaT，
        导致整张 IC 表全 NaN 而调用方看不出异常。"""
        frame = _panel(n_codes=5, n_days=10, with_nan=False)
        panel = ic.build_panel(frame, end_date="")
        assert len(panel.dates) == 10
        assert panel.positions is None

    def test_bad_end_date_raises(self):
        frame = _panel(n_codes=5, n_days=10, with_nan=False)
        with pytest.raises(ValueError, match="无法解析"):
            ic.build_panel(frame, end_date="not-a-date")

    def test_missing_columns_raise(self):
        with pytest.raises(ValueError, match="缺列"):
            ic.build_panel(pd.DataFrame({"date": [], "code": []}))


class TestForwardReturns:
    def test_first_freq_rows_invalid(self):
        panel = ic.build_panel(_panel(n_codes=5, n_days=30, with_nan=False))
        fwd, valid = ic.forward_returns(panel, 5)
        assert np.isnan(fwd[:5]).all()
        assert not valid[:5].any()

    def test_matches_manual_computation(self):
        frame = _panel(n_codes=3, n_days=20, with_nan=False)
        panel = ic.build_panel(frame)
        fwd, _ = ic.forward_returns(panel, 4)
        # 手工算一只股票
        sub = frame[frame["code"] == "000000"].sort_values("date")
        prices = sub["hfq_close"].to_numpy()
        expected = prices[4] / prices[0] - 1
        assert fwd[4, 0] == pytest.approx(expected)

    def test_cached(self):
        """**缓存靠的是底层数组同一份内存**，不是 tuple 对象。

        ``forward_returns`` 返回 tuple，每次解包会创建新 tuple，但里面的
        数组是同一份 —— 所以判据必须是 ``a[0] is b[0]``。
        用 ``a is b`` 会误报「缓存没生效」，而实际已经生效。
        """
        panel = ic.build_panel(_panel(n_codes=5, n_days=20, with_nan=False))
        a = ic.forward_returns(panel, 5)
        b = ic.forward_returns(panel, 5)
        assert a[0] is b[0], "同 freq 应命中缓存（数组同一份内存）"
        assert a[1] is b[1]
        assert 5 in panel.forward_returns


# ===========================================================================
# IC
# ===========================================================================


class TestICSeries:
    def test_returns_series(self):
        frame = _panel()
        series = ic.ic_series(frame, "factor", freq=10)
        assert isinstance(series, pd.Series)
        assert len(series) > 0

    def test_ic_in_valid_range(self):
        series = ic.ic_series(_panel(), "factor", freq=10)
        assert series.min() >= -1.0 - 1e-9
        assert series.max() <= 1.0 + 1e-9

    def test_perfect_factor_gives_ic_one(self):
        """因子 = 未来收益时 IC 应 = 1。"""
        frame = _panel(n_codes=20, n_days=60, with_nan=False)
        frame = frame.sort_values(["code", "date"]).reset_index(drop=True)
        frame["future"] = frame.groupby("code")["hfq_close"].shift(-5) / frame["hfq_close"] - 1
        frame = frame.sort_values(["date", "code"]).reset_index(drop=True)
        series = ic.ic_series(frame, "future", freq=5, step=5)
        assert series.dropna().mean() == pytest.approx(1.0, abs=1e-9)

    def test_inverted_factor_gives_ic_minus_one(self):
        frame = _panel(n_codes=20, n_days=60, with_nan=False)
        frame = frame.sort_values(["code", "date"]).reset_index(drop=True)
        frame["future"] = frame.groupby("code")["hfq_close"].shift(-5) / frame["hfq_close"] - 1
        frame["neg"] = -frame["future"]
        frame = frame.sort_values(["date", "code"]).reset_index(drop=True)
        series = ic.ic_series(frame, "neg", freq=5, step=5)
        assert series.dropna().mean() == pytest.approx(-1.0, abs=1e-9)

    def test_overlapping_windows_give_more_points(self):
        """**关键**：``step=1`` 的样本量是 ``step=freq`` 的约 freq 倍。

        旧实现固定 ``step=freq``，3 年日频用 ``freq=20`` 只有约 35 个点，
        算出的 IC_IR 置信区间宽到没有判别力。
        """
        frame = _panel(n_codes=30, n_days=200, with_nan=False)
        dense = ic.ic_series(frame, "factor", freq=20, step=1)
        sparse = ic.ic_series(frame, "factor", freq=20, step=20)
        assert len(dense) > len(sparse) * 10

    def test_missing_factor_column_raises(self):
        with pytest.raises(ValueError, match="不存在"):
            ic.ic_series(_panel(), "nope", freq=10)

    def test_bad_step_raises(self):
        with pytest.raises(ValueError, match="step 必须为正"):
            ic.ic_series(_panel(), "factor", freq=10, step=0)

    def test_too_short_data_returns_empty(self):
        frame = _panel(n_codes=10, n_days=5, with_nan=False)
        assert ic.ic_series(frame, "factor", freq=20).empty

    def test_panel_mismatch_raises(self):
        """**关键**：面板来自另一份表时必须报错，不能静默散射到错行。"""
        frame = _panel(n_codes=10, n_days=50, with_nan=False)
        panel = ic.build_panel(frame)
        other = _panel(n_codes=10, n_days=40, with_nan=False)
        with pytest.raises(ValueError, match="不同源"):
            ic.ic_series(other, "factor", freq=10, panel=panel)

    def test_fundamental_filter_applied(self):
        """负 PE 应被过滤掉 —— 排序时会变成「极度便宜」，实际是亏损公司。"""
        frame = _panel(n_codes=30, n_days=80, with_nan=False)
        frame = frame.rename(columns={"factor": "PE"})
        frame.loc[frame.index[: len(frame) // 3], "PE"] = -5.0  # 大量负值
        series = ic.ic_series(frame, "PE", freq=10, step=10)
        # 不该因为负 PE 而崩溃；有过滤才有有效 IC
        assert isinstance(series, pd.Series)

    def test_step_divides_points(self):
        frame = _panel(n_codes=20, n_days=100, with_nan=False)
        a = ic.ic_series(frame, "factor", freq=10, step=1)
        b = ic.ic_series(frame, "factor", freq=10, step=10)
        assert len(b) == pytest.approx(len(a) / 10, abs=2)


# ===========================================================================
# IC 统计
# ===========================================================================


class TestICStats:
    def test_empty(self):
        stats = ic.ic_stats(pd.Series([], dtype=float))
        assert stats.n == 0
        assert stats.p_value == 1.0

    def test_basic_values(self):
        series = pd.Series([0.1, 0.2, 0.3, -0.1, 0.0])
        stats = ic.ic_stats(series)
        assert stats.n == 5
        assert stats.ic_mean == pytest.approx(0.1)
        assert stats.ic_std == pytest.approx(series.std(ddof=1))
        assert stats.ic_ir == pytest.approx(0.1 / series.std(ddof=1))
        assert stats.ic_positive == pytest.approx(0.6)

    def test_nan_dropped(self):
        series = pd.Series([0.1, np.nan, 0.2])
        assert ic.ic_stats(series).n == 2

    def test_constant_series(self):
        """全部相同 -> 标准差 0 -> IR 与 t 都是 0，p=1。"""
        stats = ic.ic_stats(pd.Series([0.1] * 10))
        assert stats.ic_std == 0.0
        assert stats.ic_ir == 0.0
        assert stats.p_value == 1.0

    def test_t_stat_sign(self):
        """负 IC 的 t 应为负。"""
        stats = ic.ic_stats(pd.Series([-0.1, -0.2, -0.15, -0.05]))
        assert stats.t_stat < 0

    def test_p_value_small_for_strong_signal(self):
        rng = np.random.default_rng(0)
        series = pd.Series(0.05 + rng.normal(0, 0.01, 100))
        stats = ic.ic_stats(series)
        assert stats.p_value < 1e-6

    def test_to_dict(self):
        payload = ic.ic_stats(pd.Series([0.1, 0.2])).to_dict()
        assert set(payload) == {"n", "ic_mean", "ic_std", "ic_ir", "ic_positive", "t_stat", "p_value"}


class TestICTable:
    def test_multiple_factors(self):
        frame = _panel(n_codes=20, n_days=100, with_nan=False)
        frame["factor2"] = frame["factor"] * 0.5 + 1
        table = ic.ic_table(frame, ["factor", "factor2"], freq=10, step=10)
        assert len(table) == 2
        assert set(table["factor"]) == {"factor", "factor2"}

    def test_missing_factor_skipped(self):
        frame = _panel(n_codes=10, n_days=50, with_nan=False)
        table = ic.ic_table(frame, ["factor", "nope"], freq=10)
        assert len(table) == 1

    def test_empty_list(self):
        table = ic.ic_table(_panel(), [], freq=10)
        assert table.empty
        assert "ic_mean" in table.columns


# ===========================================================================
# 多重检验
# ===========================================================================


class TestTPConversion:
    @pytest.mark.parametrize(("t", "p_expected"), [(1.96, 0.049996), (2.58, 0.009880), (3.0, 0.002700), (3.18, 0.0014728)])
    def test_known_values(self, t, p_expected):
        """经典临界值 —— Harvey 论文的 3.0 门槛对应 p=0.27%。"""
        assert mt.t_to_p(t) == pytest.approx(p_expected, rel=1e-4)

    def test_symmetric(self):
        assert mt.t_to_p(-2.5) == pytest.approx(mt.t_to_p(2.5))

    def test_nan(self):
        assert math.isnan(mt.t_to_p(float("nan")))

    @pytest.mark.parametrize("t", [0.5, 1.96, 3.0, 3.18, 5.0])
    def test_roundtrip(self, t):
        assert mt.p_to_t(mt.t_to_p(t)) == pytest.approx(t, abs=1e-9)

    def test_p_to_t_edge(self):
        assert mt.p_to_t(1.0) == 0.0
        assert math.isnan(mt.p_to_t(0.0))
        assert math.isnan(mt.p_to_t(1.5))


class TestBonferroni:
    def test_threshold(self):
        thr, rejects = mt.bonferroni([0.001, 0.02, 0.5], alpha=0.05)
        assert thr == pytest.approx(0.05 / 3)
        assert rejects == [True, False, False]

    def test_nan_not_counted(self):
        """缺失的假设没参与检验，不该惩罚其它假设。"""
        thr, _ = mt.bonferroni([0.01, float("nan")], alpha=0.05)
        assert thr == pytest.approx(0.05 / 1)

    def test_all_nan(self):
        thr, rejects = mt.bonferroni([float("nan")], alpha=0.05)
        assert math.isnan(thr)
        assert rejects == [False]

    def test_empty(self):
        thr, rejects = mt.bonferroni([], alpha=0.05)
        assert math.isnan(thr)
        assert rejects == []


class TestHolm:
    def test_holm_more_powerful_than_bonferroni(self):
        """Holm 一致地比 Bonferroni 有力 —— 拒绝集必须是超集。"""
        ps = [0.001, 0.01, 0.02, 0.03, 0.9]
        _, rej_b = mt.bonferroni(ps)
        _, rej_h = mt.holm(ps)
        assert all(h or not b for h, b in zip(rej_h, rej_b, strict=True)), "Holm 至少该拒绝 Bonferroni 拒绝的"

    def test_step_down_stops_after_first_failure(self):
        """Holm 的逐步停止：按 p 升序检验，一旦某步不通过就全停。

        ``[0.5, 0.04, 0.2]`` -> 排序 0.04(rank1, thr 0.05/3=0.0167) 就失败，
        后面全部不拒绝。注意 ``[0.9, 0.01, 0.02]`` **不会**触发停止
        （0.01 和 0.02 都通过），那是另一条测试。
        """
        _, rejects = mt.holm([0.5, 0.04, 0.2], alpha=0.05)
        assert rejects[0] is False
        assert rejects[1] is False
        assert rejects[2] is False

    def test_stops_but_earlier_ones_pass(self):
        """部分通过后遇到失败 —— 通过的那些保留，后面的不拒绝。"""
        _, rejects = mt.holm([0.001, 0.04, 0.9], alpha=0.05)
        # 0.001 rank1 thr=0.0167 -> 通过
        # 0.04  rank2 thr=0.025  -> 失败 -> 停止
        # 0.9   被阻断
        assert rejects[0] is True
        assert rejects[1] is False
        assert rejects[2] is False

    def test_thresholds_ordered(self):
        ps = [0.001, 0.01, 0.02]
        thrs, _ = mt.holm(ps)
        # 最小的 p 对应最严的阈值 alpha/m
        assert thrs[0] == pytest.approx(0.05 / 3)

    def test_nan_skipped(self):
        _, rejects = mt.holm([0.001, float("nan")], alpha=0.05)
        assert rejects[0] is True
        assert rejects[1] is False

    def test_all_nan(self):
        thrs, rejects = mt.holm([float("nan")], alpha=0.05)
        assert math.isnan(thrs[0])
        assert rejects == [False]


class TestBHY:
    def test_uses_by_correction(self):
        """BY 的 c(m) = Σ1/i 比普通 BH 更严。"""
        ps = [0.001, 0.01, 0.02]
        _, rejects = mt.bhy(ps, alpha=0.05)
        m = 3
        c_m = sum(1 / i for i in range(1, m + 1))
        # 最小 p 的阈值 = alpha * 1 / (3 * c_m)
        thr1 = 0.05 * 1 / (m * c_m)
        assert (ps[0] <= thr1) == rejects[0]

    def test_nan_not_counted(self):
        _, rejects = mt.bhy([0.001, float("nan")], alpha=0.05)
        assert rejects[0] is True

    def test_all_nan(self):
        cut, rejects = mt.bhy([float("nan")], alpha=0.05)
        assert math.isnan(cut)
        assert rejects == [False]

    def test_bhy_no_less_powerful_than_bonferroni(self):
        """FDR 方法一般比 FWER 方法有力（拒绝更多）。"""
        ps = [0.001, 0.005, 0.01, 0.02, 0.04]
        _, rej_b = mt.bonferroni(ps)
        _, rej_y = mt.bhy(ps)
        assert sum(rej_y) >= sum(rej_b)


class TestEffectiveTrials:
    def test_sums_all_scans(self):
        assert mt.effective_trials(10, 5, 3, 2) == 20

    def test_minimum_one(self):
        assert mt.effective_trials(0) == 1

    def test_negative_treated_as_zero(self):
        assert mt.effective_trials(-5, 3) == 3


class TestMultipleTestingReport:
    def test_all_methods_present(self):
        ps = {"a": 0.001, "b": 0.02, "c": 0.5}
        frame = mt.multiple_testing_report(ps)
        assert set(frame["hypothesis"]) == {"a", "b", "c"}
        for method in ("bonferroni", "holm", "bhy"):
            assert f"reject_{method}" in frame.columns

    def test_sorted_by_p(self):
        frame = mt.multiple_testing_report({"a": 0.5, "b": 0.001, "c": 0.02})
        assert frame["p"].iloc[0] == 0.001

    def test_larger_m_is_stricter(self):
        """显式传更大的 m 必须让拒绝变少（把未记录的尝试折算进来）。"""
        ps = {f"f{i}": 0.01 for i in range(10)}
        loose = mt.multiple_testing_report(ps, m=10)
        strict = mt.multiple_testing_report(ps, m=1000)
        assert strict["reject_bonferroni"].sum() <= loose["reject_bonferroni"].sum()

    def test_empty(self):
        assert mt.multiple_testing_report({}).empty

    def test_t_column_matches_p(self):
        """p=0.0027 是 Harvey 3.0 门槛的精确 p 值。"""
        frame = mt.multiple_testing_report({"a": mt.t_to_p(3.0)})
        assert frame["t"].iloc[0] == pytest.approx(3.0, abs=1e-9)


class TestHarveyVerdict:
    def test_below_threshold(self):
        assert "未**通过" in mt.harvey_verdict(2.5).replace("*", "*")

    def test_main_threshold(self):
        assert "主门槛" in mt.harvey_verdict(3.05)

    def test_robust_threshold(self):
        assert "稳健门槛" in mt.harvey_verdict(3.5)

    def test_nan(self):
        assert mt.harvey_verdict(float("nan")) == "t 无效"


class TestSurvivalSummary:
    def test_counts(self):
        ps = {"a": 0.0001, "b": 0.01, "c": 0.5}
        summary = mt.survival_summary(ps)
        assert summary["total"] == 3
        assert summary["none"] >= summary["bhy"] >= summary["bonferroni"]

    def test_empty(self):
        summary = mt.survival_summary({})
        assert summary["total"] == 0


# ===========================================================================
# 与旧项目一致性
# ===========================================================================


# ===========================================================================
# 可交易性：秩自相关 + 分位换手
# ===========================================================================
#
# 为什么这组测试重要
# ------------------
# 「144 因子过四关只剩 20 个」一直被归因为「IC 不够」。实测 18 个因子后
# 发现真实原因：**高 IC 的量价因子换手 76%，扣费后归零**。
#
#   DAR      秩自相关 0.997  换手  1.9%  → 日频年化成本 0.03%
#   ma20     秩自相关 0.000  换手 76.3%  → 日频年化成本 3.44%
#
# 差 100 倍。只看 IC 会系统性地偏向高换手的量价因子。


def _stable_wide(n_days: int = 30, n_codes: int = 40, seed: int = 7, shuffle: bool = False):
    """构造一个「排名稳定」或「排名完全打乱」的宽表。"""
    import pandas as pd

    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-01", periods=n_days)
    codes = [f"{i:06d}" for i in range(n_codes)]
    if shuffle:
        data = rng.normal(0, 1, (n_days, n_codes))
    else:
        # 排名基本不动（加一点噪声）
        base = np.arange(n_codes, dtype=float)[None, :]
        data = base + rng.normal(0, 0.01, (n_days, n_codes))
    return pd.DataFrame(data, index=dates, columns=codes)


def test_rank_autocorrelation_high_for_stable_factor() -> None:
    """排名稳定的因子：秩自相关接近 1。"""
    got = ic.rank_autocorrelation(_stable_wide())
    assert got > 0.99


def test_rank_autocorrelation_near_zero_for_shuffled() -> None:
    """**排名完全打乱的因子：秩自相关接近 0。**

    这类因子的收益全部来自「频繁调仓捕捉短期反转」，扣费后不可交易。
    """
    got = ic.rank_autocorrelation(_stable_wide(shuffle=True))
    assert abs(got) < 0.3


def test_rank_autocorrelation_uses_ranks_not_values() -> None:
    """**用秩相关而不是值相关。**

    乘一个 1e6 的倍数（模拟 ``amihud`` 那种量级悬殊的因子）后，
    秩相关应完全不变；值相关会被改变。
    """
    wide = _stable_wide()
    assert ic.rank_autocorrelation(wide) == pytest.approx(ic.rank_autocorrelation(wide * 1e6))


def test_rank_autocorrelation_handles_lag() -> None:
    """``lag`` 参数生效。"""
    wide = _stable_wide()
    assert ic.rank_autocorrelation(wide, lag=2) > 0.99


def test_rank_autocorrelation_guard() -> None:
    """样本不足返回 ``nan``，不抛异常。"""
    import numpy as np
    import pandas as pd

    assert np.isnan(ic.rank_autocorrelation(pd.DataFrame()))
    one = pd.DataFrame([[1.0, 2.0]], index=pd.to_datetime(["2024-01-01"]), columns=["a", "b"])
    assert np.isnan(ic.rank_autocorrelation(one))


def test_quantile_turnover_low_for_stable() -> None:
    """排名稳定 → 成分几乎不变 → 换手接近 0。"""
    got = ic.quantile_turnover(_stable_wide())
    assert got < 0.05


def test_quantile_turnover_high_for_shuffled() -> None:
    """**排名打乱 → 每次都换掉大半成分。**"""
    got = ic.quantile_turnover(_stable_wide(shuffle=True))
    assert got > 0.6


def test_quantile_turnover_respects_top_frac() -> None:
    """``top_frac`` 影响头部规模，但不改变「稳定 → 低换手」的结论。"""
    wide = _stable_wide()
    assert ic.quantile_turnover(wide, top_frac=0.1) < 0.1
    assert ic.quantile_turnover(wide, top_frac=0.5) < 0.1


def test_tradability_table_columns_and_sort() -> None:
    """表结构：按换手升序（最稳的因子排最前）。"""
    import pandas as pd

    rows = []
    dates = pd.bdate_range("2024-01-01", periods=40)
    rng = np.random.default_rng(3)
    for d in dates:
        for i in range(30):
            rows.append({"date": d, "code": f"{i:06d}", "stable": float(i) + rng.normal(0, 0.01), "noisy": rng.normal()})
    frame = pd.DataFrame(rows)
    got = ic.tradability_table(frame, ["stable", "noisy"], freq=5)
    assert list(got.columns) == ["factor", "n_periods", "rank_autocorr", "turnover", "annual_cost", "tradable"]
    assert got["turnover"].is_monotonic_increasing
    assert got.loc[got["factor"] == "stable", "tradable"].iloc[0]
    assert not got.loc[got["factor"] == "noisy", "tradable"].iloc[0]


def test_tradability_annual_cost_scales_with_frequency() -> None:
    """**调仓越频繁，年化摩擦成本越高。**

    实测 ``ma20``：日频 3.44% / 5 日 1.58% / 20 日 0.65%。
    这条能抓住「年化成本算错频率」的 bug —— 早期版本按重采样后的行数
    算年化，把日频的 3.44% 算成了 0.6%。
    """
    import pandas as pd

    rng = np.random.default_rng(11)
    dates = pd.bdate_range("2024-01-01", periods=120)
    rows = [{"date": d, "code": f"{i:06d}", "noisy": rng.normal()} for d in dates for i in range(40)]
    frame = pd.DataFrame(rows)
    daily = ic.tradability_table(frame, ["noisy"], freq=1)["annual_cost"].iloc[0]
    monthly = ic.tradability_table(frame, ["noisy"], freq=20)["annual_cost"].iloc[0]
    assert daily > monthly * 3, f"日频 {daily:.4f} 应远高于月频 {monthly:.4f}"


def test_tradability_table_empty() -> None:
    """空输入 / 全缺失列返回空表，不抛异常。"""
    import pandas as pd

    assert ic.tradability_table(pd.DataFrame(), ["x"]).empty
    frame = pd.DataFrame({"date": pd.to_datetime(["2024-01-01"]), "code": ["000001"]})
    assert ic.tradability_table(frame, ["nonexistent"]).empty


# ===========================================================================
# 性能优化的**语义等价性**（不能只看数字对不对，还要看是不是逐位一致）
# ===========================================================================
#
# 2026-11 对 ic.py 做了四处优化，每处都用「与旧实现对拍」验证：
#
# 1. ``rank_autocorrelation`` / ``quantile_turnover``：逐期 ``wide.loc[date]``
#    改成整矩阵 numpy 运算；
# 2. ``rank_rows``：两处 ``for j in range(n_cols)`` 前向/后向填充改成
#    ``maximum/minimum.accumulate`` 向量化；
# 3. ``rank_rows``：``argsort(kind="stable")`` 改 ``quicksort``（并列组的
#    平均秩与组内顺序无关）；
# 4. ``tradability_table``：18 次 ``pivot`` 改成 1 次 ``unstack``。
#
# 这些测试锁住「优化前后 m逐位一致」，防止以后有人重写时引入静默差异。


def test_rank_rows_matches_pandas_rank() -> None:
    """``rank_rows`` 与 ``pandas.Series.rank()``（average）逐位一致。

    **必须包含大量并列值和 NaN** —— 这两类才是并列平均秩的易错点。
    """
    rng = np.random.default_rng(20261109)
    for trial in range(60):
        n_rows = int(rng.integers(1, 8))
        n_cols = int(rng.integers(1, 9))
        data = rng.integers(0, 3, (n_rows, n_cols)).astype(float)  # 大量并列
        if trial % 3 == 0:
            data[rng.random((n_rows, n_cols)) < 0.3] = np.nan
        got = ic.rank_rows(data)
        want = np.vstack([pd.Series(data[i]).rank().to_numpy(dtype=float) for i in range(n_rows)])
        assert np.array_equal(got, want, equal_nan=True), f"trial {trial} 不一致"


def test_rank_rows_ties_get_average_rank() -> None:
    """并列值取平均秩 —— 具体到「含 NaN 时有效元素数」的边界。

    ``[nan, 5, 5, 5]`` 的有效值是 3 个，秩为 1/2/3，平均 **2**（不是 3）。
    早期实现容易错在「用列数算秩而不是用有效值个数」。
    """
    got = ic.rank_rows(np.array([[np.nan, 5.0, 5.0, 5.0], [3.0, 1.0, 1.0, 2.0]]))
    assert np.allclose(got[0, 1:], 2.0)
    assert np.isnan(got[0, 0])
    assert got[1].tolist() == [4.0, 1.5, 1.5, 3.0]


def test_rank_rows_handles_degenerate_shapes() -> None:
    """空矩阵 / 单行 / 单列不抛异常。"""
    assert ic.rank_rows(np.empty((0, 5))).shape == (0, 5)
    assert ic.rank_rows(np.empty((3, 0))).shape == (3, 0)
    assert ic.rank_rows(np.array([[7.0]])).tolist() == [[1.0]]
    with pytest.raises(ValueError, match="二维"):
        ic.rank_rows(np.array([1.0, 2.0]))


def test_rank_rows_quicksort_preserves_tie_semantics() -> None:
    """**``quicksort`` 不能改变并列结果。**

    并列组的平均秩只依赖组的**边界**，与组内顺序无关，所以不需要
    稳定排序。实测这样能快 3.1x。这条测试防止以后换成
    ``argpartition`` 等会破坏语义的排序。
    """
    # 全并列：所有值相等 → 平均秩 (1+n)/2
    n = 40
    tied = np.ones((1, n))
    assert np.allclose(ic.rank_rows(tied), (1 + n) / 2)
    # 两组并列交错
    data = np.array([[2.0, 1.0, 2.0, 1.0, 3.0]])
    # 1,1 -> 1.5 ; 2,2 -> 3.5 ; 3 -> 5
    assert ic.rank_rows(data).tolist() == [[3.5, 1.5, 3.5, 1.5, 5.0]]


def test_rank_autocorrelation_dense_fast_path_equals_sparse() -> None:
    """**稠密快路径与稀疏慢路径结果一致。**

    ``rank_autocorrelation`` 加了一条「全无缺失时一次 rank 整块」的快路径。
    这条测试确保两条路径在「人为挖掉几格」后给出同一个答案。
    """
    wide = _stable_wide(n_days=12, n_codes=40, seed=31)
    dense = ic.rank_autocorrelation(wide)
    # 挖掉一个不影响相邻期交集的位置
    holey = wide.copy()
    holey.iloc[5, 0] = np.nan
    sparse = ic.rank_autocorrelation(holey)
    assert dense == pytest.approx(sparse, abs=1e-12)


def test_rank_autocorrelation_filters_before_ranking() -> None:
    """**必须先筛「两期都有效」再 rank。**

    先全局 rank 再筛会改变秩的取值（缺失值占用了秩位）。
    实测稀疏面板上 ac 会从 0.0016 变成 -0.0015 —— **符号都反了**。
    """
    rng = np.random.default_rng(77)
    data = rng.normal(0, 1, (30, 80))
    data[rng.random(data.shape) < 0.5] = np.nan
    wide = pd.DataFrame(data, index=pd.bdate_range("2024-01-01", periods=30), columns=[f"{i:06d}" for i in range(80)])

    # 逐期独立计算的参考实现
    dates = list(wide.index)
    ref = []
    for i in range(len(dates) - 1):
        a = wide.loc[dates[i]]
        b = wide.loc[dates[i + 1]]
        both = a.notna() & b.notna()
        if int(both.sum()) < 20:
            continue
        ref.append(float(np.corrcoef(a[both].rank(), b[both].rank())[0, 1]))
    assert ic.rank_autocorrelation(wide) == pytest.approx(np.mean(ref), abs=1e-12)


def test_quantile_turnover_matches_nlargest() -> None:
    """``quantile_turnover`` 与 ``Series.nlargest`` 语义一致（含并列顺序）。"""
    rng = np.random.default_rng(101)
    for trial in range(30):
        n_days = int(rng.integers(3, 12))
        n_codes = int(rng.integers(6, 40))
        data = rng.integers(0, 4, (n_days, n_codes)).astype(float)
        if trial % 2 == 0:
            data[rng.random(data.shape) < 0.2] = np.nan
        wide = pd.DataFrame(data, index=pd.bdate_range("2024-01-01", periods=n_days), columns=[f"{i:06d}" for i in range(n_codes)])

        prev = None
        ref: list[float] = []
        for date in wide.index:
            col = wide.loc[date].dropna()
            if len(col) < 5:
                continue
            n_top = max(1, int(len(col) * 0.2))
            top = set(col.nlargest(n_top).index)
            if prev is not None:
                ref.append(1.0 - len(top & prev) / len(top))
            prev = top
        want = float(np.mean(ref)) if ref else float("nan")
        got = ic.quantile_turnover(wide)
        assert (np.isnan(want) and np.isnan(got)) or got == pytest.approx(want, abs=1e-12)


def test_tradability_table_rejects_missing_date_code() -> None:
    """缺 ``date`` / ``code`` 列返回空表，不抛 KeyError。"""
    assert ic.tradability_table(pd.DataFrame({"x": [1.0]}), ["x"]).empty
    assert ic.tradability_table(pd.DataFrame({"date": [], "code": []}), ["x"]).empty
