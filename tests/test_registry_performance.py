"""因子注册表与绩效指标测试。"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from quant1.factors import registry as R
from quant1.metrics import performance as P

# ===========================================================================
# 注册表
# ===========================================================================


class TestRegistryNumbers:
    """编号只追加不重排 —— 重排会让历史引用全部指向错误的因子。"""

    @pytest.fixture(autouse=True)
    def _fresh(self):
        R.clear_cache()
        yield
        R.clear_cache()

    def test_contiguous_from_one(self):
        nums = [R.fid_number(f.fid) for f in R.registry()]
        assert nums == list(range(1, len(nums) + 1)), "编号必须从 1 连续"

    def test_no_duplicate_fid(self):
        fids = [f.fid for f in R.registry()]
        assert len(fids) == len(set(fids))

    def test_no_duplicate_legacy(self):
        legacies = [f.legacy for f in R.registry()]
        assert len(legacies) == len(set(legacies)), "旧名也不能重复"

    def test_source_counts(self):
        reg = R.registry()
        assert sum(1 for f in reg if f.source == "builtin") == 33
        assert sum(1 for f in reg if f.source == "formula") == 101
        assert sum(1 for f in reg if f.source == "zoo") > 0

    def test_sources_in_order(self):
        """builtin 在前、formula 居中、zoo 在后。"""
        sources = [f.source for f in R.registry()]
        assert sources == sorted(sources, key=["builtin", "formula", "zoo"].index)

    def test_fid_number_parsing(self):
        assert R.fid_number("f12") == 12
        assert R.fid_number("F12") == 12
        assert R.fid_number("factor12") == 12
        assert R.fid_number("12") == 12
        assert R.fid_number("garbage") == 10**9
        assert R.fid_number("") == 10**9

    def test_fid_number_unknown_sorts_last(self):
        """解析不出来的编号必须排到最后，不能排到第一条（0 会那样）。"""
        assert R.fid_number("zzz") > R.fid_number("f1")

    def test_fid_format(self):
        assert R.fid(1) == "f1"
        assert R.fid(101) == "f101"


class TestRegistryLookup:
    @pytest.fixture(autouse=True)
    def _fresh(self):
        R.clear_cache()
        yield
        R.clear_cache()

    def test_by_id_variants(self):
        target = R.fid(12)
        assert R.by_id("f12").fid == target
        assert R.by_id("F12").fid == target
        assert R.by_id("factor12").fid == target
        assert R.by_id("12").fid == target

    def test_by_id_unknown(self):
        assert R.by_id("f99999") is None

    def test_by_name_by_fid(self):
        item = R.registry()[0]
        assert R.by_name(item.fid).fid == item.fid

    def test_by_name_by_legacy(self):
        item = R.registry()[0]
        assert R.by_name(item.legacy).fid == item.fid

    def test_by_name_unknown(self):
        assert R.by_name("完全不存在的因子") is None

    def test_alpha_by_name(self):
        item = R.by_name("Alpha#7")
        assert item is not None
        assert item.source == "formula"
        assert item.alpha_no == 7

    def test_by_category_sorted(self):
        members = R.by_category("动量")
        nums = [R.fid_number(f.fid) for f in members]
        assert nums == sorted(nums)
        assert all(f.category == "动量" for f in members)

    def test_categories_respects_order(self):
        cats = R.categories()
        known = [c for c in cats if c in R.CATEGORY_ORDER]
        assert known == [c for c in R.CATEGORY_ORDER if c in known]


class TestAliases:
    """别名必须映射到**旧名**而不是编号。"""

    @pytest.fixture(autouse=True)
    def _fresh(self):
        R.clear_cache()
        yield
        R.clear_cache()

    def test_alias_resolves_to_same_semantic_factor(self):
        """**回归**：旧项目用编号映射，builtin 顺序一变就指到不相干的因子。

        实测 ``ROE -> f9`` 在新因子里是 ``boll_down20``（通道类），语义完全错位。
        """
        item = R.by_name("ret20")
        assert item is not None
        assert "mom20" in item.legacy, f"ret20 应指向 20 日动量，实际 {item.legacy}"

    def test_alias_log_value_points_to_size(self):
        item = R.by_name("log_value")
        assert item is not None
        assert "mv" in item.legacy or "cap" in item.legacy, f"log_value 应指向市值，实际 {item.legacy}"

    def test_alias_returns_the_target_factor(self):
        """别名返回**被指向的那一条**，不是独立的一条 —— 否则「同一因子」会分裂。"""
        by_alias = R.by_name("ret20")
        by_legacy = R.by_name("mom20")
        assert by_alias.fid == by_legacy.fid

    def test_alias_to_missing_factor_returns_none(self):
        """指向的因子不存在时返回 None，而不是指到错误的因子上。"""
        # ROE_TTM 在新因子库里没有（旧的 8 类基本面因子未迁移）
        assert R.by_name("ROE") is None


class TestMigrateName:
    @pytest.fixture(autouse=True)
    def _fresh(self):
        R.clear_cache()
        yield
        R.clear_cache()

    def test_dropped_duplicate_maps_to_target(self):
        """重复因子要**合并**到目标，不是丢弃 —— 历史行应合并过去。"""
        assert R.migrate_name("rev_1m") == R.by_name("mom20").fid

    def test_normal_name(self):
        assert R.migrate_name("mom20") == R.by_name("mom20").fid

    def test_unknown(self):
        assert R.migrate_name("nope") is None


class TestClassifyAlpha:
    @pytest.mark.parametrize(
        ("formula", "expected"),
        [
            ("indneutralize(close, p)", "行业中性"),
            ("rank(decay_linear(correlation(vwap, volume, 5), 3))", "量价"),
            ("stddev(returns, 20)", "波动"),
            ("-1 * ts_rank(rank(low), 9)", "通道"),
            ("ts_argmax(close, 5)", "通道"),
            ("rank(returns)", "反转"),
            ("rank(delta(close, 5))", "动量"),
        ],
    )
    def test_classification(self, formula, expected):
        assert R.classify_alpha(formula)[0] == expected

    def test_indneutralize_takes_priority(self):
        """**顺序敏感**：含 indneutralize 的公式即使也有 correlation，
        也必须先判成行业中性。"""
        formula = "correlation(indneutralize(close, p), volume, 5)"
        assert R.classify_alpha(formula)[0] == "行业中性"

    def test_basis_is_provided(self):
        _, basis = R.classify_alpha("indneutralize(x, p)")
        assert basis, "必须给出可复核的归类依据"


class TestRegistryFrames:
    @pytest.fixture(autouse=True)
    def _fresh(self):
        R.clear_cache()
        yield
        R.clear_cache()

    def test_summary_sums_to_total(self):
        frame = R.summary()
        assert frame["n"].sum() == len(R.registry())
        assert (frame["n_builtin"] + frame["n_formula"] + frame["n_zoo"] == frame["n"]).all()

    def test_to_frame_columns(self):
        frame = R.to_frame()
        assert list(frame.columns) == ["fid", "legacy", "category", "direction", "source", "alpha_no", "describe", "required"]
        assert len(frame) == len(R.registry())

    def test_to_frame_sorted_by_category_then_number(self):
        frame = R.to_frame()
        order = list(frame["category"])
        ranks = [R.CATEGORY_ORDER.index(c) if c in R.CATEGORY_ORDER else 99 for c in order]
        assert ranks == sorted(ranks)

    def test_describe_is_readable(self):
        """**回归**：旧项目直接存 Expression 对象，打印出来是 ``<Delay>``。"""
        frame = R.to_frame()
        builtin = frame[frame["source"] == "builtin"]
        bad = [text for text in builtin["describe"] if "<" in text]
        assert bad == [], f"这些 describe 仍是对象表示，不可读：{bad}"
        mom5 = frame[frame["legacy"] == "mom5"].iloc[0]["describe"]
        assert "hfq_close" in mom5
        assert "delay" in mom5


class TestGrouped:
    @pytest.fixture(autouse=True)
    def _fresh(self):
        R.clear_cache()
        yield
        R.clear_cache()

    def test_grouped_covers_all(self):
        groups = R.grouped()
        assert sum(len(v) for v in groups.values()) == len(R.registry())

    def test_grouped_keys_match_categories(self):
        assert list(R.grouped()) == R.categories()


# ===========================================================================
# 绩效指标
# ===========================================================================


def _series(n=300, seed=0, drift=0.0003, vol=0.01):
    rng = np.random.default_rng(seed)
    return np.cumprod(1 + rng.normal(drift, vol, n))


def _inputs(n=300, seed=0):
    dates = pd.date_range("2023-01-01", periods=n).to_numpy()
    strat = _series(n, seed)
    bench = _series(n, seed + 100, drift=0.0002, vol=0.008)
    hold = strat * 0.8
    pnls = np.array([100.0, -50.0, 200.0, -30.0])
    return dates, hold, strat, bench, pnls


class TestSafeRatio:
    def test_normal(self):
        assert P.safe_ratio(1.0, 0.01, 0.01) == pytest.approx(100.0)

    def test_zero_denominator(self):
        assert math.isnan(P.safe_ratio(1.0, 0.0, 0.01))

    def test_tiny_denominator(self):
        """浮点噪声不是「很小的真实值」—— 必须 NaN，不能是 1e18。"""
        assert math.isnan(P.safe_ratio(1.0, 1e-18, 0.01))

    def test_negative_denominator(self):
        assert math.isnan(P.safe_ratio(1.0, -0.01, 0.01))

    def test_nan_denominator(self):
        assert math.isnan(P.safe_ratio(1.0, float("nan"), 0.01))

    def test_zero_scale(self):
        """``scale=0`` 时只判分母 > 0。"""
        assert P.safe_ratio(2.0, 0.5, 0.0) == pytest.approx(4.0)
        assert math.isnan(P.safe_ratio(2.0, 0.0, 0.0))


class TestBasicReturns:
    def test_simple(self):
        dates = pd.to_datetime(["2023-01-01", "2024-01-01"]).to_numpy()
        out = P.calc_basic_returns(np.array([1.0, 1.2]), np.array([1.0, 1.1]), dates[0], dates[1])
        assert out["strategy_return"] == pytest.approx(0.2)
        assert out["bench_return"] == pytest.approx(0.1)
        assert out["excess_return"] == pytest.approx(0.1)

    def test_num_years_uses_days_not_bars(self):
        """年数按 365.25 天算，不是按 bar 数 —— 少交易日的一年不该算成完整一年。"""
        dates = pd.to_datetime(["2023-01-01", "2023-07-01"]).to_numpy()
        out = P.calc_basic_returns(np.array([1.0, 1.1]), np.array([1.0, 1.0]), dates[0], dates[1])
        assert out["num_years"] == pytest.approx(181 / 365.25, rel=0.01)

    def test_zero_years_safe(self):
        dates = pd.to_datetime(["2023-01-01", "2023-01-01"]).to_numpy()
        out = P.calc_basic_returns(np.array([1.0, 1.1]), np.array([1.0, 1.0]), dates[0], dates[1])
        assert out["strategy_cagr"] == 0.0


class TestVolatilityAndDd:
    def test_max_dd_negative(self):
        values = np.array([1.0, 1.2, 0.9, 1.1])
        daily = values[1:] / values[:-1] - 1
        out = P.calc_volatility_and_dd(values, values, daily, daily, daily - daily)
        assert out["strategy_max_dd"] < 0
        assert out["strategy_max_dd"] == pytest.approx(0.9 / 1.2 - 1)

    def test_monotone_up_has_no_drawdown(self):
        values = np.array([1.0, 1.1, 1.2, 1.3])
        daily = values[1:] / values[:-1] - 1
        out = P.calc_volatility_and_dd(values, values, daily, daily, daily - daily)
        assert out["strategy_max_dd"] == pytest.approx(0.0)

    def test_volatility_uses_single_annualization(self):
        """年化因子必须与模块常量一致 —— 旧项目三处写 252/243/244。"""
        values = np.array([1.0, 1.01, 1.02, 1.03, 1.04])
        daily = values[1:] / values[:-1] - 1
        out = P.calc_volatility_and_dd(values, values, daily, daily, daily - daily)
        expected = daily.std(ddof=1) * np.sqrt(244)
        assert out["strategy_volatility"] == pytest.approx(expected)


class TestRatios:
    def test_constant_series_gives_nan_not_huge(self):
        """**核心不变量**：净值恒定时夏普/IR 必须 NaN，不能是 -1892423 那种
        天文数字。旧实现 ``x / (std + 1e-9)`` 在 std=0 时算出天文数字 ——
        它看起来像一个有效指标，会直接污染因子排序。
        """
        n = 100
        daily = np.zeros(n)
        cagr = 0.0
        out = P.calc_ratios(daily, daily, daily, cagr, cagr, cagr, -0.01, -0.01, -0.01)
        assert math.isnan(out["strategy_sharpe"])
        assert math.isnan(out["information_ratio"])
        # sortino 不同：恒定净值确实「恒定跑输 3% 目标」，分母是真实的目标
        # 差距（0.000121）而不是浮点噪声，所以 -15.62 是**正确**的（不是天文
        # 数字）。旧项目同样输出这个值，迁移时保持一致。
        assert out["sortino_ratio"] == pytest.approx(-15.6205, abs=1e-3)

    def test_zero_drawdown_calmar_is_nan(self):
        """回撤为 0 时卡玛无定义（不是「无穷好」）。旧实现加 1e-9 会算 1e9。"""
        daily = _series(100, 0)[1:] / _series(100, 0)[:-1] - 1
        out = P.calc_ratios(daily, daily, daily - daily, 0.1, 0.1, 0.0, 0.0, 0.0, 0.0)
        assert math.isnan(out["strategy_calmar"])

    def test_information_ratio_equals_excess_sharpe(self):
        dates, hold, strat, bench, _ = _inputs()
        out = P.calculate_metrics(dates, hold, strat, bench, np.array([]), 100000.0, "t")
        assert out["information_ratio"] == pytest.approx(out["excess_sharpe"])

    def test_tracking_error_matches_excess_vol(self):
        dates, hold, strat, bench, _ = _inputs()
        out = P.calculate_metrics(dates, hold, strat, bench, np.array([]), 100000.0, "t")
        assert out["tracking_error"] == pytest.approx(out["excess_volatility"])

    def test_beta_of_identical_series_is_one(self):
        daily = _series(200, 0)[1:] / _series(200, 0)[:-1] - 1
        out = P.calc_ratios(daily, daily, daily - daily, 0.05, 0.05, 0.0, -0.1, -0.1, 0.0)
        assert out["beta"] == pytest.approx(1.0, rel=1e-9)

    def test_alpha_zero_for_identical_series(self):
        daily = _series(200, 0)[1:] / _series(200, 0)[:-1] - 1
        out = P.calc_ratios(daily, daily, daily - daily, 0.05, 0.05, 0.0, -0.1, -0.1, 0.0)
        assert out["alpha"] == pytest.approx(0.0, abs=1e-12)

    def test_beta_scales_linearly(self):
        rng = np.random.default_rng(0)
        bench = rng.normal(0, 0.01, 500)
        strat = bench * 2
        out = P.calc_ratios(strat, bench, strat - bench, 0.1, 0.05, 0.05, -0.1, -0.1, -0.1)
        assert out["beta"] == pytest.approx(2.0, rel=1e-6)

    def test_skewness_kurtosis_zero_when_constant(self):
        """恒定序列的偏度/峰度给 0（描述性统计的「对称」），不给 NaN。"""
        daily = np.zeros(100)
        out = P.calc_ratios(daily, daily, daily, 0.0, 0.0, 0.0, -0.01, -0.01, -0.01)
        assert out["skewness"] == 0.0
        assert out["kurtosis"] == 0.0


class TestTradeStats:
    def test_nan_pnls_excluded_from_count(self):
        """**回归**：旧实现 ``pnls.size`` 把「尚未平仓」的 NaN 也算一笔交易。

        实测同一输入旧版 ``tot_trades=4, win_ratio=0.5``，
        正确值 ``3, 0.667``。
        """
        pnls = np.array([100.0, -50.0, np.nan, 200.0])
        daily = np.array([0.01, -0.01, 0.02])
        out = P.calc_trade_stats(np.zeros(3), pnls, daily, 1.0)
        assert out["tot_trades"] == 3
        assert out["win_ratio"] == pytest.approx(2 / 3)

    def test_pl_ratio(self):
        pnls = np.array([200.0, 100.0, -50.0])
        out = P.calc_trade_stats(np.zeros(2), pnls, np.array([0.01, 0.01]), 1.0)
        assert out["pl_ratio"] == pytest.approx(150 / 50)

    def test_no_losses(self):
        out = P.calc_trade_stats(np.zeros(2), np.array([100.0]), np.array([0.01, 0.01]), 1.0)
        assert out["pl_ratio"] == 0.0

    def test_empty_pnls(self):
        out = P.calc_trade_stats(np.zeros(2), np.array([]), np.array([0.01, 0.01]), 1.0)
        assert out["tot_trades"] == 0
        assert out["win_ratio"] == 0.0

    def test_zero_years_safe(self):
        out = P.calc_trade_stats(np.zeros(2), np.array([100.0]), np.array([0.01, 0.01]), 0.0)
        assert out["trade_frequency"] == 0.0

    def test_equity_exposure(self):
        weights = np.array([0.5, 0.8, 0.2])
        out = P.calc_trade_stats(weights, np.array([]), np.array([0.01] * 3), 1.0)
        assert out["equity_exposure"] == pytest.approx(0.5)


class TestCalculateMetrics:
    def test_all_keys_present(self):
        dates, hold, strat, bench, pnls = _inputs()
        out = P.calculate_metrics(dates, hold, strat, bench, pnls, 100000.0, "t")
        required = {
            "strategy_name",
            "start_date",
            "end_date",
            "duration_years",
            "start_value",
            "end_value",
            "num_years",
            "strategy_return",
            "bench_return",
            "excess_return",
            "strategy_cagr",
            "bench_cagr",
            "excess_cagr",
            "strategy_volatility",
            "strategy_max_dd",
            "strategy_sharpe",
            "information_ratio",
            "tracking_error",
            "sortino_ratio",
            "strategy_calmar",
            "alpha",
            "beta",
            "skewness",
            "kurtosis",
            "tot_trades",
            "win_ratio",
            "pl_ratio",
            "equity_exposure",
        }
        assert required <= set(out)

    def test_end_value_uses_start_value(self):
        dates, hold, strat, bench, pnls = _inputs()
        out = P.calculate_metrics(dates, hold, strat, bench, pnls, 100000.0, "t")
        assert out["end_value"] == pytest.approx(strat[-1] * 100000.0)

    def test_length_mismatch_raises(self):
        dates, hold, strat, bench, pnls = _inputs()
        with pytest.raises(ValueError, match="长度"):
            P.calculate_metrics(dates, hold, strat, bench[:-1], pnls, 100000.0, "t")

    def test_date_length_mismatch_raises(self):
        dates, hold, strat, bench, pnls = _inputs()
        with pytest.raises(ValueError, match="日期长度"):
            P.calculate_metrics(dates[:-1], hold, strat, bench, pnls, 100000.0, "t")

    def test_date_strings_truncated_to_10(self):
        dates, hold, strat, bench, pnls = _inputs()
        out = P.calculate_metrics(dates, hold, strat, bench, pnls, 100000.0, "t")
        assert len(out["start_date"]) == 10
        assert out["start_date"].count("-") == 2


class TestClosedPnls:
    def _trades(self):
        return pd.DataFrame(
            {
                "action": ["buy", "sell", "buy", "sell", "final_hold"],
                "pnl": [0.0, 100.0, 0.0, -50.0, 300.0],
            }
        )

    def test_only_sell_counted(self):
        """**关键**：``final_hold`` 是期末浮动盈亏，没扣卖出佣金，不算已平仓。"""
        out = P.closed_pnls(self._trades())
        assert out.tolist() == [100.0, -50.0]

    def test_empty(self):
        assert P.closed_pnls(pd.DataFrame()).size == 0
        assert P.closed_pnls(None).size == 0

    def test_missing_action_column(self):
        assert P.closed_pnls(pd.DataFrame({"pnl": [1.0]})).size == 0


class TestAssembleMetrics:
    def _value_df(self, n=100):
        dates = pd.date_range("2023-01-01", periods=n)
        strat = np.linspace(1.0, 1.2, n)
        return pd.DataFrame({"strategy_value": strat, "hold_value": strat * 0.8}, index=dates)

    def test_basic(self):
        value_df = self._value_df()
        out = P.assemble_metrics(value_df, None, None, 100000.0, "t")
        assert out["strategy_name"] == "t"
        assert len(out["start_date"]) == 10

    def test_missing_columns_raises(self):
        df = pd.DataFrame({"strategy_value": [1.0, 1.1]}, index=pd.date_range("2023-01-01", periods=2))
        with pytest.raises(ValueError, match="缺少列"):
            P.assemble_metrics(df, None, None, 100000.0, "t")

    def test_bench_length_mismatch_raises(self):
        value_df = self._value_df()
        with pytest.raises(ValueError, match="基准长度"):
            P.assemble_metrics(value_df, None, np.ones(10), 100000.0, "t")

    def test_no_bench_uses_ones(self):
        value_df = self._value_df()
        out = P.assemble_metrics(value_df, None, None, 100000.0, "t")
        assert out["bench_return"] == pytest.approx(0.0)


class TestMetricsAsString:
    def test_percent_fields(self):
        out = {"strategy_cagr": 0.123, "strategy_sharpe": 1.05}
        text = P.metrics_as_string(out)
        assert "12.30%" in text
        assert "1.050" in text

    def test_pl_ratio_not_percent(self):
        """**回归**：``pl_ratio`` 是盈亏比（量级 1~3），不是收益率。

        旧实现靠 key 名猜格式，``pl_ratio`` 被乘 100 变成 ``200%``。
        """
        text = P.metrics_as_string({"pl_ratio": 2.0})
        assert "200%" not in text
        assert "2.000" in text

    def test_missing_keys_skipped(self):
        assert P.metrics_as_string({"strategy_cagr": 0.1}) != ""


# ===========================================================================
# 与旧项目一致性
# ===========================================================================


class TestPerformanceAgainstLegacy:
    @pytest.mark.parametrize("seed", [0, 7, 42])
    def test_metrics_identical(self, seed):
        """**迁移验收**：绩效指标必须与旧项目逐字段一致。"""
        legacy = pytest.importorskip("quant_code.metrics.performance_multi")

        dates, hold, strat, bench, pnls = _inputs(seed=seed)
        old = legacy.calculate_performance_metrics_multi(dates, hold, strat, bench, pnls, 100000.0, "t")
        new = P.calculate_metrics(dates, hold, strat, bench, pnls, 100000.0, "t")

        assert set(old) == set(new), f"key 不一致：{set(old) ^ set(new)}"
        for key in old:
            a, b = old[key], new[key]
            if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                av, bv = float(a), float(b)
                if math.isnan(av) and math.isnan(bv):
                    continue
                assert av == pytest.approx(bv, rel=1e-12, abs=1e-15), f"{key}: {av} vs {bv}"
            else:
                assert a == b, key
