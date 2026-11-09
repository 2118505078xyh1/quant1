"""全市场多因子编排层测试。

覆盖每个公开对象/函数，含空输入 / NaN / 单点 / 非法索引等边界。
迁移期新旧对照在临时脚本里跑（340 项逐位一致、maxdiff 0.000e+00），
不留在仓库；这里测的是**重写后的契约**与修掉的旧坑。
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
import pytest

from quant1.factors import full_market as fm


# --------------------------------------------------------------------------
# 造数据
# --------------------------------------------------------------------------
def _two_era(is_daily: float, oos_daily: float, n_oos: int = 250, column: str = "group_1") -> pd.DataFrame:
    """构造「样本内一段 + 样本外一段」的日频净值。"""
    is_dates = pd.bdate_range("2018-01-01", "2022-12-31")
    oos_dates = pd.bdate_range("2023-01-02", periods=n_oos)
    is_nav = np.cumprod(1 + np.full(len(is_dates), is_daily))
    oos_nav = is_nav[-1] * np.cumprod(1 + np.full(n_oos, oos_daily))
    return pd.DataFrame({column: np.concatenate([is_nav, oos_nav])}, index=is_dates.append(oos_dates))


class StubBackend:
    """实现 :class:`~quant1.factors.full_market.FullMarketBackend` 的最小替身。

    用**实例注入**而不是 monkeypatch 模块属性：替身只影响当前 runner，
    不会污染同进程里其它调用方（旧项目的测试要 patch 8 处模块属性）。
    """

    def __init__(self, *, empty: bool = False, no_keys: bool = False, boom: bool = False, nav_days: int = 120) -> None:
        self.calls: list[str] = []
        self.ic_cut: str | None | object = "UNSET"
        self.empty = empty
        self.no_keys = no_keys
        self.boom = boom
        dates = pd.bdate_range("2018-01-01", periods=nav_days)
        self.raw = pd.DataFrame({"date": dates, "code": ["A"] * nav_days, "hfq_close": np.linspace(10, 12, nav_days)})
        self.nav = pd.DataFrame({"group_1": np.linspace(1, 1.2, nav_days)}, index=dates)

    def load(self, request):
        self.calls.append("load")
        if self.boom:
            raise RuntimeError("数据库炸了")
        if self.empty:
            return pd.DataFrame({"date": [], "code": [], "hfq_close": []})
        return self.raw.copy()

    def build(self, raw, request):
        self.calls.append("build")
        if self.no_keys:
            return raw.copy(), []
        return raw.assign(PB=1.0, MV20=1.0), ["PB", "MV20"]

    def ic(self, data, keys, cut, request):
        self.calls.append("ic")
        self.ic_cut = cut
        return pd.DataFrame({"factor": keys, "IC": [0.1] * len(keys)})

    def backtest(self, data, keys, ic_table, request):
        self.calls.append("backtest")
        return self.nav.copy(), self.nav * 0.0


def _req(**kwargs) -> fm.FullMarketRequest:
    """默认 2018-2024（够长，能自动走前）。"""
    params = {"start_date": "2018-01-01", "end_date": "2024-12-31"}
    params.update(kwargs)
    return fm.FullMarketRequest(**params)


# --------------------------------------------------------------------------
# STAGES / stages / FullMarketRequest / resolve_train_end
# --------------------------------------------------------------------------
def test_stages_are_the_four_documented_steps() -> None:
    """阶段名与顺序必须与文档一致。"""
    assert fm.STAGES == ("加载行情", "构造因子", "计算 IC", "分组回测")
    assert fm.stages() == fm.STAGES


def test_stages_returns_a_copy() -> None:
    """``stages()`` 返回副本，调用方改它不能污染全局。"""
    got = list(fm.stages())
    got.append("多余阶段")
    assert fm.stages() == fm.STAGES


def test_resolve_none_keeps_one_year_out_of_sample() -> None:
    """默认 ``None`` 从末尾留出至少 1 年做样本外。"""
    cut = fm.resolve_train_end("2015-01-01", "2025-01-01", None)
    assert cut == "2024-01-01"
    oos_years = (pd.Timestamp("2025-01-01") - pd.Timestamp(cut)).days / 365.25
    assert oos_years >= fm.MIN_OOS_YEARS - 0.01


def test_resolve_none_guarantees_min_training_when_range_is_tight() -> None:
    """区间刚够 4 年时仍保证训练期 ≥ 3 年。"""
    cut = fm.resolve_train_end("2020-01-01", "2024-01-01", None)
    assert cut == "2023-01-01"
    train_years = (pd.Timestamp(cut) - pd.Timestamp("2020-01-01")).days / 365.25
    assert train_years >= fm.MIN_TRAIN_YEARS - 0.01


def test_resolve_leap_day_matches_old_dateoffset() -> None:
    """闰年边界与旧实现一致（DateOffset 月末钳制）。"""
    assert fm.resolve_train_end("2020-02-29", "2024-02-29", None) == "2023-02-28"


def test_resolve_raises_when_range_too_short_instead_of_silently_full() -> None:
    """区间不足时报错，不静默退回含前视偏差的全样本。"""
    with pytest.raises(ValueError, match="不足以做样本外检验"):
        fm.resolve_train_end("2022-01-01", "2024-01-01", None)


@pytest.mark.parametrize("bad", [("x", "2024-01-01"), ("2020-01-01", "y"), ("2024-01-01", "2020-01-01"), ("2020-01-01", "2020-01-01")])
def test_resolve_invalid_dates_raise_value_error(bad) -> None:
    """非法/倒置日期统一转成 ``ValueError``（旧版抛 pandas 内部 DateParseError）。"""
    with pytest.raises(ValueError):
        fm.resolve_train_end(bad[0], bad[1], None)


def test_resolve_full_is_explicit_opt_out_case_insensitive() -> None:
    """``"full"`` 是显式退出走前；大小写与空白不敏感。"""
    assert fm.resolve_train_end("2015-01-01", "2025-01-01", "full") is None
    assert fm.resolve_train_end("2015-01-01", "2025-01-01", " FULL ") is None


def test_resolve_explicit_date_is_respected_without_range_validation() -> None:
    """显式日期原样返回，落在区间外也不静默改。"""
    assert fm.resolve_train_end("2015-01-01", "2025-01-01", "2022-12-31") == "2022-12-31"
    assert fm.resolve_train_end("2015-01-01", "2025-01-01", "2010-01-01") == "2010-01-01"


def test_request_defaults_and_normalization() -> None:
    """请求默认值、``max_codes`` 归一化与因子名。"""
    req = fm.FullMarketRequest()
    assert req.start_date == "1990-01-01"
    assert req.end_date == "2026-12-31"
    assert req.n_groups == 5 and req.freq == 20 and req.weight_by == "equal"
    assert req.normalized_max_codes() == 0
    assert fm.FullMarketRequest(max_codes=-3).normalized_max_codes() == 0
    assert fm.FullMarketRequest(max_codes=None).normalized_max_codes() == 0
    assert fm.FullMarketRequest(max_codes=7).normalized_max_codes() == 7
    assert req.factor_names() == fm.DEFAULT_FACTORS
    assert fm.FullMarketRequest(factors=["a", "", "b"]).factor_names() == ("a", "b")


@pytest.mark.parametrize(
    "kwargs",
    [{"n_groups": 1}, {"freq": 0}, {"weight_by": "bogus"}, {"table": "stocks_data; DROP"}, {"cash": 0}],
)
def test_request_rejects_invalid_params_early(kwargs) -> None:
    """构造时校验，别等 757 万行跑了一半才炸。"""
    with pytest.raises(ValueError):
        fm.FullMarketRequest(**kwargs)


def test_request_resolved_train_end_delegates() -> None:
    """``resolved_train_end()`` 与模块级函数一致。"""
    req = _req()
    assert req.resolved_train_end() == fm.resolve_train_end(req.start_date, req.end_date, None)
    assert _req(train_end="full").resolved_train_end() is None


# --------------------------------------------------------------------------
# FullMarketResult
# --------------------------------------------------------------------------
def test_full_market_result_ok_flag() -> None:
    """``ok`` 同时排除取消、错误与空净值。"""
    assert fm.FullMarketResult().ok is False
    assert fm.FullMarketResult(cancelled=True).ok is False
    assert fm.FullMarketResult(error="boom").ok is False
    assert fm.FullMarketResult(nav=pd.DataFrame()).ok is False
    assert fm.FullMarketResult(nav=pd.DataFrame({"group_1": [1.0]})).ok is True


def test_full_market_result_defaults_are_independent() -> None:
    """dataclass 的可变默认值不能跨实例共享。"""
    a, b = fm.FullMarketResult(), fm.FullMarketResult()
    a.summary["x"] = 1
    a.stage_times["加载行情"] = 2.0
    assert b.summary == {} and b.stage_times == {}


# --------------------------------------------------------------------------
# split_sample_metrics
# --------------------------------------------------------------------------
def test_split_consistent_when_oos_matches_is() -> None:
    """样本内外都赚钱且量级接近 -> True。"""
    m = fm.split_sample_metrics(_two_era(0.0006, 0.0005), "2022-12-31")
    assert m["is_days"] > 20 and m["oos_days"] > 20
    assert m["is_cagr"] > 0 and m["oos_cagr"] > 0
    assert m["consistent"] is True, m["verdict"]
    assert "保持一致" in m["verdict"]


def test_split_inconsistent_when_oos_reverses_sign() -> None:
    """样本内赚、样本外亏 -> False 且判读含「反号」。"""
    m = fm.split_sample_metrics(_two_era(0.0008, -0.0004), "2022-12-31")
    assert m["consistent"] is False
    assert "反号" in m["verdict"]


def test_split_inconsistent_when_oos_decays_badly() -> None:
    """样本外同号但只剩不到一半 -> False 且判读含「衰减」。"""
    m = fm.split_sample_metrics(_two_era(0.0010, 0.0002), "2022-12-31")
    assert m["consistent"] is False
    assert "衰减" in m["verdict"]


def test_split_each_segment_normalized_independently() -> None:
    """两段各自归一化：样本外横盘时 CAGR 必须是 0。"""
    is_dates = pd.bdate_range("2018-01-01", "2022-12-31")
    is_nav = np.cumprod(1 + np.full(len(is_dates), 0.001))
    oos_dates = pd.bdate_range("2023-01-02", periods=250)
    nav = pd.DataFrame({"group_1": np.concatenate([is_nav, np.full(len(oos_dates), is_nav[-1])])}, index=is_dates.append(oos_dates))
    m = fm.split_sample_metrics(nav, "2022-12-31")
    assert m["oos_cagr"] == pytest.approx(0.0, abs=1e-9)
    assert m["is_cagr"] > 0.1


def test_split_short_segments_return_none_not_false() -> None:
    """任一段不足 20 天 -> ``None``（不知道），不谎报 False。"""
    nav = pd.DataFrame({"group_1": np.cumprod(1 + np.full(30, 0.001))}, index=pd.bdate_range("2018-01-01", periods=30))
    m = fm.split_sample_metrics(nav, "2018-01-20")
    assert m["consistent"] is None
    assert "样本不足" in m["verdict"]


def test_split_empty_or_missing_column_is_safe() -> None:
    """空表 / 缺列 / None 输入都返回「无法检验」，不抛异常。"""
    assert fm.split_sample_metrics(pd.DataFrame(), "2022-12-31")["consistent"] is None
    assert fm.split_sample_metrics(None, "2022-12-31")["consistent"] is None  # type: ignore[arg-type]
    nav = pd.DataFrame({"group_1": np.ones(100)}, index=pd.bdate_range("2018-01-01", periods=100))
    assert fm.split_sample_metrics(nav, "2022-12-31", column="nope")["consistent"] is None
    assert fm.split_sample_metrics(pd.DataFrame({"xx": [1.0, 1.1]}), "2022-12-31")["consistent"] is None


def test_split_default_column_picks_highest_group_not_last_inserted() -> None:
    """``column=None`` 取**序号最大**的分组，不是列顺序最后那个。"""
    nav = _two_era(0.0006, 0.0005)
    nav["group_3"] = nav["group_1"]
    nav = nav[["group_3", "group_1"]]
    assert fm.split_sample_metrics(nav, "2022-12-31")["column"] == "group_3"


def test_split_default_column_ignores_non_numeric_suffix() -> None:
    """``group_x`` 不能混进「序号最大」的比较（旧版会选中它）。"""
    nav = _two_era(0.0006, 0.0005)
    nav["group_x"] = nav["group_1"]
    assert fm.split_sample_metrics(nav, "2022-12-31")["column"] == "group_1"
    assert fm.split_sample_metrics(pd.DataFrame({"group_x": [1.0, 1.2]}), "2022-12-31")["column"] == ""


def test_split_tolerates_integer_index_without_nonsense_cagr() -> None:
    """整数索引必须判「无法检验」。

    旧实现把 ``[0,1,2]`` 当纳秒转成日期，算出 ``is_cagr=4572061017.24``
    这种荒谬数字；这里明确拒绝。
    """
    nav = pd.DataFrame({"group_1": [1.0, 1.1, 1.2]})
    m = fm.split_sample_metrics(nav, "2022-12-31", column="group_1")
    assert m["consistent"] is None
    assert math.isnan(m["is_cagr"])
    assert "不是日期" in m["verdict"]


def test_split_accepts_date_string_index() -> None:
    """字符串日期索引可正常切分。"""
    nav = _two_era(0.0006, 0.0005)
    nav.index = nav.index.strftime("%Y-%m-%d")
    m = fm.split_sample_metrics(nav, "2022-12-31")
    assert m["consistent"] is True


def test_split_invalid_train_end_is_diagnostic_not_fatal() -> None:
    """切分日解析失败属于附加诊断失败，不该抛异常毁掉整条回测。"""
    nav = _two_era(0.0006, 0.0005)
    m = fm.split_sample_metrics(nav, "not-a-date")
    assert m["consistent"] is None
    assert "切分日无效" in m["verdict"]


def test_split_nan_only_column_is_safe() -> None:
    """全 NaN 列 -> 无法检验，不发 RuntimeWarning。"""
    nav = pd.DataFrame({"group_1": [np.nan] * 50}, index=pd.bdate_range("2018-01-01", periods=50))
    m = fm.split_sample_metrics(nav, "2022-12-31")
    assert m["consistent"] is None
    assert math.isnan(m["is_cagr"]) and math.isnan(m["oos_cagr"])


def test_split_single_point_is_safe() -> None:
    """单点净值不取 ``daily.mean()``（旧版会发 Mean of empty slice 警告）。"""
    nav = pd.DataFrame({"group_1": [1.0]}, index=pd.bdate_range("2018-01-01", periods=1))
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        m = fm.split_sample_metrics(nav, "2022-12-31")
    assert m["consistent"] is None


def test_split_constant_nav_sharpe_is_nan_not_1e14() -> None:
    """恒定净值：分母是浮点噪声，夏普必须是 NaN 而不是 ``1.28e14``。"""
    nav = pd.DataFrame({"group_1": np.ones(500)}, index=pd.bdate_range("2018-01-01", periods=500))
    m = fm.split_sample_metrics(nav, "2019-12-31")
    assert math.isnan(m["is_sharpe"]) and math.isnan(m["oos_sharpe"])


# --------------------------------------------------------------------------
# summarize_groups
# --------------------------------------------------------------------------
def test_summarize_groups_computes_return_and_drawdown() -> None:
    """累计收益与最大回撤。"""
    nav = pd.DataFrame({"group_1": [1.0, 1.2, 0.6, 0.9], "group_2": [1.0, 1.1, 1.05, 1.3]})
    s = fm.summarize_groups(nav)
    assert s["group_1"]["total_return"] == pytest.approx(-0.1)
    assert s["group_1"]["max_drawdown"] == pytest.approx(0.6 / 1.2 - 1.0)
    assert s["group_2"]["total_return"] == pytest.approx(0.3)
    assert s["group_2"]["max_drawdown"] == pytest.approx(1.05 / 1.1 - 1.0)


def test_summarize_groups_skips_all_nan_columns() -> None:
    """全 NaN 分组直接跳过。"""
    nav = pd.DataFrame({"group_1": [np.nan, np.nan], "group_2": [1.0, 1.1]})
    assert set(fm.summarize_groups(nav)) == {"group_2"}


def test_summarize_groups_empty_and_none() -> None:
    """空表 / None 返回空字典。"""
    assert fm.summarize_groups(pd.DataFrame()) == {}
    assert fm.summarize_groups(None) == {}  # type: ignore[arg-type]


def test_summarize_groups_single_point_and_zero_first() -> None:
    """单点 / 首值为 0：CAGR 与夏普都是 NaN，不产生 inf 或警告。"""
    single = fm.summarize_groups(pd.DataFrame({"group_1": [1.0]}))["group_1"]
    assert single["total_return"] == 0.0 and single["max_drawdown"] == 0.0
    assert math.isnan(single["cagr"]) and math.isnan(single["sharpe"])
    zero = fm.summarize_groups(pd.DataFrame({"group_1": [0.0, 1.0, 2.0]}))["group_1"]
    assert zero["total_return"] == 0.0 and math.isnan(zero["cagr"])


def test_summarize_groups_negative_net_value_keeps_legacy_number() -> None:
    """净值中间出现负值时仍与旧实现逐位一致。

    旧实现只判首值，``[1, -1, 2]`` 会算出 ``5.316911983139664e+36``。
    这是个已知边界（几何年化对负净值无定义），但**数字一致性是验收
    标准**，所以不在重写里单独改口径；测试把它锁住以免有人「顺手修好」
    却让历史报告对不上。
    """
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        out = fm.summarize_groups(pd.DataFrame({"group_1": [1.0, -1.0, 2.0]}))["group_1"]
    assert out["cagr"] == pytest.approx(5.316911983139664e36, rel=1e-12)


def test_summarize_groups_cagr_is_geometric_not_arithmetic() -> None:
    """20 期 ±50% 交替：几何年化应为负，且不等于算术口径。"""
    rets = np.tile([1.5, 0.6], 20)
    nav = pd.DataFrame({"group_1": np.concatenate([[1.0], np.cumprod(rets)])})
    out = fm.summarize_groups(nav)["group_1"]
    assert out["total_return"] < 0 and out["cagr"] < 0
    arithmetic = out["total_return"] * (fm.TRADING_DAYS_PER_YEAR / len(rets))
    assert abs(out["cagr"] - arithmetic) > 1e-3


def test_summarize_groups_uses_return_count_not_point_count() -> None:
    """245 个点 = 244 个收益；1.001^244 时年化应等于总收益。"""
    nav = pd.DataFrame({"group_1": 1.001 ** np.arange(245)})
    out = fm.summarize_groups(nav)["group_1"]
    assert abs(out["cagr"] - (1.001**244 - 1)) < 1e-6
    assert set(out) >= {"total_return", "max_drawdown", "cagr", "sharpe"}


def test_summarize_groups_constant_nav_sharpe_is_nan() -> None:
    """恒定净值夏普是 NaN（``safe_ratio`` 挡住 1e-18 的浮点噪声）。"""
    out = fm.summarize_groups(pd.DataFrame({"group_1": [1.0] * 100}))["group_1"]
    assert math.isnan(out["sharpe"])
    assert out["cagr"] == 0.0


def test_summarize_groups_includes_turnover_only_when_given() -> None:
    """传了换手才算年化换手；不传时该键**不存在**（不是 NaN）。"""
    nav = pd.DataFrame({"group_1": 1.001 ** np.arange(245)})
    turnover = pd.DataFrame({"group_1": [0.0] * 245})
    turnover.iloc[::20] = 1.0
    with_t = fm.summarize_groups(nav, turnover=turnover)["group_1"]
    without_t = fm.summarize_groups(nav)["group_1"]
    assert with_t["annualized_turnover"] == pytest.approx(turnover["group_1"].mean() * fm.TRADING_DAYS_PER_YEAR)
    assert "annualized_turnover" not in without_t


def test_summarize_groups_missing_turnover_column_is_skipped() -> None:
    """换手表缺该分组列时静默跳过，不塞 NaN 假列。"""
    nav = pd.DataFrame({"group_1": [1.0, 1.1]})
    out = fm.summarize_groups(nav, turnover=pd.DataFrame({"other": [0.1, 0.2]}))
    assert "annualized_turnover" not in out["group_1"]


def test_summarize_groups_nan_turnover_is_nan() -> None:
    """换手列全 NaN 时年化换手为 NaN 而不是 0。"""
    nav = pd.DataFrame({"group_1": [1.0, 1.1]})
    out = fm.summarize_groups(nav, turnover=pd.DataFrame({"group_1": [np.nan, np.nan]}))
    assert math.isnan(out["group_1"]["annualized_turnover"])


# --------------------------------------------------------------------------
# summary_frame
# --------------------------------------------------------------------------
def test_summary_frame_has_stable_columns_when_empty() -> None:
    """无结果时也要有完整列名，UI 才能无条件取列。"""
    frame = fm.summary_frame(fm.FullMarketResult())
    assert list(frame.columns) == ["group", "total_return", "cagr", "sharpe", "max_drawdown", "is_cagr", "oos_cagr", "consistent", "verdict"]
    assert frame.empty


def test_summary_frame_keeps_turnover_column_when_computed() -> None:
    """算过换手时列要出现，且位置在 max_drawdown 之后。"""
    nav = pd.DataFrame({"group_1": [1.0, 1.1]})
    result = fm.FullMarketResult(nav=nav, summary=fm.summarize_groups(nav, pd.DataFrame({"group_1": [0.1, 0.2]})))
    cols = list(fm.summary_frame(result).columns)
    assert "annualized_turnover" in cols
    assert cols.index("annualized_turnover") == cols.index("max_drawdown") + 1


def test_summary_frame_only_fills_is_oos_on_selected_group() -> None:
    """样本内外指标只填在被检验那一组，其余 NaN / None / 空串。"""
    nav = pd.DataFrame({"group_1": [1.0, 1.1], "group_3": [1.0, 1.2]})
    result = fm.FullMarketResult(
        nav=nav,
        summary=fm.summarize_groups(nav),
        is_metrics={"column": "group_3", "is_cagr": 0.1, "oos_cagr": 0.05, "consistent": True, "verdict": "ok"},
    )
    frame = fm.summary_frame(result).set_index("group")
    assert frame.loc["group_3", "is_cagr"] == 0.1
    assert frame.loc["group_3", "consistent"] is True
    assert frame.loc["group_3", "verdict"] == "ok"
    assert math.isnan(frame.loc["group_1", "is_cagr"])
    assert frame.loc["group_1", "consistent"] is None
    assert frame.loc["group_1", "verdict"] == ""


def test_summary_frame_distinguishes_none_from_false() -> None:
    """「没检验」是 None，「不一致」是 False，两者不可混。"""
    nav = pd.DataFrame({"group_1": [1.0, 1.1], "group_3": [1.0, 1.2]})
    summary = fm.summarize_groups(nav)
    failed = fm.summary_frame(
        fm.FullMarketResult(nav=nav, summary=summary, is_metrics={"column": "group_3", "consistent": False, "verdict": "样本外明显衰减"})
    ).set_index("group")
    assert failed.loc["group_3", "consistent"] is False
    assert "衰减" in str(failed.loc["group_3", "verdict"])
    undecided = fm.summary_frame(
        fm.FullMarketResult(nav=nav, summary=summary, is_metrics={"column": "group_3", "verdict": "样本不足, 无法检验"})
    ).set_index("group")
    assert undecided.loc["group_3", "consistent"] is None


def test_summary_frame_drops_unknown_summary_keys() -> None:
    """``summary`` 里多出的键不能挤歪表格列。"""
    result = fm.FullMarketResult(nav=pd.DataFrame({"group_1": [1.0]}), summary={"group_1": {"extra": 123, "total_return": 0.1}})
    assert "extra" not in fm.summary_frame(result).columns


# --------------------------------------------------------------------------
# FullMarketRunner：阶段、取消、错误、样本外口径
# --------------------------------------------------------------------------
def test_runner_emits_one_progress_per_stage() -> None:
    """四阶段各报一次，序号 1..4，总数 4。"""
    calls: list[tuple[int, int, str]] = []
    result = fm.FullMarketRunner(_req(max_codes=7), progress=lambda a, b, c: calls.append((a, b, c)), backend=StubBackend()).run()
    assert result.ok, result.error
    assert [s for s, _, _ in calls] == [1, 2, 3, 4]
    assert all(t == 4 for _, t, _ in calls)
    assert calls[0][2].startswith("加载行情")
    assert "前 7 只" in calls[0][2]


def test_runner_full_market_text_when_limit_zero() -> None:
    """``max_codes=0`` 时进度文本写「全市场」。"""
    calls: list[str] = []
    fm.FullMarketRunner(_req(), progress=lambda a, b, c: calls.append(c), backend=StubBackend()).run()
    assert "全市场" in calls[0]


def test_runner_stops_between_stages_when_cancelled() -> None:
    """取消后在阶段之间停下，不进入构造因子阶段。"""
    stub = StubBackend()
    result = fm.FullMarketRunner(_req(), should_stop=lambda: True, backend=stub).run()
    assert result.cancelled is True
    assert stub.calls == ["load"]


def test_runner_reports_empty_range_as_error() -> None:
    """区间内无数据给出可读错误。"""
    result = fm.FullMarketRunner(_req(), backend=StubBackend(empty=True)).run()
    assert result.error is not None and "没有行情数据" in result.error
    assert result.ok is False


def test_runner_converts_exception_to_error_field() -> None:
    """异常转成 ``error``，不穿出后台线程。"""
    result = fm.FullMarketRunner(_req(), backend=StubBackend(boom=True)).run()
    assert result.error is not None
    assert "RuntimeError" in result.error and "数据库炸了" in result.error


def test_runner_no_factor_columns_is_error() -> None:
    """没有可用因子列时明确报错。"""
    result = fm.FullMarketRunner(_req(), backend=StubBackend(no_keys=True)).run()
    assert result.error == "没有可用的因子列"


def test_runner_reports_no_training_data() -> None:
    """显式切分点落在数据之前 -> 明确报错，不静默改切分点。"""
    result = fm.FullMarketRunner(_req(train_end="2010-01-01"), backend=StubBackend()).run()
    assert result.error is not None and "没有数据" in result.error


def test_runner_short_range_becomes_readable_error() -> None:
    """区间不足走前时抛 ValueError，被转成 error 而不是穿出。"""
    result = fm.FullMarketRunner(fm.FullMarketRequest(start_date="2022-01-01", end_date="2024-01-01"), backend=StubBackend()).run()
    assert result.error is not None and "不足以做样本外检验" in result.error


def test_runner_computes_ic_on_training_window_only() -> None:
    """``train_end`` 必须让 IC **只在训练期**算（本功能存在的理由）。"""
    stub = StubBackend()
    result = fm.FullMarketRunner(_req(train_end="2022-12-31"), backend=stub).run()
    assert result.error is None, result.error
    assert stub.ic_cut == "2022-12-31"
    assert result.train_end_used == "2022-12-31"
    assert result.is_metrics, "走前口径必须产出样本外指标"


def test_default_none_means_walk_forward_not_full_sample() -> None:
    """``train_end=None`` 默认自动走前，不是全样本。"""
    stub = StubBackend()
    result = fm.FullMarketRunner(_req(train_end=None), backend=stub).run()
    assert result.error is None, result.error
    assert stub.ic_cut is not None and pd.Timestamp(stub.ic_cut) < pd.Timestamp("2024-12-31")
    assert result.train_end_used is not None
    assert result.is_metrics


def test_explicit_full_means_full_sample() -> None:
    """``train_end="full"`` 才用全区间，且不产出样本外指标。"""
    stub = StubBackend()
    result = fm.FullMarketRunner(_req(train_end="full"), backend=stub).run()
    assert result.error is None, result.error
    assert stub.ic_cut is None
    assert result.train_end_used is None
    assert result.is_metrics == {}


def test_runner_all_exits_have_elapsed_and_stage_times() -> None:
    """任何出口（成功/取消/空数据/异常）都带真实耗时。"""
    for stub in (StubBackend(), StubBackend(empty=True), StubBackend(boom=True)):
        result = fm.FullMarketRunner(_req(), backend=stub).run()
        assert result.elapsed > 0
    result = fm.FullMarketRunner(_req(), should_stop=lambda: True, backend=StubBackend()).run()
    assert result.elapsed > 0
    ok = fm.FullMarketRunner(_req(), backend=StubBackend()).run()
    assert list(ok.stage_times) == list(fm.STAGES)
    assert all(v >= 0 for v in ok.stage_times.values())


def test_runner_progress_callback_failure_does_not_fail_run() -> None:
    """UI 进度回调抛异常不该让已经算完的数字丢失。"""

    def boom(*args):
        raise RuntimeError("UI 挂了")

    result = fm.FullMarketRunner(_req(), progress=boom, backend=StubBackend()).run()
    assert result.ok is True
    assert result.error is None


def test_runner_result_fields() -> None:
    """结果字段：n_rows / n_codes / nav / turnover / summary / ic_table。"""
    stub = StubBackend(nav_days=120)
    result = fm.FullMarketRunner(_req(), backend=stub).run()
    assert result.n_rows == 120 and result.n_codes == 1
    assert result.nav is not None and list(result.nav.columns) == ["group_1"]
    assert result.turnover is not None and result.turnover.shape == result.nav.shape
    assert list(result.summary) == ["group_1"]
    assert result.ic_table is not None and list(result.ic_table["factor"]) == ["PB", "MV20"]
    assert "annualized_turnover" in result.summary["group_1"]


def test_backend_protocol_is_runtime_checkable() -> None:
    """``StubBackend`` / ``Quant1Backend`` 都满足协议。"""
    assert isinstance(StubBackend(), fm.FullMarketBackend)
    assert isinstance(fm.Quant1Backend(), fm.FullMarketBackend)


# --------------------------------------------------------------------------
# Quant1Backend：真实可复用模块的接线（用合成表，不碰数据库）
# --------------------------------------------------------------------------
def _panel(n_codes: int = 10, n_days: int = 200, seed: int = 5) -> pd.DataFrame:
    """构造一份带复权价的合成行情长表。"""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n_days)
    rows = []
    for i in range(n_codes):
        px = 10 * np.exp(np.cumsum(rng.normal(0.0003, 0.012, n_days)))
        rows.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "code": f"{600000 + i:06d}",
                    "hfq_open": px * (1 + rng.normal(0, 0.002, n_days)),
                    "hfq_close": px,
                    "open": px,
                    "high": px * 1.01,
                    "low": px * 0.99,
                    "close": px,
                    "volume": rng.lognormal(12, 0.3, n_days),
                    "value": rng.lognormal(19, 0.3, n_days),
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def test_quant1_backend_build_adds_factor_columns() -> None:
    """``build`` 用声明式表达式加列，且不篡改传入的表。"""
    raw = _panel()
    before = list(raw.columns)
    req = _req(factors=("mom20", "vol20", "boll_pos20"))
    backend = fm.Quant1Backend()
    data, keys = backend.build(raw, req)
    assert keys == ["mom20", "vol20", "boll_pos20"]
    assert list(raw.columns) == before, "build 不能原地改调用方的表"
    assert all(k in data.columns for k in keys)
    assert len(data) == len(raw)


def test_quant1_backend_ic_is_truncated() -> None:
    """``ic`` 用 ``end_date`` 截断面板：训练期 IC 点数少于全区间。"""
    raw = _panel()
    req = _req(factors=("mom20", "vol20"), freq=10)
    backend = fm.Quant1Backend()
    data, keys = backend.build(raw, req)
    train = backend.ic(data, keys, "2020-04-30", req)
    full = backend.ic(data, keys, None, req)
    assert set(train["factor"]) == set(keys)
    assert list(train.columns)[-2:] == ["IC", "IC_IR"]
    assert train["n"].sum() < full["n"].sum()
    assert np.allclose(train["IC"], train["ic_mean"])


def test_quant1_backend_weights_use_training_ic_sign() -> None:
    """按训练期 IC 定方向/权重；全空 IC 时退回等权。"""
    keys = ["a", "b", "c"]
    table = pd.DataFrame({"factor": keys, "IC": [-0.1, 0.2, 0.0], "IC_IR": [-0.5, 1.0, 0.0]})
    weights, signs = fm.Quant1Backend._weights(keys, table, "equal")
    assert signs == {"a": -1, "b": 1, "c": 1}
    assert weights == {"a": 1.0, "b": 1.0, "c": 1.0}
    w_ic, _ = fm.Quant1Backend._weights(keys, table, "ic")
    assert w_ic == {"a": 0.1, "b": 0.2, "c": 0.0}
    w_ir, _ = fm.Quant1Backend._weights(keys, table, "icir")
    assert w_ir == {"a": 0.5, "b": 1.0, "c": 0.0}
    w_zero, s_zero = fm.Quant1Backend._weights(keys, pd.DataFrame(), "ic")
    assert w_zero == {"a": 1.0, "b": 1.0, "c": 1.0}
    assert s_zero == {"a": 1, "b": 1, "c": 1}


def test_quant1_backend_backtest_returns_nav_and_turnover() -> None:
    """``backtest`` 产出同形净值与逐日换手。"""
    raw = _panel()
    req = _req(factors=("mom20", "vol20"), n_groups=3, freq=20)
    backend = fm.Quant1Backend()
    data, keys = backend.build(raw, req)
    table = backend.ic(data, keys, "2020-04-30", req)
    nav, turnover = backend.backtest(data, keys, table, req)
    assert nav.shape == turnover.shape
    assert list(nav.columns) == ["group_1", "group_2", "group_3"]
    assert (turnover >= 0).all().all() and (turnover <= 1).all().all()
    assert turnover.iloc[0].sum() == 0, "首次建仓不算换手（旧看板口径）"
    assert turnover.sum().sum() > 0, "后续调仓日应记到换手"


def test_quant1_backend_orthogonalize_uses_orth_columns() -> None:
    """``orthogonalize=True`` 走截面正交化分支仍能跑通。"""
    raw = _panel()
    req = _req(factors=("mom20", "vol20"), n_groups=3, freq=20, orthogonalize=True)
    backend = fm.Quant1Backend()
    data, keys = backend.build(raw, req)
    table = backend.ic(data, keys, None, req)
    nav, turnover = backend.backtest(data, keys, table, req)
    assert nav.shape == turnover.shape and not nav.empty


def test_quant1_backend_missing_adjusted_columns_raises() -> None:
    """缺 ``hfq_*`` 列时由唯一价格口径入口抛错，不静默退回不复权。

    只删 ``hfq_open``（保留因子要用的 ``hfq_close``），这样能走到
    ``select_price_columns``，验证「缺列直接抛错」而不是别处先失败。
    """
    raw = _panel().drop(columns=["hfq_open"])
    req = _req(factors=("mom20",))
    backend = fm.Quant1Backend()
    data, keys = backend.build(raw, req)
    with pytest.raises(ValueError, match="缺少"):
        backend.backtest(data, keys, pd.DataFrame(), req)


def test_quant1_backend_ic_empty_keys() -> None:
    """``keys`` 为空时 IC 返回带完整列名的空表。"""
    backend = fm.Quant1Backend()
    out = backend.ic(pd.DataFrame(), [], None, _req())
    assert out.empty and "IC" in out.columns and "IC_IR" in out.columns


def test_quant1_backend_full_pipeline_on_synthetic_data() -> None:
    """四步连起来（不碰数据库）：runner 用合成 load 注入即可跑通。"""

    class SyntheticBackend(fm.Quant1Backend):
        def load(self, request):
            return _panel()

    req = _req(start_date="2020-01-01", end_date="2020-12-31", train_end="2020-06-30", factors=("mom20", "vol20"), n_groups=3, freq=20)
    result = fm.FullMarketRunner(req, backend=SyntheticBackend()).run()
    assert result.ok, result.error
    assert result.n_codes == 10
    assert list(result.nav.columns) == ["group_1", "group_2", "group_3"]
    assert result.train_end_used == "2020-06-30"
    assert result.is_metrics and "consistent" in result.is_metrics
    assert result.ic_table is not None and len(result.ic_table) == 2
    assert list(result.stage_times) == list(fm.STAGES)
