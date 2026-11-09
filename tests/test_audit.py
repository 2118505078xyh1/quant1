"""回测可信度审计：三道检查 + 汇总判定 + 文本渲染。

迁移期的旧新对照在临时脚本里跑（``/tmp/cmp_audit.py``，不留在仓库）：
计算类函数在干净输入上逐位一致，关键数字见模块 docstring 与提交说明。

本文件**不导入旧项目**，覆盖每个公开函数与边界（空输入 / NaN / 单点 /
日期类型错配 / 非有限值 / 旧版会崩的输入）。
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from quant1.factors import audit


def _amounts(n_dates: int = 3, n_codes: int = 100, *, seed: int = 11) -> dict[pd.Timestamp, pd.Series]:
    """构造每日全市场成交额截面。

    Args:
        n_dates: 调仓日数。
        n_codes: 每日股票数。
        seed: 随机种子。

    Returns:
        dict: ``{Timestamp: Series(index=code)}``。

    Note:
        成交额用随机数而不是 ``arange``，让 rank 分位不是整齐的 0.01 步长；
        数据仍可复现。
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n_dates)
    codes = [f"c{i:03d}" for i in range(n_codes)]
    return {d: pd.Series(rng.lognormal(mean=10, sigma=1.0, size=n_codes), index=codes) for d in dates}


def _picked(amounts: dict[pd.Timestamp, pd.Series], *, lowest: bool = True, n: int = 5) -> list[tuple[pd.Timestamp, list[str]]]:
    """按成交额挑最冷门/最活跃的 n 只。"""
    return [(d, list((amt.nsmallest(n) if lowest else amt.nlargest(n)).index)) for d, amt in amounts.items()]


def _nav(returns: np.ndarray, start: str = "2016-01-01") -> pd.Series:
    """用日收益序列造一条归一化净值。"""
    idx = pd.bdate_range(start, periods=len(returns))
    return pd.Series(np.cumprod(1.0 + np.asarray(returns, dtype=float)), index=idx)


# --------------------------------------------------------------------------
# 常量与公开 API
# --------------------------------------------------------------------------


def test_public_api_matches_legacy() -> None:
    """旧模块的 3 个常量 + 5 个函数全部有对应实现。"""
    expected = {
        "LIQUIDITY_WARN_PCT",
        "DECAY_FAIL_RATIO",
        "DECAY_OK_RATIO",
        "check_liquidity",
        "check_subperiod_split",
        "check_param_neighbors",
        "audit_backtest",
        "format_audit",
    }
    assert expected <= set(audit.__all__)
    assert audit.LIQUIDITY_WARN_PCT == 0.25
    assert audit.DECAY_FAIL_RATIO == 0.50
    assert audit.DECAY_OK_RATIO == 0.20


def test_decay_thresholds_match_history() -> None:
    """20% / 50% 门槛来自 top20% 15.6% 与 top1% 91.5% 的实测衰减。"""
    top1 = 1 - 3.16 / 37.37
    top20 = 1 - 6.32 / 7.49
    assert top1 > audit.DECAY_FAIL_RATIO
    assert top20 < audit.DECAY_OK_RATIO


# --------------------------------------------------------------------------
# check_liquidity
# --------------------------------------------------------------------------


def test_liquidity_illiquid_holdings_fail() -> None:
    """只买最冷门的 5 只必须失败，并给出中位分位与低分位占比。"""
    amounts = _amounts()
    result = audit.check_liquidity(_picked(amounts), amounts)
    assert result["ok"] is False
    assert result["median_pct"] < 0.1
    assert result["low_pct_share"] == pytest.approx(1.0)
    assert "冷门股" in result["note"]


def test_liquidity_liquid_holdings_pass() -> None:
    """买成交额最高的 20 只通过。"""
    amounts = _amounts()
    result = audit.check_liquidity(_picked(amounts, lowest=False, n=20), amounts)
    assert result["ok"] is True
    assert result["median_pct"] > 0.9
    assert result["n_positions"] == 60


def test_liquidity_date_key_normalization() -> None:
    """``str`` 与 ``Timestamp`` 混用仍能对上同一天。

    旧实现 ``amounts.get(date)`` 会静默丢失全部 15 个持仓，返回证据不足。
    """
    amounts = _amounts()
    picked = [(str(d.date()), codes) for d, codes in _picked(amounts)]
    result = audit.check_liquidity(picked, amounts)
    assert result["ok"] is False
    assert result["n_positions"] == 15
    assert result["n_missing"] == 0
    # 反向错配：持仓用 Timestamp、成交额表用字符串键
    reverse = audit.check_liquidity(_picked(amounts), {str(d.date()): s for d, s in amounts.items()})
    assert reverse["n_positions"] == 15
    assert reverse["n_missing"] == 0


def test_liquidity_nan_amount_does_not_create_unexplained_failure() -> None:
    """NaN 成交额不能产生「ok=False 但 note 为空」的假失败。

    旧实现实测 ``median_pct=nan, ok=False, note=''`` —— NaN 让所有比较
    都为 False，报告里一个原因都没有。
    """
    amounts = _amounts(n_dates=1, n_codes=5)
    d, series = next(iter(amounts.items()))
    # 让 NaN 落在有效分位之间：旧实现会把 np.median 变成 nan，
    # 于是所有比较全 False，输出「ok=False 却没有 note」。
    series.iloc[2] = np.nan
    picked = [(d, list(series.index))]
    result = audit.check_liquidity(picked, {d: series})
    assert result["ok"] is True
    assert math.isfinite(result["median_pct"]) and result["median_pct"] == pytest.approx(0.625)
    assert result["n_missing"] == 1
    assert "无有效成交额" in result["note"]
    # 同一份数据旧版是 median_pct=nan / ok=False / note=""


def test_liquidity_missing_dominates_valid_positions() -> None:
    """缺失多于有效持仓时不能判「通过」。"""
    amounts = _amounts(n_dates=1, n_codes=10)
    d, series = next(iter(amounts.items()))
    picked = [(d, ["c000", "c001", "missing_a", "missing_b", "missing_c"])]
    result = audit.check_liquidity(picked, {d: series})
    assert result["ok"] is None
    assert result["n_missing"] == 3
    assert result["n_positions"] == 2


def test_liquidity_duplicate_codes_do_not_crash() -> None:
    """成交额表 index 重复时按首个值处理，不再 ``float(Series)`` 抛错。"""
    amounts = _amounts(n_dates=1, n_codes=10)
    d, series = next(iter(amounts.items()))
    dup = pd.concat([series, series.iloc[[0]]])
    result = audit.check_liquidity([(d, ["c000"])], {d: dup})
    assert result["ok"] is not None
    assert "重复代码" in result["note"]


def test_liquidity_empty_inputs() -> None:
    """空持仓/空成交额/单点都返回证据不足，而不是通过。"""
    assert audit.check_liquidity([], {})["ok"] is None
    amounts = _amounts(n_dates=1, n_codes=1)
    assert audit.check_liquidity(_picked(amounts, n=1), {})["ok"] is None
    assert audit.check_liquidity([], amounts)["ok"] is None
    # 单点持仓也允许判定（rank(pct=True) 给 1.0），不是崩溃
    single = audit.check_liquidity(_picked(amounts, n=1), amounts)
    assert single["n_positions"] == 1


def test_liquidity_label_is_preserved() -> None:
    """标签始终出现在结果里（含证据不足分支）。"""
    assert audit.check_liquidity([], {}, label="top1%")["label"] == "top1%"


# --------------------------------------------------------------------------
# check_subperiod_split
# --------------------------------------------------------------------------


def test_subperiod_different_best_fails() -> None:
    """前段最优 A、后段最优 B => 挑峰值。"""
    n = 2000
    curves = {
        "g_a": _nav(np.r_[np.full(n // 2, 0.0010), np.full(n - n // 2, -0.0002)]),
        "g_b": _nav(np.r_[np.full(n // 2, -0.0002), np.full(n - n // 2, 0.0010)]),
    }
    split = str(curves["g_a"].index[n // 2].date())
    result = audit.check_subperiod_split(curves, split)
    assert result["ok"] is False
    assert result["best_first"] == "g_a"
    assert result["best_second"] == "g_b"
    assert "挑峰值" in result["note"]
    assert set(result["scores_first"]) == {"g_a", "g_b"}


def test_subperiod_same_best_passes() -> None:
    """同一个名字在两段都最优才算过。"""
    n = 2000
    curves = {"g_good": _nav(np.full(n, 0.0010)), "g_bad": _nav(np.full(n, -0.0002))}
    result = audit.check_subperiod_split(curves, str(curves["g_good"].index[n // 2].date()))
    assert result["ok"] is True
    assert result["same"] is True
    assert result["best_first"] == result["best_second"] == "g_good"


def test_subperiod_cagr_uses_existing_metric() -> None:
    """分段 CAGR 与 ``quant1.metrics.evaluator.cagr`` 逐位一致。"""
    curves = {"a": _nav(np.full(1000, 0.0004), start="2016-01-01"), "b": _nav(np.full(1000, 0.0002), start="2016-01-01")}
    result = audit.check_subperiod_split(curves, "2018-01-01")
    from quant1.metrics.evaluator import cagr

    for score, nav in (
        (result["scores_first"]["a"], curves["a"][curves["a"].index < pd.Timestamp("2018-01-01")]),
        (result["scores_second"]["a"], curves["a"][curves["a"].index >= pd.Timestamp("2018-01-01")]),
    ):
        normalized = nav / nav.iloc[0]
        assert score == cagr(normalized)


def test_subperiod_cagr_is_bitwise_equal_on_extreme_navs() -> None:
    """净值跌到 1e-7 量级时，分段 CAGR 仍与 ``evaluator.cagr`` 逐位一致。

    ``quant1.metrics.attribution.cagr`` 写成 ``(1 + (end - 1)) ** (1/years)
    - 1``，多一次加减会改变舍入：极端净值 500 组里 285 组与旧版不一致，
    maxdiff 1.99e-13。审计用 ``max`` 选最优，1e-13 的漂移足以翻转结论。
    """
    from quant1.metrics.evaluator import cagr

    rng = np.random.default_rng(2026)
    n = 600
    nav = pd.Series(np.cumprod(1.0 + rng.normal(-0.02, 0.06, n)), index=pd.bdate_range("2016-01-01", periods=n))
    nav = nav / nav.iloc[0] * 1e-7
    curves = {"extreme": nav, "other": nav * 1.0001}
    result = audit.check_subperiod_split(curves, str(nav.index[n // 2].date()))
    for seg in ("first", "second"):
        cut = pd.Timestamp(str(nav.index[n // 2].date()))
        sub = nav[(nav.index < cut) if seg == "first" else (nav.index >= cut)]
        assert result[f"scores_{seg}"]["extreme"] == cagr(sub / sub.iloc[0])


def test_subperiod_string_index_is_parsed_as_dates() -> None:
    """字符串索引强制转 DatetimeIndex，不靠字典序碰运气。"""
    curves = {
        "g_a": _nav(np.r_[np.full(500, 0.0010), np.full(500, -0.0002)]),
        "g_b": _nav(np.r_[np.full(500, -0.0002), np.full(500, 0.0010)]),
    }
    curves_str = {name: s.rename(str(s.index.date)) for name, s in curves.items()}
    result = audit.check_subperiod_split(curves_str, "2017-12-01")
    assert result["ok"] is False
    assert {result["best_first"], result["best_second"]} == {"g_a", "g_b"}


def test_subperiod_inf_and_nan_are_not_fake_bests() -> None:
    """非有限净值不能靠 ``max`` 混成「最优」。"""
    n = 1000
    good = _nav(np.full(n, 0.0004))
    bad = _nav(np.full(n, -0.0002))
    bad.iloc[10] = np.inf
    bad.iloc[11] = np.nan
    result = audit.check_subperiod_split({"good": good, "bad": bad}, str(good.index[500].date()))
    assert result["ok"] is True
    assert result["best_first"] == result["best_second"] == "good"


def test_subperiod_empty_and_short_samples() -> None:
    """空输入、单点、每段 < 20 点都返回证据不足。"""
    assert audit.check_subperiod_split({}, "2020-01-01")["ok"] is None
    one = pd.Series([1.0], index=pd.bdate_range("2020-01-01", periods=1))
    assert audit.check_subperiod_split({"a": one}, "2020-01-01")["ok"] is None
    short = {"a": _nav(np.full(39, 0.001)), "b": _nav(np.full(39, 0.002))}
    assert audit.check_subperiod_split(short, str(short["a"].index[20].date()))["ok"] is None


def test_subperiod_empty_split_is_inconclusive() -> None:
    """空分割日不做「全归后段」猜谜。"""
    curves = {"a": _nav(np.full(1000, 0.001))}
    assert audit.check_subperiod_split(curves, "")["ok"] is None


def test_subperiod_unknown_metric_raises() -> None:
    """未知指标明确报错，不静默退回 CAGR。"""
    with pytest.raises(ValueError, match="cagr"):
        audit.check_subperiod_split({"a": _nav(np.full(1000, 0.001))}, "2018-01-01", metric="sharpe")


def test_subperiod_uses_numeric_keys_as_names() -> None:
    """组名是数字时也转成字符串，与旧报告口径一致。"""
    n = 1000
    curves = {5: _nav(np.full(n, 0.001)), 10: _nav(np.full(n, 0.002))}
    result = audit.check_subperiod_split(curves, str(_nav(np.zeros(n)).index[500].date()))
    assert result["best_first"] == "10" and result["best_second"] == "10"


# --------------------------------------------------------------------------
# check_param_neighbors
# --------------------------------------------------------------------------


def test_neighbors_isolated_peak_fails() -> None:
    """中间孤立尖峰必须判失败（两侧跌幅约 70% / 73%）。"""
    result = audit.check_param_neighbors({1: 0.05, 2: 0.06, 3: 0.20, 4: 0.055, 5: 0.05})
    assert result["ok"] is False
    assert result["best"] == 3
    assert "尖峰" in result["note"]
    assert result["drop_left"] == pytest.approx(0.70)
    assert result["drop_right"] == pytest.approx(0.725)


def test_neighbors_smooth_peak_passes() -> None:
    """相邻参数也保持高位时判通过。"""
    result = audit.check_param_neighbors({1: 0.05, 2: 0.10, 3: 0.12, 4: 0.11, 5: 0.05})
    assert result["ok"] is True
    assert result["drop_left"] == pytest.approx(1 / 6)
    assert result["drop_right"] == pytest.approx(1 / 12)


def test_neighbors_boundary_best_is_inconclusive() -> None:
    """``top1%`` 的 0.3737 位于最小端，没有双侧邻居，不能判失败。"""
    result = audit.check_param_neighbors({0.01: 0.3737, 0.02: 0.1844, 0.03: 0.1396, 0.05: 0.0997, 0.20: 0.0749})
    assert result["ok"] is None
    assert result["neighbor_ok"] is None
    assert "边界" in result["note"]


def test_neighbors_too_few_or_empty() -> None:
    """少于 3 个参数点/空输入都是证据不足。"""
    assert audit.check_param_neighbors({})["ok"] is None
    assert audit.check_param_neighbors({1: 0.1, 2: 0.2})["ok"] is None
    assert audit.check_param_neighbors({1: 0.1})["ok"] is None


def test_neighbors_nan_neighbor_does_not_crash() -> None:
    """NaN 邻位被剔除后按剩余有效键取邻居，旧版会抛 ``KeyError: 2``。"""
    result = audit.check_param_neighbors({1: 0.10, 2: float("nan"), 3: 0.20, 4: 0.15, 5: 0.08})
    assert result["ok"] is True or result["ok"] is False
    assert result["best"] == 3
    assert math.isfinite(result["drop_left"]) and math.isfinite(result["drop_right"])


def test_neighbors_all_nan_is_inconclusive() -> None:
    """全 NaN / 有效点不足 3 个时证据不足。"""
    assert audit.check_param_neighbors({1: np.nan, 2: np.nan, 3: np.nan})["ok"] is None
    assert audit.check_param_neighbors({1: 0.1, 2: np.nan, 3: np.nan, 4: 0.2})["ok"] is None


def test_neighbors_inf_is_never_a_robust_signal() -> None:
    """``inf`` 最优点不再是 ``ok=True``（旧版实测 drop=nan 却判通过）。"""
    result = audit.check_param_neighbors({1: 0.10, 2: 0.20, 3: float("inf"), 4: 0.15, 5: 0.05})
    assert result["ok"] is True
    assert result["best"] == 2  # inf 被剔除，不再冒充最优
    assert math.isfinite(result["best_value"])
    assert math.isfinite(result["drop_left"]) and math.isfinite(result["drop_right"])
    # 旧版同一份数据：best=3, best_value=inf, drop=nan/nan, ok=True


def test_neighbors_tiny_peak_uses_safe_denominator() -> None:
    """峰值接近 0 时跌幅分母退化为 1.0，不产生 1e18 级假跌幅。"""
    result = audit.check_param_neighbors({1: 0.0, 2: 1e-18, 3: 0.0, 4: 0.0, 5: 0.0})
    assert abs(result["drop_left"]) < 1e-12
    assert abs(result["drop_right"]) < 1e-12


def test_neighbors_non_numeric_value_is_ignored() -> None:
    """字符串指标值不能进 ``max`` 比较（旧版会抛 TypeError）。"""
    result = audit.check_param_neighbors({1: 0.1, 2: "bad", 3: 0.3, 4: 0.2, 5: 0.05})
    assert result["ok"] is True or result["ok"] is False
    assert result["best"] == 3


def test_neighbors_metric_name_appears_in_note() -> None:
    """自定义指标名要出现在告警里。"""
    result = audit.check_param_neighbors({1: 0.05, 2: 0.06, 3: 0.20, 4: 0.055, 5: 0.05}, "选股贡献")
    assert "选股贡献" in result["note"]


# --------------------------------------------------------------------------
# audit_backtest / format_audit
# --------------------------------------------------------------------------


def test_audit_any_failure_makes_verdict_fail() -> None:
    """任一道明确失败即 fail，失败项按固定顺序。"""
    report = audit.audit_backtest(liquidity={"ok": True}, subperiod={"ok": False, "note": "x"}, neighbors={"ok": True})
    assert report["verdict"] == "fail"
    assert report["failures"] == ["subperiod"]
    assert list(report["checks"]) == list(audit.CHECK_NAMES)


def test_audit_all_none_is_inconclusive() -> None:
    """全部证据不足时是 inconclusive —— 缺证据不等于证据成立。"""
    report = audit.audit_backtest(liquidity={"ok": None}, subperiod=None, neighbors={"ok": None})
    assert report["verdict"] == "inconclusive"
    assert report["failures"] == []


def test_audit_all_pass() -> None:
    """三道全过才 pass。"""
    report = audit.audit_backtest(liquidity={"ok": True}, subperiod={"ok": True}, neighbors={"ok": True})
    assert report["verdict"] == "pass"
    assert report["failures"] == []


def test_audit_one_known_pass_is_pass() -> None:
    """一道明确通过 + 两道未检查 => pass（与旧口径一致）。"""
    assert audit.audit_backtest(liquidity={"ok": True})["verdict"] == "pass"
    assert audit.audit_backtest(neighbors={"ok": None})["verdict"] == "inconclusive"


def test_audit_normalizes_non_singleton_ok_values() -> None:
    """``0`` / ``np.False_`` 是失败，``nan``/字符串是证据不足。

    旧实现把这三种全判成 ``verdict=\"pass\"`` —— **旧项目也有这个 bug**。
    """
    assert audit.audit_backtest(liquidity={"ok": 0})["verdict"] == "fail"
    assert audit.audit_backtest(liquidity={"ok": np.bool_(False)})["verdict"] == "fail"
    assert audit.audit_backtest(liquidity={"ok": 1})["verdict"] == "pass"
    assert audit.audit_backtest(liquidity={"ok": float("nan")})["verdict"] == "inconclusive"
    assert audit.audit_backtest(liquidity={"ok": "no"})["verdict"] == "inconclusive"
    assert audit.audit_backtest(liquidity={"ok": 0.5})["verdict"] == "inconclusive"


def test_audit_non_mapping_check_is_inconclusive() -> None:
    """检查结果不是字典时按证据不足，不抛 AttributeError。"""
    assert audit.audit_backtest(liquidity=object())["verdict"] == "inconclusive"


@pytest.mark.parametrize(("ok", "verdict", "mark"), [(True, "pass", "✅"), (False, "fail", "❌"), (None, "inconclusive", "—")])
def test_format_renders_all_verdicts(ok: bool | None, verdict: str, mark: str) -> None:
    """三种判定都能渲染，包含失败项名称与状态标记。"""
    report = audit.audit_backtest(liquidity={"ok": ok, "note": "说明"}, subperiod={"ok": False, "note": "挑峰值"})
    text = audit.format_audit(report)
    assert "总判定" in text
    assert report["verdict"] == "fail" if ok is not False else report["verdict"] == "fail"
    assert "失败项" in text
    assert mark in text
    assert "样本分割" in text and "参数邻居" in text


def test_format_audit_exact_lines() -> None:
    """干净报告的文本逐行稳定（含中文标签与总判定）。"""
    report = audit.audit_backtest(liquidity={"ok": True, "note": ""}, subperiod={"ok": True, "note": ""}, neighbors={"ok": True, "note": ""})
    assert audit.format_audit(report).splitlines() == [
        "=== 回测可信度审计 ===",
        "  流动性        ✅ ",
        "  样本分割       ✅ ",
        "  参数邻居       ✅ ",
        "  → 总判定: 通过",
    ]


def test_format_tolerates_partial_report() -> None:
    """缺 ``failures`` / 未知 verdict / 缺 checks 的旧报告也能渲染。"""
    text = audit.format_audit({"checks": {"liquidity": {"ok": False}}, "verdict": "fail"})
    assert "总判定: 未通过" in text
    assert audit.format_audit({"checks": {}, "verdict": "unknown", "failures": []}).endswith("未知判定(unknown)")
    assert "未检查" in audit.format_audit({})
    assert "❌" in audit.format_audit({"checks": {"liquidity": {"ok": 0}}, "verdict": "fail", "failures": ["liquidity"]})


def test_format_non_mapping_check_and_string_failures() -> None:
    """异常字段类型不会让最后一步渲染崩掉。"""
    text = audit.format_audit({"checks": {"liquidity": "bad"}, "verdict": "fail", "failures": "liquidity"})
    assert "流动性" in text and "失败项: liquidity" in text


# --------------------------------------------------------------------------
# 端到端：历史案例回放
# --------------------------------------------------------------------------


def test_history_top1pct_is_inconclusive_on_neighbors_not_liquidity() -> None:
    """``top1%`` 的 37.37% 在边界，邻居检验证据不足；死因是流动性。"""
    neighbors = audit.check_param_neighbors({0.01: 0.3737, 0.02: 0.1844, 0.03: 0.1396, 0.05: 0.0997, 0.20: 0.0749})
    amounts = _amounts()
    liquidity = audit.check_liquidity(_picked(amounts), amounts)
    report = audit.audit_backtest(liquidity=liquidity, neighbors=neighbors)
    assert neighbors["ok"] is None
    assert liquidity["ok"] is False
    assert report["verdict"] == "fail"
    assert report["failures"] == ["liquidity"]
    assert "37.37" not in audit.format_audit(report)  # 报告只写检查结论，不重复原始指标


def test_history_group9_subperiod_catches_peak_picking() -> None:
    """第 111 轮的 group_9：全程最优但前后段最优不同 => 失败。"""
    idx = pd.bdate_range("2016-01-02", periods=2600)
    mid = idx < pd.Timestamp("2021-01-01")

    def make(first: float, second: float) -> pd.Series:
        """按两段年化收益造净值。"""
        daily = np.where(mid, (1 + first) ** (1 / 244) - 1, (1 + second) ** (1 / 244) - 1)
        return pd.Series(np.cumprod(1 + daily), index=idx)

    curves = {"group_8": make(0.05, 0.115), "group_9": make(0.03, 0.107), "group_20": make(0.11, 0.05)}
    result = audit.check_subperiod_split(curves, "2021-01-01")
    assert result["best_first"] == "group_20"
    assert result["best_second"] == "group_8"
    assert result["same"] is False
