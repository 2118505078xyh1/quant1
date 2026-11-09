"""回测可信度审计：三道光卡。

迁移期的旧新对照在临时脚本里跑，**15 个场景全部一致**：
- 流动性 4 组（随机/最小成交额/最大成交额/空）
- 样本分割 2 组（前段=后段、某段不足）
- 参数邻居 5 组（平滑最优/孤立尖峰/边界最优/单调递减/点数不足）
- 汇总判定 4 组（全通过/一项失败/全 None/全空）
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant1.factors import audit

# --------------------------------------------------------------------------
# 流动性
# --------------------------------------------------------------------------


def _amounts(n_dates: int = 10, n_codes: int = 100, seed: int = 7) -> tuple:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", periods=n_dates)
    codes = [f"{i:06d}" for i in range(n_codes)]
    amounts = {d: pd.Series(rng.lognormal(18, 1.5, n_codes), index=codes) for d in dates}
    return dates, codes, amounts


def test_liquidity_large_picks_pass() -> None:
    """持仓是当日成交额最大的几只 -> 通过。"""
    dates, _, amounts = _amounts()
    picked = [(d, list(amounts[d].nlargest(5).index)) for d in dates]
    result = audit.check_liquidity(picked, amounts, "大票")
    assert result["ok"] is True
    assert result["median_pct"] > 0.9


def test_liquidity_tiny_picks_fail() -> None:
    """持仓是成交额最小的几只 -> 失败（流动性幻觉）。"""
    dates, _, amounts = _amounts()
    picked = [(d, list(amounts[d].nsmallest(5).index)) for d in dates]
    result = audit.check_liquidity(picked, amounts, "小票")
    assert result["ok"] is False
    assert result["median_pct"] < audit.LIQUIDITY_MEDIAN_MIN


def test_liquidity_uses_percentile_not_absolute() -> None:
    """用分位而不是绝对值 —— 分位是唯一跨年可比的量纲。

    2 亿元在 2016 年算充裕、在 2025 年只是中位。同一个绝对成交额在不同
    年份的截面里分位完全不同。
    """
    dates = pd.date_range("2020-01-01", periods=1)
    # 成交额整体放大 100 倍，分位应该不变
    small = pd.Series([1e8, 2e8, 3e8, 4e8, 5e8], index=list("ABCDE"))
    large = small * 100
    picked = [(dates[0], ["E"])]
    a = audit.check_liquidity(picked, {dates[0]: small})
    b = audit.check_liquidity(picked, {dates[0]: large})
    assert a["median_pct"] == pytest.approx(b["median_pct"])


def test_liquidity_empty_returns_none_not_false() -> None:
    """没有可检查的持仓时 ``ok=None``，不是 ``False``。

    把「没跑起来」和「跑起来但结论很差」混同，会让审计失去诊断价值。
    """
    result = audit.check_liquidity([], {})
    assert result["ok"] is None
    assert "没有可检查" in result["note"]


def test_liquidity_missing_date_skipped() -> None:
    """``amounts`` 里没有该日期时跳过，不崩。"""
    dates, codes, amounts = _amounts()
    picked = [("2099-01-01", codes[:3])]
    assert audit.check_liquidity(picked, amounts)["ok"] is None


def test_liquidity_missing_code_skipped() -> None:
    """持仓里有 ``amounts`` 没有的代码时跳过。"""
    dates, _, amounts = _amounts()
    picked = [(dates[0], ["NOT_EXIST"])]
    assert audit.check_liquidity(picked, amounts)["ok"] is None


def test_liquidity_note_mentions_both_problems() -> None:
    """两个问题同时出现时 note 都要提到。"""
    dates = pd.date_range("2020-01-01", periods=1)
    amounts = {dates[0]: pd.Series(range(1, 101), index=[f"{i:06d}" for i in range(100)], dtype=float)}
    picked = [(dates[0], ["000000", "000001", "000002"])]
    result = audit.check_liquidity(picked, amounts)
    assert "冷门股" in result["note"]
    assert "分位低于" in result["note"]


# --------------------------------------------------------------------------
# 样本分割
# --------------------------------------------------------------------------


def _curves(seed: int = 7) -> dict:
    """构造「g5 在两段都最优」的确定性曲线。

    **不能用随机游走** —— 随机游走下前后段最优由噪声决定，必然不一致，
    测的就不是「same 判据」而是「随机数」。
    """
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2018-01-01", periods=1000)
    out = {}
    for i in range(1, 6):
        # 漂移随 i 单调递增 + 小噪声 -> g5 恒最优
        drift = 0.0002 * i
        noise = rng.normal(0, 0.002, 1000)
        out[f"g{i}"] = pd.Series(np.cumprod(1 + drift + noise), index=idx)
    return out


def test_subperiod_same_best_passes() -> None:
    """同一个名字在两段都最优 -> 通过。"""
    result = audit.check_subperiod_split(_curves(), "2020-01-01")
    assert result["same"] is True
    assert result["ok"] is True
    assert result["best_first"] == result["best_second"]


def test_subperiod_different_best_fails() -> None:
    """两段最优不同 -> 失败（挑峰值）。"""
    idx = pd.date_range("2018-01-01", periods=1000)
    first = np.linspace(1.0, 2.0, 500)
    second = np.linspace(2.0, 2.05, 500)
    flat = np.linspace(1.0, 1.1, 1000)
    curves = {
        "strong_first": pd.Series(np.concatenate([first, second]), index=idx),
        "flat": pd.Series(flat, index=idx),
    }
    result = audit.check_subperiod_split(curves, "2019-12-31")
    assert result["same"] is False
    assert result["ok"] is False
    assert "挑峰值" in result["note"]


def test_subperiod_short_segment_inconclusive() -> None:
    """某一段样本不足 -> ``ok=None``。"""
    idx = pd.date_range("2020-01-01", periods=50)
    curves = {"a": pd.Series(np.linspace(1, 1.1, 50), index=idx)}
    result = audit.check_subperiod_split(curves, "2020-02-01")
    assert result["ok"] is None


def test_subperiod_rejects_unknown_metric() -> None:
    """只支持 cagr。"""
    with pytest.raises(ValueError, match="只支持"):
        audit.check_subperiod_split(_curves(), "2020-01-01", metric="sharpe")


def test_subperiod_ignores_short_curves() -> None:
    """少于 3 个点的曲线跳过，不影响其余曲线的判定。"""
    idx = pd.date_range("2018-01-01", periods=1000)
    curves = dict(_curves())
    curves["tiny"] = pd.Series([1.0, 1.1], index=idx[:2])
    result = audit.check_subperiod_split(curves, "2020-01-01")
    assert result["ok"] is True
    assert "tiny" not in (result["best_first"], result["best_second"])


def test_subperiod_each_segment_rebased() -> None:
    """每段各自除以该段首值 —— 比较的是「这一段涨得多快」。

    前段和后段起点本来就不同，不 rebase 的话后段会被前段的涨幅压住。
    """
    idx = pd.date_range("2018-01-01", periods=1000)
    # 两段都正好涨 50%
    values = np.concatenate([np.linspace(1.0, 1.5, 500), np.linspace(1.5, 2.25, 500)])
    curves = {"a": pd.Series(values, index=idx), "b": pd.Series(np.linspace(1.0, 1.1, 1000), index=idx)}
    result = audit.check_subperiod_split(curves, "2019-12-31")
    # rebase 后两段年化相同 -> 平手时 max 取第一个（"a"）
    assert result["best_first"] == result["best_second"] == "a"


# --------------------------------------------------------------------------
# 参数邻居
# --------------------------------------------------------------------------


def test_neighbors_smooth_best_passes() -> None:
    """最优在中间且两侧平缓 -> 通过。"""
    result = audit.check_param_neighbors({1: 0.05, 2: 0.08, 3: 0.10, 4: 0.09, 5: 0.07})
    assert result["ok"] is True
    assert result["best"] == 3


def test_neighbors_isolated_spike_fails() -> None:
    """孤立尖峰 -> 失败。

    只看「大于邻居」的话尖峰也满足 —— 真正的判据是**两侧衰减幅度**。
    """
    result = audit.check_param_neighbors({1: 0.05, 2: 0.06, 3: 0.20, 4: 0.055, 5: 0.05})
    assert result["ok"] is False
    assert "孤立尖峰" in result["note"]


def test_neighbors_boundary_returns_none() -> None:
    """最优在参数边界 -> ``ok=None``，不是失败。

    边界点没有双侧邻居，既不能说「孤立尖峰」也不能说「平滑」。
    实测 top1% 那条单调序列就因最优在最小端而被误判。
    """
    result = audit.check_param_neighbors({1: 0.20, 2: 0.10, 3: 0.05})
    assert result["ok"] is None
    assert "边界" in result["note"]


def test_neighbors_too_few_points() -> None:
    """少于 3 个参数点无法检验。"""
    assert audit.check_param_neighbors({1: 0.1, 2: 0.2})["ok"] is None


def test_neighbors_nan_values_dropped() -> None:
    """NaN 值被剔除后再判断。"""
    result = audit.check_param_neighbors({1: 0.05, 2: np.nan, 3: 0.10, 4: np.nan, 5: 0.07})
    assert result["ok"] is True


def test_neighbors_all_nan() -> None:
    """全 NaN -> 无法检验。"""
    assert audit.check_param_neighbors({1: np.nan, 2: np.nan, 3: np.nan})["ok"] is None


def test_neighbors_reports_drop_ratios() -> None:
    """两侧跌幅写进结果，便于人工复核。"""
    result = audit.check_param_neighbors({1: 0.05, 2: 0.06, 3: 0.20, 4: 0.055, 5: 0.05})
    assert result["drop_left"] > 0.5
    assert result["drop_right"] > 0.5


def test_neighbors_not_above_neighbors_fails() -> None:
    """最优不高于邻居 -> 失败（不是尖峰，但也不平滑）。"""
    # 中间点的值低于两侧 —— 说明 max 取到的其实在别处
    result = audit.check_param_neighbors({1: 0.05, 2: 0.20, 3: 0.10, 4: 0.19, 5: 0.04})
    assert result["ok"] is False


# --------------------------------------------------------------------------
# 汇总
# --------------------------------------------------------------------------


def test_audit_all_pass() -> None:
    """三道全通过。"""
    report = audit.audit_backtest(liquidity={"ok": True}, subperiod={"ok": True}, neighbors={"ok": True})
    assert report["verdict"] == "pass"
    assert report["failures"] == []


def test_audit_one_failure_fails() -> None:
    """任一道失败即 fail（宁可错杀）。"""
    report = audit.audit_backtest(liquidity={"ok": False}, subperiod={"ok": True})
    assert report["verdict"] == "fail"
    assert report["failures"] == ["liquidity"]


def test_audit_all_none_is_inconclusive_not_pass() -> None:
    """三道都没信息 -> inconclusive，**不是 pass**。

    如果「三道都没跑」也算通过，这个函数就是一张永远不会拒绝的空头支票。
    """
    report = audit.audit_backtest(liquidity={"ok": None}, subperiod=None)
    assert report["verdict"] == "inconclusive"


def test_audit_empty_is_inconclusive() -> None:
    """什么都没传也是 inconclusive。"""
    assert audit.audit_backtest()["verdict"] == "inconclusive"


def test_audit_none_plus_pass_is_pass() -> None:
    """有信息的都通过时是 pass（即使部分未检查）。"""
    report = audit.audit_backtest(liquidity={"ok": True}, subperiod=None)
    assert report["verdict"] == "pass"


# --------------------------------------------------------------------------
# 渲染
# --------------------------------------------------------------------------


def test_format_audit_marks() -> None:
    """三态标记：✅ / ❌ / —。"""
    report = audit.audit_backtest(liquidity={"ok": True, "note": ""}, subperiod={"ok": False, "note": "挑峰值"})
    text = audit.format_audit(report)
    assert "✅" in text and "❌" in text
    assert "参数邻居" in text and "未检查" in text


def test_format_audit_verdict_text() -> None:
    """总判定渲染成中文。"""
    text = audit.format_audit(audit.audit_backtest())
    assert "证据不足" in text


def test_format_audit_failures_named() -> None:
    """失败项用中文名。"""
    text = audit.format_audit(audit.audit_backtest(liquidity={"ok": False}))
    assert "流动性" in text.split("失败项")[-1]


def test_format_audit_unknown_verdict_does_not_crash() -> None:
    """未知 verdict 输出原文而不是 KeyError。

    报告渲染崩掉会掩盖回测结果本身。
    """
    text = audit.format_audit({"checks": {}, "verdict": "weird", "failures": []})
    assert "weird" in text


def test_threshold_constants() -> None:
    """阈值常量有明确含义。"""
    assert audit.LIQUIDITY_WARN_PCT == 0.25
    assert audit.DECAY_FAIL_RATIO == 0.50
    assert audit.DECAY_OK_RATIO == 0.20
    assert audit.SHARP_DROP_RATIO == 0.50
