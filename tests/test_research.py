"""验收层：CAPM 归因 + IS/OOS 一致性。

迁移期与旧项目的对照（临时脚本，跑完即弃）：

- ``_capm_alpha`` 的 ``beta`` / ``r2`` / ``t_alpha`` / ``n``：**逐位一致**
- ``alpha_annual`` 的差异**精确等于 252/244**（旧默认 252，新统一 244）——
  把新年化因子设成 252 后逐位一致。
- ``_align_to_common_index``：条数与逐值一致，起点都归一为 1
- ``_sharpe`` 的差异精确等于 ``sqrt(252/244)``

本模块固化一个核心论断：**CAPM alpha 必须回归得出，不能拿两个年化相减**
（见 :func:`test_capm_alpha_pure_leverage_is_zero`）。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant1.metrics import research as R


def _series(n: int = 600, seed: int = 7) -> tuple[pd.Series, pd.Series]:
    """造一对「真 beta=1.5、真日 alpha=0.0003」的净值曲线。"""
    r = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=n)
    rb = r.normal(0.0004, 0.011, n)
    rs = 0.0003 + 1.5 * rb + r.normal(0, 0.003, n)
    return pd.Series(np.exp(np.cumsum(rs)), index=idx), pd.Series(np.exp(np.cumsum(rb)), index=idx)


# --------------------------------------------------------------------------
# CAPM
# --------------------------------------------------------------------------


def test_capm_beta_recovers_truth() -> None:
    """beta 能还原真值 1.5。"""
    strat, bench = _series()
    got = R.capm_alpha(strat, bench)
    assert got["beta"] == pytest.approx(1.5, abs=0.01)
    assert got["r2"] > 0.9
    assert got["n"] == 599


def test_capm_alpha_recovers_truth() -> None:
    """alpha 能还原真值（日频 0.0003 → 年化 7.32%）。"""
    strat, bench = _series()
    got = R.capm_alpha(strat, bench)
    assert got["alpha_annual"] == pytest.approx(0.0003 * R.PERIODS_PER_YEAR, abs=0.01)


def test_capm_alpha_pure_leverage_is_zero() -> None:
    """**纯杠杆组合的 alpha 必须接近 0** —— 这是「不能拿两个年化相减」的铁证。

    构造一个 ``1.5 × 基准`` 的组合（没有任何选股能力）。它只是加杠杆买基准，
    所以 alpha 应该是 0 —— 超额收益全部来自 beta。

    * 回归 alpha：约 0（正确）
    * 年化直接相减：**虚高**（错）

    如果哪天有人把 ``capm_alpha`` 改成「两个年化相减」，这条测试会红。
    """
    r = np.random.default_rng(11)
    idx = pd.bdate_range("2020-01-01", periods=600)
    rb = r.normal(0.0004, 0.011, 600)
    bench = pd.Series(np.exp(np.cumsum(rb)), index=idx)
    lev = pd.Series(np.exp(np.cumsum(1.5 * rb)), index=idx)

    got = R.capm_alpha(lev, bench)
    assert got["beta"] == pytest.approx(1.5, abs=0.01)
    assert abs(got["alpha_annual"]) < 0.02, f"纯杠杆的回归 alpha 应接近 0，实得 {got['alpha_annual']:.4f}"

    naive = (lev.iloc[-1] ** (R.PERIODS_PER_YEAR / len(lev)) - 1) - (bench.iloc[-1] ** (R.PERIODS_PER_YEAR / len(bench)) - 1)
    assert abs(naive) > 0.02, "年化相减在杠杆组合上会给出明显非零值"


def test_capm_insufficient_samples() -> None:
    """样本少于 30 时返回全 nan（``n`` 为 0）。"""
    strat, bench = _series(20)
    got = R.capm_alpha(strat, bench)
    assert got["n"] == 0.0
    assert all(np.isnan(got[k]) for k in ("alpha_annual", "beta", "r2", "t_alpha"))


def test_capm_none_input() -> None:
    """``None`` 输入返回全 nan，不抛异常。"""
    _, bench = _series()
    assert R.capm_alpha(None, bench)["n"] == 0.0  # type: ignore[arg-type]


def test_capm_zero_variance_benchmark() -> None:
    """基准波动为 0 时返回全 nan（不除零）。"""
    idx = pd.bdate_range("2020-01-01", periods=100)
    flat = pd.Series(1.0, index=idx)
    strat, _ = _series(100)
    got = R.capm_alpha(strat, flat)
    assert np.isnan(got["beta"])


def test_capm_aligns_before_returns() -> None:
    """两条曲线**先按日期对齐再算收益**。

    否则 ``pct_change`` 会把「不同交易日的价格」当成一天的涨跌。
    构造：把策略的日期整体平移一天，beta 会明显偏离。
    """
    strat, bench = _series()
    shifted = strat.copy()
    shifted.index = shifted.index + pd.Timedelta(days=1)
    got = R.capm_alpha(shifted, bench)
    # 平移后交集变少但仍是同一批交易日（工作日 → 会错过几天的对齐）
    assert got["n"] > 0
    # 关键：不应因为错位而算出荒谬的 beta
    assert -5 < got["beta"] < 5


def test_capm_periods_per_year_scaling() -> None:
    """``alpha_annual`` 与年化因子成正比，beta 不变。"""
    strat, bench = _series()
    a = R.capm_alpha(strat, bench, periods_per_year=244.0)
    b = R.capm_alpha(strat, bench, periods_per_year=488.0)
    assert b["alpha_annual"] == pytest.approx(a["alpha_annual"] * 2)
    assert b["beta"] == pytest.approx(a["beta"])


# --------------------------------------------------------------------------
# 夏普与对齐
# --------------------------------------------------------------------------


def test_annualized_sharpe_scaling() -> None:
    """夏普与 ``sqrt(年化因子)`` 成正比。"""
    strat, _ = _series()
    a = R.annualized_sharpe(strat, 244.0)
    b = R.annualized_sharpe(strat, 244.0 * 4)
    assert b == pytest.approx(a * 2)


def test_annualized_sharpe_short_series() -> None:
    """少于 3 个点返回 nan。"""
    idx = pd.bdate_range("2020-01-01", periods=2)
    assert np.isnan(R.annualized_sharpe(pd.Series([1.0, 1.1], index=idx)))


def test_annualized_sharpe_flat() -> None:
    """净值不动（波动为 0）返回 nan，不除零。"""
    idx = pd.bdate_range("2020-01-01", periods=50)
    assert np.isnan(R.annualized_sharpe(pd.Series(1.0, index=idx)))


def test_align_to_common_index() -> None:
    """对齐到公共区间并归一化。"""
    idx1 = pd.bdate_range("2018-01-01", periods=900)
    idx2 = pd.bdate_range("2020-01-01", periods=500)
    a = pd.Series(np.linspace(1.0, 2.0, 900), index=idx1)
    b = pd.Series(np.linspace(3.0, 4.0, 500), index=idx2)
    out = R.align_to_common_index(a, b)
    assert len(out) == 2
    assert out[0].index.min() == idx2.min()
    assert all(abs(s.iloc[0] - 1.0) < 1e-12 for s in out)
    assert len(out[0]) == len(out[1])


def test_align_drops_invalid() -> None:
    """``None`` 与过短序列被丢掉。"""
    _, bench = _series()
    assert len(R.align_to_common_index(None, bench)) == 1
    assert R.align_to_common_index(None, pd.Series(dtype=float)) == []


def test_align_does_not_ffill() -> None:
    """**不往前填充** —— 填充会把「没有数据的年份」当成「持平」，
    凭空压低波动率、抬高夏普。"""
    idx1 = pd.bdate_range("2018-01-01", periods=900)
    idx2 = pd.bdate_range("2020-01-01", periods=500)
    a = pd.Series(np.linspace(1.0, 2.0, 900), index=idx1)
    b = pd.Series(np.linspace(3.0, 4.0, 500), index=idx2)
    out = R.align_to_common_index(a, b)
    # 公共区间是 [idx2.min(), idx1.max()] —— idx1 到 2021-05 左右，
    # 所以结果长度是 idx2 里落在这个区间内的点数（不是 idx2 全长 500，
    # 也不是 idx1 全长 900）。
    assert len(out[0]) == len(out[1])
    assert len(out[0]) < 900  # 没有被 ffill 撑满 idx1 的长度


# --------------------------------------------------------------------------
# 归因表
# --------------------------------------------------------------------------


def test_attribution_table_shape() -> None:
    """行数 = 传入的曲线数，列固定。"""
    strat, bench = _series()
    eq = strat * 1.01
    tbl = R.attribution_table(strat, bench, eq)
    # 名字用 **ASCII**：中文名的 ``len`` 是 1/字而显示宽度是 2，与定宽拼接的
    # 表头对不齐（实测表头 75 字符、数据行 73 字符）。
    assert list(tbl["对象"]) == ["strategy", "bench", "equal"]
    assert list(tbl.columns) == ["对象", "年化", "夏普", "最大回撤", "alpha", "beta", "R2", "t(alpha)", "n"]


def test_attribution_table_benchmark_is_reference() -> None:
    """基准行的 beta 恒为 1、alpha 为 nan（它对自己回归没有意义）。"""
    strat, bench = _series()
    tbl = R.attribution_table(strat, bench)
    row = tbl[tbl["对象"] == "bench"].iloc[0]
    assert float(row["beta"]) == 1.0
    assert np.isnan(float(row["alpha"]))


def test_attribution_table_without_equal_weight() -> None:
    """不给等权时只有两行。"""
    strat, bench = _series()
    tbl = R.attribution_table(strat, bench)
    assert list(tbl["对象"]) == ["strategy", "bench"]


def test_attribution_table_insufficient() -> None:
    """曲线太短时返回空表（带列名）而不是崩。"""
    idx = pd.bdate_range("2020-01-01", periods=1)
    tbl = R.attribution_table(pd.Series([1.0], index=idx), pd.Series([1.0], index=idx))
    assert tbl.empty


def test_format_attribution_alignment() -> None:
    """所有数据行的长度**逐字符相同**（定宽拼接）。

    ``NaN`` 单元格早先会拼出 ``-%``，比正常值多一格 —— 整表串位。
    """
    strat, bench = _series()
    eq = strat * 1.01
    text = R.format_attribution(R.attribution_table(strat, bench, eq))
    lines = text.split("\n")
    widths = {len(line) for line in lines}
    assert len(widths) == 1, f"行宽不一致：{sorted(widths)}"
    assert "-%" not in text


def test_format_attribution_empty() -> None:
    """空表返回提示文本。"""
    assert R.format_attribution(pd.DataFrame()) == "(无数据)"


# --------------------------------------------------------------------------
# IS / OOS
# --------------------------------------------------------------------------


def _ic_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    """两张 IC 表：a 同号、b 反号、c/d 各只在一段出现。"""
    is_t = pd.DataFrame({"factor": ["a", "b", "c"], "IC": [0.05, -0.03, 0.08], "IC_IR": [0.5, -0.3, 0.8], "n_periods": [100, 100, 100]})
    oos_t = pd.DataFrame({"factor": ["a", "b", "d"], "IC": [0.04, 0.02, 0.01], "IC_IR": [0.4, 0.2, 0.1], "n_periods": [80, 80, 80]})
    return is_t, oos_t


def test_compare_segments_inner_join() -> None:
    """**只保留两段都算得出的因子。**

    只在一段出现的因子无法验证 —— 留在表里会让人以为「OOS 没值 = 不显著」，
    而实际是「没算」。
    """
    got = R.compare_segments(*_ic_tables())
    assert sorted(got["factor"]) == ["a", "b"]


def test_compare_segments_sorted_by_abs_is_ic() -> None:
    """按 ``|IS_IC|`` 降序。"""
    got = R.compare_segments(*_ic_tables())
    assert list(got["factor"]) == ["a", "b"]  # |0.05| > |−0.03|


def test_compare_segments_same_sign() -> None:
    """同号标记与衰减率。"""
    got = R.compare_segments(*_ic_tables())
    assert list(got["IC_同号"]) == [True, False]
    assert float(got.loc[got["factor"] == "a", "衰减"].iloc[0]) == pytest.approx(0.2)
    # b 反号且 |OOS| 更小 → 衰减 1 - 0.02/0.03
    assert float(got.loc[got["factor"] == "b", "衰减"].iloc[0]) == pytest.approx(1 - 0.02 / 0.03)


def test_compare_segments_labels() -> None:
    """自定义段标签反映在列名上。"""
    got = R.compare_segments(*_ic_tables(), is_label="训练", oos_label="测试")
    assert "训练_IC" in got.columns
    assert "测试_IC" in got.columns


def test_compare_segments_empty() -> None:
    """任一段为空时返回空表。"""
    is_t, _ = _ic_tables()
    assert R.compare_segments(is_t, pd.DataFrame()).empty
    assert R.compare_segments(pd.DataFrame(), is_t).empty


def test_compare_segments_no_overlap() -> None:
    """两段没有共同因子时返回空表。"""
    a = pd.DataFrame({"factor": ["a"], "IC": [0.05], "IC_IR": [0.5], "n_periods": [10]})
    b = pd.DataFrame({"factor": ["b"], "IC": [0.04], "IC_IR": [0.4], "n_periods": [10]})
    assert R.compare_segments(a, b).empty


def test_same_sign_rate() -> None:
    """同号率 = 同号数 / 总数。"""
    got = R.compare_segments(*_ic_tables())
    assert R.same_sign_rate(got) == pytest.approx(0.5)


def test_same_sign_rate_empty() -> None:
    """空表返回 nan。"""
    assert np.isnan(R.same_sign_rate(pd.DataFrame()))


def test_summarize_is_oos_flags_random_baseline() -> None:
    """报告**必须**点明「随机因子的期望同号率是 50%」。

    否则「60% 同号」会被误读成「稳定」。还必须提醒同号率与 |IC| 要一起看。
    """
    got = R.compare_segments(*_ic_tables())
    text = R.summarize_is_oos(got)
    assert "50%" in text
    assert "随机因子" in text
    assert "|IC|" in text


def test_summarize_is_oos_marks_disagreement() -> None:
    """反号的因子必须显式标出来（``**否**``）。"""
    got = R.compare_segments(*_ic_tables())
    text = R.summarize_is_oos(got)
    assert "**否**" in text


def test_summarize_is_oos_empty() -> None:
    """空表返回提示文本。"""
    assert R.summarize_is_oos(pd.DataFrame()) == "(无数据)"


def test_constants_sanity() -> None:
    """常量之间的关系。"""
    assert R.IS_END < R.OOS_START, "IS 必须在 OOS 之前"
    assert R.MIN_CAPM_SAMPLES >= 20
    assert R.MIN_MEDIAN_CROSS_SECTION >= 50
    assert R.PERIODS_PER_YEAR == 244.0
    assert len(R.IS_OOS_COMPARE_COLUMNS) >= 3


def test_periods_per_year_is_244_not_252() -> None:
    """年化因子统一 244。

    旧项目同时存在 244 与 252 两套口径 —— 同一个夏普换个模块就变 1.6%，
    同一段样本的 alpha 变 3.3%。这里钉死 244。
    """
    assert R.PERIODS_PER_YEAR == 244.0
    assert R.PERIODS_PER_YEAR != 252.0
