"""截面处理（正交化 / 中性化）与 IC 置信区间。

迁移期的旧新对照在临时脚本里跑（rank_average 100/100、column_quantiles 30/30、
orthogonalize 2/2、neutralize 4/4 全部逐位一致），不留在仓库。
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from quant1.factors import cross_section as cs
from quant1.factors import ic_confidence as icc

# --------------------------------------------------------------------------
# 秩
# --------------------------------------------------------------------------


def test_rank_average_matches_scipy() -> None:
    """与 ``scipy.stats.rankdata('average')`` 一致。"""
    scipy_stats = pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(11)
    for _ in range(20):
        x = rng.normal(size=40)
        assert np.array_equal(cs.rank_average(x), scipy_stats.rankdata(x, method="average"))


def test_rank_average_ties_take_mean() -> None:
    """并列值取平均秩。"""
    assert cs.rank_average(np.array([10.0, 20.0, 20.0, 20.0, 30.0])).tolist() == [1.0, 3.0, 3.0, 3.0, 5.0]


def test_rank_average_max_gets_full_rank() -> None:
    """无并列时最大值拿满分位 —— 不能是 ``1 - 0.5/n``。

    那个式子「即使无并列也偏低 0.5/n」，会让窗口最大值永远不到 1.0。
    """
    ranks = cs.rank_average(np.array([1.0, 2.0, 3.0, 4.0]))
    assert ranks.max() == 4.0


def test_rank_average_rejects_nan() -> None:
    """显式拒绝 NaN，不静默容忍。

    加 NaN 掩码会改变秩的计算基数，结果与「先筛掉再算」不是同一个东西。
    """
    with pytest.raises(ValueError, match="不接受 NaN"):
        cs.rank_average(np.array([1.0, np.nan, 3.0]))


def test_rank_average_rejects_inf() -> None:
    """inf 同样拒绝（排序时它不是有效值）。"""
    with pytest.raises(ValueError, match="不接受"):
        cs.rank_average(np.array([1.0, np.inf]))


def test_rank_average_rejects_2d() -> None:
    """必须一维 —— 二维会让人误以为是按行排。"""
    with pytest.raises(ValueError, match="一维"):
        cs.rank_average(np.ones((2, 3)))


def test_rank_average_empty() -> None:
    """空数组返回空。"""
    assert len(cs.rank_average(np.array([]))) == 0


def test_rank_average_direction_is_per_column_not_per_row() -> None:
    """按**列**排秩，不是按行。

    与 :func:`quant1.factors.ic.rank_rows` 方向相反，混用会让秩空间
    正交化静默错位。
    """
    column = np.array([3.0, 1.0, 2.0])
    assert cs.rank_average(column).tolist() == [3.0, 1.0, 2.0]


# --------------------------------------------------------------------------
# 分位数
# --------------------------------------------------------------------------


def test_column_quantiles_matches_numpy() -> None:
    """与 ``np.nanquantile(axis=0)`` 逐位一致。"""
    rng = np.random.default_rng(5)
    for _ in range(20):
        m = rng.normal(size=(50, 4))
        m[::7] = np.nan
        expected = np.nanquantile(m, [0.01, 0.99], axis=0)
        got = cs.column_quantiles(m, (0.01, 0.99))
        for e, g in zip(expected, got, strict=True):
            assert np.allclose(e, g, equal_nan=True)


def test_column_quantiles_falls_back_on_inf() -> None:
    """含 inf 时回退 numpy（分区算法无法用全排序复刻）。

    回退路径与 numpy 完全同源，所以断言用 ``np.array_equal``（含 NaN 位置）。
    numpy 在含 inf 的插值里会发 ``invalid value encountered`` 警告 ——
    那是回退路径的固有行为，与旧实现一致。
    """
    m = np.array([[1.0, 2.0], [np.inf, 3.0], [4.0, 5.0]])
    with np.errstate(invalid="ignore"):
        expected = np.nanquantile(m, 0.5, axis=0)
        got = cs.column_quantiles(m, (0.5,))
    assert np.array_equal(got[0], expected, equal_nan=True)


def test_column_quantiles_all_nan_column() -> None:
    """全 NaN 列输出 NaN。"""
    m = np.array([[1.0, np.nan], [2.0, np.nan], [3.0, np.nan]])
    low, high = cs.column_quantiles(m, (0.01, 0.99))
    assert math.isnan(low[1]) and math.isnan(high[1])
    assert not math.isnan(low[0])


def test_column_quantiles_rejects_1d() -> None:
    """必须二维。"""
    with pytest.raises(ValueError, match="二维"):
        cs.column_quantiles(np.array([1.0, 2.0]), (0.5,))


def test_column_quantiles_empty() -> None:
    """空输入返回全 NaN。"""
    low, high = cs.column_quantiles(np.empty((0, 3)), (0.01, 0.99))
    assert len(low) == 3 and np.isnan(low).all()


# --------------------------------------------------------------------------
# 正交化
# --------------------------------------------------------------------------


def _panel(seed: int = 3, n_days: int = 25, n_codes: int = 60) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = np.repeat(pd.date_range("2020-01-01", periods=n_days), n_codes)
    codes = np.tile([f"{i:06d}" for i in range(n_codes)], n_days)
    base = rng.normal(size=len(dates))
    return pd.DataFrame(
        {
            "date": dates,
            "code": codes,
            "f1": base,
            "f2": base * 0.7 + rng.normal(scale=0.5, size=len(dates)),
            "f3": rng.normal(size=len(dates)),
            "mktcap": rng.lognormal(size=len(dates)),
            "industry": rng.choice(["银行", "医药", "电子", "汽车"], size=len(dates)),
        }
    )


def _specs(*keys: str) -> list:
    return [cs.FactorSpec(k, "raw") for k in keys]


def test_orthogonalize_output_columns() -> None:
    """每列一个 ``{key}_orth``。"""
    out = cs.orthogonalize_factors(_panel(), _specs("f1", "f2", "f3"))
    assert list(out.columns) == ["f1_orth", "f2_orth", "f3_orth"]


def test_orthogonalize_makes_factors_uncorrelated() -> None:
    """正交化后截面相关接近 0。"""
    out = cs.orthogonalize_factors(_panel(), _specs("f1", "f2", "f3"))
    corr = out.corr()
    assert abs(corr.loc["f1_orth", "f2_orth"]) < 1e-9
    assert abs(corr.loc["f2_orth", "f3_orth"]) < 1e-9


def test_orthogonalize_base_first() -> None:
    """``base`` 排到第一位、原样保留（它不回归任何东西）。"""
    out = cs.orthogonalize_factors(_panel(), _specs("f1", "f2", "f3"), base="f3")
    assert list(out.columns)[0] == "f3_orth"


def test_orthogonalize_base_not_found() -> None:
    """``base`` 不在候选里报错。"""
    with pytest.raises(ValueError, match="不在候选列表中"):
        cs.orthogonalize_factors(_panel(), _specs("f1"), base="nope")


def test_orthogonalize_no_specs() -> None:
    """无可用因子返回空表（不崩）。"""
    assert cs.orthogonalize_factors(_panel(), _specs("nope")).empty


def test_orthogonalize_winsorize_limits_extremes() -> None:
    """winsorize 后极值被压到分位点以内。

    极值不截断会让 z-score 的 std 被单个点撑大，其余股票全挤在 0 附近。
    """
    panel = _panel()
    panel.loc[panel.index[0], "f1"] = 1e6
    out = cs.orthogonalize_factors(panel, _specs("f1"), winsorize=0.01)
    assert out["f1_orth"].abs().max() < 100


def test_orthogonalize_no_winsorize() -> None:
    """``winsorize=0`` 时不截断。"""
    out = cs.orthogonalize_factors(_panel(), _specs("f1"), winsorize=0.0)
    assert not out.empty


def test_orthogonalize_rank_space_columns() -> None:
    """秩空间也输出同样的列名，只改数值口径。"""
    normal = cs.orthogonalize_factors(_panel(), _specs("f1", "f2"))
    ranked = cs.orthogonalize_factors(_panel(), _specs("f1", "f2"), rank_space=True)
    assert list(normal.columns) == list(ranked.columns)
    assert not np.allclose(normal.to_numpy(), ranked.to_numpy(), equal_nan=True)


def test_orthogonalize_thin_cross_section_is_nan() -> None:
    """截面样本不足时输出 NaN（不是 0 —— 0 会冒充真实残差）。"""
    panel = _panel(n_codes=3)
    out = cs.orthogonalize_factors(panel, _specs("f1", "f2"))
    assert out.isna().all().all()


# --------------------------------------------------------------------------
# 中性化
# --------------------------------------------------------------------------


def test_neutralize_requires_a_style_column() -> None:
    """行业与市值都不给时直接报错，不静默返回副本。"""
    with pytest.raises(ValueError, match="至少指定一个"):
        cs.neutralize_factors(_panel(), _specs("f1"))


def test_neutralize_unknown_column() -> None:
    """列不存在报错并列出可用列。"""
    with pytest.raises(ValueError, match="不在数据中"):
        cs.neutralize_factors(_panel(), _specs("f1"), industry_col="nope")


def test_neutralize_by_size_removes_exposure() -> None:
    """市值中性化后与 log 市值的相关接近 0。"""
    panel = _panel()
    panel["f1"] = np.log(panel["mktcap"]) * 3 + np.random.default_rng(1).normal(scale=0.1, size=len(panel))
    out = cs.neutralize_factors(panel, _specs("f1"), size_col="mktcap")
    joined = pd.concat([out["f1_neu"], np.log(panel["mktcap"]).rename("lncap")], axis=1).dropna()
    assert abs(joined.corr().iloc[0, 1]) < 1e-9


def test_neutralize_by_industry() -> None:
    """行业中性化后每个行业内的均值接近 0。"""
    panel = _panel()
    out = cs.neutralize_factors(panel, _specs("f1"), industry_col="industry")
    grouped = pd.concat([out["f1_neu"], panel["industry"]], axis=1).dropna().groupby("industry")["f1_neu"].mean()
    assert grouped.abs().max() < 1e-6


def test_neutralize_handles_missing_industry() -> None:
    """缺失行业归为「未分类」而不是丢弃。

    丢弃会让新股/未分类股全部出局，而它们恰恰最需要中性化。
    """
    panel = _panel()
    panel.loc[panel.index[:10], "industry"] = None
    out = cs.neutralize_factors(panel, _specs("f1"), industry_col="industry")
    assert out["f1_neu"].notna().sum() >= len(panel) - 10


def test_neutralize_rank_space() -> None:
    """秩空间中性化可用，且与线性空间不同。"""
    panel = _panel()
    linear = cs.neutralize_factors(panel, _specs("f1"), size_col="mktcap")
    ranked = cs.neutralize_factors(panel, _specs("f1"), size_col="mktcap", rank_space=True)
    assert not np.allclose(linear.to_numpy(), ranked.to_numpy(), equal_nan=True)


def test_neutralize_keeps_nan_rows() -> None:
    """因子缺失的行输出 NaN，不填 0。"""
    panel = _panel()
    panel.loc[panel.index[::17], "f1"] = np.nan
    out = cs.neutralize_factors(panel, _specs("f1"), size_col="mktcap")
    assert out["f1_neu"].isna().sum() >= 5


def test_neutralize_no_specs() -> None:
    """无可用因子返回空表。"""
    assert cs.neutralize_factors(_panel(), _specs("nope"), size_col="mktcap").empty


# --------------------------------------------------------------------------
# 置信区间
# --------------------------------------------------------------------------


def test_moving_block_indices_shape() -> None:
    """索引矩阵形状与范围。"""
    idx = icc.moving_block_indices(50, 5, 10, np.random.default_rng(1))
    assert idx.shape == (10, 50)
    assert idx.min() >= 0 and idx.max() <= 49


def test_moving_block_indices_block_clamped() -> None:
    """块长被夹到 ``[1, n]``。"""
    idx = icc.moving_block_indices(10, 100, 3, np.random.default_rng(1))
    assert idx.shape == (3, 10)
    # 块长等于 n 时所有重采样序列都等于原序列
    assert (idx == np.arange(10)).all()


def test_block_bootstrap_ci_returns_point_estimate() -> None:
    """点估计等于序列均值。"""
    values = pd.Series(np.linspace(0.0, 0.1, 100))
    lo, hi, point = icc.block_bootstrap_ci(values, 5)
    assert point == pytest.approx(values.mean())
    assert lo < point < hi


def test_block_bootstrap_ci_median() -> None:
    """中位数口径。"""
    values = pd.Series(np.linspace(0.0, 0.1, 100))
    _, _, point = icc.block_bootstrap_ci(values, 5, statistic="median")
    assert point == pytest.approx(values.median())


def test_block_bootstrap_ci_reproducible() -> None:
    """固定种子 → 同一次分析重跑得到同一区间。"""
    values = pd.Series(np.random.default_rng(3).normal(0.03, 0.1, 200))
    a = icc.block_bootstrap_ci(values, 5)
    b = icc.block_bootstrap_ci(values, 5)
    assert a == b


def test_block_bootstrap_ci_too_few_points() -> None:
    """少于 3 个点返回全 NaN —— 不给假窄的区间。"""
    assert all(math.isnan(x) for x in icc.block_bootstrap_ci(pd.Series([0.1, 0.2]), 5))


def test_block_bootstrap_ci_drops_nan() -> None:
    """NaN 被丢弃后再算。"""
    values = pd.Series([0.1, np.nan, 0.2, 0.15, 0.3, np.nan, 0.05])
    lo, hi, point = icc.block_bootstrap_ci(values, 2)
    assert not math.isnan(point)


def test_block_bootstrap_ci_bad_statistic() -> None:
    """未知统计量报错。"""
    with pytest.raises(ValueError, match="statistic"):
        icc.block_bootstrap_ci(pd.Series([1.0, 2.0, 3.0]), 2, statistic="mode")


def test_block_bootstrap_ci_narrow_when_constant() -> None:
    """常数序列的区间宽度为 0（不是 NaN）。"""
    lo, hi, point = icc.block_bootstrap_ci(pd.Series([0.05] * 50), 5)
    assert lo == pytest.approx(0.05) and hi == pytest.approx(0.05)


def test_paired_difference_ci_uses_index_intersection() -> None:
    """按索引交集对齐 —— 缺一侧的日期不参与。

    交集后取的是 ``a`` 的**前 60 个值**（``linspace(0,0.1,100)[:60]``），
    不是重新生成的 ``linspace(0,0.1,60)`` —— 后者是常见的手算陷阱。
    """
    idx = pd.date_range("2020-01-01", periods=100)
    a = pd.Series(np.linspace(0.0, 0.1, 100), index=idx)
    b = pd.Series(np.linspace(0.0, 0.05, 60), index=idx[:60])
    _, _, point = icc.paired_difference_ci(a, b, 5)
    expected = float(np.mean(a.loc[idx[:60]].to_numpy() - b.to_numpy()))
    assert point == pytest.approx(expected)


def test_paired_difference_ci_identical_series_zero() -> None:
    """同一序列的差值区间含 0 且点估计为 0。"""
    idx = pd.date_range("2020-01-01", periods=100)
    a = pd.Series(np.random.default_rng(1).normal(0.02, 0.1, 100), index=idx)
    lo, hi, point = icc.paired_difference_ci(a, a, 5)
    assert point == pytest.approx(0.0)
    assert lo <= 0 <= hi


def test_ic_confidence_table_columns() -> None:
    """表的列与排序。"""
    idx = pd.date_range("2020-01-01", periods=100)
    rng = np.random.default_rng(7)
    series = {"f1": pd.Series(rng.normal(0.05, 0.1, 100), index=idx), "f2": pd.Series(rng.normal(0.01, 0.1, 100), index=idx)}
    table = icc.ic_confidence_table(series, freq=5)
    assert list(table.columns) == ["factor", "IC", "CI_low", "CI_high", "CI_width", "显著", "n", "IC_IR"]
    assert table["factor"].iloc[0] == "f1"  # |IC| 更大


def test_ic_confidence_table_accepts_sequence() -> None:
    """也接受 ``[(名, 序列), ...]``。"""
    idx = pd.date_range("2020-01-01", periods=50)
    seq = [("a", pd.Series(np.random.default_rng(1).normal(0.02, 0.1, 50), index=idx))]
    assert len(icc.ic_confidence_table(seq, freq=5)) == 1


def test_ic_confidence_table_significant_flag() -> None:
    """远离 0 的强信号标显著。"""
    idx = pd.date_range("2020-01-01", periods=200)
    strong = pd.Series(np.random.default_rng(1).normal(0.30, 0.05, 200), index=idx)
    table = icc.ic_confidence_table({"strong": strong}, freq=5)
    assert bool(table["显著"].iloc[0]) is True


def test_ic_confidence_table_empty() -> None:
    """空输入返回空表。"""
    assert icc.ic_confidence_table({}, freq=5).empty


def test_ic_confidence_table_n_counts_valid() -> None:
    """``n`` 是有效点数（去 NaN 后）。"""
    idx = pd.date_range("2020-01-01", periods=50)
    values = pd.Series(np.random.default_rng(1).normal(0.02, 0.1, 50), index=idx)
    values.iloc[:10] = np.nan
    table = icc.ic_confidence_table({"a": values}, freq=5)
    assert int(table["n"].iloc[0]) == 40


def test_ic_confidence_table_ir_nan_on_constant() -> None:
    """恒定序列的 IR 返回 NaN，不是天文数字。"""
    idx = pd.date_range("2020-01-01", periods=100)
    table = icc.ic_confidence_table({"flat": pd.Series(0.05, index=idx)}, freq=5)
    assert math.isnan(table["IC_IR"].iloc[0])
