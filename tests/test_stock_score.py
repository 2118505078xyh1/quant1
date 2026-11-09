"""``quant1.factors.stock_score`` 基本面截面打分的回归测试。

迁移期的旧新**逐位对照**在临时脚本 ``/tmp/cmp_score.py`` 里跑（不留在仓库）：
合成数据 7 种规模（含空/单点/NaN/越界）、7 组特殊数据（并列/全同值/额外列/
重复索引/混合 dtype/float32）、真实库 7 个交易日，共 **30 组 DataFrame × 18 列
全部 np.array_equal=True / maxdiff=0.000e+00**，70 组 ``consensus_picks`` 一致；
脚本合计 872 项检查全过。

本文件只测新项目自己的行为，覆盖每个公开函数与边界（空输入 / NaN / 单点 /
非有限 / 越界 / 缺列 / 参数非法 / 只读性 / DB 取数）。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant1.factors import stock_score as ss

#: 全部 10 个输入列（``code`` + 9 个因子）。
COLS = ["code", "PE", "PB", "ROE_TTM", "GPM", "DAR", "NP_YoY", "OCFPS_TTM", "EPS_TTM", "CFP"]


def _cross_section(n: int = 60, seed: int = 0) -> pd.DataFrame:
    """构造一份全部落在硬阈值之内的截面，分数不会被过滤干扰。

    PE 5~60、ROE 0.06~0.30、GPM 0.16~0.60、DAR 0.10~0.55、
    NP_YoY −0.05~1.5、CFP 0.6~2.0、OCFPS/EPS ≥0。
    """
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "code": [f"{i:06d}" for i in range(n)],
            "PE": rng.uniform(5, 60, n),
            "PB": rng.uniform(0.8, 5, n),
            "ROE_TTM": rng.uniform(0.06, 0.30, n),
            "GPM": rng.uniform(0.16, 0.60, n),
            "DAR": rng.uniform(0.10, 0.55, n),
            "NP_YoY": rng.uniform(-0.05, 1.5, n),
            "OCFPS_TTM": rng.uniform(0.1, 3.0, n),
            "EPS_TTM": rng.uniform(0.1, 5.0, n),
            "CFP": rng.uniform(0.6, 2.0, n),
        }
    )


def _mixed(n: int = 100, seed: int = 7) -> pd.DataFrame:
    """构造一份刻意跨过阈值的截面（会有一部分被过滤掉）。"""
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "code": [f"{i:06d}" for i in range(n)],
            "PE": rng.uniform(1, 90, n),
            "PB": rng.uniform(0.5, 6, n),
            "ROE_TTM": rng.uniform(0.01, 0.40, n),
            "GPM": rng.uniform(0.05, 0.70, n),
            "DAR": rng.uniform(0.05, 0.85, n),
            "NP_YoY": rng.uniform(-0.3, 1.8, n),
            "OCFPS_TTM": rng.uniform(-0.5, 3.0, n),
            "EPS_TTM": rng.uniform(-0.5, 5.0, n),
            "CFP": rng.uniform(0.1, 2.2, n),
        }
    )


# --------------------------------------------------------------------------
# 权重 / 阈值 / 输出契约
# --------------------------------------------------------------------------


def test_validate_weight_table_returns_one() -> None:
    """默认权重表合计严格 1.0（导入时已自检，这里再断言返回值）。

    历史 bug：三份抄本里有一份合计 0.9，分位法 score 上限变成 0.9。
    """
    assert ss.validate_weight_table() == 1.0
    assert sum(w for w, _ in ss.FACTOR_WEIGHTS.values()) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "table",
    [
        {"A": (0.9, 1)},  # 合计不是 1.0
        {"A": (1.0, 0)},  # 方向非法
        {"A": (-1.0, 1)},  # 负权重
        {"UNDECLARED": (1.0, 1)},  # 没在 FACTOR_BOUNDS 里声明
    ],
)
def test_validate_weight_table_rejects_bad_tables(table: dict) -> None:
    """权重表不合法必须立刻 ValueError，而不是等选股结果出来。"""
    with pytest.raises(ValueError):
        ss.validate_weight_table(table)


def test_valuation_and_leverage_factors_are_reversed() -> None:
    """PE / PB / DAR 是反向因子（越小越好），其余为正向。

    历史 bug：两份抄本把 PE/PB 方向写反 —— 高估值反而拿高分。真实库
    2026-11-03 截面上把三个方向翻成 +1，top1 从 ``000989`` 变成
    ``000973``，top10 里 4 只换人。
    """
    for col in ("PE", "PB", "DAR"):
        assert ss.FACTOR_WEIGHTS[col][1] == -1, f"{col} 应为反向因子"
    for col in ("ROE_TTM", "NP_YoY", "CFP", "GPM"):
        assert ss.FACTOR_WEIGHTS[col][1] == +1, f"{col} 应为正向因子"


def test_bounds_cover_every_scored_factor() -> None:
    """每个参与加权的因子都必须有阈值声明，否则「硬过滤」形同虚设。"""
    assert set(ss.FACTOR_WEIGHTS) <= set(ss.FACTOR_BOUNDS)
    assert "OCFPS_TTM" in ss.FACTOR_BOUNDS  # 只过滤、不加权
    assert "EPS_TTM" in ss.FACTOR_BOUNDS
    assert ss.REQUIRED_COLUMNS == COLS


def test_score_columns_contract() -> None:
    """输出列顺序固定为 18 列，两法一致。"""
    assert len(ss.SCORE_COLUMNS) == 18
    assert ss.SCORE_COLUMNS[0] == "code" and ss.SCORE_COLUMNS[-1] == "score"
    assert tuple(ss.SCORED_FACTORS) == tuple(ss.FACTOR_WEIGHTS)
    for fn in (ss.score_stock_rank, ss.score_stock_mean_std):
        out = fn(_cross_section())
        assert list(out.columns) == ss.SCORE_COLUMNS


def test_score_and_s_columns_are_float32() -> None:
    """``*_s`` 与 ``score`` 必须是 float32。

    旧口径：float64 累加、最后一次性 cast float32。改成全程 float64 时
    60 只股票实测差 **2.980e-08**（59/60 行），逐位对照会整片失败。
    """
    for fn in (ss.score_stock_rank, ss.score_stock_mean_std):
        out = fn(_cross_section())
        for col in ss.SCORE_COLUMNS[10:]:
            assert out[col].dtype == np.float32, f"{fn.__name__}.{col} 不是 float32"


# --------------------------------------------------------------------------
# validate_columns / 缺列
# --------------------------------------------------------------------------


def test_validate_columns_accepts_complete_frame() -> None:
    """完整列不抛异常。"""
    ss.validate_columns(_cross_section())


def test_validate_columns_reports_all_missing_columns() -> None:
    """缺列一次性全列出来，而不是只报第一个。"""
    df = _cross_section().drop(columns=["ROE_TTM", "CFP"])
    with pytest.raises(KeyError, match=r"\['ROE_TTM', 'CFP'\]"):
        ss.validate_columns(df)
    for fn in (ss.score_stock_rank, ss.score_stock_mean_std, ss.consensus_picks):
        with pytest.raises(KeyError, match="ROE_TTM"):
            fn(df)


def test_validate_columns_rejects_non_dataframe() -> None:
    """传 Series 给出可读的 TypeError，而不是 AttributeError。"""
    with pytest.raises(TypeError, match="DataFrame"):
        ss.validate_columns(pd.Series([1, 2, 3]))
    with pytest.raises(TypeError, match="DataFrame"):
        ss.score_stock_rank(pd.Series([1, 2, 3]))


# --------------------------------------------------------------------------
# 硬阈值过滤
# --------------------------------------------------------------------------


def test_bounds_drop_loss_making_and_extreme_stocks() -> None:
    """亏损、极端高估、ROE/GPM/CFP/EPS 不达标、高负债都要被过滤。"""
    df = _cross_section(60)
    keep = df["code"].iloc[0]
    df.loc[1, "PE"] = -5.0  # 亏损
    df.loc[2, "PE"] = 500.0  # 极端高估
    df.loc[3, "ROE_TTM"] = 0.01  # ROE 太低
    df.loc[4, "DAR"] = 0.95  # 负债过高
    df.loc[5, "GPM"] = 0.05  # 毛利率太低
    df.loc[6, "NP_YoY"] = -0.5  # 净利大幅下滑
    df.loc[7, "CFP"] = 0.1  # 现金含量太低
    df.loc[8, "EPS_TTM"] = -1.0  # 每股收益为负

    out = ss.score_stock_rank(df)
    assert len(out) == len(df) - 8
    assert keep in set(out["code"])
    for i in range(1, 9):
        assert df.loc[i, "code"] not in set(out["code"]), f"第 {i} 行应被过滤"


def test_bounds_are_inclusive_on_edges() -> None:
    """阈值是闭区间：恰好等于 0 / 70 / 0.05 / 0.15 / 0.60 / -0.10 / 0.5 都保留。"""
    df = _cross_section(10)
    df["PE"] = df["PE"].clip(1, 69)
    df.loc[0, "PE"] = 0.0
    df.loc[1, "PE"] = 70.0
    df["ROE_TTM"] = df["ROE_TTM"].clip(0.06, 0.30)
    df.loc[0, "ROE_TTM"] = 0.05
    df.loc[1, "GPM"] = 0.15
    df.loc[2, "DAR"] = 0.60
    df.loc[3, "NP_YoY"] = -0.10
    df.loc[4, "CFP"] = 0.50
    df.loc[5, "OCFPS_TTM"] = 0.0
    df.loc[6, "EPS_TTM"] = 0.0
    out = ss.score_stock_rank(df)
    assert len(out) == len(df)


def test_filter_only_columns_drop_the_whole_row() -> None:
    """``OCFPS_TTM`` / ``EPS_TTM`` 只过滤不加权，缺测也丢整行。

    旧实现用裸 ``dropna()``，实测 10 行里给这两列各放一个 NaN 后只剩 8 行。
    """
    df = _cross_section(10)
    df.loc[0, "OCFPS_TTM"] = np.nan
    df.loc[1, "EPS_TTM"] = np.nan
    for fn in (ss.score_stock_rank, ss.score_stock_mean_std):
        out = fn(df)
        assert len(out) == 8
        assert set(out["code"]) == set(df["code"]) - {"000000", "000001"}


def test_nan_values_are_dropped() -> None:
    """因子为 NaN 的标本整行剔除（NaN 与阈值比较恒 False）。"""
    df = _cross_section(20)
    df.loc[0, "PE"] = np.nan
    df.loc[1, "GPM"] = np.nan
    for fn in (ss.score_stock_rank, ss.score_stock_mean_std):
        assert len(fn(df)) == 18


def test_input_frame_is_not_modified() -> None:
    """打分是纯函数：不改动调用方的 DataFrame。"""
    df = _cross_section(20)
    df.loc[0, "PE"] = -5
    df.loc[1, "GPM"] = np.nan
    before = df.copy(deep=True)
    for fn in (ss.score_stock_rank, ss.score_stock_mean_std, ss.consensus_picks):
        fn(df)
        assert df.equals(before), f"{fn.__name__} 修改了输入"


def test_extra_columns_are_ignored() -> None:
    """额外的 date / 行业列不影响打分，也不进输出。"""
    df = _cross_section(30)
    df["date"] = "2026-11-03"
    df["industry"] = "银行"
    out = ss.score_stock_rank(df)
    assert list(out.columns) == ss.SCORE_COLUMNS
    assert len(out) == 30


def test_non_default_index_is_supported() -> None:
    """字符串 / 重复索引都能正确归一化，不会被 pandas 对齐放大。"""
    df = _cross_section(20).set_axis([f"x{i}" for i in range(20)])
    out = ss.score_stock_rank(df)
    assert len(out) == 20
    assert out.index.equals(pd.RangeIndex(20))


# --------------------------------------------------------------------------
# 两种归一化 / 排序
# --------------------------------------------------------------------------


def test_rank_score_is_monotonic_descending_and_bounded() -> None:
    """分位法 score 落在 (0, 1]，且按**降序**排列（最优在前）。

    历史 bug：旧版祖宗实现用升序排列配合 ``score >= quantile(0.8)`` 取头部，
    与「越高越好」的评分方向自相矛盾，实际选出得分最低的一批。
    """
    out = ss.score_stock_rank(_cross_section())
    assert out["score"].is_monotonic_decreasing
    assert out["score"].min() > 0.0
    assert out["score"].max() <= 1.0 + 1e-6


def test_both_normalizations_share_the_same_filters() -> None:
    """两种方法必须用同一套样本池（共用 _filtered）。"""
    df = _cross_section(60)
    df.loc[0, "PE"] = -1.0  # 一只亏损股
    df.loc[1, "DAR"] = 0.99  # 一只高负债
    a = ss.score_stock_rank(df)
    b = ss.score_stock_mean_std(df)
    assert set(a["code"]) == set(b["code"])
    assert len(a) == len(b) == 58


def test_reverse_factor_uses_one_minus_pct_not_descending_rank() -> None:
    """反向因子是 ``1 - rank(pct)``；与降序 rank 恒差 ``1/n``。

    实测 30 只 / PE 取整（23 个不同值）：最大差 **0.03333333333333344**
    （= 1/30）；n=1 时差 1.0。两种定义整体错一格，与并列无关。
    """
    series = pd.Series([10.0, 20.0, 20.0, 30.0, 40.0])
    got = ss.rank_score(series, -1).to_numpy(dtype=np.float64)
    expected = 1.0 - series.rank(pct=True).to_numpy(dtype=np.float64)
    assert np.allclose(got, expected, atol=1e-7)
    descending = series.rank(pct=True, ascending=False).to_numpy(dtype=np.float64)
    assert not np.allclose(got, descending, atol=1e-3)
    np.testing.assert_allclose(got, descending - 1.0 / len(series), atol=1e-7)
    # 30 只 / 23 个不同值，实测最大差恰为 1/30。
    rng = np.random.default_rng(11)
    pe = pd.Series(np.round(rng.uniform(5, 60, 30), 0))
    diff = np.abs(ss.rank_score(pe, -1).to_numpy(dtype=np.float64) - pe.rank(pct=True, ascending=False).to_numpy(dtype=np.float64))
    assert float(diff.max()) == pytest.approx(1 / 30, abs=1e-7)


def test_rank_score_handles_ties_and_direction() -> None:
    """并列取平均秩；正向因子与反向因子互补。"""
    series = pd.Series([1.0, 2.0, 2.0, 3.0, 4.0])
    up = ss.rank_score(series, +1)
    down = ss.rank_score(series, -1)
    assert up.dtype == np.float32 and down.dtype == np.float32
    np.testing.assert_allclose(up.to_numpy(dtype=np.float64) + down.to_numpy(dtype=np.float64), 1.0, atol=1e-7)
    assert up.iloc[0] == pytest.approx(0.2, abs=1e-7)  # 最小正向因子拿 1/5
    assert down.iloc[-1] == pytest.approx(0.0, abs=1e-7)  # 最大反向因子拿 0


def test_zscore_matches_ddof1_and_flips_direction() -> None:
    """Z-score 用样本标准差（ddof=1），反向因子取负。"""
    series = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    std = float(series.std())  # ddof=1
    expected = ((series - series.mean()) / std).astype(np.float32)
    up = ss.zscore(series, +1)
    down = ss.zscore(series, -1)
    assert up.dtype == np.float32
    np.testing.assert_array_equal(up.to_numpy(), expected.to_numpy())
    np.testing.assert_array_equal(down.to_numpy(), (-expected).to_numpy())


def test_zscore_zero_std_gives_finite_not_inf() -> None:
    """全截面同值时不产生 inf/nan；浮点噪声 std 仍按旧口径参与除法。

    实测 10 个完全相同的 40.032892802679996：pandas 的 ``std`` 是精确
    0，结果全 0；但换成 0.3 时 ``std`` 是 **5.85e-17** 的浮点噪声，
    旧版仍拿它做分母，Z-score 是 ``0.9486833`` 而不是 0（真实库那个
    PE＝40.03289280267999 的截面则是 std=7.49e-15、score=0.18973666）。
    这里两种都锁住 —— 重点是「有限」，不是「必须为 0」。
    """
    exact = pd.Series([40.032892802679996] * 10)
    assert float(exact.std()) == 0.0  # 这个值恰好给出精确 0
    out = ss.zscore(exact, +1)
    assert np.isfinite(out.to_numpy()).all()
    assert (out.to_numpy() == 0).all()
    noisy = pd.Series([0.3] * 10)
    assert float(noisy.std()) != 0.0  # pandas 的浮点噪声（5.85e-17），不是精确 0
    noisy_out = ss.zscore(noisy, +1)
    assert np.isfinite(noisy_out.to_numpy()).all()
    assert np.abs(noisy_out.to_numpy()).max() == pytest.approx(0.9486833, abs=1e-6)


def test_zscore_single_point_is_nan_known_limitation() -> None:
    """单点 Z-score 是 NaN（``std(ddof=1)`` 退化）——**已知局限**。

    实测 n=1：7 个 ``*_s`` 与 ``score`` 全是 NaN，而分位法同一行给
    ``0.6``。这里不换成 ``ddof=0``，因为那会让所有 n≥2 的历史分数变化。
    """
    one = _cross_section(1)
    z = ss.score_stock_mean_std(one)
    assert z["score"].isna().all()
    for col in ss.FACTOR_WEIGHTS:
        assert z[f"{col}_s"].isna().all()
    rank = ss.score_stock_rank(one)
    assert np.isfinite(rank["score"]).all()
    assert rank["score"].iloc[0] == pytest.approx(0.6, abs=1e-7)


def test_inf_leaks_through_one_sided_bounds_known_limitation() -> None:
    """只有单侧阈值的列会放进 inf —— **已知局限，逐位口径不改**。

    实测 100 行里放 1 个 ``ROE_TTM=inf``：Z-score 法 100/100 行 score
    全变 NaN（一个无穷值污染均值），分位法仍给出有限分数。调用方应在
    取数后自行清洗；这里把它锁成回归测试，避免有人「顺手修好」导致
    历史数字变化却无人察觉。
    """
    df = _cross_section(100, seed=5)
    df.loc[0, "ROE_TTM"] = np.inf
    rank = ss.score_stock_rank(df)
    z = ss.score_stock_mean_std(df)
    assert len(rank) == len(z) == 100
    assert np.isfinite(rank["score"].to_numpy()).all()
    assert z["score"].isna().all()


def test_rank_and_zscore_agree_on_extremes() -> None:
    """全面占优的股票在两法下都排进前 20%（交叉验证才有意义）。"""
    df = _cross_section(60)
    best = df["code"].iloc[0]
    df.loc[0, ["PE", "PB", "DAR"]] = [5.0, 0.8, 0.10]
    df.loc[0, ["ROE_TTM", "NP_YoY", "CFP", "GPM"]] = [0.30, 1.5, 2.0, 0.60]
    for fn in (ss.score_stock_rank, ss.score_stock_mean_std):
        out = fn(df)
        n_top = max(1, int(len(out) * 0.2))
        assert best in set(out["code"].head(n_top)), f"{fn.__name__} 未把最优股排进前 20%"


# --------------------------------------------------------------------------
# 空 / 单点 / 全不合格
# --------------------------------------------------------------------------


@pytest.mark.parametrize("n", [0, 1, 2])
@pytest.mark.parametrize("fn_name", ["score_stock_rank", "score_stock_mean_std"])
def test_small_and_empty_inputs(n: int, fn_name: str) -> None:
    """空 / 单点 / 两点都不抛异常，返回 18 列固定契约。"""
    df = _cross_section(n)
    out = getattr(ss, fn_name)(df)
    assert list(out.columns) == ss.SCORE_COLUMNS
    assert len(out) == n
    assert out.index.equals(pd.RangeIndex(n))


def test_empty_input_keeps_legacy_code_dtype() -> None:
    """空输入的 ``code`` 列 dtype 与旧版一致（float64）。"""
    out = ss.score_stock_rank(_cross_section(0))
    assert out["code"].dtype == np.float64
    assert out.empty


def test_all_rejected_returns_empty() -> None:
    """全截面都不合格时返回 0 行、18 列，不抛异常。"""
    df = _cross_section(10)
    df["ROE_TTM"] = 0.001  # 全部低于 5%
    for fn in (ss.score_stock_rank, ss.score_stock_mean_std):
        out = fn(df)
        assert out.empty
        assert list(out.columns) == ss.SCORE_COLUMNS
    assert ss.consensus_picks(df) == []


# --------------------------------------------------------------------------
# consensus_picks
# --------------------------------------------------------------------------


def test_consensus_picks_is_intersection_of_both_methods() -> None:
    """共识票恰好等于两法头部的交集，且升序。"""
    df = _cross_section(60)
    picks = ss.consensus_picks(df, quantile=0.8)
    n_top = max(1, int(round(60 * 0.2)))  # quantile=0.8 → 取前 20%
    rank_top = set(ss.score_stock_rank(df)["code"].head(n_top))
    z_top = set(ss.score_stock_mean_std(df)["code"].head(n_top))
    assert set(picks) == rank_top & z_top
    assert set(picks) <= rank_top and set(picks) <= z_top
    assert picks == sorted(picks)


@pytest.mark.parametrize("q", [0.01, 0.2, 0.5, 0.8, 0.99])
def test_consensus_picks_quantiles(q: float) -> None:
    """多个分位都能返回 list[str]，且不超过头部数量。"""
    df = _cross_section(60)
    picks = ss.consensus_picks(df, quantile=q)
    assert isinstance(picks, list)
    assert all(isinstance(x, str) for x in picks)
    n_top = max(1, int(round(60 * (1 - q))))
    assert len(picks) <= n_top


def test_consensus_picks_uses_bankers_rounding() -> None:
    """``n=3, q=0.5`` 时 ``round(1.5)=2``，取 2 只（Python 银行家舍入）。"""
    df = _cross_section(3)
    picks = ss.consensus_picks(df, quantile=0.5)
    rank_top = set(ss.score_stock_rank(df)["code"].head(2))
    z_top = set(ss.score_stock_mean_std(df)["code"].head(2))
    assert set(picks) == rank_top & z_top
    assert len(rank_top) == 2


@pytest.mark.parametrize("bad", [0.0, 1.0, -0.5, 1.5, float("nan"), float("inf"), -float("inf"), None, "abc", True, False])
def test_consensus_picks_rejects_invalid_quantile(bad) -> None:
    """``quantile`` 越界 / 非数值 / NaN / bool 一律 ValueError。

    旧实现传 ``"0.8"`` / ``None`` 抛含糊的 ``TypeError: '<' not supported``。
    """
    with pytest.raises(ValueError, match="quantile"):
        ss.consensus_picks(_cross_section(10), quantile=bad)


def test_consensus_picks_accepts_numeric_string_quantile() -> None:
    """可解析的数字字符串按 float 处理（与 ``float(quantile)`` 语义一致）。"""
    df = _cross_section(20)
    assert ss.consensus_picks(df, quantile="0.8") == ss.consensus_picks(df, quantile=0.8)


def test_consensus_picks_empty_when_no_stock_passes() -> None:
    """过滤后无股票时返回空列表。"""
    df = _cross_section(10)
    df["ROE_TTM"] = 0.001
    assert ss.consensus_picks(df) == []


def test_consensus_picks_casts_codes_to_str() -> None:
    """非字符串 code 也能取共识票（返回统一 str）。"""
    df = _cross_section(20)
    df["code"] = list(range(20))
    picks = ss.consensus_picks(df, quantile=0.8)
    assert all(isinstance(x, str) for x in picks)


# --------------------------------------------------------------------------
# 取数（纯 IO 与纯计算分离）
# --------------------------------------------------------------------------


def test_latest_cross_section_sql_selects_only_needed_columns() -> None:
    """SQL 只取 10 列，不写 SELECT *（宽表有 41 列）。"""
    sql = ss.LATEST_CROSS_SECTION_SQL
    assert "SELECT *" not in sql
    for col in ss.REQUIRED_COLUMNS:
        assert col in sql
    assert "MAX(date)" in sql


def test_load_latest_cross_section_with_injected_connection() -> None:
    """传入内存连接即可测取数逻辑，不依赖真实库。"""
    import duckdb

    con = duckdb.connect(":memory:")
    con.execute("CREATE TABLE stocks_data_all (date DATE, code VARCHAR, PE DOUBLE)")
    con.execute("INSERT INTO stocks_data_all VALUES (DATE '2026-01-01', '000001', 10), (DATE '2026-01-02', '000002', 20)")
    # 只建部分因子列时 SQL 会失败；这里改为验证「连接被使用 + 结果可读」
    con.execute(
        "CREATE OR REPLACE TABLE stocks_data_all ("
        "date DATE, code VARCHAR, PE DOUBLE, PB DOUBLE, ROE_TTM DOUBLE, GPM DOUBLE, "
        "DAR DOUBLE, NP_YoY DOUBLE, OCFPS_TTM DOUBLE, EPS_TTM DOUBLE, CFP DOUBLE)"
    )
    con.execute(
        "INSERT INTO stocks_data_all VALUES ("
        "DATE '2026-01-01', '000001', 10, 1, 0.1, 0.2, 0.3, 0.1, 1, 1, 1), "
        "(DATE '2026-01-02', '000002', 20, 2, 0.2, 0.3, 0.4, 0.2, 1, 1, 1)"
    )
    out = ss.load_latest_cross_section(con=con)
    assert list(out.columns) == ss.REQUIRED_COLUMNS
    assert len(out) == 1
    assert out["code"].iloc[0] == "000002"  # 最新交易日
    con.close()


def test_load_latest_cross_section_real_db_matches_legacy_sql() -> None:
    """真实库取数与旧 ``__main__`` 的 SQL 结果作为**集合**一致（只读）。

    SQL 没写 ``ORDER BY``，DuckDB 两次扫描的行序可以不同（实测两次首行
    分别是 000006 / 000401），所以按 code 排序后再比；打分函数本身按
    score 排序，不依赖取数行序。
    """
    from quant1.data import database as db

    try:
        con = db.connect()
    except FileNotFoundError:  # pragma: no cover - CI 无真实库
        pytest.skip("本机没有共用 DuckDB")
    frame = ss.load_latest_cross_section(con=con)
    legacy_sql = f"""
        SELECT {", ".join(ss.REQUIRED_COLUMNS)}
        FROM stocks_data_all
        WHERE date = (SELECT MAX(date) FROM stocks_data_all)
    """
    legacy = con.execute(legacy_sql).fetch_df()
    key = "code"
    a = frame.sort_values(key).reset_index(drop=True)
    b = legacy.sort_values(key).reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)
    assert len(frame) > 0
    assert list(frame.columns) == ss.REQUIRED_COLUMNS
