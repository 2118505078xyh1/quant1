"""因子看板（规格层 + 编排层）与多因子合成回测。

迁移期与旧项目的对照（临时脚本，跑完即弃）：

- ``default_factor_specs`` / ``zoo_factor_specs`` / ``alpha_factor_specs``：
  145 个规格的 ``key``/``kind``/``period``/``alpha_no``/``zoo_name`` 全一致
- ``factor_meta`` 145 个：``direction``/``required`` 全一致；``category``
  有 4 个不同（见 :func:`test_classify_alpha_stddev_order`）
- ``load_cross_section`` 真实库 40,548 行 × 23 列：值全一致
- ``build_factor_dataframe`` 18 个因子：**maxdiff 0.000e+00**
- ``factor_ic_table``：18 因子 × 4 个统计量 **maxdiff 0.000e+00**
- ``factor_correlation`` 8×8、``_pairs`` 3 对：maxdiff 0
- ``build_composite_score`` rank/原值/加权：maxdiff 0
- ``group_backtest`` / ``composite_group_backtest``（2 正交 × 3 权重）：
  相对差 **5.9e-08**（float32 价格矩阵的精度上限）
- ``rolling_factor_selection``（3 组参数）：DataFrame ``equals`` **True**
- ``walk_forward_composite`` score：maxdiff 0；净值相对差 5.9e-08

迁移中发现的 3 个旧项目 bug 与 2 个新实现 bug 都写成回归测试。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant1.factors import composite_backtest as C
from quant1.factors import dashboard as D
from quant1.factors import dashboard_specs as S


def _frame(n_codes: int = 30, n_days: int = 320, seed: int = 3) -> pd.DataFrame:
    """造一个带完整行情 + 基本面列的长表。"""
    r = np.random.default_rng(seed)
    rows = []
    for i in range(n_codes):
        dates = pd.bdate_range("2021-01-04", periods=n_days)
        px = 8 * np.exp(np.cumsum(r.normal(0, 0.018, n_days)))
        rows.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "code": f"{600000 + i}",
                    "open": px * 0.995,
                    "close": px,
                    "high": px * 1.012,
                    "low": px * 0.988,
                    "hfq_open": px * 0.995,
                    "hfq_close": px,
                    "hfq_high": px * 1.012,
                    "hfq_low": px * 0.988,
                    "volume": r.lognormal(14, 0.8, n_days),
                    "value": r.lognormal(17, 0.8, n_days),
                    "turnover": r.beta(2, 25, n_days),
                    "outstanding_shares": r.lognormal(20, 0.4, n_days),
                    "outstanding_market": r.lognormal(22, 0.4, n_days),
                    "PE": r.lognormal(3, 0.5, n_days),
                    "PB": r.lognormal(0.4, 0.5, n_days),
                    "ROE_TTM": r.normal(0.11, 0.07, n_days),
                    "GPM": r.normal(0.3, 0.1, n_days),
                    "NPM": r.normal(0.1, 0.06, n_days),
                    "CFP": r.normal(1.0, 0.5, n_days),
                    "NP_YoY": r.normal(0.1, 0.4, n_days),
                    "REV_YoY": r.normal(0.08, 0.3, n_days),
                    "DAR": r.beta(2, 3, n_days),
                    "EPS_TTM": r.normal(0.5, 0.3, n_days),
                    "OCFPS_TTM": r.normal(0.7, 0.5, n_days),
                    "BVPS": r.normal(6, 2, n_days),
                    "REV_TTM": r.lognormal(20, 0.5, n_days),
                    "NP_TTM": r.lognormal(18, 0.6, n_days),
                    "PEG": r.lognormal(0.5, 0.5, n_days),
                }
            )
        )
    return pd.concat(rows, ignore_index=True).sort_values(["code", "date"]).reset_index(drop=True)


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    return _frame()


@pytest.fixture(scope="module")
def built(frame: pd.DataFrame) -> pd.DataFrame:
    return D.build_factor_dataframe(frame, S.default_factor_specs())


# --------------------------------------------------------------------------
# 规格层
# --------------------------------------------------------------------------


def test_default_specs_count() -> None:
    """默认 18 个因子。"""
    assert len(S.default_factor_specs()) == 18


def test_default_specs_order_stable() -> None:
    """顺序即看板显示顺序 —— 改动会让截图与报告对不上。"""
    keys = [s.key for s in S.default_factor_specs()]
    assert keys[:5] == ["MV20", "MV60", "ma20", "bbic", "boll_down20"]
    assert keys[-2:] == ["amihud20", "pvcorr20"]


def test_default_specs_include_alpha_and_zoo() -> None:
    """``include_alphas`` / ``include_zoo`` 追加而非替换。"""
    base = S.default_factor_specs()
    assert len(S.default_factor_specs(include_alphas=True)) == len(base) + 101
    assert len(S.default_factor_specs(include_zoo=True)) == len(base) + 26


def test_every_default_spec_has_meta() -> None:
    """默认因子的每一个都要在 ``FACTOR_META`` 里登记。

    回退到注册表会得到 ``category="其他"`` —— 那说明手写元数据表漏了它。
    """
    for spec in S.default_factor_specs():
        assert S.factor_meta(spec.key).category != "其他", spec.key


def test_factor_meta_fallback_for_alpha() -> None:
    """alpha 走注册表回退，方向一律 0（不预设）。"""
    meta = S.factor_meta("Alpha#40")
    assert meta.category != "其他"
    assert meta.direction == 0
    assert len(meta.required) > 0


def test_factor_meta_fallback_for_zoo() -> None:
    """zoo 的方向与依赖列来自注册表（传统异象有理论符号）。"""
    meta = S.factor_meta("EP")
    assert meta.direction == 1
    assert meta.required == ("PE",)


def test_factor_meta_unknown_returns_placeholder() -> None:
    """未知因子返回 ``category="其他"`` 而不是抛错。"""
    meta = S.factor_meta("不存在的因子")
    assert meta.category == "其他"
    assert meta.direction == 0


def test_factor_categories_order() -> None:
    """类别顺序遵循 ``FACTOR_CATEGORIES``。"""
    groups = S.factor_categories(S.default_factor_specs())
    known = [c for c in S.FACTOR_CATEGORIES if c in groups]
    assert list(groups) == known + [c for c in groups if c not in S.FACTOR_CATEGORIES]


def test_missing_metadata_dependencies() -> None:
    """缺列时报出具体缺哪几列。"""
    missing = S.missing_metadata_dependencies(["PB", "EP", "alpha"], ["close", "PE"])
    assert missing == {"PB": ["PB"]}


def test_missing_metadata_dependencies_empty_when_complete() -> None:
    """依赖齐全时返回空 dict。"""
    assert S.missing_metadata_dependencies(["PB"], ["PB", "close"]) == {}


def test_require_period_raises_on_none() -> None:
    """``period=None`` 时抛可读错误，不是 ``int(None)`` 的 TypeError。"""
    spec = next(s for s in S.default_factor_specs() if s.kind == "raw")
    with pytest.raises(ValueError, match="需要 period"):
        S.require_period(spec)


def test_spec_columns_includes_raw_key() -> None:
    """``kind="raw"`` 的因子把自己加进依赖列。"""
    cols = S.spec_columns([S.FactorSpec("PB", "raw")])
    assert "PB" in cols


def test_spec_columns_zoo_uses_registry() -> None:
    """zoo 因子的依赖列从注册表取，不在本模块另抄一份。"""
    cols = S.spec_columns([S.FactorSpec("EP", "zoo", zoo_name="EP")])
    assert "PE" in cols


def test_alpha_factor_specs_rejects_unknown() -> None:
    """未知 alpha 编号报错。"""
    with pytest.raises(ValueError, match="未知的 alpha 编号"):
        S.alpha_factor_specs([999])


def test_zoo_factor_specs_rejects_unknown() -> None:
    """未知 zoo 名报错并列出可用项。"""
    with pytest.raises(ValueError, match="未知的 zoo 因子"):
        S.zoo_factor_specs(["not_a_factor"])


def test_classify_alpha_stddev_order() -> None:
    """``stddev`` 的判定必须**排在** ``adv+volume`` / ``vwap`` / ``ts_argmax`` 之后。

    旧实现的规则顺序反了，把 4 个 alpha 判错类别（`Alpha#1` 判成「波动」
    而它其实是 ``ts_argmax`` 的通道类；`Alpha#21` 判成「波动」而它是
    ``volume/adv`` 的流动性类）。类别只影响看板分组，不影响数值 ——
    但分组错了会让用户在一堆「波动」因子下面看到量价因子。
    """
    from quant1.factors.registry import classify_alpha

    assert classify_alpha("ts_argmax(stddev(returns, 20), 5)")[0] == "通道"
    assert classify_alpha("volume / adv20 + stddev(close, 5)")[0] == "流动性"
    assert classify_alpha("(close - open) + stddev(diff, 5)")[0] == "形态"


def test_classify_alpha_recognizes_ind_shorthand() -> None:
    """``_ind(`` 是 ``indneutralize`` 的项目内简写，分类器必须认。

    迁移时把公式体改成了 ``_ind(x, p)``，而分类器只匹配 ``indneutralize``
    —— 实测 22 个 alpha 的类别判错（17 个被判成「量价」）。
    """
    from quant1.factors.registry import classify_alpha

    assert classify_alpha("a = _ind(p.close, p)")[0] == "行业中性"
    assert classify_alpha("_indneutralize(x, industry)")[0] == "行业中性"


def test_builtin_required_from_formula() -> None:
    """builtin 的依赖列从公式文本推断，且 ``hfq_close`` 不会误报 ``close``。"""
    from quant1.factors.registry import builtin_required

    assert builtin_required("(hfq_close / delay(hfq_close, 20)) - 1") == ("hfq_close",)
    assert "close" not in builtin_required("std(hfq_close, 20)")


def test_registry_alpha_has_required_columns() -> None:
    """alpha 必须声明完整行情依赖 —— 空元组会让体检报「依赖齐全」。"""
    from quant1.factors.registry import by_name

    found = by_name("Alpha#40")
    assert found is not None
    assert set(found.required) >= {"high", "low", "close", "volume"}


# --------------------------------------------------------------------------
# ICD 打分 / 表格
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("ic", "ir", "eff", "stab", "pos"),
    [
        (0.11, 1.2, "强", "优秀", "正向"),
        (0.06, 0.55, "有效", "稳定", "正向"),
        (0.03, 0.35, "弱", "较不稳定", "正向"),
        (0.01, 0.1, "无效", "不稳定", "没有方向"),
        (-0.05, -0.6, "有效", "稳定", "反向"),
        (-0.12, -1.5, "强", "优秀", "反向"),
    ],
)
def test_ic_score_levels(ic: float, ir: float, eff: str, stab: str, pos: str) -> None:
    """六档判读（阈值 0.02/0.05/0.10 与 0.3/0.5/1.0）。"""
    got = D.ic_score(ic, ir)
    assert (got["有效性"], got["稳定性"], got["方向"]) == (eff, stab, pos)


def test_ic_score_nan_falls_to_worst() -> None:
    """``NaN`` 一路掉到最差标签，不抛异常也不显示「未知」。

    算不出来的因子不该在看板上占据「有效」的视觉位置。
    """
    got = D.ic_score(float("nan"), float("nan"))
    assert (got["有效性"], got["稳定性"], got["方向"]) == ("无效", "不稳定", "没有方向")


def test_factor_ic_table_accepts_strings(built: pd.DataFrame) -> None:
    """允许直接传列名 —— 旧实现只认 ``FactorSpec``，传字符串会 AttributeError。"""
    table = D.factor_ic_table(built, ["MV20", "PB"], freq=20)
    assert set(table["factor"]) == {"MV20", "PB"}


def test_factor_ic_table_skips_missing_column(built: pd.DataFrame) -> None:
    """不存在的列被跳过而不是报错。"""
    table = D.factor_ic_table(built, ["MV20", "不存在的因子"], freq=20)
    assert list(table["factor"]) == ["MV20"]


def test_factor_ic_table_by_year_columns(built: pd.DataFrame) -> None:
    """``by_year=True`` 追加 ``IC_<年>`` 与同号年数。"""
    specs = S.default_factor_specs()[:3]
    table = D.factor_ic_table(built, specs, freq=20, by_year=True)
    year_cols = [c for c in table.columns if c.startswith("IC_") and c[3:].isdigit()]
    assert len(year_cols) >= 1
    assert "IC_同号年数" in table.columns
    assert "IC_年数" in table.columns


def test_factor_ic_table_return_series(built: pd.DataFrame) -> None:
    """``return_series=True`` 返回与表逐行对应的字典。"""
    specs = S.default_factor_specs()[:3]
    table, series = D.factor_ic_table(built, specs, freq=20, return_series=True)
    assert list(series) == list(table["factor"])


def test_factor_ic_table_end_date_truncates(built: pd.DataFrame) -> None:
    """``end_date`` 截断数据，IC 点变少。"""
    spec = S.default_factor_specs()[:1]
    full = D.factor_ic_table(built, spec, freq=20)
    cut = D.factor_ic_table(built, spec, freq=20, end_date="2021-12-31")
    assert cut["n_periods"].iloc[0] < full["n_periods"].iloc[0]


def test_rank_factors_missing_icir_last(built: pd.DataFrame) -> None:
    """``IC_IR`` 为 NaN 的排在最后，但**不消失**。

    丢弃会让「算不出来」从表里消失，看起来像这个因子不存在。
    """
    table = pd.DataFrame({"factor": ["a", "b"], "IC": [0.05, 0.01], "IC_IR": [np.nan, 0.3]})
    ranked = D.rank_factors(table)
    assert list(ranked["factor"]) == ["b", "a"]


def test_format_ic_table_nan_as_dash(built: pd.DataFrame) -> None:
    """NaN 显示为 ``-``。"""
    table = pd.DataFrame({"factor": ["a"], "IC": [np.nan], "IC_std": [0.1], "IC_IR": [np.nan], "IC>0占比": [0.5]})
    out = D.format_ic_table(table)
    assert out["IC"].iloc[0] == "-"
    assert out["IC_std"].iloc[0] == "0.1000"


def test_summarize_dashboard_empty() -> None:
    """空表返回零值而不是崩。"""
    got = D.summarize_dashboard(pd.DataFrame())
    assert got["n_factors"] == 0
    assert got["best_factor"] == "-"


# --------------------------------------------------------------------------
# 相关矩阵
# --------------------------------------------------------------------------


def test_factor_correlation_diagonal_one(built: pd.DataFrame) -> None:
    """对角线恒为 1.0。"""
    specs = S.default_factor_specs()[:5]
    corr = D.factor_correlation(built, specs, sample_dates=30)
    assert np.allclose(np.diag(corr.to_numpy()), 1.0)


def test_factor_correlation_is_cross_sectional(built: pd.DataFrame) -> None:
    """逐日截面算完再平均 —— 结果与「整表混合算」不同。"""
    specs = S.default_factor_specs()[:4]
    cross = D.factor_correlation(built, specs, sample_dates=30)
    pooled = built[[s.key for s in specs]].corr(method="spearman")
    # 截面相关矩阵与混合池化相关矩阵不应该一样
    assert not np.allclose(cross.to_numpy(), pooled.to_numpy(), equal_nan=True, atol=1e-3)


def test_factor_correlation_pairs_matches_matrix(built: pd.DataFrame) -> None:
    """逐对算法必须与完整矩阵逐位一致。"""
    specs = S.default_factor_specs()[:5]
    corr = D.factor_correlation(built, specs, sample_dates=30)
    pairs = D.factor_correlation_pairs(built, specs, [("MV20", "PB"), ("ma20", "bbic")], sample_dates=30)
    for pair, value in pairs.items():
        assert value == corr.loc[pair[0], pair[1]]


def test_factor_correlation_pairs_self_is_one(built: pd.DataFrame) -> None:
    """``a == b`` 直接给 1.0。"""
    got = D.factor_correlation_pairs(built, S.default_factor_specs()[:2], [("MV20", "MV20")])
    assert got[("MV20", "MV20")] == 1.0


def test_find_redundant_factors_threshold(built: pd.DataFrame) -> None:
    """阈值越高，报出的重复对越少。"""
    specs = S.default_factor_specs()[:6]
    corr = D.factor_correlation(built, specs, sample_dates=30)
    assert len(D.find_redundant_factors(corr, 0.2)) >= len(D.find_redundant_factors(corr, 0.95))


def test_find_redundant_factors_keep_priority(built: pd.DataFrame) -> None:
    """``keep`` 名单里的因子不会被剔除，且顺序决定谁算「强者」。"""
    corr = pd.DataFrame(np.array([[1.0, 0.9], [0.9, 1.0]]), index=["a", "b"], columns=["a", "b"])
    pairs = D.find_redundant_factors(corr, 0.5, keep=["b"])
    assert pairs == [("b", "a", 0.9)]


def test_select_factors_by_ic_keeps_both_when_strong() -> None:
    """两者 IC 都够强时**不自动剔除**，只报告。

    实测 ``amihud20`` 对 ``value`` 正交化后残差 IC 仍有 0.435 ——
    高相关不等于冗余。
    """
    corr = pd.DataFrame(np.array([[1.0, 0.9], [0.9, 1.0]]), index=["a", "b"], columns=["a", "b"])
    ic = pd.DataFrame({"factor": ["a", "b"], "IC": [0.05, 0.04], "IC_IR": [0.5, 0.4]})
    kept, pairs = D.select_factors_by_ic(corr, ic, threshold=0.5, min_abs_ic=0.02)
    assert set(kept) == {"a", "b"}
    assert len(pairs) == 1


def test_select_factors_by_ic_drops_weak_one() -> None:
    """弱者 IC 低于门槛时才剔除。"""
    corr = pd.DataFrame(np.array([[1.0, 0.9], [0.9, 1.0]]), index=["a", "b"], columns=["a", "b"])
    ic = pd.DataFrame({"factor": ["a", "b"], "IC": [0.05, 0.005], "IC_IR": [0.5, 0.04]})
    kept, _ = D.select_factors_by_ic(corr, ic, threshold=0.5, min_abs_ic=0.02)
    assert kept == ["a"]


def test_select_factors_by_ic_empty_table() -> None:
    """空 IC 表时退回全部列。"""
    corr = pd.DataFrame(np.eye(2), index=["a", "b"], columns=["a", "b"])
    kept, pairs = D.select_factors_by_ic(corr, pd.DataFrame())
    assert kept == ["a", "b"]
    assert pairs == []


# --------------------------------------------------------------------------
# 合成打分
# --------------------------------------------------------------------------


def test_build_composite_score_rank_space(built: pd.DataFrame) -> None:
    """秩空间打分落在 [-1, 1]。"""
    score = C.build_composite_score(built, ["MV20", "PB"], rank_space=True)
    finite = score.to_numpy()
    finite = finite[np.isfinite(finite)]
    assert (finite >= -1.0).all() and (finite <= 1.0).all()


def test_build_composite_score_signs_flip(built: pd.DataFrame) -> None:
    """``signs=-1`` 让打分整体取反。"""
    a = C.build_composite_score(built, ["MV20"], rank_space=True)
    b = C.build_composite_score(built, ["MV20"], rank_space=True, signs={"MV20": -1.0})
    assert np.allclose(a.to_numpy(), -b.to_numpy(), equal_nan=True)


def test_build_composite_score_weights_mismatch() -> None:
    """因子数与权重数不一致时报错。"""
    with pytest.raises(ValueError, match="不一致"):
        C.build_composite_score(pd.DataFrame({"date": [1], "a": [1.0]}), ["a"], weights=[1.0, 2.0])


def test_build_composite_score_zero_weights() -> None:
    """权重全 0 报错而不是除零。"""
    with pytest.raises(ValueError, match="不能全部为 0"):
        C.build_composite_score(pd.DataFrame({"date": [1], "a": [1.0]}), ["a"], weights=[0.0])


def test_build_composite_score_missing_factor_is_nan(built: pd.DataFrame) -> None:
    """全部因子都不存在时返回全 NaN 而不是崩。"""
    score = C.build_composite_score(built, ["不存在1", "不存在2"])
    assert score.isna().all()


def test_build_composite_score_partial_weights(built: pd.DataFrame) -> None:
    """只对有效因子归一化 —— 缺失因子的权重不参与分母。"""
    score = C.build_composite_score(built, ["MV20", "不存在"], weights=[1.0, 1.0])
    assert np.isfinite(score.to_numpy()).any()


def test_batched_ranks_no_cross_factor_competition() -> None:
    """多个因子必须各自排名，不能横排在同一行竞争秩次。

    构造：因子 A 全相等、因子 B 递增。若横排竞争，A 的秩会被 B 拉开。
    """
    frame = pd.DataFrame({"date": pd.to_datetime(["2021-01-04"] * 5), "a": [1.0] * 5, "b": [1.0, 2.0, 3.0, 4.0, 5.0]})
    ranked = C._batched_cross_sectional_ranks(frame, ["a", "b"])
    # A 全相等 -> 秩都是 0.6（平均秩 3/5）
    assert np.allclose(ranked[:, 0], 0.6)
    assert np.allclose(ranked[:, 1], [0.2, 0.4, 0.6, 0.8, 1.0])


def test_batched_ranks_uneven_groups() -> None:
    """不同日期的股票数可以不同（不能假定等宽）。"""
    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(["2021-01-04"] * 3 + ["2021-01-05"] * 5),
            "a": [1.0, 2.0, 3.0, 1.0, 2.0, 3.0, 4.0, 5.0],
        }
    )
    ranked = C._batched_cross_sectional_ranks(frame, ["a"])
    assert np.allclose(ranked[:3, 0], [1 / 3, 2 / 3, 1.0])
    assert np.allclose(ranked[3:, 0], [0.2, 0.4, 0.6, 0.8, 1.0])


def test_batched_ranks_empty() -> None:
    """空输入返回 ``(0, n_factors)``。"""
    assert C._batched_cross_sectional_ranks(pd.DataFrame({"date": [], "a": []}), ["a"]).shape == (0, 1)


def test_rank_signal_days_drops_nan() -> None:
    """打分 NaN 的股票被剔除。"""
    got = C._rank_signal_days(np.array(["a", "b", "c"]), np.array([1, 1, 1], dtype="datetime64[ns]"), np.array([1.0, np.nan, 2.0]))
    assert list(next(iter(got.values()))) == ["a", "c"]


def test_rank_signal_days_stable_ties() -> None:
    """并列时保留原行序（与 ``sort_values(kind="mergesort")`` 一致）。"""
    codes = np.array(["z", "y", "x"])
    got = C._rank_signal_days(codes, np.array([1, 1, 1], dtype="datetime64[ns]"), np.array([5.0, 5.0, 5.0]))
    assert list(next(iter(got.values()))) == ["z", "y", "x"]


def test_rank_signal_days_descending_keeps_ties() -> None:
    """降序也不能用 ``reverse`` 打乱并列顺序。"""
    codes = np.array(["z", "y", "x"])
    got = C._rank_signal_days(codes, np.array([1, 1, 1], dtype="datetime64[ns]"), np.array([5.0, 5.0, 5.0]), ascending=False)
    assert list(next(iter(got.values()))) == ["z", "y", "x"]


def test_rank_signal_days_empty() -> None:
    """空输入返回空 dict。"""
    assert C._rank_signal_days(np.array([]), np.array([]), np.array([])) == {}


# --------------------------------------------------------------------------
# 分组回测
# --------------------------------------------------------------------------


def test_group_backtest_shape(built: pd.DataFrame) -> None:
    """返回 ``group_1..group_N`` 五列。"""
    nav = D.group_backtest(built, n_groups=5, freq=20)
    assert list(nav.columns) == [f"group_{i}" for i in range(1, 6)]


def test_group_backtest_uses_legacy_weights() -> None:
    """分组回测用**历史**权重表（6 因子，不含 ``DAR``）。

    换成 ``stock_score.FACTOR_WEIGHTS``（7 因子、含 ``DAR``）会让所有历史
    回测数字对不上 —— 实测净值末值最大差 3.54，``group_3`` 一个 4.43
    一个 0.89。

    Note:
        6 因子权重合计是 **1.0**（0.2×4 + 0.1×2），不是 0.9 —— 旧项目
        ``calc_buy_sizes`` 那处「合计 0.9」是另一个（已修的）bug。
    """
    assert sum(w for w, _ in D.LEGACY_SCORE_WEIGHTS.values()) == pytest.approx(1.0)
    assert set(D.LEGACY_SCORE_WEIGHTS) == {"NP_YoY", "CFP", "ROE_TTM", "GPM", "PE", "PB"}


def test_group_backtest_increments_frame(built: pd.DataFrame) -> None:
    """必须显式 ``add_frame`` —— 漏掉会抛 ``请先调用 add_frame()``。"""
    nav = D.group_backtest(built, n_groups=3, freq=20)
    assert len(nav) == built["date"].nunique()


def test_composite_group_backtest_requires_known_columns(built: pd.DataFrame) -> None:
    """全因子列都不存在时报错。"""
    with pytest.raises(ValueError, match="均不存在"):
        C.composite_group_backtest(built, ["不存在1", "不存在2"])


def test_composite_group_backtest_bad_weight_by(built: pd.DataFrame) -> None:
    """``weight_by`` 非法时报错。"""
    with pytest.raises(ValueError, match="weight_by"):
        C.composite_group_backtest(built, ["MV20"], weight_by="sharpe")


def test_composite_group_backtest_output_shape(built: pd.DataFrame) -> None:
    """信号日批量排序的结果形状正确。"""
    nav = C.composite_group_backtest(built, ["MV20", "PB"], n_groups=3, freq=20)
    assert list(nav.columns) == ["group_1", "group_2", "group_3"]


def test_composite_group_backtest_ic_table_direction(built: pd.DataFrame) -> None:
    """传 ``ic_table`` 时按 IC 符号定向 —— 不给会把负 IC 因子用反。"""
    keys = ["value", "amihud20"]
    ic_table = D.factor_ic_table(built, keys, freq=20)
    with_ic = C.composite_group_backtest(built, keys, n_groups=3, freq=20, ic_table=ic_table)
    without = C.composite_group_backtest(built, keys, n_groups=3, freq=20)
    assert not np.allclose(with_ic.to_numpy(), without.to_numpy())


# --------------------------------------------------------------------------
# 走前选择
# --------------------------------------------------------------------------


def test_rolling_selection_lookback_too_small(built: pd.DataFrame) -> None:
    """``lookback_years < 1`` 报错。"""
    with pytest.raises(ValueError, match="lookback_years"):
        C.rolling_factor_selection(built, S.default_factor_specs()[:3], lookback_years=0)


def test_rolling_selection_corr_conflict(built: pd.DataFrame) -> None:
    """``corr`` 与 ``corr_from_training`` 不能同时给。"""
    with pytest.raises(ValueError, match="二选一"):
        C.rolling_factor_selection(built, S.default_factor_specs()[:3], corr=pd.DataFrame(), corr_from_training=True)


def test_rolling_selection_columns(built: pd.DataFrame) -> None:
    """输出列固定（下游按名取）。"""
    out = C.rolling_factor_selection(built, S.default_factor_specs()[:6], freq=20, lookback_years=1)
    assert list(out.columns) == ["year", "factors", "n_factors", "train_years", "train_ic", "signs"]


def test_rolling_selection_no_future_years(built: pd.DataFrame) -> None:
    """目标年必须晚于全部训练年 —— 这是防前视的核心。"""
    out = C.rolling_factor_selection(built, S.default_factor_specs()[:6], freq=20, lookback_years=1)
    for row in out.itertuples():
        train_end = int(str(row.train_years).split("-")[-1])
        assert train_end < row.year


def test_rolling_selection_signs_match_train_ic(built: pd.DataFrame) -> None:
    """``signs`` 必须与训练期 IC 同号 —— 用目标年 IC 定向就是偷看答案。"""
    out = C.rolling_factor_selection(built, S.default_factor_specs()[:6], freq=20, lookback_years=1)
    for row in out.itertuples():
        for name, ic in row.train_ic.items():
            assert row.signs[name] == (1.0 if ic >= 0 else -1.0)


def test_rolling_selection_max_factors(built: pd.DataFrame) -> None:
    """``max_factors`` 限制每年选中的数量。"""
    out = C.rolling_factor_selection(built, S.default_factor_specs(), freq=20, lookback_years=1, max_factors=2)
    assert (out["n_factors"] <= 2).all()


def test_walk_forward_requires_columns(built: pd.DataFrame) -> None:
    """缺 ``hfq_close`` 时报错并点名。"""
    with pytest.raises(ValueError, match="缺少"):
        C.walk_forward_composite(built.drop(columns=["hfq_close"]), S.default_factor_specs()[:3])


def test_walk_forward_single_year_raises(built: pd.DataFrame) -> None:
    """年份不足时报错，且提示区分「年份不够」与「IC 不够」。"""
    one_year = built[built["date"] < "2022-01-01"]
    with pytest.raises(ValueError, match="至少"):
        C.walk_forward_composite(one_year, S.default_factor_specs()[:3], lookback_years=2)


def test_walk_forward_bad_best_group(built: pd.DataFrame) -> None:
    """``best_group`` 越界时报错。"""
    with pytest.raises(ValueError, match="best_group"):
        C.walk_forward_composite(built, S.default_factor_specs()[:6], freq=20, lookback_years=1, best_group=99)


def test_walk_forward_default_best_group_warns(built: pd.DataFrame, caplog) -> None:
    """默认 ``best_group=None`` 回退到最高分位并**显式告警**。

    这是已知次优选择（A 股实测 group_4 最好，group_5 在 2020-2025 是最差组）。
    改默认值会让所有历史结果对不上，所以保留默认 + 告警。
    """
    import logging

    with caplog.at_level(logging.WARNING):
        out = C.walk_forward_composite(built, S.default_factor_specs()[:6], freq=20, lookback_years=1, n_groups=3)
    assert "best_group" in caplog.text
    assert "attribution" in out


def test_walk_forward_score_only_in_later_years(built: pd.DataFrame) -> None:
    """训练期没有打分 —— 那段区间不该回测出「持股不动」的平坦净值。"""
    out = C.walk_forward_composite(built, S.default_factor_specs()[:6], freq=20, lookback_years=1, best_group=2)
    first_year = int(out["selection"]["year"].min())
    assert pd.to_datetime(out["values"].index).year.min() >= first_year


def test_group_backtest_attribution_unknown_column(built: pd.DataFrame) -> None:
    """净值列不存在时报错并列出可用列。"""
    nav = D.group_backtest(built, n_groups=3, freq=20)
    with pytest.raises(ValueError, match="不存在"):
        C.group_backtest_attribution(nav, column="group_99")


def test_group_backtest_attribution_returns_text(built: pd.DataFrame) -> None:
    """返回四件套（yearly / rolling / text / total_return）。"""
    nav = D.group_backtest(built, n_groups=3, freq=20)
    got = C.group_backtest_attribution(nav, column="group_3", window_years=1)
    assert set(got) == {"yearly", "rolling", "text", "total_return"}
    assert isinstance(got["text"], str) and got["text"]


def test_cost_profile_sets_min_commission() -> None:
    """费率配置必须显式带最低佣金。

    ``CostProfile`` 字段默认是 0（免五），漏传会让小资金回测偏乐观 ——
    实测 1.96pp。
    """
    from quant1.config import MIN_COMMISSION

    cost = C.cost_profile(None, None)
    assert cost.min_commission == MIN_COMMISSION
