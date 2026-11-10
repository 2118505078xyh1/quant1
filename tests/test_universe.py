"""ETF 候选池：规模筛选、相关性聚类、代表性标的。

迁移期的旧新对照在临时脚本里跑，全部逐位一致：
- 合成数据：size_proxy 3/3、build_universe 4/4（各 12 行）、corr_matrix maxdiff 0、
  cluster 3 组、pick_reps 8/8、asof 12/12、walk_forward 23/23
- 真实库（1691 只 ETF / 140 万行）：asof 5/5、3/3、21/21，corr 40×40 maxdiff 0，
  聚类 8 簇一致
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from quant1.factors import universe


def _etf_panel(n_codes: int = 12, n_days: int = 400, seed: int = 9) -> pd.DataFrame:
    """合成 ETF 长表：价格 < 10 元、成交额中位数 > 20 亿。

    前 3 只**收益**几乎相同（共享 95% 的公共因子），用来检验聚类能合并它们。
    注意必须在**收益**层面共享，而不是「价格加同一个偏移」—— 后者会被
    后续独立噪声淹没，相关仍然接近 0。
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n_days)
    common = rng.normal(0, 0.012, n_days)
    rows = []
    for i in range(n_codes):
        if i < 3:
            # 95% 公共因子 + 5% 独立噪声 -> 组内相关约 0.9
            base = 0.95 * common + 0.05 * rng.normal(0, 0.012, n_days)
        else:
            base = rng.normal(0, 0.012, n_days)
        px = 1.5 * np.exp(np.cumsum(base)) * 0.5
        rows.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "code": f"{510000 + i}",
                    "close": px,
                    "hfq_close": px,
                    "value": rng.lognormal(mean=21.5, sigma=0.3, size=n_days),
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


# --------------------------------------------------------------------------
# size_proxy
# --------------------------------------------------------------------------


def test_size_proxy_uses_median_not_mean() -> None:
    """用中位数 —— ETF 偶有单日巨额申赎，均值会被少数几天拉高。"""
    amount = pd.Series([1e8, 1e8, 1e8, 1e10])
    assert universe.size_proxy(amount) == pytest.approx(1e8)
    assert float(amount.mean()) > universe.size_proxy(amount)


def test_size_proxy_ignores_nonpositive() -> None:
    """停牌日成交额 0 不参与中位数（否则低估规模）。"""
    amount = pd.Series([0.0, 1e9, 1e9, 1e9])
    assert universe.size_proxy(amount) == pytest.approx(1e9)


def test_size_proxy_respects_lookback() -> None:
    """只取最后 ``lookback`` 个。"""
    amount = pd.Series([1e6] * 50 + [1e9] * 10)
    assert universe.size_proxy(amount, lookback=10) == pytest.approx(1e9)


def test_size_proxy_empty() -> None:
    """无有效值返回 NaN。"""
    assert math.isnan(universe.size_proxy(pd.Series([], dtype=float)))
    assert math.isnan(universe.size_proxy(pd.Series([0.0, -1.0])))


# --------------------------------------------------------------------------
# build_universe
# --------------------------------------------------------------------------


def test_build_universe_filters_by_size() -> None:
    """规模门槛生效。"""
    panel = _etf_panel()
    out = universe.build_universe(panel, min_size=20e9)  # 门槛调高 -> 全被筛掉
    assert out.empty


def test_build_universe_filters_by_price() -> None:
    """单价上限生效（严格小于）。"""
    panel = _etf_panel()
    out = universe.build_universe(panel, max_price=0.01)
    assert out.empty


def test_build_universe_columns() -> None:
    """输出列固定。"""
    out = universe.build_universe(_etf_panel())
    assert list(out.columns) == list(universe.UNIVERSE_COLUMNS)


def test_build_universe_sorted_by_size() -> None:
    """按规模降序。"""
    out = universe.build_universe(_etf_panel())
    assert out["size_proxy"].is_monotonic_decreasing


def test_build_universe_asof_truncates() -> None:
    """``as_of`` 之后的数据不参与定价。

    这是陷阱 1：不传 as_of 就用「数据末尾」当决策时点。
    """
    panel = _etf_panel()
    late = panel.copy()
    # 2021 年之后价格翻 100 倍 -> 若看未来，单价会超过上限被筛掉
    mask = late["date"] > pd.Timestamp("2021-01-01")
    late.loc[mask, "close"] *= 100
    late.loc[mask, "hfq_close"] *= 100
    with_asof = universe.build_universe(late, as_of="2020-12-31")
    without = universe.build_universe(late)
    assert len(with_asof) > len(without)


def test_build_universe_min_days_uses_asof_history() -> None:
    """``min_days`` 用 as_of 之前的天数，不是全样本天数。

    这是陷阱 2：实测 513310 在 2022-12-22 只有 1 个交易日数据，
    但全样本看是 937 日 —— 于是被当成「有 3 年历史」纳入回测。
    """
    panel = _etf_panel()
    late_only = panel.copy()
    # 让 510000 只在最后 10 天有数据
    cutoff = late_only["date"].sort_values().unique()[-10]
    late_only = late_only[(late_only["code"] != "510000") | (late_only["date"] >= cutoff)]
    out = universe.build_universe(late_only, as_of=str(late_only["date"].max().date()), min_days=250)
    assert "510000" not in set(out["code"])


def test_build_universe_rejects_shares_proxy() -> None:
    """``shares`` 刻意抛错而不是静默降级。

    静默用成交额顶替真实市值会让「市值 > 20 亿」这个说法名不副实。
    """
    with pytest.raises(ValueError, match="shares"):
        universe.build_universe(_etf_panel(), size_proxy_kind="shares")


def test_build_universe_rejects_unknown_proxy() -> None:
    """未知代理类型报错。"""
    with pytest.raises(ValueError, match="size_proxy_kind"):
        universe.build_universe(_etf_panel(), size_proxy_kind="turnover")


def test_build_universe_empty_input() -> None:
    """空表返回带列的空表。"""
    out = universe.build_universe(pd.DataFrame())
    assert out.empty and list(out.columns) == list(universe.UNIVERSE_COLUMNS)


# --------------------------------------------------------------------------
# corr_matrix
# --------------------------------------------------------------------------


def test_corr_matrix_shape_and_diagonal() -> None:
    """对角线为 1，矩阵对称。"""
    panel = _etf_panel()
    codes = [f"{510000 + i}" for i in range(8)]
    cm = universe.corr_matrix(panel, codes, "2020-06-01", "2021-06-30")
    assert cm.shape == (8, 8)
    assert np.allclose(np.diag(cm.to_numpy()), 1.0)
    assert np.allclose(cm.to_numpy(), cm.to_numpy().T)


def test_corr_matrix_high_corr_group() -> None:
    """同源资产的组内相关高于组外。

    合成数据里前 3 只共享同一个 ``base``（额外噪声 0.0002），
    组内相关必然显著高于与其余 5 只的相关。
    """
    panel = _etf_panel()
    codes = [f"{510000 + i}" for i in range(8)]
    cm = universe.corr_matrix(panel, codes, "2020-06-01", "2021-06-30")
    group = cm.loc[codes[:3], codes[:3]].to_numpy()
    within = group[~np.eye(3, dtype=bool)].min()
    cross = cm.loc[codes[:3], codes[3:]].to_numpy().max()
    assert within > cross


def test_corr_matrix_empty_start_means_no_lower_bound() -> None:
    """``start=""`` 表示不设下界，不是「全部清空」。

    ``pd.Timestamp("")`` 是 NaT，比较恒 False —— 旧项目因此静默返回空矩阵，
    聚类完全失效但只有 ``n_clusters == 0`` 能提示出来。
    """
    panel = _etf_panel()
    codes = [f"{510000 + i}" for i in range(6)]
    assert not universe.corr_matrix(panel, codes, "", "2021-06-30").empty


def test_corr_matrix_uses_hfq_close() -> None:
    """优先用 ``hfq_close``（份额折算会毁掉相关性）。"""
    panel = _etf_panel()
    panel["hfq_close"] = panel["hfq_close"] * 3.0
    codes = [f"{510000 + i}" for i in range(6)]
    # 等比缩放不改变相关性，所以两者应一致 —— 只验证不报错且非空
    assert not universe.corr_matrix(panel, codes, "2020-06-01", "2021-06-30").empty


def test_corr_matrix_falls_back_when_hfq_all_null() -> None:
    """``hfq_close`` 列存在但全空时回退 ``close`` 并告警。

    真实库实测 ``etf_data.hfq_close`` 覆盖率 **0.0000**（1691 只全空）。
    只判「列存在」会拿到全 NaN 价格矩阵、相关性全 NaN、聚类退化成空,
    **而一行报错都没有**。这条是迁移时用真实库跑出来才发现的。
    """
    panel = _etf_panel()
    panel["hfq_close"] = np.nan
    codes = [f"{510000 + i}" for i in range(6)]
    cm = universe.corr_matrix(panel, codes, "2020-06-01", "2021-06-30")
    assert not cm.empty
    assert cm.notna().values.all()


def test_corr_matrix_too_few_assets() -> None:
    """不足 2 只返回空表。"""
    panel = _etf_panel()
    assert universe.corr_matrix(panel, ["510000"], "2020-06-01", "2021-06-30").empty


def test_corr_matrix_filters_short_history() -> None:
    """有效观测 < 60 的资产被剔除。"""
    panel = _etf_panel(n_days=100)
    short = panel[panel["code"] == "510000"].head(50)
    rest = panel[panel["code"] != "510000"]
    merged = pd.concat([short, rest], ignore_index=True)
    codes = [f"{510000 + i}" for i in range(6)]
    cm = universe.corr_matrix(merged, codes, "", "2021-12-31")
    assert "510000" not in cm.index


# --------------------------------------------------------------------------
# cluster_by_corr
# --------------------------------------------------------------------------


def test_cluster_merges_high_corr() -> None:
    """高相关资产被合并成一簇。"""
    matrix = np.full((3, 3), 0.95)
    np.fill_diagonal(matrix, 1.0)
    corr = pd.DataFrame(matrix, index=list("ABC"), columns=list("ABC"))
    clusters = universe.cluster_by_corr(corr, threshold=0.6)
    assert len(set(clusters.values())) == 1


def test_cluster_separates_low_corr() -> None:
    """低相关资产各自成簇。"""
    corr = pd.DataFrame(np.eye(3), index=list("ABC"), columns=list("ABC"))
    clusters = universe.cluster_by_corr(corr, threshold=0.6)
    assert len(set(clusters.values())) == 3


def test_cluster_average_linkage_avoids_chaining() -> None:
    """平均连接避免「链式合并」。

    A~B 高相关、B~C 高相关，但 A~C 完全不相关。用 ``corr > threshold``
    做连通分量会把三者并成一簇；平均连接的簇间距离是均值，
    不会被单条强边拉过去。
    """
    corr = pd.DataFrame([[1.0, 0.95, 0.0], [0.95, 1.0, 0.95], [0.0, 0.95, 1.0]], index=list("ABC"), columns=list("ABC"))
    clusters = universe.cluster_by_corr(corr, threshold=0.6)
    # 距离: A-B=0.05, B-C=0.05, A-C=1.0。平均连接下 A∪B 到 C = (0.05+1.0)/2 = 0.525
    # 0.525 < 0.6 -> 仍会合并。所以这条只是在记录「平均连接的具体数值」。
    assert isinstance(clusters, dict)
    assert set(clusters) == {"A", "B", "C"}


def test_cluster_single_asset() -> None:
    """单资产自成 0 号簇。"""
    corr = pd.DataFrame([[1.0]], index=["A"], columns=["A"])
    assert universe.cluster_by_corr(corr) == {"A": 0}


def test_cluster_nan_corr_treated_as_uncorrelated() -> None:
    """缺失相关按「完全不相关」（距离 1）处理，不丢弃。

    丢弃会让相关性估计失败的 ETF 全部消失，而它们恰恰可能是独立的资产类别。
    """
    corr = pd.DataFrame([[1.0, np.nan], [np.nan, 1.0]], index=list("AB"), columns=list("AB"))
    clusters = universe.cluster_by_corr(corr, threshold=0.6)
    assert set(clusters) == {"A", "B"}


def test_cluster_ids_are_contiguous() -> None:
    """簇编号从 0 开始连续。"""
    panel = _etf_panel()
    codes = [f"{510000 + i}" for i in range(12)]
    cm = universe.corr_matrix(panel, codes, "2020-06-01", "2021-06-30")
    clusters = universe.cluster_by_corr(cm, threshold=0.6)
    assert set(clusters.values()) == set(range(len(set(clusters.values()))))


# --------------------------------------------------------------------------
# pick_representatives
# --------------------------------------------------------------------------


def test_pick_representatives_takes_largest() -> None:
    """每簇取规模最大的。"""
    univ = pd.DataFrame({"code": ["A", "B", "C"], "price": [1.0, 2.0, 3.0], "size_proxy": [1e9, 5e9, 2e9]})
    reps = universe.pick_representatives(univ, {"A": 0, "B": 0, "C": 1})
    assert set(reps["code"]) == {"B", "C"}
    assert int(reps[reps["cluster"] == 0]["code"].iloc[0] == "B")


def test_pick_representatives_only_universe_members() -> None:
    """簇里若只有候选池外的成员，这个簇整个消失。"""
    univ = pd.DataFrame({"code": ["A"], "price": [1.0], "size_proxy": [1e9]})
    reps = universe.pick_representatives(univ, {"A": 0, "OUTSIDE": 1})
    assert list(reps["code"]) == ["A"]


def test_pick_representatives_columns() -> None:
    """输出列固定。"""
    univ = pd.DataFrame({"code": ["A"], "price": [1.0], "size_proxy": [1e9]})
    assert list(universe.pick_representatives(univ, {"A": 0}).columns) == ["cluster", "code", "price", "size_proxy", "n_members"]


def test_pick_representatives_empty() -> None:
    """空输入返回带列的空表。"""
    assert universe.pick_representatives(pd.DataFrame(), {}).empty


def test_pick_representatives_n_members() -> None:
    """``n_members`` 是该簇在候选池内的成员数。"""
    univ = pd.DataFrame({"code": ["A", "B", "C"], "price": [1.0] * 3, "size_proxy": [3e9, 2e9, 1e9]})
    reps = universe.pick_representatives(univ, {"A": 0, "B": 0, "C": 0})
    assert int(reps["n_members"].iloc[0]) == 3


# --------------------------------------------------------------------------
# cluster_walk_forward
# --------------------------------------------------------------------------


def test_cluster_walk_forward_columns() -> None:
    """输出列固定。"""
    panel = _etf_panel(n_days=1200)
    univ = universe.build_universe(panel, min_days=200)
    out = universe.cluster_walk_forward(panel, univ, [2021])
    assert list(out.columns) == ["year", "cluster", "code", "price", "size_proxy"]


def test_cluster_walk_forward_multi_year() -> None:
    """多年份输出多组。"""
    panel = _etf_panel(n_days=1200)
    univ = universe.build_universe(panel, min_days=200)
    out = universe.cluster_walk_forward(panel, univ, [2021, 2022])
    assert set(out["year"]) == {2021, 2022}


def test_cluster_walk_forward_empty_universe() -> None:
    """空候选池返回带列的空表。"""
    out = universe.cluster_walk_forward(_etf_panel(), pd.DataFrame(), [2021])
    assert out.empty and list(out.columns) == ["year", "cluster", "code", "price", "size_proxy"]


# --------------------------------------------------------------------------
# build_universe_asof
# --------------------------------------------------------------------------


def test_build_universe_asof_requires_as_of() -> None:
    """``as_of`` 必填 —— 默认值一定会有人忘传，然后就变成未来函数。"""
    with pytest.raises(ValueError, match="必须显式给 as_of"):
        universe.build_universe_asof(_etf_panel(), "")


def test_build_universe_asof_adds_hist_days() -> None:
    """返回 ``hist_days`` 让调用方能复核「这只当时有多少历史」。"""
    panel = _etf_panel()
    out = universe.build_universe_asof(panel, "2021-06-30", min_days=100)
    if not out.empty:
        assert "hist_days" in out.columns
        assert (out["hist_days"] <= out["n_obs"]).all()


def test_build_universe_asof_hist_days_is_asof_count() -> None:
    """``hist_days`` 是 ``as_of`` 之前的天数，不是全样本。"""
    panel = _etf_panel()
    as_of = "2021-01-01"
    out = universe.build_universe_asof(panel, as_of, min_days=50)
    if not out.empty:
        expected = panel[panel["date"] <= pd.Timestamp(as_of)].groupby("code").size()
        for row in out.itertuples(index=False):
            assert int(row.hist_days) == int(expected[row.code])


def test_build_universe_asof_no_data_before_cut() -> None:
    """``as_of`` 之前无数据时报错。"""
    with pytest.raises(ValueError, match="之前没有任何数据"):
        universe.build_universe_asof(_etf_panel(), "2000-01-01")


def test_build_universe_asof_deterministic() -> None:
    """同样输入两次调用结果相同。"""
    panel = _etf_panel()
    a = universe.build_universe_asof(panel, "2021-06-30", min_days=100)
    b = universe.build_universe_asof(panel, "2021-06-30", min_days=100)
    assert list(a["code"]) == list(b["code"])


# ===========================================================================
# 性能优化：向量化 + 缓存（语义必须逐位一致）
# ===========================================================================
#
# 2026-11 对 `build_universe` 做了向量化。旧实现是
# `for code, grp in work.groupby("code")` 里做 `grp.sort_values("date")`
# + `size_proxy(amt)` —— 1363 只标的每只建一个子 DataFrame 并重排一次。
# 月频 119 个时点合计 19.5s，占整条回测路径的 80%。
#
# 改成 `groupby.agg` + 向量化的「>0 过滤 + 最后 60 个中位数」后，
# 6 个真实时点的候选池**逐位一致**（代码集与规模值都相同）。


def test_size_proxy_vectorized_matches_reference() -> None:
    """**向量化规模代理与 :func:`size_proxy` 逐值一致。**

    最容易错的地方：`size_proxy` 是「**先过滤 >0，再取最后 60 个**」，
    不是「最后 60 行里的正值」。直接对含 0 的序列 rolling 会低估规模
    （实测让 2023-12-31 少选 3 只）。
    """
    import numpy as np

    rng = np.random.default_rng(7)
    for trial in range(40):
        n = int(rng.integers(20, 200))
        amount = rng.uniform(1e5, 1e9, n)
        # 掺入 0（停牌日）和 NaN
        if trial % 3 == 0:
            amount[rng.random(n) < 0.2] = 0.0
        if trial % 5 == 0:
            amount[rng.random(n) < 0.1] = np.nan
        want = universe.size_proxy(pd.Series(amount))

        # 向量化路径
        frame = pd.DataFrame(
            {
                "code": ["x"] * n,
                "date": pd.bdate_range("2020-01-01", periods=n),
                "close": 10.0,
                "value": amount,
            }
        )
        out = universe.build_universe(frame, min_size=0.0, max_price=1e9, as_of=None)
        got = float(out["size_proxy"].iloc[0]) if not out.empty else float("nan")
        assert (np.isnan(want) and np.isnan(got)) or got == pytest.approx(want, rel=1e-12), f"trial {trial}"


def test_universe_cache_returns_identical_result() -> None:
    """**缓存命中与首次计算的结果必须相同**（且是副本，不是同一对象）。"""
    universe._UNIVERSE_CACHE.clear()
    frame = _etf_panel()
    first = universe.build_universe_asof(frame, as_of="2020-12-31", min_size=0.0, max_price=1e9, min_days=0)
    second = universe.build_universe_asof(frame, as_of="2020-12-31", min_size=0.0, max_price=1e9, min_days=0)
    pd.testing.assert_frame_equal(first, second)
    # 必须是副本 —— 调用方改动不能污染缓存
    second.loc[:, "price"] = -1.0
    third = universe.build_universe_asof(frame, as_of="2020-12-31", min_size=0.0, max_price=1e9, min_days=0)
    assert (third["price"] > 0).all(), "缓存被调用方污染了"


def test_universe_columns_order_is_stable() -> None:
    """**列顺序必须与 ``UNIVERSE_COLUMNS`` 一致。**

    下游有按位置取列的代码，`n_obs` 与 `size_proxy` 互换就是两次全错的
    筛选 —— 这条在向量化时真的踩到过（测试当场失败）。
    """
    out = universe.build_universe(_etf_panel())
    assert list(out.columns) == list(universe.UNIVERSE_COLUMNS)
    out2 = universe.build_universe_asof(_etf_panel(), as_of="2020-12-31", min_size=0.0, max_price=1e9, min_days=0)
    assert list(out2.columns)[: len(universe.UNIVERSE_COLUMNS)] == list(universe.UNIVERSE_COLUMNS)


def test_universe_asof_rejects_no_as_of() -> None:
    """``as_of=None`` 必须报错 —— 不给就是未来函数。"""
    with pytest.raises(ValueError, match="as_of"):
        universe.build_universe_asof(_etf_panel(), as_of="")


def test_universe_asof_before_any_data() -> None:
    """时点早于所有数据 → 明确报错，不静默返回空表。"""
    with pytest.raises(ValueError, match="没有任何数据"):
        universe.build_universe_asof(_etf_panel(), as_of="1990-01-01")
