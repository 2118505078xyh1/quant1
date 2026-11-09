"""基本面截面打分 + 全市场编排层。

迁移期的旧新对照在临时脚本里跑：

**stock_score（3 seed × 3 方法 + 3 边界，全部一致）**
- `FACTOR_WEIGHTS` / `FACTOR_BOUNDS` 表完全相同
- `score_stock_rank` / `score_stock_mean_std` 行数、顺序、score 全一致
- `consensus_picks` 每 seed 都选出同样 7 只
- 全越界 / 单只 / 全 NaN 三种边界都返回 0 行

**full_market（数值全部一致，只有标点差异）**
- `resolve_train_end` 6 组（含 3 组 ValueError）一致
- `split_sample_metrics` 数值全一致；`verdict` 文案仅全角/半角括号差异
- `summarize_groups` 有/无换手两种调用全一致
- `summary_frame` 列与形状一致
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from quant1.factors import full_market as fm
from quant1.factors import stock_score

# --------------------------------------------------------------------------
# 截面打分
# --------------------------------------------------------------------------


def _panel(n: int = 200, seed: int = 11) -> pd.DataFrame:
    r = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "code": [f"{i:06d}" for i in range(n)],
            "PE": r.lognormal(3, 0.5, n),
            "PB": r.lognormal(0.5, 0.5, n),
            "ROE_TTM": r.normal(0.12, 0.08, n),
            "GPM": r.normal(0.32, 0.12, n),
            "DAR": r.beta(2, 3, n),
            "NP_YoY": r.normal(0.12, 0.4, n),
            "OCFPS_TTM": r.normal(0.8, 1.0, n),
            "EPS_TTM": r.normal(0.5, 0.6, n),
            "CFP": r.normal(1.2, 0.8, n),
        }
    )


def test_weights_sum_to_one() -> None:
    """权重之和必须为 1.0。

    原实现合计只有 0.9，分位法下 score 上限因此是 0.9 而非 1.0，
    让「满分」失去意义。
    """
    assert sum(w for w, _ in stock_score.FACTOR_WEIGHTS.values()) == pytest.approx(1.0)


def test_check_weights_runs_at_import() -> None:
    """导入时校验一次 —— 权重打错要在导入时炸掉，不能等跑完才发现分数偏小。"""
    stock_score.check_weights()


def test_directions_pe_pb_dar_reverse() -> None:
    """PE/PB/DAR 是反向因子（越小越好）。

    历史上有两份拷贝把它们写反了。
    """
    for col in ("PE", "PB", "DAR"):
        assert stock_score.FACTOR_WEIGHTS[col][1] == -1
    for col in ("ROE_TTM", "NP_YoY", "CFP", "GPM"):
        assert stock_score.FACTOR_WEIGHTS[col][1] == +1


def test_filter_only_columns_not_scored() -> None:
    """``OCFPS_TTM``/``EPS_TTM`` 只用于过滤，不参与加权。

    它们是「基本面合格」的门槛，不是「更好」的排序依据 —— 把门槛也当因子
    会让「刚好达标」与「远超门槛」之间产生虚假的评分差异。
    """
    assert "OCFPS_TTM" not in stock_score.FACTOR_WEIGHTS
    assert "EPS_TTM" not in stock_score.FACTOR_WEIGHTS
    assert "OCFPS_TTM" in stock_score.FACTOR_BOUNDS
    assert "EPS_TTM" in stock_score.FACTOR_BOUNDS


def test_rank_score_sorted_descending() -> None:
    """输出按 score 降序。"""
    out = stock_score.score_stock_rank(_panel())
    assert out["score"].is_monotonic_decreasing


def test_rank_score_range() -> None:
    """分位法下 score 落在 [0, 1]。"""
    out = stock_score.score_stock_rank(_panel())
    assert out["score"].min() >= 0.0
    assert out["score"].max() <= 1.0 + 1e-6


def test_hard_filter_applied() -> None:
    """越界值被剔除。

    全表 PE 置 -1（亏损）后应一行不剩 —— PE 下限是 0。
    """
    assert stock_score.score_stock_rank(_panel().assign(PE=-1.0)).empty


def test_filter_drops_partial_nan() -> None:
    """任一基本面列缺失就不参与打分。

    用 ``subset=SCORED_FACTORS`` 会让 PE 缺失的股票靠「只算剩下的因子」
    混进榜单。
    """
    panel = _panel()
    panel.loc[panel.index[:50], "EPS_TTM"] = np.nan
    assert len(stock_score.score_stock_rank(panel)) < len(stock_score.score_stock_rank(_panel()))


def test_zscore_can_be_negative() -> None:
    """Z-score 归一化的分数可以为负（与分位法不同）。"""
    out = stock_score.score_stock_mean_std(_panel())
    assert out["score"].min() < 0


def test_zscore_zero_std_no_inf() -> None:
    """零标准差（全截面同值）退化为全 0，不产生 inf。

    inf 会一路传到加权求和，让整个截面的 score 变成 inf —— 而表面上
    只是「这一列恰好都相等」。
    """
    s = pd.Series([0.5] * 10)
    z = stock_score.zscore(s, +1)
    assert np.isfinite(z).all()
    assert (z == 0).all()


def test_rank_score_reverse_factor() -> None:
    """反向因子翻正：PE 越小分位越高。

    ``rank(pct=True)`` 给的是 ``1/n .. n/n``（不是 ``0 .. 1``），所以 n=3 时
    正向是 ``[1/3, 2/3, 1]``、反向是 ``[2/3, 1/3, 0]``。最小值是 0 而最大
    值不到 1，这对排序无影响，但断言必须按实际口径写。
    """
    s = pd.Series([10.0, 20.0, 30.0])
    assert stock_score.rank_score(s, -1).tolist() == pytest.approx([2 / 3, 1 / 3, 0.0])
    assert stock_score.rank_score(s, +1).tolist() == pytest.approx([1 / 3, 2 / 3, 1.0])


def test_missing_column_raises_with_name() -> None:
    """缺列时列出缺哪一列。

    直接让 pandas 抛 ``KeyError: 'PE'`` 看不出是「列名拼错」还是
    「宽表还没回填该列」。
    """
    with pytest.raises(KeyError, match="PE"):
        stock_score.score_stock_rank(_panel().drop(columns=["PE"]))


def test_consensus_picks_quantile_validation() -> None:
    """``quantile`` 必须落在 (0, 1)。"""
    with pytest.raises(ValueError, match="quantile"):
        stock_score.consensus_picks(_panel(), quantile=1.0)
    with pytest.raises(ValueError, match="quantile"):
        stock_score.consensus_picks(_panel(), quantile=0.0)


def test_consensus_picks_subset_of_each() -> None:
    """共识票是两种方法头部的交集，因此不会多于任一方法。"""
    panel = _panel()
    picks = set(stock_score.consensus_picks(panel, quantile=0.8))
    rank_top = set(stock_score.score_stock_rank(panel)["code"].head(len(panel) // 5))
    z_top = set(stock_score.score_stock_mean_std(panel)["code"].head(len(panel) // 5))
    assert picks <= rank_top
    assert picks <= z_top


def test_consensus_picks_sorted() -> None:
    """结果升序去重。"""
    picks = stock_score.consensus_picks(_panel(), quantile=0.8)
    assert picks == sorted(set(picks))


def test_consensus_picks_empty_panel() -> None:
    """全被过滤掉时返回空列表。"""
    assert stock_score.consensus_picks(_panel().assign(ROE_TTM=0.0)) == []


def test_single_stock_panel() -> None:
    """只有一只股票时（分位退化）不崩。"""
    out = stock_score.score_stock_rank(_panel(1))
    # 单只股票时 ROE 等仍可能越界，返回 0 或 1 行都正常，但不能抛
    assert isinstance(out, pd.DataFrame)


# --------------------------------------------------------------------------
# resolve_train_end
# --------------------------------------------------------------------------


def test_resolve_auto_prefers_recent_oos() -> None:
    """自动走前优先「从末尾留 1 年」。"""
    assert fm.resolve_train_end("2015-01-01", "2026-12-31", None) == "2025-12-31"


def test_resolve_full_returns_none() -> None:
    """``"full"`` 表示全样本。"""
    assert fm.resolve_train_end("2015-01-01", "2026-12-31", "full") is None


def test_resolve_full_case_insensitive() -> None:
    """``"FULL"`` 也认。"""
    assert fm.resolve_train_end("2015-01-01", "2026-12-31", "FULL") is None


def test_resolve_explicit_date_passthrough() -> None:
    """显式日期原样返回，**不做区间校验**。

    用户显式指定的切分点应该被尊重，即使它落在区间外 —— 那样会得到空训练期
    并报错，比静默改切分点更容易发现。
    """
    assert fm.resolve_train_end("2015-01-01", "2026-12-31", "1990-01-01") == "1990-01-01"


def test_resolve_too_short_raises() -> None:
    """区间不足时抛错，**不静默退回全样本**。

    静默退回会把有前视偏差的结果伪装成正常结果。
    """
    with pytest.raises(ValueError, match="不足以做样本外检验"):
        fm.resolve_train_end("2020-01-01", "2022-12-31", None)


def test_resolve_error_mentions_full_option() -> None:
    """错误信息告诉用户怎么显式跑全样本。"""
    with pytest.raises(ValueError, match="train_end='full'"):
        fm.resolve_train_end("2020-01-01", "2021-01-01", None)


def test_resolve_min_years_constants() -> None:
    """训练 3 年 / 样本外 1 年是硬编码的判断依据。"""
    assert fm.MIN_TRAIN_YEARS == 3.0
    assert fm.MIN_OOS_YEARS == 1.0


def test_request_resolved_train_end() -> None:
    """``FullMarketRequest.resolved_train_end`` 转调。"""
    req = fm.FullMarketRequest(start_date="2015-01-01", end_date="2026-12-31")
    assert req.resolved_train_end() == "2025-12-31"


# --------------------------------------------------------------------------
# split_sample_metrics
# --------------------------------------------------------------------------


def _nav(seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2015-01-01", "2026-06-30")
    return pd.DataFrame({f"group_{i}": np.cumprod(1 + rng.normal(0.0003, 0.012, len(idx))) for i in range(1, 6)}, index=idx)


def test_split_uses_highest_group_by_number() -> None:
    """默认取序号最大的分组，**不是最后插入的列**。

    列顺序取决于 DataFrame 构造方式，不保证按组号排列。
    """
    nav = _nav()[["group_3", "group_1", "group_5", "group_2"]]
    assert fm.split_sample_metrics(nav, "2022-12-31")["column"] == "group_5"


def test_split_respects_explicit_column() -> None:
    """显式指定列时用它。"""
    result = fm.split_sample_metrics(_nav(), "2022-12-31", column="group_2")
    assert result["column"] == "group_2"


def test_split_segments_rebased() -> None:
    """两段各自归一化 —— 否则样本外段会被样本内的涨幅抬起来。"""
    idx = pd.bdate_range("2015-01-01", periods=1000)
    # 前 500 天翻倍，后 500 天横盘
    values = np.concatenate([np.linspace(1.0, 2.0, 500), np.full(500, 2.0)])
    nav = pd.DataFrame({"group_1": values}, index=idx)
    result = fm.split_sample_metrics(nav, str(idx[499].date()))
    assert result["is_cagr"] > 0.1
    assert result["oos_cagr"] == pytest.approx(0.0, abs=1e-9)


def test_split_sign_flip_not_consistent() -> None:
    """两段反号 -> 不一致。"""
    idx = pd.bdate_range("2015-01-01", periods=1000)
    values = np.concatenate([np.linspace(1.0, 2.0, 500), np.linspace(2.0, 1.5, 500)])
    nav = pd.DataFrame({"group_1": values}, index=idx)
    result = fm.split_sample_metrics(nav, str(idx[499].date()))
    assert result["consistent"] is False
    assert "反号" in result["verdict"]


def test_split_half_decay_is_consistent() -> None:
    """样本外不低于样本内一半 -> 一致。

    只要求「不低一半」而不是「不低于」—— 两段市场环境本就不同，
    完全要求不低于会把「样本外微降」误判成失效。
    """
    idx = pd.bdate_range("2015-01-01", periods=1000)
    # 前段涨 80%，后段再涨 50% -> 后段年化明显高于前段的一半
    values = np.concatenate([np.linspace(1.0, 1.8, 500), np.linspace(1.8, 3.2, 500)])
    nav = pd.DataFrame({"group_1": values}, index=idx)
    result = fm.split_sample_metrics(nav, str(idx[499].date()))
    assert result["oos_cagr"] >= result["is_cagr"] * 0.5
    assert result["consistent"] is True


def test_split_short_segment_inconclusive() -> None:
    """任一段不足 20 天 -> ``consistent=None``（不下结论，不是判失败）。"""
    result = fm.split_sample_metrics(_nav().iloc[:30], "2015-01-05")
    assert result["consistent"] is None
    assert "样本不足" in result["verdict"]


def test_split_empty_returns_defaults() -> None:
    """空表返回默认结构。"""
    result = fm.split_sample_metrics(pd.DataFrame(), "2022-12-31")
    assert result["consistent"] is None
    assert math.isnan(result["is_cagr"])


def test_split_non_datetime_index() -> None:
    """非日期索引时返回「无法检验」而不是抛 TypeError。

    切样本外是附加诊断，不该因为净值表索引不规范就整条回测失败。
    """
    nav = pd.DataFrame({"group_1": [1.0, 1.1, 1.2]})
    result = fm.split_sample_metrics(nav, "2022-12-31")
    assert result["consistent"] is None


def test_split_no_group_columns() -> None:
    """没有 ``group_*`` 列时返回默认。"""
    nav = pd.DataFrame({"a": [1.0, 1.1]}, index=pd.date_range("2020-01-01", periods=2))
    assert fm.split_sample_metrics(nav, "2020-06-01")["column"] == ""


def test_split_nan_dropped() -> None:
    """净值里的 NaN 先剔除。"""
    nav = _nav().copy()
    nav.iloc[100:200, 4] = np.nan
    assert fm.split_sample_metrics(nav, "2022-12-31")["oos_days"] > 0


# --------------------------------------------------------------------------
# summarize_groups
# --------------------------------------------------------------------------


def test_summarize_columns() -> None:
    """无换手时四项指标。"""
    out = fm.summarize_groups(_nav())
    assert set(out["group_1"]) == {"total_return", "max_drawdown", "cagr", "sharpe"}


def test_summarize_with_turnover() -> None:
    """传换手时多一列 ``annualized_turnover``。

    只给 total_return 与 max_drawdown 时，一个年化 8% 但年换手 30 倍的组合
    看起来和年换手 2 倍的组合完全一样。
    """
    nav = _nav()
    turnover = pd.DataFrame({c: 0.01 for c in nav.columns}, index=nav.index)
    out = fm.summarize_groups(nav, turnover=turnover)
    assert "annualized_turnover" in out["group_1"]
    assert out["group_1"]["annualized_turnover"] == pytest.approx(0.01 * 244)


def test_summarize_cagr_is_geometric() -> None:
    """年化用几何口径，不是算术。

    实测 20 期 ±50% 交替时算术给 +5%、几何给 −5.13%。
    """
    n = 245
    values = [1.0]
    for i in range(n - 1):
        values.append(values[-1] * (1.5 if i % 2 == 0 else 0.5))
    nav = pd.DataFrame({"group_1": values}, index=pd.bdate_range("2020-01-01", periods=n))
    out = fm.summarize_groups(nav)
    assert out["group_1"]["cagr"] < 0


def test_summarize_uses_return_count_not_point_count() -> None:
    """年化用日收益个数（n-1），不是净值点数。

    用 size 会把年化算小 1/245（实测 27.49% vs 真实 27.73%），
    而且偏差随样本长度变化，不是常数。
    """
    n = 246
    nav = pd.DataFrame({"group_1": np.linspace(1.0, 2.0, n)}, index=pd.bdate_range("2020-01-01", periods=n))
    out = fm.summarize_groups(nav)
    expected = 2.0 ** (244 / (n - 1)) - 1
    assert out["group_1"]["cagr"] == pytest.approx(expected)


def test_summarize_constant_nav_sharpe_nan() -> None:
    """恒定净值的夏普为 NaN，不是天文数字。

    分母保护走 ``safe_ratio``：手写 ``std > 0`` 会给出 1.28e14。
    """
    nav = pd.DataFrame({"group_1": [1.0] * 100}, index=pd.bdate_range("2020-01-01", periods=100))
    assert math.isnan(fm.summarize_groups(nav)["group_1"]["sharpe"])


def test_summarize_single_point() -> None:
    """单点净值不崩，cagr 为 NaN。"""
    nav = pd.DataFrame({"group_1": [1.0]}, index=pd.date_range("2020-01-01", periods=1))
    out = fm.summarize_groups(nav)
    assert math.isnan(out["group_1"]["cagr"])


def test_summarize_empty() -> None:
    """空表返回空 dict。"""
    assert fm.summarize_groups(pd.DataFrame()) == {}


# --------------------------------------------------------------------------
# summary_frame
# --------------------------------------------------------------------------


def test_summary_frame_columns() -> None:
    """列顺序固定。"""
    nav = _nav()
    turnover = pd.DataFrame({c: 0.01 for c in nav.columns}, index=nav.index)
    result = fm.FullMarketResult(nav=nav, summary=fm.summarize_groups(nav, turnover=turnover), is_metrics=fm.split_sample_metrics(nav, "2022-12-31"))
    frame = fm.summary_frame(result)
    assert list(frame.columns) == list(fm.SUMMARY_COLUMNS)


def test_summary_frame_drops_turnover_column_when_absent() -> None:
    """没算换手时不保留该列 —— 否则给调用方一列全 NaN 的假列。"""
    nav = _nav()
    result = fm.FullMarketResult(nav=nav, summary=fm.summarize_groups(nav))
    assert "annualized_turnover" not in fm.summary_frame(result).columns


def test_summary_frame_consistent_none_not_false() -> None:
    """``consistent`` 缺失时是 ``None`` 而不是 ``False``。

    把「没检验」显示成「不一致」，一次误判足以让人放弃一个本来可用的因子。
    """
    nav = _nav()
    result = fm.FullMarketResult(nav=nav, summary=fm.summarize_groups(nav))
    frame = fm.summary_frame(result)
    assert frame["consistent"].isna().all()


def test_summary_frame_only_selected_group_has_is_metrics() -> None:
    """样本内外指标只对参与检验的那一组有值，其余 NaN。"""
    nav = _nav()
    result = fm.FullMarketResult(nav=nav, summary=fm.summarize_groups(nav), is_metrics=fm.split_sample_metrics(nav, "2022-12-31"))
    frame = fm.summary_frame(result)
    assert frame["is_cagr"].notna().sum() == 1
    assert frame.loc[frame["group"] == "group_5", "is_cagr"].notna().all()


def test_summary_frame_empty_keeps_columns() -> None:
    """空结果返回带完整列名的空表 —— 调用方不必判空就能取列。"""
    frame = fm.summary_frame(fm.FullMarketResult())
    assert frame.empty
    assert list(frame.columns) == [c for c in fm.SUMMARY_COLUMNS if c != "annualized_turnover"]


def test_stages_and_constants() -> None:
    """四个阶段的展示名。"""
    assert fm.stages() == fm.STAGES
    assert len(fm.STAGES) == 4
    assert "加载行情" == fm.STAGES[0]


def test_result_ok_property() -> None:
    """``ok`` 要求错误为空、未取消、nav 非空。"""
    assert fm.FullMarketResult().ok is False
    assert fm.FullMarketResult(nav=_nav()).ok is True
    assert fm.FullMarketResult(nav=_nav(), cancelled=True).ok is False
    assert fm.FullMarketResult(nav=_nav(), error="boom").ok is False
