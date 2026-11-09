"""参数扫描：网格定义 + 短样本假象的暴露。

旧项目 ``param_sweep.py`` 的实质是「参数网格 + 汇总统计」，而网格构建与
汇总已由 ``strategy/multi.py`` 覆盖。本模块只迁它**独有**的两件事：

1. **公平对照**：纳指只有 11.9 年，A 股回测最长 35 年 —— 拿「上市半年」
   和「11.9 年」比年化毫无意义。
2. **年数分档**：显式暴露「短样本年化虚高」这个数学必然。

对照结果（旧新一致的部分）：
- ``SMA_PERIODS`` 7 个 / ``DMA_PAIRS`` 7 组：一致
- ``sma_label`` / ``dma_label`` 格式一致
- ``build_jobs`` 14 个组合，label / params 一致
- 汇总表用同一组 agg 函数
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant1.scripts import sweep as S


def _frame() -> pd.DataFrame:
    """四行结果：覆盖 <1年 / 1-2年 / 3-5年 / >10年 四档。"""
    return pd.DataFrame(
        {
            "code": ["a", "b", "c", "d"],
            "label": ["SMA(20)"] * 4,
            "cagr": [0.30, 0.10, 0.20, 0.05],
            "sharpe": [1.0, 2.0, 3.0, 4.0],
            "max_dd": [-0.1, -0.2, -0.3, -0.4],
            "trades": [5, 10, 15, 20],
            "years": [0.5, 2.0, 5.0, 12.0],
            "beats_ndx": [True, True, False, True],
        }
    )


# --------------------------------------------------------------------------
# 年化公式 —— 短样本假象的数学根源
# --------------------------------------------------------------------------


def test_annualize_short_sample_explodes() -> None:
    """**短样本年化的数学根源。**

    年化 = ``(1+r)^(1/年数) − 1``。年数趋于 0 时结果趋于无穷 ——
    一只上市 0.34 年翻倍的股票年化是 **+668%**，它当然「跑赢纳指」。

    这就是为什么报告必须有「公平对照」：全样本的跑赢率会被这些记录主导。
    """
    assert S.annualize(1.0, 1.0) == pytest.approx(1.0)
    assert S.annualize(1.0, 0.34) == pytest.approx(6.68, abs=0.01)
    assert S.annualize(1.0, 11.9) == pytest.approx(0.06, abs=0.005)
    # 年数越小，年化越大（单调）
    vals = [S.annualize(1.0, y) for y in (0.1, 0.5, 1.0, 5.0, 20.0)]
    assert vals == sorted(vals, reverse=True)


def test_annualize_guards() -> None:
    """非法输入返回 nan / -1 / -inf，不抛异常。"""
    assert np.isnan(S.annualize(0.5, 0.0))
    assert np.isnan(S.annualize(0.5, -1.0))
    assert S.annualize(-1.0, 1.0) == -1.0
    assert S.annualize(-2.0, 1.0) == float("-inf")


# --------------------------------------------------------------------------
# 网格定义
# --------------------------------------------------------------------------


def test_sma_dma_labels() -> None:
    """展示名格式。"""
    assert S.sma_label(20) == "SMA(20)"
    assert S.dma_label(5, 20) == "DMA(5,20)"


def test_build_jobs_counts() -> None:
    """7 个单均线 + 7 个双均线 = 14 个组合。"""
    jobs = S.build_jobs()
    assert len(jobs) == len(S.SMA_PERIODS) + len(S.DMA_PAIRS) == 14
    assert sum(1 for j in jobs if j["kind"] == "sma") == 7
    assert sum(1 for j in jobs if j["kind"] == "dma") == 7


def test_build_jobs_params() -> None:
    """参数名与策略注册表一致（``period`` / ``short_period`` / ``long_period``）。"""
    jobs = S.build_jobs()
    sma = next(j for j in jobs if j["kind"] == "sma")
    dma = next(j for j in jobs if j["kind"] == "dma")
    assert set(sma["params"]) == {"period"}
    assert set(dma["params"]) == {"short_period", "long_period"}


def test_build_jobs_kind_is_ascii() -> None:
    """``kind`` 用 ASCII —— 中文匹配在策略名改文案时会静默失配。"""
    for job in S.build_jobs():
        assert job["kind"].isascii()
        assert job["label"].isascii() or "(" in job["label"]


def test_dma_pairs_are_valid() -> None:
    """双均线的快线周期严格小于慢线。"""
    for short, long in S.DMA_PAIRS:
        assert short < long, f"DMA({short},{long}) 快线不小于慢线"


def test_pick_strategy_name_rejects_unknown() -> None:
    """未知 ``kind`` 报错并列出可用策略，而不是静默跑错策略。

    旧实现「非 ``sma`` 即双均线」—— 拼错 ``kind`` 会被当成双均线静默跑。
    """
    with pytest.raises(KeyError, match="未知 kind"):
        S.pick_strategy_name("macd_cross")
    with pytest.raises(KeyError, match="未知 kind"):
        S.pick_strategy_name("SMA")  # 大小写敏感


# --------------------------------------------------------------------------
# 公平对照
# --------------------------------------------------------------------------


def test_fair_subset_filters_short_samples() -> None:
    """只保留回测年数 >= 纳指年数 − 2 的记录。

    纳指 11.9 年 → 门槛 10.0 年 → 只有 ``years=12`` 那行通过。
    """
    got = S.fair_subset(_frame())
    assert list(got["code"]) == ["d"]


def test_fair_subset_tolerance() -> None:
    """容差可调。"""
    # 容差 11 → 门槛 0.9 年 → 丢掉 0.5 年那行
    assert len(S.fair_subset(_frame(), tolerance=11.0)) == 3
    # 容差 20 → 门槛为负 → 全通过
    assert len(S.fair_subset(_frame(), tolerance=20.0)) == 4


def test_fair_subset_no_years_column() -> None:
    """缺 ``years`` 列时返回空表，不报错。"""
    assert S.fair_subset(pd.DataFrame({"code": ["a"], "cagr": [0.1]})).empty


def test_fair_subset_empty() -> None:
    """空输入返回空表。"""
    assert S.fair_subset(pd.DataFrame()).empty


# --------------------------------------------------------------------------
# 汇总
# --------------------------------------------------------------------------


def test_summarize_by_label_columns() -> None:
    """汇总列固定（``SUMMARY_AGGREGATES`` 的顺序）。"""
    got = S.summarize_by_label(_frame())
    assert list(got.columns) == ["label", *S.SUMMARY_AGGREGATES]


def test_summarize_by_label_uses_median_for_sort() -> None:
    """主排序用**中位数** —— 年化右尾极长，均值会被极端值主导。"""
    frame = pd.DataFrame(
        {
            "code": ["a", "b", "c", "d", "e", "f"],
            "label": ["x", "x", "x", "y", "y", "y"],
            # x: 中位 0.02 / 均值 33.3；y: 中位 0.11 / 均值 0.11
            "cagr": [0.01, 0.02, 100.0, 0.10, 0.11, 0.12],
            "sharpe": [1.0] * 6,
            "max_dd": [-0.1] * 6,
            "trades": [1] * 6,
            "years": [12.0] * 6,
        }
    )
    got = S.summarize_by_label(frame)
    assert list(got["label"]) == ["y", "x"]  # 中位 0.11 > 0.02
    # 反证：按均值排会得到相反顺序 —— 这正是不能按均值排的原因
    assert float(got.loc[got["label"] == "x", "年化均值"].iloc[0]) > float(got.loc[got["label"] == "y", "年化均值"].iloc[0])


def test_summarize_with_ndx() -> None:
    """给了纳指时加跑赢比例列。"""
    got = S.summarize_by_label(_frame(), ndx=0.15)
    assert "跑赢纳指只数" in got.columns
    assert "跑赢纳指比例" in got.columns
    assert float(got["纳指年化"].iloc[0]) == 0.15
    assert int(got["跑赢纳指只数"].iloc[0]) == 3


def test_summarize_empty() -> None:
    """空表返回带列的框架。"""
    got = S.summarize_by_label(pd.DataFrame())
    assert got.empty
    assert "label" in got.columns


# --------------------------------------------------------------------------
# 年数分档
# --------------------------------------------------------------------------


def test_bucket_by_years() -> None:
    """六档分桶（``<1年`` / ``1-2年`` / … / ``>10年``）。"""
    got = S.bucket_by_years(_frame())
    assert list(got.columns) == ["年数档", "条数", "跑赢率", "年化中位数"]
    assert set(got["年数档"]) <= set(S.YEAR_BUCKET_LABELS)


def test_bucket_exposes_short_sample_illusion() -> None:
    """**``<1年`` 档的跑赢率总是异常高** —— 这条测试记录这个现象。

    不是策略厉害，是 ``annualize`` 在年数趋于 0 时趋于无穷。
    """
    got = S.bucket_by_years(_frame())
    short = got[got["年数档"] == "<1年"]
    assert not short.empty
    assert float(short["跑赢率"].iloc[0]) == 1.0


def test_bucket_drops_invalid_years() -> None:
    """``years`` 为 NaN 或负数的行被丢掉。"""
    frame = _frame()
    frame.loc[0, "years"] = np.nan
    got = S.bucket_by_years(frame)
    assert int(got["条数"].sum()) == 3


def test_bucket_missing_years_column() -> None:
    """缺 ``years`` 列时返回空表。"""
    assert S.bucket_by_years(pd.DataFrame({"code": ["a"]})).empty


# --------------------------------------------------------------------------
# 报告
# --------------------------------------------------------------------------


def test_render_console_without_ndx() -> None:
    """取不到纳指时**显式说明**，不用 0 代替。"""
    text = S.render_console(pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), None, 10, 14)
    assert "未取到纳指基准" in text


def test_render_console_mentions_fair_and_buckets() -> None:
    """报告必须含公平对照与年数分档两段。"""
    frame = _frame()
    summary = S.summarize_by_label(frame, 0.15)
    fair = S.fair_subset(frame)
    text = S.render_console(summary, fair, S.summarize_by_label(fair, 0.15), S.bucket_by_years(frame), 0.15, 4, 14)
    assert "公平对照" in text
    assert "按回测年数分组" in text
    assert "短样本假象" in text


def test_render_console_no_emoji() -> None:
    """不含 emoji（Windows GBK 控制台会抛 ``UnicodeEncodeError``）。"""
    frame = _frame()
    text = S.render_console(S.summarize_by_label(frame, 0.15), S.fair_subset(frame), pd.DataFrame(), S.bucket_by_years(frame), 0.15, 4, 14)
    assert all(ord(ch) < 0x1F000 for ch in text)


def test_write_workbook_sheets(tmp_path) -> None:
    """写出 Summary / 公平对照 / All / BeatsNDX 四类 sheet。"""
    frame = _frame()
    out = tmp_path / "sweep.xlsx"
    S.write_workbook(
        out, S.summarize_by_label(frame, 0.15), frame, pd.DataFrame(), S.fair_subset(frame), S.summarize_by_label(S.fair_subset(frame), 0.15)
    )
    sheets = set(pd.ExcelFile(out).sheet_names)
    assert {"Summary", "FairCompare_ge10y", "FairCompare_All", "All", "BeatsNDX"} <= sheets


def test_write_workbook_skips_empty(tmp_path) -> None:
    """空表不生成 sheet（避免只有表头的空 sheet 混在结果里）。"""
    out = tmp_path / "sweep.xlsx"
    S.write_workbook(out, S.summarize_by_label(_frame()), _frame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame())
    sheets = set(pd.ExcelFile(out).sheet_names)
    assert "Errors" not in sheets
    assert "FairCompare_ge10y" not in sheets


# --------------------------------------------------------------------------
# 常量
# --------------------------------------------------------------------------


def test_constants() -> None:
    """常量之间的关系。"""
    assert len(S.SMA_PERIODS) == 7
    assert len(S.DMA_PAIRS) == 7
    assert S.WARMUP_DAYS >= 900  # 250 日均线需要足够预热
    assert S.NDX_YEARS > 10
    assert S.CACHE_MAX >= 16
    assert len(S.YEAR_BUCKETS) == len(S.YEAR_BUCKET_LABELS) + 1


def test_summary_aggregates_shape() -> None:
    """汇总 agg 定义是 ``{列名: (源列, 函数)}``。"""
    for name, (col, fn) in S.SUMMARY_AGGREGATES.items():
        assert isinstance(name, str) and isinstance(col, str)
        assert fn in ("count", "median", "mean", "max", "min", "sum")


def test_empty_result_has_all_keys() -> None:
    """**结果行的键集合必须固定。**

    全部任务都失败时 ``pd.DataFrame(rows)`` 的列来自 ``empty_result``。
    少了 ``cagr`` 列，下游 ``ok["cagr"]`` 直接 KeyError —— 实测踩过。
    """
    got = S.empty_result("600519", "SMA(20)")
    assert set(got) == set(S.RESULT_COLUMNS)
    assert got["code"] == "600519"
    assert got["label"] == "SMA(20)"
    assert got["error"] == ""
    assert all(got[c] is None for c in S.RESULT_COLUMNS if c not in ("code", "label", "error"))


def test_all_failed_rows_still_form_a_frame() -> None:
    """全部失败时仍能构成带完整列的 DataFrame。"""
    rows = [S.empty_result("600519", "SMA(5)") | {"error": "数据不足"} for _ in range(3)]
    frame = pd.DataFrame(rows)
    assert "cagr" in frame.columns
    assert (frame["error"].astype(bool)).all()
    ok = frame[~frame["error"].astype(bool)]
    assert ok.empty
    assert S.summarize_by_label(ok).empty


def test_min_bars_threshold() -> None:
    """少于 ``MIN_BARS`` 根 bar 判数据不足（旧实现的内联 30）。"""
    assert S.MIN_BARS == 30


def test_result_columns_order() -> None:
    """列顺序固定（写 Excel 时的字段顺序）。"""
    assert S.RESULT_COLUMNS == ("code", "label", "cagr", "total_return", "sharpe", "max_dd", "trades", "win_ratio", "years", "error")
