"""报告层：交易流水文本、HTML 报告、绘图、打分、归一化保护。

不使用旧项目代码 —— 迁移期的对照测试在临时脚本里跑，不留在仓库。
"""

from __future__ import annotations

import math
import os

import numpy as np
import pandas as pd
import pytest

from quant1.metrics import html_report, logs, plotting, safe_math, scoring

# --------------------------------------------------------------------------
# safe_ratio
# --------------------------------------------------------------------------


def test_safe_ratio_normal() -> None:
    """正常除法。"""
    assert safe_math.safe_ratio(1.0, 0.01, 0.01) == 100.0


def test_safe_ratio_zero_denominator() -> None:
    """分母为 0 返回 NaN，不是 inf。"""
    assert math.isnan(safe_math.safe_ratio(1.0, 0.0, 0.01))


def test_safe_ratio_float_noise() -> None:
    """浮点噪声（1e-18）视为退化，返回 NaN 而不是 1e18。

    这是本模块存在的核心理由：绝对 epsilon 压不住恒定序列的浮点残差。
    """
    assert math.isnan(safe_math.safe_ratio(1.0, 1e-18, 0.01))


def test_safe_ratio_low_vol_not_eaten() -> None:
    """真实低波动（1e-4）不该被吃掉 —— 绝对 epsilon 会误杀这个场景。"""
    assert safe_math.safe_ratio(1.0, 1e-4, 0.01) == pytest.approx(1e4)


def test_safe_ratio_negative_denominator() -> None:
    """分母为负视为无效（标准差/回撤不该为负）。"""
    assert math.isnan(safe_math.safe_ratio(1.0, -0.1, 0.01))


def test_safe_ratio_nan_denominator() -> None:
    """分母 NaN 传播为 NaN。"""
    assert math.isnan(safe_math.safe_ratio(1.0, float("nan"), 0.01))


def test_safe_ratio_zero_scale_only_checks_positive() -> None:
    """``scale=0`` 时只判分母为正。"""
    assert safe_math.safe_ratio(5.0, 2.0, 0.0) == 2.5
    assert math.isnan(safe_math.safe_ratio(5.0, 0.0, 0.0))


# --------------------------------------------------------------------------
# scoring
# --------------------------------------------------------------------------


def test_score_strategy_uses_authoritative_keys() -> None:
    """权威字典 key（``strategy_*``）必须能打分。

    旧实现只认扁平 key，对任何真实绩效字典都打 0 分（平均恒 25）。
    """
    out = scoring.score_strategy({"strategy_cagr": 0.20, "strategy_sharpe": 2.0, "strategy_calmar": 3.0, "strategy_max_dd": 0.0})
    assert out["cagr_score"] == "100.00"
    assert out["sharpe_score"] == "100.00"
    assert out["calmar_score"] == "100.00"
    assert out["maxdd_score"] == "100.00"
    assert out["average_score"] == "100.00"


def test_score_strategy_sharpe_not_raw_ratio() -> None:
    """``sharpe_score`` 是 0~100 分，不是原始夏普。

    旧实现把原始夏普（如 2.0）填进得分字段，把平均分系统性拉低。
    """
    out = scoring.score_strategy({"strategy_sharpe": 1.0})
    assert out["sharpe_score"] == "50.00"


def test_score_strategy_missing_drawdown_scores_zero() -> None:
    """缺失回撤记 0 分，不能白送满分。

    旧实现用 ``or 0.0`` 把「缺失」当成「回撤为 0」，给出满分。
    """
    out = scoring.score_strategy({"strategy_cagr": 0.20})
    assert out["maxdd_score"] == "0.00"


def test_score_strategy_zero_drawdown_scores_full() -> None:
    """真的是 0 回撤才给满分。"""
    out = scoring.score_strategy({"strategy_max_dd": 0.0})
    assert out["maxdd_score"] == "100.00"


def test_score_strategy_accepts_percent_string() -> None:
    """百分号字符串按 /100 解析。"""
    assert scoring.score_strategy({"cagr": "15.00%"})["cagr_score"] == "75.00"


def test_score_strategy_legacy_keys() -> None:
    """旧扁平 key 仍兼容。"""
    out = scoring.score_strategy({"cagr": 0.10, "sharpe_ratio": 1.0, "calmar_ratio": 1.5, "max_drawdown": -0.15})
    assert out["cagr_score"] == "50.00"
    assert out["sharpe_score"] == "50.00"


def test_score_strategy_empty_dict() -> None:
    """空字典全 0 分，不崩。"""
    assert scoring.score_strategy({})["average_score"] == "0.00"


def test_score_strategy_nan_not_zero() -> None:
    """NaN 指标按缺失处理（0 分），不当成 0 值。"""
    out = scoring.score_strategy({"strategy_max_dd": float("nan")})
    assert out["maxdd_score"] == "0.00"


# --------------------------------------------------------------------------
# logs
# --------------------------------------------------------------------------


def _trades() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04", None]),
            "action": ["buy", "sell", "buy", "buy"],
            "code": ["600519", "600519", "000001", "000002"],
            "size": [100, 100, 0, np.nan],
            "price": [1600.123, 1650.456, 10.0, 20.0],
            "commission": [1.6, 0.825, 0.0, 0.0],
            "pnl": [np.nan, 49.5, np.nan, np.nan],
        }
    )


def test_get_his_list_all_strings() -> None:
    """输出每项都是 str —— pandas 3.x 的 astype(str) 会保留 NaN。"""
    result = logs.get_his_list(_trades())
    assert all(isinstance(x, str) for x in result)
    assert len(result) == 2


def test_get_his_list_skips_zero_size() -> None:
    """成交量为 0 的诊断行要跳过（不是真实成交）。"""
    result = logs.get_his_list(_trades())
    assert not any("000001" in x for x in result)


def test_get_his_list_skips_nan_size() -> None:
    """成交量为 NaN 的行也跳过。"""
    result = logs.get_his_list(_trades())
    assert not any("000002" in x for x in result)


def test_get_his_list_buy_has_no_pnl() -> None:
    """买入行不带盈亏。"""
    result = logs.get_his_list(_trades())
    assert "盈亏" not in result.iloc[0]


def test_get_his_list_sell_has_pnl() -> None:
    """卖出/平仓行带盈亏。"""
    result = logs.get_his_list(_trades())
    # round(2) 后 49.5 渲染成 "49.5"（不补零）—— 旧项目就是这个行为，
    # 保持一致以免已在报告里引用的数字对不上。
    assert "盈亏49.5" in result.iloc[1]


def test_get_his_list_without_pnl_column() -> None:
    """没有 pnl 列也能跑。"""
    result = logs.get_his_list(_trades().drop(columns=["pnl"]))
    assert all("盈亏" not in x for x in result)


def test_get_his_list_empty() -> None:
    """全是诊断行时返回空 Series。"""
    result = logs.get_his_list(_trades().iloc[2:3])
    assert len(result) == 0


def test_get_his_list_date_format() -> None:
    """日期只取 YYYY-MM-DD，不含时分秒。"""
    result = logs.get_his_list(_trades())
    assert result.iloc[0].startswith("2024-01-02:")


# --------------------------------------------------------------------------
# html_report
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "kind", "expected"),
    [
        (0.1523, "pct", "15.23%"),
        (1.128, "num", "1.13"),
        (None, "pct", "-"),
        (float("nan"), "num", "-"),
        ("0.15", "pct", "-"),
        (0, "num", "0.00"),
    ],
)
def test_format_metric(value, kind, expected) -> None:
    """格式化的六种情况。"""
    assert html_report.format_metric(value, kind) == expected


def test_generate_html_report_escapes_strategy_name(tmp_path) -> None:
    """策略名要转义 —— 否则 ``<script>`` 会变成可执行脚本。"""
    target = tmp_path / "r.html"
    html_report.generate_html_report(pd.Series(["a"]), target, "x<script>", {"strategy_cagr": 0.1})
    text = target.read_text(encoding="utf-8")
    assert "&lt;script&gt;" in text
    assert "<script>" not in text


def test_generate_html_report_escapes_log() -> None:
    """交易流水要转义。"""
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        target = os.path.join(tmp, "r.html")
        html_report.generate_html_report(pd.Series(["<b>bold</b>"]), target, "s", {})
        text = open(target, encoding="utf-8").read()
    assert "&lt;b&gt;" in text


def test_generate_html_report_log_br_not_escaped(tmp_path) -> None:
    """``<br>`` 是结构不是内容，不该被转义掉。"""
    target = tmp_path / "r.html"
    html_report.generate_html_report(pd.Series(["line1", "line2"]), target, "s", {})
    text = target.read_text(encoding="utf-8")
    assert "line1<br>line2" in text


def test_generate_html_report_missing_keys_show_dash(tmp_path) -> None:
    """缺失指标显示 ``-`` 而不是 0。"""
    target = tmp_path / "r.html"
    html_report.generate_html_report(pd.Series([]), target, "s", {})
    assert "<td>-</td>" in target.read_text(encoding="utf-8")


def test_generate_html_report_is_doctype(tmp_path) -> None:
    """带 DOCTYPE —— 否则浏览器进 quirks mode，表格样式会漂。"""
    target = tmp_path / "r.html"
    html_report.generate_html_report(pd.Series([]), target, "s", {})
    assert target.read_text(encoding="utf-8").startswith("<!DOCTYPE html>")


def test_html_as_text_all_lines() -> None:
    """纯文本版每行一个指标。"""
    text = html_report.html_as_text({"strategy_cagr": 0.15})
    assert len(text.splitlines()) == len(html_report.FIELD_SPECS)


# --------------------------------------------------------------------------
# plotting
# --------------------------------------------------------------------------


def test_drawdown_curve_shape() -> None:
    """回撤恒 ≤ 0，且首点必然为 0（峰值就是自己）。"""
    curve = plotting.drawdown_curve([1.0, 1.1, 1.05, 0.95, 1.2])
    assert curve[0] == 0.0
    assert all(x <= 0 for x in curve)
    assert curve[3] == pytest.approx(0.95 / 1.1 - 1)


def test_drawdown_curve_empty() -> None:
    """空输入返回空数组。"""
    assert len(plotting.drawdown_curve([])) == 0


def test_plot_performance_length_mismatch(tmp_path) -> None:
    """长度不一致要报错。"""
    with pytest.raises(ValueError, match="长度不一致"):
        plotting.plot_performance([1, 2, 3], [1.0, 1.1], [1.0, 1.1], tmp_path / "x.png")


def test_plot_performance_too_short(tmp_path) -> None:
    """序列太短要报错。"""
    with pytest.raises(ValueError, match="1 行"):
        plotting.plot_performance([1], [1.0], [1.0], tmp_path / "x.png")


def test_plot_performance_closes_figure(tmp_path) -> None:
    """figure 必须关闭 —— 否则批量回测内存与耗时线性恶化。"""
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    before = len(plt.get_fignums())
    plotting.plot_performance(pd.date_range("2020-01-01", periods=20), np.linspace(1, 1.2, 20), np.linspace(1, 1.1, 20), tmp_path / "x.png", "t")
    assert len(plt.get_fignums()) == before


def test_plot_performance_writes_file(tmp_path) -> None:
    """文件确实写出来。"""
    pytest.importorskip("matplotlib")
    target = tmp_path / "sub" / "x.png"
    out = plotting.plot_performance(pd.date_range("2020-01-01", periods=20), np.linspace(1, 1.2, 20), np.linspace(1, 1.1, 20), target, "t")
    assert out == str(target)
    assert target.exists()


def test_plot_performance_empty_path_returns_none() -> None:
    """``save_path`` 为空时返回 None（只画不存）。"""
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    assert plotting.plot_performance(pd.date_range("2020-01-01", periods=20), np.linspace(1, 1.2, 20), np.linspace(1, 1.1, 20), "", "t") is None
