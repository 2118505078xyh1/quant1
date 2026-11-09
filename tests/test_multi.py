"""多标的批量回测与 CLI 示例。

参数网格与汇总用合成数据；``run_for_codes`` 的单标的路径走真实库。
迁移期的旧新对照在临时脚本里跑，不留在仓库。
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import pytest

from quant1.strategy import examples, multi

# --------------------------------------------------------------------------
# 参数网格
# --------------------------------------------------------------------------


def test_sma_grid_excludes_upper_bound() -> None:
    """上界不含（旧实现 ``range(min, max)`` 的语义）。

    改成含会让历史结果多出一个点，与既有 csv 的行数对不上。
    """
    assert multi.sma_grid(2, 10) == [2, 3, 4, 5, 6, 7, 8, 9]


def test_sma_grid_empty_when_equal() -> None:
    """上下界相等产生空网格。"""
    assert multi.sma_grid(5, 5) == []


def test_dma_grid_short_always_less_than_long() -> None:
    """快线恒短于慢线 —— 否则 DIF 恒为负，金叉没有意义。"""
    for short, long_ in multi.dma_grid(2, 20):
        assert short < long_


def test_dma_grid_size_is_combination() -> None:
    """网格大小是 ``C(n,2)`` 而非 ``n²``。

    ``max_long=100`` 时 4,851 组而非 9,900 组，少一半无效回测。
    """
    assert len(multi.dma_grid(2, 100)) == 4851


def test_dma_grid_contains_all_pairs() -> None:
    """所有合法组合都在。"""
    pairs = set(multi.dma_grid(2, 6))
    assert pairs == {(2, 3), (2, 4), (2, 5), (2, 6), (3, 4), (3, 5), (3, 6), (4, 5), (4, 6), (5, 6)}


# --------------------------------------------------------------------------
# 结果汇总
# --------------------------------------------------------------------------


def _perf_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "code": ["000001", "000002", "600519"],
            "strategy_cagr": [0.10, 0.20, 0.30],
            "strategy_sharpe": [0.5, 1.0, 1.5],
            "strategy_max_dd": [-0.20, -0.10, -0.05],
            "tot_trades": [10, 20, 30],
            "strategy_name": ["a", "b", "c"],
        }
    )


def test_summarize_only_averages_scan_columns() -> None:
    """只对 ``SCAN_COLUMNS`` 取均值，不把计数列也平均。

    全表 ``describe()`` 会给出「平均 20 笔」这种没有意义的数。
    """
    row = multi._summarize(_perf_frame(), short_period=2, long_period=23)
    assert "tot_trades" not in row.index
    assert "strategy_name" not in row.index
    assert row["strategy_cagr"] == pytest.approx(0.20)


def test_summarize_attaches_params() -> None:
    """参数附加到结果行。"""
    row = multi._summarize(_perf_frame(), short_period=2, long_period=23)
    assert row["short_period"] == 2
    assert row["long_period"] == 23


def test_summarize_empty_frame() -> None:
    """空表只返回参数列，不崩。"""
    row = multi._summarize(pd.DataFrame(), short_period=5)
    assert row["short_period"] == 5
    assert "strategy_cagr" not in row.index


def test_summarize_coerces_bad_values() -> None:
    """非数值变 NaN 而不是让整列退化成 object。"""
    frame = pd.DataFrame({"strategy_cagr": [0.10, "bad", 0.30]})
    row = multi._summarize(frame)
    assert row["strategy_cagr"] == pytest.approx(0.20)


def test_summarize_ignores_missing_columns() -> None:
    """缺 SCAN_COLUMNS 中的列时只平均存在的那些。"""
    row = multi._summarize(pd.DataFrame({"strategy_cagr": [0.1, 0.3]}))
    assert row["strategy_cagr"] == pytest.approx(0.2)
    assert "strategy_sharpe" not in row.index


def test_describe_scan_drops_all_nan_columns() -> None:
    """全 NaN 列被丢掉，避免透视表里出现「有数据」的假象。"""
    frame = pd.DataFrame({"a": [1.0, 2.0], "b": [np.nan, np.nan]})
    assert list(multi.describe_scan(frame).columns) == ["a"]


def test_describe_scan_empty() -> None:
    """空表原样返回。"""
    assert multi.describe_scan(pd.DataFrame()).empty


def test_scan_columns_excludes_counts() -> None:
    """``SCAN_COLUMNS`` 全是比率型指标，不含计数。"""
    assert "tot_trades" not in multi.SCAN_COLUMNS
    assert "code" not in multi.SCAN_COLUMNS


# --------------------------------------------------------------------------
# 批量入口的边界
# --------------------------------------------------------------------------


def test_run_for_codes_empty_list() -> None:
    """空代码列表返回空表，不起进程池。"""
    assert multi.run_for_codes([], "双均线策略", {"short_period": 2, "long_period": 23}).empty


def test_run_for_codes_single_uses_sequential() -> None:
    """单标的自动串行 —— 建池本身就是净亏损。"""
    # 用不存在的代码，验证走的是串行分支（不会 spawn 进程池）
    frame = multi.run_for_codes(["999999"], "双均线策略", {"short_period": 2, "long_period": 23})
    assert frame.empty


@pytest.mark.network
def test_run_for_codes_real_stock() -> None:
    """真实标的走通：601898 / DMA 2-23。"""
    frame = multi.run_for_codes(["601898"], "双均线策略", {"short_period": 2, "long_period": 23}, sequential=True)
    assert len(frame) == 1
    assert frame["code"].iloc[0] == "601898"
    assert frame["strategy_cagr"].iloc[0] == pytest.approx(0.0272, abs=1e-3)


@pytest.mark.network
def test_params_for_codes_returns_series() -> None:
    """单组参数汇总返回 Series，带参数列。"""
    row = multi.params_for_codes(2, 23, ["601898"], max_workers=1)
    assert isinstance(row, pd.Series)
    assert row["short_period"] == 2
    assert row["long_period"] == 23
    assert "strategy_cagr" in row.index


# --------------------------------------------------------------------------
# CLI 示例
# --------------------------------------------------------------------------


def test_examples_defaults() -> None:
    """默认标的是 601898 / DMA 2-23（旧项目的示例配置）。"""
    assert examples.DEFAULT_CODE == "601898"
    assert (examples.DEFAULT_SHORT_PERIOD, examples.DEFAULT_LONG_PERIOD) == (2, 23)


def test_parse_args_defaults() -> None:
    """默认参数。"""
    args = examples._parse_args([])
    assert args.code == "601898"
    assert args.short == 2 and args.long == 23
    assert args.bench == "hs300"
    assert args.no_attribution is False


def test_parse_args_overrides() -> None:
    """命令行覆盖。"""
    args = examples._parse_args(["--code", "600519", "--short", "5", "--long", "30", "--bench", "none", "--no-attribution"])
    assert args.code == "600519"
    assert (args.short, args.long) == (5, 30)
    assert args.bench == "none"
    assert args.no_attribution is True


def test_save_outputs_creates_three_files(tmp_path) -> None:
    """三件套都写出来。"""
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")

    from quant1.strategy.runner import BacktestResult

    dates = pd.date_range("2020-01-01", periods=30)
    value_df = pd.DataFrame({"strategy_value": np.linspace(1.0, 1.2, 30), "hold_value": np.linspace(1.0, 1.1, 30)}, index=dates)
    trade_df = pd.DataFrame(
        {
            "date": [dates[5], dates[20]],
            "action": ["buy", "sell"],
            "size": [100, 100],
            "price": [10.0, 11.0],
            "commission": [1.0, 1.0],
            "pnl": [np.nan, 99.0],
            "code": ["999999", "999999"],
        }
    )
    result = BacktestResult(
        value_df=value_df,
        trade_df=trade_df,
        metrics={"strategy_cagr": 0.1, "strategy_sharpe": 1.0},
        bench_series=None,
        strategy_name="TEST@999999",
        code="999999",
    )
    paths = examples.save_outputs(result, tmp_path)
    assert set(paths) == {"xlsx", "html", "png", "manifest"}
    for path in paths.values():
        assert os.path.exists(path)
    payload = json.loads(paths["manifest"].read_text(encoding="utf-8"))
    assert payload["strategy"]["name"] == "TEST@999999"
    assert payload["artifacts"]["png"] == "TEST@999999.png"


def test_describe_result_without_attribution() -> None:
    """``show_attribution=False`` 只输出绩效一行。"""
    from quant1.strategy.runner import BacktestResult

    result = BacktestResult(
        value_df=pd.DataFrame(), trade_df=pd.DataFrame(), metrics={"strategy_cagr": 0.1}, bench_series=None, strategy_name="X", code="999999"
    )
    text = examples.describe_result(result, show_attribution=False)
    assert "年化 10.00%" in text
    assert "年度归因" not in text


def test_describe_result_with_attribution() -> None:
    """归因段包含年份与总收益。"""
    from quant1.strategy.runner import BacktestResult

    dates = pd.bdate_range("2020-01-01", "2021-12-31")
    nav = pd.Series(np.linspace(1.0, 1.3, len(dates)), index=dates)
    value_df = pd.DataFrame({"strategy_value": nav, "hold_value": nav})
    result = BacktestResult(
        value_df=value_df, trade_df=pd.DataFrame(), metrics={"strategy_cagr": 0.1}, bench_series=None, strategy_name="X", code="999999"
    )
    text = examples.describe_result(result, rolling_years=0)
    assert "年度归因" in text
    assert "2020" in text


def test_describe_result_survives_attribution_failure() -> None:
    """归因失败只跳过该段，绩效仍然输出。"""
    from quant1.strategy.runner import BacktestResult

    result = BacktestResult(
        value_df=pd.DataFrame({"wrong": [1.0]}),
        trade_df=pd.DataFrame(),
        metrics={"strategy_cagr": 0.1},
        bench_series=None,
        strategy_name="X",
        code="999999",
    )
    text = examples.describe_result(result)
    assert "年化 10.00%" in text
    assert "归因跳过" in text


def test_use_utf8_streams_is_safe() -> None:
    """重定向到非 TextIOWrapper 时静默跳过。"""
    examples._use_utf8_streams()


# ===========================================================================
# 池崩溃 vs 全无数据：两条路径必须区分
# ===========================================================================


def test_no_data_returns_empty_not_error() -> None:
    """**全部标的「无数据」是合法结果**，返回空表，不抛异常。

    代码池里全是已退市代码时应该得到 0 行，而不是一个「失败」。
    """
    frame = multi.run_for_codes(["999999", "888888"], "双均线策略", {"short_period": 5, "long_period": 30}, max_workers=2)
    assert frame.empty


def test_pool_crash_raises_not_empty(monkeypatch) -> None:
    """**池崩溃必须报错，不能返回空表。**

    Windows ``spawn`` 要求入口脚本有 ``if __name__ == "__main__"`` 保护。
    没有它时子进程全部异常终止，``future.result()`` 逐个抛
    ``A process in the process pool was terminated abruptly``。

    若这里返回空表，调用方看到「0 行结果」而不是报错 —— 与「确实没有合格
    标的」在现象上完全一样，而两者的处置方式相反。实测踩过：40 只全部失败
    却「安静」返回 0 行。
    """
    import quant1.strategy.multi as M

    def boom(*_a, **_k):
        raise RuntimeError("A process in the process pool was terminated abruptly")

    # 在**主进程**里让提交失败，模拟子进程崩溃
    monkeypatch.setattr(M, "_backtest_one_code", boom)
    with pytest.raises(RuntimeError, match="异常终止"):
        M.run_for_codes(["601898", "600519"], "双均线策略", {"short_period": 5, "long_period": 30}, max_workers=2)


def test_no_data_sentinel_is_not_a_dict() -> None:
    """``_NO_DATA`` 哨兵必须是标量，不能是 dict —— 否则会被当成有效结果。"""
    assert not isinstance(multi._NO_DATA, dict)
    assert isinstance(multi._NO_DATA, str)


def test_partial_success_returns_the_good_rows() -> None:
    """部分成功时返回成功的那些行（不因个别失败而整体报错）。"""
    frame = multi.run_for_codes(["601898", "999999"], "双均线策略", {"short_period": 5, "long_period": 30}, max_workers=2)
    assert len(frame) == 1
    assert str(frame["code"].iloc[0]) == "601898"
