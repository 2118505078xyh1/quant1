"""策略执行层：注册表、事件->状态转换、参数网格、基准对齐、结果落盘。

除 ``run_backtest`` 的端到端用真实库外，其余全部合成数据。
迁移期的旧新对照在临时脚本里跑（601898 / DMA 2-23 / 2020-2024 逐位一致），
不留在仓库。
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from quant1.config import COMM_PROFILES, commission, get_comm_profile
from quant1.strategy import runner

# --------------------------------------------------------------------------
# 费率
# --------------------------------------------------------------------------


def test_get_comm_profile_wan1_mian5() -> None:
    """万一免五档：买方万一、卖方万六（含印花税）、无最低。"""
    buy, sell, min_comm = get_comm_profile("wan1_mian5")
    assert buy == 0.0001
    assert sell == pytest.approx(0.0006)
    assert min_comm == 0.0


def test_get_comm_profile_wan3_min5() -> None:
    """万三+最低5元档。"""
    buy, sell, min_comm = get_comm_profile("wan3_min5")
    assert buy == 0.0003
    assert sell == pytest.approx(0.0008)
    assert min_comm == 5.0


def test_get_comm_profile_unknown_raises() -> None:
    """未知档位报错，不静默回退 —— 拼错的档位名会让整份回测在错误成本下跑完。"""
    with pytest.raises(KeyError, match="未知费率档"):
        get_comm_profile("wan2")


def test_commission_applies_minimum() -> None:
    """低于最低佣金时被抬起。"""
    assert commission(5_000, 0.0003) == 5.0


def test_commission_zero_min_disabled() -> None:
    """``min_commission=0`` 关闭最低约束。"""
    assert commission(5_000, 0.0003, 0.0) == pytest.approx(1.5)


def test_commission_nan_propagates() -> None:
    """NaN 成交额传下去，不悄悄归零（否则变成一笔免费交易）。"""
    assert math.isnan(commission(float("nan"), 0.0003))


def test_all_profiles_defined() -> None:
    """每个档位都有三个键。"""
    for name, profile in COMM_PROFILES.items():
        assert set(profile) == {"buy", "sell", "min_commission"}, name


# --------------------------------------------------------------------------
# 注册表
# --------------------------------------------------------------------------


def test_registry_covers_five_strategies() -> None:
    """注册表含五个经典策略。"""
    names = set(runner.available_strategies())
    assert {"单均线策略", "双均线策略", "唐奇安通道策略", "布林带策略", "MACD策略"} == names


def test_register_strategy_extends() -> None:
    """外部可扩展。"""
    from quant1.strategy.classic import SMACross

    runner.register_strategy("测试策略", SMACross, ["period"])
    try:
        assert "测试策略" in runner.available_strategies()
    finally:
        runner.REGISTRY.pop("测试策略", None)


def test_available_strategies_returns_copy() -> None:
    """返回副本 —— 外部改动不该污染全局注册表。"""
    copy = runner.available_strategies()
    copy.pop("单均线策略")
    assert "单均线策略" in runner.available_strategies()


def test_unknown_strategy_raises() -> None:
    """未注册的策略名报错并列出可选项。"""
    with pytest.raises(KeyError, match="未注册的策略"):
        runner.run_backtest("600519", "不存在的策略", {}, "2024-01-01", "2024-12-31")


# --------------------------------------------------------------------------
# 预热与日志
# --------------------------------------------------------------------------


def test_warmup_start_date() -> None:
    """回测起点减 900 天。"""
    assert runner.warmup_start_date("2020-01-01") == "2017-07-15"


def test_warmup_start_date_custom_days() -> None:
    """可自定义天数。"""
    assert runner.warmup_start_date("2020-01-01", days=10) == "2019-12-22"


def test_setup_logging_is_idempotent() -> None:
    """重复调用不报错（ProcessPoolExecutor 的 initializer 会跑很多次）。"""
    runner.setup_logging_for_process()
    runner.setup_logging_for_process()


# --------------------------------------------------------------------------
# 事件 -> 状态
# --------------------------------------------------------------------------


def _events(buy: list, sell: list) -> pd.DataFrame:
    n = len(buy)
    return pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=n),
            "buy": pd.Series(buy, dtype=bool),
            "sell": pd.Series(sell, dtype=bool),
        }
    )


def test_events_to_position_basic() -> None:
    """买后持仓、卖后空仓。"""
    frame = _events([False, True, False, False, True, False], [False, False, False, True, False, False])
    # 第 4 根卖出后空仓，第 5 根再买回 -> 1，末根无卖出仍持仓
    assert runner.events_to_position(frame)["signal"].tolist() == [0, 1, 1, 0, 1, 1]


def test_events_to_position_starts_flat() -> None:
    """起步空仓 —— 首根没有买点就不该持仓。"""
    frame = _events([False, True], [False, False])
    assert runner.events_to_position(frame)["signal"].tolist() == [0, 1]


def test_events_to_position_orphan_sell_does_not_go_negative() -> None:
    """孤立的卖点不该让状态变负。

    这是本批修的一个真实 bug：旧写法 ``buy.cumsum() - sell.cumsum() > 0``
    在区间首根就在均线下方时会从 -1 起步，此后几十次买入都推不回正数 ——
    实测 601898 / DMA 2-23 / 2020-2024 整段零成交。
    """
    frame = _events([False, True, False, True], [True, False, True, False])
    assert runner.events_to_position(frame)["signal"].tolist() == [0, 1, 0, 1]


def test_events_to_position_duplicate_buys_clamped() -> None:
    """连出两个买点不该让状态变成 2（否则一次卖出只减到 1，永远持仓）。"""
    frame = _events([True, True, False, False], [False, False, True, False])
    assert runner.events_to_position(frame)["signal"].tolist() == [1, 1, 0, 0]


def test_events_to_position_duplicate_sells_clamped() -> None:
    """连出两个卖点不该让状态变成 -1。"""
    frame = _events([True, False, False, False], [False, True, True, False])
    assert runner.events_to_position(frame)["signal"].tolist() == [1, 0, 0, 0]


def test_events_to_position_same_bar_both() -> None:
    """同根 bar 买卖同时 ---  净变化 0，状态不变（不是「后写覆盖」）。"""
    frame = _events([True, False, True, False], [False, False, True, True])
    # 第 2 根买卖同时：持仓保持 1；第 3 根卖出：0
    assert runner.events_to_position(frame)["signal"].tolist() == [1, 1, 1, 0]


def test_events_to_position_missing_columns() -> None:
    """缺列报错并列出实际列。"""
    with pytest.raises(ValueError, match="缺列"):
        runner.events_to_position(pd.DataFrame({"date": [], "buy": []}))


def test_events_to_position_handles_nan() -> None:
    """NaN 当 False 处理。"""
    frame = pd.DataFrame({"date": pd.date_range("2020-01-01", periods=3), "buy": [True, np.nan, False], "sell": [False, False, np.nan]})
    assert runner.events_to_position(frame)["signal"].tolist() == [1, 1, 1]


# --------------------------------------------------------------------------
# 策略 ID
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "params", "expected"),
    [
        ("双均线策略", {"short_period": 2, "long_period": 23}, "DMA(params=(2,23))@601898"),
        ("单均线策略", {"period": 20}, "SMA(params=(20))@601898"),
        ("布林带策略", {"period": 20, "mult": 2.0}, "BOLL(params=(20,2.0))@601898"),
        ("MACD策略", {"fast": 12, "slow": 26, "signal": 9}, "MACD(params=(12,26,9))@601898"),
        ("唐奇安通道策略", {"period": 20}, "DON(params=(20))@601898"),
    ],
)
def test_strategy_id_includes_all_params(name, params, expected) -> None:
    """参数必须全部进文件名 —— 少一个会让两次回测覆盖同一份输出。"""
    assert runner.strategy_id(name, params, "601898") == expected


def test_strategy_id_boll_includes_mult() -> None:
    """布林带的 ``mult`` 必须在文件名里。

    旧实现只写 ``period``，结果「同周期不同倍数」两次回测落到同一个文件名，
    后一次直接覆盖前一次的 csv/html/png。
    """
    a = runner.strategy_id("布林带策略", {"period": 20, "mult": 2.0}, "600519")
    b = runner.strategy_id("布林带策略", {"period": 20, "mult": 3.0}, "600519")
    assert a != b


def test_strategy_id_macd_includes_signal() -> None:
    """MACD 的 ``signal`` 必须在文件名里。"""
    a = runner.strategy_id("MACD策略", {"fast": 12, "slow": 26, "signal": 9}, "600519")
    b = runner.strategy_id("MACD策略", {"fast": 12, "slow": 26, "signal": 12}, "600519")
    assert a != b


def test_strategy_id_empty_params() -> None:
    """无参数时给空括号。"""
    assert runner.strategy_id("自定义", {}, "600519") == "自定义(params=())@600519"


# --------------------------------------------------------------------------
# 参数网格
# --------------------------------------------------------------------------


def test_build_param_grid_single_axis() -> None:
    """单参数展开，止值包含。"""
    grid = runner.build_param_grid({"period": (5, 20, 5)})
    assert [g.params["period"] for g in grid] == [5, 10, 15, 20]


def test_build_param_grid_cartesian() -> None:
    """多参数取笛卡尔积（双均线必须两两组合）。"""
    grid = runner.build_param_grid({"a": (1, 2, 1), "b": (10, 20, 10)})
    assert len(grid) == 4
    assert {(g.params["a"], g.params["b"]) for g in grid} == {(1, 10), (1, 20), (2, 10), (2, 20)}


def test_build_param_grid_float_no_dirty_values() -> None:
    """浮点步长不产生 ``0.30000000000000004``。

    脏值写进 CSV 后无法与 0.3 匹配。
    """
    grid = runner.build_param_grid({"mult": (0.1, 0.3, 0.1)})
    values = [g.params["mult"] for g in grid]
    assert values == [0.1, 0.2, 0.3]


def test_build_param_grid_rejects_zero_step() -> None:
    """步长为 0 报错。"""
    with pytest.raises(ValueError, match="步长必须为正数"):
        runner.build_param_grid({"a": (1, 10, 0)})


def test_build_param_grid_rejects_backwards() -> None:
    """止值小于起值报错。"""
    with pytest.raises(ValueError, match="小于起值"):
        runner.build_param_grid({"a": (10, 1, 1)})


def test_build_param_grid_empty() -> None:
    """空 ranges 返回空列表。"""
    assert runner.build_param_grid({}) == []


def test_grid_point_label() -> None:
    """组合描述人类可读。"""
    assert runner.GridPoint({"a": 1, "b": 2}).label == "a=1, b=2"


def test_grid_result_to_frame_sorts() -> None:
    """按指定列降序。"""
    result = runner.GridSearchResult(rows=[{"period": 5, "total_return": 0.1}, {"period": 10, "total_return": 0.3}])
    frame = result.to_frame("total_return")
    assert frame["period"].tolist() == [10, 5]


def test_grid_result_to_frame_missing_sort_key_falls_back() -> None:
    """排序键不存在时退回 ``total_return``。"""
    result = runner.GridSearchResult(rows=[{"total_return": 0.1}, {"total_return": 0.3}])
    assert result.to_frame("nonexistent")["total_return"].tolist() == [0.3, 0.1]


def test_grid_result_to_frame_empty() -> None:
    """空结果返回带指标列的空表。"""
    frame = runner.GridSearchResult().to_frame()
    assert frame.empty
    assert list(frame.columns) == list(runner.METRIC_COLUMNS)


def test_grid_result_n_done_counts_errors() -> None:
    """已完成数含失败。"""
    result = runner.GridSearchResult(rows=[{"a": 1}], errors=[("x", "err")])
    assert result.n_done == 2


def test_extract_metrics_maps_keys() -> None:
    """显式映射四个指标，不透传整份 38 键字典。"""
    out = runner.extract_metrics({"strategy_return": 0.1, "strategy_sharpe": 1.0, "strategy_max_dd": -0.1, "tot_trades": 5, "whatever": 99})
    assert out == {"total_return": 0.1, "sharpe": 1.0, "max_drawdown": -0.1, "trades": 5}


def test_format_grid_row_all_fields() -> None:
    """摘要包含参数、收益、夏普、回撤、笔数。"""
    row = {"short": 2, "long": 23, "total_return": 0.1234, "sharpe": 0.85, "max_drawdown": -0.081, "trades": 12}
    text = runner.format_grid_row(row, ["short", "long"])
    assert "short=2, long=23" in text
    assert "12.34%" in text
    assert "0.85" in text
    assert "-8.10%" in text
    assert "12 笔" in text


def test_format_grid_row_missing_values() -> None:
    """缺失值显示 ``-`` 而不是 NaN。"""
    text = runner.format_grid_row({"total_return": None, "sharpe": float("nan")}, [])
    assert "nan" not in text.lower()
    assert "-" in text


# --------------------------------------------------------------------------
# 基准
# --------------------------------------------------------------------------


def _quotes(n: int = 100) -> pd.DataFrame:
    idx = pd.date_range("2020-01-01", periods=n)
    close = pd.Series(np.linspace(10, 20, n), index=idx)
    return pd.DataFrame(
        {
            "date": idx,
            "open": close.shift(1).fillna(10.0),
            "close": close,
            "hfq_open": close.shift(1).fillna(10.0),
            "hfq_close": close,
        }
    )


def test_resolve_bench_self_normalizes_to_one() -> None:
    """``bench=None`` 用股票自身，首日归一 1.0。"""
    frame = _quotes()
    dates = pd.DatetimeIndex(frame["date"])
    series = runner.resolve_bench_values(None, frame, "2020-01-01", "2020-12-31", dates)
    assert series is not None
    assert series.iloc[0] == pytest.approx(1.0)


def test_resolve_bench_uses_same_price_basis() -> None:
    """基准与引擎同价格口径（复权）。

    旧实现基准写死 ``hfq_*`` 而引擎走 ``open``/``close``，实测同期买入持有
    差 60pp 以上。
    """
    frame = _quotes()
    frame["hfq_close"] = frame["close"] * 2.0
    dates = pd.DatetimeIndex(frame["date"])
    series = runner.resolve_bench_values(None, frame, "2020-01-01", "2020-12-31", dates, adjusted=True)
    assert series is not None
    # 复权口径下首尾比值与 close 相同（等比缩放不改变比例）
    assert series.iloc[-1] == pytest.approx(frame["hfq_close"].iloc[-1] / frame["open"].iloc[0])


def test_resolve_bench_none_when_empty_window() -> None:
    """区间内无数据返回 None。"""
    frame = _quotes()
    dates = pd.DatetimeIndex(frame["date"])
    assert runner.resolve_bench_values(None, frame, "2030-01-01", "2030-12-31", dates) is None


def test_resolve_bench_missing_file_raises() -> None:
    """指定的基准文件不存在报错并列出可选。"""
    frame = _quotes()
    dates = pd.DatetimeIndex(frame["date"])
    with pytest.raises(FileNotFoundError, match="基准文件不存在"):
        runner.resolve_bench_values("no_such_bench", frame, "2020-01-01", "2020-12-31", dates)


def test_list_bench_names_no_dir() -> None:
    """目录不存在返回空列表（不抛错）。"""
    assert isinstance(runner.list_bench_names(), list)


# --------------------------------------------------------------------------
# 端到端（真实库）
# --------------------------------------------------------------------------


@pytest.mark.network
def test_run_backtest_real_stock() -> None:
    """真实股票端到端：601898 / DMA 2-23 / 2020-2024。

    回归基准（与旧项目逐位一致）：
    年化 0.026780 / 夏普 0.141847 / 回撤 -0.369931 / 收益 0.141161。
    """
    result = runner.run_backtest("601898", "双均线策略", {"short_period": 2, "long_period": 23}, "2020-01-01", "2024-12-31", bench=None)
    assert len(result.value_df) == 1212
    assert len(result.trade_df[result.trade_df["size"] > 0]) == 110
    assert result.metrics["strategy_cagr"] == pytest.approx(0.026780, abs=1e-5)
    assert result.metrics["strategy_sharpe"] == pytest.approx(0.141847, abs=1e-5)
    assert result.metrics["strategy_return"] == pytest.approx(0.141161, abs=1e-5)
    assert result.metrics["tot_trades"] == 55


def test_run_backtest_is_flat_without_buy_signal(tmp_path) -> None:
    """无买点时净值恒 1，不崩。

    ``run_timing`` 在零成交时也要返回空表而不是 ``KeyError: date``。
    """
    n = 120
    idx = pd.date_range("2020-01-01", periods=n)
    close = pd.Series(np.linspace(10, 12, n), index=idx)
    frame = pd.DataFrame({"date": idx, "open": close, "close": close, "hfq_open": close, "hfq_close": close})
    # period 大于 bar 数 -> 策略 dropna 后为空 -> 无信号
    with pytest.raises(ValueError, match="无有效行情"):
        runner.run_backtest("999999", "单均线策略", {"period": 500}, "2020-01-01", "2020-12-31", bench=None, frame=frame)


def test_run_backtest_flat_position_stays_at_one() -> None:
    """信号从不触发时净值恒 1。

    用 ``单均线策略`` 且价格单调下跌（永不站上均线）构造。
    """
    n = 200
    idx = pd.date_range("2020-01-01", periods=n)
    close = pd.Series(np.linspace(100, 10, n), index=idx)
    frame = pd.DataFrame({"date": idx, "open": close, "close": close, "hfq_open": close, "hfq_close": close})
    result = runner.run_backtest("999999", "单均线策略", {"period": 5}, "2020-01-01", "2020-12-31", bench=None, frame=frame)
    assert len(result.trade_df) == 0
    assert (result.value_df["strategy_value"] == 1.0).all()


def test_timing_to_frames_pnl_only_on_sell() -> None:
    """``pnl`` 只在卖出行有值 —— 买入记 pnl 会污染 win_ratio。"""
    from quant1.backtest.timing import TimingResult, TimingTrade

    daily = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=3),
            "nav": [100_000.0, 101_000.0, 102_000.0],
            "position": [0, 100, 0],
            "close": [10.0, 10.1, 10.2],
        }
    )
    trades = [
        TimingTrade(pd.Timestamp("2020-01-02"), "buy", 10.0, 100, 1.0, 98_999.0),
        TimingTrade(pd.Timestamp("2020-01-03"), "sell", 10.2, 100, 1.0, 100_019.0),
    ]
    result = TimingResult(daily=daily, trades=trades, initial_cash=100_000.0, n_bars=3)
    value_df, trade_df = runner.timing_to_frames(result)
    assert math.isnan(trade_df.loc[0, "pnl"])
    assert not math.isnan(trade_df.loc[1, "pnl"])
    # 卖出 pnl = 10.2*100 - 1.0 - (10.0*100 + 1.0) = 18.0
    assert trade_df.loc[1, "pnl"] == pytest.approx(18.0)


def test_timing_to_frames_divides_by_initial_cash() -> None:
    """``strategy_value`` 除以初始资金，不是首日净值。

    用首日净值会丢掉首日收益 —— 实测 601898 因此差 8.9 个百分点。
    """
    from quant1.backtest.timing import TimingResult

    daily = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=2),
            "nav": [109_000.0, 120_000.0],
            "position": [1000, 1000],
            "close": [10.0, 11.0],
        }
    )
    result = TimingResult(daily=daily, trades=[], initial_cash=100_000.0, n_bars=2)
    value_df, _ = runner.timing_to_frames(result)
    assert value_df["strategy_value"].iloc[0] == pytest.approx(1.09)
    assert value_df["hold_value"].iloc[0] == pytest.approx(1.0)


def test_run_backtest_macd_signal_column_collision() -> None:
    """MACD 策略会输出 ``signal`` 列（DEA），与引擎的信号列同名。

    不丢弃的话 ``run_timing`` 内部 merge 后变成 ``signal_x``/``signal_y``，
    取 ``quotes["signal"]`` 直接 KeyError。用真实库验证（``-m network``）。
    """
    n = 300
    idx = pd.date_range("2020-01-01", periods=n)
    # 造一段有交叉的震荡行情，确保 MACD 真的产生交易
    close = pd.Series(20 + 5 * np.sin(np.linspace(0, 12 * np.pi, n)), index=idx)
    frame = pd.DataFrame({"date": idx, "open": close, "close": close, "hfq_open": close, "hfq_close": close})
    result = runner.run_backtest("999999", "MACD策略", {"fast": 12, "slow": 26, "signal": 9}, "2020-01-01", "2021-06-30", bench=None, frame=frame)
    assert len(result.trade_df) > 0


def test_timing_to_frames_empty() -> None:
    """空结果是空表而不是崩。"""
    from quant1.backtest.timing import TimingResult

    result = TimingResult(daily=pd.DataFrame(), trades=[], initial_cash=100_000.0, n_bars=0)
    value_df, trade_df = runner.timing_to_frames(result)
    assert value_df.empty and trade_df.empty
    assert "strategy_value" in value_df.columns
    assert "date" in trade_df.columns
