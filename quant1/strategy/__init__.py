"""策略层：经典技术策略（事件语义）+ 执行编排 + 批量扫描。"""

from quant1.strategy import examples, multi, runner
from quant1.strategy.classic import (
    STRATEGIES,
    BaseStrategy,
    BollBreakout,
    DMACross,
    DonchianBreakout,
    MACDCross,
    SMACross,
    breakout_signals,
    get,
    prepare_price_frame,
)
from quant1.strategy.etf_backtest import EtfBacktestResult, run_etf_timing
from quant1.strategy.etf_timing import (
    DEFAULT_CODE,
    DEFAULT_PERIOD,
    build_signal_frame,
    current_signal,
    ma_state_signal,
)
from quant1.strategy.runner import (
    BacktestResult,
    available_strategies,
    build_param_grid,
    events_to_position,
    register_strategy,
    run_backtest,
    run_grid_search,
    save_outputs,
    strategy_id,
    warmup_start_date,
)

__all__ = [
    "DEFAULT_CODE",
    "DEFAULT_PERIOD",
    "STRATEGIES",
    "BacktestResult",
    "EtfBacktestResult",
    "available_strategies",
    "build_param_grid",
    "build_signal_frame",
    "current_signal",
    "events_to_position",
    "examples",
    "ma_state_signal",
    "multi",
    "register_strategy",
    "run_backtest",
    "run_etf_timing",
    "run_grid_search",
    "runner",
    "save_outputs",
    "strategy_id",
    "warmup_start_date",
    "BaseStrategy",
    "BollBreakout",
    "DMACross",
    "DonchianBreakout",
    "MACDCross",
    "SMACross",
    "breakout_signals",
    "get",
    "prepare_price_frame",
]
