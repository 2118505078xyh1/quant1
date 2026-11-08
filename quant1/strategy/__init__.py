"""策略层：经典技术策略（事件语义，非持仓状态）。"""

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

__all__ = [
    "STRATEGIES",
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
