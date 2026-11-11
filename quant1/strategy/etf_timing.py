"""ETF 单标的择时策略：状态式均线信号（与实盘口径一致）。

为什么与 :mod:`quant1.strategy.classic` 的经典策略分开
------------------------------------------------------
经典策略（``SMACross`` 等）输出的是**穿越事件**，且指标建在
``pre_close = close.shift(1)`` 上。这套语义对**股票**是对的，但对**ETF
择时**有两个问题：

1. **事件版 vs 状态版的差异是真实的。** ``SMACross`` 用
   ``_two_state_events`` 把「连续在均线上方」压成一次买入事件；本模块
   用**状态**（在均线上方 = 持有）。两者在首次建仓时点与持仓推进上会分叉，
   实测净值差异可达 −73% ~ +23%（旧项目 000676 停牌复牌案例）。
   ETF 择时是「满仓进 / 满仓出」的二态策略，**状态语义更贴切**：
   信号就是「现在该不该持有」，不存在「事件」与「状态」的转换损耗。

2. **指标基准不同。** 经典策略用**昨收**建指标（``pre_close``），本模块
   用**当根收盘**建信号，执行在**下一根开盘**（``lag=1``）。
   两种都是合法的 T+1 语义，但**必须显式声明**，不能混用 ——
   混用就是 lag=2，每笔成交都晚一天。

口径（与研究阶段验证过的完全一致）
-----------------------------------
* **信号序列**：``total_close``（总收益收盘指数，已含分红再投资与份额折算校正）。
  用不复权价算均线会把除息跳空当成真实下跌。
* **信号**：``total_close > MA_n(total_close)`` → 目标仓位 1，否则 0。
* **执行**：T 日收盘产生信号，**T+1 开盘**成交（``lag=1``）。
* **收益**：开→开复利，``pos_T`` 覆盖 ``open_T → open_{T+1}``。
* **成本**：见 :func:`quant1.config.etf_cost_profile`。

为什么 MA(44) 而不是 argmax
---------------------------
对 159901 深证100ETF 的完整扫描（n=3..250）：

* 2013+ argmax = **44**、2016+ argmax = **44**、2018+ 最优也是 **44**；
* 邻域 n∈[34,54] 全为正（2013+ 最低 0.299、2016+ 最低 0.215）；
* 走前验证（每年用过去 5 年重选 n）夏普只有 **0.147~0.352**，
  明显跑输**固定 n=44** 的 **0.560**。

最后一条是关键：**逐年重选参数是在制造噪声**。参数必须一次定死。
"""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

#: 默认均线周期。**来自实盘级扫描的四个窗口共识**（2013+/2016+/2018+ argmax
#: 全部落在 44），不是单点拟合。
DEFAULT_PERIOD = 44

#: 默认标的：深证100ETF易方达。
#:
#: **选它的理由（实测，2026-11-10）**：
#:
#: ==============  ==========  ===========  ============  ==========
#: ETF             corr       跟踪误差      日成交额      MA44 夏普
#: ==============  ==========  ===========  ============  ==========
#: 159901 深证100   0.983      +1.14%       1.54 亿       **0.666**
#: 510500 中证500   0.976      +1.08%       9.23 亿       0.261
#: 512500 中证500   0.958      +0.90%       1.44 亿       0.106
#: ==============  ==========  ===========  ============  ==========
#:
#: 深证成指 ETF(159943) 日成交额只有 **142 万** —— 回测夏普再漂亮也执行不了。
DEFAULT_CODE = "159901"

#: 策略输出的列。
SIGNAL_COLUMNS = ("date", "signal", "ma", "total_close")


def ma_state_signal(total_close: pd.Series, period: int) -> pd.Series:
    """状态式单均线信号（``1`` = 持有，``0`` = 空仓）。

    Args:
        total_close: 总收益收盘价序列（已含分红再投资与份额折算校正）。
        period: 均线周期。

    Returns:
        pd.Series: 与输入等长的 0/1 序列；前 ``period`` 个为 0（预热不足）。

    Raises:
        ValueError: ``period`` 不是正整数。

    Note:
        **贴线视为「不持有」**（严格大于才算持有）。用 ``>`` 而不是 ``>=``，
        这样在均线上的那天不加仓 —— 与 :mod:`quant1.strategy.classic` 的
        ``np.isclose`` 三态处理方向一致（贴轨时继承上一状态），但这里
        更简单：贴线时 ``>`` 为假 = 空仓，下一根会重新判断。

        **预热段填 0 而不是 NaN。** 引擎的信号列只接受 0/1，NaN 会被
        ``fillna(0)`` 静默变成空仓 —— 与其让引擎猜，不如显式说明「这里没有
        足够数据，所以空仓」。
    """
    if int(period) <= 0:
        raise ValueError(f"period 必须为正整数，收到 {period!r}")
    period = int(period)
    ma = total_close.rolling(period).mean()
    signal = (total_close > ma).astype(int)
    signal[ma.isna()] = 0
    return signal


def build_signal_frame(quotes: pd.DataFrame, period: int = DEFAULT_PERIOD) -> pd.DataFrame:
    """从 ETF 行情表构造信号表。

    Args:
        quotes: :func:`quant1.data.etf_quote.load_etf_quote` 的输出，
            含 ``total_close``（或 ``hfq_close``）。
        period: 均线周期。

    Returns:
        pd.DataFrame: 列 ``date``/``signal``/``ma``/``total_close``。

    Raises:
        ValueError: 行情表缺总收益价格列，或没有 ``date``。

    Note:
        **优先用 ``total_close``，退化到 ``hfq_close``。**
        ``total_close`` 已归一到 1.0 起点的总收益指数，是信号序列的正解；
        ``hfq_close`` 是同源的绝对值版本，用它算均线等价但基准点不同。

        **不做 warmup 裁剪。** 裁剪由调用方按回测区间做 ——
        :func:`quant1.strategy.runner.run_backtest` 的约定是「信号算完再截
        区间」，裁在这里会让同一份数据在不同入口给出不同首批信号。
    """
    if "date" not in quotes.columns and quotes.index.name == "date":
        quotes = quotes.reset_index()
    if "date" not in quotes.columns:
        raise ValueError("行情表缺 date 列")
    if "total_close" in quotes.columns:
        series = quotes["total_close"]
    elif "hfq_close" in quotes.columns:
        series = quotes["hfq_close"]
    else:
        raise ValueError("行情表缺 total_close / hfq_close 列，无法构造信号")

    out = pd.DataFrame({"date": pd.to_datetime(quotes["date"])})
    out["total_close"] = pd.to_numeric(series, errors="coerce").to_numpy()
    out["ma"] = out["total_close"].rolling(int(period)).mean()
    out["signal"] = ma_state_signal(out["total_close"], period)
    return out[["date", "signal", "ma", "total_close"]]


def current_signal(quotes: pd.DataFrame, period: int = DEFAULT_PERIOD) -> dict[str, Any]:
    """读出**当前**信号状态（用于「今天该不该买」）。

    Args:
        quotes: ETF 行情表。
        period: 均线周期。

    Returns:
        dict: ``signal``（1/0）/``state``（"持有"/"空仓"）/``last_date``/
        ``close``/``ma``/``distance_pct``（收盘价相对均线的百分比）/
        ``changed_on``（上次状态翻转日期）/``n_bars``。

    Note:
        **``changed_on`` 是「上次翻转日期」而不是「建议下单日」。**
        信号在 T 日收盘后才知道，T+1 开盘才成交 —— 所以若 ``changed_on``
        就是最后一个交易日，说明**下一个交易日**才需要动手。
    """
    frame = build_signal_frame(quotes, period)
    if frame.empty:
        raise ValueError("行情表为空")
    sig = frame["signal"]
    last = int(sig.iloc[-1])
    flip = sig.ne(sig.shift()) & sig.shift().notna()
    changed = frame.loc[flip, "date"]
    close = float(frame["total_close"].iloc[-1])
    ma = float(frame["ma"].iloc[-1])
    return {
        "period": int(period),
        "n_bars": len(frame),
        "last_date": frame["date"].iloc[-1],
        "signal": last,
        "state": "持有" if last else "空仓",
        "close": close,
        "ma": ma,
        "distance_pct": (close / ma - 1.0) if ma > 0 else float("nan"),
        "changed_on": changed.iloc[-1] if len(changed) else None,
    }


__all__ = [
    "DEFAULT_CODE",
    "DEFAULT_PERIOD",
    "SIGNAL_COLUMNS",
    "build_signal_frame",
    "current_signal",
    "ma_state_signal",
]
