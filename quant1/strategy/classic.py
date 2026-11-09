"""经典技术策略：SMA / DMA / 布林带 / 唐奇安 / MACD。

从旧项目 ``strategy/{SMA,DMA,BOLL,DONCHIAN,MACD}_class.py``（约 520 行）
+ ``strategy/signals.py``（75 行）迁移。

**所有策略共享同一条铁律：信号是「穿越事件」，不是「持仓状态」。**

写成 ``buy = (state == 1)``（「处于均线上方」）会让整段上涨行情**每根 bar
都报一次买入** —— 实测某策略 1420 个 buy 里只有 122 个是真交叉。

两者在通常行情下等价（空仓 + 在均线上方，事后看必然紧跟一次下穿），
**仅有两处会分叉**，且都会凭空多出一个完整回合：

* 回测窗口首根可交易日股价已在均线上方 —— 状态版会立即建仓，
  事件版要等下一次真实交叉；
* 长期停牌复牌后的首根 bar。

实测（2015-01-01 起 / 含 900 日预热 / 8 只股票）：状态版**恒比事件版多
1 个完整回合（2 笔）**，其余成交逐笔一致；但因建仓时点不同，净值差异可达
**−73% ~ +23%**（000676 停牌复牌案例）。

为什么单均线是「状态 + ffill」而不是「直接比较相邻两根」
--------------------------------------------------------
均线策略要处理「价格恰好等于均线」的第三种状态（用 ``np.isclose`` 判，
相对容差 ``1e-5``）。这个状态先 ``ffill`` 继承上一根的明确状态，首行无状态
则填 0 —— 0 既不是「上方」也不是「下方」，所以首根不会凭空触发信号。

布林带/唐奇安用 :func:`breakout_signals`（三态 + 相邻变化），它们的「轨内」
本身就是一态，不需要 ffill。
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

#: 所有策略共同依赖的行情列。
#: 用 tuple 固定顺序，避免 set 的哈希顺序让输出列顺序随进程变化。
OHLC_COLUMNS: tuple[str, ...] = ("date", "open", "close", "hfq_open", "hfq_close")

#: 判定「相等」的相对容差。
TOLERANCE = 1e-5


def prepare_price_frame(frame: pd.DataFrame, *, require_positive_adjusted: bool = True) -> pd.DataFrame:
    """校验并复制策略所需的行情列。

    Args:
        frame: 调用方传入的行情表。
        require_positive_adjusted: 是否要求 ``hfq_open``/``hfq_close`` 严格为正。
            默认 ``True``；DMA 传 ``False`` 以保留历史行为。

    Returns:
        pd.DataFrame: 只含 :data:`OHLC_COLUMNS` 的副本，后续 ``shift``/
        ``rolling`` 不会污染调用方原表。

    Raises:
        ValueError: 缺列，或（开启检查时）复权价出现零/负数。

    Note:
        DMA 历史上不检查复权价非正数 —— 用 ``require_positive_adjusted=False``
        保留该行为，避免一次纯重构顺手改变可接受的输入范围。
    """
    need = set(OHLC_COLUMNS)
    if not need.issubset(frame.columns):
        missing = need - set(frame.columns)
        raise ValueError(f"输入数据缺少必需的列：{missing}")
    out = frame[list(OHLC_COLUMNS)].copy()
    if require_positive_adjusted and (any(out["hfq_open"] <= 0) or any(out["hfq_close"] <= 0)):
        raise ValueError("'hfq_open','hfq_close' 列数据存在零或负数")
    return out


def _require_period(**named: Any) -> None:
    """校验周期类参数为正整数（且快线严格短于慢线）。

    Args:
        **named: 参数名 -> 值。名字含 ``short``/``fast`` 的视为快线，
            含 ``long``/``slow`` 的视为慢线。

    Raises:
        ValueError: 任一周期 <= 0，或快线周期 >= 慢线周期。

    Note:
        **校验必须显式。** 旧项目只有 ``BollBreakout`` 检查参数，
        ``period=0`` 直接进 ``rolling(0)`` —— pandas 会静默返回全 NaN，
        然后 ``dropna`` 把整表清空，表现为「信号表是空的」而不是报错。
        这与「样本不足」在现象上完全一样，排查时看不出是参数问题。

        快慢线顺序也要查：``short >= long`` 时短均线恒在长均线上方
        （或恒下方），策略永不触发，同样表现为「没有信号」。
    """
    for key, value in named.items():
        number = int(value)
        if number <= 0:
            raise ValueError(f"{key} 必须为正整数，收到 {value!r}")
    short_key = next((k for k in named if "short" in k or "fast" in k), None)
    long_key = next((k for k in named if "long" in k or "slow" in k), None)
    if short_key and long_key and int(named[short_key]) >= int(named[long_key]):
        # 消息里用**实际参数名**（``fast``/``short_period``），调用方看报错
        # 就能知道是哪个参数错了，不必回头查签名。
        raise ValueError(f"{short_key} 必须小于 {long_key}（收到 {named[short_key]} >= {named[long_key]}）")


def _two_state_events(state_raw: pd.Series) -> tuple[pd.Series, pd.Series]:
    """把「三态序列」转成穿越事件（用于均线类策略）。

    Args:
        state_raw: ``+1`` 在上方 / ``-1`` 在下方 / ``NaN`` 几乎相等。

    Returns:
        tuple: ``(buy, sell)``。

    Note:
        ``NaN``（几乎相等）先 ``ffill`` 继承上一个明确状态，首行填 0。
        0 既非上方也非下方，所以首根不会凭空触发信号。
    """
    filled = state_raw.ffill().fillna(0)
    buy = (filled == 1) & (filled.shift(1) == -1)
    sell = (filled == -1) & (filled.shift(1) == 1)
    return buy, sell


def breakout_signals(
    price: pd.Series,
    upper: pd.Series,
    lower: pd.Series,
    tolerance: float = TOLERANCE,
) -> tuple[pd.Series, pd.Series]:
    """按「三态 + 相邻状态变化」生成突破事件。

    Args:
        price: 用于比较的当根价格（策略里是 ``pre_close``）。
        upper: 上轨。
        lower: 下轨。
        tolerance: ``np.isclose`` 的相对容差，贴轨视为轨内。

    Returns:
        tuple: ``(buy, sell)``，索引与 ``price`` 一致。

    Note:
        三态：``+1`` 价格在上轨外 / ``-1`` 在下轨外 / ``0`` 轨内（含贴轨）。
        只有状态**进入** ``+1``/``-1`` 的那一根才算买/卖，因此一段持续趋势
        不会每根 bar 都报一次信号。预热后的第一根虽然可能已经在轨外，
        但 ``prev`` 是 NaN，会被 ``prev.notna()`` 挡掉。

        唐奇安与布林带的信号段此前**逐行重复**。两份拷贝一旦只改一份，
        同一段行情在两个策略里会给出不同买卖点，**而且不报错** ——
        回测只会安静地跑出两份不同的收益。
    """
    is_close = np.isclose(price, upper, rtol=tolerance) | np.isclose(price, lower, rtol=tolerance)
    state_above = (price > upper) & (~is_close)
    state_below = (price < lower) & (~is_close)
    state = pd.Series(np.select([state_above, state_below], [1, -1], default=0), index=price.index)
    prev = state.shift(1)
    buy = (state == 1) & (prev != 1) & prev.notna()
    sell = (state == -1) & (prev != -1) & prev.notna()
    return buy, sell


class BaseStrategy:
    """策略基类：统一「准备数据 -> 算指标 -> 出信号」的骨架。

    Args:
        frame: 行情表。
        params: 策略参数。

    Note:
        子类只需实现 :meth:`_signals`，把指标列加到 ``self.df`` 上并返回
        ``(buy, sell)`` 两个布尔序列。
    """

    #: 默认参数（前端下拉框切换策略时用它填初始值）。
    DEFAULT_PARAMS: dict[str, Any] = {}

    def __init__(self, frame: pd.DataFrame, params: dict[str, Any] | None = None) -> None:
        self.df = prepare_price_frame(frame)
        merged = dict(self.DEFAULT_PARAMS)
        if params:
            merged.update(params)
        self.params = merged
        self.signal: pd.DataFrame | None = None

    def generate_signal(self) -> pd.DataFrame:
        """生成交易信号。

        Returns:
            pd.DataFrame: 含 ``buy``/``sell`` 布尔列的信号表（已重置索引）。

        Note:
            ``pre_close`` = ``close.shift(1)``：**所有指标都建在昨收上**。
            用当根 ``close`` 算指标、当根成交就是未来函数。
        """
        self.df["pre_close"] = self.df["close"].shift(1)
        buy, sell = self._signals()
        self.df["buy"] = buy.fillna(False).astype(bool)
        self.df["sell"] = sell.fillna(False).astype(bool)
        self.signal = self.df.reset_index(drop=True)
        return self.signal

    def _signals(self) -> tuple[pd.Series, pd.Series]:
        """子类实现：算指标并返回 ``(buy, sell)``。"""
        raise NotImplementedError

    def n_signals(self) -> dict[str, int]:
        """买/卖信号数量（诊断用）。

        Returns:
            dict: ``{"buy": n, "sell": n}``。

        Note:
            **健康的策略不该有上千个买点。** 如果 ``buy`` 数量接近 bar 数，
            说明信号写成了「状态」而不是「事件」。
        """
        if self.signal is None:
            self.generate_signal()
        assert self.signal is not None
        return {"buy": int(self.signal["buy"].sum()), "sell": int(self.signal["sell"].sum())}


class SMACross(BaseStrategy):
    """单均线策略：收盘上穿均线买入、下穿卖出。

    Args:
        frame: 行情表。
        params: ``{"period": 20}``。
    """

    DEFAULT_PARAMS = {"period": 20}

    def _signals(self) -> tuple[pd.Series, pd.Series]:
        _require_period(period=self.params["period"])
        period = int(self.params["period"])
        col = f"ma{period}"
        self.df[col] = self.df["pre_close"].rolling(window=period).mean()
        self.df = self.df.dropna(subset=[col])
        if self.df.empty:
            return pd.Series(dtype=bool), pd.Series(dtype=bool)
        is_close = np.isclose(self.df["pre_close"], self.df[col], rtol=TOLERANCE)
        above = (self.df["pre_close"] > self.df[col]) & (~is_close)
        below = (~(self.df["pre_close"] > self.df[col])) & (~is_close)
        raw = pd.Series(np.select([above, below], [1, -1], default=np.nan), index=self.df.index)
        return _two_state_events(raw)


class DMACross(BaseStrategy):
    """双均线策略：快线上穿慢线买入、下穿卖出。

    Args:
        frame: 行情表。
        params: ``{"short_period": 2, "long_period": 23}``。

    Note:
        **不做复权价非正数检查** —— 保留旧项目的历史行为，
        避免纯重构顺手改变可接受的输入范围。
    """

    DEFAULT_PARAMS = {"short_period": 2, "long_period": 23}

    def __init__(self, frame: pd.DataFrame, params: dict[str, Any] | None = None) -> None:
        self.df = prepare_price_frame(frame, require_positive_adjusted=False)
        merged = dict(self.DEFAULT_PARAMS)
        if params:
            merged.update(params)
        self.params = merged
        self.signal = None

    def _signals(self) -> tuple[pd.Series, pd.Series]:
        _require_period(short_period=self.params["short_period"], long_period=self.params["long_period"])
        short = int(self.params["short_period"])
        long_ = int(self.params["long_period"])
        short_col, long_col = f"ma{short}", f"ma{long_}"
        self.df[short_col] = self.df["pre_close"].rolling(window=short).mean()
        self.df[long_col] = self.df["pre_close"].rolling(window=long_).mean()
        self.df = self.df.dropna(subset=[long_col])
        if self.df.empty:
            return pd.Series(dtype=bool), pd.Series(dtype=bool)
        is_close = np.isclose(self.df[short_col], self.df[long_col], rtol=TOLERANCE)
        above = (self.df[short_col] > self.df[long_col]) & (~is_close)
        below = (~(self.df[short_col] > self.df[long_col])) & (~is_close)
        raw = pd.Series(np.select([above, below], [1, -1], default=np.nan), index=self.df.index)
        return _two_state_events(raw)


class BollBreakout(BaseStrategy):
    """布林带突破：收盘突破上轨买入、跌破下轨卖出。

    Args:
        frame: 行情表。
        params: ``{"period": 20, "mult": 2.0}``。

    Note:
        **轨道要再错开一根（``basis = pre_close.shift(1)``）。**
        轨道只该由「当根之前」的收盘价决定；用当根 ``pre_close`` 会让
        价格参与自己的均值/标准差，突破判据自我强化。
    """

    DEFAULT_PARAMS = {"period": 20, "mult": 2.0}

    def _signals(self) -> tuple[pd.Series, pd.Series]:
        period = int(self.params["period"])
        if period < 2:
            raise ValueError(f"period 至少为 2（标准差需要两根以上），收到 {period!r}")
        mult = float(self.params.get("mult", 2.0))
        if not mult > 0:
            raise ValueError(f"mult 必须为正数，收到 {mult!r}")
        basis = self.df["pre_close"].shift(1)
        mid = basis.rolling(window=period).mean()
        std = basis.rolling(window=period).std()
        self.df["boll_mid"] = mid
        self.df["boll_upper"] = mid + mult * std
        self.df["boll_lower"] = mid - mult * std
        self.df = self.df.dropna(subset=["boll_upper", "boll_lower"])
        if self.df.empty:
            return pd.Series(dtype=bool), pd.Series(dtype=bool)
        return breakout_signals(self.df["pre_close"], self.df["boll_upper"], self.df["boll_lower"])


class DonchianBreakout(BaseStrategy):
    """唐奇安通道突破：收盘突破 ``period`` 日最高买入、跌破最低卖出。

    Args:
        frame: 行情表。
        params: ``{"period": 20}``。
    """

    DEFAULT_PARAMS = {"period": 20}

    def _signals(self) -> tuple[pd.Series, pd.Series]:
        _require_period(period=self.params["period"])
        period = int(self.params["period"])
        # 用 shift(1) 避免「当根 pre_close 参与自己的最大值」—— 那样任何
        # 上涨日都会 ``pre_close >= max`` 恒真，等于每天报突破。
        self.df["don_upper"] = self.df["pre_close"].rolling(window=period).max().shift(1)
        self.df["don_lower"] = self.df["pre_close"].rolling(window=period).min().shift(1)
        self.df = self.df.dropna(subset=["don_upper", "don_lower"])
        if self.df.empty:
            return pd.Series(dtype=bool), pd.Series(dtype=bool)
        return breakout_signals(self.df["pre_close"], self.df["don_upper"], self.df["don_lower"])


class MACDCross(BaseStrategy):
    """MACD 策略：DIF 上穿 DEA 金叉买入、下穿死叉卖出。

    Args:
        frame: 行情表。
        params: ``{"fast": 12, "slow": 26, "signal": 9}``。

    Note:
        **EMA 序列要再错开一根。** ``close.ewm(span=n)`` 的当根值用到了
        当根收盘价，而这里比的正是当根 ``pre_close``。若不 shift，DIF 与 DEA
        都含当根信息，金叉会被「自己追平自己」提前或推迟 —— 表现成信号偏
        一根，且越靠近收盘的交叉越不确定。这里统一让两条 EMA 建在
        ``pre_close.shift(1)`` 上。

        ``hist``（柱）只作画图参考，**不参与判据** —— 柱由 DIF 与 DEA 相减
        直接得到，再拿它判断一次维度上冗余，还会在两者几乎相等时把一次交叉
        算成两次。
    """

    DEFAULT_PARAMS = {"fast": 12, "slow": 26, "signal": 9}

    def _signals(self) -> tuple[pd.Series, pd.Series]:
        _require_period(fast=self.params["fast"], slow=self.params["slow"], signal=self.params["signal"])
        fast = int(self.params["fast"])
        slow = int(self.params["slow"])
        signal_n = int(self.params["signal"])
        if fast < 1 or slow < 1 or signal_n < 1:
            raise ValueError(f"fast/slow/signal 都必须是正整数，收到 {fast}/{slow}/{signal_n}")

        if fast >= slow:
            # 快线不短于慢线时 DIF 恒为负，金叉几乎没有意义 ——
            # 与其画一张看不懂的图，不如在这里说清楚。
            raise ValueError(f"fast 必须小于 slow，收到 fast={fast} slow={slow}")

        # 再 shift 一根：EMA 只由「当根之前」的收盘价决定
        basis = self.df["pre_close"].shift(1)
        ema_fast = basis.ewm(span=fast, adjust=False).mean()
        ema_slow = basis.ewm(span=slow, adjust=False).mean()
        dif = ema_fast - ema_slow
        dea = dif.ewm(span=signal_n, adjust=False).mean()

        self.df["macd"] = dif
        self.df["signal"] = dea
        self.df["hist"] = dif - dea

        # 裁剪预热窗口：macd/signal 的 NaN 会一路污染到信号判据。
        # **dropna 之后再取 dif/dea**，否则它们还是 400 长度而 self.df 已 398 行。
        self.df = self.df.dropna(subset=["macd", "signal"])
        if self.df.empty:
            return pd.Series(dtype=bool), pd.Series(dtype=bool)
        clean_dif = self.df["macd"]
        clean_dea = self.df["signal"]

        is_close = np.isclose(clean_dif, clean_dea, rtol=TOLERANCE)
        above = (clean_dif > clean_dea) & (~is_close)
        below = (~(clean_dif > clean_dea)) & (~is_close)
        raw = pd.Series(np.select([above, below], [1, -1], default=np.nan), index=self.df.index)
        return _two_state_events(raw)


#: 策略注册表：名字 -> 类。
STRATEGIES: dict[str, type] = {
    "sma": SMACross,
    "dma": DMACross,
    "boll": BollBreakout,
    "donchian": DonchianBreakout,
    "macd": MACDCross,
}


def get(name: str) -> type:
    """按名字取策略类。

    Args:
        name: ``sma``/``dma``/``boll``/``donchian``/``macd``。

    Returns:
        type: 策略类。

    Raises:
        KeyError: 名字不存在，附带可用列表。
    """
    key = str(name).strip().lower()
    if key not in STRATEGIES:
        raise KeyError(f"未知策略 {name!r}；可用：{sorted(STRATEGIES)}")
    return STRATEGIES[key]


__all__ = [
    "OHLC_COLUMNS",
    "STRATEGIES",
    "TOLERANCE",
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
