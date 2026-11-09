"""核心数据类型 —— 全部用 ``dataclass(frozen=True)``。

为什么冻结
----------
订单、成交、拒绝理由这些对象**一旦产生就不该被修改**。旧项目里
``g["cash"]``、``remain_hold`` 这类可变状态散落在引擎循环里，改一处不知道
影响了谁。冻结对象强制「产生新对象」而不是「就地改」，代价是偶尔要复制，
收益是可推理。

学自 rqalpha 的 ``Order``/``Trade``/``RejectReason``：**拒绝必须有原因**。
旧引擎遇到买不起、涨停、停牌时**静默跳过** —— 5 万本金下净值恒为 1
却看不到任何提示，这是最危险的失败模式。
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    pass


class OrderSide(enum.Enum):
    """买卖方向。"""

    BUY = "buy"
    SELL = "sell"


class RejectReason(enum.Enum):
    """订单被拒绝/未成交的原因。

    Note:
        **每一种都必须能在回测结束时统计出来。** 旧项目买不起一手时静默跳过，
        导致「5 万本金下净值全 0」这种结果看起来像「策略没信号」。
        有了这个枚举，回测结束会打印「未成交 1234 笔：其中 98% 是资金不足」
        —— 一眼看到问题。
    """

    OK = "ok"
    NO_PRICE = "no_price"  # 停牌 / 无当日价格
    LIMIT_UP = "limit_up"  # 涨停买不进
    LIMIT_DOWN = "limit_down"  # 跌停卖不出
    SUSPENDED = "suspended"  # 停牌
    NOT_ENOUGH_CASH = "not_enough_cash"  # 连一手都买不起
    BELOW_LOT = "below_lot"  # 分配到的预算不足一手
    VOLUME_LIMIT = "volume_limit"  # 超过成交量上限（滑点/冲击建模）
    LISTED_TOO_SHORT = "listed_too_short"  # 上市不足 N 日
    DELISTED = "delisted"  # 已退市


@dataclass(frozen=True)
class CostProfile:
    """交易成本档。

    Args:
        name: 档位名，报告里要打印。
        buy: 买入费率（小数）。
        sell: 卖出费率（含印花税）。
        min_commission: 单笔最低佣金（元）。**免五填 0**。
        slippage: 滑点率（单边，小数）。按成交价比例施加。
        impact_coeff: 市场冲击系数（学 qlib 的 ``impact_cost``）。按
            ``impact_coeff * (成交额 / 当日成交额) ** 2`` 施加额外交价。
            **默认 0，即保持历史结果不变。** 详见 :meth:`impact`。

    Note:
        实测同一 A 股策略（年换手 23x）在「万三+最低5元」下年成本 2.53%、
        在「万一免五」下 0.57% —— 净收益差 **1.96pp**，足以让「能不能做」
        的结论翻转。所以成本**必须显式声明**，没有默认值。
    """

    name: str
    buy: float
    sell: float
    min_commission: float = 0.0
    slippage: float = 0.0
    impact_coeff: float = 0.0

    def __post_init__(self) -> None:
        for f in ("buy", "sell", "min_commission", "slippage", "impact_coeff"):
            v = getattr(self, f)
            if v < 0:
                raise ValueError(f"CostProfile.{f} 不能为负：{v}")

    def impact(self, amount: float, day_turnover: float) -> float:
        """算市场冲击成本率（学 qlib 的 ``impact_cost``）。

        Args:
            amount: 本笔成交金额（元）。
            day_turnover: 该标的**当日总成交额**（元），即 ``volume * price``。

        Returns:
            float: 冲击成本率（小数）。``impact_coeff=0`` 或参数无效时返回 0。

        Note:
            **固定滑点是线性的，冲击成本是二次的** —— 这是关键区别：

            * 固定滑点：买 1 万和买 1000 万，单位成本一样；
            * 冲击成本：``coeff * (amount / day_turnover) ** 2``，
              占当日成交额 10% 时成本是占 1% 时的 **100 倍**。

            为什么必须用二次：流动性是有价格的。吃掉当日成交额的 1%
            几乎不留痕迹，吃掉 30% 会把价格推走很远。线性模型
            会系统性**高估高换手策略的容量** —— 这在实际下单时表现为
            「回测能成交、实盘滑点吃掉全部收益」。

            参考值：qlib 的 ``impact_cost`` 默认 **0.1**。但这个数依赖
            标的流动性，小盘股应显著更高。**在没有实测标定前不要当真实
            成本用** —— 它的价值是「按容量给出成本梯度」，用于回答
            「这个策略能做多大」，而不是「精确成本是多少」。

            ``day_turnover <= 0`` 返回 0 而不是 ``inf``：停牌/无成交时
            本来就不该成交（由 :meth:`Exchange.volume_cap` 拦），
            在这里返回 ``inf`` 会让上层算出一笔价格无穷大的成交。
        """
        if self.impact_coeff <= 0 or day_turnover <= 0 or amount <= 0:
            return 0.0
        participation = amount / day_turnover
        return float(self.impact_coeff * participation * participation)

    def commission(self, amount: float, side: OrderSide) -> float:
        """算一笔成交的佣金。

        Args:
            amount: 成交金额（元）。
            side: 买卖方向。

        Returns:
            float: 佣金（元），含最低佣金约束。

        Note:
            最低佣金对小资金是**致命**的：5 万本金买 5000 元时，
            万三的名义费率是 0.03%，但有 5 元下限 ->
            实际 0.10%，是名义的 3.3 倍。
        """
        rate = self.buy if side is OrderSide.BUY else self.sell
        return max(float(amount) * rate, self.min_commission)

    def impact_cost(self, amount: float, volume: float, price: float) -> float:
        """算一笔成交的冲击成本（元）。

        Args:
            amount: 成交金额（元）。
            volume: 当日成交量（股）。
            price: 成交价。

        Returns:
            float: 冲击成本（元）。``impact_coeff <= 0``、成交量/价格无效时返回 0。

        Note:
            与 :meth:`impact` 的区别：``impact`` 返回**成本率**（直接加进
            滑点），本方法返回**金额**（用于 ``Trade.impact`` 归因）。
            两者是同一模型的不同表达，**不要同时计入现金**。
        """
        return float(amount) * self.impact(amount, float(volume) * float(price))


@dataclass(frozen=True)
class ExchangeRule:
    """交易规则 —— 学自 rqalpha 的 ``Exchange``。

    Args:
        lot_size: 一手股数。
        limit_pct: 涨跌停幅度（0.10 主板 / 0.20 创业板科创板 / None 无限制）。
        volume_limit_pct: 单日可成交占当日总成交量的比例（``None`` 不限）。
            学自 rqalpha 的 ``volume_limit`` —— 旧项目完全没有这个概念，
            所以「top1% 年化 37%」这种流动性幻觉在回测里看不出来。
        min_listed_days: 上市至少多少交易日才可交易（次新股规避）。
        t_plus_one: 是否 T+1（A 股股票是，ETF 部分是）。

    Note:
        **``volume_limit_pct`` 是旧项目最大的结构缺失。** 旧项目实测
        top1% 策略年化 37.37%，加上「当日成交额 ≥1000万」过滤后崩到 3.16%
        （衰减 91.5%）—— 但那个过滤是**事后**加上去的。正确做法是在撮合时
        就限制成交量，这样容量问题**在回测里自然显现**。
    """

    lot_size: int = 100
    limit_pct: float | None = 0.10
    volume_limit_pct: float | None = None
    min_listed_days: int = 0
    t_plus_one: bool = True

    def __post_init__(self) -> None:
        if self.lot_size <= 0:
            raise ValueError(f"lot_size 必须为正：{self.lot_size}")
        if self.limit_pct is not None and not (0 < self.limit_pct < 1):
            raise ValueError(f"limit_pct 必须在 (0,1)：{self.limit_pct}")
        if self.volume_limit_pct is not None and not (0 < self.volume_limit_pct <= 1):
            raise ValueError(f"volume_limit_pct 必须在 (0,1]：{self.volume_limit_pct}")

    def price_limit(self, prev_close: float, side: OrderSide) -> float:
        """算涨跌停价。

        Args:
            prev_close: 前收盘价。
            side: 买用涨停、卖用跌停。

        Returns:
            float: 限价；``limit_pct`` 为 ``None`` 时返回 ``inf``。
        """
        if self.limit_pct is None:
            return float("inf") if side is OrderSide.BUY else 0.0
        if side is OrderSide.BUY:
            return float(prev_close) * (1.0 + self.limit_pct)
        return float(prev_close) * (1.0 - self.limit_pct)


@dataclass(frozen=True)
class Trade:
    """一笔成交。

    Attributes:
        impact: 冲击成本（元）。**仅用于归因** —— 冲击已通过成交价体现，
            ``amount`` 里已经包含它，不能再从现金里扣一次。默认 0。
        day_turnover: 标的当日成交额（元，``成交量 × 成交价``）。默认 0，
            表示未采集。**只用于容量研究**，不参与撮合计算。
    """

    date: object
    code: str
    side: OrderSide
    shares: int
    price: float
    amount: float
    commission: float
    impact: float = 0.0
    day_turnover: float = 0.0

    @property
    def participation(self) -> float:
        """本笔成交占标的当日成交额的比例；成交额未知时返回 ``nan``。"""
        if self.day_turnover <= 0:
            return float("nan")
        return float(self.amount) / float(self.day_turnover)

    @property
    def total_cost(self) -> float:
        """含佣金的总现金流出（买入）。冲击已含在 ``amount`` 中。"""
        return self.amount + self.commission


@dataclass(frozen=True)
class HoldResult:
    """一次调仓尝试的结果 —— 学自 rqalpha 的「拒绝必须有原因」。

    Args:
        bought: ``{code: 股数}`` 实际买入。
        rejected: ``{code: RejectReason}`` 未成交及其原因。
        cash_left: 剩余现金。
        n_affordable: 预算够买一手的标的数（用于诊断小资金问题）。

    Note:
        ``n_affordable`` 是专门为「小资金」加的诊断字段：旧项目 5 万本金下
        整组买不进却不报错。有了这个字段，报告能直接说
        「本组 15 只标的，只有 2 只的预算够买一手」。
    """

    bought: dict = field(default_factory=dict)
    rejected: dict = field(default_factory=dict)
    cash_left: float = 0.0
    n_affordable: int = 0

    @property
    def n_bought(self) -> int:
        """实际买到的标的数。"""
        return len(self.bought)

    def rejection_summary(self) -> dict:
        """按原因归类未成交数量。"""
        out: dict = {}
        for reason in self.rejected.values():
            out[reason.value] = out.get(reason.value, 0) + 1
        return out


__all__ = [
    "CostProfile",
    "ExchangeRule",
    "HoldResult",
    "OrderSide",
    "RejectReason",
    "Trade",
]
