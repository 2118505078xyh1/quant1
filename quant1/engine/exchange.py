"""撮合引擎 —— 学自 rqalpha 的 ``Exchange`` + 七步撮合 + ``volume_limit``。

旧项目最大的结构缺失
--------------------
旧引擎的买入是「按预算买，买不起就跳过」。它**没有**：

* 成交量限制 —— 实测 top1% 策略年化 37.37%，加「成交额≥1000万」过滤后
  崩到 3.16%（衰减 91.5%）。那个过滤是**事后**加的，因为撮合时没建模；
* 滑点 —— 假设总能以开盘价成交；
* 拒绝原因 —— 买不起就静默跳过（5 万本金下净值恒为 1，看不出问题）。

本项目把这三样都做成**撮合时的硬约束**，所以容量问题在回测里自然显现，
不需要事后补过滤。

七步撮合（学 rqalpha 的 ``BaseMatcher.match``）
-----------------------------------------------
1. 取成交基准价（开盘价）
2. 涨跌停检查
3. 停牌/无价检查
4. **成交量上限**（本项目的关键补充）
5. 滑点调整
6. 整手取整 + 资金约束
7. 记录成交 / 记录拒绝原因
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from quant1.core.types import (
    CostProfile,
    ExchangeRule,
    HoldResult,
    OrderSide,
    RejectReason,
    Trade,
)

if TYPE_CHECKING:  # pragma: no cover
    pass

logger = logging.getLogger(__name__)


class Exchange:
    """撮合器 —— 把「下单意图」变成「实际成交」或「带原因的拒绝」。

    Args:
        rule: 交易规则（整手/涨跌停/成交量上限）。
        cost: 成本档。

    Note:
        本类**无状态**：所有方法都是纯函数式的，输入当日市场数据，
        输出成交与拒绝。旧引擎的 ``g["cash"]``/``remain_hold`` 可变状态
        散在循环里，是本项目刻意避免的。
    """

    def __init__(self, rule: ExchangeRule, cost: CostProfile) -> None:
        """保存规则与成本。"""
        self.rule = rule
        self.cost = cost

    # -- 可成交性检查 ------------------------------------------------------

    def tradable(
        self,
        price: float,
        prev_close: float,
        volume: float,
        side: OrderSide,
        listed_days: int = 999,
        impact_amount: float = 0.0,
    ) -> tuple[bool, RejectReason, float]:
        """检查标的是否可交易（对应七步的 2~5 步）。

        Args:
            price: 拟成交价（开盘价）。
            prev_close: 前收盘价。
            volume: 当日成交量（股）。
            side: 方向。
            listed_days: 已上市交易日数。
            impact_amount: 本笔成交金额（元）。仅用于市场冲击建模，
                ``0`` 表示不建模（默认，行为与只有滑点完全一致）。

        Returns:
            tuple: ``(可交易, 拒绝原因, 滑点后价格)``。

        Note:
            涨跌停判定用「成交价是否触及限价」，而不是「涨跌幅是否超过
            阈值」—— 前者能处理「一字板」这种极端情况。
        """
        import math

        if not (math.isfinite(price) and price > 0):
            return False, RejectReason.NO_PRICE, price
        if listed_days < self.rule.min_listed_days:
            return False, RejectReason.LISTED_TOO_SHORT, price
        if self.rule.limit_pct is not None and math.isfinite(prev_close) and prev_close > 0:
            limit = self.rule.price_limit(prev_close, side)
            if side is OrderSide.BUY and price >= limit - 1e-9:
                return False, RejectReason.LIMIT_UP, price
            if side is OrderSide.SELL and price <= limit + 1e-9:
                return False, RejectReason.LIMIT_DOWN, price

        # 冲击按「本次卖出的金额 / 当日成交额」施加。amount 由调用方传
        # （卖出时是持仓市值），未传则不建模冲击。
        day_turnover = float(volume) * price if price == price else 0.0
        slipped = self.apply_slippage(price, side, amount=impact_amount, day_turnover=day_turnover, prev_close=prev_close)
        return True, RejectReason.OK, slipped

    def apply_slippage(
        self,
        price: float,
        side: OrderSide,
        amount: float = 0.0,
        day_turnover: float = 0.0,
        prev_close: float = float("nan"),
    ) -> float:
        """施加滑点 + 市场冲击（学 rqalpha 的 ``PriceRatioSlippage`` + qlib 的 ``impact_cost``）。

        Args:
            price: 原始成交价。
            side: 买加价、卖减价。
            amount: 本笔成交金额（元）。``0`` 表示不计算冲击。
            day_turnover: 标的当日总成交额（元）。
            prev_close: 前收盘价。有效时把滑点后价格**夹回涨跌停板内**；
                无效（NaN/非正）或 ``limit_pct=None`` 时不夹。

        Returns:
            float: 调整后价格，且被涨跌停夹住。

        Note:
            滑点与冲击**相加**（都表达为价格比例）：

            * 滑点 ``cost.slippage``：线性，与规模无关；
            * 冲击 ``cost.impact(...)``：二次，与占成交额比例平方成正比。

            默认 ``impact_coeff=0``，此时行为与只有滑点**完全一致** ——
            不改变任何历史回测结果。

            **必须夹回涨跌停板内。** 二次冲击是外推模型：低量日
            ``amount/day_turnover`` 可以远大于 1（想买的比全日成交量还多），
            不夹会成交出荒谬价格 —— 实测 159943 深证成指 ETF 2016-09-30
            （当日仅 2178 股成交）按预算外推出的买价是市价的 **70 倍**
            （~21 元的 bar 成交在 1519 元），单日把净值打穿。夹到涨停价
            意味着「这笔单把价格推到板上了」—— 真实市场里这正是极限。
        """
        import math

        rate = self.cost.slippage + self.cost.impact(amount, day_turnover)
        if rate <= 0:
            return price
        adj = price * (1.0 + rate) if side is OrderSide.BUY else price * (1.0 - rate)
        adj = max(adj, 1e-6)
        if self.rule.limit_pct is not None and math.isfinite(prev_close) and prev_close > 0:
            limit = self.rule.price_limit(prev_close, side)
            adj = min(adj, limit) if side is OrderSide.BUY else max(adj, limit)
        return adj

    def trade_impact(self, shares: int, price: float, volume: float) -> float:
        """算一笔成交的冲击成本金额（元）。

        Args:
            shares: 成交股数。
            price: 原始成交价（未含滑点）。
            volume: 当日成交量（股）。

        Returns:
            float: 冲击成本金额。**只用于归因** —— 冲击已经通过
            :meth:`apply_slippage` 体现在成交价里，不能再从现金扣一次。
        """
        amount = float(shares) * float(price)
        return self.cost.impact_cost(amount, volume, price)

    # -- 成交量上限（本项目关键补充）--------------------------------------

    def volume_cap(self, volume: float, filled_today: float = 0.0) -> float:
        """算当日还能成交多少股。

        Args:
            volume: 当日总成交量（股）。
            filled_today: 本标的当日已成交量（股）。

        Returns:
            float: 可继续成交的股数；``inf`` 表示不限。

        Note:
            **这是旧项目缺的那一块。** 学自 rqalpha 的
            ``_get_liquidity_limited_fill``：``volume * volume_percent``
            就是单日上限。有了它，「top1% 年化 37%」这种容量幻觉
            **在回测里就会自然衰减**，不需要事后加成交额过滤。

            实测参考（旧项目）：top1%（约 24 只）在无流动性约束下年化 37.37%，
            加成交额门槛后 3.16%。``volume_limit_pct`` 设 0.05（5%）
            就会产生类似的衰减。
        """
        import math

        if self.rule.volume_limit_pct is None:
            return float("inf")
        if not (math.isfinite(volume) and volume > 0):
            return 0.0
        return max(0.0, float(volume) * self.rule.volume_limit_pct - float(filled_today))

    # -- 下单 --------------------------------------------------------------

    def size_order(self, budget: float, price: float, reserve_ratio: float = 0.0) -> int:
        """把预算换成股数（整手）。

        Args:
            budget: 可用预算（**已按目标仓位算好**）。
            price: 成交价。
            reserve_ratio: 额外留白的比例。**默认 0** —— 调用方通常已经
                自己按 ``cash_usage`` 算过预算，这里再留白就是乘两次。

        Returns:
            int: 股数，``lot_size`` 的整数倍；买不起返回 0。

        Note:
            学自 rqalpha 的 ``round_amount_by_trade_unit``。取整用
            ``int(x/lot)*lot`` 而不是 ``floor`` —— 与旧项目保持一致。

            **``reserve_ratio`` 默认改成 0，是本轮修的一个真实 bug。**
            旧实现硬编码 ``budget * 0.98``，而 ``run_timing`` 把
            ``cash_usage``（也默认 0.98）乘在预算上，结果是 ``0.98² = 0.9604``。
            实测 601898 / DMA 2-23 / 2020-2024 首笔买 180800 股，
            而旧项目（单次 0.98）是 184500 股 —— 每笔都少买 2%，
            累计把年化从 2.68% 拖到 2.71% 之外的偏差全落在现金闲置上。

            多标的回填场景（``allow_refill=True``）应显式传 0.98 —— 那里的
            预算来自「目标金额」，没有经过 cash_usage。
        """
        import math

        lot = self.rule.lot_size
        if not (math.isfinite(price) and price > 0) or budget <= 0:
            return 0
        usable = float(budget) * (1.0 - min(max(float(reserve_ratio), 0.0), 1.0))
        lots = int(usable / (price * lot))
        return max(0, lots) * lot

    def buy(
        self,
        intent: dict[str, float],
        prices: dict[str, float],
        prev_closes: dict[str, float],
        volumes: dict[str, float],
        cash: float,
        listed_days: dict[str, int] | None = None,
        allow_refill: bool = True,
        absolute_budget: bool = False,
        reserve_ratio: float = 0.02,
    ) -> tuple[list[Trade], HoldResult]:
        """按目标金额下单买入。

        Args:
            intent: ``{code: 目标金额}``。
            prices: ``{code: 成交价}``。
            prev_closes: ``{code: 前收}``。
            volumes: ``{code: 当日成交量}``。
            cash: 可用现金。
            listed_days: ``{code: 上市天数}``。
            allow_refill: 是否启用阶段 2（余钱回填）。
            absolute_budget: ``intent`` 的数值是**绝对金额**（``True``）还是
                **相对权重**（``False``，默认）。
            reserve_ratio: 手数取整时额外留白的比例。**默认 0.02**（历史行为）。
                单标的择时的调用方已按 ``cash_usage`` 算过预算，应传 ``0`` ——
                否则 ``cash_usage=0.98`` × ``reserve=0.98`` = 实际只用 96%。

        Returns:
            tuple: ``(成交列表, 结果)``。

        Note:
            两阶段（学自旧项目修 ``calc_buy_sizes`` 的教训）：

            1. **按预算分配并淘汰**：可交易且买得起一手的标的成交，
               买不起的退出；
            2. **余钱回填**：剩余现金按「预算缺口最大且买得起一手」的顺序
               每次加一手。

            没有阶段 2 时，小资金会大笔闲置 —— 旧项目 5 万本金下
            整组买不进、净值恒为 1。

            **但 ``allow_refill=False`` 必须能关掉阶段 2。** 单标的择时
            场景下「余钱回填」会把 ``cash_usage``（仓位比例）完全抵消：
            实测 ``cash_usage=0.5`` 时仍买入 98% 仓位。因为阶段 2 会
            「超预算再补一手」直到现金用尽 —— 那是为多标的避免闲置设计的，
            对单标的择时是错的（择时的仓位本身就是信号的一部分）。
        """
        from quant1.core.types import Trade as _Trade

        trades: list[Trade] = []
        rejected: dict[str, RejectReason] = {}
        spent = 0.0
        filled: dict[str, float] = {}
        listed_days = listed_days or {}

        # --- 阶段 1：按预算买 ---
        budgets: dict[str, float] = {}
        for code, target in intent.items():
            px = prices.get(code, float("nan"))
            ok, reason, slipped = self.tradable(
                px, prev_closes.get(code, float("nan")), volumes.get(code, 0.0), OrderSide.BUY, listed_days.get(code, 999)
            )
            if not ok:
                rejected[code] = reason
                continue
            lot_cost = slipped * self.rule.lot_size
            if target < lot_cost:
                rejected[code] = RejectReason.BELOW_LOT
                continue
            budgets[code] = float(target)
            filled[code] = 0.0

        n_affordable = len(budgets)
        if not budgets:
            return trades, HoldResult(rejected=rejected, cash_left=cash, n_affordable=0)

        # 预算的两种语义：
        #   absolute_budget=False（默认，选股场景）：intent 是相对权重，
        #       按 cash × (budget / total) 分配 —— 仓位比例由权重决定。
        #   absolute_budget=True（单标的择时）：intent 就是「最多花多少钱」，
        #       不再归一化。**否则 cash_usage=0.5 会被归一化回 100%**：
        #       实测传 budget=50000、cash=100000、只有一只标的时
        #       budget/total=1.0，买入 98% 仓位，cash_usage 完全失效。
        total_budget = sum(budgets.values())
        for code in list(budgets):
            share = budgets[code] if absolute_budget else cash * (budgets[code] / total_budget)
            # 冲击需要「本笔金额 / 当日成交额」，但金额要等定了股数才知道。
            # 先按「计划的 share」定一个初价 —— 用来算股数与封顶；
            # 若发生任何约束（成交量上限/资金），再用**封顶后的真实
            # 成交额**重定价一次。二次冲击对 participation 敏感：
            # 低量日「计划预算」与「封顶后股数」的金额可以差 100 倍
            # （159943 深证成指 ETF 2016-09-30 实测），先按预算定价会把
            # 价格推到板外再夹回，等于多付一次极限冲击。
            raw_px = prices[code]
            prev_close = prev_closes.get(code, float("nan"))
            day_turnover = float(volumes.get(code, 0.0)) * raw_px if raw_px == raw_px else 0.0
            px = self.apply_slippage(
                raw_px,
                OrderSide.BUY,
                amount=share,
                day_turnover=day_turnover,
                prev_close=prev_close,
            )
            cap = self.volume_cap(volumes.get(code, 0.0), filled.get(code, 0.0))
            shares = self.size_order(min(share, cash - spent), px, reserve_ratio=reserve_ratio)
            if shares <= 0:
                rejected.setdefault(code, RejectReason.NOT_ENOUGH_CASH)
                continue
            # 成交量上限优先于资金约束判定：先看「本来想买多少但被流动性挡住」，
            # 这样拒绝原因才能反映真实瓶颈。旧项目完全没有这一层。
            if shares > cap:
                capped = int(cap // self.rule.lot_size) * self.rule.lot_size
                if capped <= 0:
                    rejected[code] = RejectReason.VOLUME_LIMIT
                    continue
                shares = capped
                rejected.setdefault(code, RejectReason.VOLUME_LIMIT)
                # 股数被成交量上限压小 → 用真实成交额重定价（见上方注释）
                px = self.apply_slippage(
                    raw_px,
                    OrderSide.BUY,
                    amount=float(shares) * raw_px,
                    day_turnover=day_turnover,
                    prev_close=prev_close,
                )
            amount = shares * px
            comm = self.cost.commission(amount, OrderSide.BUY)
            # 整手向下取整后仍可能因佣金/最低佣金超出可用现金；一次只减
            # 一手不够（预算贴着现金时，超出的可能是「佣金 + 尾差」）。
            # 实测 2026-04-10 512890：预算 973,031.60，一手 236 元，
            # 佣金 243 元，减一手后仍差 4.39 元 —— 旧实现只减一次就成交，
            # 账本现金变负。这里循环到真的买得起为止。
            while shares > 0 and amount + comm > cash - spent:
                shares -= self.rule.lot_size
                if shares <= 0:
                    break
                amount = shares * px
                comm = self.cost.commission(amount, OrderSide.BUY)
            if shares <= 0:
                rejected.setdefault(code, RejectReason.NOT_ENOUGH_CASH)
                continue
            trades.append(
                _Trade(
                    date=None,
                    code=code,
                    side=OrderSide.BUY,
                    shares=shares,
                    price=px,
                    amount=amount,
                    commission=comm,
                    impact=self.trade_impact(shares, raw_px, volumes.get(code, 0.0)),
                    day_turnover=day_turnover,
                )
            )
            spent += amount + comm
            filled[code] = filled.get(code, 0.0) + shares

        # --- 阶段 2：余钱回填 ---
        #
        # 每只为**一笔追加成交**（而不是逐手循环）：先算它还能补多少手，
        # 再受剩余现金与成交量上限双重约束。
        # 早期实现逐手追加，单一标的 500 万预算产生了 **100 笔 100 股成交**，
        # 且 ``bought`` 字典被最后一笔覆盖成 100 股 —— 静默的数据错误。
        left = cash - spent
        lot = self.rule.lot_size
        # allow_refill=False：跳过阶段 2，让 cash_usage 真正生效
        for code in (budgets if allow_refill else {}):
            if left <= 0:
                break
            raw_px = prices[code]
            day_turnover = float(volumes.get(code, 0.0)) * raw_px if raw_px == raw_px else 0.0
            px = self.apply_slippage(
                raw_px,
                OrderSide.BUY,
                amount=raw_px * lot,
                day_turnover=day_turnover,
                prev_close=prev_closes.get(code, float("nan")),
            )
            lot_cost = px * lot + self.cost.commission(px * lot, OrderSide.BUY)
            if lot_cost <= 0 or lot_cost > left + 1e-9:
                continue
            got_value = filled.get(code, 0.0) * px
            gap = budgets[code] - got_value
            # 优先补足预算缺口；若某只缺口不足一手，也允许它**超预算**再买一手
            # —— 否则余钱会白白闲置（实测 5 万买 10 只时闲置 20%）。
            # 学自旧项目 ``calc_buy_sizes_budget`` 的阶段 2。
            want_lots = max(0, int(gap // lot_cost))
            afford_lots = int(left // lot_cost)
            if want_lots == 0 and afford_lots > 0:
                want_lots = 1  # 超预算补一手，用掉零钱
            cap = self.volume_cap(volumes.get(code, 0.0), filled.get(code, 0.0))
            cap_lots = int(cap // lot) if cap != float("inf") else want_lots
            add_lots = max(0, min(want_lots, afford_lots, cap_lots))
            if add_lots <= 0:
                continue
            shares = add_lots * lot
            amount = shares * px
            comm = self.cost.commission(amount, OrderSide.BUY)
            trades.append(
                _Trade(
                    date=None,
                    code=code,
                    side=OrderSide.BUY,
                    shares=shares,
                    price=px,
                    amount=amount,
                    commission=comm,
                    impact=self.trade_impact(shares, raw_px, volumes.get(code, 0.0)),
                    day_turnover=day_turnover,
                )
            )
            spent += amount + comm
            left = cash - spent
            filled[code] = filled.get(code, 0.0) + shares

        # 合并同一标的的多笔成交（阶段1 + 阶段2），避免字典被后一笔覆盖
        bought: dict[str, int] = {}
        for t in trades:
            bought[t.code] = bought.get(t.code, 0) + t.shares
        return trades, HoldResult(bought=bought, rejected=rejected, cash_left=cash - spent, n_affordable=n_affordable)

    def sell(
        self,
        holdings: dict[str, int],
        prices: dict[str, float],
        prev_closes: dict[str, float],
        volumes: dict[str, float],
    ) -> tuple[list[Trade], dict[str, RejectReason]]:
        """卖出全部持仓（对不可交易的保留）。

        Args:
            holdings: ``{code: 股数}``。
            prices: ``{code: 成交价}``。
            prev_closes: ``{code: 前收}``。
            volumes: ``{code: 当日成交量}``。

        Returns:
            tuple: ``(成交列表, {未卖出代码: 原因})``。

        Note:
            跌停/停牌时**卖不出**，必须保留持仓 —— 旧项目正确做到了这点
            （``remain_hold``）。本类返回未卖出的原因，便于统计。
        """
        from quant1.core.types import Trade as _Trade

        trades: list[Trade] = []
        failed: dict[str, RejectReason] = {}
        for code, shares in holdings.items():
            if shares <= 0:
                continue
            px = prices.get(code, float("nan"))
            prev_close = prev_closes.get(code, float("nan"))
            day_turnover = float(volumes.get(code, 0.0)) * px if px == px else 0.0
            ok, reason, _ = self.tradable(
                px,
                prev_close,
                volumes.get(code, 0.0),
                OrderSide.SELL,
                impact_amount=0.0,
            )
            if not ok:
                failed[code] = reason
                continue
            cap = self.volume_cap(volumes.get(code, 0.0))
            sell_shares = shares
            if cap < shares:
                sell_shares = int(cap // self.rule.lot_size) * self.rule.lot_size
                if sell_shares <= 0:
                    failed[code] = RejectReason.VOLUME_LIMIT
                    continue
                failed[code] = RejectReason.VOLUME_LIMIT
            # 与 buy 对称：成交量上限截断后**按实际成交股数重定价**。
            # 旧实现用「计划卖出股数」算冲击，薄量日会先把价格打到跌停，
            # 再只成交 cap 那么多 —— 实测 159943 2019-01-30 计划卖 3500 股、
            # 实际成交 400 股，卖出价被算成 7.53（当日最低 8.037），
            # 凭空多扣 6.3% 冲击。计划量不是成交量，冲击只能按成交量算。
            slipped = self.apply_slippage(
                px,
                OrderSide.SELL,
                amount=sell_shares * px,
                day_turnover=day_turnover,
                prev_close=prev_close,
            )
            amount = sell_shares * slipped
            comm = self.cost.commission(amount, OrderSide.SELL)
            trades.append(
                _Trade(
                    date=None,
                    code=code,
                    side=OrderSide.SELL,
                    shares=sell_shares,
                    price=slipped,
                    amount=amount,
                    commission=comm,
                    impact=self.trade_impact(sell_shares, px, volumes.get(code, 0.0)),
                    day_turnover=day_turnover,
                )
            )
        return trades, failed


__all__ = ["Exchange"]
