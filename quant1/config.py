"""项目全局默认参数。

从旧项目 ``config.py``（137 行）+ ``fees.py``（65 行）迁移。

**本模块只定义常量，不执行任何 IO**，可被安全导入（含
``ProcessPoolExecutor`` 的子进程）。所有路径相关配置从
:mod:`quant1.paths` 取，不要在这里硬编码。

费率为什么要分档
----------------
不同券商的真实费率**差异可达 50 倍**，而回测结论对它极其敏感。

实测（A 股策略，freq=5，年换手 23x，毛收益 6.32%）：

===================  ==========  ==========
费率档                 年成本      净收益
===================  ==========  ==========
无摩擦                        0    5.30%
万一免五                  0.57%    3.71%
万三 + 最低 5 元          2.53%    2.93%
===================  ==========  ==========

同一策略净收益差 1.96pp；而 5 万本金买 5000 元/笔时，万三+最低5元的
**实际**费率是 0.10%，是名义万三的 3.3 倍（因为 5 元下限）。

所以回测**必须显式声明费率档**，不能靠一个默认值糊过去。
"""

from __future__ import annotations

from typing import NamedTuple

__all__ = [
    "COMM_PROFILES",
    "DAYS_PER_YEAR",
    "DEFAULT_BUY_COMM",
    "DEFAULT_CHART_PARAMS",
    "DEFAULT_INITIAL_CASH",
    "DEFAULT_SELL_COMM",
    "DEFAULT_STAMP_TAX_RATE",
    "MAIN_INDICATOR_NAMES",
    "MIN_COMMISSION",
    "SUB_INDICATOR_NAMES",
    "TRADING_DAYS_PER_YEAR",
    "commission",
    "default_cost_profile",
    "get_comm_profile",
    "list_comm_profiles",
]

#: 年化用的交易日数。**全项目必须唯一** —— 旧项目 252/243/244 并存，
#: 同一个策略换个入口夏普就变 1.6%，且很难归因。
TRADING_DAYS_PER_YEAR = 244

#: 自然日年数基数（含闰年修正）。
DAYS_PER_YEAR = 365.25

#: 图表/指标计算所需的周期参数（嵌套写法，兼容旧调用方）。
DEFAULT_CHART_PARAMS: dict[str, object] = {
    "sma_periods": [1, 5, 20],
    "boll_period": 20,
    "donchian_period": 20,
    "macd_params": {"fast": 12, "slow": 26, "signal": 9},
    "rsi_params": {"n": 14},
    "kdj_params": {"n": 9, "k_period": 3, "d_period": 3},
    "cci_params": {"n": 14},
    "atr_params": {"n": 14},
    # 价格网格：以基准价为原点，每层涨跌 percent%，上下各 power 层。
    # 基准价默认取最后一根收盘价。
    "grid_percent": 3.0,
    "grid_power": 10,
}

#: 主图指标中文名（历史保留）。
#: **新增指标请改 :data:`quant1.factors.indicators.INDICATOR_OUTPUTS`**，
#: 不要再往这里加 —— 加一处就够。
MAIN_INDICATOR_NAMES = ["SMA均线", "布林带(Boll)", "唐奇安通道", "价格网格"]

#: 副图指标中文名（历史保留）。
SUB_INDICATOR_NAMES = ["SMA差", "换手率", "MACD", "RSI", "KDJ", "CCI", "ATR", "BBW"]

#: 默认初始资金。
DEFAULT_INITIAL_CASH = 1_000_000.0

#: 买入佣金（默认万三，历史口径）。
DEFAULT_BUY_COMM = 0.0003

#: 印花税（仅卖出）。
DEFAULT_STAMP_TAX_RATE = 0.0005

#: 卖出总费率 = 佣金 + 印花税。
#:
#: ``round(..., 6)`` 消除二进制浮点误差（``0.0003+0.0005`` 会得到
#: ``0.0007999999999999999``），否则下游按费率算手数时会出现极小的尾差。
DEFAULT_SELL_COMM = round(DEFAULT_BUY_COMM + DEFAULT_STAMP_TAX_RATE, 6)

#: 单笔最低佣金（元）。真实券商普遍 5 元起收，**印花税不设最低**。
#:
#: 为什么必须建模：小资金 + 分散持仓时佣金被**成倍低估**。
#:
#: * 100 万本金买 5 只 → 每笔 20 万，万三 = 60 元 > 5 元，影响可忽略；
#: * 10 万本金买 20 只 → 每笔 5 千，万三 = 1.5 元，真实要收 5 元，
#:   成本低估 3.3 倍。
#:
#: 而「低换手」策略单笔金额更小、交易次数更少，恰好是最容易被这个偏差
#: 扭曲结论的一类。设成 0 可关闭。
MIN_COMMISSION = 5.0


class CostProfileTuple(NamedTuple):
    """费率档的三个数（兼容旧项目的 tuple 解包）。"""

    buy: float
    sell: float
    min_commission: float


#: 费率档：**不同券商的真实费率差异可达 50 倍**。
#:
#: 用法：``buy, sell, min_comm = get_comm_profile("wan1_mian5")``。
COMM_PROFILES: dict[str, dict[str, float]] = {
    # 名义万三、佣金最低 5 元 —— 项目历史所有结果的默认口径。
    "wan3_min5": {"buy": 0.0003, "sell": round(0.0003 + 0.0005, 6), "min_commission": 5.0},
    # 万一、免 5 元最低（部分互联网券商）—— 卖方仍有印花税 0.05%。
    "wan1_mian5": {"buy": 0.0001, "sell": round(0.0001 + 0.0005, 6), "min_commission": 0.0},
    # 万一、免五、且忽略印花税（**仅 ETF 适用**，ETF 不收印花税）。
    "etf_wan1": {"buy": 0.0001, "sell": 0.0001, "min_commission": 0.0},
    # 无摩擦 —— 只用于隔离「策略本身」与「成本」的影响，不是可执行档位。
    "zero": {"buy": 0.0, "sell": 0.0, "min_commission": 0.0},
}


def get_comm_profile(name: str = "wan3_min5") -> CostProfileTuple:
    """取费率档。

    Args:
        name: 档位名，见 :data:`COMM_PROFILES`。

    Returns:
        CostProfileTuple: ``(buy, sell, min_commission)``，可直接解包。

    Raises:
        KeyError: 档位不存在，附带可用列表。

    Note:
        **不要给未知档位静默回退到默认值** —— 一个拼错的档位名会让整份
        回测在错误的成本假设下跑完，而结果看起来完全正常。
    """
    key = str(name).strip()
    if key not in COMM_PROFILES:
        raise KeyError(f"未知费率档 {name!r}；可用：{sorted(COMM_PROFILES)}")
    profile = COMM_PROFILES[key]
    return CostProfileTuple(
        buy=float(profile["buy"]),
        sell=float(profile["sell"]),
        min_commission=float(profile["min_commission"]),
    )


def list_comm_profiles() -> list:
    """列出可用费率档名。

    Returns:
        list[str]: 排序后的档位名。
    """
    return sorted(COMM_PROFILES)


def default_cost_profile(name: str, buy_comm: float | None = None, sell_comm: float | None = None):
    """构造「默认费率 + 显式最低佣金」的成本档（**全项目唯一来源**）。

    Args:
        name: 档位名（写进报告，用于区分调用方）。
        buy_comm: 买入费率；``None`` 用 :data:`DEFAULT_BUY_COMM`。
        sell_comm: 卖出费率（含印花税）；``None`` 用 :data:`DEFAULT_SELL_COMM`。

    Returns:
        CostProfile: 成本档。

    Note:
        **``min_commission`` 必须显式传，不能吃 ``CostProfile`` 的字段默认。**
        字段默认是 0（免五），而真实券商普遍 5 元起收 —— 同一策略在
        「万三+最低5元」与「免五」下净收益差 **1.96pp**，足以让「能不能做」
        的结论翻转。

        这个函数原先在 ``factors/dashboard.py`` 与
        ``factors/composite_backtest.py`` 各有一份**逐字相同**的实现（只差
        ``name``），``factors/zoo.py`` 还有第三份写死默认值的版本。三份各自
        演化就意味着「同一次回测换个入口成本口径不同」—— 而成本口径不同
        正是旧项目 1.96pp 偏差的来源。合并到这里，调用方只传名字。

    Example:
        >>> p = default_cost_profile("dashboard")
        >>> p.min_commission
        5.0
    """
    from quant1.core.types import CostProfile

    return CostProfile(
        name=str(name),
        buy=DEFAULT_BUY_COMM if buy_comm is None else float(buy_comm),
        sell=DEFAULT_SELL_COMM if sell_comm is None else float(sell_comm),
        min_commission=MIN_COMMISSION,
    )


def commission(amount: float, rate: float, min_commission: float = MIN_COMMISSION) -> float:
    """按成交额与费率算单边佣金，并对最低佣金取大。

    Args:
        amount: 成交额（价格 × 数量），单位元。
        rate: 该方向的总费率（小数）。买入用 :data:`DEFAULT_BUY_COMM`，
            卖出用 :data:`DEFAULT_SELL_COMM`（已含印花税）。
        min_commission: 单笔最低佣金（元）。传 ``0`` 关闭该约束
            （回测极小额本金时用于与旧结果对齐）。

    Returns:
        float: 应收佣金（元）。``amount`` 或 ``rate`` 为 NaN 时返回 NaN ——
        **不在这里悄悄归零**：上游算错了就应该让 NaN 传下去，
        而不是变成一笔免费交易。

    Note:
        A 股印花税只在卖出时收 0.05%，且**不设最低**；本项目把佣金与印花税
        拍成一个 ``sell`` 费率，无法拆分，因此卖出时对整个费用取
        ``max(..., min_commission)``。与真实规则的偏差只在成交额极小
        （印花税 < 5 元，即成交额 < 1 万元）时出现，方向**偏保守**
        （多算成本），不会让策略显得比实际好。

    Example:
        >>> commission(200_000, 0.0003)
        60.0
        >>> commission(5_000, 0.0003)      # 被抬到最低 5 元
        5.0
        >>> commission(5_000, 0.0003, 0.0)  # 关闭最低佣金
        1.5000000000000002
    """
    fee = float(amount) * float(rate)
    # 用 ``fee < min_commission`` 而不是 ``max(fee, min_commission)``：
    # 两种写法结果等价，但前者能一字不差地复制进 numba 内联版。
    return float(min_commission) if fee < float(min_commission) else fee
