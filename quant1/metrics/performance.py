"""绩效指标（收益 / 风险 / 比率 / 交易 四块）。

从旧项目 ``metrics/performance_multi.py``（462 行，现行权威实现）+
``metrics/safe_math.py``（70 行）+ ``metrics/performance.py``（94 行兼容薄壳）
迁移。

旧项目曾有**两份手写实现**（``performance`` 与 ``performance_multi``），
细节分叉出三处实质问题：

1. ``tot_trades = pnls.size`` **把 ``NaN`` 也算作一笔交易**（NaN 表示尚未
   平仓），导致交易次数偏大、``win_ratio`` 偏小。实测同一输入：
   旧版 ``tot_trades=4, win_ratio=0.5``，正确值 ``3, 0.667``。
2. 缺少 ``skewness`` / ``kurtosis`` / ``equity_exposure`` / ``num_years``。
3. ``EPSILON`` 取 ``1e-10`` 而权威实现取 ``1e-9``，比率类指标有 ~1e-7 的
   相对差。

新项目**只有这一份实现**（旧 ``performance.py`` 已改成转调壳，这里不再迁移
那份壳）。

三条必须遵守的口径（全部来自实测踩坑）
--------------------------------------
1. **年化因子统一走 ``TRADING_DAYS_PER_YEAR``（244）。**
   旧项目本模块写死 252、``attribution.py`` 写 243，于是同一个策略的
   年度夏普与总夏普对不上（差 1.8%），而报告上完全看不出来。

2. **分母保护必须按量级判断，不能用绝对 epsilon。**
   旧实现是 ``x / (std + 1e-9)``：净值恒定时（std=0）分子是 ``0 - rf_daily``，
   算出 **-1892423** 这种天文数字而不是 NaN —— 它看起来像一个有效指标，
   会直接污染因子排序。同理，低波动序列的方差本身就在 1e-9 量级
   （日波动 0.006% 时 var≈3.9e-9），加 1e-9 会让 beta 从 1.0 掉到 0.795。

3. **``excess_sharpe`` 就是信息比率（IR）。**
   公式 ``excess_daily.mean() / excess_daily.std() * sqrt(244)`` 正是 IR 的
   定义，``excess_std`` 也正是跟踪误差（TE）。旧名字有误导性，因此额外输出
   ``information_ratio`` 与 ``tracking_error`` 两个显式字段；三者数值相同，
   保留旧 key 仅为向后兼容。
"""

from __future__ import annotations

import logging
import math
from typing import Any

import numpy as np
import pandas as pd

from quant1.config import TRADING_DAYS_PER_YEAR

logger = logging.getLogger(__name__)

#: 年化用的交易日数。**必须全局一致** —— 旧项目三处分别写 252/243/244，
#: 导致「年度夏普」与「总夏普」系统性偏移且无法归因。
#: 统一从 :mod:`quant1.config` 导入，本模块保留同名别名以兼容旧调用方。

#: 分母相对阈值。真实日波动率在 1e-2 量级，1e-6 只会在「波动比常态小
#: 四个数量级」时才触发 —— 那是数据错误，不是低波动策略。
MIN_REL = 1e-6


def safe_ratio(numerator: float, denominator: float, scale: float, *, min_rel: float = MIN_REL) -> float:
    """算 ``numerator / denominator``，分母相对量级过小时返回 NaN。

    Args:
        numerator: 分子。
        denominator: 分母（标准差/方差/回撤等**非负**量）。
        scale: 分母的参考量级，通常是同序列的均值绝对值。
            ``scale=0`` 表示「没有参考量级」，此时只判 ``denominator > 0``
            —— 用于分子分母都是无量纲比率的场景。
        min_rel: 相对阈值。``denominator < |scale| * min_rel`` 即视为退化。

    Returns:
        float: 比值；分母非有限、为负、或相对量级过小时返回 ``nan``。

    Note:
        **返回 ``nan`` 而不是 ``0.0``。** 两者在排序与筛选里表现完全不同：
        ``nan`` 会被 ``dropna``/``sort_values`` 放到末尾，``0.0`` 会冒充
        「一个很差的真实值」。指标无定义时必须能被区分出来。

    Examples:
        >>> safe_ratio(1.0, 0.01, 0.01)
        100.0
        >>> safe_ratio(1.0, 0.0, 0.01)
        nan
        >>> safe_ratio(1.0, 1e-18, 0.01)
        nan
    """
    den = float(denominator)
    if not math.isfinite(den) or den < 0.0:
        return float("nan")
    ref = abs(float(scale)) * min_rel
    if den < ref or den <= 0.0:
        return float("nan")
    return float(numerator) / den


# ===========================================================================
# 四块计算
# ===========================================================================


def calc_basic_returns(
    strategy_values: np.ndarray,
    bench_values: np.ndarray,
    start_date: Any,
    end_date: Any,
) -> dict[str, float]:
    """总收益率、年化收益率（CAGR）、年数。

    Args:
        strategy_values: 策略归一化净值。
        bench_values: 基准归一化净值。
        start_date: 起始日期。
        end_date: 结束日期。

    Returns:
        dict: ``num_years``/``strategy_return``/``bench_return``/
        ``excess_return``/``strategy_cagr``/``bench_cagr``/``excess_cagr``。

    Note:
        年数按 **365.25 天**（含闰年）折算，不是按 bar 数 —— 少交易日的一
        年（如 2015 年熔断）不该被当成完整一年，否则年化会虚高。
    """
    num_years = float((end_date - start_date) / np.timedelta64(1, "D") / 365.25)
    strategy_total = float(strategy_values[-1] - 1)
    bench_total = float(bench_values[-1] - 1)
    excess_total = strategy_total - bench_total
    if num_years > 0:
        strategy_cagr = (1 + strategy_total) ** (1 / num_years) - 1
        bench_cagr = (1 + bench_total) ** (1 / num_years) - 1
    else:
        strategy_cagr = 0.0
        bench_cagr = 0.0
    return {
        "num_years": num_years,
        "strategy_return": strategy_total,
        "bench_return": bench_total,
        "excess_return": excess_total,
        "strategy_cagr": strategy_cagr,
        "bench_cagr": bench_cagr,
        "excess_cagr": strategy_cagr - bench_cagr,
    }


def calc_volatility_and_dd(
    strategy_values: np.ndarray,
    bench_values: np.ndarray,
    strategy_daily: np.ndarray,
    bench_daily: np.ndarray,
    excess_daily: np.ndarray,
) -> dict[str, float]:
    """年化波动率与最大回撤（策略 / 基准 / 超额三个口径）。

    Args:
        strategy_values: 策略归一化净值。
        bench_values: 基准归一化净值。
        strategy_daily: 策略日收益率。
        bench_daily: 基准日收益率。
        excess_daily: 超额日收益率 = 策略 - 基准。

    Returns:
        dict: 三个口径各自的 ``*_volatility`` 与 ``*_max_dd``。

    Note:
        超额回撤用 ``(excess_daily + 1).cumprod()`` 重建净值再算 ——
        **不能**直接拿 ``strategy_values - bench_values`` 算回撤，那不是
        净值比率，量纲不对。
    """
    annualize = np.sqrt(TRADING_DAYS_PER_YEAR)
    strategy_vol = float(strategy_daily.std(ddof=1)) * annualize
    bench_vol = float(bench_daily.std(ddof=1)) * annualize
    excess_vol = float(excess_daily.std(ddof=1)) * annualize

    rolling_max = np.maximum.accumulate(strategy_values)
    strategy_mdd = float(((strategy_values - rolling_max) / rolling_max).min())
    bench_rolling = np.maximum.accumulate(bench_values)
    bench_mdd = float(((bench_values - bench_rolling) / bench_rolling).min())
    excess_values = (excess_daily + 1).cumprod()
    excess_rolling = np.maximum.accumulate(excess_values)
    excess_mdd = float(((excess_values - excess_rolling) / excess_rolling).min())

    return {
        "strategy_volatility": strategy_vol,
        "bench_volatility": bench_vol,
        "excess_volatility": excess_vol,
        "strategy_max_dd": strategy_mdd,
        "bench_max_dd": bench_mdd,
        "excess_max_dd": excess_mdd,
    }


def calc_ratios(
    strategy_daily: np.ndarray,
    bench_daily: np.ndarray,
    excess_daily: np.ndarray,
    strategy_cagr: float,
    bench_cagr: float,
    excess_cagr: float,
    strategy_max_dd: float,
    bench_max_dd: float,
    excess_max_dd: float,
    risk_free_rate_annual: float = 0.03,
    target_returns_annual: float = 0.03,
) -> dict[str, float]:
    """风险调整后比率：Sharpe / Sortino / Calmar / Alpha / Beta / 偏度峰度。

    Args:
        strategy_daily: 策略日收益率。
        bench_daily: 基准日收益率。
        excess_daily: 超额日收益率。
        strategy_cagr / bench_cagr / excess_cagr: 年化收益。
        strategy_max_dd / bench_max_dd / excess_max_dd: 最大回撤（负值）。
        risk_free_rate_annual: 年化无风险利率。
        target_returns_annual: 索提诺目标收益率。

    Returns:
        dict: 各类比率。

    Note:
        **无风险利率日频化用几何** ``(1+rf)^(1/N)-1``。
        旧 ``attribution.py`` 用 ``rf/243`` 简单除法 —— 同一个 rf 在 3% 水平下
        两种算法差 0.04 个基点，单独看无所谓，但和 252/243 的口径差叠在一起，
        会让「年度夏普」与「总夏普」的系统性偏移无法归因。

        **Alpha/Beta 必须同源。** 旧实现是
        ``alpha = (strategy_cagr - rf) - beta * (bench_cagr - rf)``：
        beta 来自日频协方差（算术），cagr 是几何年化 —— 几何与算术混用，
        波动越大偏差越大，样本区间一变 alpha 就跳。

        现在改为**日频 OLS 回归的截距年化**：
        ``r_s = alpha_daily + beta * r_b + e``，``alpha = alpha_daily * 244``。

        已知局限（实测，不要误以为新口径「更准」）：无噪声时 OLS 截距
        **精确**还原 a；但有残差噪声时 beta 的估计误差会被
        ``bench_daily.mean()`` 放大。40 个随机样本的蒙特卡洛
        （真值 4%/年，日波动 1.25%）：新口径均值 4.40%（+0.40pp）、
        旧口径 3.96%（-0.04pp），但**新口径方差更小**（3.44% vs 3.65%）。
        旧口径均值更接近真值属于「几何/算术偏差恰好抵消 beta 噪声」的偶然
        抵消，不是它更正确。

        实践建议：**区间短或基准波动大时，alpha 不要单独采信，看 IR。**
    """
    annualize = np.sqrt(TRADING_DAYS_PER_YEAR)
    rf_daily = (1 + risk_free_rate_annual) ** (1 / TRADING_DAYS_PER_YEAR) - 1
    strategy_std = float(strategy_daily.std(ddof=1))
    bench_std = float(bench_daily.std(ddof=1))
    excess_std = float(excess_daily.std(ddof=1))

    # 偏度/峰度：波动为 0 时无定义。用 safe_ratio 而不是 ``std > 0`` ——
    # 恒定净值时 std 是浮点噪声（1e-18），绝对判据放行后
    # ``mean(demeaned**3)/std**3`` 给出 1e18 量级的假偏度。
    demeaned = strategy_daily - strategy_daily.mean()
    base_scale = float(np.abs(strategy_daily).mean()) or 1.0
    skewness = safe_ratio(float(np.mean(demeaned**3)), strategy_std**3, base_scale**3)
    kurtosis = safe_ratio(float(np.mean(demeaned**4)), strategy_std**4, base_scale**4)
    # 退化时给 0（对称/无厚尾），不给 NaN —— 偏度峰度是描述性统计，
    # 0 与「无定义」在报告里读起来一样，但不会污染后续求和。
    if not np.isfinite(skewness):
        skewness = 0.0
    if not np.isfinite(kurtosis):
        kurtosis = 0.0

    # 参考量级取「日收益的绝对均值」，它与标准差同量级且不随序列平移爆炸。
    strat_scale = abs(float(strategy_daily.mean())) if strategy_daily.size == 0 else abs(float(np.abs(strategy_daily).mean())) or 1.0
    bench_scale = abs(float(np.abs(bench_daily).mean())) or 1.0
    excess_scale = abs(float(np.abs(excess_daily).mean())) or 1.0

    strategy_sharpe = safe_ratio(float(strategy_daily.mean()) - rf_daily, strategy_std, strat_scale) * annualize
    bench_sharpe = safe_ratio(float(bench_daily.mean()) - rf_daily, bench_std, bench_scale) * annualize
    excess_sharpe = safe_ratio(float(excess_daily.mean()), excess_std, excess_scale) * annualize

    # Sortino：只罚下行波动
    target_daily = (1 + target_returns_annual) ** (1 / TRADING_DAYS_PER_YEAR) - 1
    downside = np.minimum(strategy_daily - target_daily, 0)
    downside_std = float(np.sqrt((downside**2).mean()))
    sortino = safe_ratio(float(strategy_daily.mean()) - target_daily, downside_std, strat_scale) * annualize

    # Calmar：回撤为 0 时无定义（不是「无穷好」）。旧实现加 1e-9 会算出 1e9。
    strategy_calmar = safe_ratio(strategy_cagr, abs(strategy_max_dd), 1.0)
    bench_calmar = safe_ratio(bench_cagr, abs(bench_max_dd), 1.0)
    excess_calmar = safe_ratio(excess_cagr, abs(excess_max_dd), 1.0)

    # Beta / Alpha（日频 OLS）
    cov_matrix = np.cov(strategy_daily, bench_daily)
    cov = float(cov_matrix[0, 1])
    var_bench = float(cov_matrix[1, 1])
    beta = safe_ratio(cov, var_bench, abs(float(bench_daily.mean())) ** 2 or 1.0)
    if np.isfinite(beta):
        alpha = (float(strategy_daily.mean()) - beta * float(bench_daily.mean())) * TRADING_DAYS_PER_YEAR
    else:
        alpha = float("nan")

    return {
        "strategy_sharpe": strategy_sharpe,
        "bench_sharpe": bench_sharpe,
        # 向后兼容别名；数值与 information_ratio 完全相同
        "excess_sharpe": excess_sharpe,
        "information_ratio": excess_sharpe,
        "tracking_error": excess_std * annualize,
        "sortino_ratio": sortino,
        "strategy_calmar": strategy_calmar,
        "bench_calmar": bench_calmar,
        "excess_calmar": excess_calmar,
        "alpha": alpha,
        "beta": beta,
        "skewness": skewness,
        "kurtosis": kurtosis,
    }


def calc_trade_stats(
    weights: np.ndarray,
    pnls: np.ndarray,
    strategy_daily: np.ndarray,
    num_years: float,
) -> dict[str, float]:
    """交易类统计：次数、胜率、盈亏比、频率、仓位暴露。

    Args:
        weights: 每日持仓市值占总资产比例。
        pnls: **已平仓**交易的净盈亏；不得含期末浮动盈亏。
        strategy_daily: 策略日收益率。
        num_years: 回测年数。

    Returns:
        dict: ``tot_trades``/``profit_trades``/``loss_trades``/``win_ratio``/
        ``daily_win_ratio``/``pl_ratio``/``trade_frequency``/``equity_exposure``。

    Note:
        **``tot_trades`` 必须剔除 NaN。** 旧实现是 ``pnls.size``，把「尚未
        平仓」的 NaN 也算成一笔交易 —— 实测同一输入旧版
        ``tot_trades=4, win_ratio=0.5``，正确值 ``3, 0.667``。
    """
    clean = pnls[~np.isnan(pnls)]
    profits = clean[clean > 0]
    losses = clean[clean < 0]
    avg_profit = float(profits.mean()) if profits.size else 0.0
    avg_loss = float(losses.mean()) if losses.size else 0.0
    pl_ratio = abs(avg_profit / avg_loss) if avg_loss != 0 else 0.0
    tot_trades = int(clean.size)
    win_ratio = float(profits.size / tot_trades) if tot_trades else 0.0
    daily_win_ratio = float((strategy_daily > 0).mean())
    trade_frequency = tot_trades / num_years if num_years > 0 else 0.0
    return {
        "tot_trades": tot_trades,
        "profit_trades": int(profits.size),
        "loss_trades": int(losses.size),
        "win_ratio": win_ratio,
        "daily_win_ratio": daily_win_ratio,
        "pl_ratio": pl_ratio,
        "trade_frequency": trade_frequency,
        "equity_exposure": float(weights.mean()),
    }


# ===========================================================================
# 入口
# ===========================================================================


def calculate_metrics(
    dates: np.ndarray,
    hold_values: np.ndarray,
    strategy_values: np.ndarray,
    bench_values: np.ndarray,
    pnls: np.ndarray,
    start_value: float,
    strategy_name: str,
    risk_free_rate_annual: float = 0.03,
    target_returns_annual: float = 0.03,
) -> dict[str, Any]:
    """计算全套绩效指标（**唯一权威实现**）。

    Args:
        dates: 交易日序列。
        hold_values: 每日持仓市值（归一化）。用于仓位暴露。
        strategy_values: 策略总净值（归一化，起点 1.0）。
        bench_values: 基准净值（归一化，起点 1.0）。
        pnls: 已平仓交易净盈亏（**不含 NaN**，有 NaN 会被剔除）。
        start_value: 初始资金，仅用于还原 ``end_value`` 绝对金额。
        strategy_name: 策略名称。
        risk_free_rate_annual: 年化无风险利率。
        target_returns_annual: 索提诺目标收益率。

    Returns:
        dict: 绩效指标。

    Raises:
        ValueError: 长度不一致。
    """
    if len(strategy_values) != len(bench_values):
        raise ValueError(f"策略净值与基准净值长度不一样：{len(strategy_values)} vs {len(bench_values)}")
    if len(dates) != len(strategy_values):
        raise ValueError(f"日期长度与净值长度不一样：{len(dates)} vs {len(strategy_values)}")

    strategy_values = np.asarray(strategy_values, dtype=float)
    bench_values = np.asarray(bench_values, dtype=float)
    hold_values = np.asarray(hold_values, dtype=float)
    pnls = np.asarray(pnls, dtype=float)

    start_date, end_date = dates[0], dates[-1]
    strategy_daily = strategy_values[1:] / strategy_values[:-1] - 1
    bench_daily = bench_values[1:] / bench_values[:-1] - 1
    excess_daily = strategy_daily - bench_daily

    basic = calc_basic_returns(strategy_values, bench_values, start_date, end_date)
    risk = calc_volatility_and_dd(strategy_values, bench_values, strategy_daily, bench_daily, excess_daily)
    ratios = calc_ratios(
        strategy_daily,
        bench_daily,
        excess_daily,
        basic["strategy_cagr"],
        basic["bench_cagr"],
        basic["excess_cagr"],
        risk["strategy_max_dd"],
        risk["bench_max_dd"],
        risk["excess_max_dd"],
        risk_free_rate_annual,
        target_returns_annual,
    )
    # 仓位比例 = 持仓市值 / 总净值；除零已由净值不为 0 保证。
    # hold_values 必须是「持仓市值」（position_value），不是买入持有基准
    # 净值 —— 见 assemble_metrics 的 Note（243.84% 教训）。
    with np.errstate(divide="ignore", invalid="ignore"):
        weights = hold_values / strategy_values
    trades = calc_trade_stats(weights, pnls, strategy_daily, basic["num_years"])

    return {
        "strategy_name": strategy_name,
        "start_date": str(start_date)[0:10],
        "end_date": str(end_date)[0:10],
        "duration_years": basic["num_years"],
        "start_value": start_value,
        "end_value": float(strategy_values[-1] * start_value),
        **basic,
        **risk,
        **ratios,
        **trades,
    }


def closed_pnls(trade_df: pd.DataFrame | None) -> np.ndarray:
    """从成交明细里取出**已平仓**交易的净盈亏。

    Args:
        trade_df: 成交明细，需含 ``action`` 与 ``pnl`` 列。

    Returns:
        np.ndarray: 仅 ``action == "sell"`` 的 ``pnl``；空表返回空数组。

    Note:
        **``final_hold``（期末浮动盈亏）不算已平仓。**

        * 它没有真正卖出，因此**没扣卖出佣金**；
        * 混进去会同时污染 ``win_ratio`` 与 ``pl_ratio`` —— 一个浮盈持仓被当成
          一次完整交易，而它的成本口径比 ``sell`` 少一笔佣金，两边不可比；
        * 它不会污染总收益：总收益来自净值曲线，不来自 ``pnls``。

        旧项目这段判断曾**分别**写在四个地方，改一处漏一处，而且那个口径本身
        与规范矛盾。现在只有这一个实现。

        想回到旧口径就自己写
        ``trade_df.loc[trade_df["action"].isin(["sell", "final_hold"]), "pnl"]``
        —— 与 ``min_commission=0`` / ``adjusted=False`` 同一原则：
        **默认值必须正确，退回必须显式**。
    """
    if trade_df is None or trade_df.empty or "action" not in trade_df.columns:
        return np.array([], dtype=float)
    return trade_df.loc[trade_df["action"] == "sell", "pnl"].to_numpy(dtype=float)


def assemble_metrics(
    value_df: pd.DataFrame,
    trade_df: pd.DataFrame | None,
    bench_values: np.ndarray | None,
    start_value: float,
    strategy_name: str,
) -> dict[str, Any]:
    """把「引擎产出 + 基准序列」组装成一份绩效字典。

    Args:
        value_df: 净值表，index 为日期，需含 ``strategy_value`` 与 ``hold_value``。
        trade_df: 成交明细，需含 ``action`` 与 ``pnl``。
        bench_values: 与 ``value_df.index`` 等长且已归一化的基准净值；
            ``None`` 时退化为全 1（「无基准」）。
        start_value: 初始资金。
        strategy_name: 策略标识串。

    Returns:
        dict: 绩效指标。

    Raises:
        ValueError: 缺列，或基准长度不一致。

    Note:
        **基准的价格口径必须与策略一致。** 本函数不负责挑价格列 ——
        由调用方用 :func:`quant1.backtest.price_basis.select_price_columns`
        构造后传入。旧项目有四处分写这段流程，其中两处写死 ``hfq_*`` 而引擎
        走 ``open``/``close``，超额收益跨价格体系相减（实测差 60+ 个百分点）。

        **仓位暴露用 ``position_value``（真实持仓市值）**；列不存在时
        回退 ``hold_value``。``hold_value`` 是买入持有**基准**净值 ——
        ``hold_value / strategy_value`` 对跑输基准的策略会远大于 1，
        不是仓位暴露（实测 159943 / MA44 / 2016+ 曾因此报出 **243.84%**
        的满仓/空仓二态策略）。
    """
    missing = [c for c in ("strategy_value", "hold_value") if c not in value_df.columns]
    if missing:
        raise ValueError(f"净值表缺少列：{missing}；实际列：{list(value_df.columns)}")

    dates = value_df.index.to_numpy()
    strategy_values = value_df["strategy_value"].to_numpy(dtype=float)
    if "position_value" in value_df.columns:
        hold_values = value_df["position_value"].to_numpy(dtype=float)
    else:
        hold_values = value_df["hold_value"].to_numpy(dtype=float)

    if bench_values is None:
        bench_arr = np.ones(len(dates))
    else:
        bench_arr = np.asarray(bench_values, dtype=float)
        if bench_arr.size != len(dates):
            raise ValueError(f"基准长度 {bench_arr.size} 与净值长度 {len(dates)} 不一致")

    return calculate_metrics(
        dates,
        hold_values,
        strategy_values,
        bench_arr,
        closed_pnls(trade_df),
        start_value,
        strategy_name,
    )


#: 报告里常用的指标中文名与格式。
LABELS: dict[str, str] = {
    "strategy_name": "策略",
    "start_date": "开始",
    "end_date": "结束",
    "duration_years": "年数",
    "strategy_return": "总收益",
    "bench_return": "基准总收益",
    "excess_return": "超额收益",
    "strategy_cagr": "年化",
    "bench_cagr": "基准年化",
    "excess_cagr": "超额年化",
    "strategy_volatility": "波动率",
    "strategy_max_dd": "最大回撤",
    "bench_max_dd": "基准回撤",
    "strategy_sharpe": "夏普",
    "bench_sharpe": "基准夏普",
    "information_ratio": "信息比率",
    "tracking_error": "跟踪误差",
    "sortino_ratio": "索提诺",
    "strategy_calmar": "卡玛",
    "alpha": "Alpha",
    "beta": "Beta",
    "tot_trades": "交易次数",
    "win_ratio": "胜率",
    "pl_ratio": "盈亏比",
    "equity_exposure": "仓位暴露",
}


def metrics_as_string(metrics: dict[str, Any], keys: list | None = None) -> str:
    """把指标字典格式化成一行可读文本。

    Args:
        metrics: :func:`calculate_metrics` 的返回。
        keys: 只输出这些 key；``None`` 用 :data:`LABELS` 的全部。

    Returns:
        str: 形如 ``"年化 12.3% | 夏普 1.05 | ..."``。

    Note:
        **百分比字段必须显式列出。** 旧实现靠 key 名是否含 ``return``/``ratio``
        猜测格式，结果 ``win_ratio``（本来就是 0~1 的比例）被乘了 100 变成
        ``50.00%`` 是对的，但 ``pl_ratio``（盈亏比，量级 1~3）也被乘 100
        变成 ``200%``，读起来像收益率。
    """
    percent_keys = {
        "strategy_return",
        "bench_return",
        "excess_return",
        "strategy_cagr",
        "bench_cagr",
        "excess_cagr",
        "strategy_volatility",
        "bench_volatility",
        "excess_volatility",
        "strategy_max_dd",
        "bench_max_dd",
        "excess_max_dd",
        "win_ratio",
        "daily_win_ratio",
        "tracking_error",
    }
    number_keys = {"strategy_sharpe", "bench_sharpe", "information_ratio", "sortino_ratio", "strategy_calmar", "excess_calmar", "pl_ratio", "beta"}
    parts = []
    for key in keys if keys is not None else LABELS:
        if key not in metrics:
            continue
        label = LABELS.get(key, key)
        value = metrics[key]
        if key in percent_keys and isinstance(value, (int, float)) and math.isfinite(value):
            parts.append(f"{label} {value:.2%}")
        elif key in number_keys and isinstance(value, (int, float)) and math.isfinite(value):
            parts.append(f"{label} {value:.3f}")
        elif isinstance(value, float) and math.isfinite(value):
            parts.append(f"{label} {value:.4g}")
        else:
            parts.append(f"{label} {value}")
    return " | ".join(parts)


__all__ = [
    "LABELS",
    "MIN_REL",
    "TRADING_DAYS_PER_YEAR",
    "assemble_metrics",
    "calc_basic_returns",
    "calc_ratios",
    "calc_trade_stats",
    "calc_volatility_and_dd",
    "calculate_metrics",
    "closed_pnls",
    "metrics_as_string",
    "safe_ratio",
]
