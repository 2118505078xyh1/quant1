"""组合级风险覆盖层（时间序列）：波动率目标 + 渐进式回撤降仓。

定位
----
与横截面权重层（``factors/portfolio.py`` 的 equal/inv_vol/min_var/risk_parity）
**互补**：那一层回答「一篮子资产之间怎么分权重」，这一层回答「整条净值曲线在
时间上该打几折」（风险预算的时序版本）。

为什么单独一层、而且默认保守
----------------------------
旧项目的血泪教训（见 ``engine/sizing.py`` 的 ``trend_exit`` 注释与
``HISTORY.md`` 第一部分「领域陷阱」）：

* **回撤 > 15% 直接清仓是最差的一档**：纳指 12.7 年实测最大回撤从 28.6%
  恶化到 **50.0%** —— 它在低位清仓，之后完全踏空，而「最大回撤」是从历史
  高点算的比率，踏空让分子不涨、分母不动，比率**更难修复**。
* **永久降仓是纯亏**：100% -> 80% 仓，回撤只少 0.7pp，年化少 1.64pp。
* **波动率目标** 是唯一稳定正贡献的时序规则（夏普 0.837 -> 0.885，回撤
  28.6% -> 23.2%），**但目标必须低于资产实际波动才生效**（否则被上限夹住、
  机制空转）。

因此本模块的四条硬原则：

1. **渐进、不清仓**：回撤越深降得越多，但设下限（默认最低一档 0.45），
   绝不归零 —— 直接清仓在震荡市里既伤年化又救不了回撤；
2. **滞后恢复**：降下去后要等回撤明显收窄（``recover``）才加回来，避免在
   阈值附近来回打脸（摩擦成本 + 反复止损）；
3. **调仓计成本**：改变敞口不是免费的，:func:`apply_exposure` 按换手扣成本
   —— 否则「回撤降仓」会被高估，复制「永久降仓是纯亏」的误判；
4. **回撤层默认关闭**（``dd_tiers=None``）：只开波动率目标。回撤降仓是
   「实验性」选项，必须显式打开并自带实测对照（见下）。

所有敞口都基于 ``lag`` 显式滞后：**第 t 日的敞口只用 t-lag 及之前的信息**，
不会用当根涨跌决定当根仓位（未来函数是本项目最贵的一类 bug）。

一个典型用法
------------
>>> import numpy as np, pandas as pd
>>> rng = np.random.default_rng(0)
>>> rets = pd.Series(rng.normal(0.0004, 0.01, 500))       # 日收益
>>> params = OverlayParams(target_vol=0.12, vol_lookback=60, cost_bps=5.0)
>>> adj = params.apply(rets)                              # 目标波动 12% 后的净收益
>>> summary = overlay_summary(rets, adj, exposure=params.build_exposure(rets))
>>> sorted(summary)[:3]
['avg_exposure', 'base_cagr', 'base_max_dd']
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from quant1.config import TRADING_DAYS_PER_YEAR

__all__ = [
    "DEFAULT_DD_TIERS",
    "OverlayParams",
    "apply_exposure",
    "combine_exposures",
    "drawdown_exposure",
    "overlay_summary",
    "realized_vol",
    "vol_target_exposure",
]

#: 默认回撤降仓梯度：``(回撤阈值, 目标敞口)``，阈值升序、敞口递减。
#:
#: **最低档 0.45 而不是 0.0 是刻意的**：0 = 清仓 = 旧项目最差的一档
#: （低位踏空，最大回撤反而翻倍）。这里宁可少降、绝不归零。
DEFAULT_DD_TIERS: tuple[tuple[float, float], ...] = (
    (0.05, 0.85),
    (0.10, 0.65),
    (0.15, 0.45),
)


def realized_vol(
    returns: pd.Series,
    lookback: int = 60,
    *,
    days_per_year: int = TRADING_DAYS_PER_YEAR,
) -> pd.Series:
    """滚动已实现年化波动率。

    Args:
        returns: 日收益序列（小数，不是百分比）。
        lookback: 滚动窗口（交易日）。
        days_per_year: 年化交易日数。

    Returns:
        pandas.Series: 与输入同索引的年化波动率；窗口不足处为 ``NaN``。

    Note:
        用 ``std(ddof=1)``（样本标准差），与 ``engine/sizing.py`` 的
        ``VolTarget._realized_vol`` 口径一致，避免两处各算一套。
    """
    if lookback < 2:
        raise ValueError(f"lookback 必须 >= 2：{lookback}")
    r = pd.to_numeric(returns, errors="coerce").astype(float)
    sd = r.rolling(int(lookback), min_periods=int(lookback)).std(ddof=1)
    return sd * math.sqrt(float(days_per_year))


def vol_target_exposure(
    returns: pd.Series,
    target_vol: float,
    lookback: int = 60,
    *,
    cap: float = 1.0,
    floor: float = 0.0,
    lag: int = 1,
    days_per_year: int = TRADING_DAYS_PER_YEAR,
) -> pd.Series:
    """波动率目标敞口：``target_vol / 已实现波动``，裁剪到 ``[floor, cap]``。

    Args:
        returns: 日收益序列。
        target_vol: 目标年化波动率（必须 > 0）。
        lookback: 波动率估计窗口。
        cap: 敞口上限（本项目 1.0x 无杠杆，不得 > 1）。
        floor: 敞口下限。
        lag: 显式滞后；默认 1，即第 t 日用 t-1 及之前的波动定仓。
        days_per_year: 年化交易日数。

    Returns:
        pandas.Series: 每个交易日的**目标敞口**（0~cap）。

    Note:
        **目标必须低于资产实际波动才生效。** 若 ``target/vol`` 恒 > 1，会被
        ``cap`` 夹住，敞口恒为 ``cap``，机制空转（旧项目实测夏普 1.144 ->
        1.141，等于没做）。:func:`overlay_summary` 的 ``avg_exposure`` 会
        把这个空转直接暴露出来。

        预热期（波动不可算）与退化（波动为 0）统一给 ``cap``（= 不打折），
        而不是 0 —— 0 会让策略在开头凭空空仓，引入不属于策略的收益缺口。
    """
    if not (0 < cap <= 1):
        raise ValueError(f"cap 必须在 (0,1]：{cap}")
    if not (0 <= floor <= cap):
        raise ValueError(f"floor 必须在 [0, cap]：floor={floor}, cap={cap}")
    if target_vol <= 0:
        raise ValueError(f"target_vol 必须 > 0：{target_vol}")
    if lag < 0:
        raise ValueError(f"lag 必须 >= 0：{lag}")

    vol = realized_vol(returns, lookback, days_per_year=days_per_year)
    with np.errstate(divide="ignore", invalid="ignore"):
        raw = float(target_vol) / vol
    raw = raw.replace([np.inf, -np.inf], np.nan).clip(lower=floor, upper=cap).fillna(cap)

    exposure = raw.shift(int(lag))
    if lag > 0:
        exposure.iloc[: int(lag)] = cap
    return exposure.astype(float)


def drawdown_exposure(
    nav: pd.Series,
    tiers: tuple[tuple[float, float], ...] = DEFAULT_DD_TIERS,
    *,
    recover: float = 0.02,
    lag: int = 1,
) -> pd.Series:
    """按当前回撤分的**渐进式**降仓敞口（带滞后恢复，永不清仓）。

    Args:
        nav: 净值序列（价格或净值，单调无关，内部按累计最大值算回撤）。
        tiers: ``(回撤阈值, 目标敞口)`` 序列，阈值升序、敞口递减。回撤越过第
            k 档就取该档敞口；越深取越低档。
        recover: 恢复带宽（百分比）。只有回撤收窄到「原阈值 - recover」以内，
            才允许把敞口加回上一档 —— 防止在阈值附近来回抖。
        lag: 显式滞后；默认 1。

    Returns:
        pandas.Series: 每个交易日的目标敞口。

    Note:
        **这是「实验性」组件，默认不启用**（``OverlayParams.dd_tiers`` 默认
        ``None``）。原因见模块 docstring：旧项目实测「回撤 > 15% 清仓」是
        最差的一档。渐进版比清仓温和得多，但对**单边上涨 + 浅回调**的资产
        （如纳指）仍大概率是负贡献，务必用 :func:`overlay_summary` 实测对照，
        不要默认相信它有效。
    """
    if lag < 0:
        raise ValueError(f"lag 必须 >= 0：{lag}")
    thresholds = [float(t) for t, _ in tiers]
    if thresholds != sorted(thresholds):
        raise ValueError(f"tiers 阈值必须升序：{thresholds}")
    exposures = [float(e) for _, e in tiers]
    if any(not (0.0 < e <= 1.0) for e in exposures):
        raise ValueError(f"tiers 敞口必须在 (0,1]：{exposures}")

    s = pd.to_numeric(nav, errors="coerce").astype(float)
    peak = s.cummax()
    with np.errstate(invalid="ignore", divide="ignore"):
        dd = (s / peak - 1.0).fillna(0.0)  # <= 0
    adverse = (-dd).to_numpy(dtype=float)

    out = np.empty(len(adverse), dtype=float)
    prev_level = 0
    eps = 1e-12  # 阈值/恢复比较的容差：避免 0.05-0.02 与 0.03 这类浮点末位差导致边界抖动
    for i, a in enumerate(adverse):
        target = 0
        for k, thr in enumerate(thresholds):
            if a + eps >= thr:
                target = k + 1
        if target >= prev_level:
            level = target  # 回撤加深：立即降
        else:
            level = prev_level
            # 回撤收窄：必须深到「原阈值 - recover」才加回，逐档判断
            while level - 1 >= 0 and a <= thresholds[level - 1] - recover + eps:
                level -= 1
        prev_level = level
        out[i] = 1.0 if level == 0 else exposures[level - 1]

    exposure = pd.Series(out, index=s.index).shift(int(lag))
    if lag > 0:
        exposure.iloc[: int(lag)] = 1.0
    return exposure.astype(float)


def combine_exposures(
    *exposures: pd.Series,
    cap: float = 1.0,
    floor: float = 0.0,
) -> pd.Series:
    """把多条敞口约束**取最小**合成一条（各层都是「最多只能这么多」的上限）。

    Args:
        *exposures: 若干敞口序列（可各自索引不同，按并集对齐）。
        cap: 合成后的上限。
        floor: 合成后的下限。

    Returns:
        pandas.Series: 合成敞口；缺值按 1.0（视为不施加约束）处理。
    """
    if not exposures:
        return pd.Series(dtype=float)
    cols = [pd.Series(e, dtype=float) for e in exposures]
    frame = pd.concat(cols, axis=1).ffill().fillna(1.0)
    return frame.min(axis=1).clip(lower=floor, upper=cap).astype(float)


def apply_exposure(
    returns: pd.Series,
    exposure: pd.Series,
    *,
    cost_bps: float = 0.0,
) -> pd.Series:
    """把敞口乘到收益上，并按**敞口变化**扣调仓成本。

    Args:
        returns: 原始日收益。
        exposure: 目标敞口（与 ``returns`` 对齐；非 Series 时按位置对齐）。
        cost_bps: 每单位敞口变化的**单边**成本（基点，1bp=1e-4）。ETF 约 5bp。

    Returns:
        pandas.Series: 扣成本后的净收益。

    Note:
        ``t 日净收益 = 敞口_t * 收益_t - |敞口_t - 敞口_{t-1}| * cost_bps/1e4``。

        成本项是必须的：不加成本时「回撤降仓」看起来总能改善夏普，实际却
        被换手吃光 —— 这正是「永久降仓是纯亏」被低估的根源。首日换手按 0
        （建仓成本归入回测撮合层，不在这里重复扣）。
    """
    r = pd.to_numeric(returns, errors="coerce").astype(float)
    if isinstance(exposure, pd.Series):
        e = pd.to_numeric(exposure.reindex(r.index), errors="coerce").astype(float).fillna(1.0)
    else:
        e = pd.Series(np.asarray(exposure, dtype=float), index=r.index)
    turnover = e.diff().abs()
    if len(turnover) > 0:
        turnover.iloc[0] = 0.0
    cost = turnover * (float(cost_bps) / 1e4)
    return (e * r - cost).astype(float)


def _series_stats(
    returns: pd.Series,
    rf: float,
    days_per_year: int,
) -> dict[str, float]:
    """算一组收益的 cagr / 夏普 / 年化波动 / 最大回撤（供 overlay_summary 用）。"""
    from quant1.metrics.safe_math import safe_ratio  # 延迟导入：避免引擎层在 import 期依赖 metrics

    r = pd.to_numeric(returns, errors="coerce").dropna().astype(float)
    if len(r) == 0:
        return {"cagr": float("nan"), "sharpe": float("nan"), "vol": float("nan"), "max_dd": float("nan")}
    nav = (1.0 + r).cumprod()
    n = len(r)
    end = float(nav.iloc[-1])
    cagr_v = end ** (float(days_per_year) / n) - 1.0 if end > 0 else float("nan")
    sd = float(r.std(ddof=1))
    mean = float(r.mean())
    vol = sd * math.sqrt(float(days_per_year))
    rf_daily = float(rf) / float(days_per_year)
    sharpe = safe_ratio(mean - rf_daily, sd, scale=abs(mean) + abs(rf_daily))
    sharpe = sharpe * math.sqrt(float(days_per_year)) if math.isfinite(sharpe) else float("nan")
    dd = float((nav / nav.cummax() - 1.0).min())
    return {"cagr": cagr_v, "sharpe": sharpe, "vol": vol, "max_dd": dd}


def overlay_summary(
    base_returns: pd.Series,
    overlayed_returns: pd.Series | None = None,
    *,
    exposure: pd.Series | None = None,
    rf: float = 0.02,
    days_per_year: int = TRADING_DAYS_PER_YEAR,
) -> dict[str, float]:
    """对照「原始 vs 加敞口后」的绩效，并报告换手/成本诊断。

    Args:
        base_returns: 原始日收益。
        overlayed_returns: 加敞口后的净收益；``None`` 时只报原始组。
        exposure: 敞口序列；给了才统计平均敞口 / 总换手 / 估算成本。
        rf: 无风险利率（年化）。
        days_per_year: 年化交易日数。

    Returns:
        dict: 见下方键；缺数据的项为 ``nan``。

    Note:
        这是判断「风控到底有没有用」的唯一依据 —— **不要凭感觉开回撤降仓**。
        关键看三件事：``avg_exposure``（是否空转，接近 cap 说明没生效）、
        ``sharpe_delta``/``max_dd_delta``（是否真的改善）、``est_cost``（代价
        多大）。三者一起看才能避免「降了仓、亏了钱、还以为更稳」。
    """
    base = _series_stats(base_returns, rf, days_per_year)
    out: dict[str, float] = {
        "base_cagr": base["cagr"],
        "base_sharpe": base["sharpe"],
        "base_vol": base["vol"],
        "base_max_dd": base["max_dd"],
        "overlay_cagr": float("nan"),
        "overlay_sharpe": float("nan"),
        "overlay_vol": float("nan"),
        "overlay_max_dd": float("nan"),
        "avg_exposure": float("nan"),
        "total_turnover": float("nan"),
        "est_cost": float("nan"),
        "cagr_delta": float("nan"),
        "sharpe_delta": float("nan"),
        "max_dd_delta": float("nan"),
    }

    if overlayed_returns is not None:
        over = _series_stats(overlayed_returns, rf, days_per_year)
        out.update(
            overlay_cagr=over["cagr"],
            overlay_sharpe=over["sharpe"],
            overlay_vol=over["vol"],
            overlay_max_dd=over["max_dd"],
            cagr_delta=over["cagr"] - base["cagr"],
            sharpe_delta=over["sharpe"] - base["sharpe"],
            max_dd_delta=over["max_dd"] - base["max_dd"],
        )

    if exposure is not None:
        e = pd.Series(exposure, dtype=float).dropna()
        if len(e) > 0:
            turnover = e.diff().abs()
            if len(turnover) > 0:
                turnover.iloc[0] = 0.0
            out["avg_exposure"] = float(e.mean())
            out["total_turnover"] = float(turnover.sum())
            out["est_cost"] = float(turnover.sum()) * 5.0 / 1e4  # 以 ETF 5bp/边估

    return out


@dataclass(frozen=True)
class OverlayParams:
    """把上面几个纯函数打包成一个可复用的风控配置。

    Args:
        target_vol: 波动率目标；``None`` 表示不做波动率缩放。
        vol_lookback: 波动率估计窗口。
        vol_cap: 敞口上限（本项目 1.0x，不得 > 1）。
        vol_floor: 波动率缩放的下限。
        dd_tiers: 回撤降仓梯度；``None``（默认）关闭回撤层。
        dd_recover: 回撤恢复带宽。
        cost_bps: 每单位敞口变化的单边成本（基点）。
        lag: 显式滞后。
        min_exposure: 合成后总敞口下限。

    Note:
        **默认只开波动率目标、不收回撤降仓。** 想上回撤层就显式传
        ``dd_tiers=DEFAULT_DD_TIERS``，并且**一定**先用
        :func:`overlay_summary` 在双窗口上实测，确认 ``sharpe_delta`` 与
        ``max_dd_delta`` 同号再上线。
    """

    target_vol: float | None = 0.15
    vol_lookback: int = 60
    vol_cap: float = 1.0
    vol_floor: float = 0.0
    dd_tiers: tuple[tuple[float, float], ...] | None = None
    dd_recover: float = 0.02
    cost_bps: float = 0.0
    lag: int = 1
    min_exposure: float = 0.0

    def build_exposure(self, returns: pd.Series, nav: pd.Series | None = None) -> pd.Series:
        """按配置算出每日目标敞口（各层取最小合成）。"""
        parts: list[pd.Series] = []
        if self.target_vol is not None:
            parts.append(
                vol_target_exposure(
                    returns,
                    self.target_vol,
                    self.vol_lookback,
                    cap=self.vol_cap,
                    floor=self.vol_floor,
                    lag=self.lag,
                )
            )
        if self.dd_tiers:
            if nav is None:
                raise ValueError("启用 dd_tiers 时必须传 nav")
            parts.append(drawdown_exposure(nav, self.dd_tiers, recover=self.dd_recover, lag=self.lag))
        if not parts:
            return pd.Series(1.0, index=returns.index)
        return combine_exposures(*parts, cap=self.vol_cap, floor=self.min_exposure)

    def apply(self, returns: pd.Series, nav: pd.Series | None = None) -> pd.Series:
        """返回扣成本后的净收益。"""
        exposure = self.build_exposure(returns, nav)
        return apply_exposure(returns, exposure, cost_bps=self.cost_bps)
