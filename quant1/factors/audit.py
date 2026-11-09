"""回测结果可信度审计：三道光卡。

从旧项目 ``factors/backtest_audit.py``（276 行）迁移。

为什么需要它
------------
项目里已经出现三次「一眼惊艳、验证后归零」：

=================  ==============================  =================
案例                表面结果                        真实原因
=================  ==============================  =================
``n_groups=20``    ``group_9`` 选股贡献 +1.63pp      挑峰值（前段最优 g20、后段 g8）
``best_group=4``   混合夏普 0.897                  全样本选参 = 前视
``top1%``          37.37% / 夏普 1.755             流动性幻觉（加成交额门槛后 3.16%）
=================  ==============================  =================

**三次都不是「算错」，而是结论本身超出了数据能支持的范围。** 事后再逐个
排查成本很高（第三次是写文档时才偶然发现）。所以做成函数，让每次出结果时
顺手跑一遍。

三道光卡的分工
--------------
1. **流动性**（:func:`check_liquidity`）：组合持仓的成交额分位是否过低。
   回测引擎按开盘价成交、**默认假设无限承接**，冷门股会凭空产生收益。
2. **样本分割**（:func:`check_subperiod_split`）：前半段与后半段的最优
   是否相同。不同 = 挑峰值。
3. **参数敏感性**（:func:`check_param_neighbors`）：最优参数在相邻取值上
   是否也占优。只在单点最优 = 噪声。

**过了一道不代表全过。** 实测 ``top1%`` 的 37.37% 在 top2/3/5% 上依次是
18.44/13.96/9.97% —— 它**通过了**邻居检验，问题不是挑峰值而是流动性。

用法::

    from quant1.factors.audit import audit_backtest, format_audit

    report = audit_backtest(
        liquidity=check_liquidity(picked, amounts),
        subperiod=check_subperiod_split(curves, "2021-01-01"),
        neighbors=check_param_neighbors({1: 0.05, 3: 0.06, 5: 0.055}),
    )
    print(format_audit(report))
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from quant1.config import TRADING_DAYS_PER_YEAR

logger = logging.getLogger(__name__)

__all__ = [
    "DECAY_FAIL_RATIO",
    "DECAY_OK_RATIO",
    "LIQUIDITY_LOW_SHARE_MAX",
    "LIQUIDITY_MEDIAN_MIN",
    "LIQUIDITY_WARN_PCT",
    "SHARP_DROP_RATIO",
    "audit_backtest",
    "check_liquidity",
    "check_param_neighbors",
    "check_subperiod_split",
    "format_audit",
]

#: 组合持仓的成交额分位低于该值就计入「低分位持仓」。
#:
#: 分位按**当日全市场截面**算，所以 25% 意味着「排在后四分之一」。
LIQUIDITY_WARN_PCT = 0.25

#: 加成交额门槛后的收益衰减超过该比例就判「流动性幻觉」。
DECAY_FAIL_RATIO = 0.50

#: 衰减低于该比例判「基本稳健」。
DECAY_OK_RATIO = 0.20

#: 持仓成交额分位的**中位数**低于该值就告警。
LIQUIDITY_MEDIAN_MIN = 0.50

#: 分位低于 :data:`LIQUIDITY_WARN_PCT` 的持仓占比超过该值就告警。
LIQUIDITY_LOW_SHARE_MAX = 0.30

#: 最优参数任一侧跌幅超过该比例即判「孤立尖峰」。
#:
#: 实测阈值：``n_groups=20`` 的 ``group_9`` 与邻组差 0.48pp/1.52pp，相对
#: 6.92% 是 7%/22%（不算尖峰）；而真尖峰如 ``{1:0.05, 2:0.06, 3:0.20,
#: 4:0.055}`` 两侧跌 70%/72%。
SHARP_DROP_RATIO = 0.50

#: 样本分割时每段至少要有多少个净值点。
MIN_SEGMENT_POINTS = 20


def check_liquidity(
    picked: Sequence[tuple[Any, Sequence[str]]],
    amounts: dict[Any, pd.Series],
    label: str = "",
) -> dict[str, Any]:
    """检查组合持仓在**当日全市场成交额**里的分位。

    Args:
        picked: ``[(date, [code, ...]), ...]`` 每次调仓的持仓。
        amounts: ``{date: Series}``，当日所有股票的成交额（index=code）。
        label: 报告用的标签。

    Returns:
        dict: ``median_pct``（分位中位数）/ ``low_pct_share``（低于
        :data:`LIQUIDITY_WARN_PCT` 的占比）/ ``ok`` / ``note``。

    Note:
        **为什么看分位而不是绝对值**：2 亿元的成交额在 2016 年算充裕、
        在 2025 年只是中位。**分位是唯一跨年可比的量纲。**

        ``ok=None``（而非 ``False``）表示「没有可检查的持仓」—— 那不是
        检查失败，是数据不足。把两者混同会让「没跑起来」看起来像
        「跑起来但结论很差」。
    """
    pcts: list[float] = []
    low = 0
    total = 0
    for date, codes in picked:
        amt = amounts.get(date)
        if amt is None or len(amt) == 0:
            continue
        rank = amt.rank(pct=True)
        for code in codes:
            value = rank.get(code)
            if value is None or not np.isfinite(value):
                continue
            pcts.append(float(value))
            total += 1
            if float(value) < LIQUIDITY_WARN_PCT:
                low += 1

    if not pcts:
        return {"label": label, "ok": None, "note": "没有可检查的持仓成交额"}

    median_pct = float(np.median(pcts))
    low_share = low / total if total else float("nan")
    ok = median_pct >= LIQUIDITY_MEDIAN_MIN and low_share <= LIQUIDITY_LOW_SHARE_MAX

    notes: list[str] = []
    if median_pct < LIQUIDITY_MEDIAN_MIN:
        notes.append(f"持仓成交额分位中位 {median_pct:.0%} < {LIQUIDITY_MEDIAN_MIN:.0%}，在买冷门股")
    if low_share > LIQUIDITY_LOW_SHARE_MAX:
        notes.append(f"{low_share:.0%} 的持仓分位低于 {LIQUIDITY_WARN_PCT:.0%}")
    return {
        "label": label,
        "median_pct": median_pct,
        "low_pct_share": low_share,
        "ok": ok,
        "note": "; ".join(notes),
    }


def _segment_cagr(nav: pd.Series) -> float:
    """算一段净值的年化（以该段首值为基准）。

    Args:
        nav: 净值序列（index 为日期）。

    Returns:
        float: 年化；样本不足时返回 ``nan``。

    Note:
        除以**该段首值**而不是 1.0 —— 这里比较的是「这一段涨得多快」，
        不是「从初始资金算起的绝对收益」。前段和后段的起点本来就不同。
    """
    if len(nav) < 2:
        return float("nan")
    return float((nav.iloc[-1] / nav.iloc[0]) ** (TRADING_DAYS_PER_YEAR / max(len(nav) - 1, 1)) - 1.0)


def check_subperiod_split(curves: dict[Any, pd.Series], split: str, metric: str = "cagr") -> dict[str, Any]:
    """检查「最优曲线」在前后两段是否**同名**。

    Args:
        curves: ``{参数或组名: 归一化净值 Series}``。
        split: 分割日期（该日之前为前段）。
        metric: 比较用的指标，目前只支持 ``"cagr"``。

    Returns:
        dict: ``best_first`` / ``best_second`` / ``same`` / ``ok`` / ``note``。

    Raises:
        ValueError: ``metric`` 不是 ``"cagr"``。

    Note:
        **判据是「同一个名字在两段都最优」，不是「最优值更高」。**
        实测 ``n_groups=20`` 的 ``group_9`` 全程最优（+1.63pp），但前段最优
        是 ``group_20``、后段最优是 ``group_8`` —— ``same=False`` 就是噪声。

        最优值的绝对高低毫无意义：一段里总有某个名字最高，哪怕全是噪声。
        有意义的只有「这个选择在另一段是否还成立」。
    """
    if metric != "cagr":
        raise ValueError(f"目前只支持 metric='cagr'，收到 {metric!r}")

    scores: dict[str, dict[str, float]] = {"first": {}, "second": {}}
    for name, nav in curves.items():
        if nav is None:
            continue
        clean = nav.dropna()
        if len(clean) < 3:
            continue
        mask = clean.index < split
        for seg, m in (("first", mask), ("second", ~mask)):
            sub = clean[m]
            if len(sub) < MIN_SEGMENT_POINTS:
                continue
            value = _segment_cagr(sub / sub.iloc[0])
            if np.isfinite(value):
                scores[seg][str(name)] = value

    if not scores["first"] or not scores["second"]:
        return {"ok": None, "note": "某一段样本不足，无法比较"}

    best_first = max(scores["first"], key=lambda k: scores["first"][k])
    best_second = max(scores["second"], key=lambda k: scores["second"][k])
    same = best_first == best_second
    return {
        "best_first": best_first,
        "best_second": best_second,
        "same": same,
        "ok": same,
        "note": "" if same else f"前段最优 {best_first}、后段最优 {best_second} —— 不同 = 挑峰值",
    }


def check_param_neighbors(scores: dict[float, float], metric_name: str = "CAGR") -> dict[str, Any]:
    """检查最优参数是否在相邻取值上也占优（单调性/平滑性）。

    Args:
        scores: ``{参数值: 指标值}``，参数值必须可排序。
        metric_name: 报告用名称。

    Returns:
        dict: ``best``/``best_value``/``neighbor_ok``/``drop_left``/
        ``drop_right``/``ok``/``note``。

    Note:
        **边界点返回 ``ok=None`` 而不是失败。** 最优恰好在参数范围两端时
        它根本没有一侧邻居，既不能说「孤立尖峰」也不能说「平滑」。
        实测 ``top1%`` 那条单调序列就是因为最优恰好在最小端而被误判成
        「孤立最优」—— 要判它得往更小处扩参数范围，不是在这一层下结论。

        **只看「大于邻居」不够** —— 孤立尖峰也满足它。真正的判据是
        **两侧衰减幅度**：真信号应该在附近区间也保持高位，尖峰则一离开
        就掉一大截。用两侧相对跌幅衡量，阈值 :data:`SHARP_DROP_RATIO`。
    """
    if len(scores) < 3:
        return {"ok": None, "note": "参数点少于 3 个，无法检验邻居"}

    # **先剔除 NaN 再排 keys。** 反过来（先排 keys、再剔 vals）会让 keys 里
    # 留下值为 NaN 的参数，取邻居时 ``vals[keys[i-1]]`` 直接 KeyError。
    vals = {k: scores[k] for k in sorted(scores) if scores[k] == scores[k]}
    keys = sorted(vals)
    if len(vals) < 3:
        return {"ok": None, "note": "有效参数点少于 3 个"}

    best = max(vals, key=lambda k: vals[k])
    i = keys.index(best)
    if i == 0 or i == len(keys) - 1:
        return {
            "best": best,
            "best_value": vals[best],
            "neighbor_ok": None,
            "ok": None,
            "note": f"{metric_name}={vals[best]:.4f} 位于参数边界（没有双侧邻居），无法判断平滑性 —— 请向外扩展参数范围",
        }

    neighbor_ok = vals[best] > vals[keys[i - 1]] and vals[best] > vals[keys[i + 1]]
    span = abs(vals[best]) if abs(vals[best]) > 1e-12 else 1.0
    drop_left = (vals[best] - vals[keys[i - 1]]) / span
    drop_right = (vals[best] - vals[keys[i + 1]]) / span
    sharp = drop_left > SHARP_DROP_RATIO or drop_right > SHARP_DROP_RATIO
    neighbor_ok = bool(neighbor_ok and not sharp)

    note = ""
    if not neighbor_ok:
        if sharp:
            note = f"{metric_name}={vals[best]:.4f} 是孤立尖峰（两侧跌 {drop_left:.0%}/{drop_right:.0%}）"
        else:
            note = f"{metric_name}={vals[best]:.4f} 不高于邻居"
    return {
        "best": best,
        "best_value": vals[best],
        "neighbor_ok": neighbor_ok,
        "drop_left": float(drop_left),
        "drop_right": float(drop_right),
        "ok": neighbor_ok,
        "note": note,
    }


def audit_backtest(
    *,
    liquidity: dict[str, Any] | None = None,
    subperiod: dict[str, Any] | None = None,
    neighbors: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """汇总三道检查，给出总判定。

    Args:
        liquidity: :func:`check_liquidity` 的返回值。
        subperiod: :func:`check_subperiod_split` 的返回值。
        neighbors: :func:`check_param_neighbors` 的返回值。

    Returns:
        dict: ``checks``（各道详情）/ ``verdict``（``"pass"``/``"fail"``/
        ``"inconclusive"``）/ ``failures``（失败项名称列表）。

    Note:
        **任一道明确失败即 ``fail``（宁可错杀）。** 全部为 ``None``（数据
        不足）时是 ``inconclusive``，**不是 pass** —— 缺证据不等于证据成立。

        这一条很重要：如果「三道都没跑」也算通过，那这个函数就是一张
        永远不会拒绝的空头支票。
    """
    checks = {"liquidity": liquidity, "subperiod": subperiod, "neighbors": neighbors}
    failures = [k for k, v in checks.items() if v is not None and v.get("ok") is False]
    known = [v for v in checks.values() if v is not None and v.get("ok") is not None]

    if failures:
        verdict = "fail"
    elif known:
        verdict = "pass"
    else:
        verdict = "inconclusive"
    return {"checks": checks, "verdict": verdict, "failures": failures}


_VERDICT_TEXT = {"pass": "通过", "fail": "未通过", "inconclusive": "证据不足"}
_CHECK_NAMES = {"liquidity": "流动性", "subperiod": "样本分割", "neighbors": "参数邻居"}


def format_audit(report: dict[str, Any]) -> str:
    """把 :func:`audit_backtest` 的结果渲染成可读文本。

    Args:
        report: :func:`audit_backtest` 的返回值。

    Returns:
        str: 多行文本。

    Note:
        未知的 ``verdict`` 也输出原文而不是 ``KeyError`` —— 报告渲染崩掉
        会掩盖回测结果本身。
    """
    lines = ["=== 回测可信度审计 ==="]
    for key, res in report.get("checks", {}).items():
        name = _CHECK_NAMES.get(key, key)
        if res is None:
            lines.append(f"  {name:<10} 未检查")
            continue
        mark = {True: "✅", False: "❌"}.get(res.get("ok"), "—")
        lines.append(f"  {name:<10} {mark} {res.get('note', '')}")
    verdict = report.get("verdict", "inconclusive")
    lines.append(f"  → 总判定: {_VERDICT_TEXT.get(verdict, verdict)}")
    if report.get("failures"):
        names = [_CHECK_NAMES.get(k, k) for k in report["failures"]]
        lines.append("  → 失败项: " + ", ".join(names))
    return "\n".join(lines)
