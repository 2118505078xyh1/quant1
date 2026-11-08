"""策略综合打分。

从旧项目 ``metrics/score_strategy.py``（136 行）迁移。

四项各按「满分线」截断后归一化到 0~100，再取平均：

* CAGR 满分线 20%
* Sharpe 满分线 2.0
* Calmar 满分线 3.0
* 最大回撤按 ``(0.30 - |dd|) / 0.30`` 线性给分，超过 30% 记 0 分

**旧实现的两个 bug（都已修）**：

1. ``sharpe_score`` 误填成**原始夏普比率**（如 2.0 而非 100.0）——
   四项里只有它在 [0, 2] 量级，平均分被系统性拉低。
2. key 名对不上：只认 ``cagr``/``sharpe_ratio``/``calmar_ratio``/``max_drawdown``，
   而权威绩效字典给的是 ``strategy_cagr``/``strategy_sharpe``/…，
   **任何真实绩效字典都打 0 分**（average_score 恒为 25）。

第三个问题：旧实现用 ``or 0.0`` 抹平「缺失」与「值为 0」，
把「没有回撤数据」误当成「回撤为 0」而**白送满分**。
"""

from __future__ import annotations

import math
from typing import Any

#: 各指标满分线。
CAGR_FULL_SCORE = 0.20
SHARPE_FULL_SCORE = 2.0
CALMAR_FULL_SCORE = 3.0
MAX_DD_FULL_SCORE = 0.30

#: 权威绩效字典 key -> 本模块内部名。
#:
#: 顺序即优先级：先找 ``strategy_*``（权威字典），再退回旧扁平 key。
KEY_ALIASES: dict[str, tuple] = {
    "cagr": ("strategy_cagr", "cagr"),
    "sharpe": ("strategy_sharpe", "sharpe", "sharpe_ratio"),
    "calmar": ("strategy_calmar", "calmar", "calmar_ratio"),
    "max_dd": ("strategy_max_dd", "max_drawdown", "max_dd"),
}


def _to_float(value: Any, default: float = 0.0) -> float:
    """把绩效字典里的值统一成 float。

    Args:
        value: 原始值，可为 ``None`` / ``float`` / ``int`` / ``str``。
        default: 无法解析时返回的默认值。

    Returns:
        float: 解析结果；百分号字符串会除以 100 转成小数。

    Note:
        兼容三种写法：数值（``0.123``）、带百分号字符串（``"12.30%"``）、
        纯数字字符串。NaN 不能当 0 参与打分 —— 会按 ``default`` 处理。
    """
    if value is None:
        return default
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return default
        if text.endswith("%"):
            try:
                return float(text[:-1]) / 100.0
            except ValueError:
                return default
        try:
            return float(text)
        except ValueError:
            return default
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    # NaN 不能当 0 参与打分
    return default if not math.isfinite(result) else result


def _pick(dict_all: dict[str, Any], name: str) -> float | None:
    """按 :data:`KEY_ALIASES` 的优先级取第一个**可用**的指标。

    Args:
        dict_all: 绩效指标字典。
        name: 内部指标名（:data:`KEY_ALIASES` 的键）。

    Returns:
        ``float | None``: 找到的第一个可解析值；一个都没有（NaN 也算没有）
        时返回 ``None``。

    Note:
        **必须区分「缺失」与「值为 0」**：值为 0 是合法输入（应参与打分），
        缺失才是 ``None``。因此不能简单地 ``or 0.0`` 抹平两者 ——
        旧实现正因如此把「没有回撤数据」误当成「回撤为 0」而白送满分。
    """
    for key in KEY_ALIASES[name]:
        if key not in dict_all or dict_all[key] is None:
            continue
        value = _to_float(dict_all[key], default=float("nan"))
        if math.isfinite(value):
            return value
    return None


def _up_score(value: float | None, full_score: float) -> float:
    """越大越好的指标按满分线归一化到 0~100。

    Args:
        value: 指标值；``None`` 表示缺失。
        full_score: 满分线。

    Returns:
        float: 0~100 得分；缺失或为负记 0 分。
    """
    if value is None:
        return 0.0
    return min(max(value, 0.0) / full_score, 1.0) * 100.0


def score_strategy(dict_all: dict) -> dict:
    """根据绩效指标字典计算策略综合得分。

    Args:
        dict_all: 绩效指标字典。推荐直接传
            :func:`quant1.metrics.performance.calculate_metrics` 的返回值
            （含 ``strategy_cagr``/``strategy_sharpe``/``strategy_calmar``/
            ``strategy_max_dd``）；也兼容旧 key。值可为小数或带 ``%`` 字符串。

    Returns:
        dict: 各项得分与 ``average_score``（0~100，越高越好）。
        值以**字符串**形式返回（保留两位小数），便于直接写入报告。

    Note:
        缺失指标一律记 0 分，**不再把「无回撤数据」当作「回撤为 0」满分**。
        这是旧实现最隐蔽的一个 bug：对一条刚起步、还没经历过回撤的策略，
        它会给出 ``maxdd_score=100``，把平均分整体抬高 25 分。
    """
    cagr = _pick(dict_all, "cagr")
    sharpe = _pick(dict_all, "sharpe")
    calmar = _pick(dict_all, "calmar")
    max_drawdown = _pick(dict_all, "max_dd")

    cagr_score = round(_up_score(cagr, CAGR_FULL_SCORE), 2)
    sharpe_score = round(_up_score(sharpe, SHARPE_FULL_SCORE), 2)
    calmar_score = round(_up_score(calmar, CALMAR_FULL_SCORE), 2)
    if max_drawdown is None:
        maxdd_score = 0.0
    else:
        maxdd_score = round(max(0.0, (MAX_DD_FULL_SCORE - abs(max_drawdown)) / MAX_DD_FULL_SCORE) * 100, 2)
    average_score = round((cagr_score + sharpe_score + calmar_score + maxdd_score) / 4, 2)

    return {
        "cagr_score": f"{cagr_score:.2f}",
        "sharpe_score": f"{sharpe_score:.2f}",
        "calmar_score": f"{calmar_score:.2f}",
        "maxdd_score": f"{maxdd_score:.2f}",
        "average_score": f"{average_score:.2f}",
    }


__all__ = [
    "CAGR_FULL_SCORE",
    "CALMAR_FULL_SCORE",
    "KEY_ALIASES",
    "MAX_DD_FULL_SCORE",
    "SHARPE_FULL_SCORE",
    "score_strategy",
]
