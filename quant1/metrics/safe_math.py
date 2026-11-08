"""比率分母保护 —— 全项目唯一实现。

从旧项目 ``metrics/safe_math.py``（70 行）迁移。

**为什么必须「按相对量级」判断而不是绝对 epsilon**

第七十六轮实测：旧写法 ``x / (std + 1e-9)`` 在**净值恒定**的序列上
（std=0，分子是 ``0 - rf_daily``）算出 ``-1892423.03`` 的夏普 ——
它看起来像一个有效指标，会直接污染因子排序。同理，低波动序列的方差
本身就在 1e-9 量级（日波动 0.006% 时 var≈3.9e-9），加 1e-9 会让 beta
从 1.0 掉到 0.795。

**绝对 epsilon 无法同时处理这两个场景**：大到能压住恒定序列，就会
吃掉低波动序列的真实信号；小到不干扰低波动，就压不住恒定序列。
只有「相对于该序列自身的量级」这个判据能同时成立。

第八十一轮又踩了一次同一个坑：``factors/full_market.py`` 里写
``std > 0``，恒定净值时 ``std`` 是浮点噪声（1e-18），除法给出 ``1.28e14``
的夏普。**那条原则当时只写在注释里，没有固化成可复用函数** ——
所以下一个人（还是我）在新地方又写了一遍 ``> 0``。本模块存在的理由
就是让「分母保护」只有一个写法。
"""

from __future__ import annotations

import math

__all__ = ["safe_ratio"]


def safe_ratio(numerator: float, denominator: float, scale: float, *, min_rel: float = 1e-6) -> float:
    """算 ``numerator / denominator``，分母相对量级过小时返回 NaN。

    Args:
        numerator: 分子。
        denominator: 分母（标准差 / 方差 / 回撤等**非负**量）。
        scale: 分母的参考量级，通常是同序列的均值绝对值。
            ``scale=0`` 表示「没有参考量级」，此时只判 ``denominator > 0``
            —— 用于分子分母都是无量纲比率的场景。
        min_rel: 相对阈值。``denominator < |scale| * min_rel`` 即视为退化。
            默认 1e-6 的依据：真实日波动率在 1e-2 量级，1e-6 只会在
            「波动比常态小四个数量级」时才触发，那是数据错误而不是低波动策略。

    Returns:
        float: 比值；分母非有限、为负、或相对量级过小时返回 ``nan``。

    Note:
        返回 ``nan`` 而不是 ``0.0``：两者在排序与筛选里表现完全不同 ——
        ``nan`` 会被 ``dropna`` / ``sort_values`` 放到末尾，``0.0`` 会
        冒充「一个很差的真实值」。**指标无定义时必须能被区分出来。**

    Example:
        >>> safe_ratio(1.0, 0.01, 0.01)
        100.0
        >>> import math
        >>> math.isnan(safe_ratio(1.0, 0.0, 0.01))
        True
        >>> math.isnan(safe_ratio(1.0, 1e-18, 0.01))   # 浮点噪声, 不是 1e18
        True
    """
    den = float(denominator)
    if not math.isfinite(den) or den < 0.0:
        return float("nan")
    ref = abs(float(scale)) * min_rel
    if den < ref or den <= 0.0:
        return float("nan")
    return float(numerator) / den
