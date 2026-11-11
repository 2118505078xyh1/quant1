"""因子库 —— **全部用表达式定义**（一行一个，对照旧项目的 30~80 行）。

对照
----
旧项目 ``factor_calc.py`` 1240 行、``factor_zoo.py`` 1597 行，
一个因子一个函数。本项目用 :mod:`quant1.core.expression`：

.. code-block:: python

    # 旧项目
    def calculate_boll_down_factor(df, M=20):
        ma = df.groupby("code")["close"].transform(lambda s: s.rolling(M).mean())
        std = df.groupby("code")["close"].transform(lambda s: s.rolling(M).std())
        return ma - 2 * std

    # 本项目
    BOLL_DOWN = Mean("hfq_close", 20) - 2 * Std("hfq_close", 20)

**这一行就是完整定义** —— 依赖、回看窗口都能自动推导。
"""

from __future__ import annotations

from quant1.core.expression import (
    CV,
    Abs,
    Corr,
    Delay,
    ElemMax,
    ElemMin,
    Expression,
    Field,
    Log,
    Max,
    Mean,
    Min,
    Rank,
    Rsquare,
    Sign,
    Std,
    ZScore,
)

#: 复权收盘价 —— 所有价格因子都用它（不复权含折算跳变，见 price_fix）。
CLOSE = Field("hfq_close")
HIGH = Field("hfq_high")
LOW = Field("hfq_low")
OPEN = Field("hfq_open")
VOLUME = Field("volume")
AMOUNT = Field("value")

#: 日收益。
RET1 = CLOSE / Delay(CLOSE, 1) - 1.0

#: 因子注册表：名字 -> 表达式。
#:
#: **全部是量价因子。** 原因：ETF 没有 PE/PB/ROE，估值/成长/质量三类
#: 共约 20 个因子**根本算不出来**。硬塞会得到全 NaN 列，合成时被静默忽略
#: —— 那等于假装用了多因子（旧项目在 ``etf_cluster_multi`` 里踩过）。
#:
#: 按类别分组，与旧项目 ``registry.CATEGORIES`` 对齐：
#: 动量 / 反转 / 通道 / 形态 / 量价 / 流动性 / 波动。
FACTORS: dict[str, Expression] = {
    # ---- 动量 ----
    "mom5": CLOSE / Delay(CLOSE, 5) - 1.0,
    "mom10": CLOSE / Delay(CLOSE, 10) - 1.0,
    "mom20": CLOSE / Delay(CLOSE, 20) - 1.0,
    "mom60": CLOSE / Delay(CLOSE, 60) - 1.0,
    "mom120": CLOSE / Delay(CLOSE, 120) - 1.0,
    # ---- 反转（负向：短期超买回落）----
    "rev5": -(CLOSE / Delay(CLOSE, 5) - 1.0),
    "rev10": -(CLOSE / Delay(CLOSE, 10) - 1.0),
    # ---- 通道（价格在区间中的位置）----
    "boll_pos20": (CLOSE - Mean(CLOSE, 20)) / (Std(CLOSE, 20) + 1e-12),
    "boll_down20": Mean(CLOSE, 20) - 2.0 * Std(CLOSE, 20),
    "boll_up20": Mean(CLOSE, 20) + 2.0 * Std(CLOSE, 20),
    "range_pos20": (CLOSE - Min(LOW, 20)) / (Max(HIGH, 20) - Min(LOW, 20) + 1e-12),
    "ma_gap5": CLOSE / (Mean(CLOSE, 5) + 1e-12) - 1.0,
    "ma_gap20": CLOSE / (Mean(CLOSE, 20) + 1e-12) - 1.0,
    "ma_gap60": CLOSE / (Mean(CLOSE, 60) + 1e-12) - 1.0,
    # ---- 形态 ----
    "upper_shadow": (HIGH - ElemMax(CLOSE, OPEN)) / (CLOSE + 1e-12),
    "lower_shadow": (ElemMin(CLOSE, OPEN) - LOW) / (CLOSE + 1e-12),
    "body_ratio": (CLOSE - OPEN) / (HIGH - LOW + 1e-12),
    "intraday": CLOSE / (OPEN + 1e-12) - 1.0,
    # ---- 量价 ----
    "pv_corr20": Corr(CLOSE, VOLUME, 20),
    "vol_ratio5_20": Mean(VOLUME, 5) / (Mean(VOLUME, 20) + 1e-12),
    "vol_ratio20_60": Mean(VOLUME, 20) / (Mean(VOLUME, 60) + 1e-12),
    # ---- 流动性 ----
    "amihud20": Mean(Abs(RET1) / (AMOUNT + 1e-12), 20) * 1e10,
    "amount_ma20": Log(Mean(AMOUNT, 20) + 1.0),
    # ---- 波动 ----
    "vol20": Std(RET1, 20),
    "vol60": Std(RET1, 60),
    "vol_ratio": Std(RET1, 20) / (Std(RET1, 60) + 1e-12),
    "mae20": Mean(Abs(CLOSE / (OPEN + 1e-12) - 1.0), 20),
    # ---- 极值/偏度代理 ----
    "max_ret20": Max(RET1, 20),
    "min_ret20": Min(RET1, 20),
    "skew_proxy20": Mean(RET1, 20) / (Std(RET1, 20) + 1e-12),
    # ---- 长期趋势 ----
    "trend60": Sign(CLOSE - Mean(CLOSE, 60)),
    "trend120": Sign(CLOSE - Mean(CLOSE, 120)),
    "above_ma120": CLOSE / (Mean(CLOSE, 120) + 1e-12) - 1.0,
    # ---- 趋势质量（R² + CV，无量纲）----
    # R²：价格对线性趋势的拟合优度（1=完美直线，0=无趋势）。高 R² + 正
    # 斜率 = 干净的上涨趋势；与 ``trend60``（只有符号）互补。
    # CV：价格相对水平的离散度（无量纲波动）。CV 低 = 走势平稳。
    # 注意 CV 用于**价格水平**序列（均值恒正）；收益序列均值≈0，不适用。
    #
    # **必须追加在字典末尾**：registry 的 fid 按 ``FACTORS`` 的枚举顺序分配
    # （「编号只追加不重排」，见 ``factors/registry.py``）。插在中部会把
    # ``trend60``/``trend120``/``above_ma120`` 的 f31~f33 静默重排成别的编号。
    "rsquare60": Rsquare(CLOSE, 60),
    "cv20": CV(CLOSE, 20),
    "cv60": CV(CLOSE, 60),
}

#: 因子类别映射（供分组报告用）。
CATEGORIES: dict[str, list[str]] = {
    "动量": ["mom5", "mom10", "mom20", "mom60", "mom120"],
    "反转": ["rev5", "rev10"],
    "通道": ["boll_pos20", "boll_down20", "boll_up20", "range_pos20", "ma_gap5", "ma_gap20", "ma_gap60"],
    "形态": ["upper_shadow", "lower_shadow", "body_ratio", "intraday"],
    "量价": ["pv_corr20", "vol_ratio5_20", "vol_ratio20_60"],
    "流动性": ["amihud20", "amount_ma20"],
    "波动": ["vol20", "vol60", "vol_ratio", "mae20"],
    "极值": ["max_ret20", "min_ret20", "skew_proxy20"],
    "趋势质量": ["rsquare60", "cv20", "cv60"],
    "趋势": ["trend60", "trend120", "above_ma120"],
}


def get(name: str) -> Expression:
    """按名字取因子表达式。

    Args:
        name: 因子名。

    Returns:
        Expression: 表达式。

    Raises:
        KeyError: 名字不存在（附上可选列表）。
    """
    if name not in FACTORS:
        raise KeyError(f"未知因子 {name!r}；可选：{sorted(FACTORS)[:20]} ...")
    return FACTORS[name]


def category_of(name: str) -> str:
    """查因子属于哪一类。

    Args:
        name: 因子名。

    Returns:
        str: 类别名；未分类返回 ``"未分类"``。
    """
    for cat, names in CATEGORIES.items():
        if name in names:
            return cat
    return "未分类"


def all_dependencies(names: list[str] | None = None) -> tuple[str, ...]:
    """求一组因子需要的全部原始列。

    Args:
        names: 因子名列表；``None`` 表示全部。

    Returns:
        tuple[str, ...]: 列名（去重）。

    Note:
        学自 qlib 的 ``get_longest_back_rolling``：调用方要提前知道需要
        哪些列、多长回看，才能准备数据。旧项目靠人记住「这个因子要 close」。
    """
    keys = names if names is not None else list(FACTORS)
    deps: list[str] = []
    for k in keys:
        for d in FACTORS[k].dependencies:
            if d not in deps:
                deps.append(d)
    return tuple(deps)


def max_lookback(names: list[str] | None = None) -> int:
    """求一组因子的最长回看窗口。

    Args:
        names: 因子名列表；``None`` 表示全部。

    Returns:
        int: 交易日数。
    """
    keys = names if names is not None else list(FACTORS)
    return max((FACTORS[k].lookback for k in keys), default=0)


#: 常用的 **A 股实测有效**方向（正号 = 分数越大越好）。
#:
#: 来源：旧项目对 145 个因子做过 5 分位年化曲线，发现 **104/145（71.7%）
#: 是倒 U 型**，只有 5 个单调。这里给的是「按旧项目实测方向」的默认符号，
#: **但方向必须在样本内确定后固定，不能每期重选**（那是未来函数）。
DEFAULT_SIGNS: dict[str, float] = {
    "mom20": 1.0,
    "mom60": 1.0,
    "mom120": 1.0,
    "rev5": 1.0,
    "rev10": 1.0,
    "vol20": -1.0,
    "vol60": -1.0,
    "amihud20": -1.0,
    "boll_pos20": 1.0,
    "ma_gap60": 1.0,
    "trend120": 1.0,
    "above_ma120": 1.0,
}


def default_sign(name: str) -> float:
    """取因子的默认方向。

    Args:
        name: 因子名。

    Returns:
        float: ``1.0``（正向）或 ``-1.0``（反向）。

    Note:
        未在 ``DEFAULT_SIGNS`` 里的因子返回 ``1.0``。**不要**用样本内 IC
        自动定方向后又拿同一段数据回测 —— 旧项目已因这类做法虚高过。
    """
    return float(DEFAULT_SIGNS.get(name, 1.0))


def composite(names: list[str], weights: dict[str, float] | None = None, rank_space: bool = True) -> Expression:
    """把多个因子合成一个表达式（截面秩标准化后加权平均）。

    Args:
        names: 因子名列表。
        weights: 权重；``None`` 表示等权。会被归一化。
        rank_space: 是否先做截面百分位秩（**推荐 True**）。

    Returns:
        Expression: 合成分数表达式。

    Note:
        用**截面秩**而不是 z-score：旧项目实测 104/145 个因子呈倒 U 型，
        极值段反而是噪声，秩变换天然压缩极值。学自 qlib 的 ``CSRankNorm``。

        **不要在这里做「按 IC 加权」** —— IC 是样本内算的，拿它加权再回测
        同一段就是未来函数。要动态加权必须走 walk-forward（旧项目
        ``walk_forward_composite`` 就是这么做的，用训练期 IC）。
    """
    if not names:
        raise ValueError("至少给一个因子")
    if weights is None:
        w = {n: 1.0 for n in names}
    else:
        w = {n: float(weights.get(n, 0.0)) for n in names}
    tot = sum(abs(v) for v in w.values())
    if tot <= 0:
        raise ValueError("权重和为 0")
    expr: Expression | None = None
    for n in names:
        wn = w[n] / tot
        if abs(wn) < 1e-12:
            continue
        piece: Expression = Rank(FACTORS[n]) if rank_space else ZScore(FACTORS[n])
        term = piece * wn
        expr = term if expr is None else expr + term
    if expr is None:
        raise ValueError("所有权重都被截断为 0")
    return expr


__all__ = [
    "AMOUNT",
    "CATEGORIES",
    "CLOSE",
    "DEFAULT_SIGNS",
    "FACTORS",
    "HIGH",
    "LOW",
    "OPEN",
    "RET1",
    "VOLUME",
    "all_dependencies",
    "category_of",
    "composite",
    "default_sign",
    "get",
    "max_lookback",
]
