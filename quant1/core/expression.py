"""声明式因子表达式引擎 —— 学自 qlib 的 ``Expression`` 设计。

核心思想
--------
一个因子应该是**一行表达式**，不是一个 30~80 行的函数。:

    # 旧项目（命令式）
    def calculate_boll_down_factor(df, M=20):
        ma = df.groupby("code")["close"].transform(lambda s: s.rolling(M).mean())
        std = df.groupby("code")["close"].transform(lambda s: s.rolling(M).std())
        return ma - 2 * std

    # 本项目（声明式）
    boll_down = Mean("close", 20) - 2 * Std("close", 20)

**关键机制是运算符重载**：``__add__``/``__sub__``/``__mul__``/``__truediv__``
等返回新的 ``Expression`` 而不是数值。所以表达式可以任意嵌套组合。

与 qlib 的差别
--------------
qlib 解析**字符串**（``"Mean($close, 20)"``），本项目用 **Python 对象**。
理由：字符串需要写解析器，出错时只能报「语法错误」；Python 对象有类型检查、
IDE 补全、错误位置精确。代价是写起来字符多一点。

时点安全
--------
所有算子都是「**过去窗口**」语义（``rolling`` 而非 ``center``），
配合 :class:`~quant1.core.data_view.DataView` 的时点截断，
天然无未来函数。这是旧项目反复出问题的地方。
"""

from __future__ import annotations

import abc
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    import pandas as pd


class Expression(abc.ABC):
    """因子表达式基类。

    子类必须实现 :meth:`evaluate`。**运算符重载**让表达式可以像数值一样写。
    """

    @abc.abstractmethod
    def evaluate(self, view: pd.DataFrame) -> pd.Series:
        """在给定长表上求值。

        Args:
            view: 长表，必须含 ``code`` / ``date`` 列（其他列按需）。

        Returns:
            pd.Series: 与 ``view`` 同索引、同长度的因子值。

        Note:
            实现方**只能看 ``view`` 里的数据**。调用方负责用 ``view``
            做时点截断，实现方不需要（也不应该）自己做。
        """

    # -- 必需依赖的列，供调用方做数据准备 ---------------------------------

    @property
    def dependencies(self) -> Sequence[str]:
        """本表达式及其子树需要的原始列名。

        Returns:
            tuple[str, ...]: 列名集合（去重）。

        Note:
            学自 qlib 的 ``get_longest_back_rolling``：调用方要提前知道
            表达式需要哪些列、多长的回看窗口，才能准备数据。
            旧项目靠人记住「这个因子要 close，那个要 volume」。
        """
        return ()

    @property
    def lookback(self) -> int:
        """最长回看窗口（交易日数）。

        Returns:
            int: 0 表示只用当日数据。
        """
        return 0

    # -- 运算符重载：这是让表达式能像数值一样写的关键 ---------------------

    def to_string(self) -> str:
        """可读公式表示（默认退化为 :func:`repr`）。

        Returns:
            str: 公式文本。

        Note:
            子类（``Field``/``Constant``/``_BinaryOp``/时序与截面算子）会覆写
            成更精确的形式。基类默认用 :func:`repr`，保证任何表达式都有
            可打印的表示，不会抛 ``AttributeError``。
        """
        return repr(self)

    def _bin(self, other: object, op: Callable, symbol: str = "?") -> Expression:
        """构造二元运算表达式（统一处理常量与表达式）。

        Args:
            other: 右侧操作数（常量或表达式）。
            op: 运算函数。
            symbol: 符号名，用于 :meth:`to_string` 生成可读公式。

        Returns:
            Expression: 新表达式。
        """
        return _BinaryOp(self, _as_expr(other), op, symbol)

    def __add__(self, other: object) -> Expression:
        """加法。"""
        return self._bin(other, lambda a, b: a + b, "+")

    def __radd__(self, other: object) -> Expression:
        """反向加法（支持 ``1 + expr``）。"""
        return _as_expr(other)._bin(self, lambda a, b: a + b, "+")

    def __sub__(self, other: object) -> Expression:
        """减法。"""
        return self._bin(other, lambda a, b: a - b, "-")

    def __rsub__(self, other: object) -> Expression:
        """反向减法。"""
        return _as_expr(other)._bin(self, lambda a, b: a - b, "-")

    def __mul__(self, other: object) -> Expression:
        """乘法。"""
        return self._bin(other, lambda a, b: a * b, "*")

    def __rmul__(self, other: object) -> Expression:
        """反向乘法。"""
        return _as_expr(other)._bin(self, lambda a, b: a * b, "*")

    def __truediv__(self, other: object) -> Expression:
        """除法（分母 0 -> NaN，不抛错）。"""
        return self._bin(other, _safe_div, "/")

    def __rtruediv__(self, other: object) -> Expression:
        """反向除法。"""
        return _as_expr(other)._bin(self, _safe_div, "/")

    def __gt__(self, other: object) -> Expression:
        """大于（返回布尔表达式，供 :class:`Where` 用）。"""
        return self._bin(other, lambda a, b: a > b, ">")

    def __ge__(self, other: object) -> Expression:
        """大于等于。"""
        return self._bin(other, lambda a, b: a >= b, ">=")

    def __lt__(self, other: object) -> Expression:
        """小于。"""
        return self._bin(other, lambda a, b: a < b, "<")

    def __le__(self, other: object) -> Expression:
        """小于等于。"""
        return self._bin(other, lambda a, b: a <= b, "<=")

    def __neg__(self) -> Expression:
        """取负。"""
        return _UnaryOp(self, lambda s: -s, "-")

    def __abs__(self) -> Expression:
        """取绝对值。"""
        return Abs(self)

    def __pow__(self, other: object) -> Expression:
        """幂运算（``expr ** 2``）。"""
        return self._bin(other, lambda a, b: a**b, "**")

    def __rpow__(self, other: object) -> Expression:
        """反向幂运算（``2 ** expr``）。"""
        return _as_expr(other)._bin(self, lambda a, b: a**b, "**")

    def __and__(self, other: object) -> Expression:
        """逻辑与（布尔表达式用）。"""
        return self._bin(other, lambda a, b: a & b, "&")

    def __or__(self, other: object) -> Expression:
        """逻辑或（布尔表达式用）。"""
        return self._bin(other, lambda a, b: a | b, "|")

    def __invert__(self) -> Expression:
        """逻辑非（布尔表达式用）。"""
        return _UnaryOp(self, lambda s: ~s, "~")

    def __repr__(self) -> str:
        """人类可读表示 —— 可直接当因子名用。"""
        return f"<{type(self).__name__}>"


def _safe_div(a: pd.Series, b: pd.Series) -> pd.Series:
    """除法，分母为 0 时给 NaN 而不是 inf。

    Note:
        旧项目实测多次出现 ``inf`` 污染 IC 计算（一个 inf 能让均值变成 inf）。
        ``numpy.errstate`` 只抑制警告，不改变结果，所以这里显式替换。
    """
    import numpy as np

    with np.errstate(divide="ignore", invalid="ignore"):
        out = a / b
    return out.replace([np.inf, -np.inf], np.nan)


def _as_expr(x: object) -> Expression:
    """把常量或 DataFrame 列名转成 Expression。"""
    if isinstance(x, Expression):
        return x
    if isinstance(x, str):
        return Field(x)
    if isinstance(x, (int, float)):
        return Constant(float(x))
    raise TypeError(f"不能把 {type(x).__name__} 当成表达式：{x!r}")


# ===========================================================================
# 基础节点
# ===========================================================================


class Constant(Expression):
    """常量。

    Args:
        value: 数值。
    """

    def __init__(self, value: float) -> None:
        """保存数值。"""
        self.value = float(value)

    def evaluate(self, view: pd.DataFrame) -> pd.Series:
        """返回常数序列。"""
        import pandas as pd

        return pd.Series(self.value, index=view.index, dtype=float)

    def __repr__(self) -> str:
        """人类可读表示。"""
        return f"{self.value:g}"


class Field(Expression):
    """原始数据列。

    Args:
        name: 列名，如 ``"close"`` / ``"volume"`` / ``"hfq_close"``。
    """

    def __init__(self, name: str) -> None:
        """保存列名。"""
        self.name = str(name)

    def evaluate(self, view: pd.DataFrame) -> pd.Series:
        """取出该列。"""
        import pandas as pd

        if self.name not in view.columns:
            raise KeyError(f"表达式需要的列 {self.name!r} 不在数据里；实际列：{sorted(view.columns)[:20]}")
        return pd.to_numeric(view[self.name], errors="coerce")

    @property
    def dependencies(self) -> Sequence[str]:
        """需要本列。"""
        return (self.name,)

    def __repr__(self) -> str:
        """人类可读表示。"""
        return self.name


class _UnaryOp(Expression):
    """一元运算（内部用）。"""

    #: 符号名（子类或调用方设置），用于 :meth:`to_string`。
    symbol: str = "u"

    def __init__(self, child: Expression, op: Callable, symbol: str = "u") -> None:
        """保存子表达式与运算。"""
        self.child = child
        self.op = op
        self.symbol = symbol

    def evaluate(self, view: pd.DataFrame) -> pd.Series:
        """先算子表达式，再施加运算。"""
        return self.op(self.child.evaluate(view))

    @property
    def dependencies(self) -> Sequence[str]:
        """透传子表达式的依赖。"""
        return self.child.dependencies

    @property
    def lookback(self) -> int:
        """透传子表达式的回看。"""
        return self.child.lookback

    def __repr__(self) -> str:
        """人类可读表示。"""
        return f"{self.symbol}({self.child!r})"

    def to_string(self) -> str:
        """可读公式。"""
        return f"{self.symbol}({self.child.to_string()})"


class _BinaryOp(Expression):
    """二元运算（内部用）。"""

    def __init__(self, left: Expression, right: Expression, op: Callable, symbol: str = "?") -> None:
        """保存左右子树与运算。"""
        self.left = left
        self.right = right
        self.op = op
        self.symbol = symbol

    def evaluate(self, view: pd.DataFrame) -> pd.Series:
        """两侧求值后施加运算。"""
        return self.op(self.left.evaluate(view), self.right.evaluate(view))

    @property
    def dependencies(self) -> Sequence[str]:
        """左右依赖合并。"""
        return tuple(dict.fromkeys([*self.left.dependencies, *self.right.dependencies]))

    @property
    def lookback(self) -> int:
        """左右回看取大。"""
        return max(self.left.lookback, self.right.lookback)

    def __repr__(self) -> str:
        """人类可读表示。"""
        return f"({self.left!r} {self.symbol} {self.right!r})"

    def to_string(self) -> str:
        """可读公式（用于因子说明）。"""
        return f"({self.left.to_string()} {self.symbol} {self.right.to_string()})"


# ===========================================================================
# 逐元素算子
# ===========================================================================


class Abs(Expression):
    """绝对值。"""

    def __init__(self, child: Expression) -> None:
        """保存子表达式。"""
        self.child = child

    def evaluate(self, view: pd.DataFrame) -> pd.Series:
        """取绝对值。"""
        return self.child.evaluate(view).abs()

    @property
    def dependencies(self) -> Sequence[str]:
        """透传依赖。"""
        return self.child.dependencies

    def __repr__(self) -> str:
        """人类可读表示。"""
        return f"{type(self).__name__}({self.child!r})"

    def to_string(self) -> str:
        """可读公式。"""
        return f"{self.op_name}({self.child.to_string()})"

    #: 算子名（用于 :meth:`to_string`）。
    op_name: str = "abs"


class Log(Expression):
    """自然对数（非正值 -> NaN）。"""

    def __init__(self, child: Expression) -> None:
        """保存子表达式。"""
        self.child = child

    def evaluate(self, view: pd.DataFrame) -> pd.Series:
        """取对数，非正置 NaN。"""
        import numpy as np

        s = self.child.evaluate(view)
        return s.where(s > 0, np.nan).apply(lambda v: np.log(v) if v > 0 else np.nan)

    @property
    def dependencies(self) -> Sequence[str]:
        """透传依赖。"""
        return self.child.dependencies

    def __repr__(self) -> str:
        """人类可读表示。"""
        return f"{type(self).__name__}({self.child!r})"

    def to_string(self) -> str:
        """可读公式。"""
        return f"{self.op_name}({self.child.to_string()})"

    #: 算子名（用于 :meth:`to_string`）。
    op_name: str = "log"


class Sign(Expression):
    """符号（-1 / 0 / 1）。"""

    def __init__(self, child: Expression) -> None:
        """保存子表达式。"""
        self.child = child

    def evaluate(self, view: pd.DataFrame) -> pd.Series:
        """取符号。"""
        import numpy as np

        return np.sign(self.child.evaluate(view))

    @property
    def dependencies(self) -> Sequence[str]:
        """透传依赖。"""
        return self.child.dependencies

    def __repr__(self) -> str:
        """人类可读表示。"""
        return f"{type(self).__name__}({self.child!r})"

    def to_string(self) -> str:
        """可读公式。"""
        return f"{self.op_name}({self.child.to_string()})"

    #: 算子名（用于 :meth:`to_string`）。
    op_name: str = "sign"


class Where(Expression):
    """条件选择：``cond`` 为真取 ``a``，否则取 ``b``。"""

    def __init__(self, cond: Expression, a: Expression, b: Expression) -> None:
        """保存条件与两个分支。"""
        self.cond = cond
        self.a = a
        self.b = b

    def evaluate(self, view: pd.DataFrame) -> pd.Series:
        """按条件选择。"""
        return self.a.evaluate(view).where(self.cond.evaluate(view).astype(bool), self.b.evaluate(view))

    @property
    def dependencies(self) -> Sequence[str]:
        """合并三个子树的依赖。"""
        return tuple(dict.fromkeys([*self.cond.dependencies, *self.a.dependencies, *self.b.dependencies]))

    def __repr__(self) -> str:
        """人类可读表示。"""
        return f"Where({self.cond!r}, {self.a!r}, {self.b!r})"

    def to_string(self) -> str:
        """可读公式。"""
        return f"where({self.cond.to_string()}, {self.a.to_string()}, {self.b.to_string()})"


def _grouped_frame(view: pd.DataFrame, columns: dict[str, pd.Series]) -> pd.DataFrame:
    """构造按 ``(code, date)`` 排序的帧，并保留原始行号 ``_pos``。

    Args:
        view: 原始长表。
        columns: 需要一起排序的列，如 ``{"v": values}``。

    Returns:
        pd.DataFrame: 含 ``_pos`` / ``code`` / ``date`` 及给定列的帧。

    Note:
        **这是时序算子的正确性关键。** ``DataView`` 的行顺序是 date-major，
        而 rolling 要求每个 code 内部按时间递增。排序后必须用 ``_pos``
        还原，否则结果会按位置错配到别的股票/日期上 —— 而且不会报错。
    """
    import numpy as np
    import pandas as pd

    if "code" not in view.columns:
        raise KeyError("时序算子需要 view 含 'code' 列")
    data: dict[str, object] = {
        "_pos": np.arange(len(view)),
        "code": view["code"].to_numpy(),
        "date": view["date"].to_numpy(),
    }
    for name, values in columns.items():
        data[name] = values.to_numpy()
    return pd.DataFrame(data).sort_values(["code", "date"], kind="stable")


def _restore_series(values: pd.Series, frame: pd.DataFrame, view: pd.DataFrame) -> pd.Series:
    """把排序后的滚动结果还原到 ``view`` 的原始行序。"""
    import pandas as pd

    aligned = values.copy()
    aligned.index = frame["_pos"].to_numpy()
    aligned = aligned.sort_index()
    return pd.Series(aligned.to_numpy(), index=view.index)


class _TimeSeriesOp(Expression):
    """时序算子基类：按 ``code`` 分组做滚动，**只用过去**。

    Args:
        child: 子表达式。
        window: 窗口长度（交易日）。
        min_periods: 最少有效观测，默认 ``max(1, window // 2)``。

    Note:
        **必须 ``groupby("code")``**。旧项目用 ``df.rolling()`` 直接全表滚动，
        会把 A 股票的窗口滑到 B 股票上 —— 实测这类 bug 让 IC 虚高。
        ``groupby`` 有性能代价，但正确性优先。
    """

    #: 算子名（子类覆写），用于 :meth:`to_string`。
    op_name: str = "ts"

    def __init__(self, child: Expression, window: int, min_periods: int | None = None) -> None:
        """保存子表达式与窗口。"""
        if window < 1:
            raise ValueError(f"window 必须 >= 1：{window}")
        self.child = child
        self.window = int(window)
        self.min_periods = int(min_periods) if min_periods is not None else max(1, int(window) // 2)

    def __repr__(self) -> str:
        """人类可读表示。"""
        return f"{type(self).__name__}({self.child!r}, {self.window})"

    def to_string(self) -> str:
        """可读公式。"""
        return f"{self.op_name}({self.child.to_string()}, {self.window})"

    @property
    def dependencies(self) -> Sequence[str]:
        """透传依赖。"""
        return self.child.dependencies

    @property
    def lookback(self) -> int:
        """窗口长度计入回看。"""
        return max(self.child.lookback, self.window)

    def _grouped(self, view: pd.DataFrame) -> pd.DataFrame:
        """按 code/date 排序，并保留原始行号 ``_pos``。"""
        vals = self.child.evaluate(view)
        return _grouped_frame(view, {"v": vals})

    def _apply(self, view: pd.DataFrame, func: Callable[[pd.Series], pd.Series]) -> pd.Series:
        """分组滚动后**还原原始行序**。

        Args:
            view: 原始长表。
            func: 对每个 code 的序列做滚动运算的函数。

        Returns:
            pd.Series: 与 ``view`` 同索引的结果。
        """
        frame = self._grouped(view)
        out = frame.groupby("code", sort=False)["v"].transform(func)
        return _restore_series(out, frame, view)

    def evaluate(self, view: pd.DataFrame) -> pd.Series:
        """子类实现。"""
        raise NotImplementedError


class Mean(_TimeSeriesOp):
    """滚动均值（按 code 分组，只用过去窗口）。"""

    op_name = "mean"

    def evaluate(self, view: pd.DataFrame) -> pd.Series:
        """按 code 分组求滚动均值。"""
        return self._apply(view, lambda s: s.rolling(self.window, min_periods=self.min_periods).mean())


class Std(_TimeSeriesOp):
    """滚动标准差（样本标准差，``ddof=1``）。"""

    op_name = "std"

    def evaluate(self, view: pd.DataFrame) -> pd.Series:
        """按 code 分组求滚动标准差。"""
        return self._apply(view, lambda s: s.rolling(self.window, min_periods=self.min_periods).std(ddof=1))


class Max(_TimeSeriesOp):
    """滚动最大值。"""

    op_name = "max"

    def evaluate(self, view: pd.DataFrame) -> pd.Series:
        """按 code 分组求滚动最大。"""
        return self._apply(view, lambda s: s.rolling(self.window, min_periods=self.min_periods).max())


class Min(_TimeSeriesOp):
    """滚动最小值。"""

    op_name = "min"

    def evaluate(self, view: pd.DataFrame) -> pd.Series:
        """按 code 分组求滚动最小。"""
        return self._apply(view, lambda s: s.rolling(self.window, min_periods=self.min_periods).min())


class Sum(_TimeSeriesOp):
    """滚动求和。"""

    op_name = "sum"

    def evaluate(self, view: pd.DataFrame) -> pd.Series:
        """按 code 分组求滚动和。"""
        return self._apply(view, lambda s: s.rolling(self.window, min_periods=self.min_periods).sum())


def _finite(values):
    """把窗口转成 float 数组，并把 inf 当缺失（与 IC 引擎口径一致）。"""
    import numpy as np

    x = np.asarray(values, dtype=float)
    return np.where(np.isfinite(x), x, np.nan)


def _weighted_mean(values) -> float:
    """线性加权均值（权重 1,2,...,n，只用有效值）。"""
    import numpy as np

    x = _finite(values)
    mask = np.isfinite(x)
    if not mask.any():
        return float("nan")
    w = np.arange(1, len(x) + 1, dtype=float)[mask]
    return float(np.sum(w * x[mask]) / np.sum(w))


def _mad_window(values) -> float:
    """窗口内 MAD：``median(|x - median(x)|)``。"""
    import numpy as np

    x = _finite(values)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return float("nan")
    return float(np.median(np.abs(x - np.median(x))))


def _ols_window(values) -> tuple[float, float, float]:
    """窗口 OLS（x=0..n-1），返回 ``(slope, r2, residual_last)``。"""
    import numpy as np

    y = _finite(values)
    mask = np.isfinite(y)
    if int(mask.sum()) < 2:
        return (float("nan"), float("nan"), float("nan"))
    t = np.arange(len(y), dtype=float)[mask]
    yy = y[mask]
    if float(np.ptp(t)) <= 0:
        return (float("nan"), float("nan"), float("nan"))
    slope, intercept = np.polyfit(t, yy, 1)
    pred = slope * t + intercept
    ss_res = float(np.sum((yy - pred) ** 2))
    ss_tot = float(np.sum((yy - yy.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-18 else float("nan")
    resi = float(yy[-1] - (slope * t[-1] + intercept))
    return (float(slope), float(r2), resi)


def _slope_window(values) -> float:
    """窗口 OLS 斜率。"""
    return _ols_window(values)[0]


def _rsquare_window(values) -> float:
    """窗口 OLS R²。"""
    return _ols_window(values)[1]


def _cv_window(values) -> float:
    """窗口变异系数：``std(ddof=1) / |mean|``。

    均值 ≈ 0（价格类因子不会，但收益/价差类会）时返回 NaN ——
    CV 在均值过零时数学上无界，硬除会得到正负翻转的爆炸值。
    """
    import numpy as np

    x = _finite(values)
    x = x[np.isfinite(x)]
    if x.size < 2:
        return float("nan")
    mean = float(np.mean(x))
    if abs(mean) < 1e-12:
        return float("nan")
    return float(np.std(x, ddof=1) / abs(mean))


def _resi_window(values) -> float:
    """窗口 OLS 最后一点的残差。"""
    return _ols_window(values)[2]


def _argmax_1based(values) -> float:
    """窗口最大值的位置（1=窗口最早，n=窗口最新）。"""
    import numpy as np

    x = _finite(values)
    if not np.isfinite(x).any():
        return float("nan")
    return float(np.nanargmax(x) + 1)


def _argmin_1based(values) -> float:
    """窗口最小值的位置（1=窗口最早，n=窗口最新）。"""
    import numpy as np

    x = _finite(values)
    if not np.isfinite(x).any():
        return float("nan")
    return float(np.nanargmin(x) + 1)


class Var(_TimeSeriesOp):
    """滚动方差（样本方差，``ddof=1``）。"""

    op_name = "var"

    def evaluate(self, view: pd.DataFrame) -> pd.Series:
        """按 code 分组求滚动方差。"""
        return self._apply(view, lambda s: s.rolling(self.window, min_periods=self.min_periods).var(ddof=1))


class Skew(_TimeSeriesOp):
    """滚动偏度（pandas 无偏估计；有效值少于 3 个时为 NaN）。"""

    op_name = "skew"

    def evaluate(self, view: pd.DataFrame) -> pd.Series:
        """按 code 分组求滚动偏度。"""
        mp = max(3, self.min_periods)
        return self._apply(view, lambda s: s.rolling(self.window, min_periods=mp).skew())


class Kurt(_TimeSeriesOp):
    """滚动峰度（超额峰度；有效值少于 4 个时为 NaN）。"""

    op_name = "kurt"

    def evaluate(self, view: pd.DataFrame) -> pd.Series:
        """按 code 分组求滚动峰度。"""
        mp = max(4, self.min_periods)
        return self._apply(view, lambda s: s.rolling(self.window, min_periods=mp).kurt())


class Quantile(_TimeSeriesOp):
    """滚动分位数（``q=0.5`` 即中位数）。

    Args:
        child: 子表达式。
        window: 窗口长度。
        q: 分位点，``0 <= q <= 1``。
        min_periods: 最少有效观测。
    """

    op_name = "quantile"

    def __init__(self, child: Expression, window: int, q: float = 0.5, min_periods: int | None = None) -> None:
        """保存分位点与窗口。"""
        super().__init__(child, window, min_periods)
        if not 0.0 <= float(q) <= 1.0:
            raise ValueError(f"q 必须在 [0, 1]：{q}")
        self.q = float(q)

    def evaluate(self, view: pd.DataFrame) -> pd.Series:
        """按 code 分组求滚动分位数。"""
        return self._apply(view, lambda s: s.rolling(self.window, min_periods=self.min_periods).quantile(self.q))

    def __repr__(self) -> str:
        """人类可读表示。"""
        return f"Quantile({self.child!r}, {self.window}, q={self.q:g})"

    def to_string(self) -> str:
        """可读公式。"""
        return f"quantile({self.child.to_string()}, {self.window}, {self.q:g})"


class Med(_TimeSeriesOp):
    """滚动中位数。"""

    op_name = "med"

    def evaluate(self, view: pd.DataFrame) -> pd.Series:
        """按 code 分组求滚动中位数。"""
        return self._apply(view, lambda s: s.rolling(self.window, min_periods=self.min_periods).median())


class Mad(_TimeSeriesOp):
    """滚动 MAD（中位数绝对偏差），对极端值比标准差稳健。"""

    op_name = "mad"

    def evaluate(self, view: pd.DataFrame) -> pd.Series:
        """按 code 分组求滚动 MAD。"""
        return self._apply(view, lambda s: s.rolling(self.window, min_periods=self.min_periods).apply(_mad_window, raw=True))


class Count(_TimeSeriesOp):
    """滚动有效观测数（非 NaN 个数）。"""

    op_name = "count"

    def __init__(self, child: Expression, window: int, min_periods: int = 1) -> None:
        """默认 ``min_periods=1``：计数本身就在描述有效数据量。"""
        super().__init__(child, window, min_periods)

    def evaluate(self, view: pd.DataFrame) -> pd.Series:
        """按 code 分组统计滚动窗口内的有效值。"""
        return self._apply(view, lambda s: s.rolling(self.window, min_periods=self.min_periods).count())


class IdxMax(_TimeSeriesOp):
    """滚动最大值的位置（1=窗口最早，``window``=窗口最新）。"""

    op_name = "idxmax"

    def __init__(self, child: Expression, window: int, min_periods: int = 1) -> None:
        """默认 ``min_periods=1``，与 qlib 一致。"""
        super().__init__(child, window, min_periods)

    def evaluate(self, view: pd.DataFrame) -> pd.Series:
        """按 code 分组求滚动 argmax。"""
        return self._apply(view, lambda s: s.rolling(self.window, min_periods=self.min_periods).apply(_argmax_1based, raw=True))


class IdxMin(_TimeSeriesOp):
    """滚动最小值的位置（1=窗口最早，``window``=窗口最新）。"""

    op_name = "idxmin"

    def __init__(self, child: Expression, window: int, min_periods: int = 1) -> None:
        """默认 ``min_periods=1``，与 qlib 一致。"""
        super().__init__(child, window, min_periods)

    def evaluate(self, view: pd.DataFrame) -> pd.Series:
        """按 code 分组求滚动 argmin。"""
        return self._apply(view, lambda s: s.rolling(self.window, min_periods=self.min_periods).apply(_argmin_1based, raw=True))


class TSRank(_TimeSeriesOp):
    """时序滚动百分位秩（当前值在窗口内的位置，``(0, 1]``）。

    Note:
        与 :class:`Rank` 不同：``Rank`` 是**截面**秩（同一天跨股票），
        本算子才是 qlib 的 ``Rank`` 语义（同一股票跨时间）。
    """

    op_name = "ts_rank"

    def __init__(self, child: Expression, window: int, min_periods: int = 1) -> None:
        """默认 ``min_periods=1``，与 qlib 一致。"""
        super().__init__(child, window, min_periods)

    def evaluate(self, view: pd.DataFrame) -> pd.Series:
        """按 code 分组求滚动百分位秩。"""
        return self._apply(view, lambda s: s.rolling(self.window, min_periods=self.min_periods).rank(pct=True))


class WMA(_TimeSeriesOp):
    """线性加权移动平均（权重 ``1,2,...,window``，越新权重越大）。"""

    op_name = "wma"

    def __init__(self, child: Expression, window: int, min_periods: int = 1) -> None:
        """默认 ``min_periods=1``，与 qlib 一致。"""
        super().__init__(child, window, min_periods)

    def evaluate(self, view: pd.DataFrame) -> pd.Series:
        """按 code 分组求线性加权均值。"""
        return self._apply(view, lambda s: s.rolling(self.window, min_periods=self.min_periods).apply(_weighted_mean, raw=True))


class EMA(_TimeSeriesOp):
    """指数移动平均（``span=window``，pandas/qlib 默认 ``adjust=True``）。"""

    op_name = "ema"

    def __init__(self, child: Expression, window: int, min_periods: int = 1) -> None:
        """默认 ``min_periods=1``，与 qlib 一致。"""
        super().__init__(child, window, min_periods)

    def evaluate(self, view: pd.DataFrame) -> pd.Series:
        """按 code 分组求 EMA。"""
        return self._apply(view, lambda s: s.ewm(span=self.window, min_periods=self.min_periods, adjust=True).mean())


class Slope(_TimeSeriesOp):
    """滚动线性回归斜率（x=0..window-1，对当前窗口做 OLS）。"""

    op_name = "slope"

    def __init__(self, child: Expression, window: int, min_periods: int | None = None) -> None:
        """窗口至少 2。"""
        if window < 2:
            raise ValueError(f"Slope 的 window 至少 2：{window}")
        super().__init__(child, window, min_periods if min_periods is not None else max(2, int(window) // 2))

    def evaluate(self, view: pd.DataFrame) -> pd.Series:
        """按 code 分组求滚动斜率。"""
        return self._apply(view, lambda s: s.rolling(self.window, min_periods=self.min_periods).apply(_slope_window, raw=True))


class Rsquare(_TimeSeriesOp):
    """滚动线性回归 R²（常数窗口为 NaN，与 qlib 一致）。"""

    op_name = "rsquare"

    def __init__(self, child: Expression, window: int, min_periods: int | None = None) -> None:
        """窗口至少 2。"""
        if window < 2:
            raise ValueError(f"Rsquare 的 window 至少 2：{window}")
        super().__init__(child, window, min_periods if min_periods is not None else max(2, int(window) // 2))

    def evaluate(self, view: pd.DataFrame) -> pd.Series:
        """按 code 分组求滚动 R²。"""
        return self._apply(view, lambda s: s.rolling(self.window, min_periods=self.min_periods).apply(_rsquare_window, raw=True))


class CV(_TimeSeriesOp):
    """滚动变异系数（coefficient of variation）：``std(ddof=1) / |mean|``。

    补齐「拟合优度 R² + 变异系数 CV」组合里的 CV —— R² 衡量趋势的
    「干净程度」，CV 衡量「相对于水平的离散程度」。两者都无量纲，
    可以直接进多因子合成的秩空间。

    Note:
        均值 ≈ 0 时为 NaN（见 :func:`_cv_window`）—— CV 在均值过零时
        无界。价格类因子（如 ``hfq_close``）的均值恒正，不受影响；
        收益类因子（如 ``RET1``）长期均值接近 0，**慎用于收益序列**。
    """

    op_name = "cv"

    def __init__(self, child: Expression, window: int, min_periods: int | None = None) -> None:
        """窗口至少 2（除数为均值，需要至少两点才能算 std）。"""
        if window < 2:
            raise ValueError(f"CV 的 window 至少 2：{window}")
        super().__init__(child, window, min_periods if min_periods is not None else max(2, int(window) // 2))

    def evaluate(self, view: pd.DataFrame) -> pd.Series:
        """按 code 分组求滚动 CV。"""
        return self._apply(view, lambda s: s.rolling(self.window, min_periods=self.min_periods).apply(_cv_window, raw=True))


class Resi(_TimeSeriesOp):
    """滚动线性回归残差（窗口最后一点相对拟合值的偏差）。"""

    op_name = "resi"

    def __init__(self, child: Expression, window: int, min_periods: int | None = None) -> None:
        """窗口至少 2。"""
        if window < 2:
            raise ValueError(f"Resi 的 window 至少 2：{window}")
        super().__init__(child, window, min_periods if min_periods is not None else max(2, int(window) // 2))

    def evaluate(self, view: pd.DataFrame) -> pd.Series:
        """按 code 分组求滚动残差。"""
        return self._apply(view, lambda s: s.rolling(self.window, min_periods=self.min_periods).apply(_resi_window, raw=True))


class Ref(Expression):
    """引用 ``n`` 期前的值（``n>0``）或 ``n`` 期后（``n<0``，慎用）。

    Args:
        child: 子表达式。
        n: 偏移期数。

    Note:
        ``n < 0`` 是**取未来值** —— 只该用在**标签**定义上（如
        ``Ref("close", -2) / Ref("close", -1) - 1`` 表示「次日买入、隔日卖出」
        的收益）。用在因子上就是未来函数。本类不阻止，但
        :meth:`DataView.ensure_no_lookahead` 会检查。
    """

    def __init__(self, child: Expression, n: int) -> None:
        """保存子表达式与偏移。"""
        self.child = child
        self.n = int(n)

    def evaluate(self, view: pd.DataFrame) -> pd.Series:
        """按 code 分组做位移，并把结果还原到原始行序。"""
        vals = self.child.evaluate(view)
        f = _grouped_frame(view, {"v": vals})
        # shift(n): n>0 取过去，n<0 取未来（pandas 的语义正是如此）
        out = f.groupby("code", sort=False)["v"].transform(lambda s: s.shift(self.n))
        return _restore_series(out, f, view)

    @property
    def dependencies(self) -> Sequence[str]:
        """透传依赖。"""
        return self.child.dependencies

    @property
    def lookback(self) -> int:
        """正向偏移计入回看；负偏移是未来，回看记 0。"""
        return self.child.lookback + (self.n if self.n > 0 else 0)

    def __repr__(self) -> str:
        """人类可读表示。"""
        return f"Ref({self.child!r}, {self.n})"

    def to_string(self) -> str:
        """可读公式。"""
        kind = "delay" if isinstance(self, Delay) else "ref"
        return f"{kind}({self.child.to_string()}, {self.n})"


class Delay(Ref):
    """``Ref(child, n)`` 的别名，语义更清楚（延迟 n 期）。"""

    def __init__(self, child: Expression, n: int) -> None:
        """直接复用 Ref。"""
        super().__init__(child, n)


class Delta(Ref):
    """滚动差分：``child(t) - child(t-n)``。"""

    def __init__(self, child: Expression, n: int) -> None:
        """差值至少要回看 1 期。"""
        if int(n) < 1:
            raise ValueError(f"Delta 的 n 必须 >= 1：{n}")
        super().__init__(child, n)

    def evaluate(self, view: pd.DataFrame) -> pd.Series:
        """按 code 分组求 n 期差分，并还原原始行序。"""
        vals = self.child.evaluate(view)
        f = _grouped_frame(view, {"v": vals})
        out = f.groupby("code", sort=False)["v"].transform(lambda s: s - s.shift(self.n))
        return _restore_series(out, f, view)

    def to_string(self) -> str:
        """可读公式。"""
        return f"delta({self.child.to_string()}, {self.n})"


class _PairwiseRollingOp(Expression):
    """两个序列的滚动二元算子基类（``Corr`` / ``Cov`` 的公共部分）。

    Args:
        left: 左序列。
        right: 右序列。
        window: 窗口长度。
        min_periods: 最少有效观测；``None`` 用 ``max(2, window // 2)``。

    Note:
        ``Corr`` 与 ``Cov`` 原先各自写了一份**逐字相同**的 ``__init__``
        （含同样的 ``window < 2`` 校验与同样的 ``min_periods`` 默认推导）。
        两处默认值分开写，任何一处被改成 ``max(1, ...)`` 都不会报错，
        只会让相关与协方差用不同的最小观测口径。合并到基类后只有一份。
    """

    #: 短名（用于 ``repr`` 与 ``to_string``），子类覆写。
    op_name: str = "pair"

    def __init__(self, left: Expression, right: Expression, window: int, min_periods: int | None = None) -> None:
        """保存两侧与窗口。"""
        if window < 2:
            raise ValueError(f"窗口至少 2：{window}")
        self.left = left
        self.right = right
        self.window = int(window)
        self.min_periods = int(min_periods) if min_periods is not None else max(2, int(window) // 2)

    def _rolling(self, a: pd.Series, b: pd.Series) -> pd.Series:
        """子类实现：给定两条已按 code 分组的序列，返回滚动结果。"""
        raise NotImplementedError

    def evaluate(self, view: pd.DataFrame) -> pd.Series:
        """按 code 分组求滚动二元运算，并把结果还原到原始行序。"""

        a = self.left.evaluate(view)
        b = self.right.evaluate(view)
        f = _grouped_frame(view, {"a": a, "b": b})
        op = self._rolling

        def _per_code(g: pd.DataFrame) -> pd.Series:
            return op(g["a"], g["b"])

        out = f.groupby("code", sort=False)[["a", "b"]].apply(_per_code)
        out = out.reset_index(level=0, drop=True).reindex(f.index)
        return _restore_series(out, f, view)

    @property
    def dependencies(self) -> Sequence[str]:
        """合并两侧依赖。"""
        return tuple(dict.fromkeys([*self.left.dependencies, *self.right.dependencies]))

    @property
    def lookback(self) -> int:
        """窗口计入回看。"""
        return max(self.left.lookback, self.right.lookback, self.window)

    def __repr__(self) -> str:
        """人类可读表示。"""
        return f"{type(self).__name__}({self.left!r}, {self.right!r}, {self.window})"

    def to_string(self) -> str:
        """可读公式。"""
        return f"{self.op_name}({self.left.to_string()}, {self.right.to_string()}, {self.window})"


class Corr(_PairwiseRollingOp):
    """两个序列的滚动相关系数（按 code 分组）。

    Args:
        left: 左序列。
        right: 右序列。
        window: 窗口长度。
        min_periods: 最少有效观测。
    """

    op_name = "corr"

    def _rolling(self, a: pd.Series, b: pd.Series) -> pd.Series:
        """滚动相关。"""
        return a.rolling(self.window, min_periods=self.min_periods).corr(b)


class Cov(_PairwiseRollingOp):
    """两个序列的滚动协方差（按 code 分组）。

    Args:
        left: 左序列。
        right: 右序列。
        window: 窗口长度。
        min_periods: 最少有效观测。
    """

    op_name = "cov"

    def _rolling(self, a: pd.Series, b: pd.Series) -> pd.Series:
        """滚动协方差（``ddof=1``，与 pandas 默认一致）。"""
        return a.rolling(self.window, min_periods=self.min_periods).cov(b)


class _CrossSectionOp(Expression):
    """截面算子基类：**逐日**独立计算，不跨日。"""

    #: 算子名（子类覆写）。
    op_name: str = "cs"

    def __repr__(self) -> str:
        """人类可读表示。"""
        return f"{type(self).__name__}({self.child!r})"

    def to_string(self) -> str:
        """可读公式。"""
        return f"{self.op_name}({self.child.to_string()})"

    def __init__(self, child: Expression) -> None:
        """保存子表达式。"""
        self.child = child

    @property
    def dependencies(self) -> Sequence[str]:
        """透传依赖。"""
        return self.child.dependencies

    @property
    def lookback(self) -> int:
        """截面算子不增加回看。"""
        return self.child.lookback


class _ElemBinaryOp(Expression):
    """**逐元素**二元算子基类（``ElemMax`` / ``ElemMin`` 的公共部分）。

    Args:
        a / b: 两个表达式。

    Note:
        两者原先各有一份逐字相同的 ``__init__`` / ``dependencies`` /
        ``__repr__``，只有 ``np.maximum`` vs ``np.minimum`` 与 ``op_name``
        不同。重复的代价不是行数，而是「新增一个逐元素算子时又要复制三处」。
    """

    #: 短名（用于 ``to_string``），子类覆写。
    op_name: str = "elem"

    def __init__(self, a: Expression, b: Expression) -> None:
        """保存两侧。"""
        self.a = a
        self.b = b

    def _combine(self, left, right):
        """子类实现：逐元素合并。"""
        raise NotImplementedError

    def evaluate(self, view: pd.DataFrame) -> pd.Series:
        """逐元素合并。"""
        import pandas as pd

        return pd.Series(self._combine(self.a.evaluate(view), self.b.evaluate(view)), index=view.index)

    @property
    def dependencies(self) -> Sequence[str]:
        """合并依赖。"""
        return tuple(dict.fromkeys([*self.a.dependencies, *self.b.dependencies]))

    @property
    def lookback(self) -> int:
        """两侧回看取大（逐元素运算不额外增加窗口）。"""
        return max(self.a.lookback, self.b.lookback)

    def __repr__(self) -> str:
        """人类可读表示。"""
        return f"{type(self).__name__}({self.a!r}, {self.b!r})"

    def to_string(self) -> str:
        """可读公式。"""
        return f"{self.op_name}({self.a.to_string()}, {self.b.to_string()})"


class ElemMax(_ElemBinaryOp):
    """**逐元素**取大（两个表达式对应位置比大小）。

    Args:
        a / b: 两个表达式。

    Note:
        与 :class:`Max` 的区别：``Max(child, 20)`` 是**时序滚动**最大，
        ``ElemMax(a, b)`` 是**逐行**取大。两者同名会让
        ``Max(CLOSE, OPEN)`` 这种写法含义不清 —— 旧项目的函数式风格没
        这个问题（因为要显式传 window），但表达式风格需要区分。
    """

    op_name = "emax"

    def _combine(self, left, right):
        """逐元素取大。"""
        import numpy as np

        return np.maximum(left, right)


class ElemMin(_ElemBinaryOp):
    """**逐元素**取小。"""

    op_name = "emin"

    def _combine(self, left, right):
        """逐元素取小。"""
        import numpy as np

        return np.minimum(left, right)


class Rank(_CrossSectionOp):
    """截面百分位秩（0~1），逐日计算。

    Note:
        学自 qlib 的 ``CSRankNorm``。**秩比 z-score 稳健** ——
        旧项目实测 104/145 个因子呈倒 U 型，极值段反而是噪声，
        秩变换天然压缩极值。

        这是**截面**秩（同一天跨股票）；qlib 的时序 ``Rank`` 在本项目叫
        :class:`TSRank`（同一股票跨时间）。
    """

    op_name = "rank"

    def evaluate(self, view: pd.DataFrame) -> pd.Series:
        """逐日求百分位秩。"""
        import pandas as pd

        vals = self.child.evaluate(view)
        f = pd.DataFrame({"date": view["date"].to_numpy(), "v": vals.to_numpy()}, index=view.index)
        return f.groupby("date", sort=False)["v"].rank(pct=True)


class ZScore(_CrossSectionOp):
    """截面 z 分数（减均值除标准差），逐日计算。"""

    op_name = "zscore"

    def evaluate(self, view: pd.DataFrame) -> pd.Series:
        """逐日标准化。"""
        import pandas as pd

        vals = self.child.evaluate(view)
        f = pd.DataFrame({"date": view["date"].to_numpy(), "v": vals.to_numpy()}, index=view.index)

        def _z(s: pd.Series) -> pd.Series:
            std = s.std(ddof=1)
            return (s - s.mean()) / std if std and std > 1e-12 else s * 0.0

        return f.groupby("date", sort=False)["v"].transform(_z)


__all__ = [
    "Abs",
    "Cov",
    "Count",
    "CV",
    "Delta",
    "ElemMax",
    "ElemMin",
    "EMA",
    "Constant",
    "Corr",
    "Delay",
    "Expression",
    "Field",
    "IdxMax",
    "IdxMin",
    "Kurt",
    "Log",
    "Mad",
    "Max",
    "Mean",
    "Med",
    "Min",
    "Quantile",
    "Rank",
    "Ref",
    "Resi",
    "Rsquare",
    "Sign",
    "Skew",
    "Slope",
    "Std",
    "Sum",
    "TSRank",
    "Var",
    "Where",
    "WMA",
    "ZScore",
]
