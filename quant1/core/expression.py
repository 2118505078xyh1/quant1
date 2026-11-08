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

    # ===========================================================================
    # 时序算子（按 code 分组 —— 这是防未来函数的关键）
    # ===========================================================================

    def __repr__(self) -> str:
        """人类可读表示。"""
        return f"Where({self.cond!r}, {self.a!r}, {self.b!r})"

    def to_string(self) -> str:
        """可读公式。"""
        return f"where({self.cond.to_string()}, {self.a.to_string()}, {self.b.to_string()})"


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

    def _grouped(self, view: pd.DataFrame) -> pd.core.groupby.SeriesGroupBy:
        """按 code 分组，并要求按 date 有序。"""
        import pandas as pd

        if "code" not in view.columns:
            raise KeyError("时序算子需要 view 含 'code' 列")
        vals = self.child.evaluate(view)
        frame = pd.DataFrame({"code": view["code"].to_numpy(), "date": view["date"].to_numpy(), "v": vals.to_numpy()})
        # 排序保证 rolling 的时间顺序正确 —— 不打乱原索引，最后用位置还原。
        frame = frame.sort_values(["code", "date"], kind="stable")
        return frame

    def evaluate(self, view: pd.DataFrame) -> pd.Series:
        """子类实现。"""
        raise NotImplementedError


class Mean(_TimeSeriesOp):
    """Mean 算子。"""

    op_name = "mean"

    """滚动均值。"""

    def evaluate(self, view: pd.DataFrame) -> pd.Series:
        """按 code 分组求滚动均值。"""
        import pandas as pd

        f = self._grouped(view)
        out = f.groupby("code", sort=False)["v"].transform(lambda s: s.rolling(self.window, min_periods=self.min_periods).mean())
        return pd.Series(out.to_numpy(), index=view.index)


class Std(_TimeSeriesOp):
    """Std 算子。"""

    op_name = "std"

    """滚动标准差（样本标准差，``ddof=1``）。"""

    def evaluate(self, view: pd.DataFrame) -> pd.Series:
        """按 code 分组求滚动标准差。"""
        import pandas as pd

        f = self._grouped(view)
        out = f.groupby("code", sort=False)["v"].transform(lambda s: s.rolling(self.window, min_periods=self.min_periods).std(ddof=1))
        return pd.Series(out.to_numpy(), index=view.index)


class Max(_TimeSeriesOp):
    """Max 算子。"""

    op_name = "max"

    """滚动最大值。"""

    def evaluate(self, view: pd.DataFrame) -> pd.Series:
        """按 code 分组求滚动最大。"""
        import pandas as pd

        f = self._grouped(view)
        out = f.groupby("code", sort=False)["v"].transform(lambda s: s.rolling(self.window, min_periods=self.min_periods).max())
        return pd.Series(out.to_numpy(), index=view.index)


class Min(_TimeSeriesOp):
    """Min 算子。"""

    op_name = "min"

    """滚动最小值。"""

    def evaluate(self, view: pd.DataFrame) -> pd.Series:
        """按 code 分组求滚动最小。"""
        import pandas as pd

        f = self._grouped(view)
        out = f.groupby("code", sort=False)["v"].transform(lambda s: s.rolling(self.window, min_periods=self.min_periods).min())
        return pd.Series(out.to_numpy(), index=view.index)


class Sum(_TimeSeriesOp):
    """Sum 算子。"""

    op_name = "sum"

    """滚动求和。"""

    def evaluate(self, view: pd.DataFrame) -> pd.Series:
        """按 code 分组求滚动和。"""
        import pandas as pd

        f = self._grouped(view)
        out = f.groupby("code", sort=False)["v"].transform(lambda s: s.rolling(self.window, min_periods=self.min_periods).sum())
        return pd.Series(out.to_numpy(), index=view.index)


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
        """按 code 分组做位移。"""
        import pandas as pd

        if "code" not in view.columns:
            raise KeyError("Ref 需要 view 含 'code' 列")
        vals = self.child.evaluate(view)
        f = pd.DataFrame({"code": view["code"].to_numpy(), "date": view["date"].to_numpy(), "v": vals.to_numpy()})
        f = f.sort_values(["code", "date"], kind="stable")
        # shift(n): n>0 取过去，n<0 取未来（pandas 的语义正是如此）
        out = f.groupby("code", sort=False)["v"].transform(lambda s: s.shift(self.n))
        return pd.Series(out.to_numpy(), index=view.index)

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


class Corr(Expression):
    """两个序列的滚动相关系数（按 code 分组）。

    Args:
        left: 左序列。
        right: 右序列。
        window: 窗口长度。
        min_periods: 最少有效观测。
    """

    def __init__(self, left: Expression, right: Expression, window: int, min_periods: int | None = None) -> None:
        """保存两侧与窗口。"""
        if window < 2:
            raise ValueError(f"窗口至少 2：{window}")
        self.left = left
        self.right = right
        self.window = int(window)
        self.min_periods = int(min_periods) if min_periods is not None else max(2, int(window) // 2)

    def evaluate(self, view: pd.DataFrame) -> pd.Series:
        """按 code 分组求滚动相关。"""
        import pandas as pd

        a = self.left.evaluate(view)
        b = self.right.evaluate(view)
        f = pd.DataFrame(
            {
                "code": view["code"].to_numpy(),
                "date": view["date"].to_numpy(),
                "a": a.to_numpy(),
                "b": b.to_numpy(),
            }
        )
        f = f.sort_values(["code", "date"], kind="stable")

        def _corr(g: pd.DataFrame) -> pd.Series:
            return g["a"].rolling(self.window, min_periods=self.min_periods).corr(g["b"])

        out = f.groupby("code", sort=False)[["a", "b"]].apply(_corr)
        out = out.reset_index(level=0, drop=True).sort_index()
        return pd.Series(out.to_numpy(), index=view.index)

    @property
    def dependencies(self) -> Sequence[str]:
        """合并两侧依赖。"""
        return tuple(dict.fromkeys([*self.left.dependencies, *self.right.dependencies]))

    @property
    def lookback(self) -> int:
        """窗口计入回看。"""
        return max(self.left.lookback, self.right.lookback, self.window)

    # ===========================================================================
    # 截面算子（同一天跨标的比较 —— 逐日独立，无需 groupby 排序）
    # ===========================================================================

    def __repr__(self) -> str:
        """人类可读表示。"""
        return f"Corr({self.left!r}, {self.right!r}, {self.window})"

    def to_string(self) -> str:
        """可读公式。"""
        return f"corr({self.left.to_string()}, {self.right.to_string()}, {self.window})"


class _CrossSectionOp(Expression):
    """截面算子基类（按日期分组）。"""

    #: 算子名（子类覆写）。
    op_name: str = "cs"

    def __repr__(self) -> str:
        """人类可读表示。"""
        return f"{type(self).__name__}({self.child!r})"

    def to_string(self) -> str:
        """可读公式。"""
        return f"{self.op_name}({self.child.to_string()})"

    """截面算子基类：**逐日**独立计算，不跨日。"""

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


class ElemMax(Expression):
    """**逐元素**取大（两个表达式对应位置比大小）。

    Args:
        a / b: 两个表达式。

    Note:
        与 :class:`Max` 的区别：``Max(child, 20)`` 是**时序滚动**最大，
        ``ElemMax(a, b)`` 是**逐行**取大。两者同名会让
        ``Max(CLOSE, OPEN)`` 这种写法含义不清 —— 旧项目的函数式风格没
        这个问题（因为要显式传 window），但表达式风格需要区分。
    """

    def __init__(self, a: Expression, b: Expression) -> None:
        """保存两侧。"""
        self.a = a
        self.b = b

    def evaluate(self, view: pd.DataFrame) -> pd.Series:
        """逐元素取大。"""
        import numpy as np
        import pandas as pd

        return pd.Series(np.maximum(self.a.evaluate(view), self.b.evaluate(view)), index=view.index)

    @property
    def dependencies(self) -> Sequence[str]:
        """合并依赖。"""
        return tuple(dict.fromkeys([*self.a.dependencies, *self.b.dependencies]))

    def __repr__(self) -> str:
        """人类可读表示。"""
        return f"{type(self).__name__}({self.a!r}, {self.b!r})"

    def to_string(self) -> str:
        """可读公式。"""
        return f"emax({self.a.to_string()}, {self.b.to_string()})"


class ElemMin(Expression):
    """**逐元素**取小。"""

    def __init__(self, a: Expression, b: Expression) -> None:
        """保存两侧。"""
        self.a = a
        self.b = b

    def evaluate(self, view: pd.DataFrame) -> pd.Series:
        """逐元素取小。"""
        import numpy as np
        import pandas as pd

        return pd.Series(np.minimum(self.a.evaluate(view), self.b.evaluate(view)), index=view.index)

    @property
    def dependencies(self) -> Sequence[str]:
        """合并依赖。"""
        return tuple(dict.fromkeys([*self.a.dependencies, *self.b.dependencies]))

    def __repr__(self) -> str:
        """人类可读表示。"""
        return f"{type(self).__name__}({self.a!r}, {self.b!r})"

    def to_string(self) -> str:
        """可读公式。"""
        return f"emin({self.a.to_string()}, {self.b.to_string()})"


class Rank(_CrossSectionOp):
    """Rank 算子。"""

    op_name = "rank"

    """截面百分位秩（0~1），逐日计算。

    Note:
        学自 qlib 的 ``CSRankNorm``。**秩比 z-score 稳健** ——
        旧项目实测 104/145 个因子呈倒 U 型，极值段反而是噪声，
        秩变换天然压缩极值。
    """

    def evaluate(self, view: pd.DataFrame) -> pd.Series:
        """逐日求百分位秩。"""
        import pandas as pd

        vals = self.child.evaluate(view)
        f = pd.DataFrame({"date": view["date"].to_numpy(), "v": vals.to_numpy()}, index=view.index)
        return f.groupby("date", sort=False)["v"].rank(pct=True)


class ZScore(_CrossSectionOp):
    """ZScore 算子。"""

    op_name = "zscore"

    """截面 z 分数（减均值除标准差），逐日计算。"""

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
    "ElemMax",
    "ElemMin",
    "Constant",
    "Corr",
    "Delay",
    "Expression",
    "Field",
    "Log",
    "Max",
    "Mean",
    "Min",
    "Rank",
    "Ref",
    "Sign",
    "Std",
    "Sum",
    "Where",
    "ZScore",
]
