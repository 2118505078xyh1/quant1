"""DataView —— 带**强制时点截断**的数据视图。

为什么需要它
------------
旧项目被未来函数咬过至少三次（都写在旧项目的 ``docs/history*.md`` 里，
现汇总在 ``HISTORY.md`` 第四部分与第一部分 §4）：

1. ``size_proxy`` 取「数据末尾 60 日」—— 用 2026 年的成交额排名决定
   2022 年该持有什么，夏普虚高 0.24（1.223 vs 真实的 0.979）；
2. 「历史 ≥750 日」用**全样本**天数 —— 513310 在 2022-12-22 只有
   **1 个交易日**数据，全样本看是 937 天，被当成「有 3 年历史」纳入回测；
3. ``corr_matrix(start="")`` 让 ``pd.Timestamp("")`` 变 NaT，数据被静默清空，
   聚类完全失效、退化成「按成交额取前 N」。

三次都不是算法错，是**「不小心看到了未来」**。靠人记住是无效的，
所以本项目把截断做成**类型约束**：

    view = DataView.from_db(start, end)
    cut  = view.as_of("2022-12-22")     # 只含 <= 2022-12-22 的行
    # cut 之后的任何操作都不可能看到未来数据

``as_of`` 返回**新对象**而不是就地修改 —— 旧对象仍可用于其他时点。
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    import pandas as pd

logger = logging.getLogger(__name__)

#: ``stocks_data`` 里全部 K 线列。
PRICE_COLUMNS: tuple[str, ...] = (
    "open",
    "close",
    "high",
    "low",
    "hfq_open",
    "hfq_close",
    "hfq_high",
    "hfq_low",
    "volume",
    "value",
)


class DataView:
    """一个不可变的、带时点语义的数据视图。

    Args:
        frame: 长表，必须含 ``date`` / ``code`` 两列。
        as_of: 视图的「当前时点」。``None`` 表示未截断（**只能用于
            全样本分析，不能进回测**）。

    Raises:
        ValueError: 缺少必需列，或 ``as_of`` 之后还有数据。

    Note:
        **构造时会校验**：若 ``as_of`` 已设定，frame 里不能有超过它的行。
        这条校验让「忘记截断」在**构造时**就暴露，而不是等到结果反常才发现。
    """

    __slots__ = ("_frame", "_as_of")

    def __init__(self, frame: pd.DataFrame, as_of: str | None = None) -> None:
        """构造并校验。"""
        import pandas as pd

        if frame is None or len(frame) == 0:
            raise ValueError("DataView 不能接受空数据")
        missing = [c for c in ("date", "code") if c not in frame.columns]
        if missing:
            raise ValueError(f"DataView 缺少必需列：{missing}")

        work = frame.copy()
        work["date"] = pd.to_datetime(work["date"])
        work = work.sort_values(["date", "code"], kind="stable").reset_index(drop=True)

        if as_of is not None:
            cut = pd.Timestamp(as_of)
            if pd.isna(cut):
                raise ValueError(f"as_of 无法解析为日期：{as_of!r}")
            leaked = work["date"] > cut
            if bool(leaked.any()):
                # 不静默截断 —— 静默截断会掩盖调用方的逻辑错误。
                raise ValueError(
                    f"DataView(as_of={as_of}) 收到 {int(leaked.sum())} 行未来数据"
                    f"（最大 {work.loc[leaked, 'date'].max().date()}）。"
                    "请用 DataView.as_of() 显式截断，或确认是否传错了数据源。"
                )
            self._frame = work
            self._as_of = cut
        else:
            self._frame = work
            self._as_of = None

    # -- 构造 --------------------------------------------------------------

    @classmethod
    def from_db(
        cls,
        start: str,
        end: str,
        table: str = "stocks_data",
        columns: Sequence[str] | None = None,
        codes: Sequence[str] | None = None,
        db_path: str | None = None,
    ) -> DataView:
        """从 DuckDB 读数据构造视图。

        Args:
            start: 起始日（含）。
            end: 结束日（含）。
            table: ``stocks_data`` / ``etf_data``。
            columns: 要读的列；``None`` 表示日期+代码+全部价格列。
            codes: 限定代码。
            db_path: 数据库路径；``None`` 用项目默认。

        Returns:
            DataView: 未截断的视图（``as_of=None``）。

        Note:
            这里**不设** ``as_of`` —— 因为一次性读全区间是合法的，
            只要后续用 :meth:`as_of` 做切片。真正的约束在切片那一步。
        """
        import pandas as pd

        from quant1.data.database import connect

        want = list(columns) if columns else ["date", "code", *PRICE_COLUMNS]
        for need in ("date", "code"):
            if need not in want:
                want.insert(0, need)
        sql = f"SELECT {', '.join(want)} FROM {table} WHERE date >= ? AND date <= ?"
        params: list[object] = [pd.Timestamp(start), pd.Timestamp(end)]
        if codes:
            placeholders = ", ".join("?" for _ in codes)
            sql += f" AND code IN ({placeholders})"
            params.extend(codes)
        # **不要 close**：``connect(read_only=True)`` 返回的是**按线程缓存的
        # 复用连接**，关掉后缓存里留的是失效句柄，下一次 from_db 会抛
        # ``Connection already closed``。统一由 ``quant1.data.close_all()`` 收尾。
        con = connect(db_path, read_only=True)
        frame = con.execute(sql, params).df()
        return cls(frame)

    # -- 时点截断 ----------------------------------------------------------

    def as_of(self, date: str) -> DataView:
        """返回只含 ``<= date`` 行的**新视图**。

        Args:
            date: 时点。

        Returns:
            DataView: 新对象，``as_of`` 设为 ``date``。

        Note:
            返回新对象而不是就地修改：同一个底层数据可以派生出多个时点视图
            （walk-forward 每期一个），互不影响。
        """
        import pandas as pd

        cut = pd.Timestamp(date)
        if pd.isna(cut):
            raise ValueError(f"date 无法解析：{date!r}")
        sub = self._frame[self._frame["date"] <= cut]
        if sub.empty:
            raise ValueError(f"as_of({date}) 之后没有任何数据（视图范围 {self.date_range}）")
        # 直接构造会因 as_of 校验再跑一次全表检查，这里已知安全，用 _from_valid
        return DataView._from_valid(sub, cut)

    @classmethod
    def _from_valid(cls, frame: pd.DataFrame, as_of) -> DataView:
        """内部用：已知数据合法时跳过一次校验（避免 walk-forward 里 O(n²)）。"""
        import pandas as pd

        obj = cls.__new__(cls)
        obj._frame = frame
        obj._as_of = pd.Timestamp(as_of) if as_of is not None else None
        return obj

    # -- 基本属性 ----------------------------------------------------------

    @property
    def frame(self) -> pd.DataFrame:
        """底层长表（**只读用途**；修改它不会影响视图语义）。"""
        return self._frame

    @property
    def as_of_date(self):
        """当前时点；``None`` 表示未截断。"""
        return self._as_of

    @property
    def date_range(self) -> tuple[object, object]:
        """``(最早日, 最晚日)``。"""
        return self._frame["date"].min(), self._frame["date"].max()

    @property
    def codes(self) -> list[str]:
        """全部代码。"""
        return sorted(self._frame["code"].unique().tolist())

    @property
    def n_codes(self) -> int:
        """代码数。"""
        return int(self._frame["code"].nunique())

    @property
    def n_dates(self) -> int:
        """交易日数。"""
        return int(self._frame["date"].nunique())

    def __len__(self) -> int:
        """行数。"""
        return len(self._frame)

    def __repr__(self) -> str:
        """人类可读表示。"""
        a, b = self.date_range
        tag = f"as_of={str(self._as_of)[:10]}" if self._as_of is not None else "未截断"
        return f"DataView({tag}, {self.n_codes} 只 × {self.n_dates} 日, {len(self)} 行)"

    # -- 派生视图 ----------------------------------------------------------

    def select(self, codes: Sequence[str] | None = None, columns: Sequence[str] | None = None) -> DataView:
        """选出部分代码/列，返回新视图。

        Args:
            codes: 保留的代码；``None`` 表示不改。
            columns: 保留的列（``date``/``code`` 总是保留）。

        Returns:
            DataView: 新视图，``as_of`` 保持不变。
        """
        work = self._frame
        if codes is not None:
            keep = set(codes)
            work = work[work["code"].isin(keep)]
        if columns is not None:
            want = ["date", "code", *[c for c in columns if c not in ("date", "code")]]
            work = work[[c for c in want if c in work.columns]]
        if work.empty:
            raise ValueError("select 之后没有数据")
        return DataView._from_valid(work.copy(), self._as_of)

    def with_column(self, name: str, values: pd.Series) -> DataView:
        """加一列派生数据（如因子值），返回新视图。

        Args:
            name: 列名。
            values: 与 ``frame`` 等长、同索引的序列。

        Returns:
            DataView: 新视图。

        Note:
            这是**因子计算结果回写**的入口。旧项目把因子列直接塞进长表造成
            「原始数据与派生数据混在一起」，无法回答「这个列从哪来」。
        """
        import pandas as pd

        if len(values) != len(self._frame):
            raise ValueError(f"列长度不匹配：{len(values)} vs {len(self._frame)}")
        work = self._frame.copy()
        work[name] = pd.Series(values).to_numpy()
        return DataView._from_valid(work, self._as_of)

    def add_factor(self, name: str, expr) -> DataView:
        """求值一个 :class:`~quant1.core.expression.Expression` 并加为列。

        Args:
            name: 因子名。
            expr: 表达式。

        Returns:
            DataView: 新视图（含新列）。

        Note:
            表达式在**当前视图**上求值，所以天然只能看到 ``as_of`` 之前的数据。
        """
        return self.with_column(name, expr.evaluate(self._frame))

    # -- 安全检查 ----------------------------------------------------------

    def ensure_no_lookahead(self, expr) -> None:
        """检查表达式的回看窗口是否超出视图可用历史。

        Args:
            expr: 表达式。

        Raises:
            ValueError: 视图历史不足。

        Note:
            回看窗口不足时，``rolling`` 会静默产生 NaN（因为 ``min_periods``），
            然后因子值全 NaN、被下游静默丢弃 —— 看起来像「这因子没用」。
            提前报错比静默丢数据好。
        """
        need = expr.lookback
        if need <= 0:
            return
        have = self.n_dates
        if have < need:
            raise ValueError(
                f"回看窗口不足：表达式需要 {need} 个交易日，" f"视图只有 {have} 个（{self.date_range[0].date()} ~ {self.date_range[1].date()}）"
            )

    def warn_on_negative_lookback(self, expr, name: str = "") -> None:
        """对含**负向 Ref**（取未来）的表达式告警。

        Args:
            expr: 表达式。
            name: 因子名（用于日志）。

        Note:
            负向 ``Ref`` 只该用在标签定义上。用在因子上就是未来函数。
            这里只告警不阻止 —— 因为标签也需要走同一条路径。
        """
        if _has_negative_shift(expr):
            logger.warning(
                "因子 %r 含负向 Ref（取未来值）—— 若这不是标签定义，就是未来函数",
                name or repr(expr),
            )


def _has_negative_shift(expr) -> bool:
    """递归检查表达式树里有没有 ``Ref(_, n<0)``。"""
    from quant1.core.expression import Ref, _BinaryOp, _UnaryOp

    if isinstance(expr, Ref):
        return expr.n < 0 or _has_negative_shift(expr.child)
    if isinstance(expr, _BinaryOp):
        return _has_negative_shift(expr.left) or _has_negative_shift(expr.right)
    if isinstance(expr, _UnaryOp):
        return _has_negative_shift(expr.child)
    child = getattr(expr, "child", None)
    if child is not None:
        return _has_negative_shift(child)
    return False


__all__ = ["PRICE_COLUMNS", "DataView"]
