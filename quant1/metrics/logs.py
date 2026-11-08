"""交易流水 -> 展示文本。

从旧项目 ``metrics/logs.py``（82 行）迁移。

**核心教训：pandas 3.x 的 ``astype(str)`` 会保留 NaN。**

旧实现依赖 ``astype(str)`` 把 NaN 变成字符串 ``"nan"``，但 pandas 3.x 起
会**保留** NaN（``Series`` 里混入 ``float``），后续 ``"<br>".join(...)``
直接抛 ``TypeError: expected str instance, float found``。

``_as_text`` 用 ``.where(notna(), "").astype(str)`` 显式补齐 —— 顺序很关键：
``mask`` 必须在 ``astype(str)`` **之前**生效，否则 NaN 已经被 pandas 保留成
非字符串值，再 mask 也来不及。
"""

from __future__ import annotations

import logging

import pandas as pd

logger = logging.getLogger(__name__)

__all__ = ["get_his_list"]

#: 成交明细需要的列。
TRADE_COLUMNS = ("date", "action", "code", "size", "price", "commission")


def _as_text(series: pd.Series, round_ndigits: int | None = None) -> pd.Series:
    """把数值列转成字符串，并把缺失值渲染成空串。

    Args:
        series: 待转换的列。
        round_ndigits: 若非 None，先四舍五入到指定小数位。

    Returns:
        pd.Series: 纯字符串列，无任何缺失值。

    Note:
        ``mask`` 必须在 ``astype(str)`` **之前**生效，否则 NaN 会被
        pandas 3.x 保留为非字符串值（见模块 docstring）。
    """
    if round_ndigits is not None:
        # 先转数值再舍入：列可能因含 None/空串而退化为 object dtype
        series = pd.to_numeric(series, errors="coerce").round(round_ndigits)
    return series.astype("object").where(series.notna(), "").astype(str)


def _fmt_date(series: pd.Series) -> pd.Series:
    """日期列格式化：时间戳只取 ``YYYY-MM-DD``，其它类型原样转字符串。

    Args:
        series: 日期列。

    Returns:
        pd.Series: 纯字符串列。

    Note:
        ``strftime`` 对 ``NaT`` 返回 ``NaT``，需补空串以免下游 join 抛
        ``TypeError``。
    """
    if pd.api.types.is_datetime64_any_dtype(series):
        return series.dt.strftime("%Y-%m-%d").where(series.notna(), "").astype(str)
    return _as_text(series)


def get_his_list(trade_df: pd.DataFrame) -> pd.Series:
    """把成交明细 DataFrame 转成人类可读的交易流水文本。

    Args:
        trade_df: 成交明细，需含 ``date``/``action``/``code``/``size``/
            ``price``/``commission`` 列；卖出/期末平仓行还需 ``pnl``。

    Returns:
        pd.Series: 每行一条流水文本（所有元素均为 ``str``，日期形如
        ``2024-01-02``），可直接嵌入 HTML 报告或打印。买入行不含盈亏信息；
        卖出/期末平仓行附带盈亏。

    Note:
        **成交量为 0 的诊断行会被跳过。** 引擎会记录 ``现金不足`` 这类
        零成交诊断行，它们不是真实成交 —— 混进流水会让读者误以为那天
        买卖过。判据用 ``size > 0`` 而不是 ``action``，因为诊断行的
        ``action`` 也可能是 ``buy``。
    """
    tradable = trade_df.loc[trade_df["size"].fillna(0) > 0]
    if tradable.empty:
        return pd.Series([], dtype=str)

    date = _fmt_date(tradable["date"])
    action = _as_text(tradable["action"])
    code = _as_text(tradable["code"])
    size = _as_text(tradable["size"])
    price = _as_text(tradable["price"], round_ndigits=2)
    commission = _as_text(tradable["commission"], round_ndigits=2)

    prefix = date + ":" + action + code + "," + size + "股@" + price + ",手续费 " + commission

    # 买入行无盈亏；卖出/期末平仓行追加盈亏（pnl 缺失时视为无盈亏）
    if "pnl" in tradable.columns:
        pnl = _as_text(tradable["pnl"], round_ndigits=2)
    else:
        pnl = pd.Series("", index=tradable.index, dtype=object)
    has_pnl = pnl != ""

    result = prefix.astype("object")
    result.loc[has_pnl] = prefix[has_pnl] + ",盈亏" + pnl[has_pnl]

    # 兜底：任何残留的非字符串值统一转成字符串
    return result.astype(str)
