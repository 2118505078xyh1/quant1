"""价格基准（复权 / 不复权）的**唯一**解析入口。

从旧项目 ``backtest/price_basis.py``（129 行）迁移。**设计文档原样保留**，
因为它记录的是一次真实的、代价很大的错误。

为什么需要这个模块
------------------
回测里有三处会各自挑价格列，历史上它们挑得不一样，于是同一份报告里出现
了两个价格体系：

============================  ==============================  ==========
使用方                        历史实现                        问题
============================  ==============================  ==========
``Cerebro``（参考引擎）        ``open`` / ``close``             不复权
``Cerebro_numba.run_compatible`` ``open`` / ``close``           不复权
基准 ``resolve_bench_values``   ``hfq_open`` / ``hfq_close``     复权
批量脚本 ``multi_stocks_dma``   ``hfq_open`` / ``hfq_close``     复权
============================  ==============================  ==========

后果是「策略净值不复权、基准复权」，超额收益直接在两个价格体系上相减。
实测 601898 / 2015-01-05 至今，同一只股票的买入持有收益：

* 不复权口径 ``+91.33%``
* 复权口径 ``+152.8%``

差 **60 个百分点以上**。这不是精度问题，是把分红再投资的收益算成了
策略的「跑输」。空仓策略会凭空产生负超额，满仓策略会凭空产生正超额。

为什么默认复权
--------------
**引擎不发放股息，也不调整股数。** 不复权价在除权日会凭空产生一个向下
跳空 —— 那不是亏损，而是「一部分市值变成了现金/股票」。实测 2015 年起
2,023 只股票买入持有：**96.8% 的复权收益更高**，中位差 **+39.76pp**，
平均 +43.54% vs +192.69%。不复权等于把分红和送转直接抹掉。

复权口径下分红再投资被计入价格，这是 backtrader / vectorbt 的通行做法。
与「持仓市值 + 现金」的会计口径不再严格对应，但绝对收益不再系统性低估。

.. warning::

   **本引擎不建模股息。** :class:`quant1.engine.walk_forward.WalkForwardEngine`
   只有 ``cash`` / ``holdings`` 两个状态，除权日不做任何现金补偿。
   所以「不复权 + 引擎已建模分红」这个说法是**错的**。

   想要正确的绝对收益，有两条路（二选一，不要混）：

   1. **改用复权价**（默认）。分红再投资被计入价格。
   2. **补股息数据**：引擎在除权日按每股派息给 ``cash`` 加钱。更精确，
      但需要分红表（当前库里没有），且要处理送转股的股数调整。

   当前选的是 1，只保证策略与基准口径一致。

口径选择的唯一规则
------------------
:func:`select_price_columns` 是唯一的挑列逻辑，引擎与基准都必须调它。
想换口径只改这一处，不会再出现「改了一边忘了另一边」。
"""

from __future__ import annotations

import logging

import pandas as pd

logger = logging.getLogger(__name__)

#: 复权列前缀：``stocks_data_all`` 里是 ``hfq_open`` / ``hfq_close`` 等。
ADJUSTED_PREFIX = "hfq_"

#: 默认口径：``True`` = 后复权。理由见模块 docstring。
DEFAULT_ADJUSTED = True

#: 基础价格列的后缀。
BASE_FIELDS: tuple[str, ...] = ("open", "close")


def price_columns(adjusted: bool = DEFAULT_ADJUSTED) -> dict[str, str]:
    """返回 ``{逻辑名: 实际列名}`` 映射。

    Args:
        adjusted: ``True`` 取 ``hfq_*`` 复权列；``False`` 取原始列。

    Returns:
        dict[str, str]: 形如 ``{"open": "open", "close": "close"}`` 或
        ``{"open": "hfq_open", "close": "hfq_close"}``。
    """
    if not adjusted:
        return {field: field for field in BASE_FIELDS}
    return {field: f"{ADJUSTED_PREFIX}{field}" for field in BASE_FIELDS}


def select_price_columns(frame: pd.DataFrame, adjusted: bool = DEFAULT_ADJUSTED) -> list[str]:
    """挑出本表实际可用的价格列名（保持 ``open``、``close`` 顺序）。

    Args:
        frame: 行情表。
        adjusted: 是否需要复权列。

    Returns:
        list[str]: ``["open", "close"]`` 或 ``["hfq_open", "hfq_close"]``。

    Raises:
        ValueError: ``adjusted=True`` 但表中缺 ``hfq_open``/``hfq_close``。

    Note:
        **缺少复权列时抛异常，不静默退回原始列。** 静默退回会让「以为在跑
        复权口径」的用户拿到不复权结果，属于最坏的一种失败 —— 数字看上去
        完全正常，只是系统性偏低 40 个百分点。
    """
    mapping = price_columns(adjusted)
    cols = [mapping["open"], mapping["close"]]
    if adjusted:
        missing = [c for c in cols if c not in frame.columns]
        if missing:
            raise ValueError(f"需要复权列但表中缺少：{missing}；请改用 adjusted=False 或补列")
    return cols


def describe_basis(adjusted: bool = DEFAULT_ADJUSTED) -> str:
    """一句话描述当前口径（写进报告，避免事后分不清）。

    Args:
        adjusted: 是否复权。

    Returns:
        str: 描述文本。
    """
    if adjusted:
        return "后复权价（hfq_*）：分红再投资计入价格；引擎不单独发放股息"
    return "不复权价（raw）：分红与送转表现为除权跳空；引擎不发放股息，绝对收益会系统性低估"


__all__ = [
    "ADJUSTED_PREFIX",
    "BASE_FIELDS",
    "DEFAULT_ADJUSTED",
    "describe_basis",
    "price_columns",
    "select_price_columns",
]
