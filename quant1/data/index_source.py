"""纳指基准（``^NDX`` 指数本身）。

为什么要单独一个模块
--------------------
旧项目把「取纳指」的内联代码写在 ``param_sweep.py`` 里，于是另一处
（``multi_factor_vs_ndx.py``）**取了别的序列**当基准 —— ``bench/纳指100.parquet``。
两者不是一回事：

===========================================  ==========================================
``^NDX``（本模块）                            ``bench/纳指100.parquet``
===========================================  ==========================================
纳斯达克 100 **指数本身**（美元计价）          场内 ETF 513100 的**人民币行情**
无汇率、无溢价                                  含汇率波动 + 场内折溢价
覆盖 2015 至今                                  只到 2025-08
===========================================  ==========================================

用错基准会让「跑赢纳指」的系统性偏离几十个百分点，而**数字看起来仍然合理**。
所以这里只提供一个来源，并强制调用方在取不到时显式说明，而不是静默退化。
"""

from __future__ import annotations

import logging
import math
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

#: 新浪接口的纳指代码（注意是 ``.NDX`` 不是 ``^NDX``）。
NDX_SYMBOL = ".NDX"
#: 一年按 365.25 天（含闰年修正）。
DAYS_PER_YEAR = 365.25


def _require_akshare() -> Any:
    """惰性导入 akshare（可选依赖）。

    Returns:
        module: akshare 模块。

    Raises:
        RuntimeError: 未安装，附带安装提示。

    Note:
        **必须惰性导入。** 本模块被 ``scripts/sweep.py`` 的模块级
        ``import`` 拉进来，若在模块级导入 akshare，CI 只装 ``[dev]``
        时连参数扫描的常量测试都跑不了。
    """
    try:
        import akshare as ak
    except ImportError as exc:  # pragma: no cover - 依赖缺失
        raise RuntimeError("需要 akshare 取纳指基准：pip install akshare") from exc
    return ak


def fetch_ndx_daily(symbol: str = NDX_SYMBOL) -> pd.DataFrame:
    """抓纳指全历史日线。

    Args:
        symbol: 新浪符号，默认 ``.NDX``。

    Returns:
        pd.DataFrame: 列 ``date`` / ``close``，按日期升序。

    Raises:
        RuntimeError: akshare 未安装、接口报错或返回空表。
    """
    ak = _require_akshare()
    frame = ak.index_us_stock_sina(symbol=symbol)
    if frame is None or frame.empty or "date" not in frame.columns or "close" not in frame.columns:
        raise RuntimeError(f"纳指 {symbol} 返回空表或字段缺失（接口改版？）")
    out = frame.loc[:, ["date", "close"]].copy()
    out["date"] = pd.to_datetime(out["date"])
    out["close"] = pd.to_numeric(out["close"], errors="coerce")
    out = out.dropna(subset=["close"]).sort_values("date").reset_index(drop=True)
    return out


def ndx_series(start: str, end: str, symbol: str = NDX_SYMBOL) -> pd.Series | None:
    """取纳指收盘价序列（按日期索引）。

    Args:
        start: 起始日期 ``YYYY-MM-DD``。
        end: 结束日期 ``YYYY-MM-DD``。
        symbol: 新浪符号。

    Returns:
        pd.Series | None: 日期索引的收盘价；取不到或区间内不足 2 点时 ``None``。

    Note:
        **取不到返回 ``None``，不抛异常也不返回空 Series。** 调用方要能区分
        「纳指网络挂了」和「纳指在区间内没有数据」—— 前者应该提示重试，
        后者说明区间写错了。
    """
    try:
        daily = fetch_ndx_daily(symbol)
    except Exception as exc:  # noqa: BLE001 - 网络/接口异常类型不稳定
        logger.warning("取纳指失败（%s: %s），将跳过「跑赢纳指」统计", type(exc).__name__, exc)
        return None
    lo, hi = pd.Timestamp(start), pd.Timestamp(end)
    sub = daily.loc[(daily["date"] >= lo) & (daily["date"] <= hi)]
    if len(sub) < 2:
        logger.warning("纳指 %s~%s 区间内只有 %d 个数据点", start, end, len(sub))
        return None
    return pd.Series(sub["close"].to_numpy(), index=pd.DatetimeIndex(sub["date"]), name="ndx_close")


def ndx_cagr(start: str, end: str, symbol: str = NDX_SYMBOL) -> float | None:
    """取纳指在指定区间的年化收益率。

    Args:
        start: 起始日期。
        end: 结束日期。
        symbol: 新浪符号。

    Returns:
        float | None: 年化（小数）；取不到时 ``None``。

    Note:
        用 ``last / first`` 而不是 ``last / first - 1`` 之外的任何假设 ——
        起点必须真是序列首值。旧项目的 ``cagr`` 用 ``nav[-1] - 1.0``
        （隐含「起点恰好是 1.0」），那是另一个已修的 bug。
    """
    series = ndx_series(start, end, symbol)
    if series is None:
        return None
    first = float(series.iloc[0])
    last = float(series.iloc[-1])
    if not math.isfinite(first) or first <= 0 or not math.isfinite(last):
        return None
    years = (series.index[-1] - series.index[0]).days / DAYS_PER_YEAR
    if years <= 0:
        return None
    return float(last / first) ** (1.0 / years) - 1.0


__all__ = ["DAYS_PER_YEAR", "NDX_SYMBOL", "fetch_ndx_daily", "ndx_cagr", "ndx_series"]
