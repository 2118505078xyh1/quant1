"""因子计算：8 个基础因子 + 21 个 zoo 因子（统一签名：长表 → 一列 float）。

从旧项目 ``factors/factor_calc.py``（1240 行）迁移。分组滚动内核已独立到
:mod:`quant1.factors.by_code`，本模块只负责**因子语义**。

为什么用复权价
--------------
A 股除权除息极为频繁，用未复权 ``close`` 算收益率会在除权日产生假跳变。
实测全库 6,835,445 个相邻收盘价比里有 **4,618 行（0.068%）** 超出涨跌停
限制（>+21% 或 <−21%），分布在 **1,387 只股票**（占全库 1,801 只的 77%）；
其中 **4,015 行（87%）在复权口径下完全正常** —— 也就是说这八成七的
「暴跌」其实是除权，不是真跌。

这些假跳变会直接污染动量 / amihud / pvcorr / 布林 / 均线等全部价格型因子，
并进而改变 IC 的符号。更糟的是**内部不一致**：IC 的前向收益用 ``hfq_close``
算，而因子值用 ``close`` 算 —— 分子分母来自两套价格体系。

因子清单
--------
===========  ==============================================  ========
因子          定义                                            类别
===========  ==============================================  ========
``MV{p}``     ``p`` 日动量                                     动量
``bbic``      BBI 多空均线偏离度                              均线
``boll_down{M}``  布林下轨 / 收盘价                           通道
``ma{M}``     ``M`` 日均线 / 收盘价                           均线
``accrual``   ``1 - OCFPS_TTM / EPS_TTM``                     质量
``asset_turnover``  营收 / 归母净资产                         质量
``amihud{p}`` 均值(\\|收益\\|/成交额)                           流动性
``pvcorr{p}`` 相关(日收益, 成交量变化率)                        量价
===========  ==============================================  ========
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd

from quant1.factors.by_code import (
    group_codes_int,
    group_shift,
    past_return,
    pct_change_by_code,
    rolling_max_by_code,
    rolling_maxdd,
    rolling_mean_by_code,
    rolling_mean_multi,
    rolling_min_by_code,
    rolling_skew,
    rolling_std_by_code,
)

logger = logging.getLogger(__name__)

__all__ = [
    "MIN_EPS_FOR_ACCRUAL",
    "MIN_EQUITY_FOR_TURNOVER",
    "ZOO_FACTORS",
    "accrual",
    "amihud",
    "asset_turnover",
    "bbic",
    "boll_down",
    "calculate_accrual_factor",
    "calculate_amihud_factor",
    "calculate_asset_turnover_factor",
    "calculate_bbic_factor",
    "calculate_boll_down_factor",
    "calculate_ma_factor",
    "calculate_movement",
    "calculate_pv_corr_factor",
    "ma_ratio",
    "movement",
    "price_column",
    "pv_corr",
    "zoo_factor",
]

#: 应计因子要求的最小每股收益（元）。
#:
#: ``EPS_TTM`` 接近 0 时 ``OCFPS_TTM / EPS_TTM`` 会爆炸，因此要求
#: ``|EPS_TTM|`` 大于 0.01 元（即每股收益至少 1 分钱），否则置 NaN。
MIN_EPS_FOR_ACCRUAL = 0.01

#: 资产周转率要求的最小净资产（元）。
#:
#: 净资产接近 0 时营收/净资产会给出天文数字。
MIN_EQUITY_FOR_TURNOVER = 1.0


def price_column(frame: pd.DataFrame) -> str:
    """返回**计算因子时应使用的价格列名**：优先 ``hfq_close``（后复权）。

    Args:
        frame: 行情长表。

    Returns:
        str: ``"hfq_close"`` 若存在，否则退回 ``"close"``
        （便于脱离库的单测）。

    Note:
        见模块 docstring 的「为什么用复权价」—— 87% 的超限跳变在复权口径下
        完全正常。
    """
    return "hfq_close" if "hfq_close" in frame.columns else "close"


def price_series(frame: pd.DataFrame) -> pd.Series:
    """取 :func:`price_column` 指定的价格列。

    Args:
        frame: 行情长表。

    Returns:
        pd.Series: 价格序列（已转数值，坏值变 NaN）。
    """
    return pd.to_numeric(frame[price_column(frame)], errors="coerce")


# 旧名保留。
_price = price_series


# --------------------------------------------------------------------------
# 8 个基础因子
# --------------------------------------------------------------------------


def movement(frame: pd.DataFrame, period: int, past: bool = True, *, codes: np.ndarray | None = None) -> np.ndarray:
    """``period`` 日动量。

    Args:
        frame: 含 ``code`` 与价格列的长表。
        period: 回看窗口（交易日）。
        past: ``True`` 用过去价格（默认）；``False`` 用未来。
        codes: 已编码的 ``code`` 整数数组；``None`` 时自行编码。

    Returns:
        np.ndarray: 动量序列；每组前 ``period`` 行为 NaN。

    Note:
        ``past=False`` 会用到未来价格 —— 只用于**诊断**（看某个因子是否只是
        未来收益的函数），**不能进任何回测**。
    """
    px = price_series(frame)
    code_arr = codes if codes is not None else group_codes_int(frame)
    shift_val = period if past else -period
    return px.groupby(code_arr).pct_change(shift_val, fill_method=None).to_numpy(dtype=float)


def bbic(frame: pd.DataFrame, periods: Sequence[int] = (3, 6, 12, 24), *, codes: np.ndarray | None = None) -> np.ndarray:
    """BBI 多空均线偏离度：``mean(MA_p) / close``。

    Args:
        frame: 含 ``code`` 与 ``close`` 列，已按 code/date 排序。
        periods: BBI 的移动平均周期。
        codes: 已编码的 ``code`` 整数数组。

    Returns:
        np.ndarray: BBI 偏离度；预热期为 NaN。

    Note:
        **预热期必须返回 NaN，不能返回 0。** 旧实现用
        ``concat(...).sum(axis=1)``，pandas 会把全 NaN 行当成 **0** 求和，
        导致上市/回看窗口不足的前 23 个交易日产出 0.0/0.25/0.50 之类的
        **虚假因子值** —— 它们会被 IC 计算当成真实截面信号，污染 IC 均值。

        三层优化，从慢到快：

        1. ``groupby().apply()`` —— 每只股票一次 Python 回调（300 只 × 4 周期）；
        2. ``groupby().rolling()`` —— 走 Cython，但每个 (组, 周期) 仍要重建
           一次窗口索引器（实测 255 只 × 4 周期 = 1020 次）；
        3. 前缀和 —— 窗口和 = 两次前缀和相减，零索引器。实测 4 个周期
           **0.180s → 0.066s（2.7x）**，与 pandas **逐位相等**。

        4 个周期再合并成**一次**分组遍历：前缀和只算一次，实测再快 2.5 倍
        （**0.082s → 0.032s**），每个周期与单独调用逐位相等。
    """
    px = price_series(frame)
    values = px.to_numpy(dtype=float)
    code_arr = codes if codes is not None else group_codes_int(frame)
    period_list = list(periods)
    if not period_list:
        raise ValueError("periods 不能为空")
    total: np.ndarray | None = None
    for ma in rolling_mean_multi(values, code_arr, period_list):
        total = ma if total is None else total + ma
    assert total is not None  # period_list 非空，循环至少跑一次
    bbi = total / len(period_list)
    # 收盘价为 0 时结果为 NaN（否则会变成 inf）
    denominator = px.replace(0, np.nan).to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return bbi / denominator


def boll_down(frame: pd.DataFrame, period: int = 20, *, codes: np.ndarray | None = None) -> np.ndarray:
    """布林线下轨偏离度：``(MA − 2·STD) / close``。

    Args:
        frame: 含 ``code`` 与 ``close`` 列，已按 code/date 排序。
        period: 布林窗口。
        codes: 已编码的 ``code`` 整数数组。

    Returns:
        np.ndarray: 下轨偏离度。

    Note:
        用 ``groupby().rolling()`` 而不是 ``groupby().apply()``：语义完全相同，
        但走 Cython 而不是每只股票一次 Python 回调，实测 **0.31s → 0.02s**。

        试过把 mean 换成分组前缀和：实测**更慢**（**0.087s → 0.100s**）——
        mean 只省 0.004s，但拆成两个独立 rolling 调用反而多重建一次窗口
        索引器。**共享 roller 对象才是这里的关键。**
    """
    px = price_series(frame)
    code_arr = codes if codes is not None else group_codes_int(frame)
    roller = px.groupby(code_arr).rolling(window=period, min_periods=period)
    ma = roller.mean().reset_index(level=0, drop=True)
    std = roller.std().reset_index(level=0, drop=True)
    lower = ma - 2 * std
    denominator = px.replace(0, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (lower / denominator).to_numpy(dtype=float)


def ma_ratio(frame: pd.DataFrame, period: int = 10, *, codes: np.ndarray | None = None) -> np.ndarray:
    """``period`` 日均线偏离度：``MA / close``。

    Args:
        frame: 含 ``code`` 与 ``close`` 列，已按 code/date 排序。
        period: 均线窗口。
        codes: 已编码的 ``code`` 整数数组。

    Returns:
        np.ndarray: 均线偏离度。

    Note:
        前缀和快路径比 ``groupby().rolling().mean()`` 快约 4 倍，
        结果逐位相等。
    """
    px = price_series(frame)
    code_arr = codes if codes is not None else group_codes_int(frame)
    ma = rolling_mean_by_code(px.to_numpy(dtype=float), code_arr, period, period)
    denominator = px.replace(0, np.nan).to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return ma / denominator


def accrual(frame: pd.DataFrame) -> np.ndarray | None:
    """**应计利润**因子（质量类）：``1 − OCFPS_TTM / EPS_TTM``。

    Args:
        frame: 需含 ``OCFPS_TTM``/``EPS_TTM``。

    Returns:
        ``np.ndarray | None``: 应计因子；**缺列时返回 ``None``**。

    Note:
        应计 = (净利润 − 经营现金流) / 归母净资产。会计上利润比现金流更容易
        被操纵，高应计意味着盈利质量差，因此该因子通常是**反向**的
        （Sloan, 1996）。

        实现上用每股口径对齐，避免总资产单位未知：

        .. code-block:: text

            OCFPS_TTM / EPS_TTM  →  现金流对利润的覆盖倍数
            accrual = 1 - OCFPS_TTM / EPS_TTM

        ``EPS_TTM`` 接近 0 时该比值会爆炸，因此要求 ``|EPS_TTM| > 0.01``
        （每股收益至少 1 分钱），否则置 NaN —— 宁可留空也不给误导性极值。
    """
    if "OCFPS_TTM" not in frame.columns or "EPS_TTM" not in frame.columns:
        return None
    eps = pd.to_numeric(frame["EPS_TTM"], errors="coerce")
    ocf = pd.to_numeric(frame["OCFPS_TTM"], errors="coerce")
    safe_eps = eps.where(eps.abs() > MIN_EPS_FOR_ACCRUAL)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (1.0 - ocf / safe_eps).to_numpy(dtype=float)


def asset_turnover(frame: pd.DataFrame) -> np.ndarray | None:
    """**资产周转率**因子（质量类，杜邦分解的第三个维度）。

    Args:
        frame: 需含 ``REV_TTM``/``BVPS``/``outstanding_shares``。

    Returns:
        ``np.ndarray | None``: 资产周转率；缺列时返回 ``None``。

    Note:
        .. code-block:: text

            asset_turnover = REV_TTM / (BVPS × outstanding_shares)
                           = REV_TTM / 归母净资产

        ``REV_TTM`` 是元，``BVPS × outstanding_shares`` 也是元，量纲自洽。
        衡量资产产生收入的能力，高周转通常代表运营效率高。

        净资产绝对值不超过 1 元时置 NaN —— 分母接近 0 会给出天文数字。
    """
    needed = {"REV_TTM", "BVPS", "outstanding_shares"}
    if not needed.issubset(frame.columns):
        return None
    equity = pd.to_numeric(frame["BVPS"], errors="coerce") * pd.to_numeric(frame["outstanding_shares"], errors="coerce")
    rev = pd.to_numeric(frame["REV_TTM"], errors="coerce")
    with np.errstate(divide="ignore", invalid="ignore"):
        return (rev / equity.where(equity.abs() > MIN_EQUITY_FOR_TURNOVER)).to_numpy(dtype=float)


def amihud(frame: pd.DataFrame, period: int = 20, *, codes: np.ndarray | None = None) -> np.ndarray | None:
    """**Amihud 非流动性**因子（量价类）。

    Args:
        frame: 需含 ``code``/``close``/``value``，已按 code/date 有序。
        period: 滚动窗口。
        codes: 已编码的 ``code`` 整数数组。

    Returns:
        ``np.ndarray | None``: 非流动性；缺列时返回 ``None``。

    Note:
        .. code-block:: text

            illiq_t = mean( |日收益| / 成交额 )  over 过去 period 日

        值越大 = 单位成交额引起的价格波动越大 = 流动性越差。学术上小市值/
        低流动性股票有溢价，因此该因子通常**正向**有效。

        **用 ``value``（成交额，元）而非 ``volume``（股数）** —— 成交额可跨
        股票直接比较；成交额为 0 时置 NaN（停牌日不应参与均值）。

        试过前缀和快路径：实测**更慢**（**0.075s → 0.084s**）—— ``daily``
        含真实 NaN，前缀和版要多做一次 ``isfinite`` 加一次 ``cumsum`` 来
        计数，成本超过省下的窗口索引器。所以这里保留 pandas 路径。
    """
    if "value" not in frame.columns or "close" not in frame.columns:
        return None
    px = price_series(frame)
    code_arr = codes if codes is not None else group_codes_int(frame)
    ret = px.groupby(code_arr).pct_change(fill_method=None).abs()
    amount = pd.to_numeric(frame["value"], errors="coerce")
    daily = ret / amount.where(amount > 0)
    rolled = daily.groupby(code_arr).rolling(period, min_periods=max(2, period // 2)).mean().reset_index(level=0, drop=True)
    return rolled.to_numpy(dtype=float)


def pv_corr(frame: pd.DataFrame, period: int = 20, *, codes: np.ndarray | None = None) -> np.ndarray | None:
    """**量价相关性**因子（量价背离类）。

    Args:
        frame: 需含 ``code``/``close``/``volume``，已按 code/date 有序。
        period: 滚动窗口。
        codes: 已编码的 ``code`` 整数数组。

    Returns:
        ``np.ndarray | None``: 量价相关；缺列时返回 ``None``。

    Note:
        .. code-block:: text

            pv_corr_t = corr( 日收益, 成交量变化率 )  over 过去 period 日

        价格与成交量同向变动（高相关）意味着趋势得到量能确认；背离（低相关
        或负相关）常见于顶部/底部。方向不预设，由 IC 检验决定。

        **不做「宽表（日期 × 股票）」快路径**：长表缺行时，
        ``groupby(code).rolling`` 会让窗口**跨过缺失日**继续向前取（实测：
        缺 01-02 时，01-03 的 2 日窗口含 01-01 与 01-03，和 = 1+3 = 4）；
        而宽表把缺失格填 NaN 后，NaN 会**占掉一个窗口位置**（和 = 3）。
        两者不等价，而真实面板 91.4% 密度、1718×728 却有 11 万行缺口 ——
        用宽表会静默改变 ``pvcorr`` 的数值，进而漂移所有因子回测。

        真正的优化是**把 6 个滚动量合并成一个 DataFrame 一次算完**：逐个调
        ``groupby().rolling()`` 每次都要重建分组索引器，合并后实测
        **0.742s → 0.432s（1.72x）**，且结果逐位相等。
    """
    if "volume" not in frame.columns or "close" not in frame.columns:
        return None
    px = price_series(frame)
    code_arr = codes if codes is not None else group_codes_int(frame)
    vol = pd.to_numeric(frame["volume"], errors="coerce")
    ret = px.groupby(code_arr).pct_change(fill_method=None)
    vol_chg = vol.groupby(code_arr).pct_change(fill_method=None)
    return _pv_corr_long(frame, ret, vol_chg, period, code_arr)


def _pv_corr_long(frame: pd.DataFrame, ret: pd.Series, vol_chg: pd.Series, period: int, codes: np.ndarray) -> np.ndarray:
    """``pv_corr`` 的长表路径。

    Args:
        frame: 输出表（用于取 index）。
        ret: 日收益。
        vol_chg: 成交量变化率。
        period: 滚动窗口。
        codes: 已编码的 ``code`` 整数数组。

    Returns:
        np.ndarray: 量价相关系数。

    Note:
        用「滚动和的代数式」算相关系数：

        .. code-block:: text

            corr = (n·Sxy − Sx·Sy) / sqrt((n·Sxx − Sx²)(n·Syy − Sy²))

        这样能走 rolling 的 Cython 路径。直接用 ``rolling().corr()`` 在
        MultiIndex 上会触发 pandas 的列名长度 bug。

        **``n`` 必须是成对有效数，不能只数 ``ret``。** 相关系数的有效观测数
        是「``ret`` 与 ``vol_chg`` **同时**非缺」的个数 —— ``vol_chg`` 在前
        一行为 0（或缺失）时自己是 NaN，而 ``ret`` 不是。只数 ``ret`` 会在
        「窗口刚满但 ``vol_chg`` 还差一个」时提前出值，与 pandas
        ``rolling().corr()`` 的口径不一致（实测差 300 行）。

        **判 ``min_periods`` 不能靠 pandas。** ``rolling.sum()`` 对非 NaN
        元素计数，而下面每一列都 ``fillna(0)`` 过 —— 全无 NaN，于是
        ``min_periods`` 退化成「窗口**行数** >= min_periods」，本意却是
        「有效观测数」。所以先按 ``min_periods`` 要求算够窗口，再用
        ``n_obs`` 显式卡一道。
    """
    window = {"window": period, "min_periods": max(3, period // 2)}
    pair_ok = pd.Series(ret.notna().to_numpy() & vol_chg.notna().to_numpy(), index=frame.index)
    mat = pd.DataFrame(
        {
            "n": pair_ok.astype(float).to_numpy(),
            "x": ret.fillna(0.0).to_numpy(),
            "y": vol_chg.fillna(0.0).to_numpy(),
            "xx": (ret * ret).fillna(0.0).to_numpy(),
            "yy": (vol_chg * vol_chg).fillna(0.0).to_numpy(),
            "xy": (ret * vol_chg).fillna(0.0).to_numpy(),
        },
        index=frame.index,
    )
    rolled = mat.groupby(codes).rolling(**window).sum().reset_index(level=0, drop=True)
    # 显式按原索引取回：rolling 的结果按 (code, 原行) 排列，直接赋值会错位。
    rolled = rolled.reindex(mat.index)

    n_obs = rolled["n"]
    sx, sy = rolled["x"], rolled["y"]
    sxx, syy, sxy = rolled["xx"], rolled["yy"], rolled["xy"]
    valid = n_obs >= int(window["min_periods"])

    cov = n_obs * sxy - sx * sy
    var_x = n_obs * sxx - sx * sx
    var_y = n_obs * syy - sy * sy
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = cov / np.sqrt(var_x * var_y)
    result = corr.where(valid).where(var_x > 0).where(var_y > 0)
    return result.to_numpy(dtype=float)


# --------------------------------------------------------------------------
# 旧接口（返回 DataFrame，就地加列）
#
# 保留它们是因为 ``build_factor_dataframe`` 的分派表与历史脚本都在用。
# 新代码建议直接用上面的 ndarray 版本 —— 就地改传入的 DataFrame 会让
# 「谁改了这份数据」变得难追踪。
# --------------------------------------------------------------------------


def calculate_movement(frame: pd.DataFrame, period: int, past: bool = True, *, _codes_int: np.ndarray | None = None) -> pd.DataFrame:
    """计算 ``period`` 日动量（就地加列 ``MV{period}``）。"""
    frame[f"MV{period}"] = movement(frame, period, past, codes=_codes_int)
    return frame


def calculate_bbic_factor(frame: pd.DataFrame, periods: tuple[int, ...] = (3, 6, 12, 24), *, _codes_int: np.ndarray | None = None) -> pd.DataFrame:
    """计算 BBI 偏离度（就地加列 ``bbic``）。"""
    frame["bbic"] = bbic(frame, periods, codes=_codes_int)
    return frame


def calculate_boll_down_factor(frame: pd.DataFrame, M: int = 20, *, _codes_int: np.ndarray | None = None) -> pd.DataFrame:
    """计算布林下轨偏离度（就地加列 ``boll_down{M}``）。"""
    frame[f"boll_down{M}"] = boll_down(frame, M, codes=_codes_int)
    return frame


def calculate_ma_factor(frame: pd.DataFrame, M: int = 10, *, _codes_int: np.ndarray | None = None) -> pd.DataFrame:
    """计算均线偏离度（就地加列 ``ma{M}``）。"""
    frame[f"ma{M}"] = ma_ratio(frame, M, codes=_codes_int)
    return frame


def _attach_column(frame: pd.DataFrame, values, column: str, inplace: bool) -> pd.DataFrame:
    """把因子值写成一列；``values is None``（缺原始列）时原样返回。

    Args:
        frame: 长表。
        values: 因子值序列，或 ``None``（表示缺列、算不出来）。
        column: 目标列名。
        inplace: 是否就地写入。

    Returns:
        pd.DataFrame: 含新列的表（或原表）。

    Note:
        ``calculate_accrual_factor`` / ``calculate_asset_turnover_factor`` /
        ``calculate_amihud_factor`` / ``calculate_pv_corr_factor`` 原本是
        **四份逐字相同的模板**（取值 → 判 None → 写列 → 返回），差别只有
        「调哪个内核」和「列名叫什么」。四份各自演化意味着「缺列时返回原表」
        这条约定要维护四次 —— 漏一处就会让某个因子在缺列时抛 ``KeyError``
        而不是静默跳过，而看板上只会显示「这个因子算不出来」。
    """
    if values is None:
        return frame
    out = frame if inplace else frame.copy()
    out[column] = values
    return out


def calculate_accrual_factor(frame: pd.DataFrame, inplace: bool = False) -> pd.DataFrame:
    """计算应计利润因子（``accrual`` 列）；缺列时原样返回。"""
    return _attach_column(frame, accrual(frame), "accrual", inplace)


def calculate_asset_turnover_factor(frame: pd.DataFrame, inplace: bool = False) -> pd.DataFrame:
    """计算资产周转率因子（``asset_turnover`` 列）；缺列时原样返回。"""
    return _attach_column(frame, asset_turnover(frame), "asset_turnover", inplace)


def calculate_amihud_factor(frame: pd.DataFrame, period: int = 20, inplace: bool = False, *, _codes_int: np.ndarray | None = None) -> pd.DataFrame:
    """计算 Amihud 非流动性因子（``amihud{period}`` 列）；缺列时原样返回。"""
    return _attach_column(frame, amihud(frame, period, codes=_codes_int), f"amihud{period}", inplace)


def calculate_pv_corr_factor(frame: pd.DataFrame, period: int = 20, inplace: bool = False, *, _codes_int: np.ndarray | None = None) -> pd.DataFrame:
    """计算量价相关因子（``pvcorr{period}`` 列）；缺列时原样返回。"""
    return _attach_column(frame, pv_corr(frame, period, codes=_codes_int), f"pvcorr{period}", inplace)


# --------------------------------------------------------------------------
# 27 个 zoo 因子
#
# 这批因子原先只在 ``scripts/factor_zoo.py`` 里算，因此**进不了看板与 IC 表**
# （看板按 ``FactorSpec`` 分派，而它们在 zoo 里是 ``Dict[str, ndarray]``）。
#
# 搬过来的意义：它们是学术上被反复验证的异象（价值/质量/成长/动量/波动/
# 流动性），对 A 股实务比 101 个论文 alpha 更常用。
#
# 用一个「名字表」而不是给每个因子加一个 ``kind``：27 个 kind 会让分派链与
# 看板的分组逻辑同时膨胀，而它们的**签名完全一致**（长表 → 一列 float）。
# 名字表是单一事实来源，加因子只改这里一处。
#
# **名字用大写驼峰**（``EP``/``BP``/``OCF_yield``），与 registry 的 ``legacy``
# 字段一致 —— 改成小写会让所有历史 csv 与注册表映射对不上。
# --------------------------------------------------------------------------

#: 因子名 -> ``(长表) -> ndarray`` 的计算函数。
ZOO_FACTORS: dict[str, Callable[[pd.DataFrame], np.ndarray]] = {}


def _safe_div(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    """逐元素除法，分母 <= 0 处给 NaN（不是 inf）。

    Note:
        **用 ``<= 0`` 而不是 ``!= 0``**：这批因子的分母都是「价格 / 市值 /
        净资产」这类**正定量**，负值意味着数据错误。给 NaN 比给一个负的
        「收益率」安全。
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(denominator > 0, numerator / denominator, np.nan)


def _numeric(frame: pd.DataFrame, name: str) -> np.ndarray:
    """取一列转 float；**缺列时返回全 NaN**（不是抛 KeyError）。

    Note:
        缺列返回 NaN 是必要的：``kind="zoo"`` 的 ``required`` 只用于**体检
        提示**，真实面板可能因行情/财务源不同而缺某列。让缺列变成「该因子
        没值」比「整批因子构造崩掉」好 —— 与 ``available_factor_specs`` 的
        既有契约一致。
    """
    if name not in frame.columns:
        return np.full(len(frame), np.nan)
    return pd.to_numeric(frame[name], errors="coerce").to_numpy(dtype=float)


# 旧名保留。
_zoo_col = _numeric


def _hfq_price(frame: pd.DataFrame) -> np.ndarray:
    """取复权价（raw array）。"""
    return price_series(frame).to_numpy(dtype=float)


# 旧名保留。
_zoo_price = _hfq_price


def _raw_close(frame: pd.DataFrame) -> np.ndarray:
    """取**未复权**收盘价。

    Note:
        有几个因子必须用原始价 —— 见 ``OCF_yield`` 的说明：``OCFPS_TTM`` 是
        「每股」口径（按当时股本），与后复权价不同量纲。
    """
    return _numeric(frame, "close")


def _codes(frame: pd.DataFrame) -> np.ndarray:
    """取整数编码。"""
    return group_codes_int(frame)


def _register(name: str) -> Callable:
    """把函数登记到 :data:`ZOO_FACTORS`（装饰器）。

    Args:
        name: 因子名（与 :mod:`quant1.factors.registry` 的 ``legacy`` 一致）。

    Returns:
        Callable: 原函数（装饰器不该改变被装饰对象）。
    """

    def wrap(func: Callable[[pd.DataFrame], np.ndarray]) -> Callable[[pd.DataFrame], np.ndarray]:
        ZOO_FACTORS[name] = func
        return func

    return wrap


def zoo_factor(frame: pd.DataFrame, name: str) -> np.ndarray:
    """按名字算一个 zoo 因子。

    Args:
        frame: 行情长表。
        name: 因子名（见 :data:`ZOO_FACTORS`）。

    Returns:
        np.ndarray: 因子值。

    Raises:
        KeyError: 名字未登记，附带可用列表。

    Note:
        **未知名字报错而不是返回全 NaN。** 返回全 NaN 会让下游的 IC 计算
        得到「这个因子没有信号」的结论，而那其实是「名字打错了」。
    """
    func = ZOO_FACTORS.get(name)
    if func is None:
        raise KeyError(f"未知 zoo 因子 {name!r}；可用：{sorted(ZOO_FACTORS)}")
    return func(frame)


# --- 价值类 ---


@_register("EP")
def _zoo_ep(frame: pd.DataFrame) -> np.ndarray:
    """盈利收益率 ``1/PE``（仅 ``PE>0`` 的样本）。

    Note:
        与 ``PE`` 本身在 ``PE>0`` 子样本上秩完全反向，但**样本少 12.4%**
        （亏损股被剔除）—— 截面排名的对象变了，所以它是**独立因子**而不是
        ``PE`` 的别名。
    """
    pe = _numeric(frame, "PE")
    return _safe_div(np.ones(len(frame)), pe)


@_register("BP")
def _zoo_bp(frame: pd.DataFrame) -> np.ndarray:
    """账面市值比 ``1/PB``（仅 ``PB>0`` 的样本）。"""
    pb = _numeric(frame, "PB")
    return _safe_div(np.ones(len(frame)), pb)


@_register("SP")
def _zoo_sp(frame: pd.DataFrame) -> np.ndarray:
    """营收市值比 ``REV_TTM / 总市值``。"""
    rev = _numeric(frame, "REV_TTM")
    mv = _numeric(frame, "outstanding_market")
    return np.where(rev > 0, _safe_div(rev, mv), np.nan)


@_register("PEG_inv")
def _zoo_peg_inv(frame: pd.DataFrame) -> np.ndarray:
    """PEG 倒数 ``1/PEG``（仅 ``PEG>0`` 的样本）。"""
    peg = _numeric(frame, "PEG")
    return _safe_div(np.ones(len(frame)), peg)


@_register("OCF_yield")
def _zoo_ocf_yield(frame: pd.DataFrame) -> np.ndarray:
    """现金流收益率 ``每股经营现金流 / 原始价``。

    Note:
        **必须用原始价**：``OCFPS_TTM`` 是「每股」口径（按当时股本），与
        后复权价不同量纲 —— 后复权价含分红再投资，会把历史越久的股票收益率
        压得越低，凭空造出一个「老股票更便宜」的假信号。
    """
    ocf = _numeric(frame, "OCFPS_TTM")
    px = _raw_close(frame)
    return _safe_div(ocf, px)


# --- 质量类 ---


@_register("ROA")
def _zoo_roa(frame: pd.DataFrame) -> np.ndarray:
    """总资产收益率（直接取列）。"""
    return _numeric(frame, "ROA")


@_register("NPM")
def _zoo_npm(frame: pd.DataFrame) -> np.ndarray:
    """销售净利率（直接取列）。"""
    return _numeric(frame, "NPM")


@_register("OCF_to_NP")
def _zoo_ocf_to_np(frame: pd.DataFrame) -> np.ndarray:
    """经营现金流 / 净利润（盈利质量）。

    Note:
        用**绝对**阈值 ``|NP_TTM| > 1e6`` 是必要的：净利润以元计，阈值定在
        「百万元」量级可以挡住「净利润接近 0 时比值爆炸」的假信号。

        这里用 ``OCFPS_TTM × shares`` 还原成总额，而不是直接用 ``OCF_TTM``
        —— 宽表里只有每股口径。
    """
    ocf = _numeric(frame, "OCFPS_TTM")
    shares = _numeric(frame, "outstanding_shares")
    np_ttm = _numeric(frame, "NP_TTM")
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.abs(np_ttm) > 1e6, ocf * shares / np_ttm, np.nan)


# --- 成长类 ---


@_register("REV_YoY")
def _zoo_rev_yoy(frame: pd.DataFrame) -> np.ndarray:
    """营业收入同比增速（直接取列）。"""
    return _numeric(frame, "REV_YoY")


@_register("NP_YoY_accel")
def _zoo_np_yoy_accel(frame: pd.DataFrame) -> np.ndarray:
    """净利润同比增速的 **250 日变化**（成长加速度）。

    Note:
        **必须按股票分组位移**：``np.roll`` 是全局位移，每只股票的前 250 行
        会拿到上一只股票的尾巴 —— 而长表按 code 排序时上一只股票的最后一行
        是它的**最新**财报，等于把未来数据接到下一只股票的开头。
    """
    return group_shift(_numeric(frame, "NP_YoY"), _codes(frame), 250)


# --- 动量类 ---


def _zoo_returns(frame: pd.DataFrame, window: int) -> np.ndarray:
    """过去 ``window`` 日收益（按股票分组，不跨股票）。"""
    return past_return(_hfq_price(frame), _codes(frame), window)


@_register("ret5")
def _zoo_ret5(frame: pd.DataFrame) -> np.ndarray:
    """5 日动量。"""
    return _zoo_returns(frame, 5)


@_register("ret10")
def _zoo_ret10(frame: pd.DataFrame) -> np.ndarray:
    """10 日动量。"""
    return _zoo_returns(frame, 10)


@_register("ret120")
def _zoo_ret120(frame: pd.DataFrame) -> np.ndarray:
    """120 日动量。"""
    return _zoo_returns(frame, 120)


@_register("ret250")
def _zoo_ret250(frame: pd.DataFrame) -> np.ndarray:
    """250 日动量。"""
    return _zoo_returns(frame, 250)


@_register("mom_2_12")
def _zoo_mom_2_12(frame: pd.DataFrame) -> np.ndarray:
    """2-12 月动量 ``ret250 − ret20``（跳过最近一个月）。

    Note:
        跳过最近一个月是学术惯例（短期反转会污染中期动量）。

        用**相减**而不是 ``(1+r250)/(1+r20)-1`` —— 后者在 ``r20 = -1`` 时
        （价格归零）会除零，而相减永远安全。
    """
    codes = _codes(frame)
    px = _hfq_price(frame)
    return past_return(px, codes, 250) - past_return(px, codes, 20)


@_register("dist_high250")
def _zoo_dist_high250(frame: pd.DataFrame) -> np.ndarray:
    """距 52 周高点：``当前价 / 过去 250 日最高价``。

    Note:
        是**比值**不是百分比差 —— 与旧实现一致。比值 1.0 表示正在最高点。
    """
    codes = _codes(frame)
    px = _hfq_price(frame)
    high = rolling_max_by_code(px, codes, 250, min_periods=120)
    return _safe_div(px, high)


@_register("dist_low250")
def _zoo_dist_low250(frame: pd.DataFrame) -> np.ndarray:
    """距 52 周低点：``当前价 / 过去 250 日最低价``。"""
    codes = _codes(frame)
    px = _hfq_price(frame)
    low = rolling_min_by_code(px, codes, 250, min_periods=120)
    return _safe_div(px, low)


def _zoo_logret(frame: pd.DataFrame) -> np.ndarray:
    """对数收益（用于波动类因子）。

    Note:
        用 ``log1p(r)`` 而不是 ``log(1+r)`` —— 数值上等价，但 ``log1p`` 在
        ``r`` 很小时精度更高（避免 ``1+r`` 的舍入）。
    """
    codes = _codes(frame)
    r = pct_change_by_code(_hfq_price(frame), codes)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.log1p(np.where(np.isfinite(r), r, np.nan))


# --- 波动类 ---


@_register("vol20")
def _zoo_vol20(frame: pd.DataFrame) -> np.ndarray:
    """20 日已实现波动（对数收益**总体**标准差）。"""
    return rolling_std_by_code(_zoo_logret(frame), _codes(frame), 20, min_periods=5)


@_register("vol60")
def _zoo_vol60(frame: pd.DataFrame) -> np.ndarray:
    """60 日已实现波动。"""
    return rolling_std_by_code(_zoo_logret(frame), _codes(frame), 60, min_periods=15)


@_register("vol250")
def _zoo_vol250(frame: pd.DataFrame) -> np.ndarray:
    """250 日已实现波动。"""
    return rolling_std_by_code(_zoo_logret(frame), _codes(frame), 250, min_periods=62)


@_register("skew60")
def _zoo_skew60(frame: pd.DataFrame) -> np.ndarray:
    """60 日收益偏度（方向不预设）。"""
    codes = _codes(frame)
    return rolling_skew(pct_change_by_code(_hfq_price(frame), codes), codes, 60)


@_register("maxdd250")
def _zoo_maxdd250(frame: pd.DataFrame) -> np.ndarray:
    """250 日**窗口内**最大回撤（负数，越接近 0 越好）。"""
    codes = _codes(frame)
    return rolling_maxdd(_hfq_price(frame), codes, 250)


# --- 流动性类 ---


@_register("turnover_ma20")
def _zoo_turnover_ma20(frame: pd.DataFrame) -> np.ndarray:
    """换手率 20 日均值。"""
    return rolling_mean_by_code(_numeric(frame, "turnover"), _codes(frame), 20, min_periods=10)


@_register("log_mv")
def _zoo_log_mv(frame: pd.DataFrame) -> np.ndarray:
    """对数总市值 ``log1p(总市值)``。

    Note:
        ``log1p`` 而非 ``log``：市值恒正，但 ``log1p`` 在极小值上更稳，
        且与 ``log_value`` 的处理保持一致。IC 是秩相关，单调变换不改变结果。
    """
    return np.log1p(_numeric(frame, "outstanding_market"))


@_register("turnover_chg")
def _zoo_turnover_chg(frame: pd.DataFrame) -> np.ndarray:
    """换手率相对 **250 日**均值的变化率。"""
    codes = _codes(frame)
    to = _numeric(frame, "turnover")
    with np.errstate(invalid="ignore", divide="ignore"):
        return to / rolling_mean_by_code(to, codes, 250, min_periods=120) - 1.0


@_register("rng20")
def _zoo_rng20(frame: pd.DataFrame) -> np.ndarray:
    """20 日均日内振幅 ``mean((high − low) / close)``。

    Note:
        **为什么这不是 ``vol20`` 的重复**：``vol20`` 用的是**收盘价对数收益**
        的标准差 —— 它只看每日收盘跳多少，**看不到日内路径**。``rng20`` 用
        ``high``/``low``，同时包含日内振幅与跳空。

        实测（2010-2025，全市场 2381 只，freq=20）：IC **−0.0722**、
        IC_IR **−0.378**、**16/16 年同号** —— IC 幅度超过库里最强的 ``value``
        （−0.0645），且它是 144 个既有因子里**唯一用到 ``high``/``low``
        路径**的。方向为 ``-1``：振幅越大（越亏），未来收益越低。

        **不能直接 ``high − low`` 再除**：停牌日三者可能同为 0，会得到 0/0。
    """
    codes = _codes(frame)
    high = _numeric(frame, "high")
    low = _numeric(frame, "low")
    close = _raw_close(frame)
    with np.errstate(divide="ignore", invalid="ignore"):
        rng = np.where(close > 0, (high - low) / close, np.nan)
    return rolling_mean_by_code(rng, codes, 20, min_periods=20)


def calculate_zoo_factor(frame: pd.DataFrame, name: str, *, inplace: bool = False) -> pd.DataFrame:
    """按名字算一个 zoo 因子并加列。

    Args:
        frame: 行情长表。
        name: 因子名。
        inplace: ``True`` 时就地写列；``False``（默认）先复制。

    Returns:
        pd.DataFrame: 含 ``name`` 列的表。
    """
    out = frame if inplace else frame.copy()
    out[name] = zoo_factor(frame, name)
    return out
