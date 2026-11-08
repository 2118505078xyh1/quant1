"""101 Formulaic Alphas（Kakushadze 2016）—— 公式体数据表 + 统一执行器。

从旧项目 ``factors/formula_alphas.py``（981 行，101 个函数）迁移。

**这不是「换一种写法」，是消除 101 份重复样板。**
旧实现每个 alpha 都是独立函数：

    def alpha_001(p, _ind_=None):
        # Alpha#1: ...
        cond = p.close.where(p.returns >= 0, ts_std(p.returns, 20))
        return rank(ts_argmax(signed_power(cond, 2.0), 5)) - 0.5

101 个函数体加起来只有 33,762 字符，函数壳（签名/文档串/缩进）占了大半。
新实现把它们变成 ``ALPHA_BODIES`` 字典 + 一个 :func:`compute_alpha`，
**逐字符保留公式体**，因此结果与旧项目必然一致（已用 101 个因子逐位验证）。

好处不只是少写代码：
* 想加一个 alpha 只加一行字符串，不会忘了同步 ``ALPHA_FUNCS`` 注册表；
* 「公式体」可以被打包/导出/审查，不需要读 Python 源码；
* 排序、批量、渐进计算全部由一处实现，行为不会分叉。

关于 ``indneutralize``
----------------------
论文里 18 个 alpha 用到 ``indneutralize(x, IndClass.xxx)``。论文的
``IndClass`` 有 sector / industry / subindustry 三级，本项目只有一套
**20 类粗行业**（``industry_map``），按论文的 **sector 级**使用。

所以 ``IndClass.subindustry`` 与 ``IndClass.industry`` 在这里**都映射到
同一套 20 类**。这是有意的近似，不是遗漏。

关于窗口为小数的因子
--------------------
Alpha#96/98/99/100 的窗口是 ``4.16783`` / ``26.4719`` 这种小数。论文 A.2
规定向下取整，统一由 :func:`quant1.factors.ops.window` 处理。
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from quant1.factors import ops as op

logger = logging.getLogger(__name__)


@dataclass
class AlphaPanel:
    """101 Alphas 的输入面板集合。

    Attributes:
        close: 复权收盘价（索引=日期, 列=代码）。
        open: 复权开盘价。
        high: 复权最高价。
        low: 复权最低价。
        volume: 成交量（股）。
        vwap: 成交均价 = value / volume。
        returns: 日收益率。
        amount: 成交额（元），用于 ``adv{d}``。
        cap: 流通市值。
        industry: 代码 -> 行业编号（缺失为 NaN）。
    """

    close: pd.DataFrame
    open: pd.DataFrame
    high: pd.DataFrame
    low: pd.DataFrame
    volume: pd.DataFrame
    vwap: pd.DataFrame
    returns: pd.DataFrame
    amount: pd.DataFrame
    cap: pd.DataFrame
    industry: pd.Series
    _adv_cache: dict[int, pd.DataFrame] = field(default_factory=dict, init=False, repr=False)

    def adv(self, d: float) -> pd.DataFrame:
        """``adv{d}`` —— d 日平均**成交量**（滚动均值）。

        Args:
            d: 窗口（按论文规则向下取整）。

        Returns:
            pd.DataFrame: 与 ``volume`` 同形的滚动均值。

        Note:
            **必须是成交量的滚动均值，不是成交额。** 论文里 ``adv{d}`` 与
            ``volume`` 出现在同一个比值里（``volume / adv20``），两者的量纲
            必须一致。若用成交额（元），``volume/adv20`` 会带上 ``1/价格``
            量纲 —— 实测中位数约 0.1，导致：

            * ``Alpha#7`` 的条件 ``adv20 < volume`` 恒为假，因子退化成常数 -1；
            * ``Alpha#21`` 的第三档 ``1 <= volume/adv20`` 恒为假，退化成两档；
            * ``#17 / #39 / #43 / #47 / #100`` 的 ``volume/adv20`` 混入价格水平。

            结果按整数窗口缓存：``adv20`` 在 101 个公式里出现 17 次。
        """
        w = op.window(d)
        cached = self._adv_cache.get(w)
        if cached is None:
            cached = self.volume.rolling(w).mean()
            self._adv_cache[w] = cached
        return cached

    @classmethod
    def from_wide(
        cls,
        close: pd.DataFrame,
        open_: pd.DataFrame | None = None,
        high: pd.DataFrame | None = None,
        low: pd.DataFrame | None = None,
        volume: pd.DataFrame | None = None,
        value: pd.DataFrame | None = None,
        industry: pd.Series | None = None,
    ) -> AlphaPanel:
        """从宽表构造面板（缺列时按合理默认推导）。

        Args:
            close: 收盘价宽表（必需）。
            open_ / high / low: 开高低；缺省用 ``close`` 代替。
            volume: 成交量；缺省全 NaN。
            value: 成交额；缺省 ``volume * close``。
            industry: 行业编号。

        Returns:
            AlphaPanel: 面板。
        """
        open_ = close if open_ is None else open_
        high = close if high is None else high
        low = close if low is None else low
        if volume is None:
            volume = pd.DataFrame(np.nan, index=close.index, columns=close.columns)
        value = volume * close if value is None else value
        vwap = op.safe_div(value, volume)
        returns = close.pct_change()
        cap = pd.DataFrame(np.nan, index=close.index, columns=close.columns)
        industry = pd.Series(dtype=float) if industry is None else industry
        return cls(close, open_, high, low, volume, vwap, returns, value, cap, industry)

    @property
    def n_dates(self) -> int:
        """日期数。"""
        return len(self.close)

    @property
    def n_codes(self) -> int:
        """股票数。"""
        return self.close.shape[1]


# ===========================================================================
# 公式体（逐字符来自旧项目 ``formula_alphas.py``）
# ===========================================================================

#: ``{编号: 公式体}``。每段是可执行的 Python 片段，最后给 ``_result`` 赋值。
#: 可用的名字见 :func:`_build_namespace`。
ALPHA_BODIES: dict[int, str] = {
    1: """cond = p.close.where(p.returns >= 0, ts_std(p.returns, 20))
_result = rank(ts_argmax(signed_power(cond, 2.0), 5)) - 0.5""",
    2: """a = rank(delta(np.log(p.volume.where(p.volume > 0)), 2))
b = rank(safe_div(p.close - p.open, p.open))
_result = -1.0 * correlation(a, b, 6)""",
    3: """_result = -1.0 * correlation(rank(p.open), rank(p.volume), 10)""",
    4: """_result = -1.0 * ts_rank(rank(p.low), 9)""",
    5: """_result = rank(p.open - ts_sum(p.vwap, 10) / 10.0) * (-1.0 * rank(p.close - p.vwap).abs())""",
    6: """_result = -1.0 * correlation(p.open, p.volume, 10)""",
    7: """d7 = delta(p.close, 7)
inner = -1.0 * ts_rank(d7.abs(), 60) * np.sign(d7)
_result = inner.where(p.adv(20) < p.volume, -1.0)""",
    8: """prod = ts_sum(p.open, 5) * ts_sum(p.returns, 5)
_result = -1.0 * rank(prod - delay(prod, 10))""",
    9: """d1 = delta(p.close, 1)
_result = d1.where((ts_min(d1, 5) > 0) | (ts_max(d1, 5) < 0), -1.0 * d1)""",
    10: """d1 = delta(p.close, 1)
_result = rank(d1.where((ts_min(d1, 4) > 0) | (ts_max(d1, 4) < 0), -1.0 * d1))""",
    11: """diff = p.vwap - p.close
_result = (rank(ts_max(diff, 3)) + rank(ts_min(diff, 3))) * rank(delta(p.volume, 3))""",
    12: """_result = np.sign(delta(p.volume, 1)) * (-1.0 * delta(p.close, 1))""",
    13: """_result = -1.0 * rank(covariance(rank(p.close), rank(p.volume), 5))""",
    14: """_result = (-1.0 * rank(delta(p.returns, 3))) * correlation(p.open, p.volume, 10)""",
    15: """inner = rank(correlation(rank(p.high), rank(p.volume), 3))
_result = -1.0 * ts_sum(inner, 3)""",
    16: """_result = -1.0 * rank(covariance(rank(p.high), rank(p.volume), 5))""",
    17: """a = -1.0 * rank(ts_rank(p.close, 10))
b = rank(delta(delta(p.close, 1), 1))
c = rank(ts_rank(safe_div(p.volume, p.adv(20)), 5))
_result = a * b * c""",
    18: """diff = p.close - p.open
_result = -1.0 * rank(ts_std(diff.abs(), 5) + diff + correlation(p.close, p.open, 10))""",
    19: """a = -1.0 * np.sign((p.close - delay(p.close, 7)) + delta(p.close, 7))
_result = a * (1.0 + rank(1.0 + ts_sum(p.returns, 250)))""",
    20: """a = -1.0 * rank(p.open - delay(p.high, 1))
b = rank(p.open - delay(p.close, 1))
c = rank(p.open - delay(p.low, 1))
_result = a * b * c""",
    21: """ma8 = ts_sum(p.close, 8) / 8.0
sd8 = ts_std(p.close, 8)
ma2 = ts_sum(p.close, 2) / 2.0
vr = safe_div(p.volume, p.adv(20))
cond_a = (ma8 + sd8) < ma2
cond_b = ma2 < (ma8 - sd8)
cond_c = vr >= 1.0
out = pd.DataFrame(-1.0, index=p.close.index, columns=p.close.columns)
out = out.where(~cond_c, 1.0)
out = out.where(~cond_b, 1.0)
out = out.mask(cond_a, -1.0)
_result = out""",
    22: """_result = -1.0 * (delta(correlation(p.high, p.volume, 5), 5) * rank(ts_std(p.close, 20)))""",
    23: """cond = (ts_sum(p.high, 20) / 20.0) < p.high
_result = (-1.0 * delta(p.high, 2)).where(cond, 0.0)""",
    24: """ma100 = ts_sum(p.close, 100) / 100.0
chg = safe_div(delta(ma100, 100), delay(p.close, 100))
cond = chg <= 0.05
_result = (-1.0 * (p.close - ts_min(p.close, 100))).where(cond, -1.0 * delta(p.close, 3))""",
    25: """_result = rank(((-1.0 * p.returns) * p.adv(20)) * p.vwap * (p.high - p.close))""",
    26: """_result = -1.0 * ts_max(correlation(ts_rank(p.volume, 5), ts_rank(p.high, 5), 5), 3)""",
    27: """inner = ts_sum(correlation(rank(p.volume), rank(p.vwap), 6), 2) / 2.0
cond = rank(inner) > 0.5
_result = pd.DataFrame(1.0, index=p.close.index, columns=p.close.columns).mask(cond, -1.0)""",
    28: """_result = scale(correlation(p.adv(20), p.low, 5) + (p.high + p.low) / 2.0 - p.close)""",
    29: """x = -1.0 * rank(delta(p.close - 1.0, 5))
x = rank(rank(x))
x = ts_min(x, 2)
x = ts_sum(x, 1)
x = scale(np.log(x.where(x > 0)))
x = rank(rank(x))
x = ts_product(x, 1)
x = ts_min(x, 5)
_result = x + ts_rank(delay(-1.0 * p.returns, 6), 5)""",
    30: """s = np.sign(p.close - delay(p.close, 1)) + np.sign(delay(p.close, 1) - delay(p.close, 2)) + np.sign(delay(p.close, 2) - delay(p.close, 3))
_result = safe_div((1.0 - rank(s)) * ts_sum(p.volume, 5), ts_sum(p.volume, 20))""",
    31: """a = rank(rank(rank(decay_linear(-1.0 * rank(rank(delta(p.close, 10))), 10))))
b = rank(-1.0 * delta(p.close, 3))
c = np.sign(scale(correlation(p.adv(20), p.low, 12)))
_result = a + b + c""",
    32: """a = scale(ts_sum(p.close, 7) / 7.0 - p.close)
b = 20.0 * scale(correlation(p.vwap, delay(p.close, 5), 230))
_result = a + b""",
    33: """_result = rank(-1.0 * (1.0 - safe_div(p.open, p.close)))""",
    34: """a = 1.0 - rank(safe_div(ts_std(p.returns, 2), ts_std(p.returns, 5)))
b = 1.0 - rank(delta(p.close, 1))
_result = rank(a + b)""",
    35: """_result = ts_rank(p.volume, 32) * (1.0 - ts_rank((p.close + p.high) - p.low, 16)) * (1.0 - ts_rank(p.returns, 32))""",
    36: """a = 2.21 * rank(correlation(p.close - p.open, delay(p.volume, 1), 15))
b = 0.7 * rank(p.open - p.close)
c = 0.73 * rank(ts_rank(delay(-1.0 * p.returns, 6), 5))
d = rank(correlation(p.vwap, p.adv(20), 6).abs())
e = 0.6 * rank((ts_sum(p.close, 200) / 200.0 - p.open) * (p.close - p.open))
_result = a + b + c + d + e""",
    37: """a = rank(correlation(delay(p.open - p.close, 1), p.close, 200))
b = rank(p.open - p.close)
_result = a + b""",
    38: """_result = -1.0 * rank(ts_rank(p.close, 10)) * rank(safe_div(p.close, p.open))""",
    39: """a = -1.0 * rank(delta(p.close, 7) * (1.0 - rank(decay_linear(safe_div(p.volume, p.adv(20)), 9))))
b = 1.0 + rank(ts_sum(p.returns, 250))
_result = a * b""",
    40: """_result = -1.0 * rank(ts_std(p.high, 10)) * correlation(p.high, p.volume, 10)""",
    41: """_result = (p.high * p.low) ** 0.5 - p.vwap""",
    42: """_result = safe_div(rank(p.vwap - p.close), rank(p.vwap + p.close))""",
    43: """_result = ts_rank(safe_div(p.volume, p.adv(20)), 20) * ts_rank(-1.0 * delta(p.close, 7), 8)""",
    44: """_result = -1.0 * correlation(p.high, rank(p.volume), 5)""",
    45: """a = -1.0 * rank(ts_sum(delay(p.close, 5), 20) / 20.0)
b = correlation(p.close, p.volume, 2)
c = rank(correlation(ts_sum(p.close, 5), ts_sum(p.close, 20), 2))
_result = a * b * c""",
    46: """inner = (delay(p.close, 20) - delay(p.close, 10)) / 10.0 - (delay(p.close, 10) - p.close) / 10.0
out = -1.0 * (p.close - delay(p.close, 1))
out = out.mask(inner < 0.0, 1.0)
out = out.mask(inner > 0.25, -1.0)
_result = out""",
    47: """a = rank(1.0 / p.close.where(p.close != 0)) * safe_div(p.volume, p.adv(20))
b = safe_div(p.high * rank(p.high - p.close), ts_sum(p.high, 5) / 5.0)
c = rank(p.vwap - delay(p.vwap, 5))
_result = a * b - c""",
    48: """d1 = delta(p.close, 1)
num = correlation(d1, delta(delay(p.close, 1), 1), 250) * d1
a = _ind(safe_div(num, p.close), p)
b = ts_sum(safe_div(d1, delay(p.close, 1)) ** 2, 250)
_result = safe_div(a, b)""",
    49: """inner = (delay(p.close, 20) - delay(p.close, 10)) / 10.0 - (delay(p.close, 10) - p.close) / 10.0
_result = (-1.0 * (p.close - delay(p.close, 1))).mask(inner < -0.1, 1.0)""",
    50: """_result = -1.0 * ts_max(rank(correlation(rank(p.volume), rank(p.vwap), 5)), 5)""",
    51: """inner = (delay(p.close, 20) - delay(p.close, 10)) / 10.0 - (delay(p.close, 10) - p.close) / 10.0
_result = (-1.0 * (p.close - delay(p.close, 1))).mask(inner < -0.05, 1.0)""",
    52: """a = -1.0 * ts_min(p.low, 5) + delay(ts_min(p.low, 5), 5)
b = rank((ts_sum(p.returns, 240) - ts_sum(p.returns, 20)) / 220.0)
c = ts_rank(p.volume, 5)
_result = a * b * c""",
    53: """inner = safe_div((p.close - p.low) - (p.high - p.close), p.close - p.low)
_result = -1.0 * delta(inner, 9)""",
    54: """_result = safe_div(-1.0 * (p.low - p.close) * p.open**5, (p.low - p.high) * p.close**5)""",
    55: """inner = rank(safe_div(p.close - ts_min(p.low, 12), ts_max(p.high, 12) - ts_min(p.low, 12)))
_result = -1.0 * correlation(inner, rank(p.volume), 6)""",
    56: """a = rank(safe_div(ts_sum(p.returns, 10), ts_sum(ts_sum(p.returns, 2), 3)))
b = rank(p.returns * p.cap)
_result = 0.0 - 1.0 * (a * b)""",
    57: """denom = decay_linear(rank(ts_argmax(p.close, 30)), 2)
_result = 0.0 - 1.0 * safe_div(p.close - p.vwap, denom)""",
    58: """inner = correlation(_ind(p.vwap, p), p.volume, 3.92795)
_result = -1.0 * ts_rank(decay_linear(inner, 7.89291), 5.50322)""",
    59: """inner = correlation(_ind(p.vwap, p), p.volume, 4)
_result = -1.0 * ts_rank(decay_linear(inner, 16), 8)""",
    60: """a = 2.0 * scale(rank(safe_div((p.close - p.low) - (p.high - p.close), p.high - p.low) * p.volume))
b = scale(rank(ts_argmax(p.close, 10)))
_result = 0.0 - 1.0 * (a - b)""",
    61: """a = rank(p.vwap - ts_min(p.vwap, 16.1219))
b = rank(correlation(p.vwap, p.adv(180), 17.9282))
_result = (a < b).astype(float)""",
    62: """a = rank(correlation(p.vwap, ts_sum(p.adv(20), 22.4101), 9.91009))
b = rank((rank(p.open) + rank(p.open)) < (rank((p.high + p.low) / 2.0) + rank(p.high)))
_result = (a < b).astype(float) * -1.0""",
    63: """a = rank(decay_linear(delta(_ind(p.close, p), 2), 8))
mix = p.vwap * 0.318108 + p.open * (1.0 - 0.318108)
b = rank(decay_linear(correlation(mix, ts_sum(p.adv(180), 37), 13), 12))
_result = (a - b) * -1.0""",
    64: """mix_a = p.open * 0.178404 + p.low * (1.0 - 0.178404)
a = rank(correlation(ts_sum(mix_a, 12.7054), ts_sum(p.adv(120), 12.7054), 16.6208))
mix_b = (p.high + p.low) / 2.0 * 0.178404 + p.vwap * (1.0 - 0.178404)
b = rank(delta(mix_b, 3.69741))
_result = (a < b).astype(float) * -1.0""",
    65: """mix = p.open * 0.00817205 + p.vwap * (1.0 - 0.00817205)
a = rank(correlation(mix, ts_sum(p.adv(60), 8.6911), 6.40374))
b = rank(p.open - ts_min(p.open, 13.635))
_result = (a < b).astype(float) * -1.0""",
    66: """a = rank(decay_linear(delta(p.vwap, 3.51013), 7.23052))
mix = p.low * 0.96633 + p.low * (1.0 - 0.96633)
b = ts_rank(decay_linear(safe_div(mix - p.vwap, p.open - (p.high + p.low) / 2.0), 11.4157), 6.72611)
_result = (a + b) * -1.0""",
    67: """a = rank(p.high - ts_min(p.high, 2.14593))
b = rank(correlation(_ind(p.vwap, p), _ind(p.adv(20), p), 6.02936))
_result = (a**b) * -1.0""",
    68: """a = ts_rank(correlation(rank(p.high), rank(p.adv(15)), 8.91644), 13.9333)
mix = p.close * 0.518371 + p.low * (1.0 - 0.518371)
b = rank(delta(mix, 1.06157))
_result = (a < b).astype(float) * -1.0""",
    69: """a = rank(ts_max(delta(_ind(p.vwap, p), 2.72412), 4.79344))
mix = p.close * 0.490655 + p.vwap * (1.0 - 0.490655)
b = ts_rank(correlation(mix, p.adv(20), 4.92416), 9.0615)
_result = (a**b) * -1.0""",
    70: """a = rank(delta(p.vwap, 1.29456))
b = ts_rank(correlation(_ind(p.close, p), p.adv(50), 17.8256), 17.9171)
_result = (a**b) * -1.0""",
    71: """a = ts_rank(decay_linear(correlation(ts_rank(p.close, 3), ts_rank(p.adv(180), 12), 18), 4), 15)
b = ts_rank(decay_linear(rank((p.low + p.open) - (p.vwap + p.vwap)) ** 2, 16), 4)
_result = pd.DataFrame(np.maximum(a.to_numpy(), b.to_numpy()), index=a.index, columns=a.columns)""",
    72: """a = rank(decay_linear(correlation((p.high + p.low) / 2.0, p.adv(40), 8.93345), 10.1519))
b = rank(decay_linear(correlation(ts_rank(p.vwap, 3.72469), ts_rank(p.volume, 18.5188), 6.86671), 2.95011))
_result = safe_div(a, b)""",
    73: """a = rank(decay_linear(delta(p.vwap, 4.72775), 2.91864))
mix = p.open * 0.147155 + p.low * (1.0 - 0.147155)
ratio = safe_div(delta(mix, 2.03608), mix) * -1.0
b = ts_rank(decay_linear(ratio, 3.33829), 16.7411)
out = np.maximum(a.to_numpy(), b.to_numpy())
_result = pd.DataFrame(out, index=a.index, columns=a.columns) * -1.0""",
    74: """a = rank(correlation(p.close, ts_sum(p.adv(30), 37), 15))
mix = p.high * 0.0261661 + p.vwap * (1.0 - 0.0261661)
b = rank(correlation(rank(mix), rank(p.volume), 11))
_result = (a < b).astype(float) * -1.0""",
    75: """a = rank(correlation(p.vwap, p.volume, 4.24304))
b = rank(correlation(rank(p.low), rank(p.adv(50)), 12.4413))
_result = (a < b).astype(float)""",
    76: """a = rank(decay_linear(delta(p.vwap, 1.24383), 11.8259))
b = ts_rank(decay_linear(ts_rank(correlation(_ind(p.low, p), p.adv(81), 8.14941), 19.569), 17.1543), 19.383)
out = np.maximum(a.to_numpy(), b.to_numpy())
_result = pd.DataFrame(out, index=a.index, columns=a.columns) * -1.0""",
    77: """a = rank(decay_linear((p.high + p.low) / 2.0 + p.high - (p.vwap + p.high), 20.0451))
b = rank(decay_linear(correlation((p.high + p.low) / 2.0, p.adv(40), 3.1614), 5.64125))
out = np.minimum(a.to_numpy(), b.to_numpy())
_result = pd.DataFrame(out, index=a.index, columns=a.columns)""",
    78: """mix = p.low * 0.352233 + p.vwap * (1.0 - 0.352233)
a = rank(correlation(ts_sum(mix, 19.7428), ts_sum(p.adv(40), 19.7428), 6.83313))
b = rank(correlation(rank(p.vwap), rank(p.volume), 5.77492))
_result = a**b""",
    79: """mix = p.close * 0.60733 + p.open * (1.0 - 0.60733)
a = rank(delta(_ind(mix, p), 1.23438))
b = rank(correlation(ts_rank(p.vwap, 3.60973), ts_rank(p.adv(150), 9.18637), 14.6644))
_result = (a < b).astype(float)""",
    80: """mix = p.open * 0.868128 + p.high * (1.0 - 0.868128)
a = rank(np.sign(delta(_ind(mix, p), 4.04545)))
b = ts_rank(correlation(p.high, p.adv(10), 5.11456), 5.53756)
_result = (a**b) * -1.0""",
    81: """inner = rank(rank(correlation(p.vwap, ts_sum(p.adv(10), 49.6054), 8.47743)) ** 4)
a = rank(np.log(ts_product(inner, 14.9655)))
b = rank(correlation(rank(p.vwap), rank(p.volume), 5.07914))
_result = (a < b).astype(float) * -1.0""",
    82: """a = rank(decay_linear(delta(p.open, 1.46063), 14.8717))
mix = p.open * 0.634196 + p.open * (1.0 - 0.634196)
b = ts_rank(decay_linear(correlation(_ind(p.volume, p), mix, 17.4842), 6.92131), 13.4283)
out = np.minimum(a.to_numpy(), b.to_numpy())
_result = pd.DataFrame(out, index=a.index, columns=a.columns) * -1.0""",
    83: """ratio = safe_div(p.high - p.low, ts_sum(p.close, 5) / 5.0)
a = rank(delay(ratio, 2)) * rank(rank(p.volume))
_result = safe_div(a, safe_div(ratio, p.vwap - p.close))""",
    84: """_result = signed_power(ts_rank(p.vwap - ts_max(p.vwap, 15.3217), 20.7127), delta(p.close, 4.96796))""",
    85: """mix = p.high * 0.876703 + p.close * (1.0 - 0.876703)
a = rank(correlation(mix, p.adv(30), 9.61331))
b = rank(correlation(ts_rank((p.high + p.low) / 2.0, 3.70596), ts_rank(p.volume, 10.1595), 7.11408))
_result = a**b""",
    86: """a = ts_rank(correlation(p.close, ts_sum(p.adv(20), 14.7444), 6.00049), 20.4195)
b = rank((p.open + p.close) - (p.vwap + p.open))
_result = (a < b).astype(float) * -1.0""",
    87: """mix = p.close * 0.369701 + p.vwap * (1.0 - 0.369701)
a = rank(decay_linear(delta(mix, 1.91233), 2.65461))
b = ts_rank(decay_linear(correlation(_ind(p.adv(81), p), p.close, 13.4132).abs(), 4.89768), 14.4535)
out = np.maximum(a.to_numpy(), b.to_numpy())
_result = pd.DataFrame(out, index=a.index, columns=a.columns) * -1.0""",
    88: """a = rank(decay_linear((rank(p.open) + rank(p.low)) - (rank(p.high) + rank(p.close)), 8.06882))
b = ts_rank(decay_linear(correlation(ts_rank(p.close, 8.44728), ts_rank(p.adv(60), 20.6966), 8.01266), 6.65053), 2.61957)
out = np.minimum(a.to_numpy(), b.to_numpy())
_result = pd.DataFrame(out, index=a.index, columns=a.columns)""",
    89: """mix = p.low * 0.967285 + p.low * (1.0 - 0.967285)
a = ts_rank(decay_linear(correlation(mix, p.adv(10), 6.94279), 5.51607), 3.79744)
b = ts_rank(decay_linear(delta(_ind(p.vwap, p), 3.48158), 10.1466), 15.3012)
_result = a - b""",
    90: """a = rank(p.close - ts_max(p.close, 4.66719))
b = ts_rank(correlation(_ind(p.adv(40), p), p.low, 5.38375), 3.21856)
_result = (a**b) * -1.0""",
    91: """a = ts_rank(decay_linear(decay_linear(correlation(_ind(p.close, p), p.volume, 9.74928), 16.398), 3.83219), 4.8667)
b = rank(decay_linear(correlation(p.vwap, p.adv(30), 4.01303), 2.6809))
_result = (a - b) * -1.0""",
    92: """cond = (((p.high + p.low) / 2.0 + p.close) < (p.low + p.open)).astype(float)
a = ts_rank(decay_linear(cond, 14.7221), 18.8683)
b = ts_rank(decay_linear(correlation(rank(p.low), rank(p.adv(30)), 7.58555), 6.94024), 6.80584)
out = np.minimum(a.to_numpy(), b.to_numpy())
_result = pd.DataFrame(out, index=a.index, columns=a.columns)""",
    93: """a = ts_rank(decay_linear(correlation(_ind(p.vwap, p), p.adv(81), 17.4193), 19.848), 7.54455)
mix = p.close * 0.524434 + p.vwap * (1.0 - 0.524434)
b = rank(decay_linear(delta(mix, 2.77377), 16.2664))
_result = safe_div(a, b)""",
    94: """a = rank(p.vwap - ts_min(p.vwap, 11.5783))
b = ts_rank(correlation(ts_rank(p.vwap, 19.6462), ts_rank(p.adv(60), 4.02992), 18.0926), 2.70756)
_result = (a**b) * -1.0""",
    95: """a = rank(p.open - ts_min(p.open, 12.4105))
b = ts_rank(rank(correlation(ts_sum((p.high + p.low) / 2.0, 19.1351), ts_sum(p.adv(40), 19.1351), 12.8742)) ** 5, 11.7584)
_result = (a < b).astype(float)""",
    96: """a = ts_rank(decay_linear(correlation(rank(p.vwap), rank(p.volume), 3.83878), 4.16783), 8.38151)
inner = correlation(ts_rank(p.close, 7.45404), ts_rank(p.adv(60), 4.13242), 3.65459)
b = ts_rank(decay_linear(ts_argmax(inner, 12.6556), 14.0365), 13.4143)
out = np.maximum(a.to_numpy(), b.to_numpy())
_result = pd.DataFrame(out, index=a.index, columns=a.columns) * -1.0""",
    97: """mix = p.low * 0.721001 + p.vwap * (1.0 - 0.721001)
a = rank(decay_linear(delta(_ind(mix, p), 3.3705), 20.4523))
inner = correlation(ts_rank(p.low, 7.87871), ts_rank(p.adv(60), 17.255), 4.97547)
b = ts_rank(decay_linear(ts_rank(inner, 18.5925), 15.7152), 6.71659)
_result = (a - b) * -1.0""",
    98: """a = rank(decay_linear(correlation(p.vwap, ts_sum(p.adv(5), 26.4719), 4.58418), 7.18088))
inner = correlation(rank(p.open), rank(p.adv(15)), 20.8187)
b = rank(decay_linear(ts_rank(ts_argmin(inner, 8.62571), 6.95668), 8.07206))
_result = a - b""",
    99: """a = rank(correlation(ts_sum((p.high + p.low) / 2.0, 19.8975), ts_sum(p.adv(60), 19.8975), 8.8136))
b = rank(correlation(p.low, p.volume, 6.28259))
_result = (a < b).astype(float) * -1.0""",
    100: """raw = rank(safe_div((p.close - p.low) - (p.high - p.close), p.high - p.low) * p.volume)
a = 1.5 * scale(_ind(_ind(raw, p), p))
b = scale(_ind(correlation(p.close, rank(p.adv(20)), 5) - rank(ts_argmin(p.close, 30)), p))
_result = 0.0 - 1.0 * ((a - b) * safe_div(p.volume, p.adv(20)))""",
    101: """_result = safe_div(p.close - p.open, (p.high - p.low) + 0.001)""",
}


def _build_namespace(panel: AlphaPanel) -> dict[str, object]:
    """构造公式体的执行命名空间。

    Args:
        panel: 输入面板。

    Returns:
        dict: 可用的名字（算子 + 面板 + ``np``/``pd``）。
    """
    return {
        "np": np,
        "pd": pd,
        "p": panel,
        # 算子简写（与旧项目的 import 别名一一对应）
        "rank": op.rank,
        "scale": op.scale,
        "delay": op.delay,
        "delta": op.delta,
        "ts_sum": op.ts_sum,
        "ts_min": op.ts_min,
        "ts_max": op.ts_max,
        "ts_std": op.ts_std,
        "ts_rank": op.ts_rank,
        "ts_argmax": op.ts_argmax,
        "ts_argmin": op.ts_argmin,
        "ts_product": op.ts_product,
        "decay_linear": op.decay_linear,
        "correlation": op.correlation,
        "covariance": op.covariance,
        "signed_power": op.signed_power,
        "safe_div": op.safe_div,
        # indneutralize 简写。**签名必须是 (x, p)** —— 旧项目的
        # ``_ind(x: pd.DataFrame, p: AlphaPanel)`` 是两个参数，公式体里
        # 都写成 ``_ind(p.vwap, p)``。省略第二个参数会让 18 个 alpha 报
        # ``TypeError: <lambda>() takes 1 positional argument but 2 were given``。
        "_ind": lambda x, _panel=None: op.indneutralize(x, panel.industry),
        # 公式体里可能直接用到 TS_MEAN（旧项目 alias）
        "ts_mean": op.ts_mean,
    }


#: 已编译的公式体缓存。
_COMPILED: dict[int, object] = {}


def _compiled(num: int):
    """取（并缓存）某个 alpha 的编译结果。

    Args:
        num: 编号。

    Returns:
        code object。

    Raises:
        KeyError: 编号不存在。
    """
    code = _COMPILED.get(num)
    if code is None:
        body = ALPHA_BODIES[num]
        code = compile(body, f"<alpha_{num:03d}>", "exec")
        _COMPILED[num] = code
    return code


def compute_alpha(num: int, panel: AlphaPanel) -> pd.DataFrame:
    """计算单个 alpha。

    Args:
        num: 编号（1~101）。
        panel: 输入面板。

    Returns:
        pd.DataFrame: 宽表。

    Raises:
        KeyError: 编号不存在。
        TypeError: 公式体没有产出 ``_result``（数据表写错）。

    Note:
        用 ``exec`` 而不是 ``eval`` —— 公式体里有多条语句
        （``cond = ...`` 然后给 ``_result`` 赋值），``eval`` 只能处理单表达式。

        **安全性**：公式体是本模块里的常量字符串，不是外部输入。
        若将来要支持用户自定义公式，必须换成白名单 AST 求值器。
    """
    code = _compiled(num)
    namespace = _build_namespace(panel)
    try:
        exec(code, namespace)  # noqa: S102 - 公式体是本模块常量
    except NameError as exc:
        raise TypeError(f"Alpha#{num} 公式体引用了未定义的名字：{exc}") from exc
    if "_result" not in namespace:
        raise TypeError(f"Alpha#{num} 公式体没有产出 _result")
    return namespace["_result"]


def alpha_body(num: int) -> str:
    """取某个 alpha 的公式体原文（供审查/导出）。

    Args:
        num: 编号。

    Returns:
        str: 公式体。
    """
    return ALPHA_BODIES[num]


def alpha_numbers() -> list[int]:
    """全部可用编号（升序）。"""
    return sorted(ALPHA_BODIES)


def alpha_name(num: int) -> str:
    """规范名字，如 ``"Alpha#7"``。"""
    return f"Alpha#{num}"


def compute_many(
    panel: AlphaPanel,
    indices: Iterable[int] | None = None,
    progress=None,
) -> dict[int, pd.DataFrame]:
    """批量计算（**全部留在内存**）。

    Args:
        panel: 输入面板。
        indices: 只算这些编号；``None`` 表示全部。
        progress: 可选回调 ``(已完成, 总数, 名字)``。

    Returns:
        dict[int, pd.DataFrame]: ``{编号: 宽表}``。

    Note:
        101 张宽表全市场约 **5.8 GB**。想省内存用 :func:`iter_alphas`。
    """
    nums = sorted({int(i) for i in indices}) if indices is not None else alpha_numbers()
    out: dict[int, pd.DataFrame] = {}
    for k, num in enumerate(nums, 1):
        out[num] = compute_alpha(num, panel)
        if progress is not None:
            progress(k, len(nums), alpha_name(num))
    return out


def iter_alphas(panel: AlphaPanel, indices: Iterable[int] | None = None) -> Iterator[tuple[int, pd.DataFrame]]:
    """逐个产出 alpha，**用完即释放**。

    Args:
        panel: 输入面板。
        indices: 只算这些编号。

    Yields:
        tuple[int, pd.DataFrame]: ``(编号, 宽表)``。

    Note:
        ``compute_many`` 会把 101 张宽表全部留在内存（全市场约 5.8 GB）；
        本函数每次只保留一张，适合「算完立刻落库/统计」的场景。
    """
    nums = sorted({int(i) for i in indices}) if indices is not None else alpha_numbers()
    for num in nums:
        yield num, compute_alpha(num, panel)


__all__ = [
    "ALPHA_BODIES",
    "AlphaPanel",
    "alpha_body",
    "alpha_name",
    "alpha_numbers",
    "compute_alpha",
    "compute_many",
    "iter_alphas",
]
