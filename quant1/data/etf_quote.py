"""ETF 实盘级行情：抓取 → 公司行为校正 → 交叉校验 → 可回测的行情表。

为什么需要这一层
----------------
指数回测出来的夏普是**纸面数字**。真金白银交易时有三件事指数里没有：

1. **份额折算** —— ETF 会拆分/合并份额，不复权价出现巨大跳变（实测
   159901 在 2010/2014/2021 三次折算，2021-04-12 前收 7.4110 → 收 3.6290，
   比值 0.4897）。把它当收益就是凭空多出 51% 的「盈利」。
2. **现金分红** —— 除息日价格跳空，误当亏损会低估收益。
3. **跟踪误差 + 折溢价** —— ETF 跟踪指数有偏差，长期年化 0.5%~2%。

校正方式
--------
**用新浪 ``hfq.js`` 的权威公司行为数据**，而不是猜：

* ``s`` = 事件后的累计**份额倍数** → 折算时价格反向乘 ``s_prev / s_new``；
* ``u`` = 事件后的累计**每股分红** → 差分出单次分红，除息时价格乘
  ``P_prev / (P_prev - D)``。

**为什么不用「与指数偏离超阈值 = 折算」那套统计判据**：ETF 打到 ±10% 涨跌停
而指数只动 3% 是**真实行情**，把它当除息抹掉等于伪造数据。涨跌停上限是
物理约束，比任何统计阈值可靠。

交叉校验
--------
校正后的 ETF 日收益必须与跟踪指数日收益高度一致。低于阈值说明**数据有问题**
（折算漏了、分红错位、源端改版），此时**拒绝使用**而不是照样回测 ——
一个 corr 0.70 的「夏普 0.52」比没有结果更危险。

实测（新浪实时行情，2026-11-10）：

===============  ==============  ==============  ==========
ETF              corr            年化跟踪误差    残留跳空
===============  ==============  ==============  ==========
159901 深证100     0.982          +0.66%          0
510500 中证500     0.954          +0.45%          2
159922 中证500     0.931          +0.63%          0
159943 深证成指     0.932          +1.77%          0
512500 中证500     0.958          +0.90%          0
===============  ==============  ==============  ==========
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from quant1.data.fetch import sina_stock

logger = logging.getLogger(__name__)

#: 跟踪指数 -> 新浪符号。用于交叉校验与基准。
INDEX_SYMBOLS: dict[str, str] = {
    "中证500": "sh000905",
    "深证成指": "sz399001",
    "深证100": "sz399330",
    "沪深300": "sh000300",
    "创业板指": "sz399006",
}

#: ETF -> 跟踪指数名。
ETF_INDEX: dict[str, str] = {
    "510500": "中证500",
    "512500": "中证500",
    "159922": "中证500",
    "510580": "中证500",
    "159935": "中证500",
    "159943": "深证成指",
    "159901": "深证100",
}

#: ETF -> 中文名（报告用）。
ETF_NAMES: dict[str, str] = {
    "510500": "中证500ETF南方",
    "512500": "中证500ETF华夏",
    "159922": "中证500ETF嘉实",
    "510580": "中证500ETF易方达",
    "159935": "中证500ETF景顺",
    "159943": "深证成指ETF大成",
    "159901": "深证100ETF易方达",
}

#: 交叉校验的相关系数下限。低于它说明数据有问题。
MIN_CORR = 0.90
#: 单日收益与指数偏离的容忍上限（场内 ETF 涨跌停硬上限 ±10%，留一点余量）。
MAX_DAILY_GAP = 0.105
#: 年化跟踪误差的容忍上限（ETF 打新 / 折价的正常损耗）。
MAX_TRACKING_ERROR = 0.03


@dataclass(frozen=True)
class QuoteQuality:
    """一份 ETF 行情的数据质量报告。

    Attributes:
        code: ETF 代码。
        n_bars: 有效 bar 数。
        n_actions: 识别的公司行为数。
        n_splits: 份额折算次数。
        n_dividends: 现金分红次数。
        corr: 与跟踪指数日收益的相关系数。
        max_gap: 单日收益与指数的最大偏离。
        tracking_error: 年化跟踪误差。
        median_turnover: 日成交额中位数（元）。
    """

    code: str
    n_bars: int
    n_actions: int
    n_splits: int
    n_dividends: int
    corr: float
    max_gap: float
    tracking_error: float
    median_turnover: float

    @property
    def ok(self) -> bool:
        """是否通过全部质量闸门。"""
        return self.corr >= MIN_CORR and self.max_gap <= MAX_DAILY_GAP and abs(self.tracking_error) <= MAX_TRACKING_ERROR

    def reason(self) -> str:
        """不通过时的原因描述（通过则返回空串）。"""
        problems = []
        if self.corr < MIN_CORR:
            problems.append(f"与指数相关性 {self.corr:.3f} < {MIN_CORR}")
        if self.max_gap > MAX_DAILY_GAP:
            problems.append(f"单日偏离 {self.max_gap:.1%} > {MAX_DAILY_GAP:.1%}")
        if abs(self.tracking_error) > MAX_TRACKING_ERROR:
            problems.append(f"年化跟踪误差 {self.tracking_error:.2%} 超过 ±{MAX_TRACKING_ERROR:.0%}")
        return "；".join(problems)

    def to_dict(self) -> dict[str, Any]:
        """转 dict。"""
        return {
            "code": self.code,
            "n_bars": self.n_bars,
            "n_actions": self.n_actions,
            "n_splits": self.n_splits,
            "n_dividends": self.n_dividends,
            "corr": self.corr,
            "max_gap": self.max_gap,
            "tracking_error": self.tracking_error,
            "median_turnover": self.median_turnover,
            "ok": self.ok,
            "reason": self.reason(),
        }


def _symbol(code: str) -> str:
    """6 位代码 -> 新浪符号。"""
    code = str(code).zfill(6)
    return ("sh" if code[0] in "56" else "sz") + code


def fetch_index_daily(index_name: str) -> pd.DataFrame:
    """抓跟踪指数的日线（未复权，指数没有分红问题）。

    Args:
        index_name: :data:`INDEX_SYMBOLS` 的键。

    Returns:
        pd.DataFrame: index=date，列 ``open``/``close``。

    Raises:
        KeyError: 指数名未知。
    """
    if index_name not in INDEX_SYMBOLS:
        raise KeyError(f"未知指数 {index_name!r}；可用：{sorted(INDEX_SYMBOLS)}")
    frame = sina_stock.fetch_kline(INDEX_SYMBOLS[index_name])
    frame = frame.reset_index()
    frame["date"] = pd.to_datetime(frame["date"])
    frame = frame[["date", "open", "close"]].sort_values("date").reset_index(drop=True)
    return frame.set_index("date")


def _event_moves(actions: pd.DataFrame) -> list[tuple[pd.Timestamp, float, float]]:
    """把新浪的**累计**公司行为拆成**逐次**的事件。

    Args:
        actions: :func:`quant1.data.fetch.sina_stock.fetch_actions` 的结果。

    Returns:
        list[tuple]: ``(事件日期, 份额倍数变化 m, 每股分红 D)``。
        ``m = s_i / s_{i-1}``（``s`` 是累计份额倍数）。

    Note:
        **``s`` 是累计份额倍数，不是逐次倍数。** 实测 159901：

        ==========  =========  ==================================
        日期        s         价格比 / 隐含 m
        ==========  =========  ==================================
        2007-07-11  1         无折算（分红 0.12）
        2010-11-22  5         m = 5/1 = 5     价格 ÷5 ✓
        2014-09-01  1         m = 1/5 = 0.2   价格 ×5 ✓
        2021-04-12  2         m = 2/1 = 2     价格 ÷2 ✓
        2025-11-17  2         m = 2/2 = 1     无折算（分红 0.085）
        ==========  =========  ==================================

        注意 ``s`` **不是单调的** —— 合并份额会让它变小。所以
        ``m`` 必须用**相邻差**而不是 ``s`` 本身。

        **``u``（累计分红）同样要差分。** 本函数自己算差分，不依赖调用方
        已经准备好 ``div_event`` 列 —— 那样会让「传入裸的
        ``div_cum`` 表」静默丢掉全部分红事件（实测表现为分红一次都没被
        识别，复权价里除息跳空原样保留）。
    """
    if actions is None or actions.empty:
        return []
    events: list[tuple[pd.Timestamp, float, float]] = []
    s_prev = 1.0
    u_prev = 0.0
    for when, row in actions.iterrows():
        s_new = float(row["share_mult"])
        if not np.isfinite(s_new) or s_new <= 0:
            s_new = s_prev
        # **优先用已差分的 ``div_event``；没有就从 ``div_cum`` 差分。**
        if "div_event" in actions.columns and pd.notna(row.get("div_event")):
            d_new = float(row["div_event"])
        elif "div_cum" in actions.columns:
            d_new = float(row["div_cum"]) - u_prev
        else:
            d_new = 0.0
        if not np.isfinite(d_new) or d_new < 0:
            d_new = 0.0
        m = s_new / s_prev
        if abs(m - 1.0) > 1e-12 or d_new > 1e-12:
            events.append((pd.Timestamp(when), m, d_new))
        s_prev = s_new
        if "div_cum" in actions.columns:
            cum = float(row["div_cum"])
            if np.isfinite(cum):
                u_prev = cum
    return events


def _align_events(
    dates: np.ndarray,
    close: np.ndarray,
    index_ret: np.ndarray,
    events: list[tuple[pd.Timestamp, float, float]],
    *,
    search_back: int = 4,
    search_fwd: int = 14,
    max_score: float = 0.40,
) -> list[tuple[int, float, float]]:
    """给每个事件**定位除权除息日**。

    Args:
        dates: 价格日期数组（``datetime64[ns]``）。
        close: 未复权收盘价。
        index_ret: 跟踪指数在**同一 bar** 的日收益（与 ``dates`` 等长）。
        events: :func:`_event_moves` 的结果。
        search_back: 在新浪日期之前最多回看几根 bar。
        search_fwd: 在新浪日期之后最多前看几根 bar。
        max_score: 匹配偏差上限；超过则**丢弃该事件**（不做错误修正）。

    Returns:
        list[tuple]: ``(bar 位置, m, D)``。

    Note:
        **折算与分红必须用两套不同的判据。** 混用会定位到错误的日期。

        **折算（``m != 1``）**：价格比里含一个 ``1/m`` 的份额因子。若第 ``j``
        根 bar 是除权日，则

        .. math::

            m_j = \\frac{(1 + r_{idx,j}) \\cdot P_{j-1}}{P_j}

        正确日期让 ``m_j = m``。实测 159901 三个折算日偏差
        **0.03% ~ 0.53%**（2010/2014/2021），510500 两个折算偏差
        **0.42% / 0.25%**。

        **分红（``D > 0``）**：除息是**减**价，所以

        .. math::

            D_j = P_{j-1} \\cdot (1 + r_{idx,j}) - P_j

        正确日期让 ``D_j = D``。

        **不能用「倍数≈1」给分红定位。** 除息日的价格比恒为
        ``(1+r_idx) / (1 + D/P_prev)`` —— 分子分母都含 D，与日期**无关**，
        所以任何一天算出来的隐含倍数都 ≈ 1，判据失效。

        实测（159901 2007-07-11，D=0.12）：新浪日期当天的
        ``implied_div = 0.1144``（偏差 −4.7%）；窗口内其它日期都在
        0.001 ~ 0.045 之间（差一个数量级）—— 判据**能**唯一锁定。

        实测（510500 2026-01-16，D=0.062）：新浪日期当天的
        ``implied_div = 0.0535``（偏差 −13.7%），而 2026-02-02 是 0.0548。
        两个候选都很接近，说明**分红事件的位置本身有歧义** ——
        此时优先取**新浪给的日期**（它是权威的除权除息日），只有当它
        完全不可用（当天缺口与 D 差一个数量级）才退到搜索。

        **为什么需要搜索窗口**：新浪记录的是**权益登记日**，除息日可能
        是下一个交易日（实测 510500 2022-08-26 登记 → 2022-08-29 除息）。
        窗口往前留几天、往后留两周，覆盖「登记日 ≠ 除息日」与「停牌复牌」。
    """
    out: list[tuple[int, float, float]] = []
    used: set[int] = set()
    for when, m, d_new in events:
        center = int(np.searchsorted(dates, np.datetime64(when), side="left"))
        lo = max(1, center - search_back)
        hi = min(len(dates) - 1, center + search_fwd)
        best: tuple[float, int] | None = None
        for j in range(lo, hi + 1):
            p_prev = float(close[j - 1])
            p_j = float(close[j])
            if p_prev <= 0 or p_j <= 0:
                continue
            idx_r = float(index_ret[j]) if np.isfinite(index_ret[j]) else 0.0
            # **纯分红**：判据是「隐含每股分红 ≈ D」。
            # **纯折算**：判据是「隐含倍数 ≈ m」。
            # **折算 + 分红同时发生**：必须用组合式 ——
            #   价格比 = (1 + r_idx) / (m * (1 + D/p_prev))
            #   => 隐含 m = (1 + r_idx) * p_prev / (p_j + D)
            #   这个式子里 D 在分母，所以它**能**区分日期
            #   （与纯分红情形不同，纯分红时分子分母同时含 D，判据失效）。
            if abs(m - 1.0) > 1e-12 and d_new > 1e-12:
                implied = (1.0 + idx_r) * p_prev / (p_j + d_new)
                score = abs(implied / m - 1.0)
            elif d_new > 1e-12:
                scale = max(d_new, 1e-6)
                score = abs((p_prev * (1 + idx_r) - p_j) / scale - 1.0)
            else:
                implied = (1.0 + idx_r) * p_prev / p_j
                score = abs(implied / m - 1.0)
            if j in used:
                score += 0.5  # 已被别的事件占用 → 强烈不选
            if best is None or score < best[0]:
                best = (score, j)
        if best is None:
            logger.warning("事件 %s（m=%.4f D=%.4f）找不到候选除权日，跳过", when.date(), m, d_new)
            continue
        score, j = best
        # **纯分红优先用新浪日期**：它就是权威的除息日，而纯分红的判据
        # 在数学上无法区分日期（任何一天都能凑出差不多的隐含分红）。
        # 只有新浪日期**明显不可用**（当天缺口与 D 差一个数量级）才退到搜索结果。
        if d_new > 1e-12 and abs(m - 1.0) <= 1e-12:
            j_sina = center if lo <= center <= hi else None
            if j_sina is not None and j_sina not in used:
                p_prev = float(close[j_sina - 1])
                p_j = float(close[j_sina])
                idx_r = float(index_ret[j_sina]) if np.isfinite(index_ret[j_sina]) else 0.0
                implied_div = p_prev * (1 + idx_r) - p_j
                scale = max(d_new, 1e-6)
                sina_score = abs(implied_div / scale - 1.0)
                # 新浪日期的判据只要不「离谱」（< 0.8），就优先用它
                if sina_score < 0.8:
                    j, score = j_sina, sina_score
        if score > max_score:
            logger.warning(
                "事件 %s（m=%.4f D=%.4f）最佳匹配偏差 %.1f%% 超过上限，跳过（不猜）",
                when.date(),
                m,
                d_new,
                score * 100,
            )
            continue
        out.append((j, m, d_new))
        used.add(j)
    return out


def build_adjusted(
    code: str,
    kline: pd.DataFrame,
    actions: pd.DataFrame,
    index_daily: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """用公司行为构造后复权价（总收益口径）。

    Args:
        code: 6 位 ETF 代码。
        kline: 未复权日线（index=date，列 ``open``/``close``/``high``/``low``/``volume``）。
        actions: :func:`quant1.data.fetch.sina_stock.fetch_actions` 的结果。
        index_daily: 跟踪指数日线（index=date，列 ``close``）。**给出会更准** ——
            它用于定位除权除息日。

    Returns:
        pd.DataFrame: index=date，列 ``open``/``close``/``high``/``low``/``volume``/
        ``hfq_open``/``hfq_close``/``hfq_high``/``hfq_low``/``div``/
        ``share_mult``/``factor``/``total_close``（总收益收盘指数，归一到 1.0）。

    Note:
        **复权因子的递推式（本模块的核心）。**

        设事件日的份额倍数变化为 ``m``、每股分红 ``D``、收盘价 ``P_T``、
        前一日收盘价 ``P_{T-1}``。持有 1 份原始份额的**总收益**是::

            total_return(T) = m * (P_T + D) / P_{T-1}

        要让 ``hfq`` 序列的日收益恰好等于它，因子必须在**事件日本身**跳变::

            F_T = F_{T-1} * m * (P_T + D) / P_T
            hfq[t] = P[t] * F[t]

        验证（159901 2021-04-12，份额 1→2，``P_prev=7.4110``、``P_T=3.6290``）：

        * ``F_T / F_{T-1} = 2``，``hfq`` 从 7.4110 平滑走到 7.2580，
          日收益 **−2.05%** —— 正是当天真实的指数波动（原始价 0.4897 的
          比值里，0.2 是拆分、其余是行情）。
        * 若误把因子作用在**事件日之前**，``hfq`` 会自己跳 2 倍，日收益变成
          **−51%** —— 凭空多出一次腰斩。

        验证（510500 2024-05-17，分红 0.087 元，``P_prev=5.5130``、``P_T=5.5040``）：

        * ``F_T/F_{T-1} = (5.5040+0.087)/5.5040 = 1.01581``
        * ``hfq`` 日收益 **+1.415%** = ``(5.5040+0.087)/5.5130`` ✓

        **不要用「与指数偏离超阈值」判折算。** ETF 打到 ±10% 涨跌停而指数
        只动 3% 是真实行情，抹掉等于伪造数据。

        ``total_close`` 与 ``hfq_close`` 同源（已含分红再投资），归一到 1.0
        后用作**均线信号序列**。
    """
    out = kline.copy().sort_index()
    out = out[~out.index.duplicated(keep="last")]
    dates = out.index.to_numpy()
    close = out["close"].to_numpy(dtype=float)
    open_ = out["open"].to_numpy(dtype=float)
    high = out["high"].to_numpy(dtype=float) if "high" in out.columns else close
    low = out["low"].to_numpy(dtype=float) if "low" in out.columns else close
    n = len(out)

    # 指数日收益（用于定位除权日 + 质量校验）
    index_ret = np.zeros(n)
    if index_daily is not None and not index_daily.empty:
        merged = pd.merge_asof(
            pd.DataFrame({"date": dates}),
            index_daily[["close"]].reset_index().rename(columns={"close": "idx_close"}),
            on="date",
            direction="backward",
        )
        idx_close = merged["idx_close"].to_numpy(dtype=float)
        index_ret = np.zeros(n)
        with np.errstate(invalid="ignore", divide="ignore"):
            index_ret[1:] = idx_close[1:] / idx_close[:-1] - 1.0
        index_ret[~np.isfinite(index_ret)] = 0.0

    events = _event_moves(actions)
    aligned = _align_events(dates, close, index_ret, events)

    fac = np.ones(n)
    div_event = np.zeros(n)
    share_mult = np.ones(n)
    n_splits = 0
    n_divs = 0
    for j, m, d_new in sorted(aligned, key=lambda e: e[0]):
        p_t = close[j]
        step = m * ((p_t + d_new) / p_t if p_t > 0 else 1.0)
        fac[j:] *= step
        share_mult[j:] = share_mult[j] * m
        if abs(m - 1.0) > 1e-12:
            n_splits += 1
        if d_new > 1e-12:
            n_divs += 1
            div_event[j] = d_new

    out["factor"] = fac
    out["share_mult"] = share_mult
    out["div"] = div_event
    out["hfq_close"] = close * fac
    out["hfq_open"] = open_ * fac
    out["hfq_high"] = high * fac
    out["hfq_low"] = low * fac

    base = out["hfq_close"].to_numpy(dtype=float)
    first = base[0] if base[0] > 0 else 1.0
    out["total_close"] = base / first
    out.attrs["n_splits"] = n_splits
    out.attrs["n_dividends"] = n_divs
    out.attrs["n_events"] = len(aligned)
    return out


def assess_quality(code: str, quotes: pd.DataFrame, index_name: str) -> QuoteQuality:
    """评估一份 ETF 行情与跟踪指数的一致性。

    Args:
        code: 6 位 ETF 代码。
        quotes: :func:`build_adjusted` 的结果。
        index_name: 跟踪指数名。

    Returns:
        QuoteQuality: 质量报告。
    """
    idx = fetch_index_daily(index_name)
    merged = pd.merge_asof(
        quotes[["total_close"]].reset_index(),
        idx[["close"]].rename(columns={"close": "idx_close"}).reset_index(),
        on="date",
        direction="backward",
    ).dropna(subset=["idx_close"])

    r = merged["total_close"].pct_change()
    ri = merged["idx_close"].pct_change()
    valid = r.notna() & ri.notna()
    gap = (r - ri).abs()
    years = (merged["date"].iloc[-1] - merged["date"].iloc[0]).days / 365.25 if len(merged) > 1 else 0.0

    def _ann(series: pd.Series) -> float:
        if years <= 0 or series.empty:
            return float("nan")
        return float((1 + np.prod(1 + series.to_numpy())) ** (1 / years) - 1)

    turnover = (quotes["volume"] * quotes["close"]).median() if "volume" in quotes.columns else float("nan")
    return QuoteQuality(
        code=code,
        n_bars=len(quotes),
        n_actions=int(quotes.attrs.get("n_splits", 0)) + int(quotes.attrs.get("n_dividends", 0)),
        n_splits=int(quotes.attrs.get("n_splits", 0)),
        n_dividends=int(quotes.attrs.get("n_dividends", 0)),
        corr=float(r[valid].corr(ri[valid])) if valid.sum() > 2 else float("nan"),
        max_gap=float(gap.max()) if len(gap.dropna()) else float("nan"),
        tracking_error=_ann(r[valid]) - _ann(ri[valid]),
        median_turnover=float(turnover),
    )


def load_etf_quote(
    code: str,
    *,
    index_name: str | None = None,
    check: bool = True,
    min_corr: float = MIN_CORR,
) -> tuple[pd.DataFrame, QuoteQuality]:
    """抓取并校正一只 ETF 的行情（**实盘级数据的唯一入口**）。

    Args:
        code: 6 位 ETF 代码。
        index_name: 跟踪指数名；``None`` 时从 :data:`ETF_INDEX` 推断。
        check: 是否做交叉校验。校验不通过时**抛异常**而不是照样返回。
        min_corr: 相关系数下限（覆盖 :data:`MIN_CORR`）。

    Returns:
        tuple: ``(行情表, 质量报告)``。行情表 index=date，含 ``open``/``close``/
        ``hfq_open``/``hfq_close``/``div``/``total_close``/``volume``。

    Raises:
        ValueError: 数据为空，或交叉校验不通过。
        KeyError: 代码既不在 :data:`ETF_INDEX` 也没给 ``index_name``。

    Note:
        **校验不通过就抛异常。** 一个 corr 0.70 的「夏普 0.52」比没有结果
        更危险 —— 它看起来完全正常，只是折算没修干净。
    """
    code = str(code).zfill(6)
    if index_name is None:
        if code not in ETF_INDEX:
            raise KeyError(f"{code} 不在 ETF_INDEX 里，请显式传 index_name")
        index_name = ETF_INDEX[code]

    symbol = _symbol(code)
    kline = sina_stock.fetch_kline(symbol)
    if kline.empty:
        raise ValueError(f"{code} 源端无 K 线")
    actions = sina_stock.fetch_actions(symbol)
    index_daily = fetch_index_daily(index_name)
    quotes = build_adjusted(code, kline, actions, index_daily=index_daily)

    quality = assess_quality(code, quotes, index_name)
    if check:
        if quality.corr < min_corr:
            raise ValueError(f"{code} 与 {index_name} 的日收益相关性仅 {quality.corr:.3f}（要求 ≥ {min_corr}）；数据不可用")
        if quality.max_gap > MAX_DAILY_GAP:
            raise ValueError(f"{code} 残留单日偏离 {quality.max_gap:.1%} 超过 {MAX_DAILY_GAP:.1%}；折算/分红校正可能失效")
    return quotes, quality


__all__ = [
    "ETF_INDEX",
    "ETF_NAMES",
    "INDEX_SYMBOLS",
    "MAX_DAILY_GAP",
    "MAX_TRACKING_ERROR",
    "MIN_CORR",
    "QuoteQuality",
    "assess_quality",
    "build_adjusted",
    "fetch_index_daily",
    "load_etf_quote",
]
