"""周线多因子：持有周期对照实验。

为什么需要这个脚本
------------------
「周线选股 + 周一买周五卖」听起来像价值投资，实际是**周频动量/反转**策略。
两者的代价完全不同，必须用同一批因子、同一区间、同一套摩擦成本直接对比，
否则「哪个收益高」的结论会被换手率差异掩盖。

四个方案
--------

=============  ==================  ==========  ================
方案            调仓节奏            年换手       说明
=============  ==================  ==========  ================
``weekly_flat``  每周一买、周五清仓    ~50 次      用户的原始想法
``weekly_hold``  每周一换仓、不强制平仓  ~50 次      只看「强制平仓」的代价
``monthly``      每月首个交易日换仓    ~12 次      周线信号 + 月频执行
``quarterly``    每季首个交易日换仓    ~4 次       周线信号 + 季频执行
=============  ==================  ==========  ================

前两个的差异**只有一条**：周五是否强制卖出。这样能把「周末风险裸露」和
「换手成本」两个因素拆开 —— 否则「周方案收益低」到底是哪个原因，
永远说不清。

可比性保证
----------
四个方案共用 :func:`simulate` 这一个撮合内核：同样的打分函数、同样的股票池、
同样的成本参数、同样的涨跌停掩码。差异**只有** :func:`rebalance_mask`
（哪些交易日调仓）和 ``flat_friday``，净值都归一化到起点 1.0。

如果各方案各写一套撮合，比较就没有意义 —— 差异会混进实现细节里。

成本口径
--------
用 ``config`` 的默认值 + 最低 5 元佣金：

* 买入 ``0.0003``，卖出 ``0.0008``（含印花税 ``0.0005``）；
* 单笔最低佣金 5 元；
* **不含**冲击成本/滑点 —— 那是另一个数量级的不确定性，单列在报告里。

用法::

    python -m quant1.scripts.weekly --max-codes 300
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from quant1.backtest.price_basis import PRICE_ROUND_NDIGITS
from quant1.config import DAYS_PER_YEAR, TRADING_DAYS_PER_YEAR
from quant1.factors.groups import build_limit_masks

logger = logging.getLogger(__name__)

#: 每个方案：``(显示名, 调仓节奏, 是否周五强制平仓)``。
SCHEMES: dict[str, tuple[str, str, bool]] = {
    "weekly_flat": ("周一买/周五清仓", "weekly", True),
    "weekly_hold": ("周一换仓/不强制平仓", "weekly", False),
    "monthly": ("周线信号+月频调仓", "monthly", False),
    "quarterly": ("周线信号+季频调仓", "quarterly", False),
}

#: 选股方向：``key -> 显示名``。
#:
#: 这一段是实验的核心发现：A 股 2018-2025 的因子-收益关系是**倒 U 型**，
#: 两端都差、中间好。所以「做多最高分位」在这段样本里必然亏钱 ——
#: 换方向跑不是调参，是为了确认亏钱来自「选哪一端」而不是「选股能力为零」。
SIDES: dict[str, str] = {"top": "做多最高分位", "mid": "做多中间分位(排除两端 20%)", "bottom": "做多最低分位"}

#: ``mid`` 方向排除的两端比例（``0.2`` 表示保留 ``0.2 ~ 0.8``）。
MID_EXCLUDE_TAIL = 0.2

#: 年化用的天数基数。统一来自 :mod:`quant1.config`（244，与绩效模块一致）。
#: 自然日年数基数（含闰年修正）同样来自 config。

#: 默认区间与资金。
DEFAULT_START = "2018-01-01"
DEFAULT_END = "2025-12-31"
DEFAULT_MAX_CODES = 300
DEFAULT_N_HOLD = 20
DEFAULT_CASH = 1_000_000.0
#: 取因子前的预热天数（滚动窗口最长 250 日）。
DEFAULT_WARMUP_DAYS = 400


@dataclass
class SchemeResult:
    """单个方案的对照结果。

    Attributes:
        key: 方案键名（:data:`SCHEMES` 的键）。
        label: 显示名。
        nav: 归一化净值序列（index 为日期）。
        n_rebalances: 实际调仓次数。
        n_trades: 实际成交笔数（被涨跌停挡掉的不算）。
        turnover: 累计单边换手率（成交额 / 平均净值 / 年数）。
        blocked: 因涨跌停/停牌被挡掉的委托数。
        annual: 年化收益。
        vol: 年化波动。
        sharpe: 夏普（无风险利率取 0）。
        max_dd: 最大回撤（负数）。
        total: 区间累计收益。
        calmar: 年化收益 / |最大回撤|。
    """

    key: str
    label: str
    nav: pd.Series
    n_rebalances: int = 0
    n_trades: int = 0
    turnover: float = 0.0
    blocked: int = 0
    annual: float = 0.0
    vol: float = 0.0
    sharpe: float = 0.0
    max_dd: float = 0.0
    total: float = 0.0
    calmar: float = 0.0
    diagnostics: dict[str, float] = field(default_factory=dict)


# --------------------------------------------------------------------------
# 调仓日
# --------------------------------------------------------------------------


def rebalance_mask(dates: Sequence[pd.Timestamp], cadence: str) -> np.ndarray:
    """生成「哪些交易日调仓」的布尔掩码。

    Args:
        dates: 交易日序列（升序）。
        cadence: ``weekly`` / ``monthly`` / ``quarterly``。

    Returns:
        np.ndarray: 与 ``dates`` 等长的布尔数组，``True`` 表示该日收盘后打分、
        次日开盘成交。

    Raises:
        ValueError: ``cadence`` 非法。

    Note:
        **最后一个交易日恒为 ``False``** —— 没有次日开盘可成交，调仓会落空。
        这与 ``GroupEngine.run`` 的 ``i + 1 < T`` 判据一致。

        ``weekly`` 用 ``isocalendar`` 的 ``(year, week)`` 而不是「星期几 == 0」：
        遇节假日时周一不开市，用星期几判会让那一周**整周不调仓**。
    """
    n = len(dates)
    mask = np.zeros(n, dtype=bool)
    if n == 0:
        return mask
    idx = pd.DatetimeIndex(dates)
    if cadence == "weekly":
        period = idx.isocalendar()
        keys = period["year"].to_numpy() * 100 + period["week"].to_numpy()
    elif cadence == "monthly":
        keys = idx.year.to_numpy() * 100 + idx.month.to_numpy()
    elif cadence == "quarterly":
        keys = idx.year.to_numpy() * 10 + idx.quarter.to_numpy()
    else:
        raise ValueError(f"cadence 必须是 weekly/monthly/quarterly，收到 {cadence!r}")
    first = np.r_[True, keys[1:] != keys[:-1]]
    mask |= first
    mask[-1] = False
    return mask


def week_last_mask(dates: Sequence[pd.Timestamp]) -> np.ndarray:
    """每周最后一个交易日（用于周五强制清仓）。

    Args:
        dates: 交易日序列（升序）。

    Returns:
        np.ndarray: 布尔数组，最后一个元素恒为 ``True``。

    Note:
        用 ``np.r_[week_key[1:] != week_key[:-1], True]`` 构造 —— 即「下一个
        交易日的周编号与今天不同」或「今天是最后一天」。
    """
    if len(dates) == 0:
        return np.zeros(0, dtype=bool)
    idx = pd.DatetimeIndex(dates)
    iso = idx.isocalendar()
    week_key = iso["year"].to_numpy() * 100 + iso["week"].to_numpy()
    return np.r_[week_key[1:] != week_key[:-1], True]


# --------------------------------------------------------------------------
# 撮合内核（四方案共用）
# --------------------------------------------------------------------------


#: 涨跌停判定必需的**原始**价格列。
#:
#: **不能跟着 ``adjusted`` 走。** 复权价的量级与原始价不同，拿它去比原始的
#: ``high``/``low`` 会让 ``open >= high`` 几乎恒真 —— 实测把 46 万格全判成
#: 「开盘即涨停」，而正确答案是 1 千格（量纲错误，不是精度问题）。
RAW_PRICE_FIELDS: tuple[str, ...] = ("open", "high", "low", "close")


def _price_matrix(frame: pd.DataFrame, codes: list[str]) -> dict[str, np.ndarray]:
    """把长表透视成 ``{列名: (交易日, 股票)}`` 矩阵。

    Args:
        frame: 长表，含 ``date`` / ``code`` 及价格列。
        codes: 股票代码（决定列顺序）。

    Returns:
        dict[str, np.ndarray]: 各价格列的 float64 矩阵。键至少含
        :data:`RAW_PRICE_FIELDS`，外加 ``frame.attrs["price_fields"]``
        里的成交口径列。

    Note:
        **复权价必须过 ``round(PRICE_ROUND_NDIGITS)``。** 库里价格是 DuckDB
        ``FLOAT``（float32），真实报价 ``5.31`` 读出来是 ``5.309999942779541``，
        误差会随每次买卖的现金结算累积。见
        :data:`quant1.backtest.price_basis.PRICE_ROUND_NDIGITS`。

        旧项目**本脚本漏了这一步**（它的 timing 引擎有），所以旧版本的净值
        带 float32 尾巴 —— 新项目统一处理。
    """
    extra = tuple(frame.attrs.get("price_fields", ()))
    fields = list(dict.fromkeys([*RAW_PRICE_FIELDS, *extra]))
    fields = [f for f in fields if f in frame.columns]
    wide = frame.pivot(index="date", columns="code", values=fields).sort_index()
    order: list[tuple[str, str]] = []
    for f in fields:
        order += [(f, c) for c in codes]
    wide = wide.loc[:, order]
    out: dict[str, np.ndarray] = {}
    for f in fields:
        block = wide[f].to_numpy(dtype=np.float64)
        if np.isfinite(block).any():
            block = np.round(block, PRICE_ROUND_NDIGITS)
        out[f] = block
    return out


def simulate(
    data: pd.DataFrame,
    score_col: str,
    cadence: str,
    flat_friday: bool,
    *,
    n_hold: int = DEFAULT_N_HOLD,
    cash: float = DEFAULT_CASH,
    buy_comm: float | None = None,
    sell_comm: float | None = None,
    min_commission: float | None = None,
    adjusted: bool = True,
) -> SchemeResult:
    """用一套撮合逻辑模拟「等权持有前 ``n_hold`` 名」的组合。

    四个对照方案**只**通过 ``cadence`` 和 ``flat_friday`` 区分，其余全部相同。
    这是本模块唯一允许的差异来源。

    撮合细节（与 ``GroupEngine`` 保持一致的语义）：

    1. 信号日 ``t`` 收盘后打分，**``t+1`` 开盘**成交（无未来函数）；
    2. 买入用 ``t+1`` 开盘价，按等权分配可用现金；
    3. 涨跌停/停牌掩码：涨停禁买、跌停禁卖；
    4. 单笔最低佣金按配置；
    5. ``flat_friday=True`` 时，每周最后一个交易日开盘清空全部持仓。

    Args:
        data: 含 ``date`` / ``code`` / 价格列及因子列的长表；``adjusted=True``
            时还需 ``hfq_open`` / ``hfq_close``。
        score_col: 打分列名（值越大越优先买入）。
        cadence: 调仓节奏，见 :func:`rebalance_mask`。
        flat_friday: 是否每周最后一个交易日开盘强制清仓。
        n_hold: 每期持仓只数。
        cash: 初始资金。
        buy_comm: 买入费率；``None`` 用配置默认值。
        sell_comm: 卖出费率；``None`` 用配置默认值。
        min_commission: 单笔最低佣金；``None`` 用配置默认值。
        adjusted: 是否用复权价撮合（默认 ``True``）。

    Returns:
        SchemeResult: 含净值与各项指标。

    Raises:
        ValueError: ``adjusted=True`` 但缺复权列。

    Note:
        **预算必须按「剩余现金 / 剩余待买只数」动态算**，不能预先算一个
        固定的 ``total_now / n_hold`` 然后每只都用它。固定预算时每只都花掉
        ``budget``，加上佣金后总额超过可用现金，最后几只买不起 ——
        实测建仓后还剩 24% 现金，净值被系统性压低。

        正确语义是「把可用现金平均分给还没买的那些」，并用
        ``cash / (1 + 费率)`` 反解预留佣金，避免最后一笔差几分钱买不进。
    """
    from quant1.config import DEFAULT_BUY_COMM, DEFAULT_INITIAL_CASH, DEFAULT_SELL_COMM, MIN_COMMISSION, commission
    from quant1.factors.groups import LOT_SIZE

    buy_comm = DEFAULT_BUY_COMM if buy_comm is None else buy_comm
    sell_comm = DEFAULT_SELL_COMM if sell_comm is None else sell_comm
    min_commission = MIN_COMMISSION if min_commission is None else min_commission
    if cash is None:
        cash = DEFAULT_INITIAL_CASH

    open_col, close_col = ("hfq_open", "hfq_close") if adjusted else ("open", "close")
    if adjusted:
        missing = [c for c in (open_col, close_col) if c not in data.columns]
        if missing:
            raise ValueError(f"adjusted=True 需要复权列，缺少：{missing}")

    df = data.copy()
    df["date"] = pd.to_datetime(df["date"])
    df.attrs["price_fields"] = list(dict.fromkeys([open_col, close_col]))
    dates = sorted(df["date"].unique())
    n_dates = len(dates)
    codes = sorted(df["code"].unique())
    if n_dates == 0 or not codes:
        raise ValueError("行情表为空")

    mats = _price_matrix(df, codes)
    open_px = mats[open_col]
    close_px = np.where(np.isfinite(mats[close_col]), mats[close_col], np.nan)
    close_px = _ffill_columns(close_px)

    # 涨跌停掩码复用 groups 的实现，避免第二份真相源。
    # **必须用原始价判定**（复权价量纲不同，会把全表判成涨停）。
    raw_open = mats["open"]
    raw_high = mats["high"]
    raw_low = mats["low"]
    raw_close = mats["close"]
    buy_locked, sell_locked = build_limit_masks(raw_open, raw_high, raw_low, raw_close, codes)

    score_wide = df.pivot(index="date", columns="code", values=score_col).sort_index()
    score_wide = score_wide.reindex(index=dates, columns=codes)
    scores = score_wide.to_numpy(dtype=np.float64)

    is_week_last = week_last_mask(dates)
    rebal = rebalance_mask(dates, cadence)

    held: dict[int, float] = {}
    cash_now = float(cash)
    nav = np.zeros(n_dates, dtype=np.float64)
    n_rebalances = 0
    n_trades = 0
    blocked = 0
    traded_value = 0.0

    def _fee(amount: float, rate: float) -> float:
        """单笔费用（含最低佣金）—— 统一走 :func:`quant1.config.commission`。"""
        return commission(amount, rate, min_commission)

    def _sell(ci: int, t: int) -> bool:
        """在 ``t`` 日开盘卖出 ``ci``，成功返回 ``True``。"""
        nonlocal cash_now, n_trades, traded_value, blocked
        px = open_px[t, ci]
        if not np.isfinite(px) or sell_locked[t, ci]:
            blocked += 1
            return False
        amount = held[ci] * px
        cash_now += amount - _fee(amount, sell_comm)
        traded_value += amount
        n_trades += 1
        del held[ci]
        return True

    for t in range(n_dates):
        # --- 1) 周五强制清仓（在 t 日开盘） ---
        if flat_friday and t > 0 and is_week_last[t - 1]:
            for ci in list(held):
                _sell(ci, t)

        # --- 2) 调仓（信号日 t-1 打分，t 日开盘成交） ---
        if t > 0 and rebal[t - 1]:
            n_rebalances += 1
            row = scores[t - 1]
            tradable = np.isfinite(row) & np.isfinite(open_px[t]) & ~buy_locked[t]
            if tradable.any():
                cand = np.flatnonzero(tradable)
                top = cand[np.argsort(-row[cand], kind="mergesort")[:n_hold]]
                target = {int(c) for c in top}
            else:
                target = set()

            for ci in list(held):
                if ci not in target:
                    _sell(ci, t)

            # 动态预算：把可用现金平均分给「还没买的」。
            todo = [ci for ci in target if ci not in held and np.isfinite(open_px[t, ci])]
            for k, ci in enumerate(todo):
                px = open_px[t, ci]
                if not np.isfinite(px) or px <= 0:
                    continue
                remaining = len(todo) - k
                budget = cash_now / (1.0 + buy_comm) / remaining
                shares = int(budget / px / LOT_SIZE) * LOT_SIZE
                if shares <= 0:
                    continue
                cost = shares * px
                fee = _fee(cost, buy_comm)
                if cost + fee > cash_now:
                    continue
                cash_now -= cost + fee
                held[ci] = held.get(ci, 0.0) + shares
                traded_value += cost
                n_trades += 1

        # --- 3) 收盘估值 ---
        pos = 0.0
        for ci, sh in held.items():
            px = close_px[t, ci]
            pos += sh * (px if np.isfinite(px) else 0.0)
        nav[t] = cash_now + pos

    nav_series = pd.Series(nav / nav[0], index=pd.DatetimeIndex(dates))
    return summarize(
        key="",
        label="",
        nav=nav_series,
        n_rebalances=n_rebalances,
        n_trades=n_trades,
        traded_value=traded_value,
        avg_nav=float(np.mean(nav)),
        blocked=blocked,
    )


def _ffill_columns(values: np.ndarray) -> np.ndarray:
    """沿时间轴（第 0 轴）前向填充 ``(交易日, 股票)`` 矩阵。

    Args:
        values: float64 矩阵。

    Returns:
        np.ndarray: 填充后的新矩阵。

    Note:
        退市 / 停牌当天不估值会让持仓「凭空消失」，所以估值用的收盘价必须
        前向填充（与 ``zoo.equal_weight_benchmark`` 同一理由）。
    """
    out = values.copy()
    n_rows, n_cols = out.shape
    for j in range(n_cols):
        col = out[:, j]
        last = np.nan
        for i in range(n_rows):
            v = col[i]
            if np.isfinite(v):
                last = v
            elif np.isfinite(last):
                col[i] = last
    return out


# --------------------------------------------------------------------------
# 指标
# --------------------------------------------------------------------------


def summarize(
    key: str,
    label: str,
    nav: pd.Series,
    n_rebalances: int,
    n_trades: int,
    traded_value: float,
    avg_nav: float,
    blocked: int,
) -> SchemeResult:
    """把净值序列折算成各项指标。

    Args:
        key: 方案键名。
        label: 显示名。
        nav: 归一化净值。
        n_rebalances: 调仓次数。
        n_trades: 成交笔数。
        traded_value: 累计成交额（单边）。
        avg_nav: 平均净值（换手率的分母）。
        blocked: 被涨跌停挡掉的委托数。

    Returns:
        SchemeResult: 填好指标的结果。

    Note:
        **夏普按年化收益 / 年化波动算，不是「日均收益 / 日波动 × sqrt(244)」。**
        两者在波动有自相关时不等价。旧项目这里用前者，保持口径一致。

        换手率的分母用**平均净值**而不是初始资金 —— 净值翻倍后，同样金额的
        成交对「换手」的贡献减半，用初始资金会系统性高估后期的换手。
    """
    rets = nav.pct_change().dropna()
    years = max((nav.index[-1] - nav.index[0]).days / DAYS_PER_YEAR, 1e-9)
    total = float(nav.iloc[-1] / nav.iloc[0] - 1.0)
    annual = float((1.0 + total) ** (1.0 / years) - 1.0)
    vol = float(rets.std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR)) if len(rets) > 1 else 0.0
    # 分母退化时返回 0（不是 NaN）—— 与旧实现一致: 没有波动就没有夏普，
    # 记 0 而不是让 NaN 传染到下游的排序与表格。
    sharpe = float(annual / vol) if vol > 0 else 0.0
    peak = np.maximum.accumulate(nav.to_numpy())
    dd = (nav.to_numpy() / peak - 1.0).min()
    max_dd = float(dd) if np.isfinite(dd) else 0.0
    turnover = float(traded_value / avg_nav / years) if avg_nav > 0 and years > 0 else 0.0
    return SchemeResult(
        key=key,
        label=label,
        nav=nav,
        n_rebalances=n_rebalances,
        n_trades=n_trades,
        turnover=turnover,
        blocked=blocked,
        annual=annual,
        vol=vol,
        sharpe=sharpe,
        max_dd=max_dd,
        total=total,
        calmar=float(annual / abs(max_dd)) if max_dd < 0 else 0.0,
    )


# --------------------------------------------------------------------------
# 选股方向
# --------------------------------------------------------------------------


def make_side(data: pd.DataFrame, side: str, score_col: str = "composite_score") -> pd.DataFrame:
    """按 ``side`` 构造该方向可用的打分列 ``side_score``。

    Args:
        data: 含 ``score_col`` 的长表。
        side: ``top`` / ``mid`` / ``bottom``。
        score_col: 原始打分行名。

    Returns:
        pd.DataFrame: 追加 ``side_score`` 的副本。``mid`` 会把两端
        :data:`MID_EXCLUDE_TAIL` 置为 NaN（即不可买），其余方向只做符号翻转
        或原样保留。

    Raises:
        ValueError: ``side`` 非法。

    Note:
        ``mid`` 用**逐日截面百分位**而不是全局分位 —— 全局分位会让某一天的
        分数整体偏高时全被选入，等于没有「排除两端」。

        阈值写 ``(0.2, 0.8)`` 表示「保留中间 60%」。写成 ``(0.4, 0.6)`` 是
        「只保留中间 20%」—— 两者差 3 倍，而名称（「排除两端 20%」）会让
        人以为是前者。
    """
    out = data.copy()
    if side == "top":
        out["side_score"] = out[score_col]
    elif side == "bottom":
        out["side_score"] = -out[score_col]
    elif side == "mid":
        pct = out.groupby("date")[score_col].rank(pct=True)
        out["side_score"] = out[score_col].where((pct > MID_EXCLUDE_TAIL) & (pct < 1.0 - MID_EXCLUDE_TAIL))
    else:
        raise ValueError(f"side 必须是 top/mid/bottom，收到 {side!r}")
    return out


def add_composite_score(data: pd.DataFrame, keys: Sequence[str], ic_table: pd.DataFrame) -> pd.DataFrame:
    """按 IC 符号定向 + 逐日截面排名，合成等权多因子打分。

    Args:
        data: 含因子列的长表。
        keys: 参与合成的因子列名。
        ic_table: :func:`quant1.factors.dashboard.factor_ic_table` 的输出。

    Returns:
        pd.DataFrame: 追加 ``composite_score`` 列（值越大越优先买入）的副本。

    Note:
        用**截面百分位排名**而不是原始值：各因子量纲差异极大（``PE`` 是倍数，
        ``ROE`` 是百分比），直接相加会被量纲最大的因子主导。

        **缺失因子的 IC 符号必须按 0 处理（即 ``+1``）而不是 ``NaN``。** 若
        ``sign`` 得到 ``NaN``，``sign * ranked`` 整列变 NaN，那个因子就静默
        退出了合成 —— 打分的因子数变少而没有任何提示。

        **不能当 keys 为空时返回未赋列的副本** —— 下游 ``simulate`` 直接取
        ``composite_score`` 会 KeyError。这里显式给 0。
    """
    out = data.copy()
    ic_sign = {str(r["factor"]): float(r["IC"]) for _, r in ic_table.iterrows()} if not ic_table.empty else {}
    parts: list[pd.Series] = []
    for k in keys:
        if k not in out.columns:
            continue
        sign = -1.0 if ic_sign.get(k, 0.0) < 0 else 1.0
        parts.append(sign * out.groupby("date")[k].rank(pct=True))
    if not parts:
        out["composite_score"] = 0.0
        return out
    out["composite_score"] = pd.concat(parts, axis=1).mean(axis=1, skipna=True)
    return out


# --------------------------------------------------------------------------
# 基准
# --------------------------------------------------------------------------


def equal_weight_benchmark(data: pd.DataFrame, adjusted: bool = True) -> pd.Series:
    """等权买入持有基准（每只股票从自己的首个有效日起建仓，之后不动）。

    Args:
        data: 行情长表。
        adjusted: 是否用复权价（默认 ``True``）。

    Returns:
        pd.Series: 归一化净值。

    Note:
        **必须买入持有而不是每日再平衡** —— 后者会引入免费的波动率收割，
        让基准虚高。

        **每只股票从自己的首个有效日起计**，不能等所有股票都有数据才建仓：
        否则中途上市的股票会被当成「持有现金」，把基准压低。

        用 ``hfq_close`` 时要先按 :data:`PRICE_ROUND_NDIGITS` 还原真实报价，
        否则 ``1.0 / p0`` 的份额数带 float32 尾巴。
    """
    col = "hfq_close" if adjusted and "hfq_close" in data.columns else "close"
    wide = data.pivot(index="date", columns="code", values=col).sort_index()
    wide = wide.ffill()
    values = wide.to_numpy(dtype=np.float64)
    if np.isfinite(values).any():
        wide = pd.DataFrame(np.round(values, PRICE_ROUND_NDIGITS), index=wide.index, columns=wide.columns)
    first = wide.notna().idxmax()
    shares = pd.DataFrame(0.0, index=wide.index, columns=wide.columns)
    for c in wide.columns:
        d0 = first[c]
        if pd.isna(d0):
            continue
        p0 = wide.loc[d0, c]
        if not np.isfinite(p0) or p0 <= 0:
            continue
        shares.loc[d0:, c] = 1.0 / p0
    val = (shares * wide.fillna(0.0)).sum(axis=1)
    val = val[val > 0]
    return val / val.iloc[0]


# --------------------------------------------------------------------------
# 报告
# --------------------------------------------------------------------------

#: 单方向报告的表头列宽。
_HEAD = f"{'方案':<26}{'年化':>9}{'波动':>9}{'夏普':>8}{'最大回撤':>10}{'累计':>10}{'换手/年':>9}{'调仓':>6}{'成交':>7}"
#: 多方向报告的表头（少了「被挡」列）。
_HEAD_MULTI = f"{'方案':<26}{'年化':>9}{'波动':>9}{'夏普':>8}{'最大回撤':>10}{'累计':>10}{'换手/年':>9}{'调仓':>6}{'成交':>7}"

_READ_NOTES = [
    "解读要点：",
    "  1. weekly_flat vs weekly_hold 的唯一差异是「周五是否强制清仓」——",
    "     两者之差就是「周末风险裸露 + 多出来的换手」的净代价。",
    "  2. 换手/年 是单边成交额 / 平均净值。乘上双边费率 ≈ 年化摩擦成本。",
    "  3. 夏普按无风险利率 0 计算，只用于横向比较，不能与公开基金对比。",
]


def _bench_row(bench: pd.Series | None, years: float) -> str | None:
    """把基准净值折成一行表格文本。

    Args:
        bench: 基准净值；``None`` 或不足 2 点时不输出。
        years: 区间年数。

    Returns:
        str | None: 表格行；不适用时 ``None``。
    """
    if bench is None or len(bench) < 2:
        return None
    b_total = float(bench.iloc[-1] / bench.iloc[0] - 1.0)
    b_annual = float((1.0 + b_total) ** (1.0 / years) - 1.0) if years > 0 else 0.0
    b_vol = float(bench.pct_change().dropna().std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR))
    b_peak = np.maximum.accumulate(bench.to_numpy())
    b_dd = float((bench.to_numpy() / b_peak - 1.0).min())
    return f"{'基准(等权买入持有)':<26}{b_annual:>8.2%}{b_vol:>9.2%}{0.0:>8.2f}{b_dd:>10.2%}{b_total:>10.2%}{0.0:>9.1f}{0:>6d}{0:>7d}"


def _cost_line() -> str:
    """成本说明行。"""
    from quant1.config import DEFAULT_BUY_COMM, DEFAULT_SELL_COMM, MIN_COMMISSION

    return f"区间: {{years:.2f}} 年   成本: 买 {DEFAULT_BUY_COMM:.4%} / 卖 {DEFAULT_SELL_COMM:.4%}" f" + 最低 {MIN_COMMISSION:.0f} 元佣金"


def _scheme_row(r: SchemeResult, with_blocked: bool = True) -> str:
    """把一个方案结果折成一行表格文本。"""
    text = (
        f"{r.label:<26}{r.annual:>8.2%}{r.vol:>9.2%}{r.sharpe:>8.2f}"
        f"{r.max_dd:>10.2%}{r.total:>10.2%}{r.turnover:>9.1f}"
        f"{r.n_rebalances:>6d}{r.n_trades:>7d}"
    )
    return text + (f"{r.blocked:>6d}" if with_blocked else "")


def build_report(results: Sequence[SchemeResult], bench: pd.Series | None = None, years: float = 0.0) -> str:
    """渲染单方向对照表。

    Args:
        results: 各方案结果。
        bench: 基准净值（如等权买入持有），可选。
        years: 区间年数，用于说明。

    Returns:
        str: 纯文本报告。**不含 emoji** —— Windows GBK 控制台会
        ``UnicodeEncodeError``。
    """
    lines = ["=" * 92, "周线多因子: 持有周期对照（共用同一撮合内核）", "=" * 92]
    if years > 0:
        lines.append(_cost_line().format(years=years))
        lines.append("注意: 不含冲击成本/滑点。高换手方案的真实成本会显著高于此表。")
    lines += ["", _HEAD, "-" * len(_HEAD)]
    lines += [_scheme_row(r) for r in results]
    row = _bench_row(bench, years)
    if row is not None:
        lines += ["-" * len(_HEAD), row]
    lines += ["", *_READ_NOTES]
    return "\n".join(lines)


def build_report_multi(blocks: Sequence[tuple[str, Sequence[SchemeResult]]], bench: pd.Series | None, years: float) -> str:
    """渲染「多个选股方向 × 多个调仓节奏」的总报告。

    Args:
        blocks: ``(方向名, 该方向下各方案结果)``。
        bench: 基准净值。
        years: 区间年数。

    Returns:
        str: 纯文本报告（**不含 emoji**）。
    """
    lines = ["=" * 96, "周线多因子: 持有周期对照（共用同一撮合内核）", "=" * 96]
    if years > 0:
        lines.append(_cost_line().format(years=years))
        lines.append("注意: 不含冲击成本/滑点。高换手方案的真实成本会显著高于此表。")
    lines.append("")
    for side_label, results in blocks:
        lines.append(f"--- {side_label} ---")
        lines += [_HEAD_MULTI, "-" * len(_HEAD_MULTI)]
        lines += [_scheme_row(r, with_blocked=False) for r in results]
        lines.append("")
    row = _bench_row(bench, years)
    if row is not None:
        lines += [_HEAD_MULTI, "-" * len(_HEAD_MULTI), row]
    lines += [
        "",
        *_READ_NOTES,
        "  4. 三个选股方向是**诊断**而不是调参: 若三个方向都跑不赢基准，",
        "     说明这套因子在这段样本里没有可用的一侧; 若只有某一侧能跑赢，",
        "     要警惕那只是 8 年样本里的偶然。",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------
# 编排
# --------------------------------------------------------------------------


def load_panel(start: str, end: str, max_codes: int, warmup_days: int = DEFAULT_WARMUP_DAYS) -> pd.DataFrame:
    """读取行情 + 构造因子。

    Args:
        start: 起始日期（含）。会往前多取 ``warmup_days`` 天用于滚动窗口。
        end: 结束日期（含）。
        max_codes: 股票数上限（0 表示不限）。
        warmup_days: 预热天数。

    Returns:
        pd.DataFrame: 含因子列的长表，已剔除预热段。
    """
    from quant1.factors import dashboard as fd

    warm_start = (pd.Timestamp(start) - pd.Timedelta(days=warmup_days)).strftime("%Y-%m-%d")
    specs = fd.default_factor_specs()
    raw = fd.load_cross_section(warm_start, end, specs, max_codes=max_codes)
    data = fd.build_factor_dataframe(raw, specs, inplace=True)
    data["date"] = pd.to_datetime(data["date"])
    return data[data["date"] >= pd.Timestamp(start)].reset_index(drop=True)


def run(
    start: str = DEFAULT_START,
    end: str = DEFAULT_END,
    max_codes: int = DEFAULT_MAX_CODES,
    n_hold: int = DEFAULT_N_HOLD,
    cash: float = DEFAULT_CASH,
    adjusted: bool = True,
) -> tuple[list[tuple[str, list[SchemeResult]]], pd.Series, float]:
    """跑完整实验（3 个方向 × 4 个方案 + 基准）。

    Args:
        start: 起始日期。
        end: 结束日期。
        max_codes: 股票数上限。
        n_hold: 每期持仓只数。
        cash: 初始资金。
        adjusted: 是否用复权价。

    Returns:
        tuple: ``(blocks, bench, years)``。

    Raises:
        ValueError: 区间内没有数据。
    """
    from quant1.factors import dashboard as fd

    data = load_panel(start, end, max_codes)
    if data.empty:
        raise ValueError(f"{start} ~ {end} 区间内没有数据")
    specs = fd.default_factor_specs()
    keys = [s.key for s in specs if s.key in data.columns]
    ic_table = fd.factor_ic_table(data, specs, freq=5)
    data = add_composite_score(data, keys, ic_table)
    bench = equal_weight_benchmark(data, adjusted=adjusted)
    years = (pd.Timestamp(end) - pd.Timestamp(start)).days / DAYS_PER_YEAR

    blocks: list[tuple[str, list[SchemeResult]]] = []
    for side, side_label in SIDES.items():
        sided = make_side(data, side)
        results: list[SchemeResult] = []
        for key, (label, cadence, flat) in SCHEMES.items():
            r = simulate(sided, "side_score", cadence, flat, n_hold=n_hold, cash=cash, adjusted=adjusted)
            r.key = key
            r.label = label
            results.append(r)
        blocks.append((side_label, results))
    return blocks, bench, years


def main(argv: Sequence[str] | None = None) -> int:
    """命令行入口。

    Args:
        argv: 参数列表，``None`` 表示取 ``sys.argv``。

    Returns:
        int: 进程退出码。
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    ap = argparse.ArgumentParser(description="周线多因子: 持有周期对照实验")
    ap.add_argument("--start", default=DEFAULT_START, help="起始日期")
    ap.add_argument("--end", default=DEFAULT_END, help="结束日期")
    ap.add_argument("--max-codes", type=int, default=DEFAULT_MAX_CODES, help="股票数上限(0=不限)")
    ap.add_argument("--n-hold", type=int, default=DEFAULT_N_HOLD, help="每期持仓只数")
    ap.add_argument("--cash", type=float, default=DEFAULT_CASH, help="初始资金")
    ap.add_argument("--out", default="", help="把报告写到文件(默认只打印)")
    args = ap.parse_args(list(argv) if argv is not None else None)

    try:
        blocks, bench, years = run(start=args.start, end=args.end, max_codes=args.max_codes, n_hold=args.n_hold, cash=args.cash)
    except ValueError as exc:
        print(f"[!!] {exc}", file=sys.stderr)
        return 1

    report = build_report_multi(blocks, bench, years)
    print(report)
    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(report + "\n", encoding="utf-8")
        print(f"\n报告已写入 {path}")
    return 0


__all__ = [
    "DAYS_PER_YEAR",
    "DEFAULT_CASH",
    "DEFAULT_END",
    "DEFAULT_MAX_CODES",
    "DEFAULT_N_HOLD",
    "DEFAULT_START",
    "DEFAULT_WARMUP_DAYS",
    "MID_EXCLUDE_TAIL",
    "RAW_PRICE_FIELDS",
    "SCHEMES",
    "SIDES",
    "TRADING_DAYS_PER_YEAR",
    "SchemeResult",
    "add_composite_score",
    "build_report",
    "build_report_multi",
    "equal_weight_benchmark",
    "load_panel",
    "main",
    "make_side",
    "rebalance_mask",
    "run",
    "simulate",
    "summarize",
    "week_last_mask",
]
