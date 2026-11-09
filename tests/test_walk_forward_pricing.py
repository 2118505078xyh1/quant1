"""``WalkForwardEngine`` 的价格口径与前视回归测试。

这三个 bug 共同的特点：**不报错、不抛异常，只是数字悄悄错了**。所以
测试必须锁定具体数值关系，而不是「能跑通」。

* 复权因子放大 —— 用不复权价成交、复权价估值，净值被历史复权因子整体
  乘大。实测 000001 上放大 **154 倍**（100 万 → 2280 万）。
* ``nav`` / ``daily_nav`` 不同源 —— 两者在调仓日必须逐点相等，否则
  「夏普用日频、年化用调仓点」就是在拿两个价格体系做比较。
* ``daily_nav`` 前视 —— 第一次调仓日之前的日子不能用「未来才买入的
  持仓」估值。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant1.core.data_view import DataView
from quant1.core.types import CostProfile, ExchangeRule, OrderSide
from quant1.engine.sizing import TopN
from quant1.engine.walk_forward import WalkForwardEngine

#: 初始资金。取整数便于断言倍数关系。
INITIAL_CASH = 1_000_000.0


def make_panel(
    n_codes: int = 12,
    n_dates: int = 500,
    factor: float = 1.0,
    factor_growth: float = 0.0,
    seed: int = 7,
) -> pd.DataFrame:
    """构造长表，可指定复权因子的水平与漂移。

    Args:
        n_codes: 标的数。
        n_dates: 交易日数。
        factor: 起始复权因子（``hfq_close = close × factor``）。
        factor_growth: 因子在整个区间内**线性增长**的比例。设为 ``0.2``
            表示末年因子比首年大 20% —— 等效于持续分红再投资。
        seed: 随机种子。

    Returns:
        pd.DataFrame: 含 ``open``/``close``/``hfq_*``/``volume`` 的长表。

    Note:
        ``factor`` 恒定且很大时，复权价是不复权价的 ``factor`` 倍。旧实现
        把复权价直接当持仓市值，净值就会被放大 ``factor`` 倍 ——
        这正是本文件第一条测试要抓的。
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n_dates)
    prices = np.linspace(5.0, 40.0, n_codes)
    drift = np.linspace(1.0, 1.0 + factor_growth, n_dates) if factor_growth else np.ones(n_dates)
    rows = []
    for i in range(n_codes):
        code = f"{i:06d}"
        px = prices[i] * np.cumprod(1 + rng.normal(0.0003, 0.015, n_dates))
        vol = rng.integers(2e5, 5e6, n_dates)
        f = factor * drift
        for d, p, v, fv in zip(dates, px, vol, f, strict=True):
            rows.append(
                {
                    "date": d,
                    "code": code,
                    "open": p * 0.995,
                    "close": p,
                    "high": p * 1.01,
                    "low": p * 0.99,
                    "hfq_open": p * 0.995 * fv,
                    "hfq_close": p * fv,
                    "hfq_high": p * 1.01 * fv,
                    "hfq_low": p * 0.99 * fv,
                    "volume": float(v),
                    "value": float(v * p),
                }
            )
    return pd.DataFrame(rows)


def score_func(view: DataView, date) -> pd.Series:
    """按「最后一个收盘价」打分 —— 与因子无关，保证选股稳定。"""
    return view.frame.groupby("code")["close"].last()


def run(view: DataView, adjusted: bool = True, freq: int = 6):
    """跑一次回测，成本取万分之几，避免手续费干扰倍数断言。"""
    eng = WalkForwardEngine(
        rule=ExchangeRule(limit_pct=None),
        cost=CostProfile("wan1", buy=0.0001, sell=0.0006, min_commission=0.0),
        score_func=score_func,
        sizer=TopN(n=4),
        n_hold=4,
        warmup=5,
        adjusted=adjusted,
    )
    return eng.run(view, "2020-02-01", "2021-12-31", freq_months=freq, initial_cash=INITIAL_CASH)


# ---------------------------------------------------------------------------
# bug #43：复权因子放大
# ---------------------------------------------------------------------------


def test_constant_hfq_factor_does_not_inflate_nav():
    """**复权因子 20 倍时，净值不能被放大 20 倍。**

    旧实现：股数按 ``open`` 成交（真实价），市值却按 ``hfq_close``
    计算（真实价 × 20）。100 万本金会变成 2000 万上下 —— 而且不报错。

    正确口径下，持有期收益只取决于价格的**相对变化**，恒定因子应当
    完全抵消。所以净值仍应在初始资金附近波动。
    """
    df = make_panel(factor=20.0)
    r = run(DataView(df), adjusted=True)

    # 15% 是随机游走的宽松上界；旧实现会放大到 20 倍级别（1.9e7）。
    assert r.nav.max() < INITIAL_CASH * 1.15, f"nav 被复权因子放大了：{r.nav.max():.0f}"
    assert r.daily_nav.max() < INITIAL_CASH * 1.15, f"daily_nav 被放大了：{r.daily_nav.max():.0f}"
    # 且必须真的在初始资金量级（不是缩到 0 之类）
    assert r.nav.max() > INITIAL_CASH * 0.5


def test_constant_factor_matches_unadjusted():
    """因子恒定时，复权与不复权口径必须给出**同一份成交与同一份 nav。**

    这是「折算正确」的强断言：如果折算多除了或漏乘了一次，两条曲线
    就会分开。因子没有随时间变化，就不存在分红，两种口径理应等价。
    """
    df = make_panel(factor=20.0)
    view = DataView(df)
    a = run(view, adjusted=True)
    b = run(view, adjusted=False)

    key = lambda r: [(t.date, t.code, t.side, t.shares) for t in r.trades]  # noqa: E731
    assert key(a) == key(b)
    assert float((a.nav - b.nav).abs().max()) < 1e-6
    assert float((a.daily_nav - b.daily_nav).abs().max()) < 1e-6


def test_growing_factor_raises_adjusted_return():
    """因子随时间增长时，复权口径**必须**高于不复权口径。

    复权因子增长等价于分红再投资：不复权价在除权日跳空下跌，那部分
    收益是真实拿到了（现金或新股），不该被算成亏损。
    """
    df = make_panel(factor=1.0, factor_growth=0.30)
    view = DataView(df)
    a = run(view, adjusted=True)
    b = run(view, adjusted=False)

    # 成交序列相同（价格相对位置没变），但持有期收益不同。
    assert (
        a.daily_nav.iloc[-1] > b.daily_nav.iloc[-1] * 1.02
    ), f"复权口径应包含分红收益，实测 {a.daily_nav.iloc[-1]:.0f} vs {b.daily_nav.iloc[-1]:.0f}"


# ---------------------------------------------------------------------------
# nav / daily_nav 同源
# ---------------------------------------------------------------------------


def test_nav_matches_daily_nav_on_rebalance_dates():
    """**调仓日的 ``nav`` 与 ``daily_nav`` 必须逐点相等。**

    两者都来自「现金 + 持仓市值」，只是采样频率不同。如果对不上，说明
    有一边用了别的价格口径 —— 而「年化用调仓点、夏普用日频」会把
    两个体系的差异混进同一个报告里。
    """
    df = make_panel(factor=3.0)
    r = run(DataView(df))

    common = r.nav.index.intersection(r.daily_nav.index)
    assert len(common) == len(r.nav), "每个调仓日都必须在日频序列里"
    diff = (r.nav.reindex(common) - r.daily_nav.reindex(common)).abs()
    assert float(diff.max()) < 1e-6, f"调仓日净值不一致：{diff.to_dict()}"


def test_daily_nav_before_first_rebalance_is_initial_cash():
    """**第一次调仓日之前，净值恒为初始资金。**

    旧实现让首个区间从数据首日开始，却已经持有「6 个月后才买入」的
    股票 —— 调仓前的每一天都在用未来持仓估值，是标准的前视。表现在
    数字上就是「还没建仓，净值已经在涨」。
    """
    df = make_panel()
    r = run(DataView(df))
    first = r.nav.index.min()

    before = r.daily_nav[r.daily_nav.index < first]
    assert len(before) > 0, "样本里应当存在首次调仓日之前的日子"
    assert np.allclose(before.to_numpy(), INITIAL_CASH), f"调仓前净值不是初始资金：min={before.min():.0f} max={before.max():.0f}"
    # 首个调仓日必须真的发生过交易（否则上面的断言可能被「从未建仓」蒙混过关）
    assert any(t.date == first for t in r.trades)


def test_daily_nav_covers_every_trading_day():
    """日频净值不能有缺口 —— 缺一天会让夏普的年化基数错位。"""
    df = make_panel()
    r = run(DataView(df))
    expected = pd.DatetimeIndex(sorted(df["date"].unique()))
    expected = expected[(expected >= r.daily_nav.index.min()) & (expected <= r.daily_nav.index.max())]
    assert len(r.daily_nav) == len(expected)
    assert r.daily_nav.index.is_unique


def test_partial_sell_keeps_remaining_shares():
    """**成交量上限造成部分成交时，剩余股数必须留在持仓里。**

    旧实现无论卖掉多少都 ``holdings.pop(code)`` —— 卖不掉的股份凭空
    消失，而且没有任何现金补偿。净值直接少一块，却不会报错，看起来
    只是「策略表现差」。

    这里把 ``volume_limit_pct`` 设得极小，制造**必然部分成交**，然后
    从成交记录按 FIFO 独立重放持仓，与引擎报的 ``equity`` 对比。
    丢股会让重放市值系统性地**高于**引擎值 —— 直接抓 bug，不靠
    「跌幅看起来不合理」这种间接信号。
    """
    df = make_panel(n_codes=8, n_dates=400)
    view = DataView(df)
    eng = WalkForwardEngine(
        rule=ExchangeRule(limit_pct=None, volume_limit_pct=0.0005),
        cost=CostProfile("wan1", buy=0.0, sell=0.0, min_commission=0.0),
        score_func=score_func,
        sizer=TopN(n=4),
        n_hold=4,
        warmup=5,
    )
    r = eng.run(view, "2020-02-01", "2021-01-31", freq_months=3, initial_cash=INITIAL_CASH)
    assert r.reject_stats.get("volume_limit", 0) > 0, "限流没有生效，测试前提不成立"

    px_close = df.pivot_table(index="date", columns="code", values="close")
    px_hfq = df.pivot_table(index="date", columns="code", values="hfq_close")

    #: ``{code: [(股数, 买入日因子), ...]}`` —— 按批次重放。
    lots: dict[str, list[tuple[int, float]]] = {}
    checked = 0
    for d in r.nav.index:
        for t in r.trades:
            if t.date != d:
                continue
            if t.side is OrderSide.BUY:
                factor = float(px_hfq.at[d, t.code]) / float(px_close.at[d, t.code])
                lots.setdefault(t.code, []).append((t.shares, factor))
                continue
            left = t.shares
            queue = lots.get(t.code, [])
            while left > 0 and queue:
                n, factor = queue[0]
                take = min(n, left)
                if take == n:
                    queue.pop(0)
                else:
                    queue[0] = (n - take, factor)
                left -= take
            assert left == 0, f"{d.date()} {t.code} 卖出了不存在的股数"

        replayed = sum(n * float(px_hfq.at[d, code]) / factor for code, queue in lots.items() for n, factor in queue)
        cash = float(r.rebalances.set_index("date").loc[d, "cash"])
        reported = float(r.rebalances.set_index("date").loc[d, "equity"])
        assert abs(cash + replayed - reported) < 1e-6 * max(1.0, reported), f"{d.date()} 引擎报 {reported:.2f}，从成交重放是 {cash + replayed:.2f}"
        checked += 1

    assert checked >= 3, "至少要覆盖几个调仓日"
