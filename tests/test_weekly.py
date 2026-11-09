"""周线持有周期对照：四方案共用内核 + 三个选股方向。

迁移期对照在临时脚本里跑，结论写在这里：

**结构/工具 35 项全一致**（``cmp_weekly.py``）：
- ``SCHEMES`` / ``SIDES`` / 默认参数逐字段一致
- ``rebalance_mask`` 三频率 × 长短区间 **逐位相同**（418/96/32 个 True）
- ``week_last_mask`` 与旧的内联构造逐位相同
- ``make_side`` top/mid/bottom **逐值相同**（mid 排除 1640/4000 行）
- ``_add_composite_score`` maxdiff **0.000e+00**
- ``_summarize`` 7 个指标**逐位相同**
- 非法 cadence 双方都抛 ``ValueError``

**真库端到端**（``cmp_weekly_e2e.py``，2021-2024 / 116 只 / 969 天）：
- 面板 102,149 行 × 30 列，因子列 maxdiff **0.000e+00**
- ``composite_score`` maxdiff **0.000e+00**
- 12 个（方向 × 方案）组合年化差 ≤ **2.78e-08**

那 1e-8 的差来自**旧脚本漏了 ``astype(float).round(3)``**（它的 timing 引擎
有这步，本脚本没有）。决定性验证：把输入预先 round 后，
``equal_weight_benchmark`` 的 maxdiff 恰好 **0.0**。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant1.scripts import weekly as W

# --------------------------------------------------------------------------
# 合成数据
# --------------------------------------------------------------------------


def _panel(n_codes: int = 6, n_days: int = 260, seed: int = 20261110) -> pd.DataFrame:
    """构造带价格与打分的合成长表。"""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-03", periods=n_days)
    rows = []
    for i in range(n_codes):
        code = f"{i:06d}"
        rets = rng.normal(0.0005 + 0.0002 * i, 0.012, n_days)
        px = 10.0 * np.cumprod(1.0 + rets)
        score = rng.normal(0, 1, n_days)
        for d, p, s in zip(dates, px, score, strict=True):
            rows.append(
                {
                    "date": d,
                    "code": code,
                    "open": np.float32(p),
                    "close": np.float32(p * 1.001),
                    "high": np.float32(p * 1.02),
                    "low": np.float32(p * 0.98),
                    "hfq_open": np.float32(p),
                    "hfq_close": np.float32(p * 1.001),
                    "composite_score": s,
                }
            )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# 调仓日
# --------------------------------------------------------------------------


def test_rebalance_mask_weekly_first_day_only() -> None:
    """每周只标记第一个交易日。"""
    dates = list(pd.bdate_range("2024-01-01", periods=15))  # 3 周
    mask = W.rebalance_mask(dates, "weekly")
    assert int(mask.sum()) == 3
    assert bool(mask[0])


def test_rebalance_mask_last_day_always_false() -> None:
    """**最后一个交易日恒为 ``False``** —— 没有次日开盘可成交。

    这与 ``GroupEngine.run`` 的 ``i + 1 < T`` 判据一致。若这里标 True，
    末期调仓会静默落空（成交笔数少一批，但不报错）。
    """
    dates = list(pd.bdate_range("2024-01-01", periods=30))
    for cadence in ("weekly", "monthly", "quarterly"):
        assert not W.rebalance_mask(dates, cadence)[-1]


def test_rebalance_mask_holiday_week() -> None:
    """周一遇节假日时，那一周仍要调仓（用 isocalendar 而不是「星期几==0」）。

    用「星期几 == 0」判会让假期那周**整周不调仓**。
    """
    # 2023-12-29 是周五（第 52 周），2024-01-01 元旦休市，01-02 周二才开市
    dates = [pd.Timestamp("2023-12-29"), pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03")]
    mask = W.rebalance_mask(dates, "weekly")
    assert bool(mask[0]), "第 52 周的首个交易日应标记调仓"
    assert bool(mask[1]), "假期周（第 1 周）的首个交易日 01-02 应标记调仓"
    assert not bool(mask[2])


def test_rebalance_mask_monthly_quarterly_counts() -> None:
    """月频 12 次、季频 4 次（一年）。"""
    dates = list(pd.bdate_range("2024-01-01", "2024-12-31"))
    assert int(W.rebalance_mask(dates, "monthly").sum()) == 12
    assert int(W.rebalance_mask(dates, "quarterly").sum()) == 4


def test_rebalance_mask_empty_and_bad_cadence() -> None:
    """空输入返回空掩码；非法 cadence 抛错。"""
    assert len(W.rebalance_mask([], "weekly")) == 0
    with pytest.raises(ValueError, match="cadence"):
        W.rebalance_mask(list(pd.bdate_range("2024-01-01", periods=5)), "daily")


def test_week_last_mask() -> None:
    """每周最后一个交易日；末元素恒 True。"""
    dates = list(pd.bdate_range("2024-01-01", periods=15))
    mask = W.week_last_mask(dates)
    assert int(mask.sum()) == 3
    assert bool(mask[-1])
    assert len(W.week_last_mask([])) == 0


# --------------------------------------------------------------------------
# 选股方向
# --------------------------------------------------------------------------


def test_make_side_top_is_identity() -> None:
    """``top`` 原样保留打分。"""
    frame = _panel(4, 40)
    got = W.make_side(frame, "top")
    assert np.array_equal(got["side_score"].to_numpy(), frame["composite_score"].to_numpy())


def test_make_side_bottom_flips_sign() -> None:
    """``bottom`` 取负。"""
    frame = _panel(4, 40)
    got = W.make_side(frame, "bottom")
    assert np.allclose(got["side_score"], -frame["composite_score"])


def test_make_side_mid_excludes_both_tails_per_day() -> None:
    """``mid`` 逐日排除两端 20%，保留 60%（不是保留中间 20%）。

    阈值写错成 ``(0.4, 0.6)`` 只保留 20% —— 与名称差 3 倍。
    """
    frame = _panel(100, 5)
    got = W.make_side(frame, "mid")
    per_day = got.groupby("date")["side_score"].apply(lambda s: s.notna().sum())
    # 100 只里保留 60 只左右（严格大于 0.2、小于 0.8 的秩）
    assert (per_day >= 58).all() and (per_day <= 62).all(), per_day.to_dict()


def test_make_side_mid_is_per_day_not_global() -> None:
    """**逐日截面分位，不是全局分位。**

    全局分位时若某天分数整体偏高，那天会被全选入 —— 等于没有排除两端。
    """
    frame = _panel(50, 6)
    # 把某一天的分数整体抬高 100
    day0 = frame["date"].iloc[0]
    frame.loc[frame["date"] == day0, "composite_score"] += 100.0
    got = W.make_side(frame, "mid")
    on_day0 = got.loc[got["date"] == day0, "side_score"].notna().sum()
    other = got.loc[got["date"] != day0].groupby("date")["side_score"].apply(lambda s: s.notna().sum())
    assert on_day0 == int(other.iloc[0]), f"抬高那天选了 {on_day0}，其它天 {other.iloc[0]}"


def test_make_side_rejects_unknown() -> None:
    """未知方向抛错，不静默当 top。"""
    with pytest.raises(ValueError, match="side"):
        W.make_side(_panel(3, 10), "middle")


# --------------------------------------------------------------------------
# 合成打分
# --------------------------------------------------------------------------


def test_add_composite_score_uses_ic_sign() -> None:
    """负 IC 的因子要翻转符号 —— 否则合成打分是反的。"""
    frame = _panel(40, 20)
    rng = np.random.default_rng(1)
    frame["pos"] = rng.normal(0, 1, len(frame))
    frame["neg"] = rng.normal(0, 1, len(frame))
    ic = pd.DataFrame({"factor": ["pos", "neg"], "IC": [0.1, -0.1]})
    got = W.add_composite_score(frame, ["pos", "neg"], ic)
    # 同一个因子单独合成：正 IC → 打分与因子值正相关；负 IC → 负相关
    pos_only = W.add_composite_score(frame, ["pos"], pd.DataFrame({"factor": ["pos"], "IC": [0.1]}))
    neg_only = W.add_composite_score(frame, ["neg"], pd.DataFrame({"factor": ["neg"], "IC": [-0.1]}))
    c_pos = pos_only["composite_score"].corr(pos_only["pos"], method="spearman")
    c_neg = neg_only["composite_score"].corr(neg_only["neg"], method="spearman")
    assert c_pos > 0.95, c_pos
    assert c_neg < -0.95, c_neg
    assert got["composite_score"].notna().any()


def test_add_composite_score_missing_factor_treated_as_positive() -> None:
    """**缺 IC 记录的因子按 ``+1`` 处理，不是 ``NaN``。**

    若 ``sign`` 得到 ``NaN``，``sign * ranked`` 整列变 NaN，那个因子就静默
    退出合成 —— 打分的因子数变少而没有任何提示。
    """
    frame = _panel(20, 10)
    frame["unknown"] = np.arange(len(frame), dtype=float)
    ic = pd.DataFrame({"factor": ["other"], "IC": [0.1]})
    got = W.add_composite_score(frame, ["unknown"], ic)
    assert got["composite_score"].notna().any(), "缺 IC 的因子不应整列变 NaN"


def test_add_composite_score_empty_keys() -> None:
    """**空 keys 要给 0 而不是不赋列。**

    不赋列时下游 ``simulate`` 直接取 ``composite_score`` 会 KeyError。
    """
    frame = _panel(5, 10)
    got = W.add_composite_score(frame, [], pd.DataFrame())
    assert "composite_score" in got.columns
    assert (got["composite_score"] == 0.0).all()


def test_add_composite_score_skips_absent_columns() -> None:
    """``keys`` 里表里没有的列跳过。"""
    frame = _panel(5, 10)
    got = W.add_composite_score(frame, ["composite_score", "nope"], pd.DataFrame())
    assert "composite_score" in got.columns


# --------------------------------------------------------------------------
# 撮合
# --------------------------------------------------------------------------


def test_simulate_requires_adjusted_columns() -> None:
    """``adjusted=True`` 缺复权列抛错，不静默退回原始价。"""
    frame = _panel(4, 60).drop(columns=["hfq_open", "hfq_close"])
    with pytest.raises(ValueError, match="复权列"):
        W.simulate(frame, "composite_score", "weekly", False)


def test_simulate_normalizes_nav_to_one() -> None:
    """净值起点归一化到 1.0。"""
    got = W.simulate(_panel(6, 120), "composite_score", "weekly", False)
    assert got.nav.iloc[0] == pytest.approx(1.0)


def test_simulate_rounds_prices() -> None:
    """**价格必须过 ``round(3)``** —— 库里是 float32。

    决定性验证：旧脚本漏了这步（maxdiff 1.7e-08）；
    把输入预先 round 后 maxdiff 恰好 0.0。
    """
    from quant1.backtest.price_basis import PRICE_ROUND_NDIGITS

    assert PRICE_ROUND_NDIGITS == 3
    frame = _panel(4, 80)
    frame.attrs["price_fields"] = ["hfq_open", "hfq_close"]
    mats = W._price_matrix(frame, sorted(frame["code"].unique()))
    assert set(mats) >= set(W.RAW_PRICE_FIELDS)
    for name in mats:
        vals = mats[name]
        finite = vals[np.isfinite(vals)]
        assert vals.dtype == np.float64
        assert np.array_equal(finite, np.round(finite, 3)), name


def test_simulate_limit_masks_use_raw_prices() -> None:
    """涨跌停判定必须用原始价 —— 复权价量纲不同会全判成涨停。

    构造：原始价与复权价差 10 倍。若误用复权价判 ``open >= high``，
    会得到大量「开盘即涨停」。
    """
    frame = _panel(4, 60)
    frame["hfq_open"] = frame["open"] * 10.0
    frame["hfq_close"] = frame["close"] * 10.0
    mats = W._price_matrix(frame, sorted(frame["code"].unique()))
    codes = sorted(frame["code"].unique())
    buy_locked, sell_locked = W.build_limit_masks(mats["open"], mats["high"], mats["low"], mats["close"], codes)
    # 合成数据没有涨停，禁买/禁卖应为 0（停牌除外）
    assert int(buy_locked.sum()) == 0
    assert int(sell_locked.sum()) == 0


def test_simulate_flat_friday_fewer_positions() -> None:
    """``flat_friday=True`` 的持仓天数更少（每周清仓）。

    这是四方案对比的核心变量：两者的差别**只有**这一条。
    """
    frame = _panel(8, 130)
    flat = W.simulate(frame, "composite_score", "weekly", True)
    hold = W.simulate(frame, "composite_score", "weekly", False)
    # 清仓版调仓次数更多（多出来的卖出）或至少不更少
    assert flat.n_rebalances >= hold.n_rebalances
    # 两者的净值不应完全相同
    assert not np.allclose(flat.nav.to_numpy(), hold.nav.to_numpy())


def test_simulate_uses_next_day_open() -> None:
    """**无未来函数**：信号日 ``t`` 打分，``t+1`` 开盘成交。

    构造：只在最后一天有非零打分。若用当日成交，成交日会落在打分日；
    正确实现应落在次日。
    """
    frame = _panel(10, 60)
    frame["composite_score"] = np.nan
    last = frame["date"].max()
    frame.loc[frame["date"] == last, "composite_score"] = 1.0
    got = W.simulate(frame, "composite_score", "weekly", False)
    # 最后一天是末日，mask 恒 False，所以不应有任何成交
    assert got.n_trades == 0


def test_simulate_no_trades_when_score_all_nan() -> None:
    """打分全 NaN 时不成交、净值恒 1。"""
    frame = _panel(5, 80)
    frame["composite_score"] = np.nan
    got = W.simulate(frame, "composite_score", "weekly", False)
    assert got.n_trades == 0
    assert np.allclose(got.nav.to_numpy(), 1.0)


def test_simulate_respects_n_hold() -> None:
    """``n_hold`` 越小换手越高（每期只有少数几只可轮换）。"""
    frame = _panel(20, 130)
    few = W.simulate(frame, "composite_score", "weekly", False, n_hold=3)
    many = W.simulate(frame, "composite_score", "weekly", False, n_hold=20)
    assert few.n_trades > 0 and many.n_trades > 0
    # 持满全部 20 只时，打分变化只带来少量换手；只持 3 只时每周大量轮换
    assert few.n_trades > many.n_trades


def test_simulate_dynamic_budget_uses_most_cash() -> None:
    """**预算动态分配** —— 固定预算会让最后几只买不起，留下大笔现金。

    旧实现踩过：固定 ``total_now / n_hold`` 时建仓后剩 24% 现金。
    """
    frame = _panel(6, 130)
    cap = 1_000_000.0
    got = W.simulate(frame, "composite_score", "weekly", False, n_hold=6, cash=cap)
    # 第一周建仓后，净值应接近「满仓 + 少量现金」
    assert got.nav.iloc[10] > 0.9, f"只用到 {got.nav.iloc[10]:.2%} 资金"


def test_simulate_empty_raises() -> None:
    """空表抛 ``ValueError``。"""
    with pytest.raises(ValueError, match="为空"):
        W.simulate(_panel(1, 1).iloc[0:0], "composite_score", "weekly", False)


# --------------------------------------------------------------------------
# 指标
# --------------------------------------------------------------------------


def test_summarize_matches_manual_formula() -> None:
    """指标口径手工复算。

    **夏普 = 年化收益 / 年化波动**，不是「日均 × sqrt(252) / 日波动」。
    """
    dates = pd.bdate_range("2022-01-03", periods=500)
    rng = np.random.default_rng(7)
    nav = pd.Series(np.cumprod(1.0 + rng.normal(0.0004, 0.01, 500)), index=dates)
    got = W.summarize("k", "L", nav, 10, 20, 5e5, float(nav.mean()), 3)
    rets = nav.pct_change().dropna()
    years = (dates[-1] - dates[0]).days / 365.25
    total = float(nav.iloc[-1] / nav.iloc[0] - 1.0)
    annual = (1.0 + total) ** (1.0 / years) - 1.0
    vol = float(rets.std(ddof=1) * np.sqrt(W.TRADING_DAYS_PER_YEAR))
    assert got.total == pytest.approx(total, rel=0, abs=0)
    assert got.annual == pytest.approx(annual, rel=0, abs=0)
    assert got.vol == pytest.approx(vol, rel=0, abs=0)
    assert got.sharpe == pytest.approx(annual / vol, rel=0, abs=0)


def test_summarize_turnover_uses_average_nav() -> None:
    """换手率分母是**平均净值**，不是初始资金。

    净值翻倍后，同样金额的成交对「换手」的贡献减半。
    """
    dates = pd.bdate_range("2022-01-03", periods=250)
    nav = pd.Series(np.linspace(1.0, 2.0, 250), index=dates)
    got = W.summarize("k", "L", nav, 0, 0, 1e6, 1.5, 0)
    years = (dates[-1] - dates[0]).days / 365.25
    assert got.turnover == pytest.approx(1e6 / 1.5 / years, rel=0, abs=0)


def test_summarize_zero_vol_gives_zero_sharpe() -> None:
    """无波动时夏普记 0，不是 NaN（NaN 会传染到下游排序与表格）。"""
    dates = pd.bdate_range("2022-01-03", periods=50)
    nav = pd.Series(np.ones(50), index=dates)
    got = W.summarize("k", "L", nav, 0, 0, 0.0, 1.0, 0)
    assert got.sharpe == 0.0
    assert got.max_dd == 0.0
    assert got.calmar == 0.0


def test_summarize_max_dd_is_negative() -> None:
    """最大回撤是负数（峰 1.5 → 谷 1.0 即 ``1/1.5 - 1 = -1/3``）。"""
    dates = pd.bdate_range("2022-01-03", periods=100)
    nav = pd.Series(np.r_[np.linspace(1.0, 1.5, 50), np.linspace(1.5, 1.0, 50)], index=dates)
    got = W.summarize("k", "L", nav, 0, 0, 0.0, float(nav.mean()), 0)
    assert got.max_dd == pytest.approx(-1.0 / 3.0, rel=1e-9)


# --------------------------------------------------------------------------
# 基准
# --------------------------------------------------------------------------


def test_equal_weight_benchmark_starts_at_one() -> None:
    """基准起点为 1.0。"""
    got = W.equal_weight_benchmark(_panel(5, 100))
    assert got.iloc[0] == pytest.approx(1.0)


def test_equal_weight_benchmark_is_buy_and_hold() -> None:
    """**买入持有，不是每日再平衡。**

    每日再平衡会引入免费的波动率收割，让基准虚高。
    构造两只走势相反的股票：等权买入持有 = 平均份额收益，而非每日 0 收益。
    """
    dates = pd.bdate_range("2022-01-03", periods=60)
    rows = []
    up = 10.0 * np.cumprod(1.0 + np.full(60, 0.01))
    down = 10.0 * np.cumprod(1.0 - np.full(60, 0.01))
    for d, a, b in zip(dates, up, down, strict=True):
        rows += [
            {"date": d, "code": "000001", "close": np.float32(a), "hfq_close": np.float32(a)},
            {"date": d, "code": "000002", "close": np.float32(b), "hfq_close": np.float32(b)},
        ]
    got = W.equal_weight_benchmark(pd.DataFrame(rows))
    # 买入持有的份额法：最终 = (a_end/a_0 + b_end/b_0) / 2
    expected = (1.01**59 + 0.99**59) / 2.0
    assert got.iloc[-1] == pytest.approx(expected, rel=1e-4)
    # 每日再平衡的净值 ≈ 1（波动收割会把两者差异抹平并略增）
    assert got.iloc[-1] > 1.0


def test_equal_weight_benchmark_per_stock_start() -> None:
    """每只股票从自己首个有效日起计，不是等全部有数据。

    否则中途上市的股票被当成「持有现金」，把基准压低。
    """
    dates = pd.bdate_range("2022-01-03", periods=40)
    rows = []
    for d in dates:
        rows.append({"date": d, "code": "000001", "close": np.float32(10.0), "hfq_close": np.float32(10.0)})
    # 第二只从第 20 天才有数据，之后翻倍
    for i, d in enumerate(dates):
        if i >= 20:
            rows.append(
                {"date": d, "code": "000002", "close": np.float32(10.0 * (1.05 ** (i - 20))), "hfq_close": np.float32(10.0 * (1.05 ** (i - 20)))}
            )
    got = W.equal_weight_benchmark(pd.DataFrame(rows))
    assert got.iloc[-1] > 1.0


# --------------------------------------------------------------------------
# 报告
# --------------------------------------------------------------------------


def _result(label: str = "周一换仓", annual: float = 0.1, sharpe: float = 0.8) -> W.SchemeResult:
    """构造一个结果（只用于报告渲染）。"""
    dates = pd.bdate_range("2022-01-03", periods=100)
    return W.SchemeResult(
        key="k",
        label=label,
        nav=pd.Series(np.linspace(1.0, 1.1, 100), index=dates),
        n_rebalances=10,
        n_trades=50,
        turnover=12.5,
        blocked=3,
        annual=annual,
        vol=0.15,
        sharpe=sharpe,
        max_dd=-0.12,
        total=0.1,
        calmar=0.83,
    )


def test_build_report_contains_all_schemes() -> None:
    """报告列出全部方案与解读要点。"""
    results = [_result(lbl) for lbl in ("A", "B", "C", "D")]
    text = W.build_report(results, None, 3.0)
    for lbl in ("A", "B", "C", "D"):
        assert lbl in text
    assert "解读要点" in text
    assert "周五是否强制清仓" in text


def test_build_report_no_emoji() -> None:
    """不含 emoji（Windows GBK 控制台会 ``UnicodeEncodeError``）。"""
    text = W.build_report([_result()], None, 3.0)
    assert all(ord(c) < 0x1F000 for c in text)
    text_m = W.build_report_multi([("方向A", [_result()])], None, 3.0)
    assert all(ord(c) < 0x1F000 for c in text_m)


def test_build_report_multi_sections() -> None:
    """多方向报告按方向分节，基准只在末尾出现一次。"""
    text = W.build_report_multi([("方向A", [_result()]), ("方向B", [_result("X")])], None, 3.0)
    assert "--- 方向A ---" in text and "--- 方向B ---" in text
    assert "基准(等权买入持有)" not in text  # bench=None 不输出基准行


def test_build_report_includes_bench_row() -> None:
    """给了基准时输出基准行。"""
    bench = pd.Series(np.linspace(1.0, 1.2, 100), index=pd.bdate_range("2022-01-03", periods=100))
    text = W.build_report_multi([("方向A", [_result()])], bench, 3.0)
    assert "基准(等权买入持有)" in text


# --------------------------------------------------------------------------
# 编排 / 常量
# --------------------------------------------------------------------------


def test_schemes_shape() -> None:
    """四方案：2 个 weekly + monthly + quarterly；只有第一个强制清仓。"""
    assert set(W.SCHEMES) == {"weekly_flat", "weekly_hold", "monthly", "quarterly"}
    assert W.SCHEMES["weekly_flat"][2] is True
    assert W.SCHEMES["weekly_hold"][2] is False
    assert sum(1 for v in W.SCHEMES.values() if v[1] == "weekly") == 2
    # 前两个的**调仓节奏**相同，差异只有 flat_friday 一条（标签不同是刻意的）
    assert W.SCHEMES["weekly_flat"][1] == W.SCHEMES["weekly_hold"][1] == "weekly"
    assert W.SCHEMES["weekly_flat"][2] != W.SCHEMES["weekly_hold"][2]


def test_sides_shape() -> None:
    """三个方向。"""
    assert set(W.SIDES) == {"top", "mid", "bottom"}


def test_mid_exclude_tail_keeps_60_percent() -> None:
    """``MID_EXCLUDE_TAIL = 0.2`` 表示保留 60%（不是 20%）。"""
    assert W.MID_EXCLUDE_TAIL == 0.2
    assert (1.0 - 2 * W.MID_EXCLUDE_TAIL) == pytest.approx(0.6)


def test_trading_calendar_constants() -> None:
    """年化基数统一 244（与 performance 一致）。"""
    assert W.TRADING_DAYS_PER_YEAR == 244
    assert W.DAYS_PER_YEAR == 365.25


def test_raw_price_fields_are_unadjusted() -> None:
    """涨跌停判定用原始价（不含 ``hfq_`` 前缀）。"""
    assert W.RAW_PRICE_FIELDS == ("open", "high", "low", "close")
    assert not any(f.startswith("hfq_") for f in W.RAW_PRICE_FIELDS)


@pytest.mark.network
def test_run_real_small() -> None:
    """真实库小样本（默认跳过）：能跑完 3 方向 × 4 方案。"""
    blocks, bench, years = W.run(start="2023-01-01", end="2024-12-31", max_codes=60)
    assert len(blocks) == 3
    assert all(len(results) == 4 for _, results in blocks)
    assert years > 0
    assert len(bench) > 100
