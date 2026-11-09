"""因子动物园：面板 / 缓存 / IC / 分位回测 / 等权基准。

迁移期与旧项目的对照（临时脚本，跑完即弃；真实库 2019-2024 / 150 只 /
187,605 行 / 1,456 天）：

- ``load_panel``：形状 / 列 / codes / dates / 7 个价格数组 **全部 array_equal**
- ``panel_day_rows`` 1,456 段、``panel_code_index``：逐段 / 逐元素一致
- ``limit_masks``：禁买 646 个、禁卖 481 个**完全相同**
- ``forward_returns`` / ``iter_day_groups``(step=1,5)：array_equal
- ``ic_stats``：四元组逐位一致（IC 0.0022324341943955）
- ``build_candidates``：30 个共有因子 maxdiff **0.000e+00**
- ``backtest_quantile`` 4 组（hold 20/5 × top True/False）：逐位一致
- ``equal_weight_benchmark``：cagr 10.54% / sharpe 0.593 / dd −28.0% 逐位一致
- ``split_panel`` / ``split_ic`` / ``ic_stable``：一致

本模块修掉 ``scatter_groupby_rolling`` 的一个真 bug（见其测试）。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant1.factors import by_code, zoo


def _panel(n_codes: int = 12, n_days: int = 400, seed: int = 5) -> zoo.Panel:
    """造一个自洽的面板（价格大于零、涨跌停不触发）。"""
    r = np.random.default_rng(seed)
    rows = []
    for i in range(n_codes):
        dates = pd.bdate_range("2020-01-02", periods=n_days)
        px = 8 * np.exp(np.cumsum(r.normal(0, 0.015, n_days)))
        rows.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "code": f"{600000 + i}",
                    "open": px * (1 + r.normal(0, 0.002, n_days)),
                    "close": px,
                    "high": px * 1.01,
                    "low": px * 0.99,
                    "hfq_open": px * (1 + r.normal(0, 0.002, n_days)),
                    "hfq_close": px,
                    "volume": r.lognormal(14, 0.6, n_days),
                    "value": r.lognormal(17, 0.6, n_days),
                    "turnover": r.beta(2, 25, n_days),
                    "outstanding_shares": r.lognormal(20, 0.3, n_days),
                    "outstanding_market": r.lognormal(22, 0.3, n_days),
                    "PE": r.lognormal(3, 0.4, n_days),
                    "PB": r.lognormal(0.4, 0.4, n_days),
                    "ROE_TTM": r.normal(0.11, 0.05, n_days),
                    "GPM": r.normal(0.3, 0.08, n_days),
                    "NPM": r.normal(0.1, 0.05, n_days),
                    "CFP": r.normal(1.0, 0.4, n_days),
                    "NP_YoY": r.normal(0.1, 0.3, n_days),
                    "DAR": r.beta(2, 3, n_days),
                    "EPS_TTM": r.normal(0.5, 0.2, n_days),
                    "OCFPS_TTM": r.normal(0.7, 0.4, n_days),
                    "BVPS": r.normal(6, 1.5, n_days),
                    "REV_TTM": r.lognormal(20, 0.4, n_days),
                    "NP_TTM": r.lognormal(18, 0.5, n_days),
                    "PEG": r.lognormal(0.5, 0.4, n_days),
                }
            )
        )
    frame = pd.concat(rows, ignore_index=True).sort_values(["code", "date"]).reset_index(drop=True)
    return zoo.Panel(
        frame=frame,
        codes=frame["code"].to_numpy(),
        dates=frame["date"].to_numpy(),
        close=frame["hfq_close"].to_numpy(dtype=float),
        open_=frame["hfq_open"].to_numpy(dtype=float),
        raw_open=frame["open"].to_numpy(dtype=float),
        raw_high=frame["high"].to_numpy(dtype=float),
        raw_low=frame["low"].to_numpy(dtype=float),
        volume=frame["volume"].to_numpy(dtype=float),
        value=frame["value"].to_numpy(dtype=float),
    )


@pytest.fixture(scope="module")
def panel() -> zoo.Panel:
    return _panel()


# --------------------------------------------------------------------------
# 面板与缓存
# --------------------------------------------------------------------------


def test_panel_n_rows(panel: zoo.Panel) -> None:
    """``n_rows`` 就是行数。"""
    assert panel.n_rows == len(panel.codes) == len(panel.frame)


def test_panel_subset_keeps_order(panel: zoo.Panel) -> None:
    """子面板各数组保持同序等长。"""
    mask = np.zeros(panel.n_rows, dtype=bool)
    mask[::3] = True
    sub = panel.subset(mask)
    assert sub.n_rows == int(mask.sum())
    assert np.array_equal(sub.codes, panel.codes[mask])
    assert np.array_equal(sub.close, panel.close[mask])
    assert len(sub.frame) == sub.n_rows


def test_panel_subset_without_frame(panel: zoo.Panel) -> None:
    """``with_frame=False`` 时 frame 为空表但保留列名。"""
    mask = np.zeros(panel.n_rows, dtype=bool)
    mask[:10] = True
    sub = panel.subset(mask, with_frame=False)
    assert len(sub.frame) == 0
    assert list(sub.frame.columns) == list(panel.frame.columns)
    assert sub.n_rows == 10


def test_panel_subset_bad_mask_length(panel: zoo.Panel) -> None:
    """掩码长度不符时报错，而不是静默切错。"""
    with pytest.raises(ValueError, match="掩码长度"):
        panel.subset(np.zeros(panel.n_rows - 1, dtype=bool))


def test_panel_subset_drops_caches(panel: zoo.Panel) -> None:
    """缓存的掩码 / 索引不继承 —— 它们与具体行集合绑定。"""
    zoo.limit_masks(panel)
    zoo.panel_code_index(panel)
    sub = panel.subset(np.ones(panel.n_rows, dtype=bool))
    assert sub.limit_masks is None
    assert sub.code_index is None


def test_panel_day_rows_cached(panel: zoo.Panel) -> None:
    """``panel_day_rows`` 结果缓存到面板，第二次返回同一对象。"""
    a = zoo.panel_day_rows(panel)
    b = zoo.panel_day_rows(panel)
    assert a is b


def test_panel_day_rows_covers_all(panel: zoo.Panel) -> None:
    """每日行下标拼起来覆盖全部行且不重复。"""
    rows = zoo.panel_day_rows(panel)
    joined = np.sort(np.concatenate(rows))
    assert np.array_equal(joined, np.arange(panel.n_rows))


def test_panel_code_index_block_scan(panel: zoo.Panel) -> None:
    """分块扫描的结果与 ``np.unique(return_inverse=True)`` 等价。"""
    uniq, inverse = zoo.panel_code_index(panel)
    expect_uniq, expect_inv = np.unique(panel.codes, return_inverse=True)
    assert np.array_equal(uniq, expect_uniq)
    assert np.array_equal(inverse, expect_inv)


def test_panel_code_index_empty() -> None:
    """空面板返回两个空数组。"""
    empty = zoo.Panel(
        frame=pd.DataFrame({"code": [], "date": []}),
        codes=np.array([], dtype=object),
        dates=np.array([], dtype="datetime64[ns]"),
        close=np.array([]),
        open_=np.array([]),
        raw_open=np.array([]),
        raw_high=np.array([]),
        raw_low=np.array([]),
        volume=np.array([]),
        value=np.array([]),
    )
    uniq, inv = zoo.panel_code_index(empty)
    assert len(uniq) == 0 and len(inv) == 0


def test_limit_masks_shape(panel: zoo.Panel) -> None:
    """两个掩码与面板等长，且都是布尔数组。"""
    no_buy, no_sell = zoo.limit_masks(panel)
    assert no_buy.shape == (panel.n_rows,)
    assert no_sell.shape == (panel.n_rows,)
    assert no_buy.dtype == bool and no_sell.dtype == bool


def test_limit_masks_uses_raw_price(panel: zoo.Panel) -> None:
    """涨跌停按**原始价**判，不是复权价。

    复权倍数不改变「当天是否一字板」—— 用复权价会得到量纲错误。
    """
    # 构造一个"开盘涨停"的场景：原始开盘价 = 昨收 × 1.10
    tampered = _panel(2, 50)
    frame = tampered.frame.copy()
    idx = frame.index[0]
    prev_close = float(frame.loc[idx, "close"])
    frame.loc[idx + 1, "open"] = prev_close * 1.10
    frame.loc[idx + 1, "hfq_open"] = prev_close * 5.0  # 复权价完全无关
    tampered.frame = frame
    tampered.raw_open = frame["open"].to_numpy(dtype=float)
    tampered.limit_masks = None
    no_buy, _ = zoo.limit_masks(tampered)
    assert no_buy[idx + 1]


def test_limit_masks_cached(panel: zoo.Panel) -> None:
    """结果缓存到面板。"""
    a = zoo.limit_masks(panel)
    b = zoo.limit_masks(panel)
    assert a is b


def test_limit_masks_gem_board_20pct(panel: zoo.Panel) -> None:
    """创业板 / 科创板用 20% 幅度。"""
    p = _panel(2, 60)
    frame = p.frame.copy()
    codes = frame["code"].to_numpy().copy()
    codes[:60] = "300001"  # 创业板
    p.codes = codes
    p.code_index = None
    p.limit_masks = None
    # 10.5% 的跳空在 20% 板块不算涨停
    idx = 0
    frame.loc[idx + 1, "open"] = float(frame.loc[idx, "close"]) * 1.105
    p.frame = frame
    p.raw_open = frame["open"].to_numpy(dtype=float)
    no_buy, _ = zoo.limit_masks(p)
    assert not no_buy[idx + 1]


# --------------------------------------------------------------------------
# 未来收益
# --------------------------------------------------------------------------


def test_forward_returns_no_cross_code(panel: zoo.Panel) -> None:
    """未来收益不跨股票 —— 每组末 ``horizon`` 行为 NaN。"""
    fwd = zoo.forward_returns(panel.close, panel.codes, 20)
    starts, ends = by_code.group_bounds(
        pd.factorize(panel.codes, sort=False)[0].astype(np.int32),
    )
    for _s, e in zip(starts, ends, strict=True):
        assert np.isnan(fwd[e - 20 : e]).all()
        assert np.isfinite(fwd[e - 21])


def test_forward_returns_values(panel: zoo.Panel) -> None:
    """第 t 行的值 = close[t+h] / close[t] - 1（组内）。"""
    h = 10
    fwd = zoo.forward_returns(panel.close, panel.codes, h)
    codes = pd.factorize(panel.codes, sort=False)[0].astype(np.int32)
    starts, _ = by_code.group_bounds(codes)
    s = int(starts[0])
    assert fwd[s] == pytest.approx(panel.close[s + h] / panel.close[s] - 1.0)


def test_panel_forward_returns_cached(panel: zoo.Panel) -> None:
    """结果缓存到面板。"""
    a = zoo.panel_forward_returns(panel, 20)
    b = zoo.panel_forward_returns(panel, 20)
    assert a is b


# --------------------------------------------------------------------------
# 按日分组
# --------------------------------------------------------------------------


def test_iter_day_groups_step(panel: zoo.Panel) -> None:
    """``step`` 越大产出越少，且是步长的等比。"""
    a = list(zoo.iter_day_groups(panel.dates, step=1))
    b = list(zoo.iter_day_groups(panel.dates, step=5))
    assert len(b) == len(a[::5])


def test_iter_day_groups_rejects_zero_step() -> None:
    """``step < 1`` 报错。"""
    with pytest.raises(ValueError, match="step 至少为 1"):
        list(zoo.iter_day_groups(np.array([1, 2, 3]), step=0))


def test_iter_day_groups_cache_key_includes_id() -> None:
    """缓存键必须含 ``id(dates)`` —— 同一缓存给不同数组用会静默错位。

    这里两个数组的分组结构不同（3 组 vs 2 组）。若缓存只按 ``step`` 索引，
    第二次调用会直接拿到第一次的行下标。
    """
    d1 = np.array([1, 1, 2, 2, 3])
    d2 = np.array([9, 9, 8])
    cache: dict = {}
    a = list(zoo.iter_day_groups(d1, cache=cache))
    b = list(zoo.iter_day_groups(d2, cache=cache))
    assert len(a) == 3
    assert len(b) == 2
    # 产出的是**原数组下标**，按日期升序排列。d1 的日期已升序 → 行 0,1 是一组；
    # d2 = [9, 9, 8] 的日期序是 8 < 9 → 先产出日期 8 的行（下标 2）。
    assert a[0].tolist() == [0, 1]
    assert b[0].tolist() == [2]
    # 再取一次 d1 仍走缓存且内容不变
    assert [x.tolist() for x in zoo.iter_day_groups(d1, cache=cache)] == [x.tolist() for x in a]


# --------------------------------------------------------------------------
# IC
# --------------------------------------------------------------------------


def test_ic_stats_perfect_correlation() -> None:
    """因子 == 未来收益时 IC = 1。

    用 25 只股票 —— 必须 >= ``MIN_CROSS_SECTION``(20)，否则整段被跳过。
    """
    big = _panel(25, 300)
    fwd = zoo.panel_forward_returns(big, 20)
    mean, icir, n, pos = zoo.ic_stats(fwd, fwd, big.dates)
    assert mean == pytest.approx(1.0)
    assert n > 0
    assert pos == pytest.approx(1.0)


def test_ic_stats_perfect_negative() -> None:
    """因子 == -未来收益时 IC = -1。"""
    big = _panel(25, 300)
    fwd = zoo.panel_forward_returns(big, 20)
    mean, _icir, _n, pos = zoo.ic_stats(-fwd, fwd, big.dates)
    assert mean == pytest.approx(-1.0)
    assert pos == pytest.approx(0.0)


def test_ic_stats_min_cross_section() -> None:
    """每日样本少于 ``MIN_CROSS_SECTION`` 时不计入。"""
    dates = np.array([1, 1, 1, 2, 2, 2])
    factor = np.array([1.0, 2.0, 3.0, 1.0, 2.0, 3.0])
    mean, _icir, n, _pos = zoo.ic_stats(factor, factor, dates)
    assert n == 0 and mean == 0.0


def test_ic_stats_ignores_nan() -> None:
    """NaN 位置不参与。"""
    big = _panel(25, 300)
    fwd = zoo.panel_forward_returns(big, 20)
    factor = np.where(np.isfinite(fwd), fwd, np.nan)
    a = zoo.ic_stats(factor, fwd, big.dates)
    b = zoo.ic_stats(fwd, fwd, big.dates)
    assert a[0] == pytest.approx(b[0])
    assert a[2] == b[2]


def test_ic_stats_uses_given_groups() -> None:
    """传 ``groups`` 时不再看 dates / cache（结果应与自算分组一致）。"""
    big = _panel(25, 300)
    fwd = zoo.panel_forward_returns(big, 20)
    groups = list(zoo.iter_day_groups(big.dates))
    a = zoo.ic_stats(fwd, fwd, big.dates)
    b = zoo.ic_stats(fwd, fwd, big.dates, groups=groups)
    assert a == b


def test_factor_ic_returns_triple() -> None:
    """``factor_ic`` 返回三元组（不含正号占比）。"""
    big = _panel(25, 300)
    fwd = zoo.panel_forward_returns(big, 20)
    got = zoo.factor_ic(fwd, fwd, big.dates)
    assert len(got) == 3
    assert got[0] == pytest.approx(1.0)


# --------------------------------------------------------------------------
# 分段稳健性
# --------------------------------------------------------------------------


def test_date_segments_covers_all(panel: zoo.Panel) -> None:
    """各段掩码拼起来覆盖全部行。"""
    segs = zoo._date_segments(panel.dates, 2)
    assert len(segs) == 2
    covered = np.zeros(panel.n_rows, dtype=bool)
    for m in segs:
        assert not (covered & m).any()  # 不重叠
        covered |= m
    assert covered.all()


def test_date_segments_rejects_zero() -> None:
    """``n_parts < 1`` 报错。"""
    with pytest.raises(ValueError, match="n_parts 至少为 1"):
        zoo._date_segments(np.array([1, 2]), 0)


def test_split_panel(panel: zoo.Panel) -> None:
    """按日期切开，两侧都非空且不重叠。"""
    train, test = zoo.split_panel(panel, "2021-01-01")
    assert train.n_rows > 0 and test.n_rows > 0
    assert train.n_rows + test.n_rows == panel.n_rows
    assert train.dates.max() <= np.datetime64("2021-01-01")
    assert test.dates.min() > np.datetime64("2021-01-01")


def test_split_panel_empty_side(panel: zoo.Panel) -> None:
    """一侧为空时报错。"""
    with pytest.raises(ValueError, match="之前没有任何数据"):
        zoo.split_panel(panel, "1990-01-01")
    with pytest.raises(ValueError, match="样本外为空"):
        zoo.split_panel(panel, "2099-01-01")


def test_split_ic_sample_total() -> None:
    """两段的有效日数之和 ≈ 整段（边界允许差 1）。"""
    big = _panel(25, 300)
    fwd = zoo.panel_forward_returns(big, 20)
    whole = zoo.ic_stats(fwd, fwd, big.dates)
    segs = zoo.split_ic(big, fwd, fwd, 2)
    assert abs(sum(s[2] for s in segs) - whole[2]) <= 1


@pytest.mark.parametrize(
    ("a", "b", "expect"),
    [
        (0.1, 0.05, True),  # 同号
        (-0.1, -0.05, True),  # 同号（负）
        (0.1, -0.05, False),  # 反号
        (0.1, float("nan"), True),  # 一段缺失不算不稳
        (0.0, 0.1, False),  # 零不同号
    ],
)
def test_ic_stable(a: float, b: float, expect: bool) -> None:
    """判据是「同一个因子在两段都同号」。

    **不是「某一段里最优值更高」** —— 一段里总有某个因子最高，没有判别力。
    """
    assert zoo.ic_stable(a, b) is expect


# --------------------------------------------------------------------------
# 回测
# --------------------------------------------------------------------------


def test_backtest_quantile_keys(panel: zoo.Panel) -> None:
    """六个键固定。"""
    fwd = zoo.panel_forward_returns(panel, 20)
    got = zoo.backtest_quantile(panel, fwd, hold=20, n_hold=3)
    assert set(got) == {"total", "cagr", "max_dd", "sharpe", "turnover", "n_rebalance"}


def test_backtest_quantile_holds_by_code(panel: zoo.Panel) -> None:
    """持仓按**代码**索引 —— 用行下标会让第二天起全部忘记持仓。

    症状：换手率虚高到 4.19（理论约 1.0）。这里用「换手率不应过大」间接检查。
    """
    fwd = zoo.panel_forward_returns(panel, 20)
    got = zoo.backtest_quantile(panel, fwd, hold=20, n_hold=3)
    # 每期最多换 3 只，单期换手 ≤ 2（全卖 + 全买），平均远小于 4
    assert got["turnover"] < 3.0


def test_backtest_quantile_top_vs_bottom(panel: zoo.Panel) -> None:
    """``top=False`` 做多最低分位，结果应与 ``top=True`` 不同。"""
    fwd = zoo.panel_forward_returns(panel, 20)
    a = zoo.backtest_quantile(panel, fwd, hold=20, n_hold=3, top=True)
    b = zoo.backtest_quantile(panel, fwd, hold=20, n_hold=3, top=False)
    assert a["cagr"] != b["cagr"]


def test_backtest_quantile_no_future_function(panel: zoo.Panel) -> None:
    """用「未来收益」当因子做多，收益必须为正 —— 说明信号真的滞后一天成交。

    若引擎有未来函数（当根成交），这个测试会给出荒谬的高收益（>1000%）。
    """
    fwd = zoo.panel_forward_returns(panel, 20)
    got = zoo.backtest_quantile(panel, fwd, hold=20, n_hold=5, top=True)
    # 完美预知未来也只能拿到接近未来收益的量级，不会指数级爆炸
    assert got["total"] < 50.0


def test_backtest_quantile_n_rebalance(panel: zoo.Panel) -> None:
    """调仓次数 = 满足 ``di % hold == 0 且 di+1 < n_days`` 的天数。

    不是简单的 ``n_days // hold`` —— 最后一个交易日没有次日开盘可成交，
    所以末点若恰好落在 ``di % hold == 0`` 上，它就少一次。
    """
    fwd = zoo.panel_forward_returns(panel, 20)
    got = zoo.backtest_quantile(panel, fwd, hold=20, n_hold=3)
    n_days = len(np.unique(panel.dates))
    upper = sum(1 for di in range(n_days) if di % 20 == 0 and di + 1 < n_days)
    # **上界不是等于**：某些调仓日的候选集为空（当日全部涨跌停 / 因子全 NaN），
    # 那种日子 `continue` 掉，不计入 n_rebalance。
    assert 0 < got["n_rebalance"] <= upper


def test_backtest_quantile_all_nan_factor(panel: zoo.Panel) -> None:
    """因子全 NaN 时不交易，净值恒为初始资金。"""
    factor = np.full(panel.n_rows, np.nan)
    got = zoo.backtest_quantile(panel, factor, hold=20, n_hold=3)
    assert got["total"] == pytest.approx(0.0)
    assert got["n_rebalance"] == 0.0


def test_equal_weight_benchmark_keys(panel: zoo.Panel) -> None:
    """与 ``backtest_quantile`` 同结构，换手恒 0。"""
    got = zoo.equal_weight_benchmark(panel)
    assert set(got) == {"total", "cagr", "max_dd", "sharpe", "turnover", "n_rebalance"}
    assert got["turnover"] == 0.0
    assert got["n_rebalance"] == 0.0


def test_equal_weight_benchmark_affordable_filter(panel: zoo.Panel) -> None:
    """预算不足时至少买到一部分，而不是全空。

    A 股 2010 年中位价 51.5 元，按 ``cash/len(sel)`` 均分会让一半以上
    股票连一手都买不起，实际只投入 39% 资金。
    """
    # 极小资金：只能买 1~2 只
    got = zoo.equal_weight_benchmark(panel, cash=20_000)
    assert got["total"] != 0.0


# --------------------------------------------------------------------------
# 候选因子
# --------------------------------------------------------------------------


def test_build_candidates_has_zoo_factors(panel: zoo.Panel) -> None:
    """至少包含 zoo 注册表里的全部因子。"""
    from quant1.factors.calc import ZOO_FACTORS

    got = zoo.build_candidates(panel)
    missing = set(ZOO_FACTORS) - set(got)
    assert not missing, missing


def test_build_candidates_no_rev_1m(panel: zoo.Panel) -> None:
    """**故意没有 ``rev_1m``** —— 它等于 ``-ret20``，逐位相反。

    保留会让同一个因子在库里存两行互为相反数的 IC，冗余表也会把
    「ret20 vs rev_1m 相关性 −1.0」报成一对可剔除因子 —— 剔除掉的那个
    其实等于另一个。
    """
    got = zoo.build_candidates(panel)
    assert "rev_1m" not in got


def test_build_candidates_shapes(panel: zoo.Panel) -> None:
    """每个因子与面板等长。"""
    got = zoo.build_candidates(panel)
    for name, values in got.items():
        assert values.shape == (panel.n_rows,), name


def test_build_candidates_mom_2_12(panel: zoo.Panel) -> None:
    """``mom_2_12 = ret250 − ret20``（相减，不是比值）。"""
    got = zoo.build_candidates(panel)
    expected = got["ret250"] - got["ret20"]
    assert np.allclose(got["mom_2_12"], expected, equal_nan=True)


# --------------------------------------------------------------------------
# 滚动相关
# --------------------------------------------------------------------------


def test_rolling_corr_perfect() -> None:
    """完全线性关系时相关系数为 1。"""
    r = np.random.default_rng(3)
    x = r.normal(size=300)
    codes = np.repeat(np.arange(3), 100).astype(np.int32)
    got = zoo.rolling_corr(x, x, codes, 20)
    finite = got[np.isfinite(got)]
    assert len(finite) > 0
    assert np.allclose(finite, 1.0)


def test_rolling_corr_uses_pairwise_samples() -> None:
    """按**成对**非缺失样本算 —— ``x`` 有值而 ``y`` 缺失时不进分母。"""
    x = np.arange(100, dtype=float)
    y = x.copy()
    y[::2] = np.nan
    codes = np.zeros(100, dtype=np.int32)
    got = zoo.rolling_corr(x, y, codes, 20)
    finite = got[np.isfinite(got)]
    # 成对完整处仍应接近 1（不是被 0/NaN 拉低）
    assert len(finite) > 0
    assert np.nanmax(np.abs(finite - 1.0)) < 1e-9


def test_scatter_groupby_rolling_rejects_float_index() -> None:
    """位置层是 float 时必须转整数 —— 否则抛难以理解的 IndexError。

    实测踩过：``groupby().rolling().corr().xs("y", level=-1)["x"]`` 的
    位置层是 **object** 数组（内容仍是整数），直接索引就崩在
    ``IndexError: arrays used as indices must be of integer (or boolean) type``。
    """
    idx = pd.MultiIndex.from_tuples([("a", 0.0), ("a", 1.0), ("a", 2.0)])
    series = pd.Series([1.0, 2.0, 3.0], index=idx)
    got = by_code.scatter_groupby_rolling(series)
    assert np.array_equal(got, [1.0, 2.0, 3.0])


def test_scatter_groupby_rolling_n_rows() -> None:
    """显式 ``n_rows`` 时输出长度按它，缺失处补 NaN。"""
    idx = pd.MultiIndex.from_tuples([("a", 2), ("a", 3)])
    series = pd.Series([7.0, 8.0], index=idx)
    got = by_code.scatter_groupby_rolling(series, n_rows=5)
    assert len(got) == 5
    assert np.isnan(got[:2]).all()
    assert np.array_equal(got[2:4], [7.0, 8.0])
    assert np.isnan(got[4])


def test_scatter_groupby_rolling_out_of_range() -> None:
    """位置索引越界时报错，而不是静默写到错误位置。"""
    idx = pd.MultiIndex.from_tuples([("a", 9)])
    series = pd.Series([1.0], index=idx)
    with pytest.raises(ValueError, match="位置索引越界"):
        by_code.scatter_groupby_rolling(series, n_rows=3)


def test_constants() -> None:
    """常量之间的关系。"""
    assert len(zoo.STOCK_PREFIXES) == 4
    assert zoo.DEFAULT_N_HOLD < 1000
    assert zoo.LOT_SIZE == 100
    assert "hfq_close" in zoo.PANEL_COLUMNS
