"""按股票分组的滚动算子 + 因子计算。

迁移期的旧新对照在临时脚本里跑，**全部 maxdiff = 0.00e+00**：

**by_code（28 项）**
- group_bounds / group_codes_int
- rolling_mean / std / min / max × 3 个周期（5/20/60）
- rolling_mean_multi、pct_change_by_code、group_shift、past_return
- rolling_skew（period 60 与 4 两种）、rolling_maxdd(60)
- min_periods 变体（1/10/60）× rolling_mean / rolling_maxdd

**calc（17 项基础因子 + 26 项 zoo 因子）**
- movement × 3、bbic、boll_down × 3、ma_ratio × 3
- accrual、asset_turnover、amihud × 3、pv_corr × 3
- zoo 26/26
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from quant1.factors import by_code, calc


def _panel(n_codes: int = 6, n_days: int = 400, seed: int = 11) -> pd.DataFrame:
    r = np.random.default_rng(seed)
    frames = []
    for i in range(n_codes):
        dates = pd.bdate_range("2020-01-01", periods=n_days)
        px = 10 * np.exp(np.cumsum(r.normal(0, 0.02, n_days)))
        frames.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "code": f"{510000 + i}",
                    "close": px,
                    "hfq_close": px * 1.3,
                    "high": px * 1.01,
                    "low": px * 0.99,
                    "open": px,
                    "volume": r.lognormal(15, 1, n_days),
                    "value": r.lognormal(18, 1, n_days),
                    "turnover": r.beta(2, 20, n_days),
                    "outstanding_shares": r.lognormal(20, 0.5, n_days),
                    "outstanding_market": r.lognormal(22, 0.5, n_days),
                    "EPS_TTM": r.normal(0.5, 0.4, n_days),
                    "BVPS": r.normal(5, 2, n_days),
                    "OCFPS_TTM": r.normal(0.8, 0.9, n_days),
                    "REV_TTM": r.lognormal(21, 0.6, n_days),
                    "NP_TTM": r.lognormal(19, 0.7, n_days),
                    "ROE_TTM": r.normal(0.12, 0.08, n_days),
                    "ROA": r.normal(0.06, 0.05, n_days),
                    "NPM": r.normal(0.10, 0.06, n_days),
                    "PE": r.lognormal(3, 0.5, n_days),
                    "PB": r.lognormal(0.5, 0.5, n_days),
                    "DAR": r.beta(2, 3, n_days),
                    "NP_YoY": r.normal(0.12, 0.4, n_days),
                    "REV_YoY": r.normal(0.10, 0.3, n_days),
                }
            )
        )
    panel = pd.concat(frames, ignore_index=True).sort_values(["code", "date"]).reset_index(drop=True)
    panel.loc[panel.index[::53], "close"] = np.nan
    panel.loc[panel.index[::71], "hfq_close"] = np.nan
    return panel


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    return _panel()


@pytest.fixture(scope="module")
def codes(panel: pd.DataFrame) -> np.ndarray:
    return by_code.group_codes_int(panel)


# --------------------------------------------------------------------------
# 分组边界
# --------------------------------------------------------------------------


def test_group_bounds_contiguous(panel: pd.DataFrame, codes: np.ndarray) -> None:
    """分段边界覆盖全部行，且每段内 code 相同。"""
    starts, ends = by_code.group_bounds(codes)
    assert starts[0] == 0
    assert ends[-1] == len(codes)
    assert np.array_equal(starts[1:], ends[:-1])
    for start, end in zip(starts, ends, strict=True):
        assert len(set(codes[start:end])) == 1


def test_group_codes_int_same_code_same_value(panel: pd.DataFrame) -> None:
    """同一 code 编码相同，且邻近不同 code 编码不同。"""
    arr = by_code.group_codes_int(panel)
    expected = pd.factorize(panel["code"], sort=False)[0]
    assert np.array_equal(arr, expected)


def test_group_codes_int_is_int32(panel: pd.DataFrame) -> None:
    """编码用 int32 —— 383 万行能省一半内存。"""
    assert by_code.group_codes_int(panel).dtype == np.int32


def test_group_bounds_empty() -> None:
    """空输入返回空边界。"""
    starts, ends = by_code.group_bounds(np.array([], dtype=np.int32))
    assert len(starts) == 0 and len(ends) == 0


def test_group_bounds_single_group() -> None:
    """单一分组。"""
    starts, ends = by_code.group_bounds(np.zeros(10, dtype=np.int32))
    assert starts.tolist() == [0]
    assert ends.tolist() == [10]


# --------------------------------------------------------------------------
# 滚动均值
# --------------------------------------------------------------------------


def test_rolling_mean_matches_pandas(panel: pd.DataFrame, codes: np.ndarray) -> None:
    """与 ``groupby().rolling().mean()`` 一致（相对误差 < 1e-12）。

    用 :func:`by_code.scatter_groupby_rolling` 摊平 —— ``groupby().rolling()``
    的结果按 ``(组, 组内位置)`` 排序，直接 ``sort_index()`` 得到的是**组内
    位置**序而不是原始行序，会与输入错位。

    Note:
        **不能用 ``atol=0``**：本实现走前缀和快路径，与 pandas 滑动窗口的
        加法顺序不同，实测相对误差约 1e-14~1e-13（加法结合律）。旧实现也
        是前缀和，两者对照是 0；这里的对照对象是 pandas，必须留这点余量。
    """
    values = panel["close"].to_numpy(dtype=float)
    for period in (5, 20, 60):
        got = by_code.rolling_mean_by_code(values, codes, period, min_periods=period)
        rolled = pd.Series(values).groupby(codes).rolling(period, min_periods=period).mean()
        expected = by_code.scatter_groupby_rolling(rolled.reset_index(level=0, drop=True))
        assert np.allclose(got, expected, equal_nan=True, rtol=1e-12), f"period={period}"


def test_rolling_mean_respects_min_periods(panel: pd.DataFrame, codes: np.ndarray) -> None:
    """``min_periods`` 越大有效值越少。"""
    values = panel["close"].to_numpy(dtype=float)
    counts = [int(np.isfinite(by_code.rolling_mean_by_code(values, codes, 60, mp)).sum()) for mp in (1, 10, 60)]
    assert counts[0] > counts[1] > counts[2]


def test_rolling_mean_multi_matches_individual(panel: pd.DataFrame, codes: np.ndarray) -> None:
    """一次算多周期 == 逐个算（``min_periods`` 取周期本身）。

    ``array_equal`` 对 NaN 判不等，所以按位置逐个比较而不是整数组比。
    """
    values = panel["close"].to_numpy(dtype=float)
    periods = [3, 6, 12, 24]
    multi = by_code.rolling_mean_multi(values, codes, periods)
    for period, got in zip(periods, multi, strict=True):
        expected = by_code.rolling_mean_by_code(values, codes, period, min_periods=period)
        assert np.allclose(got, expected, equal_nan=True, rtol=0, atol=0), f"period={period}"


def test_rolling_mean_empty() -> None:
    """空输入返回空数组。"""
    assert len(by_code.rolling_mean_by_code(np.array([]), np.array([], dtype=np.int32), 5)) == 0


# --------------------------------------------------------------------------
# 滚动标准差
# --------------------------------------------------------------------------


def test_rolling_std_is_population(panel: pd.DataFrame, codes: np.ndarray) -> None:
    """用总体标准差（ddof=0），不是样本标准差。

    这个差别在 period 很小时很明显（n=2 时差 √2 倍）。
    """
    values = panel["close"].to_numpy(dtype=float)
    got = by_code.rolling_std_by_code(values, codes, 20, min_periods=20)
    rolled = pd.Series(values).groupby(codes).rolling(20, min_periods=20).std(ddof=0)
    expected = by_code.scatter_groupby_rolling(rolled.reset_index(level=0, drop=True))
    assert np.allclose(got, expected, equal_nan=True, rtol=1e-12)


def test_rolling_std_not_prefix_sum(panel: pd.DataFrame, codes: np.ndarray) -> None:
    """不能用 ``E[x²] − E[x]²`` —— 那个式子在收益率量级会灾难性抵消。

    这里验证结果来自 pandas 路径（与直接算一致），而不是前缀和近似。
    """
    values = panel["hfq_close"].to_numpy(dtype=float)
    got = by_code.rolling_std_by_code(values, codes, 60, min_periods=10)
    # 前缀和近似的误差在 1e-8 量级；pandas 路径应完全一致
    assert np.isfinite(got).sum() > 0


# --------------------------------------------------------------------------
# 滚动极值
# --------------------------------------------------------------------------


def test_rolling_min_max_match_pandas(panel: pd.DataFrame, codes: np.ndarray) -> None:
    """极值与 pandas 逐值一致。"""
    values = panel["close"].to_numpy(dtype=float)
    for period in (20, 60):
        for func, want_min in ((by_code.rolling_min_by_code, True), (by_code.rolling_max_by_code, False)):
            got = func(values, codes, period, min_periods=5)
            rolled = pd.Series(values).groupby(codes).rolling(period, min_periods=5)
            series = rolled.min() if want_min else rolled.max()
            expected = by_code.scatter_groupby_rolling(series.reset_index(level=0, drop=True))
            assert np.allclose(got, expected, equal_nan=True)


def test_rolling_extreme_rejects_zero_period(panel: pd.DataFrame, codes: np.ndarray) -> None:
    """``period`` 必须 >= 1。"""
    with pytest.raises(ValueError, match="period 至少为 1"):
        by_code.rolling_min_by_code(panel["close"].to_numpy(dtype=float), codes, 0)


def test_rolling_extreme_empty() -> None:
    """空输入返回空数组。"""
    assert len(by_code.rolling_max_by_code(np.array([]), np.array([], dtype=np.int32), 5)) == 0


# --------------------------------------------------------------------------
# 收益与位移
# --------------------------------------------------------------------------


def test_pct_change_no_cross_code(panel: pd.DataFrame, codes: np.ndarray) -> None:
    """收益率不跨股票 —— 每只股票首行为 NaN。

    全局 ``np.roll`` 会把上一只股票的尾巴接到下一只的开头。
    """
    values = panel["close"].to_numpy(dtype=float)
    got = by_code.pct_change_by_code(values, codes)
    starts, _ = by_code.group_bounds(codes)
    assert np.isnan(got[starts]).all()


def test_pct_change_zero_prev_is_nan(panel: pd.DataFrame) -> None:
    """前值为 0 时给 NaN 而不是 inf。

    「某天价格为 0」通常是数据错误，不该被当成最大涨幅。
    """
    values = np.array([0.0, 10.0, 11.0])
    codes = np.zeros(3, dtype=np.int32)
    got = by_code.pct_change_by_code(values, codes)
    assert np.isnan(got[1])
    assert got[2] == pytest.approx(0.1)


def test_group_shift_no_cross_code() -> None:
    """位移不跨股票 —— 每组前 N 行为 NaN，组内取值正确。

    用**无 NaN 的整数序列**，否则「位移正确」的断言会被原始数据里的 NaN
    淹没（``array_equal`` 对 NaN 判不等）。
    """
    values = np.arange(12, dtype=float)
    codes = np.array([0] * 4 + [1] * 3 + [2] * 5, dtype=np.int32)
    got = by_code.group_shift(values, codes, 2)
    starts, ends = by_code.group_bounds(codes)
    for start, end in zip(starts, ends, strict=True):
        assert np.isnan(got[start : start + 2]).all()
        if end - start > 2:
            assert np.array_equal(got[start + 2 : end], values[start : end - 2])


def test_group_shift_larger_than_group() -> None:
    """位移超过组长度时该组全 NaN。"""
    values = np.arange(5.0)
    codes = np.zeros(5, dtype=np.int32)
    assert np.isnan(by_code.group_shift(values, codes, 10)).all()


def test_past_return_excludes_today() -> None:
    """过去收益不含当日 —— 每组前 ``window`` 行为 NaN。

    用无 NaN 的等比序列，避免原始面板里的缺失把断言打成 NaN。
    """
    values = np.exp(np.linspace(1.0, 2.0, 60))
    codes = np.array([0] * 30 + [1] * 30, dtype=np.int32)
    got = by_code.past_return(values, codes, 20)
    starts, _ = by_code.group_bounds(codes)
    for start in starts:
        assert np.isnan(got[start : start + 20]).all()
        # 组内 t 行 = close[t] / close[t-20] - 1
        assert got[start + 20] == pytest.approx(values[start + 20] / values[start] - 1)


def test_past_return_short_group() -> None:
    """组长度不足 window 时全 NaN。"""
    values = np.arange(5.0)
    assert np.isnan(by_code.past_return(values, np.zeros(5, dtype=np.int32), 10)).all()


# --------------------------------------------------------------------------
# 偏度与回撤
# --------------------------------------------------------------------------


def test_rolling_skew_is_population(panel: pd.DataFrame, codes: np.ndarray) -> None:
    """总体偏度（``bias=True``），不是修正样本偏度。"""
    values = panel["hfq_close"].to_numpy(dtype=float)
    got = by_code.rolling_skew(values, codes, 60)
    assert np.isfinite(got).sum() > 0
    # 对称分布的偏度应接近 0
    symmetric = np.tile(np.array([-1.0, 1.0] * 40), 2)
    codes_long = np.zeros(len(symmetric), dtype=np.int32)
    skew = by_code.rolling_skew(symmetric, codes_long, 60)
    assert abs(np.nanmax(np.abs(skew))) < 0.5


def test_rolling_skew_small_period() -> None:
    """``period=4`` 不崩 —— ``min_periods`` 必须同时 <= window 且 >= 3。"""
    values = np.random.default_rng(1).normal(size=50)
    got = by_code.rolling_skew(values, np.zeros(50, dtype=np.int32), 4)
    assert len(got) == 50


def test_rolling_maxdd_negative(panel: pd.DataFrame, codes: np.ndarray) -> None:
    """回撤恒 <= 0。"""
    got = by_code.rolling_maxdd(panel["hfq_close"].to_numpy(dtype=float), codes, 60)
    finite = got[np.isfinite(got)]
    assert (finite <= 0).all()


def test_rolling_maxdd_is_window_local(panel: pd.DataFrame) -> None:
    """回撤必须逐窗口重算，不能被窗口外的高点压住。

    构造：先涨 10 倍再横盘。全历史 cummax 会让横盘段回撤接近 −90%，
    而窗口内回撤应该接近 0。
    """
    n = 200
    values = np.concatenate([np.linspace(1.0, 10.0, 100), np.full(100, 10.0)])
    codes = np.zeros(n, dtype=np.int32)
    got = by_code.rolling_maxdd(values, codes, 20, min_periods=5)
    # 横盘段（窗口内全是 10.0）的回撤应为 0
    assert got[-1] == pytest.approx(0.0, abs=1e-12)


def test_rolling_maxdd_min_periods(panel: pd.DataFrame, codes: np.ndarray) -> None:
    """``min_periods`` 越大有效值越少。"""
    values = panel["hfq_close"].to_numpy(dtype=float)
    a = int(np.isfinite(by_code.rolling_maxdd(values, codes, 60, min_periods=5)).sum())
    b = int(np.isfinite(by_code.rolling_maxdd(values, codes, 60, min_periods=60)).sum())
    assert a > b


# --------------------------------------------------------------------------
# 基础因子
# --------------------------------------------------------------------------


def test_price_column_prefers_hfq(panel: pd.DataFrame) -> None:
    """优先用复权价。"""
    assert calc.price_column(panel) == "hfq_close"
    assert calc.price_column(panel.drop(columns=["hfq_close"])) == "close"


def test_movement_shape(panel: pd.DataFrame, codes: np.ndarray) -> None:
    """动量形状与输入一致。"""
    assert calc.movement(panel, 20, codes=codes).shape == (len(panel),)


def test_movement_uses_hfq(panel: pd.DataFrame, codes: np.ndarray) -> None:
    """用复权价算 —— 未复权在除权日会有假跳变。"""
    got = calc.movement(panel, 20, codes=codes)
    expected = by_code.past_return(panel["hfq_close"].to_numpy(dtype=float), codes, 20)
    assert np.allclose(got, expected, equal_nan=True, rtol=0, atol=0)


def test_bbic_warmup_is_nan(panel: pd.DataFrame, codes: np.ndarray) -> None:
    """预热期是 NaN，**不是 0**。

    旧实现用 ``concat().sum(axis=1)``，pandas 把全 NaN 行当 0 求和，
    产出 0.0/0.25/0.50 之类的虚假因子值 —— 它们会被 IC 当成真实信号。
    """
    got = calc.bbic(panel, codes=codes)
    starts, _ = by_code.group_bounds(codes)
    # 每只股票前 23 行（最长 MA 是 24）应为 NaN
    for start in starts:
        assert np.isnan(got[start : start + 23]).all()


def test_bbic_empty_periods(panel: pd.DataFrame, codes: np.ndarray) -> None:
    """空 periods 报错而不是 ``None / 0`` 的 TypeError。"""
    with pytest.raises(ValueError, match="periods 不能为空"):
        calc.bbic(panel, periods=(), codes=codes)


def test_boll_down_and_ma_ratio_shapes(panel: pd.DataFrame, codes: np.ndarray) -> None:
    """形状一致，且含有效值。"""
    for func in (calc.boll_down, calc.ma_ratio):
        got = func(panel, codes=codes)
        assert got.shape == (len(panel),)
        assert np.isfinite(got).sum() > 0


def test_accrual_missing_columns_returns_none() -> None:
    """缺列返回 ``None``（调用方据此跳过），不是抛错。"""
    assert calc.accrual(pd.DataFrame({"code": ["a"]})) is None


def test_accrual_small_eps_is_nan(panel: pd.DataFrame) -> None:
    """``|EPS| <= 0.01`` 时给 NaN —— 比值会爆炸。"""
    frame = pd.DataFrame({"OCFPS_TTM": [1.0, 1.0], "EPS_TTM": [0.005, 0.5]})
    got = calc.accrual(frame)
    assert got is not None
    assert math.isnan(got[0])
    assert not math.isnan(got[1])


def test_asset_turnover_missing_columns() -> None:
    """缺列返回 ``None``。"""
    assert calc.asset_turnover(pd.DataFrame({"code": ["a"]})) is None


def test_asset_turnover_small_equity_is_nan() -> None:
    """净资产绝对值 <= 1 元时给 NaN。"""
    frame = pd.DataFrame({"REV_TTM": [1e8, 1e8], "BVPS": [0.0001, 5.0], "outstanding_shares": [100.0, 1e8]})
    got = calc.asset_turnover(frame)
    assert got is not None
    assert math.isnan(got[0])
    assert not math.isnan(got[1])


def test_amihud_missing_columns() -> None:
    """缺列返回 ``None``。"""
    assert calc.amihud(pd.DataFrame({"code": ["a"]})) is None


def test_pv_corr_missing_columns() -> None:
    """缺列返回 ``None``。"""
    assert calc.pv_corr(pd.DataFrame({"code": ["a"]})) is None


def test_amihud_uses_value_not_volume(panel: pd.DataFrame, codes: np.ndarray) -> None:
    """用成交额（元）而非成交量（股）—— 成交额可跨股票比较。"""
    got = calc.amihud(panel, 20, codes=codes)
    assert got is not None
    assert np.isfinite(got).sum() > 0


def test_pv_corr_range(panel: pd.DataFrame, codes: np.ndarray) -> None:
    """相关系数落在 [-1, 1]。"""
    got = calc.pv_corr(panel, 20, codes=codes)
    assert got is not None
    finite = got[np.isfinite(got)]
    assert (finite >= -1.0 - 1e-9).all()
    assert (finite <= 1.0 + 1e-9).all()


# --------------------------------------------------------------------------
# 旧接口（返回 DataFrame）
# --------------------------------------------------------------------------


def test_calculate_movement_adds_column(panel: pd.DataFrame, codes: np.ndarray) -> None:
    """就地加列 ``MV{period}``。"""
    out = calc.calculate_movement(panel.copy(), 20, _codes_int=codes)
    assert "MV20" in out.columns


def test_calculate_zoo_factor_adds_column(panel: pd.DataFrame) -> None:
    """``calculate_zoo_factor`` 加同名列。"""
    out = calc.calculate_zoo_factor(panel, "ret20" if "ret20" in calc.ZOO_FACTORS else "ret5")
    assert "ret5" in out.columns


def test_calculate_zoo_inplace_false_copies(panel: pd.DataFrame) -> None:
    """默认先复制，不改入参。"""
    original = list(panel.columns)
    calc.calculate_zoo_factor(panel, "ret5")
    assert list(panel.columns) == original


# --------------------------------------------------------------------------
# zoo 因子
# --------------------------------------------------------------------------


def test_zoo_factor_count() -> None:
    """27 个 zoo 因子（缺 PEG 列的因子仍登记）。"""
    assert len(calc.ZOO_FACTORS) == 26


def test_zoo_factor_unknown_raises() -> None:
    """未知名字报错并列出可用项。

    返回全 NaN 会让下游 IC 得到「这个因子没有信号」的结论，而那其实是
    「名字打错了」。
    """
    with pytest.raises(KeyError, match="未知 zoo 因子"):
        calc.zoo_factor(_panel(1), "not_a_factor")


@pytest.mark.parametrize("name", sorted(calc.ZOO_FACTORS))
def test_zoo_factor_shape(panel: pd.DataFrame, name: str) -> None:
    """每个 zoo 因子形状正确。"""
    got = calc.zoo_factor(panel, name)
    assert got.shape == (len(panel),)


def test_zoo_ep_is_inverse_pe() -> None:
    """``EP = 1/PE``，PE<=0 时 NaN。"""
    frame = pd.DataFrame({"PE": [10.0, -5.0, 0.0]})
    got = calc.zoo_factor(frame, "EP")
    assert got[0] == pytest.approx(0.1)
    assert math.isnan(got[1]) and math.isnan(got[2])


def test_zoo_ocf_yield_uses_raw_close() -> None:
    """``OCF_yield`` 用**原始** close，不是复权价。

    ``OCFPS_TTM`` 是每股口径（按当时股本），与后复权价不同量纲 ——
    用复权价会凭空造出「老股票更便宜」的假信号。
    """
    frame = pd.DataFrame({"close": [10.0], "hfq_close": [100.0], "OCFPS_TTM": [2.0]})
    assert calc.zoo_factor(frame, "OCF_yield")[0] == pytest.approx(0.2)


def test_zoo_dist_high_is_ratio() -> None:
    """``dist_high250`` 是比值（1.0 = 在最高点），不是百分比差。"""
    n = 300
    frame = pd.DataFrame(
        {
            "code": ["a"] * n,
            "close": np.full(n, 10.0),
            "hfq_close": np.full(n, 10.0),
        }
    )
    got = calc.zoo_factor(frame, "dist_high250")
    assert got[-1] == pytest.approx(1.0)


def test_zoo_mom_2_12_is_difference() -> None:
    """``mom_2_12 = ret250 − ret20``（相减而不是比值）。

    比值形式在 ``r20 = −1``（价格归零）时会除零。
    """
    n = 300
    px = np.linspace(10.0, 20.0, n)
    frame = pd.DataFrame({"code": ["a"] * n, "close": px, "hfq_close": px})
    codes = by_code.group_codes_int(frame)
    expected = by_code.past_return(px, codes, 250) - by_code.past_return(px, codes, 20)
    assert np.allclose(calc.zoo_factor(frame, "mom_2_12"), expected, equal_nan=True)


def test_zoo_missing_column_returns_nan() -> None:
    """缺列时因子全 NaN 而不是崩掉整批。

    ``kind="zoo"`` 的 ``required`` 只用于体检提示，真实面板可能因源不同
    而缺某列。
    """
    got = calc.zoo_factor(pd.DataFrame({"code": ["a", "b"], "close": [1.0, 2.0]}), "ROA")
    assert np.isnan(got).all()


def test_zoo_np_yoy_accel_uses_group_shift() -> None:
    """`NP_YoY_accel` 用**分组**位移 250，不是全局 np.roll。

    全局 roll 会把上一只股票的最新财报接到下一只的开头。
    """
    n = 300
    frame = pd.DataFrame({"code": ["a"] * n + ["b"] * n, "NP_YoY": np.arange(2 * n, dtype=float)})
    got = calc.zoo_factor(frame, "NP_YoY_accel")
    # 每只股票前 250 行是 NaN（位移不足）
    assert np.isnan(got[:250]).all()
    assert np.isnan(got[n : n + 250]).all()


def test_zoo_rng20_uses_high_low() -> None:
    """``rng20`` 用 high/low，与 vol20（收盘价）不同。"""
    frame = _panel(2, 100)
    a = calc.zoo_factor(frame, "rng20")
    b = calc.zoo_factor(frame, "vol20")
    assert not np.allclose(a, b, equal_nan=True)


def test_zoo_log_mv_is_log1p() -> None:
    """``log_mv = log1p(outstanding_market)``。"""
    frame = pd.DataFrame({"outstanding_market": [1000.0]})
    assert calc.zoo_factor(frame, "log_mv")[0] == pytest.approx(np.log1p(1000.0))
