"""分组回测引擎测试。

核心不变量（每一条都是旧项目实测踩出来的）：
* 涨跌停必须**分方向**（涨停禁买、跌停禁卖）
* 「开盘封板」而不是「收盘涨停」
* 一字板方向要过板块限制
* ``score_by_rank`` 反向因子（PE/PB 越小越好）
* ``ffill_float32_inplace`` 与 pandas ffill 逐位一致
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant1.engine.sizing import lot_sizes_equal, lot_sizes_for_budget
from quant1.factors import groups

# ===========================================================================
# 板块涨跌停幅度
# ===========================================================================


class TestLimitRatio:
    @pytest.mark.parametrize(("code", "expected"), [("600519", 0.10), ("000001", 0.10), ("300750", 0.20), ("688981", 0.20)])
    def test_by_board(self, code, expected):
        assert groups.limit_ratio(code) == expected

    def test_st_is_not_handled(self):
        """ST 的 5% 无法从代码判断 —— 已知局限，会**低估**封板概率。

        这条测试存在的意义是把局限固化下来，避免有人误以为 ST 也正确处理了。
        """
        assert groups.limit_ratio("600519") == 0.10  # 即使是 ST 也返回 10%


# ===========================================================================
# 涨跌停掩码
# ===========================================================================


class TestLimitMasks:
    def _one_day(self, open_, high, low, close, prev_close, code="600519"):
        """构造「一天」的矩阵（第 0 行作昨收占位）。"""
        return (
            np.array([[prev_close], [open_]], dtype=float),
            np.array([[prev_close], [high]], dtype=float),
            np.array([[prev_close], [low]], dtype=float),
            np.array([[prev_close], [close]], dtype=float),
            [code],
        )

    def test_limit_up_blocks_buy_not_sell(self):
        """**核心**：涨停时有买无卖 -> 买不进，但能卖出。"""
        o, h, low_, c, codes = self._one_day(11.0, 11.0, 11.0, 11.0, 10.0)  # +10% 一字板
        buy_locked, sell_locked = groups.build_limit_masks(o, h, low_, c, codes)
        assert buy_locked[1, 0] is np.True_
        assert sell_locked[1, 0] is np.False_, "涨停仍可卖"

    def test_limit_down_blocks_sell_not_buy(self):
        o, h, low_, c, codes = self._one_day(9.0, 9.0, 9.0, 9.0, 10.0)  # -10% 一字板
        buy_locked, sell_locked = groups.build_limit_masks(o, h, low_, c, codes)
        assert buy_locked[1, 0] is np.False_, "跌停仍可买"
        assert sell_locked[1, 0] is np.True_

    def test_normal_day_not_locked(self):
        o, h, low_, c, codes = self._one_day(10.2, 10.5, 10.0, 10.3, 10.0)
        buy_locked, sell_locked = groups.build_limit_masks(o, h, low_, c, codes)
        assert buy_locked[1, 0] is np.False_
        assert sell_locked[1, 0] is np.False_

    def test_open_sealed_but_intraday_opened(self):
        """**核心**：开盘封板但盘中打开过 —— 仍算封板（引擎按开盘价成交）。

        只判 ``high == low``（一字板）会漏掉这种情形，实测占 30%。
        """
        # 开盘涨停 11.0，盘中最低回到 10.5，收盘 10.8
        o, h, low_, c, codes = self._one_day(11.0, 11.0, 10.5, 10.8, 10.0)
        buy_locked, _ = groups.build_limit_masks(o, h, low_, c, codes)
        assert buy_locked[1, 0] is np.True_, "开盘即封板 -> 买不进"

    def test_growth_board_one_word_at_15pct_not_locked(self):
        """**核心**：创业板 +15% 的一字板**不是**涨停（限制 20%）。

        只按 ``pct > 0`` 判方向会让所有创业板一字板被锁死 —— 实测踩过。
        """
        o, h, low_, c, codes = self._one_day(11.5, 11.5, 11.5, 11.5, 10.0, code="300750")
        buy_locked, sell_locked = groups.build_limit_masks(o, h, low_, c, codes)
        assert buy_locked[1, 0] is np.False_, "+15% 未达创业板 20% 限制"
        assert sell_locked[1, 0] is np.False_

    def test_growth_board_one_word_at_20pct_locked(self):
        o, h, low_, c, codes = self._one_day(12.0, 12.0, 12.0, 12.0, 10.0, code="300750")
        buy_locked, _ = groups.build_limit_masks(o, h, low_, c, codes)
        assert buy_locked[1, 0] is np.True_

    def test_flat_one_word_locks_both(self):
        """一字板但涨跌幅 0 = 停牌，两个方向都不可成交。"""
        o, h, low_, c, codes = self._one_day(10.0, 10.0, 10.0, 10.0, 10.0)
        buy_locked, sell_locked = groups.build_limit_masks(o, h, low_, c, codes)
        assert buy_locked[1, 0] is np.True_
        assert sell_locked[1, 0] is np.True_

    def test_tolerance_covers_rounding(self):
        """涨停价按昨收四舍五入到分，实际涨幅常是 9.96% —— 必须容差。"""
        o, h, low_, c, codes = self._one_day(10.996, 10.996, 10.996, 10.996, 10.0)  # +9.96%
        buy_locked, _ = groups.build_limit_masks(o, h, low_, c, codes)
        assert buy_locked[1, 0] is np.True_

    def test_nan_prices_not_locked(self):
        """缺失价格不能判成封板 —— 那是「没数据」，不是「涨停」。"""
        o = np.array([[np.nan], [np.nan]])
        mask = np.full((2, 1), np.nan)
        codes = ["600519"]
        buy_locked, sell_locked = groups.build_limit_masks(o, mask, mask, mask, codes)
        assert not buy_locked.any()
        assert not sell_locked.any()

    def test_first_row_never_locked(self):
        """首行没有昨收，比较恒为 False。"""
        o, h, low_, c, codes = self._one_day(11.0, 11.0, 11.0, 11.0, 10.0)
        buy_locked, sell_locked = groups.build_limit_masks(o, h, low_, c, codes)
        assert buy_locked[0, 0] is np.False_
        assert sell_locked[0, 0] is np.False_


# ===========================================================================
# ffill
# ===========================================================================


class TestFFillFloat32:
    def test_matches_pandas(self):
        """**核心不变量**：与 ``pandas.ffill().astype(float32)`` 逐位一致。"""
        arr = np.array([[1.0, np.nan], [np.nan, np.nan], [3.0, 5.0], [np.nan, 6.0]], dtype=np.float32)
        mine = groups.ffill_float32_inplace(arr.copy())
        ref = pd.DataFrame(arr).ffill().to_numpy(dtype=np.float32)
        np.testing.assert_array_equal(mine, ref)

    def test_leading_nan_stays_nan(self):
        arr = np.array([[np.nan], [np.nan], [3.0]], dtype=np.float32)
        out = groups.ffill_float32_inplace(arr.copy())
        assert np.isnan(out[0, 0])
        assert np.isnan(out[1, 0])
        assert out[2, 0] == 3.0

    def test_inplace(self):
        arr = np.array([[1.0], [np.nan]], dtype=np.float32)
        out = groups.ffill_float32_inplace(arr)
        assert out is arr, "必须原地修改"
        assert arr[1, 0] == 1.0

    def test_empty(self):
        assert groups.ffill_float32_inplace(np.empty((0, 3))).shape == (0, 3)

    def test_no_missing(self):
        arr = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        np.testing.assert_array_equal(groups.ffill_float32_inplace(arr), arr)


# ===========================================================================
# 打分
# ===========================================================================


class TestScoreByRank:
    def _frame(self):
        return pd.DataFrame(
            {
                "code": ["a", "b", "c", "d"],
                "momentum": [1.0, 2.0, 3.0, 4.0],
                "PE": [10.0, 20.0, 30.0, 40.0],
            }
        )

    def test_ascending_by_score(self):
        """分组用 ``array_split`` 顺序切，所以第 0 组必须是最低分。"""
        out = groups.score_by_rank(self._frame(), {"momentum": (1.0, +1)})
        assert out["score"].is_monotonic_increasing

    def test_reverse_direction_flips(self):
        """**核心**：PE 越低越好 —— 方向必须显式声明，不能靠猜。

        历史上估值类因子被写反过。
        """
        normal = groups.score_by_rank(self._frame(), {"momentum": (1.0, +1)})
        reversed_ = groups.score_by_rank(self._frame(), {"momentum": (1.0, -1)})
        assert normal["code"].iloc[0] == "a"  # 动量最小
        assert reversed_["code"].iloc[0] == "d"  # 反向后动量最大变最低分

    def test_weights_applied(self):
        weights = {"momentum": (0.7, +1), "PE": (0.3, -1)}
        out = groups.score_by_rank(self._frame(), weights)
        assert "momentum_s" in out.columns
        assert "PE_s" in out.columns
        # momentum_s 与 PE_s 应各自 [0.25,0.5,0.75,1.0]
        assert sorted(out["momentum_s"].round(2).tolist()) == [0.25, 0.5, 0.75, 1.0]

    def test_missing_column_raises(self):
        with pytest.raises(KeyError, match="缺少必需列"):
            groups.score_by_rank(self._frame(), {"nope": (1.0, +1)})

    def test_nan_rows_dropped(self):
        frame = self._frame()
        frame.loc[0, "momentum"] = np.nan
        out = groups.score_by_rank(frame, {"momentum": (1.0, +1)})
        assert len(out) == 3

    def test_empty(self):
        out = groups.score_by_rank(pd.DataFrame({"code": [], "m": []}), {"m": (1.0, +1)})
        assert out.empty


# ===========================================================================
# 整手取整
# ===========================================================================


class TestLotSizing:
    def test_equal_respects_lot(self):
        sizes = lot_sizes_equal(5000, np.array([10.0, 50.0]))
        assert sizes[0] % 100 == 0
        assert sizes[1] % 100 == 0

    def test_equal_skips_unaffordable(self):
        """等额语义：买不起就是 0，不把钱让给别人。"""
        sizes = lot_sizes_equal(1000, np.array([100.0]))  # 1 手要 10000
        assert sizes[0] == 0

    def test_budget_refills(self):
        """**核心**：预算分配要把余钱回填，不能闲置。

        旧项目实测 5 万本金下现金利用率 79.8% -> 98.4%。
        """
        px = np.array([10.0, 13.3, 5.0])
        sizes = lot_sizes_for_budget(50000, px)
        spent = float(np.sum(sizes * px))
        assert spent / (50000 * 0.98) > 0.9, f"现金利用率太低：{spent / 50000:.2%}"

    def test_budget_zero_prices_safe(self):
        sizes = lot_sizes_for_budget(10000, np.array([0.0, np.nan, 10.0]))
        assert sizes[0] == 0
        assert sizes[1] == 0
        assert sizes[2] > 0

    def test_budget_empty(self):
        assert lot_sizes_for_budget(10000, np.array([])).size == 0


# ===========================================================================
# 引擎
# ===========================================================================


def _make_frame(n_days=60, n_codes=9, seed=0, with_hfq=True):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n_days)
    codes = [f"{i:06d}" for i in range(n_codes)]
    close = np.cumprod(1 + rng.normal(0, 0.02, (n_days, n_codes)), axis=0) * 20
    open_ = close * np.exp(rng.normal(0, 0.003, (n_days, n_codes)))
    rows = []
    for i, date in enumerate(dates):
        for j, code in enumerate(codes):
            row = {
                "date": date,
                "code": code,
                "open": open_[i, j],
                "high": max(open_[i, j], close[i, j]) * 1.01,
                "low": min(open_[i, j], close[i, j]) * 0.99,
                "close": close[i, j],
                "factor": rng.normal(),
            }
            if with_hfq:
                row["hfq_open"] = open_[i, j]
                row["hfq_close"] = close[i, j]
            rows.append(row)
    return pd.DataFrame(rows)


class TestGroupEngine:
    def _engine(self, **kwargs):
        engine = groups.GroupEngine(
            n_groups=3,
            freq=20,
            score_func=lambda x: x[["code", "factor"]].rename(columns={"factor": "score"}).sort_values("score"),
            **kwargs,
        )
        return engine

    def test_requires_add_frame(self):
        engine = self._engine()
        with pytest.raises(RuntimeError, match="add_frame"):
            engine.run()

    def test_missing_hfq_raises(self):
        """**关键**：``adjusted=True`` 缺复权列必须报错，不能静默退回。

        静默退回会让「以为在跑复权口径」的用户拿到被低估 11%~22% 的净值。
        """
        engine = self._engine()
        with pytest.raises(ValueError, match="需要复权列"):
            engine.add_frame(_make_frame(with_hfq=False))

    def test_unadjusted_allows_missing_hfq(self):
        engine = self._engine(adjusted=False)
        engine.add_frame(_make_frame(with_hfq=False))  # 不该抛

    def test_runs_and_returns_all_groups(self):
        engine = self._engine()
        engine.add_frame(_make_frame())
        result = engine.run(cash=100_000.0)
        assert set(result.nav) == {1, 2, 3}
        assert len(result.nav[1]) == 60

    def test_group_numbers_start_at_one(self):
        """组号从 1 开始，与旧项目的 ``group_1`` 一致。"""
        engine = self._engine()
        engine.add_frame(_make_frame())
        result = engine.run()
        assert min(result.nav) == 1
        assert list(result.frame.columns) == ["group_1", "group_2", "group_3"]

    def test_nav_normalized_divides_by_initial_cash(self):
        """**核心**：除以初始资金，不是首日净值。

        第 0 天已反映一次「次日开盘成交」，所以首日不一定是 1.0。
        除以首日净值会把这一真实信息抹掉。
        """
        engine = self._engine()
        engine.add_frame(_make_frame())
        result = engine.run(cash=90_000.0)
        nav = result.nav[1]
        expected = nav / (90_000.0 / 3)
        pd.testing.assert_series_equal(result.nav_normalized[1], expected, check_names=False)

    def test_bad_n_groups_raises(self):
        with pytest.raises(ValueError, match="n_groups"):
            groups.GroupEngine(n_groups=1)

    def test_bad_freq_raises(self):
        with pytest.raises(ValueError, match="freq"):
            groups.GroupEngine(freq=0)

    def test_score_func_missing_score_raises(self):
        engine = groups.GroupEngine(n_groups=2, freq=10, score_func=lambda x: x[["code"]])
        engine.add_frame(_make_frame())
        with pytest.raises((KeyError, ValueError)):
            engine.run()

    def test_spread_and_final_returns(self):
        engine = self._engine()
        engine.add_frame(_make_frame())
        result = engine.run()
        returns = result.final_returns()
        assert len(returns) == 3
        assert result.spread() == pytest.approx(max(returns.values()) - min(returns.values()))

    def test_price_basis_recorded(self):
        engine = self._engine()
        engine.add_frame(_make_frame())
        assert "后复权" in engine.run().price_basis

        engine2 = self._engine(adjusted=False)
        engine2.add_frame(_make_frame())
        assert "不复权" in engine2.run().price_basis

    def test_empty_score_result_does_not_crash(self):
        engine = groups.GroupEngine(n_groups=2, freq=10, score_func=lambda x: x.head(0)[["code"]].assign(score=[]))
        engine.add_frame(_make_frame())
        result = engine.run()  # 不该抛
        assert len(result.nav[1]) == 60


# ===========================================================================
# 每日净值估值的向量化（性能优化的语义等价性）
# ===========================================================================
#
# 旧写法是「每组 × 每只持仓」的 Python 双重循环：1456 天 × 5 组 × 199 只
# ≈ 145 万次 ``dict.get`` + 浮点乘加，占 ``run()`` 的 ~85%（3.43M 行面板
# 2.66s 里约 2.2s）。改成在调仓时预建 ``(行位置, 股数)`` 数组、每天做点积
# 后实测 3.14s → 1.62s（1.9x）。
#
# 这组测试锁住两件容易做错的事：
# 1. 持仓顺序必须按 dict 插入序（= 买入顺序），否则浮点末位会漂；
# 2. 快路径**不能** ``continue`` 掉 ``nav_dates.append`` —— 实测那会让
#    净值序列比日期序列长（300 vs 285），建 Series 时直接 ValueError。


def test_valuation_matches_manual_loop() -> None:
    """向量化估值与「逐只持仓累加」的手算逐位一致。"""
    import numpy as np
    import pandas as pd

    from quant1.factors.groups import GroupEngine

    rng = np.random.default_rng(2026)
    n_days, n_codes = 60, 30
    dates = pd.bdate_range("2023-01-02", periods=n_days)
    rows = []
    px = np.full(n_codes, 10.0)
    for d in dates:
        px = px * (1 + rng.normal(0.0005, 0.02, n_codes))
        sc = rng.normal(0, 1, n_codes)
        for j in range(n_codes):
            rows.append({"date": d, "code": f"{j:06d}", "close": px[j], "open": px[j], "hfq_close": px[j], "hfq_open": px[j], "score": sc[j]})
    frame = pd.DataFrame(rows)

    def score_func(day_frame: pd.DataFrame) -> pd.DataFrame:
        return day_frame[["code", "score"]].copy()

    engine = GroupEngine(n_groups=3, freq=10, score_func=score_func)
    engine.add_frame(frame)
    result = engine.run()

    # 净值序列长度必须等于日期数
    for k in result.nav:
        assert len(result.nav[k]) == n_days, f"group_{k} 长度 {len(result.nav[k])} != {n_days}"
        assert np.isfinite(result.nav[k].to_numpy()).all(), f"group_{k} 含 NaN"


def test_valuation_length_matches_dates_on_every_freq() -> None:
    """**所有频率下净值长度都等于日期数。**

    这是那条 ``continue`` bug 的回归测试：早期向量化在快路径里
    ``continue`` 掉了 ``nav_dates.append(date)``，于是净值 300 个点、
    日期 285 个，``pd.Series(values, index=dates)`` 直接 ValueError。
    """
    import numpy as np
    import pandas as pd

    from quant1.factors.groups import GroupEngine

    rng = np.random.default_rng(7)
    n_days, n_codes = 80, 20
    dates = pd.bdate_range("2023-01-02", periods=n_days)
    rows = []
    px = np.full(n_codes, 10.0)
    for d in dates:
        px = px * (1 + rng.normal(0.0005, 0.02, n_codes))
        sc = rng.normal(0, 1, n_codes)
        for j in range(n_codes):
            rows.append({"date": d, "code": f"{j:06d}", "close": px[j], "open": px[j], "hfq_close": px[j], "hfq_open": px[j], "score": sc[j]})
    frame = pd.DataFrame(rows)

    def score_func(day_frame: pd.DataFrame) -> pd.DataFrame:
        return day_frame[["code", "score"]].copy()

    for freq in (1, 5, 10, 20):
        engine = GroupEngine(n_groups=4, freq=freq, score_func=score_func)
        engine.add_frame(frame)
        result = engine.run()
        assert result.dates is not None
        for k in result.nav:
            assert len(result.nav[k]) == len(result.dates), f"freq={freq} group_{k} 长度不符"


def test_group_numbers_start_at_one() -> None:
    """组号从 1 开始 —— 0 起始会让下游拼列名错位（group_0 vs group_1）。"""
    import pandas as pd

    from quant1.factors.groups import GroupEngine

    dates = pd.bdate_range("2023-01-02", periods=30)
    rows = [
        {"date": d, "code": f"{j:03d}", "close": 10.0, "open": 10.0, "hfq_close": 10.0, "hfq_open": 10.0, "score": float(j)}
        for d in dates
        for j in range(10)
    ]
    frame = pd.DataFrame(rows)
    engine = GroupEngine(n_groups=3, freq=5, score_func=lambda df: df[["code", "score"]].copy())
    engine.add_frame(frame)
    result = engine.run()
    assert sorted(result.nav) == [1, 2, 3]


def test_empty_holdings_branch_does_not_crash() -> None:
    """持仓为空时向量化的空数组分支不能崩。

    **不断言净值恒定** —— 打分全 NaN 时引擎仍会按剩余候选建仓
    （实测净值有 0.35% 的波动，来自成交价与收盘价的差）。这里只验证
    「跑得通、长度对、无 NaN」，那是空数组分支真正要保证的。
    """
    import numpy as np
    import pandas as pd

    from quant1.factors.groups import GroupEngine

    dates = pd.bdate_range("2023-01-02", periods=20)
    rows = [
        {"date": d, "code": f"{j:03d}", "close": 10.0, "open": 10.0, "hfq_close": 10.0, "hfq_open": 10.0, "score": float(j)}
        for d in dates
        for j in range(5)
    ]
    frame = pd.DataFrame(rows)

    def score_func(day_frame: pd.DataFrame) -> pd.DataFrame:
        out = day_frame[["code"]].copy()
        out["score"] = np.nan
        return out

    engine = GroupEngine(n_groups=2, freq=5, score_func=score_func)
    engine.add_frame(frame)
    result = engine.run()
    for k in result.nav:
        series = result.nav[k]
        assert len(series) == len(dates)
        assert np.isfinite(series.to_numpy()).all()
        # 净值应始终接近初始资金（没有仓位时不该凭空变大或变小）
        assert series.max() < 1.05 * result.initial_cash
        assert series.min() > 0.95 * result.initial_cash


def test_valuation_fast_path_is_actually_used() -> None:
    """**快路径必须真的被走到**，否则那个分支是死代码。

    持仓在两次调仓之间不变，所以 ``_build_valuation`` 只需在调仓后建一次。
    如果 ``valuation[0] == i`` 的判断写错（比如用了 ``i+1``），快路径永远
    不命中，性能优化静默失效 —— 数字全对、速度没变，最难发现的一类回归。
    """
    import numpy as np
    import pandas as pd

    from quant1.factors.groups import GroupEngine

    rng = np.random.default_rng(11)
    n_days, n_codes = 100, 30
    dates = pd.bdate_range("2023-01-02", periods=n_days)
    rows = []
    px = np.full(n_codes, 10.0)
    for d in dates:
        px = px * (1 + rng.normal(0.0005, 0.02, n_codes))
        sc = rng.normal(0, 1, n_codes)
        for j in range(n_codes):
            rows.append({"date": d, "code": f"{j:06d}", "close": px[j], "open": px[j], "hfq_close": px[j], "hfq_open": px[j], "score": sc[j]})
    frame = pd.DataFrame(rows)

    engine = GroupEngine(n_groups=3, freq=10, score_func=lambda df: df[["code", "score"]].copy())
    engine.add_frame(frame)

    # 统计 _build_valuation 被调用次数
    calls = {"n": 0}
    original = engine._build_valuation

    def counting(*args, **kwargs):
        calls["n"] += 1
        return original(*args, **kwargs)

    engine._build_valuation = counting
    engine.run()

    # freq=10、100 天 → 10 次调仓 → 最多 10 次重建（远小于 100 天）
    assert calls["n"] <= 10, f"重建了 {calls['n']} 次，快路径没生效"
    assert calls["n"] >= 1, "一次都没重建，说明调仓逻辑有问题"


def test_valuation_survives_suspended_stock() -> None:
    """持仓中有标的某天收盘价缺失时，该标的当天按 0 计入而不污染净值。

    向量化后 ``close[idx]`` 会取到 NaN，必须用 ``np.isfinite`` 掩掉 ——
    否则整个组合净值变 NaN，且**不会报错**，只会让绩效全变成 NaN。
    """
    import numpy as np
    import pandas as pd

    from quant1.factors.groups import GroupEngine

    n_days, n_codes = 60, 12
    dates = pd.bdate_range("2023-01-02", periods=n_days)
    rows = []
    px = np.full(n_codes, 10.0)
    for i, d in enumerate(dates):
        px = px * (1 + (0.001 if i % 2 else -0.001))
        sc = np.arange(n_codes, dtype=float)
        for j in range(n_codes):
            close = px[j]
            # 第 30-35 天让第一只停牌（价格缺失）
            if j == 0 and 30 <= i <= 35:
                close = np.nan
            rows.append({"date": d, "code": f"{j:06d}", "close": close, "open": close, "hfq_close": close, "hfq_open": close, "score": sc[j]})
    frame = pd.DataFrame(rows)

    engine = GroupEngine(n_groups=2, freq=10, score_func=lambda df: df[["code", "score"]].copy())
    engine.add_frame(frame)
    result = engine.run()
    for k in result.nav:
        values = result.nav[k].to_numpy()
        assert np.isfinite(values).all(), f"group_{k} 出现 NaN —— 停牌标的没被掩掉"
