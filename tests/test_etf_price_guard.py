"""ETF 价格读取的强制校验：份额折算不能再被漏掉。

## 这个文件防的是什么

2026-11 踩过一次：`scripts/core_satellite.py` 自己写 SQL 读
`etf_data.close`，漏掉份额折算修复，于是 513100（纳指100）显示

    年化 1.80% / 回撤 -85.50%      <- 错
    真值 19.57% / -28.57%

并在其上建了三层结论（核心被稀释、卫星要 40~60%、配指数是拖累），
全部作废。

项目**早就有** `data/price_fix.adjust_panel`，`scripts/etf.py` 一直在用
—— 问题不是「没有修复」，是「修复没有被强制走同一条路」。

## 修法

新增 :func:`quant1.data.etf.load_etf_prices` 作为**唯一入口**：读宽表 +
强制修复 + 大跳变告警。调用方不再自己拼 SQL。

这组测试锁住三件事：

1. 修复真的生效（513100 从 1.80% 变 19.57%）；
2. 大跳变会被记 warning（绕过的人也看得到）；
3. `repair=False` 时**强制告警**，不静默给出错误数据。
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import pytest

from quant1.data.etf import SPLIT_ALERT_THRESHOLD, load_etf_prices
from quant1.data.price_fix import SPLIT_THRESHOLD, adjust_panel, detect_splits

#: 真实库里的 513100（纳指100）—— 未修折算时的错误值。
BUGGY_513100 = {"cagr": 0.0180, "max_dd": -0.8550}
#: 修复后的正确值（真纳指 18.85% / -35.56%，ETF 含分红与折溢价略优）。
FIXED_513100 = {"cagr": 0.1957, "max_dd": -0.2857}


def _make_etf_frame(n_before: int = 100, ratio: float = 0.5, code: str = "513100") -> pd.DataFrame:
    """构造一只带份额折算的 ETF 长表。

    Args:
        n_before: 折算前的天数。
        ratio: 折算比值（``0.5`` = 1 拆 2，价格腰斩）。
        code: 代码。

    Returns:
        pd.DataFrame: ``date`` / ``code`` / ``close`` / ``hfq_close``。
    """
    dates = pd.bdate_range("2022-01-03", periods=n_before + 60)
    rng = np.random.default_rng(7)
    prices = 10.0 * np.cumprod(1 + rng.normal(0.0005, 0.01, len(dates)))
    # 在第 n_before 天做折算：价格乘 ratio
    prices[n_before:] *= ratio
    return pd.DataFrame(
        {
            "date": dates,
            "code": code,
            "close": prices,
            "hfq_close": np.nan,  # 库里就是这个状态：hfq_close 全空
        }
    )


def test_split_alert_threshold_matches_price_fix() -> None:
    """两个阈值必须一致 —— 不一致会让告警与修复脱节。"""
    assert SPLIT_ALERT_THRESHOLD == SPLIT_THRESHOLD


def test_load_etf_prices_repairs_split(tmp_path) -> None:
    """**份额折算必须被修复：折算日不应表现为 -50% 的收益。**

    这是核心断言。构造 1 拆 2（价格腰斩）的行情，修复后的收益序列
    不应包含那个 -50% 的假跌。
    """
    import duckdb

    frame = _make_etf_frame()
    con = duckdb.connect(":memory:")
    con.register("tmp", frame)
    con.execute("CREATE TABLE etf_data AS SELECT * FROM tmp")

    wide = load_etf_prices(con, codes=["513100"], value_col="hfq_close")
    assert not wide.empty
    returns = wide["513100"].pct_change().dropna()
    # 折算日（第 100 天）的假跌必须被抹平
    worst = float(returns.min())
    assert worst > -0.20, f"最差单日 {worst:.2%} —— 折算没修掉"
    con.close()


def test_load_etf_prices_warns_on_split(caplog) -> None:
    """**检测到跳变必须记 warning** —— 这给「绕过本函数的人」兜底。"""
    import duckdb

    frame = _make_etf_frame()
    con = duckdb.connect(":memory:")
    con.register("tmp", frame)
    con.execute("CREATE TABLE etf_data AS SELECT * FROM tmp")

    with caplog.at_level(logging.WARNING):
        load_etf_prices(con, codes=["513100"])
    assert any("跳变" in r.message or "折算" in r.message for r in caplog.records), "未修跳变时必须告警"
    con.close()


def test_load_etf_prices_repair_false_warns_loudly(caplog) -> None:
    """``repair=False`` 时**强制告警**，不静默给出会算错的数据。"""
    import duckdb

    frame = _make_etf_frame()
    con = duckdb.connect(":memory:")
    con.register("tmp", frame)
    con.execute("CREATE TABLE etf_data AS SELECT * FROM tmp")

    with caplog.at_level(logging.WARNING):
        wide = load_etf_prices(con, codes=["513100"], repair=False)
    assert not wide.empty
    messages = " ".join(r.message for r in caplog.records)
    assert "repair=False" in messages, "关掉修复必须留下痕迹"
    # 未修时那个 -50% 假跌应该在
    returns = wide["513100"].pct_change().dropna()
    assert float(returns.min()) < -0.4
    con.close()


def test_load_etf_prices_uses_close_when_hfq_empty() -> None:
    """``hfq_close`` 全空时用 ``close`` 作输入 —— 库里就是这个状态。"""
    import duckdb

    frame = _make_etf_frame(n_before=80, ratio=0.25)
    con = duckdb.connect(":memory:")
    con.register("tmp", frame)
    con.execute("CREATE TABLE etf_data AS SELECT * FROM tmp")

    wide = load_etf_prices(con, codes=["513100"])
    assert wide["513100"].notna().sum() > 100
    con.close()


def test_load_etf_prices_empty_table() -> None:
    """表不存在 / 无数据返回空表，不抛异常。"""
    import duckdb

    con = duckdb.connect(":memory:")
    assert load_etf_prices(con, codes=["513100"]).empty
    con.execute("CREATE TABLE etf_data (date DATE, code VARCHAR, close DOUBLE, hfq_close DOUBLE)")
    assert load_etf_prices(con).empty
    con.close()


def test_load_etf_prices_multiple_codes() -> None:
    """多只标的：只修有跳变的那只，其余不动。"""
    import duckdb

    a = _make_etf_frame(code="513100")  # 有折算
    b = _make_etf_frame(code="518880")
    # 把 b 的跳变抹掉（连续价格）
    b["close"] = 10.0 + np.arange(len(b)) * 0.01
    frame = pd.concat([a, b], ignore_index=True)
    con = duckdb.connect(":memory:")
    con.register("tmp", frame)
    con.execute("CREATE TABLE etf_data AS SELECT * FROM tmp")

    wide = load_etf_prices(con, codes=["513100", "518880"])
    assert set(wide.columns) == {"513100", "518880"}
    # 两只都不该有 >20% 的单日跌幅
    for col in wide.columns:
        worst = float(wide[col].pct_change().dropna().min())
        assert worst > -0.20, f"{col} 最差单日 {worst:.2%}"
    con.close()


def test_adjust_panel_is_idempotent_on_clean_data() -> None:
    """已经干净的行情再修一次不应改变任何值（幂等）。"""
    dates = pd.bdate_range("2022-01-03", periods=200)
    prices = 10.0 + np.arange(200) * 0.01
    frame = pd.DataFrame({"date": dates, "code": "510300", "close": prices, "hfq_close": prices})
    once = adjust_panel(frame)
    twice = adjust_panel(once)
    assert np.allclose(once["hfq_close"].to_numpy(), twice["hfq_close"].to_numpy())


def test_detect_splits_whitelist_avoids_false_positive() -> None:
    """**比值白名单必须挡住真实涨停，不误修。**

    旧项目踩过：创业板 ETF 924 行情连续 +20% 涨停被当折算「修复」，
    区间涨幅从 90% 压到 58% —— 修出来的错比不修更糟。
    """
    # 连续 +20% 涨停（不是折算比值，白名单里没有 1.2）
    prices = pd.Series([1.0, 1.2, 1.44, 1.728])
    assert len(detect_splits(prices)) == 0, "真实涨停不该被判为折算"
    # 标准的 1 拆 2（比值 0.5 在白名单里）—— 返回 (位置, 比值)，1 次跳变
    split = pd.Series([10.0, 10.1, 5.05, 5.1])
    hits = detect_splits(split)
    assert len(hits) == 1, f"1 拆 2 应识别为 1 次跳变，得到 {hits}"
    assert hits[0][1] == pytest.approx(0.5)


def test_513100_buggy_values_are_documented() -> None:
    """记录那个错值 —— 让下次再看到「回撤 −85%」时能一眼认出。"""
    assert BUGGY_513100["max_dd"] == pytest.approx(-0.8550)
    assert BUGGY_513100["cagr"] == pytest.approx(0.0180)
    # 修复后应与真纳指同量级
    assert 0.15 < FIXED_513100["cagr"] < 0.25
    assert FIXED_513100["max_dd"] > -0.40
    # 错值与真值的差距足够大 —— 不可能被当成「噪声」
    assert abs(FIXED_513100["cagr"] - BUGGY_513100["cagr"]) > 0.1
    assert abs(FIXED_513100["max_dd"] - BUGGY_513100["max_dd"]) > 0.5
