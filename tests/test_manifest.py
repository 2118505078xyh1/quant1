"""运行清单（manifest）测试。

清单的价值不在「多一个 json 文件」，而在**一年后还能回答**：
这版结果用的是哪段代码、哪组参数、哪段数据、有没有未提交修改。
"""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from quant1.strategy.manifest import build_manifest, git_state, result_fingerprint, write_manifest
from quant1.strategy.runner import BacktestResult


def _result(tmp_path=None) -> BacktestResult:
    dates = pd.date_range("2020-01-01", periods=5)
    value_df = pd.DataFrame(
        {"strategy_value": [1.0, 1.01, 1.02, 1.01, 1.03], "hold_value": [1.0, 1.0, 1.01, 1.0, 1.02]},
        index=dates,
    )
    trade_df = pd.DataFrame(
        {
            "date": [dates[1], dates[3]],
            "action": ["buy", "sell"],
            "size": [100, 100],
            "price": [10.0, 10.5],
            "commission": [1.0, 1.0],
            "impact": [0.2, 0.3],
            "pnl": [np.nan, 48.0],
        }
    )
    return BacktestResult(
        value_df=value_df,
        trade_df=trade_df,
        metrics={"strategy_cagr": 0.1, "strategy_sharpe": np.nan, "n": np.int64(5)},
        bench_series=None,
        strategy_name="TEST@999999",
        code="999999",
        params={"short": np.int64(2), "long": 23, "threshold": float("inf"), "missing": pd.NaT},
        initial_cash=100_000.0,
        cost={"name": "万一免五", "buy": 0.0001, "sell": 0.0006, "impact_coeff": 0.0},
    )


def test_manifest_contains_reproducibility_fields() -> None:
    """代码版本、参数、数据区间、指标、指纹、产物都在。"""
    payload = build_manifest(_result(), artifacts={"png": "TEST.png"})

    assert payload["manifest_version"] == 2
    assert payload["strategy"]["name"] == "TEST@999999"
    assert payload["strategy"]["code"] == "999999"
    assert payload["strategy"]["params"]["short"] == 2
    assert payload["execution"]["initial_cash"] == 100_000.0
    assert payload["execution"]["cost"]["impact_coeff"] == 0.0
    assert payload["execution"]["cost"]["sell"] == pytest.approx(0.0006)
    assert payload["data"]["start"] == "2020-01-01T00:00:00"
    assert payload["data"]["end"] == "2020-01-05T00:00:00"
    assert payload["data"]["n_rows"] == 5
    assert payload["trades"]["n_rows"] == 2
    assert payload["trades"]["total_commission"] == 2.0
    assert payload["trades"]["total_impact"] == 0.5
    assert payload["artifacts"]["png"] == "TEST.png"
    assert payload["result_fingerprint"]
    assert set(payload["environment"]["git"]) == {"commit", "branch", "dirty"}


def test_manifest_is_standard_json() -> None:
    """**NaN / inf 必须变成 null**，不能写出非法 JSON。"""
    payload = build_manifest(_result())
    text = json.dumps(payload, ensure_ascii=False, allow_nan=False)
    loaded = json.loads(text)
    assert loaded["metrics"]["strategy_sharpe"] is None
    assert loaded["strategy"]["params"]["threshold"] is None
    assert loaded["strategy"]["params"]["missing"] is None
    assert loaded["metrics"]["n"] == 5


def test_fingerprint_is_stable_and_changes_with_data() -> None:
    """同一个结果指纹稳定；净值改一个点指纹就变。"""
    a = _result()
    b = _result()
    assert result_fingerprint(a) == result_fingerprint(b)

    b.value_df.iloc[2, 0] *= 1.0001
    assert result_fingerprint(a) != result_fingerprint(b)


def test_write_manifest_roundtrips(tmp_path) -> None:
    """写入的文件能被标准 JSON 读回。"""
    path = write_manifest(_result(), tmp_path / "run.manifest.json")
    assert path.exists()
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["strategy"]["name"] == "TEST@999999"


def test_git_state_never_raises() -> None:
    """不在仓库里也不能抛异常 —— 清单是附加信息。"""
    state = git_state()
    assert set(state) == {"commit", "branch", "dirty"}


# ===========================================================================
# 清单的可信度
# ===========================================================================


def test_fingerprint_detects_tiny_change() -> None:
    """**指纹对 1e-6 的净值变化也必须敏感。**

    这是清单的核心用途：判断「两次回测是否逐位相同」。如果指纹用
    ``round`` 或低精度哈希，一个微小但真实的 bug 会漏过去 ——
    而那正是最需要发现的一类差异（价格精度、复权口径）。
    """
    a = _result()
    b = _result()
    b.value_df.iloc[0, 0] += 1e-6
    assert result_fingerprint(a) != result_fingerprint(b)


def test_fingerprint_covers_both_columns() -> None:
    """两列都参与指纹 —— 只哈希策略净值会漏掉基准变化。"""
    a = _result()
    b = _result()
    b.value_df.iloc[0, 1] += 1e-6  # 只改第二列（hold_value）
    assert result_fingerprint(a) != result_fingerprint(b)


def test_fingerprint_empty_returns_none() -> None:
    """空净值表返回 ``None``，不抛异常也不返回哈希空串。"""
    result = _result()
    result.value_df = pd.DataFrame()
    assert result_fingerprint(result) is None


def test_build_manifest_does_not_mutate_result() -> None:
    """**清单只读，不能改动回测结果。**

    清单是附加产物；若它顺手改了 ``result.params`` 或扣了净值，
    会导致「同一份结果写两次清单，第二次指标变了」这种极难排查的 bug。
    """
    result = _result()
    before_value = result.value_df.copy()
    before_params = dict(result.params)
    before_metrics = dict(result.metrics)

    build_manifest(result, artifacts={"png": "x.png"})
    build_manifest(result)

    pd.testing.assert_frame_equal(result.value_df, before_value)
    assert result.params == before_params
    assert result.metrics == before_metrics


def test_manifest_handles_missing_trade_columns() -> None:
    """交易表列不全时只统计存在的列，不抛 KeyError。

    不同策略入口产出的 ``trade_df`` 列不一致，清单不该因此失败。
    """
    result = _result()
    result.trade_df = pd.DataFrame({"date": [pd.Timestamp("2020-01-02")], "action": ["buy"]})
    payload = build_manifest(result)
    assert payload["trades"]["n_rows"] == 1
    assert "total_commission" not in payload["trades"]


def test_manifest_empty_trades() -> None:
    """空交易表 → ``trades`` 为空字典，不写 ``n_rows: 0``。"""
    result = _result()
    result.trade_df = pd.DataFrame()
    assert build_manifest(result)["trades"] == {}


def test_manifest_created_at_is_utc() -> None:
    """``created_at`` 带时区信息 —— 跨时区复现时不能有歧义。"""
    from datetime import datetime

    created = build_manifest(_result())["created_at"]
    parsed = datetime.fromisoformat(created)
    assert parsed.tzinfo is not None
    assert parsed.utcoffset().total_seconds() == 0


# ===========================================================================
# 容量块：base_capital 必须与成交记录同源
# ===========================================================================


def test_capacity_block_uses_result_initial_cash() -> None:
    """容量块用 ``result.initial_cash``，不用成交额推断。"""
    from quant1.strategy.manifest import _capacity_block

    result = _result()
    result.initial_cash = 50_000.0
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=6),
            "code": ["999999"] * 6,
            "action": ["buy", "sell"] * 3,
            "size": [1000] * 6,
            "price": [50.0] * 6,
            "commission": [5.0] * 6,
            "impact": [0.0] * 6,
            "day_turnover": [5e7] * 6,
        }
    )
    block = _capacity_block(frame, initial_cash=result.initial_cash)
    assert block is not None
    assert block["base_capital"] == 50_000.0


def test_capacity_block_absent_without_turnover() -> None:
    """没有成交额数据时返回 ``None``，不给出假的容量结论。

    旧回测没采集 ``day_turnover``（全是 0）。此时容量模型会把所有成交
    丢弃，只剩空集 —— 如果继续算下去，「上限」会是 ``inf``，
    看起来像「无限容量」。
    """
    from quant1.strategy.manifest import _capacity_block

    frame = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=2),
            "code": ["999999"] * 2,
            "action": ["buy", "sell"],
            "size": [100, 100],
            "price": [10.0, 10.0],
            "day_turnover": [0.0, 0.0],
        }
    )
    assert _capacity_block(frame, initial_cash=50_000) is None


def test_capacity_block_absent_on_empty_trades() -> None:
    """空交易表 → 无容量块。"""
    from quant1.strategy.manifest import _capacity_block

    assert _capacity_block(pd.DataFrame(), initial_cash=50_000) is None
    assert _capacity_block(None, initial_cash=50_000) is None


def test_capacity_base_capital_and_trades_must_match() -> None:
    """**基准资金与成交额必须同源 —— 混用会让结论差 90 倍。**

    这条测试是这个模块最重要的回归保护。容量模型按「资金放大 k 倍 →
    参与率放大 k 倍」外推，所以 ``base_capital`` 必须是产生这些成交
    记录的那个资金。实测同一个策略：

    * 5 万跑的成交（单笔 5 万）+ 5 万基准 → 参与率 0.15%，上限 **576 万**；
    * 100 万跑的成交（单笔 102 万）+ 5 万基准 → 参与率 3.01%，上限 6.4 万。
    """
    from quant1.core.types import OrderSide, Trade
    from quant1.metrics.capacity import CapacityModel

    def make(capital: float, per_trade: float) -> list[Trade]:
        """模拟「资金 capital 跑出来」的成交，单笔成交额 ``per_trade``。

        同源时单笔成交额应为资金的固定比例（这里取 1 倍 = 满仓进出）。
        """
        return [
            Trade(
                date=pd.Timestamp("2020-01-01") + pd.Timedelta(days=i * 30),
                code="999999",
                side=OrderSide.BUY,
                shares=100,
                price=per_trade / 100,
                amount=per_trade,
                commission=per_trade * 1e-4,
                day_turnover=5e7,
            )
            for i in range(24)
        ]

    # 同源：5 万资金配 5 万单笔；100 万资金配 100 万单笔
    small = CapacityModel.from_trades(make(50_000, 50_000), base_capital=50_000, impact_coeff=0.1)
    big = CapacityModel.from_trades(make(1_000_000, 1_000_000), base_capital=1_000_000, impact_coeff=0.1)
    # ``max_participation`` 只由「单笔成交额 / 当日成交额」决定，与
    # ``base_capital`` 无关。同源时 5 万配 5 万 = 0.1%，100 万配 100 万 = 2%
    # —— 这是**应该**的差别，因为大资金本来就吃掉更大的比例。
    assert small.max_participation == pytest.approx(50_000 / 5e7)
    assert big.max_participation == pytest.approx(1_000_000 / 5e7)

    # **真正该一致的是「在自身基准资金下的拖累」。** 小资金几乎无冲击，
    # 大资金冲击更贵 —— 这才是规模的真实代价。
    assert small.drag(50_000) < big.drag(1_000_000)

    # **混用的代价不是 20 倍，而是 8000 倍。**
    #
    # 100 万的成交记录 + 5 万基准，错在两层同时放大：
    #   ① 成交额是 100 万的 → ``impact_weight`` 是 5 万版本的 20² = 400 倍
    #      （参与率进平方）；
    #   ② 分母 ``base_capital`` 却按 5 万算 → 再乘 20 倍。
    # 合计 400 × 20 = **8000 倍**。
    #
    # 实测：small.drag(5万) = 1.27e-6，mismatched.drag(5万) = 1.02e-2。
    mismatched = CapacityModel.from_trades(make(1_000_000, 1_000_000), base_capital=50_000, impact_coeff=0.1)
    assert mismatched.drag(50_000) == pytest.approx(small.drag(50_000) * 8000, rel=1e-6)
    # 容量上限只差 **sqrt(8000) = 89.4 倍** —— ``capital_for_drag`` 对拖累
    # 取平方根（``drag ∝ capital²`` 的反函数），所以 8000 倍的开方是 89.4。
    assert mismatched.capital_for_drag(0.005) == pytest.approx(small.capital_for_drag(0.005) / math.sqrt(8000), rel=1e-6)


def test_capacity_drag_at_capital_has_multiple_scales() -> None:
    """容量块要给出多个资金刻度的拖累 —— 单看「上限」不够。

    「上限」对 ``base_capital`` 是线性的，读者需要能对号入座的具体数字。
    """
    from quant1.strategy.manifest import _capacity_block

    frame = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=24),
            "code": ["999999"] * 24,
            "action": ["buy"] * 24,
            "size": [100] * 24,
            "price": [500.0] * 24,
            "commission": [5.0] * 24,
            "impact": [0.0] * 24,
            "day_turnover": [5e7] * 24,
        }
    )
    block = _capacity_block(frame, initial_cash=50_000)
    assert block is not None
    assert set(block["drag_at_capital"]) == {"50000", "500000", "5000000"}
    # 拖累随资金单调递增
    values = [block["drag_at_capital"][k] for k in ("50000", "500000", "5000000")]
    assert values == sorted(values)


def test_capacity_block_is_standard_json() -> None:
    """容量块里的 ``inf`` 必须变 ``null``，否则清单不是合法 JSON。"""
    from quant1.strategy.manifest import _capacity_block

    frame = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=24),
            "code": ["999999"] * 24,
            "action": ["buy"] * 24,
            "size": [100] * 24,
            "price": [500.0] * 24,
            "commission": [5.0] * 24,
            "impact": [0.0] * 24,
            "day_turnover": [5e7] * 24,
        }
    )
    block = _capacity_block(frame, initial_cash=50_000)
    json.dumps(block, allow_nan=False)  # 不抛异常即合法
