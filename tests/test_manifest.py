"""运行清单（manifest）测试。

清单的价值不在「多一个 json 文件」，而在**一年后还能回答**：
这版结果用的是哪段代码、哪组参数、哪段数据、有没有未提交修改。
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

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
    )


def test_manifest_contains_reproducibility_fields() -> None:
    """代码版本、参数、数据区间、指标、指纹、产物都在。"""
    payload = build_manifest(_result(), artifacts={"png": "TEST.png"})

    assert payload["manifest_version"] == 1
    assert payload["strategy"]["name"] == "TEST@999999"
    assert payload["strategy"]["code"] == "999999"
    assert payload["strategy"]["params"]["short"] == 2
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
