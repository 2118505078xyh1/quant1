"""运行清单 —— 让每次回测都能被完整复现与追溯。

学自 qlib 的 ``experiment`` 记录：**结果文件本身不够**。一年后看到
``DMA(2,23).png`` 时，没人知道它用的是哪版代码、哪段数据、哪组参数。
本模块把这些问题固化成一个 ``*.manifest.json``：

* 代码版本（git commit / 分支 / 是否有未提交修改）；
* 运行环境（Python / 平台）；
* 策略参数与标的；
* 数据区间与结果指纹；
* 绩效指标；
* 产物文件名。

设计原则
--------
**只做记录，不参与计算。** 写清单失败不能影响回测落盘；所有字段都经过
``_jsonable`` 清洗，``NaN`` 写成 ``null``（``json.dump`` 默认会写出非法
的 ``NaN``，下游 ``json.loads`` 能读但其它语言读不了）。
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover
    from quant1.strategy.runner import BacktestResult

#: 清单格式版本。字段增删时递增，便于下游判断兼容性。
MANIFEST_VERSION = 1

#: 仓库根目录（``quant1/strategy/manifest.py`` -> 项目根）。
_REPO_ROOT = Path(__file__).resolve().parents[2]


def _jsonable(value: Any) -> Any:
    """把任意值转成可被标准 JSON 序列化的对象。

    Args:
        value: 任意 Python / numpy / pandas 标量或容器。

    Returns:
        Any: 只含 ``dict``/``list``/``str``/``int``/``float``/``bool``/``None``。

    Note:
        **非有限浮点转 ``None``。** ``json.dumps(float("nan"))`` 默认输出
        ``NaN`` —— Python 自己能读回来，但标准 JSON 解析器会报错。清单是
        跨语言产物，必须符合标准。
    """
    import numpy as np
    import pandas as pd

    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(v) for v in value]
    if value is pd.NaT:
        return None
    if isinstance(value, (datetime, pd.Timestamp)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return [_jsonable(v) for v in value.tolist()]
    return str(value)


def git_state(root: Path | None = None) -> dict[str, Any]:
    """读取当前仓库的 git 状态。

    Args:
        root: 仓库根目录；``None`` 用项目根。

    Returns:
        dict: ``{"commit": str|None, "branch": str|None, "dirty": bool|None}``。

    Note:
        不在 git 仓库、没装 git、或命令超时都返回 ``None`` 字段而**不抛异常**
        —— 清单是附加信息，不能因为它让回测失败。
    """
    base = Path(root) if root is not None else _REPO_ROOT

    def _run(*args: str) -> str | None:
        try:
            out = subprocess.run(
                ["git", "-C", str(base), *args],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return out.stdout.strip() if out.returncode == 0 else None

    commit = _run("rev-parse", "HEAD")
    branch = _run("rev-parse", "--abbrev-ref", "HEAD")
    status = _run("status", "--porcelain")
    return {
        "commit": commit,
        "branch": branch,
        "dirty": None if status is None else bool(status),
    }


def result_fingerprint(result: BacktestResult) -> str | None:
    """对净值表做稳定指纹（用于判断两次回测是否逐位相同）。

    Args:
        result: 回测结果。

    Returns:
        str | None: SHA-256 十六进制串；净值表为空时 ``None``。
    """
    import pandas as pd

    frame = result.value_df
    if frame is None or frame.empty:
        return None
    hashed = pd.util.hash_pandas_object(frame, index=True).to_numpy()
    return hashlib.sha256(hashed.tobytes()).hexdigest()


def build_manifest(result: BacktestResult, artifacts: dict[str, str] | None = None, root: Path | None = None) -> dict[str, Any]:
    """构造运行清单。

    Args:
        result: :func:`quant1.strategy.runner.run_backtest` 的返回值。
        artifacts: ``{产物类型: 文件名}``，如 ``{"png": "DMA.png"}``。
        root: git 仓库根目录；``None`` 用项目根。

    Returns:
        dict: 可直接 ``json.dump`` 的清单。

    Note:
        ``trade_df`` 可能为空或来自不同策略入口，因此交易统计全部用
        ``if column in frame.columns`` 保护，不假定列完整。
    """
    value_df = result.value_df
    trade_df = result.trade_df

    data: dict[str, Any] = {"n_rows": int(len(value_df)) if value_df is not None else 0}
    if value_df is not None and not value_df.empty:
        index = value_df.index
        data["start"] = _jsonable(index[0])
        data["end"] = _jsonable(index[-1])

    trades: dict[str, Any] = {}
    if trade_df is not None and not trade_df.empty:
        trades["n_rows"] = int(len(trade_df))
        for column in ("commission", "impact"):
            if column in trade_df.columns:
                trades[f"total_{column}"] = float(trade_df[column].fillna(0.0).sum())

    return {
        "manifest_version": MANIFEST_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "strategy": {
            "name": result.strategy_name,
            "code": result.code,
            "bench": result.bench,
            "params": _jsonable(result.params or {}),
        },
        "metrics": _jsonable(result.metrics or {}),
        "data": data,
        "trades": trades,
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "git": git_state(root),
        },
        "result_fingerprint": result_fingerprint(result),
        "artifacts": _jsonable(artifacts or {}),
    }


def write_manifest(result: BacktestResult, path: Path | str, artifacts: dict[str, str] | None = None, root: Path | None = None) -> Path:
    """把运行清单写到 ``path``（``*.manifest.json``）。

    Args:
        result: 回测结果。
        path: 目标文件路径。
        artifacts: 产物文件名映射。
        root: git 仓库根目录。

    Returns:
        Path: 实际写入的路径。

    Note:
        写入用 ``allow_nan=False`` 再兜一层保险 —— 即使 :func:`_jsonable`
        漏了某个非有限值，也宁可在这里报错，不要产出非法 JSON。
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = build_manifest(result, artifacts=artifacts, root=root)
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return target


__all__ = ["MANIFEST_VERSION", "build_manifest", "git_state", "result_fingerprint", "write_manifest"]
