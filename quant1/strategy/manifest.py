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
import logging
import math
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover
    from quant1.strategy.runner import BacktestResult

logger = logging.getLogger(__name__)

#: 清单格式版本。字段增删时递增，便于下游判断兼容性。
#: * 1 —— 初始版本
#: * 2 —— 增加 ``execution``（初始资金、成本假设）
MANIFEST_VERSION = 2

#: 无法推断基准资金时的兜底（项目默认回测资金）。
DEFAULT_CAPACITY_CAPITAL = 50_000.0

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


def _capacity_block(trade_df: Any, initial_cash: float | None = None) -> dict[str, Any] | None:
    """从成交记录估算容量曲线（把「这个策略能做多大」写进清单）。

    Args:
        trade_df: ``BacktestResult.trade_df``。
        initial_cash: 基准回测的初始资金；``None`` 时从成交额推断。

    Returns:
        dict | None: 容量摘要；数据不足（无成交额）时 ``None``。

    Note:
        **这是估算，不是成交模拟。** 它假设资金放大后仍买卖同一批标的、
        同样的权重，且冲击不改变选股决策。详见
        :mod:`quant1.metrics.capacity`。

        **``initial_cash`` 必须是产生这些成交记录的那个资金。** 容量模型
        按「资金放大 ``k`` 倍 → 参与率放大 ``k`` 倍」外推，所以基准资金与
        成交额**必须同源**。实测混用的后果：

        * 100 万跑的成交（单笔 102 万）+ 5 万基准 → 参与率虚高 20 倍，
          算出上限 **6.4 万**（结论「已顶格」）；
        * 5 万跑的成交（单笔 5 万）+ 5 万基准 → 参与率 0.15%，
          算出上限 **576 万**（结论「绰绰有余」）。

        同一个策略、同一段行情，**结论差 90 倍**。这也是为什么
        ``_base_capital`` 的兜底（用单笔最大成交额）虽然粗糙，
        至少保证了同源。

        清单里只放**摘要**（最大参与率 + 几个刻度点），完整表应该由
        调用方按需生成 —— manifest 是给人读的，不是数据文件。
    """
    from quant1.core.types import OrderSide, Trade
    from quant1.metrics.capacity import CapacityModel

    if trade_df is None or trade_df.empty:
        return None
    required = {"date", "code", "action", "size", "price", "day_turnover"}
    if not required.issubset(trade_df.columns):
        return None
    if not (trade_df["day_turnover"] > 0).any():
        return None

    try:
        trades = [
            Trade(
                date=row.date,
                code=str(row.code),
                side=OrderSide(str(row.action)),
                shares=int(row.size),
                price=float(row.price),
                amount=float(row.price) * int(row.size),
                commission=float(getattr(row, "commission", 0.0)),
                impact=float(getattr(row, "impact", 0.0)),
                day_turnover=float(row.day_turnover),
            )
            for row in trade_df.itertuples(index=False)
        ]
        base = float(initial_cash) if initial_cash else _base_capital(trade_df)
        model = CapacityModel.from_trades(trades, base_capital=base, impact_coeff=0.1)
    except (ValueError, TypeError, KeyError) as exc:
        logger.warning("容量估算失败（%s），清单不含该块", exc)
        return None

    return {
        "base_capital": model.base_capital,
        "years": model.years,
        "n_trades": model.n_trades,
        "max_participation": _jsonable(model.max_participation),
        "mean_participation": _jsonable(model.mean_participation),
        # 三个常用阈值下的资金上限：拖累 0.5% / 1% / 2% 每年
        "capital_at_drag": {f"{d:.3f}": _jsonable(model.capital_for_drag(d)) for d in (0.005, 0.01, 0.02)},
        # **在几个具体资金规模上的年化拖累。** 这是给读者直接看的数字 ——
        # 光有「上限」不够，因为「上限」对 base_capital 是线性的：
        # 同一个策略用 5 万基准算出上限 6.4 万，用 100 万基准算出 572 万，
        # 差 26 倍。列出多个刻度后，读者能自己对号入座。
        "drag_at_capital": {f"{c:.0f}": _jsonable(model.drag(c)) for c in (50_000, 500_000, 5_000_000)},
    }


def _base_capital(trade_df: Any) -> float:
    """从成交记录反推基准资金。

    Args:
        trade_df: 成交表。

    Returns:
        float: 基准资金；无法推断时返回 :data:`DEFAULT_CAPACITY_CAPITAL`。

    Note:
        **这是最后的兜底，不是首选路径。** 真实初始资金在
        ``BacktestResult.initial_cash`` 上，:func:`_capacity_block` 优先用它。

        兜底用「单笔最大成交额」近似 —— 实测 601898 上它给出 **133 万**，
        而真实初始资金是 **5 万**，差 26 倍。容量上限对 ``base_capital`` 是
        线性关系，所以这个误差会让结论从「6.4 万就顶格」变成
        「883 万才顶格」—— **完全相反的可用性判断**。
    """
    try:
        gross = trade_df["price"].astype(float) * trade_df["size"].astype(float)
    except (KeyError, TypeError, ValueError):
        return DEFAULT_CAPACITY_CAPITAL
    peak = float(gross.max()) if len(gross) else 0.0
    return peak if peak > 0 else DEFAULT_CAPACITY_CAPITAL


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

    capacity = _capacity_block(trade_df, initial_cash=getattr(result, "initial_cash", None))

    return {
        "manifest_version": MANIFEST_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "strategy": {
            "name": result.strategy_name,
            "code": result.code,
            "bench": result.bench,
            "params": _jsonable(result.params or {}),
        },
        "execution": {
            "initial_cash": _jsonable(result.initial_cash),
            "cost": _jsonable(result.cost or {}),
        },
        "metrics": _jsonable(result.metrics or {}),
        "data": data,
        "trades": trades,
        "capacity": capacity,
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
