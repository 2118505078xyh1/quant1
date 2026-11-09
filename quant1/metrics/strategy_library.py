"""策略库：记录每个策略的夏普/年化/最大回撤，只保留综合最好的 N 个。

从旧项目 ``metrics/strategy_library.py``（403 行）迁移。

为什么需要它
------------
项目跑过几十种配置（因子池大小、分组数、权重方法、top 比例、资产配置比例…），
但结果散落在旧项目的 ``docs/history*.md`` 叙述里，**没有一张可排序的表**。于是：

* 无法回答「我试过的所有策略里，哪个最好」；
* 更危险的是**无法看出自己试了多少次** —— 而这正是多重检验的 m
  （见 :mod:`quant1.factors.multiple_testing`）。

本模块把每次回测结果落成一行，并**自动记录累计尝试次数**。

排序规则（综合分）
------------------
不用单一指标排序。用「夏普 + 卡玛 + 年化 − 回撤」的加权：

.. code-block:: text

    score = 0.45*sharpe/2 + 0.25*calmar/2 + 0.20*cagr/0.20 + 0.10*(1 - |maxdd|/0.40)

各项先夹到 [0, 1] 再加权（``cagr`` 以 20% 为满分线、``maxdd`` 以 40% 为满分线）。

**为什么不用纯夏普**：夏普对低频高波动策略有利，会把「一年涨 80%、其余年份
横盘」的策略排到前面；卡玛（CAGR/|MaxDD|）能惩罚这种形态。

三条铁律
--------
1. **入库门槛是硬过滤，不是排序偏好。** 排序会让「最不差的烂策略」也进库
   （比如 10 条全是 3% 年化），读者会误以为这就是全部成果。
2. **``total_attempts`` 只增不减**，即使策略被淘汰或同名被覆盖。这个数字是
   多重检验的 m —— 少记它会让后面所有「显著」判断偏松。
3. **``cherry_picked`` 的条目排到所有真实策略之后。** 「从 N 个组合里挑出来的
   最优」分数再高也不能占第一名，否则读者第一眼看到的是一组事前无法复现的
   配置。本项目已在挑分组数/挑组号/挑 top 比例上踩过三次，这是第四道防线。
"""

from __future__ import annotations

import json
import logging
import math
import os
from datetime import datetime
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover
    import pandas as pd

logger = logging.getLogger(__name__)

#: 默认保留的策略数。
KEEP_TOP_N = 10

#: 入库门槛（自动判定，不需要人问）。
#:
#: 四条同时满足才入库：
#:
#: * **夏普 ≥ 0.80** —— 夏普 < 0.8 的策略在扣掉摩擦后接近无风险利率，
#:   不值得占一个仓位槽位；
#: * **|最大回撤| ≤ 25%** —— 回撤超过 25% 时实盘中「被迫离场」的概率显著
#:   上升（本项目已多次验证回撤止损反而让回撤更大）；
#: * **年化 ≥ 5.0%** —— 低于此数不如买货币 ETF 躺着（511880 实测约 0.2%，
#:   但银行理财/国债逆回购可到 2%~3%，加上风险溢价要求 5%）；
#: * **样本 ≥ 250 个交易日**（约 1 年）—— 少于一年的结果不进库，否则
#:   「3 个月翻倍」这种也会被记下。
#:
#: 门槛故意设得比「能接受」严：**入库不等于推荐，只是「值得看一眼」**。
MIN_SHARPE = 0.80
MAX_DRAWDOWN = 0.25
MIN_CAGR = 0.05
MIN_DAYS = 250

#: 综合分权重：夏普 / 卡玛 / 年化 / 回撤。
SCORE_WEIGHTS = {"sharpe": 0.45, "calmar": 0.25, "cagr": 0.20, "drawdown": 0.10}

#: 年化满分线（用于归一化）。
CAGR_FULL = 0.20
#: 回撤满分线。
MAXDD_FULL = 0.40
#: 夏普满分线（A 股实测 > 1 已罕见）。
SHARPE_FULL = 2.0
#: 卡玛满分线。
CALMAR_FULL = 2.0

#: 拒绝日志保留条数上限（防止文件无限增长）。
REJECT_LOG_MAX = 200


def composite_score(cagr: float, sharpe: float, max_dd: float) -> float:
    """综合分：四项归一化后加权。

    Args:
        cagr: 年化收益（小数）。
        sharpe: 夏普。
        max_dd: 最大回撤（负数或正数都接受，取绝对值）。

    Returns:
        float: 0~1 的综合分；输入含 nan 时返回 ``nan``。

    Note:
        任一输入含 nan 就整体返回 nan，**不要**把 nan 当 0 加权 ——
        那等于给「算不出指标」的策略发了一张及格分。
    """
    if not all(math.isfinite(x) for x in (cagr, sharpe, max_dd)):
        return float("nan")
    dd = abs(float(max_dd))
    calmar = float(cagr) / dd if dd > 1e-9 else float("nan")
    parts = {
        "calmar": min(max(calmar / CALMAR_FULL, 0.0), 1.0) if math.isfinite(calmar) else 0.0,
        "sharpe": min(max(float(sharpe) / SHARPE_FULL, 0.0), 1.0),
        "cagr": min(max(float(cagr) / CAGR_FULL, 0.0), 1.0),
        "drawdown": min(max(1.0 - dd / MAXDD_FULL, 0.0), 1.0),
    }
    return float(sum(SCORE_WEIGHTS[k] * parts[k] for k in SCORE_WEIGHTS))


# 旧名保留（内部与外部脚本都在用）。
_score = composite_score


def default_root() -> str:
    """默认库目录。

    Returns:
        str: ``<repo>/outputs/strategy_library`` 的绝对路径（已创建）。
    """
    from quant1.data.database import DEFAULT_DATA_DIR

    base = os.path.join(os.path.dirname(os.path.abspath(DEFAULT_DATA_DIR)), "outputs", "strategy_library")
    os.makedirs(base, exist_ok=True)
    return base


def library_path(root: str | None = None) -> str:
    """策略库 JSON 路径。

    Args:
        root: 覆盖目录；``None`` 时用 :func:`default_root`。

    Returns:
        str: 绝对路径（所在目录已创建）。
    """
    base = root or default_root()
    os.makedirs(base, exist_ok=True)
    return os.path.join(base, "library.json")


def load_raw(path: str) -> dict[str, Any]:
    """读库；不存在或损坏时返回空库。

    Args:
        path: 库文件路径。

    Returns:
        dict: ``{"entries": [...], "total_attempts": int, ...}``。

    Note:
        损坏的库不该让调用方崩掉，但也**不能静默当作空库** —— 那会丢掉
        ``total_attempts``（多重检验的 m），后续所有显著性判断都会偏松。
        这里备份为 ``.bak`` 再重建，并在日志里报错。
    """
    if not os.path.exists(path):
        return {"entries": [], "total_attempts": 0}
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (json.JSONDecodeError, OSError) as exc:
        logger.error("策略库损坏(%s)，已备份为 .bak 并重建", exc)
        try:
            os.replace(path, path + ".bak")
        except OSError:
            pass
        return {"entries": [], "total_attempts": 0}
    data.setdefault("entries", [])
    data.setdefault("total_attempts", len(data["entries"]))
    return data


def save_raw(path: str, data: dict[str, Any]) -> None:
    """写库（先写临时文件再原子替换，避免写一半崩掉丢数据）。

    Args:
        path: 库文件路径。
        data: 完整库字典。
    """
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def qualifies(cagr: float, sharpe: float, max_dd: float, n_days: int | None = None) -> str | None:
    """判断一个策略是否够格入库。

    Args:
        cagr: 年化收益（小数）。
        sharpe: 夏普。
        max_dd: 最大回撤（负数或正数都接受）。
        n_days: 样本交易日数；``None`` 表示不检查。

    Returns:
        str | None: ``None`` 表示合格；否则返回**拒绝理由**。

    Note:
        用「返回理由」而不是 bool —— 被拒绝的策略也要能说清为什么，
        否则半年后没人知道某条策略是「不够好」还是「忘记录」。
    """
    if not all(math.isfinite(x) for x in (cagr, sharpe, max_dd)):
        return "指标含 nan"
    if sharpe < MIN_SHARPE:
        return f"夏普 {sharpe:.3f} < {MIN_SHARPE}"
    if abs(max_dd) > MAX_DRAWDOWN:
        return f"回撤 {abs(max_dd) * 100:.1f}% > {MAX_DRAWDOWN * 100:.0f}%"
    if cagr < MIN_CAGR:
        return f"年化 {cagr * 100:.2f}% < {MIN_CAGR * 100:.0f}%"
    if n_days is not None and n_days < MIN_DAYS:
        return f"样本 {n_days} 日 < {MIN_DAYS} 日"
    return None


def _sort_key(entry: dict[str, Any]) -> tuple[bool, bool, float]:
    """排序键：挑峰值最后，其次是 nan 分数，最后按分数降序。

    Args:
        entry: 库条目。

    Returns:
        tuple: 三元组，配合 ``reverse=True`` 使用。

    Note:
        ``not cherry_picked`` 放在第一位 —— 挑峰值的条目**无论分数多高**
        都排到后面。分数为 nan 的 ``math.isfinite`` 为 False，排在有限分
        之后（``reverse=True`` 下 False 在 True 之后）。
    """
    score = entry.get("score")
    finite = math.isfinite(score) if isinstance(score, (int, float)) else False
    return (not bool(entry.get("cherry_picked", False)), finite, score if finite else -1.0)


def record(
    name: str,
    *,
    cagr: float,
    sharpe: float,
    max_dd: float,
    start: str = "",
    end: str = "",
    n_assets: int = 0,
    rebalance: str = "",
    note: str = "",
    n_days: int | None = None,
    cherry_picked: bool = False,
    enforce_gate: bool = True,
    keep_top_n: int = KEEP_TOP_N,
    root: str | None = None,
) -> dict[str, Any]:
    """记一次回测结果，并按综合分保留前 N 个。

    Args:
        name: 策略名（唯一标识；同名覆盖）。
        cagr: 年化收益（小数）。
        sharpe: 夏普。
        max_dd: 最大回撤（小数，负数或正数都行）。
        start: 回测起始日。
        end: 回测结束日。
        n_assets: 标的数。
        rebalance: 再平衡频率。
        note: 备注。
        n_days: 样本交易日数（用于门槛检查）。
        cherry_picked: 是否「从多个组合里挑出来的最优」。
        enforce_gate: 是否执行入库门槛（``False`` 主要用于测试）。
        keep_top_n: 保留前 N 个。
        root: 覆盖库目录。

    Returns:
        dict: ``{"kept", "score", "rank", "total_attempts", "n_entries", "reason"}``。

    Note:
        **``total_attempts`` 只增不减**，即使该策略被淘汰、或同名被覆盖。
        这个数字是多重检验的 m —— 少记它会让后面所有「显著」判断偏松。

        ``enforce_gate=False`` 时仍然累加 ``total_attempts`` —— 一次真实的
        回测跑过就是一次尝试，是否执行门槛不改变这个事实。
    """
    path = library_path(root)
    data = load_raw(path)

    reason = qualifies(cagr, sharpe, max_dd, n_days) if enforce_gate else None
    if reason is not None:
        # 不合格也要 +1 尝试次数（它是多重检验的 m），但不进条目
        data["total_attempts"] = int(data.get("total_attempts", 0)) + 1
        data["rejected"] = int(data.get("rejected", 0)) + 1
        log: list[dict[str, Any]] = list(data.get("reject_log") or [])
        log.append({"name": str(name), "reason": reason, "at": datetime.now().isoformat(timespec="seconds")})
        data["reject_log"] = log[-REJECT_LOG_MAX:]
        save_raw(path, data)
        logger.info("拒绝 %r：%s（累计尝试 %d）", name, reason, data["total_attempts"])
        return {
            "kept": False,
            "score": float("nan"),
            "rank": None,
            "total_attempts": data["total_attempts"],
            "n_entries": len(data.get("entries", [])),
            "reason": reason,
        }

    entry: dict[str, Any] = {
        "name": str(name),
        "cagr": float(cagr),
        "sharpe": float(sharpe),
        "max_dd": float(max_dd),
        "calmar": float(cagr) / abs(float(max_dd)) if abs(float(max_dd)) > 1e-9 else float("nan"),
        "score": composite_score(cagr, sharpe, max_dd),
        "n_assets": int(n_assets),
        "rebalance": str(rebalance),
        "start": str(start),
        "end": str(end),
        "note": str(note),
        "cherry_picked": bool(cherry_picked),
        "added_at": datetime.now().isoformat(timespec="seconds"),
    }

    # 同名覆盖（重跑同一策略不该在库里出现两行，但尝试次数照样 +1）
    before = len(data["entries"])
    data["entries"] = [e for e in data["entries"] if e.get("name") != entry["name"]]
    replaced = len(data["entries"]) != before
    data["entries"].append(entry)
    data["total_attempts"] = int(data.get("total_attempts", 0)) + 1

    data["entries"].sort(key=_sort_key, reverse=True)
    dropped = data["entries"][keep_top_n:]
    data["entries"] = data["entries"][:keep_top_n]
    data["last_run"] = entry["added_at"]
    save_raw(path, data)

    names = [e["name"] for e in data["entries"]]
    kept = entry["name"] in names
    rank = names.index(entry["name"]) + 1 if kept else None
    if dropped:
        logger.info("淘汰 %d 条：%s", len(dropped), [d["name"] for d in dropped])
    if replaced:
        logger.info("%r 已存在，本次为覆盖", entry["name"])
    logger.info(
        "记录 %r：score=%.3f cagr=%.2f%% sharpe=%.3f dd=%.1f%% -> %s (rank %s, 累计尝试 %d)",
        entry["name"],
        entry["score"],
        entry["cagr"] * 100,
        entry["sharpe"],
        entry["max_dd"] * 100,
        "保留" if kept else "淘汰",
        rank,
        data["total_attempts"],
    )
    return {
        "kept": kept,
        "score": entry["score"],
        "rank": rank,
        "total_attempts": data["total_attempts"],
        "n_entries": len(data["entries"]),
        "reason": None,
    }


def load_entries(root: str | None = None) -> pd.DataFrame:
    """把策略库读成 DataFrame（按综合分降序）。

    Args:
        root: 覆盖库目录。

    Returns:
        pd.DataFrame: 每策略一行；库为空时返回空表。
        ``df.attrs["total_attempts"]`` 带累计尝试次数。
    """
    import pandas as pd

    data = load_raw(library_path(root))
    entries = data.get("entries", [])
    if not entries:
        df = pd.DataFrame()
        df.attrs["total_attempts"] = int(data.get("total_attempts", 0))
        return df
    df = pd.DataFrame(entries)
    if "score" in df.columns:
        if "cherry_picked" in df.columns:
            df = df.sort_values(["cherry_picked", "score"], ascending=[True, False])
        else:
            df = df.sort_values("score", ascending=False)
        df = df.reset_index(drop=True)
    df.attrs["total_attempts"] = int(data.get("total_attempts", 0))
    return df


def _fmt(value: Any, spec: str, *, not_finite: str = "n/a") -> str:
    """格式化数值；非有限值输出占位符。

    Args:
        value: 待格式化值。
        spec: 格式串后缀（如 ``.2f``）。
        not_finite: 非有限值时的占位。

    Returns:
        str: 格式化结果。
    """
    try:
        num = float(value)
    except (TypeError, ValueError):
        return not_finite
    if not math.isfinite(num):
        return not_finite
    return format(num, spec)


def render_markdown(root: str | None = None, top: int | None = None) -> str:
    """把策略库渲染成 Markdown 表格。

    Args:
        root: 覆盖库目录。
        top: 只显示前 N 行；``None`` 表示全部。

    Returns:
        str: 可直接写进文档的 Markdown 文本。

    Note:
        有挑峰值条目时**在表头前先声明**，而不是只在表格里打标记 ——
        读者常常只看表格前几行，警告放在表格之后等于没放。
    """
    df = load_entries(root)
    if df.empty:
        return "（策略库为空）"
    total = df.attrs.get("total_attempts", len(df))
    work = df.head(top) if top else df
    n_cp = int(sum(1 for v in work.get("cherry_picked", []) if v)) if "cherry_picked" in work.columns else 0
    lines: list[str] = []
    if n_cp:
        lines.append(f"> ⚠️ 表中有 **{n_cp} 条是「从多个组合里挑出来的最优」**（标 ⚠️），")
        lines.append("> 它们**不是可执行策略** —— 事前你不知道哪一组会最好。仅作上界参考。")
        lines.append("")
    lines.append("| 名次 | 策略 | 年化 | 夏普 | 最大回撤 | 卡玛 | 综合分 | 标的数 | 再平衡 | 区间 | 挑峰值 |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for i, r in enumerate(work.itertuples(index=False), 1):
        cp = "⚠️ 是" if getattr(r, "cherry_picked", False) else ""
        lines.append(
            "| {} | {} | {}% | {} | {}% | {} | {} | {} | {} | {}~{} | {} |".format(
                i,
                getattr(r, "name", ""),
                _fmt((getattr(r, "cagr", 0) or 0) * 100, ".2f"),
                _fmt(getattr(r, "sharpe", None), ".3f"),
                _fmt(abs(getattr(r, "max_dd", 0) or 0) * 100, ".1f"),
                _fmt(getattr(r, "calmar", None), ".2f"),
                _fmt(getattr(r, "score", None), ".3f"),
                getattr(r, "n_assets", 0),
                getattr(r, "rebalance", ""),
                getattr(r, "start", ""),
                getattr(r, "end", ""),
                cp,
            )
        )
    lines.append("")
    lines.append(f"> **累计尝试次数 {total}**（多重检验的 m）。被淘汰的策略也计入 ——")
    lines.append("> 只保留最好的 N 个，但「我试过多少次」不能因此被隐藏。")
    return "\n".join(lines)


def clear(root: str | None = None) -> None:
    """清空策略库（**连 total_attempts 一起**，仅用于测试或从头开始）。

    Args:
        root: 覆盖库目录。

    Note:
        这里**故意**清掉 ``total_attempts`` —— 函数名就叫 clear，语义是
        「从头开始」。想保留历史的话不要调它，用 ``keep_top_n=0`` 之类
        的其他手段。生产脚本里出现 ``clear()`` 要当成一个 bug 信号。
    """
    path = library_path(root)
    if os.path.exists(path):
        os.replace(path, path + ".bak")
        logger.warning("策略库已备份为 .bak 并清空")


__all__ = [
    "CAGR_FULL",
    "CALMAR_FULL",
    "KEEP_TOP_N",
    "MAXDD_FULL",
    "MAX_DRAWDOWN",
    "MIN_CAGR",
    "MIN_DAYS",
    "MIN_SHARPE",
    "REJECT_LOG_MAX",
    "SCORE_WEIGHTS",
    "SHARPE_FULL",
    "clear",
    "composite_score",
    "default_root",
    "library_path",
    "load_entries",
    "load_raw",
    "qualifies",
    "record",
    "render_markdown",
    "save_raw",
]
