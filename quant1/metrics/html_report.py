"""生成 HTML 回测报告。

从旧项目 ``metrics/html_report.py``（88 行）迁移。

**安全要点：策略名与交易流水都要 HTML 转义。**

策略名来自用户输入/文件名，交易流水里的代码也可能含特殊字符。不转义时
一个叫 ``<script>`` 的策略名会变成可执行脚本 —— 本地单机风险不大，
但这个报告会被发给别人看（HTML 是给人看的格式），转发链路不可控。
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from html import escape
from pathlib import Path
from typing import Any, cast

import pandas as pd

logger = logging.getLogger(__name__)

__all__ = ["FIELD_SPECS", "generate_html_report", "html_as_text"]

#: 指标 key -> (展示名称, 格式化方式)。
#:
#: ``pct`` 按百分比展示、``num`` 按 2 位小数展示。取不到值时统一显示 ``-``，
#: **不得用 ``""`` 参与 float 格式化**（会抛 ``ValueError``）。
FIELD_SPECS: tuple = (
    ("strategy_cagr", "年化收益率(CAGR)", "pct"),
    ("bench_cagr", "基准年化收益率", "pct"),
    ("strategy_max_dd", "最大回撤(Max Drawdown)", "pct"),
    ("strategy_sharpe", "夏普比率(Sharpe)", "num"),
    ("information_ratio", "信息比率(IR)", "num"),
    ("tracking_error", "跟踪误差(TE)", "pct"),
    ("alpha", "Alpha", "num"),
    ("strategy_calmar", "卡玛比率(Calmar)", "num"),
    ("pl_ratio", "盈亏比", "num"),
    ("win_ratio", "胜率", "pct"),
)


def format_metric(value: object, kind: str) -> str:
    """把指标值格式化为展示字符串，缺失/非数值时返回 ``"-"``。

    Args:
        value: 指标原始值。
        kind: ``"pct"`` 按百分比展示，其它按 2 位小数展示。

    Returns:
        str: 可直接插入 HTML 的文本（**不含转义**，调用方负责）。

    Note:
        返回 ``"-"`` 而不是 ``"0.00"`` —— 指标算不出（零波动下的夏普）
        与「真的是 0」必须能区分。
    """
    if value is None or isinstance(value, str):
        return "-"
    try:
        numeric = float(cast(Any, value))
    except (TypeError, ValueError):
        return "-"
    if not numeric == numeric:  # NaN
        return "-"
    return f"{numeric:.2%}" if kind == "pct" else f"{numeric:.2f}"


# 旧名保留。
_fmt_metric = format_metric


def generate_html_report(
    his_series: pd.Series | Sequence[str],
    html_path: Path | str,
    strategy_name: str = "",
    dict_all: dict[str, Any] | None = None,
) -> str:
    """把绩效指标与交易流水渲染为单页 HTML 报告并落盘。

    Args:
        his_series: 交易流水文本，由 :func:`quant1.metrics.logs.get_his_list` 生成。
        html_path: 输出文件路径。
        strategy_name: 策略名称，显示在标题中（会做 HTML 转义）。
        dict_all: 绩效指标字典；缺失的 key 渲染为 ``"-"``，不报错。

    Returns:
        str: 实际写入的路径。

    Note:
        策略名与流水**都经过 ``escape``**。交易流水的换行先转义再替换成
        ``<br>`` —— 顺序反了会把 ``<br>`` 自己也转义掉，日志变一整行。
    """
    metrics = dict_all or {}
    rows = "\n".join(
        f"            <tr><td>{escape(label)}</td><td>{format_metric(metrics.get(key), kind)}</td></tr>" for key, label, kind in FIELD_SPECS
    )

    if isinstance(his_series, pd.Series):
        items = [str(x) for x in his_series.to_numpy()]
    else:
        items = [str(x) for x in his_series]
    # 先逐条转义，再用 <br> 连接 —— 反过来的话 <br> 会被当成日志内容转义
    log_html = "<br>".join(escape(x) for x in items)

    html_content = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <title>回测报告</title>
    <style>
        body {{ font-family: Arial, sans-serif; padding: 20px; }}
        h1 {{ color: #2c3e50; }}
        table {{ border-collapse: collapse; width: 60%; margin-bottom: 30px; }}
        th, td {{ border: 1px solid #ddd; padding: 8px; text-align: center; }}
        th {{ background-color: #3498db; color: white; }}
        .log {{ white-space: pre-wrap; background: #f5f5f5; padding: 10px; border: 1px solid #ddd; max-height: 300px; overflow-y: scroll; }}
    </style>
</head>
<body>
    <h1>策略回测报告{escape(str(strategy_name))}</h1>
    <table>
        <tr><th>指标</th><th>数值</th></tr>
{rows}
    </table>
    <h2>交易日志</h2>
    <div class="log">{log_html}</div>
</body>
</html>
"""
    target = str(html_path)
    parent = Path(target).parent
    if str(parent) and not parent.exists():
        parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="utf-8") as fh:
        fh.write(html_content)
    logger.info("回测报告已保存至 %s", target)
    return target


def html_as_text(metrics: dict[str, Any]) -> str:
    """把指标字典渲染成纯文本（报告里没有 HTML 环境时用）。

    Args:
        metrics: 绩效指标字典。

    Returns:
        str: 每行 ``标签: 值``。
    """
    return "\n".join(f"{label}: {format_metric(metrics.get(key), kind)}" for key, label, kind in FIELD_SPECS)
