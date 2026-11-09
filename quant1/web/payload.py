"""HTTP 层的序列化规则。

职责边界
--------
本模块**不计算任何东西** —— 所有数字都来自 :mod:`quant1.factors.dashboard` /
:mod:`quant1.factors.full_market` / :mod:`quant1.strategy.runner` 等既有实现。
这里只做两件事：

1. 把 pandas 结果转成前端认识的 JSON 形状；
2. 说明那些形状为什么长这样，以及不这么做会踩到什么。

为什么不把 pydantic 模型直接塞进计算层
--------------------------------------
计算层要能被 CLI / 测试调用，不该依赖 web 框架。序列化放这里，计算层继续
返回 pandas 对象 —— 与「计算层与 UI 解耦」的既有约定一致。
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from quant1.web.jobs import jsonable

__all__ = [
    "MAX_SERIES_POINTS",
    "MAX_TABLE_ROWS",
    "factor_ic_report_payload",
    "frame_payload",
    "series_payload",
]

#: 净值/序列下发时的最大点数。
#:
#: 全市场回测跑 1990 年起约 8800 个交易日 × N 组，直接全传会让单次响应
#: 变成几百 KB 的 JSON，浏览器解析 + ECharts 渲染都会卡。2400 点足够画出
#: 任何肉眼能分辨的趋势（1920px 宽的图也就 1920 个像素列）。
MAX_SERIES_POINTS = 2400

#: 表格默认行数上限。
MAX_TABLE_ROWS = 2000

#: ``factor_ic_report`` 的列 -> 前端展示名（顺序即展示顺序）。
#:
#: 只列**要展示**的列：表里还有 ``computed_at`` / ``train_end`` 等内部字段，
#: 原样下发会让前端出现一堆没人看的列。
_FACTOR_IC_DISPLAY: tuple[tuple[str, str], ...] = (
    ("factor", "因子"),
    ("ic", "IC"),
    ("ci_low", "CI_low"),
    ("ci_high", "CI_high"),
    ("ci_width", "CI_width"),
    ("ci_significant", "显著"),
    ("ic_ir", "IC_IR"),
    ("ic_pos_ratio", "IC>0占比"),
    ("n_periods", "n_periods"),
    ("direction", "方向"),
    ("validity", "有效性"),
    ("stability", "稳定性"),
)

#: 结果表里标识「这一批是用什么口径算的」的列。
_FACTOR_IC_PARAMS: tuple[str, ...] = ("start", "end", "freq", "step", "top_n", "pe_min", "pe_max")


def series_payload(series: pd.Series | None, max_points: int = MAX_SERIES_POINTS) -> dict[str, Any]:
    """把一条时间序列转成 ``{dates, values}``。

    Args:
        series: index 为日期的序列。
        max_points: 最多保留多少点。

    Returns:
        dict: ``{"dates": [...], "values": [...]}``；空序列返回空列表。

    Note:
        超过 ``max_points`` 时按**等距抽稀**而不是截断 —— 截断会让图表在
        2020 年就结束，看起来像「数据只到 2020」，而实际是后面被砍了。
        抽稀保留首尾与分布形状，图上仍能看出崩盘段。

        **末点强制保留**：抽稀最怕丢掉最后一天，那正是「现在净值多少」的
        答案。抽稀后再 ``sorted(set(...))`` 去重，避免重复点让 ECharts 画出
        垂直的回折线。
    """
    if series is None or len(series) == 0:
        return {"dates": [], "values": []}
    data = series.dropna()
    if len(data) == 0:
        return {"dates": [], "values": []}
    if len(data) > max_points:
        step = len(data) / max_points
        picked = [min(int(round(i * step)), len(data) - 1) for i in range(max_points)]
        picked.append(len(data) - 1)
        data = data.iloc[sorted(set(picked))]
    dates = [d.strftime("%Y-%m-%d") if hasattr(d, "strftime") else str(d) for d in data.index]
    return {"dates": dates, "values": [jsonable(v) for v in data.to_numpy()]}


def frame_payload(frame: pd.DataFrame | None, limit: int | None = None) -> dict[str, Any]:
    """把 DataFrame 转成 ``{columns, rows, total}``（表格型响应）。

    Args:
        frame: 源表。
        limit: 最多多少行；``None`` 时用 :data:`MAX_TABLE_ROWS`。

    Returns:
        dict: ``{"columns": [...], "rows": [[...], ...], "total": 原始行数}``。

    Note:
        用「列名 + 行数组」而不是「每行一个 dict」：8 列 × 1800 行的 dict
        形式在 JSON 里会把列名重复 1800 次，体积翻倍，前端还得先转换才能
        喂给表格组件。

        ``total`` 是**裁剪前**的行数，让前端能说「显示前 N 行，共 M 行」
        而不必自己数。

        ``limit=0`` 表示不限行（历史契约），不是「返回 0 行」。
    """
    if frame is None:
        return {"columns": [], "rows": [], "total": 0}
    columns = [str(c) for c in frame.columns]
    if frame.empty:
        return {"columns": columns, "rows": [], "total": 0}
    cap = MAX_TABLE_ROWS if limit is None else limit
    subset = frame.head(cap) if cap > 0 else frame
    rows: list[list[Any]] = [[jsonable(v) for v in row] for row in subset.itertuples(index=False, name=None)]
    return {"columns": columns, "rows": rows, "total": int(len(frame))}


def factor_ic_report_payload(frame: pd.DataFrame | None) -> dict[str, Any]:
    """把 ``factor_ic_report`` 的一批结果整理成前端响应。

    Args:
        frame: :func:`quant1.factors.store.load_ic_table` 的输出
            （已是 ``latest_only`` 的一批）。

    Returns:
        dict: ``{"table", "params", "n_rows", "n_significant", "with_ci"}``。
        ``params`` 是该批的口径；空表时为 ``None``。
        ``with_ci=False`` 表示这批没跑置信区间，前端应显示「—」而不是 0。

    Note:
        ``ci_significant`` 在 DuckDB 里是 BOOLEAN，读出来可能是
        ``numpy.bool_`` 或 ``pd.NA``。``pd.NA`` 直接参与 ``sum()`` 会得到
        ``pd.NA`` 而不是数字，所以先用 ``fillna(False)`` 再转 ``int``。

        ``factor`` 列存的已经是统一编号 ``f1``..``f159``，这里**不再做任何
        名字转换** —— 转换只发生在写库那一刻，读取路径保持纯搬运。

        **空表也要按展示列裁剪**：否则前端在有数据与无数据时看到两套表头。
    """
    if frame is None:
        return {"table": frame_payload(None), "params": None, "n_rows": 0, "n_significant": 0, "with_ci": False}

    available = [(src, dst) for src, dst in _FACTOR_IC_DISPLAY if src in frame.columns]
    display = frame[[src for src, _ in available]].rename(columns=dict(available))
    if frame.empty:
        return {"table": frame_payload(display), "params": None, "n_rows": 0, "n_significant": 0, "with_ci": False}

    if "IC" in display.columns:
        # 与 CLI 一致：按 |IC| 降序，最强因子在第一行。
        display = display.assign(_abs=display["IC"].abs()).sort_values("_abs", ascending=False).drop(columns=["_abs"])

    params: dict[str, Any] = {}
    first = frame.iloc[0]
    for name in _FACTOR_IC_PARAMS:
        if name in frame.columns:
            params[name] = jsonable(first[name])

    has_sig = "ci_significant" in frame.columns
    n_significant = int(frame["ci_significant"].fillna(False).sum()) if has_sig else 0
    has_ci = "ci_low" in frame.columns and bool(frame["ci_low"].notna().any())

    return {
        "table": frame_payload(display.reset_index(drop=True)),
        "params": params,
        "n_rows": int(len(frame)),
        "n_significant": n_significant,
        "with_ci": has_ci,
    }
