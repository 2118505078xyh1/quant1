"""任务的具体实现：把每个「页面」映射到一个后台计算函数。

每个函数形如 ``func(job) -> dict``，接收 :class:`~quant1.web.jobs.Job`
以便报告进度与响应取消，返回**已可 JSON 序列化**的结果。

**这里不实现任何算法** —— 全是调用既有模块。这是刻意的：CLI 脚本与 Web API
两条入口必须算出同一个数字。一旦 API 自己写一份因子计算，就会出现「界面显示
8% 而脚本算出 12%」这类无法复现的分歧。
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from quant1.web.jobs import Job, jsonable
from quant1.web.payload import frame_payload, series_payload

__all__ = [
    "KIND_HANDLERS",
    "run_factor_ic",
    "run_full_market",
    "run_grid_search",
    "run_score",
    "run_single_backtest",
    "run_update_all",
]


def run_full_market(job: Job) -> dict[str, Any]:
    """全市场多因子回测（``kind = "full_market"``）。

    走 :class:`quant1.factors.full_market.FullMarketRunner` —— 与 CLI 的
    ``full_market`` 同一份实现，也支持取消（阶段之间检查）。

    Args:
        job: 任务；``params`` 需含 ``FullMarketRequest`` 的字段。

    Returns:
        dict: ``summary``（结果表，含 ``consistent`` 一票否决列）、
        ``nav``（各分组净值）、``ic_table``、``is_metrics``、口径信息。

    Raises:
        RuntimeError: 计算层把异常转成了 ``result.error`` 而不是抛出。
            这里**必须重新抛出**，否则前端会看到「完成」但结果全是 null ——
            那比一条明确的 500 更难看。
    """
    from quant1.factors.full_market import FullMarketRequest, FullMarketRunner, summary_frame

    params = job.params
    # ``train_end`` 的三种语义（None / "full" / 日期）由 FullMarketRequest
    # 自己解释，这里原样透传 —— **绝不在这里把 None 当成「全样本」**，
    # 那正是最容易犯的前视错误。
    request = FullMarketRequest(
        start_date=str(params.get("start_date", "1990-01-01")),
        end_date=str(params.get("end_date", "2026-12-31")),
        n_groups=int(params.get("n_groups", 5)),
        freq=int(params.get("freq", 20)),
        max_codes=int(params.get("max_codes", 0)),
        orthogonalize=bool(params.get("orthogonalize", False)),
        rank_space=bool(params.get("rank_space", True)),
        weight_by=str(params.get("weight_by", "equal")),
        train_end=params.get("train_end") or None,
    )

    runner = FullMarketRunner(request, progress=lambda stage, total, msg: job.report(stage, total, msg), should_stop=job.should_stop)
    result = runner.run()

    if result.error:
        raise RuntimeError(result.error)
    if result.cancelled:
        return {"cancelled": True}

    frame = summary_frame(result)
    return {
        "summary": frame_payload(frame),
        "nav": {str(col): series_payload(result.nav[col]) for col in result.nav.columns} if result.nav is not None else {},
        "ic_table": frame_payload(result.ic_table, limit=200),
        "n_codes": int(result.n_codes),
        "n_rows": int(result.n_rows),
        "elapsed": round(float(result.elapsed), 2),
        "stage_times": {str(k): round(float(v), 2) for k, v in result.stage_times.items()},
        # 口径必须显式下发：走前 vs 全样本的数字不可比，前端有权知道。
        "train_end_used": result.train_end_used,
        "lookahead_bias": result.train_end_used is None,
        "is_metrics": jsonable(result.is_metrics) if result.is_metrics else None,
    }


def run_single_backtest(job: Job) -> dict[str, Any]:
    """单股策略回测（``kind = "backtest"``）。

    走 :func:`quant1.strategy.runner.run_backtest` —— 与 CLI 同一份实现
    （信号 → 撮合 → 绩效 → 归因）。

    Args:
        job: 任务；``params`` 需含 ``code`` / ``strategy_name`` /
            ``strategy_params`` / ``start_date`` / ``end_date`` / ``bench``。

    Returns:
        dict: 净值、基准、成交明细、绩效指标、年度归因。

    Raises:
        ValueError: 缺股票代码或策略名。
    """
    from quant1.strategy.runner import run_backtest

    params = job.params
    code = str(params.get("code", "")).strip()
    strategy_name = str(params.get("strategy_name", ""))
    if not code:
        raise ValueError("缺少股票代码")
    if not strategy_name:
        raise ValueError("缺少策略名")

    job.report(0, 1, f"读取 {code} 行情…")
    result = run_backtest(
        code=code,
        strategy_name=strategy_name,
        params=dict(params.get("strategy_params") or {}),
        start_date=str(params.get("start_date", "")),
        end_date=str(params.get("end_date", "")),
        bench=params.get("bench") or None,
        initial_cash=float(params.get("initial_cash") or 1_000_000),
        progress=lambda msg: job.report(0, 1, msg),
    )
    job.report(1, 1, "完成")

    value_df = result.value_df
    # 净值列名可能是 strategy_value / hold_value；按**实际存在的列**下发，
    # 前端不必知道本项目的列命名约定。
    nav_series: dict[str, Any] = {}
    for col in ("strategy_value", "hold_value"):
        if col in value_df.columns:
            nav_series[col] = series_payload(value_df[col])

    return {
        "code": result.code,
        "strategy_name": result.strategy_name,
        "params": jsonable(result.params),
        "bench": result.bench,
        "metrics": jsonable(result.metrics),
        "nav": nav_series,
        "bench_series": series_payload(result.bench_series),
        "trades": frame_payload(result.trade_df, limit=2000),
        "yearly": frame_payload(result.yearly),
    }


def run_factor_ic(job: Job) -> dict[str, Any]:
    """因子 IC 表（``kind = "factor_ic"``）。

    走 ``load_cross_section`` → ``build_factor_dataframe`` → ``factor_ic_table``
    三步，与因子看板同一份实现。

    Args:
        job: 任务；``params`` 需含 ``start_date`` / ``end_date`` /
            ``max_codes`` / ``freq``。

    Returns:
        dict: IC 表与规模信息。
    """
    from quant1.factors import dashboard as fd

    params = job.params
    specs = fd.default_factor_specs()

    job.report(1, 3, "加载行情…")
    # 默认全市场：限成 300 只按代码序取到的全是 000/001 深市老股，样本有
    # 系统性偏斜。需要控内存时前端可显式填一个正数（按 md5 抽样，覆盖各所）。
    max_codes = int(params.get("max_codes", 0))
    data = fd.load_cross_section(
        str(params.get("start_date", "2010-01-01")),
        str(params.get("end_date", "2026-12-31")),
        specs,
        max_codes=max_codes,
    )
    if job.should_stop():
        return {"cancelled": True}

    job.report(2, 3, "构造因子…")
    # data 之后只用于算 IC / 取行数，不会再当原始行情复用，走 inplace 省一份副本。
    data = fd.build_factor_dataframe(data, specs, inplace=True)
    if job.should_stop():
        return {"cancelled": True}

    job.report(3, 3, "计算 IC…")
    table = fd.factor_ic_table(data, specs, freq=int(params.get("freq", 20)))
    return {
        "ic_table": frame_payload(table, limit=200),
        "n_rows": int(len(data)),
        "n_codes": int(data["code"].nunique()) if "code" in data.columns else 0,
    }


def run_grid_search(job: Job) -> dict[str, Any]:
    """参数网格搜索（``kind = "grid_search"``）。

    走 :func:`quant1.strategy.runner.run_grid_search` —— 与 CLI 同一份实现。

    Args:
        job: 任务；``params`` 需含 ``code`` / ``strategy_name`` /
            ``grid``（``{参数名: [起始, 终止, 步数]}``）。

    Returns:
        dict: 每组参数的结果表。

    Raises:
        ValueError: 缺参数网格。
    """
    from quant1.strategy.runner import run_grid_search

    params = job.params
    ranges = params.get("grid") or {}
    if not ranges:
        raise ValueError("缺少参数网格")

    result = run_grid_search(
        code=str(params.get("code", "")),
        strategy_name=str(params.get("strategy_name", "")),
        grid={str(k): tuple(float(x) for x in v) for k, v in ranges.items()},
        start_date=str(params.get("start_date", "")),
        end_date=str(params.get("end_date", "")),
        bench=params.get("bench") or None,
        initial_cash=float(params.get("initial_cash") or 1_000_000),
        progress=lambda done, total, msg: job.report(done, total, msg),
        should_stop=job.should_stop,
    )
    frame = result.to_frame() if hasattr(result, "to_frame") else pd.DataFrame()
    return {"table": frame_payload(frame, limit=5000)}


def run_score(job: Job) -> dict[str, Any]:
    """选股打分（``kind = "score"``）。

    走 :mod:`quant1.factors.stock_score` —— 与 CLI 同一套打分函数。

    Args:
        job: 任务；``params`` 需含 ``method`` 与 ``quantile``。

    Returns:
        dict: 排名表与（共识票模式下）入选代码清单。

    Raises:
        ValueError: 数据库最新交易日无截面数据。
    """
    from quant1.data.database import connect, fetch_frame
    from quant1.factors.stock_score import SCORED_FACTORS, consensus_picks, score_stock_mean_std, score_stock_rank

    params = job.params
    method = str(params.get("method", "排名法"))
    quantile = float(params.get("quantile", 0.8))

    job.report(0, 2, "读取最新截面…")
    # 列清单从 ``SCORED_FACTORS`` 取，**不手写 SQL 列名** —— 手写会在
    # 打分函数新增因子时静默漏列，症状是「列不存在」而不是「配置过期」。
    columns = ", ".join(["code", *SCORED_FACTORS])
    sql = f"""
        SELECT {columns}
        FROM stocks_data_all
        WHERE date = (SELECT MAX(date) FROM stocks_data_all)
    """
    con = connect(None, read_only=True)
    df = fetch_frame(con, sql)
    if df.empty:
        raise ValueError("数据库最新交易日无截面数据")

    job.report(1, 2, "打分…")
    picks: list[str] | None = None
    if method.startswith("共识票"):
        picks = consensus_picks(df, quantile=quantile)
        ranked = score_stock_rank(df)
    elif method == "排名法":
        ranked = score_stock_rank(df)
    else:
        ranked = score_stock_mean_std(df)

    return {
        "n_universe": int(len(df)),
        "method": method,
        "quantile": quantile,
        "picks": picks,
        "table": frame_payload(ranked, limit=200),
    }


def run_update_all(job: Job) -> dict[str, Any]:
    """一站式增量更新（``kind = "update_all"``）。

    走 :func:`quant1.data.pipeline.update_all` —— 这是**唯一**把
    「行情 → 入库 → 财务 → 大表」四步串成幂等链路的入口。

    Args:
        job: 任务；``params`` 见 ``update_all`` 的签名。

    Returns:
        dict: ``{"summary": ...}``。

    Note:
        **本链路不可中断。** ``update_all`` 的四步（行情 → 入库 → 财务 →
        大表）每步内部都是并发 HTTP 抓取，中途停下会留下「抓了一半」的中间
        态，比跑完更危险。因此本任务**忽略取消请求**，前端应把「取消」按钮
        在 update_all 任务上隐藏或标灰。

        不要把这里写成「阶段级取消」—— 底层根本没有这个能力，文档承诺一个
        不存在的功能比不写更糟：用户点取消后以为停了，实际还在往库里写。
    """
    from quant1.data.pipeline import update_all

    params = job.params
    summary = update_all(
        pool=params.get("pool") or None,
        limit=params.get("limit") or None,
        include_etf=bool(params.get("include_etf", False)),
        allow_intraday=bool(params.get("allow_intraday", False)),
        as_of=params.get("as_of") or None,
        finance=bool(params.get("finance", True)),
        rebuild=bool(params.get("rebuild", True)),
        incremental=bool(params.get("incremental", True)),
        finance_workers=int(params.get("finance_workers", 12)),
        delisted=bool(params.get("delisted", True)),
        progress=lambda done, total, msg: job.report(done, total, msg),
    )
    return {"summary": jsonable(summary)}


#: 任务类型 → 提交函数。集中登记，新增页面只改这张表。
KIND_HANDLERS = {
    "full_market": run_full_market,
    "backtest": run_single_backtest,
    "factor_ic": run_factor_ic,
    "grid_search": run_grid_search,
    "score": run_score,
    "update_all": run_update_all,
}
