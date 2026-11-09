"""FastAPI 应用：把量化的计算能力暴露成 HTTP 接口。

设计要点
--------

**计算与传输分离**
    本模块只做参数解析、任务提交、结果打包。所有数字来自既有计算层
    （见 :mod:`quant1.web.tasks` 的说明）。

**为什么用任务 + 轮询而不是一个长请求**
    全市场回测实测约 100 秒、调参可能几分钟。HTTP 请求挂 100 秒会被
    浏览器/代理超时掐断，且用户看不到任何进度。任务模型下：
    ``POST /api/jobs`` 立刻返回 ``job_id`` → 前端轮询 ``GET /api/jobs/{id}``。

**运行历史**
    ``GET /api/history`` 列出所有提交过的任务及其参数。这是 Web 版相对桌面版
    的核心增益：能并排比较 N 次运行。

启动（独立运行）::

    python -m quant1.web            # 推荐：独立启动，加 --open 自动开浏览器
    uvicorn quant1.web.server:app   # 直接用 ASGI 服务器托管

依赖：``pip install -e ".[web]"``。核心依赖里不含 fastapi/uvicorn —— 计算层
必须能在无 web 框架的环境跑。
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request

from quant1.web.jobs import JobManager
from quant1.web.payload import frame_payload
from quant1.web.tasks import KIND_HANDLERS

__all__ = ["app", "create_app"]

#: 前端构建产物目录（当前项目未附前端；存在则自动托管）。
_DIST = __import__("pathlib").Path(__file__).resolve().parent / "dist"


def create_app() -> FastAPI:
    """构造应用实例。

    Returns:
        FastAPI: 已注册全部路由的应用。

    Note:
        用**工厂函数**而不是模块级 ``app = FastAPI()``：测试里需要干净的
        :class:`JobManager`（不能与真实进程共享历史），工厂模式让每个测试
        拿到独立实例。
    """
    # 4 路只给轻任务（K 线/单股回测/评分）；full_market / factor_ic 由
    # JobManager 内部的重任务池串行执行，避免两个全市场任务同时吃数 GB 内存。
    manager = JobManager(max_parallel=4)

    @asynccontextmanager
    async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
        """进程生命周期：启动时什么都不做，退出时回收线程池。

        Note:
            用 ``lifespan`` 而不是 ``@app.on_event("shutdown")``：后者在
            FastAPI 0.110+ 已弃用，会打 DeprecationWarning，且与 ``lifespan``
            混用时的执行顺序没有明确保证。
        """
        try:
            yield
        finally:
            manager.shutdown()

    application = FastAPI(
        title="quant1 API",
        description="A 股量化研究工具箱的 HTTP 接口。所有计算复用既有实现，不在此重写。",
        version="0.1.0",
        lifespan=_lifespan,
    )
    application.state.jobs = manager

    # -------------------- 元信息 --------------------

    @application.get("/api/meta")
    def meta() -> dict[str, Any]:
        """返回前端建界面所需的所有枚举（策略、基准、指标、默认参数）。

        Returns:
            dict: 各枚举列表与默认参数。

        Note:
            前端**不该硬编码**这些清单 —— 它们来自后端注册表，硬编码就会出现
            「后端新增了一个策略，前端下拉框里没有」这类静默不一致。

            ``defaults`` 来自策略类的 ``DEFAULT_PARAMS`` 类属性。前端曾按
            参数名猜默认值（含 ``short`` → 2、含 ``long`` → 23、其余 20），
            于是布林带的 ``mult`` 被填成 20 —— 带宽 20 倍标准差，永不触发信号
            且**不报错**。
        """
        from quant1 import config
        from quant1.factors.indicators import DEFAULT_PARAMS as INDICATOR_DEFAULTS
        from quant1.factors.indicators import INDICATOR_OUTPUTS
        from quant1.strategy.runner import available_strategies, list_bench_names

        strategies = [
            {"name": name, "params": list(param_names), "defaults": dict(getattr(strategy_class, "DEFAULT_PARAMS", {}))}
            for name, (strategy_class, param_names) in available_strategies().items()
        ]

        return {
            "strategies": strategies,
            "benches": list_bench_names(),
            "pools": list_pools(),
            "main_indicators": list(config.MAIN_INDICATOR_NAMES),
            "sub_indicators": list(config.SUB_INDICATOR_NAMES),
            # ``indicators`` 是前端画图的唯一数据源：键（列名）+ 默认参数。
            # 前端据此渲染勾选框与输入框，不需要再抄一份指标表。
            "indicators": {k: list(v) for k, v in INDICATOR_OUTPUTS.items()},
            "indicator_params": dict(INDICATOR_DEFAULTS),
            "chart_params": config.DEFAULT_CHART_PARAMS,
            "backtest_params": {
                "initial_cash": config.DEFAULT_INITIAL_CASH,
                "buy_comm": config.DEFAULT_BUY_COMM,
                "sell_comm": config.DEFAULT_SELL_COMM,
                "min_commission": config.MIN_COMMISSION,
            },
            "job_kinds": sorted(KIND_HANDLERS),
        }

    @application.get("/api/health")
    def health() -> dict[str, str]:
        """健康检查。

        Returns:
            dict: 固定 ``{"status": "ok"}``。
        """
        return {"status": "ok"}

    # -------------------- 行情 / K 线 --------------------

    @application.get("/api/stock/{code}")
    def stock(code: str, start: str | None = None, end: str | None = None, limit: int = 3000, params: str | None = None) -> dict[str, Any]:
        """取单只股票的 OHLCV 与技术指标（喂 K 线图与副图）。

        Args:
            code: 6 位股票代码。
            start: 起始日期；``None`` 表示从最早开始。
            end: 结束日期；``None`` 表示到最新。
            limit: 最多返回多少根 K 线（默认近 3000 根）。
            params: 指标参数，URL 编码的 JSON 扁平对象
                （如 ``{"macd_fast":8,"rsi_n":6}``）。**缺省或解析失败时全部
                用默认值** —— 指标参数是展示层的调节，不该因为一个坏参数就让
                整个图表 400。

        Returns:
            dict: ``{code, columns, rows, total, params}``。
                ``params`` 回传**规范化之后**的实际取值，前端据此把输入框同步
                成后端真正用的值（比如用户填 0 会被夹回下限）。

        Raises:
            HTTPException: 库里查不到该代码时 404；查询失败时 500。
        """
        from quant1.data.database import QUOTE_COLUMNS, load_stock
        from quant1.factors.indicators import calculate_indicators, normalize_params

        raw: dict[str, Any] | None = None
        if params:
            try:
                decoded = json.loads(params)
            except json.JSONDecodeError:
                decoded = None
            if isinstance(decoded, dict):
                raw = decoded
        effective = normalize_params(raw)

        frame = load_stock(code, start=start, end=end, select_columns=QUOTE_COLUMNS)
        if frame is None or frame.empty:
            raise HTTPException(status_code=404, detail=f"库中查不到 {code} 的行情")

        # ``turnover`` 是小数列（0.0017 = 0.17%），画图时要乘 100 —— 副图直接
        # 显示 0.0017 会让人以为单位错了。换算放在 ``calculate_indicators``。
        indicators = calculate_indicators(frame, **{k: v for k, v in effective.items() if k in _INDICATOR_OVERRIDES})
        tail = indicators.tail(limit) if limit and limit > 0 else indicators
        payload: dict[str, Any] = frame_payload(tail)
        payload["code"] = str(code).zfill(6)
        payload["params"] = effective
        return payload

    @application.get("/api/freshness")
    def freshness() -> dict[str, Any]:
        """库新鲜度（行情最新日 / 财务最新报告期 / 落后股票清单）。

        Returns:
            dict: 由 :mod:`quant1.data.freshness` 汇总。

        Raises:
            HTTPException: 读取失败时 500。
        """
        from quant1.data.database import connect
        from quant1.data.freshness import load_freshness

        try:
            snapshot = load_freshness(connect(None, read_only=True), stale_limit=None)
        except Exception as exc:  # noqa: BLE001 - 依赖库状态
            raise HTTPException(status_code=500, detail=f"读取新鲜度失败: {exc}") from exc

        import pandas as pd

        stale = [s.to_dict() for s in snapshot.stale_stocks]
        return {
            "as_of": snapshot.as_of,
            "is_all_fresh": snapshot.is_all_fresh,
            "market": snapshot.market.to_dict(),
            "etf": snapshot.etf.to_dict(),
            "finance": snapshot.finance.to_dict(),
            "stale": frame_payload(pd.DataFrame(stale) if stale else None, limit=300),
        }

    # -------------------- 因子 IC 结果 --------------------

    @application.get("/api/factor-ic/report")
    def factor_ic_report(freq: int | None = None) -> dict[str, Any]:
        """读取 ``factor_ic_report`` 里最近一次落库的 IC 结果。

        Note:
            与 ``POST /api/jobs {"kind": "factor_ic"}`` 的分工：那个是**现算**，
            不落库；这个只读**已经算好并写库**的结果，因此能带上块自助法置信
            区间，也不会因为点开页面就跑几分钟。

        Args:
            freq: 只看某个前向窗口；省略时返回最新一批。

        Returns:
            dict: 表格、该批口径参数、行数与显著个数。

        Raises:
            HTTPException: 读取失败时 500。
        """
        from quant1.factors.store import load_ic_table
        from quant1.web.payload import factor_ic_report_payload

        try:
            table = load_ic_table(freq=freq)
        except Exception as exc:  # noqa: BLE001 - 依赖库状态
            raise HTTPException(status_code=500, detail=f"读取 factor_ic_report 失败: {exc}") from exc
        return factor_ic_report_payload(table)

    # -------------------- 任务 --------------------

    @application.post("/api/jobs")
    async def submit(request: Request) -> dict[str, Any]:
        """提交一个后台任务。

        请求体形如 ``{"kind": "full_market", "params": {...}}``。

        Args:
            request: FastAPI 请求对象（含 JSON 体）。

        Returns:
            dict: ``{id, kind, status}``。

        Raises:
            HTTPException: ``kind`` 未知时 400。

        Note:
            ``KIND_HANDLERS`` **必须每次从模块取**（不在这里 import 成局部名），
            否则测试里 ``monkeypatch`` 掉某个 handler 时不生效。
        """
        body = await request.json()
        kind = str(body.get("kind", ""))
        params = body.get("params") or {}
        handler = KIND_HANDLERS.get(kind)
        if handler is None:
            raise HTTPException(status_code=400, detail=f"未知任务类型 {kind!r}；可选: {sorted(KIND_HANDLERS)}")
        job = manager.submit(kind, params, handler)
        return {"id": job.id, "kind": job.kind, "status": job.status}

    @application.get("/api/jobs/{job_id}")
    def job_status(job_id: str) -> dict[str, Any]:
        """查询任务状态与结果。

        Args:
            job_id: 任务 ID。

        Returns:
            dict: 任务快照（含 result / error / progress）。

        Raises:
            HTTPException: 任务不存在时 404。
        """
        job = manager.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"任务 {job_id} 不存在")
        return job.snapshot()

    @application.post("/api/jobs/{job_id}/cancel")
    def cancel(job_id: str) -> dict[str, Any]:
        """请求取消任务（协作式，下一个检查点生效）。

        Args:
            job_id: 任务 ID。

        Returns:
            dict: ``{cancelled: bool}``。

        Raises:
            HTTPException: 任务不存在时 404。
        """
        if manager.get(job_id) is None:
            raise HTTPException(status_code=404, detail=f"任务 {job_id} 不存在")
        return {"cancelled": manager.cancel(job_id)}

    @application.get("/api/history")
    def history(kind: str | None = None, limit: int = 50) -> dict[str, Any]:
        """列出历史运行（新的在前）。

        Args:
            kind: 只看某一类任务。
            limit: 最多多少条。

        Returns:
            dict: ``{runs: [...]}``。
        """
        return {"runs": manager.history(kind=kind, limit=limit)}

    @application.get("/api/jobs/{job_id}/compare/{other_id}")
    def compare(job_id: str, other_id: str) -> dict[str, Any]:
        """并排对比两次运行的结果表。

        Note:
            这是 Web 版**唯一能做而桌面版做不到**的事：挖因子的本质是横向比较
            （A 因子组 vs B 因子组、IC 加权 vs 等权、秩空间开 vs 关）。

        Args:
            job_id: 第一次运行。
            other_id: 第二次运行。

        Returns:
            dict: 两次运行的参数与结果表，前端并排渲染。

        Raises:
            HTTPException: 任一任务不存在（404）、未完成（400）、
                或**不是 full_market 类型**（400）。

        Note:
            ``kind != "full_market"`` 的守卫**不能省**：只有 full_market 的
            结果里有 ``summary`` 这张分组表。别的类型（backtest / factor_ic /
            score）拿到这里会得到 ``summary=None``，前端立刻在
            ``table.columns`` 上崩 —— 报 400 比让它崩在半路好。
        """
        left = manager.get(job_id)
        right = manager.get(other_id)
        for job, ident in ((left, job_id), (right, other_id)):
            if job is None:
                raise HTTPException(status_code=404, detail=f"任务 {ident} 不存在")
            if job.status != "done":
                raise HTTPException(status_code=400, detail=f"任务 {ident} 尚未完成（状态 {job.status}）")
            if job.kind != "full_market":
                raise HTTPException(status_code=400, detail=f"任务 {ident} 的类型是 {job.kind!r}，只有 full_market 能对比")

        def pick(job: Any) -> dict[str, Any]:
            """从结果里抽出对比所需的部分。"""
            result = job.result or {}
            return {
                "id": job.id,
                "params": job.params,
                "summary": result.get("summary"),
                "is_metrics": result.get("is_metrics"),
                "elapsed": result.get("elapsed"),
            }

        return {"left": pick(left), "right": pick(right)}

    # -------------------- 根路径 --------------------

    @application.get("/")
    def root() -> dict[str, Any]:
        """服务说明页。

        Returns:
            dict: 可用接口清单。
        """
        return {
            "service": "quant1 API",
            "docs": "/docs",
            "api": ["/api/meta", "/api/health", "/api/stock/{code}", "/api/freshness", "/api/factor-ic/report", "/api/jobs", "/api/history"],
            "note": "本项目未附带前端构建产物；用 curl 或 /docs 交互。",
        }

    return application


#: 指标参数里可直接透传给 ``calculate_indicators`` 的键。
#:
#: 其余键（如 ``sma_periods`` 是列表、``chart_params`` 嵌套字典）形状不同，
#: 直接 ``**effective`` 会让 ``calculate_indicators`` 抛
#: ``TypeError: unexpected keyword``。所以先按签名过滤。
_INDICATOR_OVERRIDES = frozenset(
    {
        "boll_period",
        "boll_mult",
        "donchian_period",
        "macd_fast",
        "macd_slow",
        "macd_signal",
        "rsi_n",
        "kdj_n",
        "kdj_k",
        "kdj_d",
        "cci_n",
        "atr_n",
        "dmi_n",
        "wr_n",
        "bias_n",
        "roc_n",
        "mfi_n",
    }
)


def list_pools() -> list[str]:
    """列出可用的股票池（仓库根 ``pools/`` 下的 parquet）。

    Returns:
        list[str]: 排序后的池名。

    Note:
        扫描目录而不是硬编码 ``["hs300", ...]``：硬编码会让新增池文件后
        必须改代码。
    """

    from quant1.paths import project_root

    for base in (project_root() / "pools", project_root() / "data"):
        if base.is_dir():
            names = sorted(p.stem for p in base.glob("*.parquet"))
            if names:
                return names
    return []


app = create_app()
