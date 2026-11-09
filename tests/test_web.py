"""Web 层：任务状态机 + 序列化规则 + HTTP 路由。

迁移期对照（``cmp_web.py``，结构与序列化规则 41 项全一致）：
- ``jsonable`` 12 类输入（含 NaN/Inf → ``None``、``pd.NaT`` → ``None``）
- ``to_records`` / ``frame_payload`` / ``series_payload`` 形状与抽稀行为
- ``Job.snapshot`` / ``JobManager.history`` 字段
- ``factor_ic_report_payload`` 空表也有展示列

**只覆盖纯逻辑**（序列化 / 状态机），HTTP 路由用 ``TestClient`` 走真应用，
但只打不依赖重算的端点 —— ``POST /api/jobs {"kind": "full_market"}`` 会跑
几分钟并吃几 GB 内存，不适合放进测试套件。

``fastapi`` / ``uvicorn`` 是可选依赖：缺了整文件跳过，而不是让整个测试套件
不能跑 —— 计算层必须能在无 web 框架的环境验证。
"""

from __future__ import annotations

import threading
import time

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("fastapi", reason="Web 层是可选依赖：pip install -e '.[web]'")

from fastapi.testclient import TestClient  # noqa: E402

from quant1.web import jobs as J  # noqa: E402
from quant1.web import payload as P  # noqa: E402
from quant1.web.server import create_app  # noqa: E402

# ===========================================================================
# jsonable
# ===========================================================================


def test_jsonable_scalars() -> None:
    """numpy / pandas 标量 → 原生类型。"""
    assert J.jsonable(np.int64(3)) == 3 and isinstance(J.jsonable(np.int64(3)), int)
    assert J.jsonable(np.float64(1.5)) == 1.5 and isinstance(J.jsonable(np.float64(1.5)), float)
    assert J.jsonable(np.bool_(True)) is True
    assert J.jsonable("x") == "x"
    assert J.jsonable(None) is None


def test_jsonable_non_finite_becomes_none() -> None:
    """**非有限浮点转 ``None``，不是 ``NaN`` 字面量。**

    ``json.dumps(float("nan"))`` 默认产出 ``NaN`` —— 那不是合法 JSON，
    ``JSON.parse`` 在浏览器里直接抛错。转 ``None`` 至少前端能渲染成空。
    """
    assert J.jsonable(float("nan")) is None
    assert J.jsonable(float("inf")) is None
    assert J.jsonable(float("-inf")) is None
    assert J.jsonable(np.float64("nan")) is None


def test_jsonable_nat_becomes_none() -> None:
    """``pd.NaT`` 不能变成字符串 ``"NaT"``。

    ``NaT`` 也是 ``pd.Timestamp`` 的实例，``strftime`` 会给出 ``"NaT"``
    而不是报错 —— 必须显式先判 ``pd.isna``。
    """
    assert J.jsonable(pd.NaT) is None
    assert J.jsonable(pd.Timestamp("2024-01-05")) == "2024-01-05"


def test_jsonable_containers() -> None:
    """dict / list / ndarray / Series 递归转换。"""
    got = J.jsonable({"a": np.int64(1), "b": [np.float64(2.0), float("nan")]})
    assert got == {"a": 1, "b": [2.0, None]}
    assert J.jsonable(np.array([1, 2, 3])) == [1, 2, 3]
    assert J.jsonable(pd.Series([1.0, np.nan])) == [1.0, None]
    # dict 的键一律转 str（JSON 键必须是字符串）
    assert J.jsonable({1: "a"}) == {"1": "a"}


def test_jsonable_is_valid_json() -> None:
    """整个结构必须能过 ``json.dumps(allow_nan=False)``。"""
    import json

    payload = {"nan": float("nan"), "inf": float("inf"), "nat": pd.NaT, "arr": np.array([1.0, np.nan])}
    text = json.dumps(J.jsonable(payload), allow_nan=False)
    assert "NaN" not in text and "Infinity" not in text


def test_jsonable_unknown_type_is_str() -> None:
    """未知类型兜底成 ``str``（不抛异常 —— 一个坏字段不该让整个响应 500）。"""

    class Weird:
        def __str__(self) -> str:
            return "weird"

    assert J.jsonable(Weird()) == "weird"
    assert J.jsonable(object()).startswith("<object object")


# ===========================================================================
# to_records
# ===========================================================================


def test_to_records_basic() -> None:
    """DataFrame → ``[{列: 值}]``。"""
    frame = pd.DataFrame({"a": [1.0, 2.0], "b": ["x", "y"]})
    assert J.to_records(frame) == [{"a": 1.0, "b": "x"}, {"a": 2.0, "b": "y"}]


def test_to_records_empty_and_none() -> None:
    """空表 / ``None`` 都给 ``[]``。"""
    assert J.to_records(None) == []
    assert J.to_records(pd.DataFrame()) == []


def test_to_records_limit() -> None:
    """``limit`` 截断。"""
    frame = pd.DataFrame({"a": range(10)})
    assert len(J.to_records(frame, limit=3)) == 3


# ===========================================================================
# Job / JobManager 状态机
# ===========================================================================


def test_job_snapshot_hides_result_until_done() -> None:
    """``result`` 只在 ``done`` 时下发。

    运行中把半成品 result 传出去会让前端渲染出「看起来正常但少了几列」的表。
    """
    job = J.Job(kind="x")
    job.result = {"partial": 1}
    assert job.snapshot()["result"] is None
    job.status = "done"
    assert job.snapshot()["result"] == {"partial": 1}


def test_job_progress_and_stop() -> None:
    """进度记录与取消判据。"""
    job = J.Job()
    assert job.should_stop() is False
    job.report(2, 5, "跑着呢")
    assert job.snapshot()["done"] == 2
    assert job.snapshot()["message"] == "跑着呢"
    job._stop.set()
    assert job.should_stop() is True


def test_manager_runs_and_reports() -> None:
    """成功任务：状态翻到 ``done`` 且带 result。"""
    mgr = J.JobManager(heavy_kinds=set())
    try:
        job = mgr.submit("t", {"p": 1}, lambda j: {"ok": True})
        for _ in range(200):
            if job.status in ("done", "failed"):
                break
            time.sleep(0.01)
        assert job.status == "done"
        assert job.result == {"ok": True}
        assert job.error == ""
    finally:
        mgr.shutdown()


def test_manager_captures_exception() -> None:
    """失败任务：``status == "failed"`` 时 ``error`` 必须已经写好。

    顺序约束：先写 ``error`` / ``finished_at``，最后才翻 ``status``。否则
    观察方看到 ``failed`` 立刻去读 ``error``，会拿到「失败了但没有原因」。
    """
    mgr = J.JobManager(heavy_kinds=set())
    try:

        def boom(job):
            raise ValueError("故意炸")

        job = mgr.submit("t", {}, boom)
        for _ in range(200):
            if job.status in ("done", "failed"):
                break
            time.sleep(0.01)
        assert job.status == "failed"
        assert "ValueError" in job.error
        assert "故意炸" in job.error
        # 关键：终态时 error 已经非空（同一个快照里自洽）
        snap = job.snapshot()
        assert snap["status"] == "failed" and snap["error"]
    finally:
        mgr.shutdown()


def test_manager_cancel_pending() -> None:
    """取消 ``pending`` 的任务：直接翻状态，``_run`` 开头会跳过它。"""
    mgr = J.JobManager(max_parallel=1, heavy_kinds=set())
    try:
        gate = threading.Event()

        def slow(job):
            gate.wait(5)
            return {"ran": True}

        first = mgr.submit("t", {}, slow)  # 占住唯一线程
        second = mgr.submit("t", {}, lambda j: {"ran": True})  # 排队
        assert mgr.cancel(second.id) is True
        assert second.status == "cancelled"
        gate.set()
        for _ in range(300):
            if first.status == "done":
                break
            time.sleep(0.01)
        assert first.status == "done"
        assert second.result is None  # 从未执行
    finally:
        mgr.shutdown()


def test_manager_cancel_done_returns_false() -> None:
    """已终态的任务取消返回 ``False``。"""
    mgr = J.JobManager(heavy_kinds=set())
    try:
        job = mgr.submit("t", {}, lambda j: 1)
        for _ in range(200):
            if job.status == "done":
                break
            time.sleep(0.01)
        assert mgr.cancel(job.id) is False
        assert mgr.cancel("nonexistent") is False
    finally:
        mgr.shutdown()


def test_manager_heavy_kinds_use_separate_pool() -> None:
    """重任务走独立池 —— 不会堵住轻任务。"""
    mgr = J.JobManager(max_parallel=2, heavy_kinds={"heavy"})
    try:
        gate = threading.Event()
        light_done = threading.Event()

        def blocking(job):
            gate.wait(5)
            return 1

        def quick(job):
            light_done.set()
            return 2

        mgr.submit("heavy", {}, blocking)  # 占住重池（1 路）
        mgr.submit("heavy", {}, blocking)  # 排队等重池
        mgr.submit("light", {}, quick)
        assert light_done.wait(3), "轻任务被重任务堵住了"
        gate.set()
    finally:
        mgr.shutdown()


def test_manager_history_newest_first() -> None:
    """历史列表新的在前，且不含 ``result``（避免塞几十 MB）。"""
    mgr = J.JobManager(heavy_kinds=set())
    try:
        ids = []
        for i in range(3):
            job = mgr.submit("t", {"i": i}, lambda j: {"big": "x" * 1000})
            ids.append(job.id)
            for _ in range(200):
                if job.status in ("done", "failed"):
                    break
                time.sleep(0.01)
        runs = mgr.history()
        assert [r["id"] for r in runs] == list(reversed(ids))
        assert all("result" not in r for r in runs)
        # error 只下发布尔值
        assert all(isinstance(r["error"], bool) for r in runs)
    finally:
        mgr.shutdown()


def test_manager_history_filters_by_kind() -> None:
    """按类型过滤。"""
    mgr = J.JobManager(heavy_kinds=set())
    try:
        mgr.submit("a", {}, lambda j: 1)
        mgr.submit("b", {}, lambda j: 2)
        for _ in range(300):
            if len(mgr.history(limit=10)) == 2:
                break
            time.sleep(0.01)
        assert [r["kind"] for r in mgr.history(kind="a")] == ["a"]
        assert len(mgr.history(limit=1)) == 1
    finally:
        mgr.shutdown()


def test_manager_get_unknown_returns_none() -> None:
    """未知 ID 返回 ``None``。"""
    mgr = J.JobManager(heavy_kinds=set())
    try:
        assert mgr.get("nope") is None
    finally:
        mgr.shutdown()


# ===========================================================================
# frame_payload / series_payload
# ===========================================================================


def test_frame_payload_shape() -> None:
    """列名 + 行数组 + 裁剪前行数。"""
    frame = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    got = P.frame_payload(frame, limit=2)
    assert got["columns"] == ["a", "b"]
    assert got["rows"] == [[1, "x"], [2, "y"]]
    assert got["total"] == 3  # 裁剪前


def test_frame_payload_none_and_empty() -> None:
    """``None`` 给空；空表保留列名（前端表头稳定）。"""
    assert P.frame_payload(None) == {"columns": [], "rows": [], "total": 0}
    empty = P.frame_payload(pd.DataFrame(columns=["a", "b"]))
    assert empty["columns"] == ["a", "b"]
    assert empty["rows"] == [] and empty["total"] == 0


def test_frame_payload_default_cap() -> None:
    """默认上限 :data:`P.MAX_TABLE_ROWS`。"""
    frame = pd.DataFrame({"a": range(P.MAX_TABLE_ROWS + 500)})
    got = P.frame_payload(frame)
    assert len(got["rows"]) == P.MAX_TABLE_ROWS
    assert got["total"] == P.MAX_TABLE_ROWS + 500


def test_frame_payload_limit_zero_means_all() -> None:
    """``limit=0`` 表示不限行（历史契约），不是「返回 0 行」。"""
    frame = pd.DataFrame({"a": range(P.MAX_TABLE_ROWS + 500)})
    assert len(P.frame_payload(frame, limit=0)["rows"]) == P.MAX_TABLE_ROWS + 500


def test_frame_payload_series_values_are_jsonable() -> None:
    """NaN 单元格变成 ``None``，行数组仍能 ``json.dumps``。"""
    import json

    frame = pd.DataFrame({"a": [1.0, np.nan, np.inf]})
    got = P.frame_payload(frame)
    assert got["rows"][1][0] is None
    assert got["rows"][2][0] is None
    json.dumps(got, allow_nan=False)


def test_series_payload_basic() -> None:
    """``{dates, values}``，日期格式化为 ``YYYY-MM-DD``。"""
    s = pd.Series([1.0, 2.0], index=pd.to_datetime(["2024-01-02", "2024-01-03"]))
    got = P.series_payload(s)
    assert got["dates"] == ["2024-01-02", "2024-01-03"]
    assert got["values"] == [1.0, 2.0]


def test_series_payload_empty() -> None:
    """空 / ``None`` 都给空列表。"""
    assert P.series_payload(None) == {"dates": [], "values": []}
    assert P.series_payload(pd.Series([], dtype=float)) == {"dates": [], "values": []}
    # 全 NaN 也算空（dropna 后没有点）
    assert P.series_payload(pd.Series([np.nan], index=pd.to_datetime(["2024-01-01"]))) == {"dates": [], "values": []}


def test_series_payload_thins_not_truncates() -> None:
    """**超过上限时等距抽稀，不是截断。**

    截断会让图表在中间就结束，看起来像「数据只到那时」，而实际是后面被砍了。
    """
    n = P.MAX_SERIES_POINTS * 2
    idx = pd.bdate_range("2000-01-03", periods=n)
    s = pd.Series(np.linspace(1.0, 3.0, n), index=idx)
    got = P.series_payload(s)
    assert len(got["values"]) <= P.MAX_SERIES_POINTS + 1
    # 末点必须保留（那正是「现在净值多少」的答案）
    assert got["dates"][-1] == idx[-1].strftime("%Y-%m-%d")
    assert got["values"][-1] == pytest.approx(3.0)
    # 首点也在
    assert got["dates"][0] == idx[0].strftime("%Y-%m-%d")
    # 抽稀后不应出现重复日期（重复点会让 ECharts 画出垂直回折线）
    assert len(got["dates"]) == len(set(got["dates"]))


def test_series_payload_under_limit_unchanged() -> None:
    """没超上限时逐点保留。"""
    idx = pd.bdate_range("2024-01-01", periods=50)
    s = pd.Series(np.arange(50.0), index=idx)
    got = P.series_payload(s)
    assert len(got["values"]) == 50


# ===========================================================================
# factor_ic_report_payload
# ===========================================================================


def _ic_frame(n: int = 3, with_ci: bool = True) -> pd.DataFrame:
    """构造 ``factor_ic_report`` 形状的表。"""
    frame = pd.DataFrame(
        {
            "factor": [f"f{i}" for i in range(n)],
            "ic": [0.01 * (i + 1) * (1 if i % 2 == 0 else -1) for i in range(n)],
            "ic_ir": [0.1 * (i + 1) for i in range(n)],
            "ic_pos_ratio": [0.5] * n,
            "n_periods": [100] * n,
            "direction": ["正向"] * n,
            "validity": ["有效"] * n,
            "stability": ["稳定"] * n,
            "start": ["2010-01-01"] * n,
            "end": ["2026-01-01"] * n,
            "freq": [20] * n,
            "computed_at": [pd.Timestamp("2026-01-02")] * n,
        }
    )
    if with_ci:
        frame["ci_low"] = [0.001] * n
        frame["ci_high"] = [0.02] * n
        frame["ci_width"] = [0.019] * n
        frame["ci_significant"] = pd.Series([True, False, None][:n], dtype=object)
    return frame


def test_factor_ic_report_payload_sorts_by_abs_ic() -> None:
    """按 ``|IC|`` 降序，且不暴露内部列。"""
    got = P.factor_ic_report_payload(_ic_frame(4))
    ics = [row[1] for row in got["table"]["rows"]]
    assert ics == sorted(ics, key=abs, reverse=True)
    assert "computed_at" not in got["table"]["columns"]
    assert "因子" in got["table"]["columns"]


def test_factor_ic_report_payload_counts_significant() -> None:
    """``ci_significant`` 有 ``None`` 时不能变 ``pd.NA`` 传播。

    ``pd.NA`` 直接参与 ``sum()`` 会得到 ``pd.NA`` 而不是数字。
    """
    got = P.factor_ic_report_payload(_ic_frame(3))
    assert got["n_significant"] == 1  # 只有一个 True
    assert got["with_ci"] is True
    assert isinstance(got["n_rows"], int) and got["n_rows"] == 3


def test_factor_ic_report_payload_without_ci() -> None:
    """没跑置信区间时 ``with_ci=False``（前端显示「—」而不是 0）。"""
    got = P.factor_ic_report_payload(_ic_frame(3, with_ci=False))
    assert got["with_ci"] is False
    assert got["n_significant"] == 0


def test_factor_ic_report_payload_params() -> None:
    """口径参数从第一行取。"""
    got = P.factor_ic_report_payload(_ic_frame(2))
    assert got["params"]["start"] == "2010-01-01"
    assert got["params"]["freq"] == 20


def test_factor_ic_report_payload_empty_keeps_columns() -> None:
    """**空表也按展示列裁剪** —— 否则有数据与无数据时表头不一致。"""
    empty = _ic_frame(0)
    got = P.factor_ic_report_payload(empty)
    assert got["n_rows"] == 0 and got["params"] is None
    assert "因子" in got["table"]["columns"]
    assert "computed_at" not in got["table"]["columns"]


def test_factor_ic_report_payload_none() -> None:
    """``None`` 输入给空结构。"""
    got = P.factor_ic_report_payload(None)
    assert got == {"table": P.frame_payload(None), "params": None, "n_rows": 0, "n_significant": 0, "with_ci": False}


# ===========================================================================
# HTTP 路由（只打不依赖重算的端点）
# ===========================================================================


@pytest.fixture
def client() -> TestClient:
    """每个测试一个干净的应用（独立 JobManager，不共享历史）。"""
    app = create_app()
    with TestClient(app) as c:
        yield c


def test_health(client: TestClient) -> None:
    """健康检查。"""
    r = client.get("/api/health")
    assert r.status_code == 200 and r.json() == {"status": "ok"}


def test_root_lists_endpoints(client: TestClient) -> None:
    """根路径给接口清单（本项目未附前端构建产物）。"""
    r = client.get("/")
    assert r.status_code == 200
    assert "/api/meta" in r.json()["api"]


def test_meta_has_required_keys(client: TestClient) -> None:
    """``/api/meta`` 含前端建界面所需的全部枚举。"""
    got = client.get("/api/meta").json()
    for key in ("strategies", "benches", "pools", "main_indicators", "sub_indicators", "indicators", "indicator_params", "job_kinds"):
        assert key in got, key
    # 策略的 defaults 必须来自类的 DEFAULT_PARAMS，不是猜的
    by_name = {s["name"]: s for s in got["strategies"]}
    assert "单均线策略" in by_name
    assert by_name["单均线策略"]["defaults"] == {"period": 20}
    assert by_name["双均线策略"]["defaults"] == {"short_period": 2, "long_period": 23}


def test_meta_boll_mult_is_not_guessed(client: TestClient) -> None:
    """**回归**：布林带的 ``mult`` 默认必须是 2.0，不是猜出来的 20。

    前端曾按参数名猜默认值（含 ``short`` → 2、含 ``long`` → 23、其余 20），
    于是 ``mult`` 被填成 20 —— 带宽 20 倍标准差，永不触发信号且不报错。
    """
    got = client.get("/api/meta").json()
    boll = next(s for s in got["strategies"] if s["name"] == "布林带策略")
    assert boll["defaults"]["mult"] == 2.0


def test_job_kinds_match_handlers(client: TestClient) -> None:
    """``meta.job_kinds`` 与 ``KIND_HANDLERS`` 一致。"""
    from quant1.web.tasks import KIND_HANDLERS

    assert client.get("/api/meta").json()["job_kinds"] == sorted(KIND_HANDLERS)


def test_submit_unknown_kind_400(client: TestClient) -> None:
    """未知任务类型 400，并列出可选项。"""
    r = client.post("/api/jobs", json={"kind": "bogus", "params": {}})
    assert r.status_code == 400
    assert "bogus" in r.json()["detail"]


def test_job_lifecycle_via_http(client: TestClient, monkeypatch) -> None:
    """提交 → 轮询 → 完成 → 进历史。

    用一个**假的轻任务**替换 handler，不跑真实计算。
    """
    import quant1.web.server as S
    from quant1.web.tasks import KIND_HANDLERS

    monkeypatch.setitem(KIND_HANDLERS, "score", lambda job: {"hello": job.params.get("x")})
    r = client.post("/api/jobs", json={"kind": "score", "params": {"x": 42}})
    assert r.status_code == 200
    job_id = r.json()["id"]

    for _ in range(200):
        snap = client.get(f"/api/jobs/{job_id}").json()
        if snap["status"] in ("done", "failed"):
            break
        time.sleep(0.01)
    assert snap["status"] == "done"
    assert snap["result"] == {"hello": 42}
    assert snap["error"] == ""
    assert client.get("/api/history").json()["runs"][0]["id"] == job_id
    del S


def test_job_not_found_404(client: TestClient) -> None:
    """未知任务 404。"""
    assert client.get("/api/jobs/nope").status_code == 404
    assert client.post("/api/jobs/nope/cancel").status_code == 404


def test_compare_rejects_non_full_market(client: TestClient, monkeypatch) -> None:
    """**回归**：非 ``full_market`` 的任务不能对比。

    只有 full_market 的结果里有 ``summary``。别的类型拿到这里会得到
    ``summary=None``，前端立刻在 ``table.columns`` 上崩 —— 报 400 比让它
    崩在半路好。
    """
    from quant1.web.tasks import KIND_HANDLERS

    monkeypatch.setitem(KIND_HANDLERS, "score", lambda job: {"table": {}})
    ids = []
    for _ in range(2):
        ids.append(client.post("/api/jobs", json={"kind": "score", "params": {}}).json()["id"])
    for _ in range(200):
        if all(client.get(f"/api/jobs/{i}").json()["status"] == "done" for i in ids):
            break
        time.sleep(0.01)
    r = client.get(f"/api/jobs/{ids[0]}/compare/{ids[1]}")
    assert r.status_code == 400
    assert "full_market" in r.json()["detail"]


def test_stock_endpoint_real(client: TestClient) -> None:
    """真实库取 K 线：返回表格型载荷 + 规范化后的参数。"""
    r = client.get("/api/stock/600519?limit=20")
    assert r.status_code == 200
    got = r.json()
    assert got["code"] == "600519"
    assert got["total"] == 20
    assert "close" in got["columns"]
    assert "params" in got and isinstance(got["params"], dict)
    # 指标列确实算出来了
    assert any(c.startswith("sma_") for c in got["columns"])


def test_stock_endpoint_bad_params_falls_back(client: TestClient) -> None:
    """**坏参数不该让图表 400** —— 退回默认值。"""
    r = client.get("/api/stock/600519?limit=5&params=not-json")
    assert r.status_code == 200
    r2 = client.get('/api/stock/600519?limit=5&params={"macd_fast": 8}')
    assert r2.status_code == 200
    assert r2.json()["params"]["macd_fast"] == 8


def test_stock_endpoint_missing_404(client: TestClient) -> None:
    """库里没有的代码 404。"""
    assert client.get("/api/stock/999999").status_code == 404


def test_freshness_endpoint(client: TestClient) -> None:
    """新鲜度端点返回三层结构。"""
    r = client.get("/api/freshness")
    assert r.status_code == 200
    got = r.json()
    assert set(got) >= {"as_of", "market", "finance", "stale"}
    assert got["market"]["latest"]


def test_factor_ic_report_endpoint(client: TestClient) -> None:
    """已落库的 IC 结果能读出来。"""
    r = client.get("/api/factor-ic/report")
    assert r.status_code == 200
    got = r.json()
    assert got["n_rows"] >= 0
    assert "table" in got and "with_ci" in got


def test_openapi_schema_builds(client: TestClient) -> None:
    """OpenAPI schema 能生成（路由签名合法）。"""
    r = client.get("/openapi.json")
    assert r.status_code == 200
    assert "/api/jobs" in r.json()["paths"]
