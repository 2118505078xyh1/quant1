"""任务的状态、执行、取消与历史留存。

**唯一定位：状态机 + 序列化，不含任何领域算法。** 所有数字来自
``factors`` / ``strategy`` / ``data``，见 :mod:`quant1.web.tasks`。
"""

from __future__ import annotations

import threading
import time
import traceback
import uuid
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

__all__ = ["HEAVY_KINDS", "MAX_PARALLEL_JOBS", "Job", "JobManager", "jsonable", "to_records"]

#: 轻任务（K 线 / 单股回测 / 评分）的并行线程数。
MAX_PARALLEL_JOBS = 4

#: 重任务类型。
#:
#: 全市场回测 / 因子 IC 单次峰值可达数 GB，并发跑两个就可能把 16GB 机器打爆。
#: 这类任务走**独立的单线程池**，轻任务仍走主池，不会互相堵住。
HEAVY_KINDS = frozenset({"full_market", "factor_ic"})


def jsonable(value: Any) -> Any:
    """把 numpy / pandas 标量转成可 JSON 序列化的原生类型。

    Args:
        value: 任意值。

    Returns:
        原生 Python 类型。

    Note:
        **非有限浮点转 ``None``，不是 ``NaN`` / ``Infinity`` 字面量。**
        ``json.dumps(float("nan"))`` 默认产出 ``NaN`` —— 那不是合法 JSON，
        ``JSON.parse`` 在浏览器里直接抛错。转 ``None`` 至少前端能渲染成空。

        ``pd.NaT`` 也是 ``pd.Timestamp`` 的实例，但 ``strftime`` 会给出
        ``"NaT"`` 字符串而不是报错 —— 显式先判 ``pd.isna``。
    """
    if value is None or value is pd.NaT:
        # ``pd.NaT`` 必须**显式**先判。它不是 ``pd.Timestamp`` 的实例
        # （``type(pd.NaT).__mro__`` 是 ``NaTType -> datetime.datetime``），
        # 所以会一路落到末尾的 ``str(value)`` 变成字符串 ``"NaT"`` ——
        # 前端看到字面量 "NaT" 而不是空，且没有任何报错线索。
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if not np.isfinite(number):
            return None
        return number
    if isinstance(value, pd.Timestamp):
        return None if pd.isna(value) else value.strftime("%Y-%m-%d")
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return [jsonable(v) for v in value.tolist()]
    if isinstance(value, pd.Series):
        return [jsonable(v) for v in value.tolist()]
    return str(value)


def to_records(frame: pd.DataFrame | None, limit: int | None = None) -> list[dict[str, Any]]:
    """把 DataFrame 转成 ``[{列名: 值}]``。

    Args:
        frame: 源表；``None`` 或空表返回 ``[]``。
        limit: 最多多少行；``None`` 表示不限。

    Returns:
        list[dict]: 每行一个字典。
    """
    if frame is None or frame.empty:
        return []
    subset = frame.head(limit) if limit else frame
    return [{str(col): jsonable(val) for col, val in row.items()} for row in subset.to_dict(orient="records")]


@dataclass
class Job:
    """一次后台任务的状态与结果。

    Attributes:
        id: 12 位十六进制 ID。
        kind: 任务类型（:data:`quant1.web.server` 的 ``_KIND_HANDLERS`` 键）。
        params: 提交时的原始参数。
        status: ``pending`` / ``running`` / ``done`` / ``failed`` / ``cancelled``。
        progress: ``(已完成, 总数, 文本)``。
        message: 最近一条进度文本。
        result: 任务产出（已可 JSON 序列化）。
        error: 失败时的 ``traceback.format_exc()``。
        created_at: 提交时刻（``time.time()``）。
        finished_at: 结束时刻。
    """

    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    kind: str = ""
    params: dict[str, Any] = field(default_factory=dict)
    status: str = "pending"
    progress: tuple[int, int, str] = (0, 0, "")
    message: str = ""
    result: Any = None
    error: str = ""
    created_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    _stop: threading.Event = field(default_factory=threading.Event, repr=False)

    def should_stop(self) -> bool:
        """供计算函数轮询的取消判据。

        Returns:
            bool: 是否已请求取消。
        """
        return self._stop.is_set()

    def report(self, done: int, total: int, message: str = "") -> None:
        """记录进度。

        Args:
            done: 已完成阶段数。
            total: 总阶段数。
            message: 展示文本。
        """
        self.progress = (int(done), int(total), message)
        self.message = message

    def snapshot(self) -> dict[str, Any]:
        """转成给前端的快照。

        Returns:
            dict: 含 ``result`` / ``error`` / 进度与耗时。

        Note:
            ``result`` 只在 ``status == "done"`` 时下发。运行中把半成品
            ``result`` 传出去会让前端渲染出「看起来正常但少了几列」的表。
        """
        done, total, text = self.progress
        return {
            "id": self.id,
            "kind": self.kind,
            "params": jsonable(self.params),
            "status": self.status,
            "done": done,
            "total": total,
            "message": text,
            "result": self.result if self.status == "done" else None,
            "error": self.error,
            "elapsed": round((self.finished_at or time.time()) - self.created_at, 2),
        }


class JobManager:
    """后台任务的提交、执行、取消与历史留存。

    Args:
        max_parallel: 轻任务线程数。
        heavy_kinds: 走独立单线程池的重任务类型；``None`` 用
            :data:`HEAVY_KINDS`。测试可传空集合来关闭分流。
    """

    def __init__(self, max_parallel: int = MAX_PARALLEL_JOBS, heavy_kinds: Iterable[str] | None = None) -> None:
        self._pool = ThreadPoolExecutor(max_workers=max_parallel, thread_name_prefix="job")
        # 重任务固定 1 路：两个全市场任务并行会把内存峰值翻倍，而它们本来
        # 就是分钟级的长任务，排队比 OOM 更可接受。
        self._heavy_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="job-heavy")
        self._heavy_kinds = frozenset(HEAVY_KINDS if heavy_kinds is None else heavy_kinds)
        self._jobs: dict[str, Job] = {}
        self._order: list[str] = []
        self._lock = threading.Lock()

    def submit(self, kind: str, params: dict[str, Any], func: Callable[[Job], Any]) -> Job:
        """提交一个任务并立即返回。

        Args:
            kind: 任务类型。
            params: 原始参数。
            func: 执行函数，形如 ``func(job) -> 可序列化结果``。

        Returns:
            Job: 刚创建的任务（``status == "pending"``）。
        """
        job = Job(kind=kind, params=params)
        with self._lock:
            self._jobs[job.id] = job
            self._order.append(job.id)
        executor = self._heavy_pool if kind in self._heavy_kinds else self._pool
        executor.submit(self._run, job, func)
        return job

    def _run(self, job: Job, func: Callable[[Job], Any]) -> None:
        """在池线程里执行一个任务，捕获全部异常。

        Args:
            job: 任务。
            func: 执行函数。

        Note:
            **``status`` 必须最后赋值。** 前端与测试都靠轮询 ``status``
            判断任务是否结束。像 ``status == "failed"`` 这样的判据一旦先
            成立，观察方会立刻去读 ``error`` —— 若此时 ``error`` 还是空的，
            就得到「失败了但没有原因」这种自相矛盾的快照。所以先写
            ``error`` / ``finished_at``，最后才把 ``status`` 翻成终态。

            ``BaseException`` 也捕获：``job.should_stop()`` 抛出的
            ``KeyboardInterrupt`` 会穿出 ``except Exception``，让任务永远
            停在 ``running``（线程池不会重试），前端无限轮询。
        """
        with self._lock:
            if job.status == "cancelled":
                return
            job.status = "running"
        try:
            job.result = func(job)
            with self._lock:
                job.finished_at = time.time()
                job.status = "cancelled" if job._stop.is_set() else "done"
        except Exception:
            with self._lock:
                job.error = traceback.format_exc()
                job.finished_at = time.time()
                job.status = "failed"
        except BaseException:  # noqa: BLE001 - 见 docstring：必须也兜住
            with self._lock:
                job.error = traceback.format_exc()
                job.finished_at = time.time()
                job.status = "failed"
        finally:
            if job.finished_at is None:
                job.finished_at = time.time()

    def get(self, job_id: str) -> Job | None:
        """按 ID 取任务。

        Args:
            job_id: 任务 ID。

        Returns:
            Job | None: 任务对象；不存在时 ``None``。
        """
        return self._jobs.get(job_id)

    def cancel(self, job_id: str) -> bool:
        """请求取消一个任务（协作式）。

        Args:
            job_id: 任务 ID。

        Returns:
            bool: 是否接受取消请求。已终态的任务返回 ``False``。

        Note:
            只置 ``_stop`` 事件 —— 真正停下要等计算函数在检查点轮询。对
            ``pending`` 的任务可以直接翻状态，因为它还没开始跑（线程池
            里排着队），``_run`` 开头会看到 ``cancelled`` 并直接返回。
        """
        job = self._jobs.get(job_id)
        if job is None:
            return False
        if job.status in ("done", "failed", "cancelled"):
            return False
        job._stop.set()
        if job.status == "pending":
            job.status = "cancelled"
            job.finished_at = time.time()
        return True

    def history(self, kind: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        """列出历史任务（新的在前）。

        Args:
            kind: 只看某一类；``None`` 表示全部。
            limit: 最多多少条。

        Returns:
            list[dict]: 轻量快照（不含 ``result``，避免把几十 MB 的净值表
            塞进历史列表响应）。

        Note:
            ``error`` 只下发布尔值 —— 完整 traceback 可能有几十行，历史列表
            里没人看，点进详情才有 :meth:`Job.snapshot` 的完整文本。
        """
        with self._lock:
            jobs = [self._jobs[jid] for jid in reversed(self._order)]
        picked = [j for j in jobs if kind is None or j.kind == kind][:limit]
        return [
            {
                "id": j.id,
                "kind": j.kind,
                "params": jsonable(j.params),
                "status": j.status,
                "created_at": j.created_at,
                "elapsed": round((j.finished_at or time.time()) - j.created_at, 2),
                "message": j.message,
                "error": bool(j.error),
            }
            for j in picked
        ]

    def shutdown(self) -> None:
        """停止两个线程池（不等待在跑的任务）。"""
        self._heavy_pool.shutdown(wait=False, cancel_futures=True)
        self._pool.shutdown(wait=False, cancel_futures=True)
