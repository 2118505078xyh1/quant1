"""HTTP 客户端：复用 session + 重试 + 明确异常。

从旧项目 ``data/http_client.py`` 迁移并重构。

旧实现的问题
------------
``FetchError`` 与 ``get_session`` 的模块级单例让「失败重试」与「连接池复用」
耦合。新实现把重试策略做成参数，便于测试（旧实现要跑真实网络才能测重试）。
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Sequence
from typing import Any

logger = logging.getLogger(__name__)

#: 默认 UA —— 部分财经站点会拒绝 python-requests 默认 UA。
DEFAULT_UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 " "(KHTML, like Gecko) Chrome/122.0 Safari/537.36"
#: 默认超时 ``(连接, 读取)`` 秒。
DEFAULT_TIMEOUT = (10.0, 30.0)
#: 默认重试次数与退避基数（秒）。退避是 ``base * 2**attempt``。
DEFAULT_RETRIES = 3
DEFAULT_BACKOFF = 0.6


class FetchError(RuntimeError):
    """抓取失败（重试耗尽）。

    Args:
        url: 出错的 URL。
        attempts: 实际尝试次数。
        last: 最后一次的异常。

    Note:
        保留原始异常为 ``__cause__``，调用方能拿到根因（连接错误 / 超时 /
        HTTP 状态码）。旧实现只抛 ``FetchError(str(e))``，根因丢了。
    """

    def __init__(self, url: str, attempts: int, last: BaseException) -> None:
        """记录 URL 与尝试次数。"""
        super().__init__(f"抓取失败（{attempts} 次）：{url} —— {type(last).__name__}: {last}")
        self.url = url
        self.attempts = attempts
        self.last = last


_session_lock = threading.Lock()
_session: Any = None


def get_session():
    """取全局 ``requests.Session``（线程安全，复用连接池）。

    Returns:
        requests.Session: 单例 session。
    """
    global _session
    import requests

    with _session_lock:
        if _session is None:
            s = requests.Session()
            s.headers.update({"User-Agent": DEFAULT_UA, "Accept": "*/*"})
            _session = s
        return _session


def close_session() -> None:
    """关闭并清空全局 session（测试/退出时调用）。"""
    global _session
    with _session_lock:
        if _session is not None:
            try:
                _session.close()
            except Exception:  # pragma: no cover - 关闭失败不该影响退出
                logger.debug("关闭 session 失败", exc_info=True)
            _session = None


def http_get(
    url: str,
    *,
    timeout: Sequence[float] = DEFAULT_TIMEOUT,
    retries: int = DEFAULT_RETRIES,
    backoff: float = DEFAULT_BACKOFF,
    session: Any = None,
    **kwargs: Any,
):
    """带重试的 GET。

    Args:
        url: 目标地址。
        timeout: 超时 ``(连接, 读取)``。
        retries: 尝试次数（``1`` 表示不重试）。
        backoff: 指数退避基数（秒）。
        session: 覆盖全局 session（测试用）。
        **kwargs: 透传给 ``session.get``。

    Returns:
        requests.Response: 状态码 2xx 的响应。

    Raises:
        FetchError: 重试耗尽。

    Note:
        **不自动 raise_for_status**，而是自己检查 —— 因为部分接口用 4xx 表示
        「无数据」而非错误，调用方需要看到状态码自行判断。
        但 5xx 与连接错误会重试。
    """
    import requests

    sess = session or get_session()
    last: BaseException | None = None
    attempts = max(1, int(retries))
    for attempt in range(attempts):
        try:
            resp = sess.get(url, timeout=timeout, **kwargs)
        except (requests.RequestException, OSError) as exc:
            last = exc
            logger.debug("GET 失败（第 %d/%d 次）%s：%s", attempt + 1, attempts, url, exc)
        else:
            # 5xx 才重试；4xx 直接返回给调用方判断
            if resp.status_code < 500:
                return resp
            last = RuntimeError(f"HTTP {resp.status_code}")
            logger.debug("GET 返回 %d（第 %d/%d 次）%s", resp.status_code, attempt + 1, attempts, url)
        if attempt + 1 < attempts:
            time.sleep(backoff * (2**attempt))
    if last is None:  # pragma: no cover - 逻辑上不可达
        last = RuntimeError("未知错误")
    raise FetchError(url, attempts, last)


def http_get_json(url: str, **kwargs: Any) -> Any:
    """GET 并解析 JSON。

    Args:
        url: 目标地址。
        **kwargs: 透传给 :func:`http_get`。

    Returns:
        Any: 解析结果。

    Raises:
        FetchError: 抓取失败或 JSON 解析失败。

    Note:
        JSON 解析失败也包成 ``FetchError`` —— 财经接口常在限流时返回 HTML，
        ``json.loads`` 会抛 ``JSONDecodeError``，调用方通常不单独处理它。
    """
    resp = http_get(url, **kwargs)
    try:
        return resp.json()
    except ValueError as exc:
        raise FetchError(url, 1, exc) from exc


__all__ = [
    "DEFAULT_BACKOFF",
    "DEFAULT_RETRIES",
    "DEFAULT_TIMEOUT",
    "DEFAULT_UA",
    "FetchError",
    "close_session",
    "get_session",
    "http_get",
    "http_get_json",
]
