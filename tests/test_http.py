"""HTTP 客户端：重试所有权、退避与 session 复用。

为什么必须能离线测重试
----------------------
旧项目把重试逻辑埋在真实网络调用里，测重试要跑真实网络 —— 于是**根本没测**
（实测旧项目 17 个 HTTP 测试里，重试相关的一条都没有）。新实现把
``session`` / ``retries`` / ``backoff`` 都做成参数，用假 session 就能覆盖
每条分支。

对应旧项目 ``tests/test_http_client.py``（17 个测试）与
``tests/test_fetch_requests.py``（4 个测试）。
"""

from __future__ import annotations

import threading

import pytest

from quant1.data import http as H


class _Resp:
    """最小响应替身。"""

    def __init__(self, status_code: int = 200, payload=None):
        self.status_code = status_code
        self._payload = payload

    def json(self):
        """返回预设载荷。"""
        if isinstance(self._payload, BaseException):
            raise self._payload
        return self._payload


class _Session:
    """记录调用并按脚本返回。"""

    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.calls: list[tuple[str, dict]] = []

    def get(self, url, **kwargs):
        """按脚本返回或抛异常。"""
        self.calls.append((url, kwargs))
        if not self.outcomes:
            return _Resp(200)
        out = self.outcomes.pop(0)
        if isinstance(out, BaseException):
            raise out
        return out


# ===========================================================================
# 基础约定
# ===========================================================================


def test_http_get_passes_timeout_and_kwargs() -> None:
    """超时与额外参数要透传给 ``session.get``。"""
    sess = _Session(_Resp(200))
    H.http_get("https://x/y", timeout=(1.0, 2.0), session=sess, params={"a": 1})
    _, kw = sess.calls[0]
    assert kw["timeout"] == (1.0, 2.0)
    assert kw["params"] == {"a": 1}


def test_default_timeout_is_a_pair() -> None:
    """默认超时是 ``(连接, 读取)`` 二元组，不是单个数字。

    ``requests`` 两种都接受，但单数字无法区分「连不上」和「读得慢」，
    而这两者的合理阈值差一个量级。
    """
    assert isinstance(H.DEFAULT_TIMEOUT, tuple) and len(H.DEFAULT_TIMEOUT) == 2
    sess = _Session(_Resp(200))
    H.http_get("https://x/y", session=sess)
    assert sess.calls[0][1]["timeout"] == H.DEFAULT_TIMEOUT


# ===========================================================================
# 重试策略
# ===========================================================================


def test_retryable_status_is_retried_then_succeeds() -> None:
    """5xx 重试，最终成功则返回 200。"""
    sess = _Session(_Resp(503), _Resp(502), _Resp(200, {"ok": True}))
    resp = H.http_get("https://x/y", retries=3, backoff=0.0, session=sess)
    assert resp.status_code == 200
    assert len(sess.calls) == 3


def test_client_errors_are_not_retried() -> None:
    """**4xx 不重试**，直接返回给调用方判断。

    部分接口用 4xx 表示「无数据」而不是错误 —— 重试只会浪费时间并且
    把「没有数据」变成「抓取失败」。
    """
    sess = _Session(_Resp(404), _Resp(200))
    resp = H.http_get("https://x/y", retries=3, backoff=0.0, session=sess)
    assert resp.status_code == 404
    assert len(sess.calls) == 1, "4xx 不该重试"


def test_network_errors_are_retried() -> None:
    """连接错误 / 超时属于可重试异常。"""
    import requests

    sess = _Session(requests.ConnectionError("断网"), _Resp(200))
    resp = H.http_get("https://x/y", retries=3, backoff=0.0, session=sess)
    assert resp.status_code == 200
    assert len(sess.calls) == 2


def test_retries_exhausted_raises_with_url() -> None:
    """重试耗尽抛 ``FetchError``，且带上 URL 与尝试次数。"""
    sess = _Session(*[_Resp(500)] * 3)
    with pytest.raises(H.FetchError) as ei:
        H.http_get("https://x/y", retries=3, backoff=0.0, session=sess)
    assert ei.value.url == "https://x/y"
    assert ei.value.attempts == 3
    assert len(sess.calls) == 3


def test_fetch_error_preserves_cause() -> None:
    """``FetchError`` 保留原始异常为 ``last``。

    旧实现只抛 ``FetchError(str(e))``，调用方拿不到根因（连接错误 / 超时 /
    HTTP 状态码），排查只能靠日志。
    """
    import requests

    boom = requests.Timeout("读超时")
    sess = _Session(boom)
    with pytest.raises(H.FetchError) as ei:
        H.http_get("https://x/y", retries=1, backoff=0.0, session=sess)
    assert ei.value.last is boom
    assert "Timeout" in str(ei.value)


def test_retries_one_sends_exactly_one_request() -> None:
    """``retries=1`` 表示**不重试**，只发一次请求。"""
    sess = _Session(_Resp(500))
    with pytest.raises(H.FetchError):
        H.http_get("https://x/y", retries=1, backoff=0.0, session=sess)
    assert len(sess.calls) == 1


def test_retries_zero_is_clamped_to_one() -> None:
    """``retries=0`` 夹到 1，不是「一次都不发」。"""
    sess = _Session(_Resp(200))
    H.http_get("https://x/y", retries=0, backoff=0.0, session=sess)
    assert len(sess.calls) == 1


def test_backoff_is_exponential(monkeypatch) -> None:
    """退避是 ``base * 2**attempt``（指数，不是线性）。

    线性退避在长时间限流下会在第 3~4 次就开始硬撞，而被限流的站点通常需要
    等比放大的等待。
    """
    sleeps: list[float] = []
    monkeypatch.setattr(H.time, "sleep", lambda s: sleeps.append(s))
    sess = _Session(*[_Resp(500)] * 4)
    with pytest.raises(H.FetchError):
        H.http_get("https://x/y", retries=4, backoff=0.5, session=sess)
    assert sleeps == [0.5, 1.0, 2.0]


def test_no_sleep_after_last_attempt(monkeypatch) -> None:
    """最后一次失败后不再睡 —— 没有下一次了。"""
    sleeps: list[float] = []
    monkeypatch.setattr(H.time, "sleep", lambda s: sleeps.append(s))
    sess = _Session(_Resp(500), _Resp(500))
    with pytest.raises(H.FetchError):
        H.http_get("https://x/y", retries=2, backoff=1.0, session=sess)
    assert sleeps == [1.0]


# ===========================================================================
# session 复用
# ===========================================================================


def test_session_is_singleton_within_process() -> None:
    """``get_session`` 返回同一个对象（复用连接池）。"""
    H.close_session()
    try:
        a = H.get_session()
        b = H.get_session()
        assert a is b
    finally:
        H.close_session()


def test_session_has_browser_user_agent() -> None:
    """UA 必须像浏览器 —— 部分财经站点直接拒绝 python-requests 的默认 UA。"""
    H.close_session()
    try:
        sess = H.get_session()
        assert "Mozilla" in sess.headers["User-Agent"]
        assert "python-requests" not in sess.headers["User-Agent"].lower()
    finally:
        H.close_session()


def test_close_session_is_idempotent() -> None:
    """重复关闭不报错，且之后能重新建立。"""
    H.close_session()
    H.close_session()
    sess = H.get_session()
    assert sess is not None
    H.close_session()


def test_session_creation_is_thread_safe() -> None:
    """多线程并发取 session 只创建一个（锁保护）。

    没有锁时两个线程可能各自 ``Session()``，其中一个泄漏并丢失连接池。
    """
    H.close_session()
    seen: list[int] = []
    lock = threading.Lock()
    barrier = threading.Barrier(8)

    def worker() -> None:
        barrier.wait()
        s = H.get_session()
        with lock:
            seen.append(id(s))

    try:
        threads = [threading.Thread(target=worker) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert len(set(seen)) == 1, f"创建了 {len(set(seen))} 个 session"
    finally:
        H.close_session()


def test_explicit_session_overrides_global() -> None:
    """传了 ``session`` 就不碰全局单例（测试隔离的前提）。"""
    H.close_session()
    sess = _Session(_Resp(200))
    H.http_get("https://x/y", session=sess)
    assert len(sess.calls) == 1
    # 全局 session 不该因此被创建
    assert H._session is None


# ===========================================================================
# http_get_json
# ===========================================================================


def test_http_get_json_parses() -> None:
    """解析 JSON 载荷。"""
    sess = _Session(_Resp(200, {"a": 1}))
    assert H.http_get_json("https://x/y", session=sess) == {"a": 1}


def test_http_get_json_wraps_decode_error() -> None:
    """JSON 解析失败包成 ``FetchError``（不是静默返回 ``None``）。

    财经接口常在限流时返回 HTML，``json.loads`` 抛 ``JSONDecodeError``。
    包成 ``FetchError`` 能让调用方用同一个 ``except`` 处理「抓不到」与
    「抓到了但不是 JSON」；而返回 ``None`` 会把两者混成同一个结果。
    """
    import json

    sess = _Session(_Resp(200, json.JSONDecodeError("bad", "x", 0)))
    with pytest.raises(H.FetchError) as ei:
        H.http_get_json("https://x/y", session=sess)
    assert isinstance(ei.value.last, json.JSONDecodeError)


def test_http_get_json_raises_on_exhausted_retries() -> None:
    """``http_get_json`` 也要在重试耗尽时抛 ``FetchError``。"""
    sess = _Session(*[_Resp(500)] * 2)
    with pytest.raises(H.FetchError):
        H.http_get_json("https://x/y", retries=2, backoff=0.0, session=sess)


# ===========================================================================
# 重试所有权不被放大
# ===========================================================================


def test_fetch_helpers_do_not_amplify_retries() -> None:
    """抓取层不能再写一层重试。

    两层重试会相乘：外层 3 次 × 内层 3 次 = 9 次真实请求，被限流的站点
    会直接封 IP。重试只在 :func:`http_get` 一处发生。
    """
    import inspect

    from quant1.data import http as H2

    src = inspect.getsource(H2.http_get)
    assert "retries" in src and "for attempt in range" in src
    # ``fetch_one`` 不该自己写重试循环
    from quant1.data.fetch import sina_stock as SS

    fetched = inspect.getsource(SS.fetch_one)
    assert "for attempt" not in fetched, "fetch_one 自己写了重试循环，会与 http_get 相乘"


def test_fake_session_does_not_need_network() -> None:
    """整套重试测试**不需要网络** —— 这是新实现相对旧实现的关键改进。

    旧项目 17 个 HTTP 测试里没有一条覆盖重试，因为重试逻辑埋在真实调用里。
    """
    sess = _Session(*[_Resp(503), _Resp(503), _Resp(200)])
    resp = H.http_get("https://example.invalid/x", retries=3, backoff=0.0, session=sess)
    assert resp.status_code == 200
    assert all("example.invalid" in url for url, _ in sess.calls)
