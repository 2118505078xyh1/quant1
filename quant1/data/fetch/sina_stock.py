"""新浪财经 A 股个股日线抓取。

从旧项目 ``data/stock_a_sina.py``（475 行）+ ``data/JavaScript_sina.py``
（446 行）迁移。**核心逻辑不变**，因为新浪接口就那几个 URL，改地址就抓不到。

旧实现踩过并已修的坑（全部保留修法）
------------------------------------
1. **``parse_symbol`` 白名单**：``"01356"`` —— 放开 ``5``（沪市 ETF 512690）
   与 ``1``（深市 ETF 159915）。旧代码只允许 ``0/3/6``，导致 ETF 永远抓不到。
2. **``fetch_shares`` 允许返回 ``None``**：新浪对 6 只已知标的（512690 /
   601059 / 601198 / 601989 / 603056 / 689009）的股本接口原样返回 ``(null)``。
   旧代码在这里 ``raise``，于是这些标的连**日线都拿不到**，只因一个辅助列缺失。
3. **复权因子按列名取**：ETF 的记录多带 ``s``/``u`` 两个字段，硬套 2 个列名会
   ``Length mismatch``。必须 ``df[["d","f"]]``。
4. **``build_frame`` 不用一把 ``dropna()``**：股本整列 NaN 时它会抹掉复权序列。
   只要求价格与因子齐全。
5. **请求数 5 → 3**：``klc_kl.js`` + 股本 ``jsonp`` 各下载一次，复用给不复权
   与后复权两份结果。

新实现额外做的事
----------------
* 超时、重试统一走 :mod:`quant1.data.http`（旧实现每个请求各写一遍）。
* V8 上下文按线程隔离 + 构造加锁（旧实现已修，这里保留并加了显式释放）。
* :func:`fetch_one` 是一次抓取的完整单元，异常不再吞掉 —— 返回
  ``(frame, error)``，让上层能区分「源端无数据」和「抓取失败」。
"""

from __future__ import annotations

import ast
import atexit
import gc
import logging
import threading

import pandas as pd

from quant1.data._sina_js import hk_js_decode
from quant1.data.http import http_get

logger = logging.getLogger(__name__)

#: 新浪 URL 模板。
URL_KLINE = "https://finance.sina.com.cn/realstock/company/{symbol}/hisdata_klc2/klc_kl.js"
URL_SHARES = (
    "https://stock.finance.sina.com.cn/stock/api/jsonp.php/" "var%20KKE_ShareAmount_{symbol}=/StockService.getAmountBySymbol?_=20&symbol={symbol}"
)
URL_FACTOR = "https://finance.sina.com.cn/realstock/company/{symbol}/{method}.js"

#: V8 上下文：**线程亲和** + **构造非线程安全**。
#: 实测 24 线程同时 ``MiniRacer()`` 会让 V8 直接崩进程
#: （``partition_address_space.cc Check failed``）。
_js_lock = threading.Lock()
_js_local = threading.local()
_js_atexit_registered = False


def _release_js_contexts() -> None:
    """解释器退出前释放 V8 上下文，**避免进程挂死**。

    Note:
        **这是必须的，不是可选优化。** MiniRacer 0.14 的实例若在**主线程**
        创建，解释器退出时析构会卡住 —— 实测脚本已打印完所有结果、
        退出码却是 124（被 timeout 杀死）。

        复现：
        ``python -c "import py_mini_racer; py_mini_racer.MiniRacer()"``
        永不返回，必须 Ctrl-C。在线程里创建则正常。

        抓取路径常从线程池调用（子线程退出时随线程销毁），但单只抓取
        会走主线程，因此首次建上下文时注册本清理。
    """
    ctx = getattr(_js_local, "ctx", None)
    if ctx is not None:
        try:
            del _js_local.ctx
        except AttributeError:  # pragma: no cover
            pass
    gc.collect()


def _ensure_atexit_release() -> None:
    """首次创建 V8 上下文时注册退出清理（只注册一次）。"""
    global _js_atexit_registered
    if not _js_atexit_registered:
        atexit.register(_release_js_contexts)
        _js_atexit_registered = True


def _new_js_context():
    """构造 V8 上下文（缺依赖时给可执行的安装提示）。

    Returns:
        object: 已 ``eval`` 过解码函数的 mini-racer 上下文。

    Raises:
        ImportError: 未安装 ``mini-racer``。
    """
    try:
        from py_mini_racer import MiniRacer
    except ImportError as exc:  # pragma: no cover - 依赖缺失
        raise ImportError("需要 V8 解码新浪 K 线：pip install mini-racer") from exc
    ctx = MiniRacer()
    ctx.eval(hk_js_decode)
    return ctx


def _js_context():
    """取当前线程的 V8 上下文（惰性构造）。

    Returns:
        object: mini-racer 上下文。
    """
    ctx = getattr(_js_local, "ctx", None)
    if ctx is None:
        _ensure_atexit_release()
        with _js_lock:
            ctx = _new_js_context()
        _js_local.ctx = ctx
    return ctx


def _decode_klc(text: str) -> list[dict]:
    """解码新浪 K 线 JS 数组。

    Args:
        text: ``klc_kl.js`` 中等号右侧、分号之前的数组文本（已去引号）。

    Returns:
        list[dict]: 每条含 ``date``/``open``/``close``/``high``/``low``/
        ``volume``/``amount``。
    """
    return _js_context().call("d", text)


def parse_symbol(code: str) -> str:
    """把 6 位代码转成新浪符号。

    Args:
        code: 6 位代码。

    Returns:
        str: ``shXXXXXX`` 或 ``szXXXXXX``。

    Raises:
        ValueError: 长度不是 6，或首位不在 ``0``/``1``/``3``/``5``/``6``。

    Note:
        **白名单是 ``"01356"``，不是 ``"036"``。** 见模块 docstring 第 1 条。
    """
    if not (len(code) == 6 and code[0] in "01356"):
        raise ValueError(f"股票代码错误: {code}，应为 6 位且以 0/1/3/5/6 开头")
    return ("sh" if code[0] in "56" else "sz") + code


def is_etf_code(code: str) -> bool:
    """是否 ETF/LOF 代码。

    Args:
        code: 6 位代码。

    Returns:
        bool: 首位为 ``5``（沪市场内基金）或 ``1``（深市场内基金）时为 ``True``。
    """
    return len(code) == 6 and code[0] in "51"


def fetch_kline(symbol: str) -> pd.DataFrame:
    """下载日 K 线（**1 次**请求）。

    Args:
        symbol: 带前缀符号。

    Returns:
        pd.DataFrame: index=date，列 ``open/close/high/low/volume/value``。

    Raises:
        FetchError: 抓取失败。
        ValueError: 响应无法解码。
    """
    resp = http_get(URL_KLINE.format(symbol=symbol))
    body = resp.text
    if "=" not in body:
        raise ValueError(f"K 线响应格式异常（无 '='）：{body[:80]}")
    raw = body.split("=", 1)[1].split(";")[0].replace('"', "")
    records = _decode_klc(raw)
    if not records:
        return pd.DataFrame(columns=["open", "close", "high", "low", "volume", "value"])
    frame = pd.DataFrame(records)
    keep = ["date", "open", "close", "high", "low", "volume", "amount"]
    missing = [c for c in keep if c not in frame.columns]
    if missing:
        raise ValueError(f"K 线缺列 {missing}；实际列 {list(frame.columns)}")
    frame = frame[keep].rename(columns={"amount": "value"})
    frame["date"] = _localize(frame["date"])
    numerics = ["open", "close", "high", "low", "volume", "value"]
    frame[numerics] = frame[numerics].apply(pd.to_numeric, errors="coerce")
    # 源端偶有重复日期（同日多条），去重保留最后一条，否则后续 join 会炸
    frame = frame.dropna(subset=["date"]).drop_duplicates(subset=["date"], keep="last")
    return frame.set_index("date").sort_index()


def fetch_shares(symbol: str) -> pd.DataFrame | None:
    """下载流通股本历史（**1 次**请求）。

    Args:
        symbol: 带前缀符号。

    Returns:
        pd.DataFrame | None: index=date，单列 ``outstanding_share``（单位**万股**）；
        源端无数据时为 ``None``（**不是异常**）。

    Note:
        见模块 docstring 第 2 条 —— 返回 ``None`` 而不是 ``raise``。
    """
    resp = http_get(URL_SHARES.format(symbol=symbol))
    text = resp.text
    start, end = text.find("["), text.rfind("]") + 1
    if start == -1 or end <= start:
        return None
    try:
        payload = ast.literal_eval(text[start:end])
    except (ValueError, SyntaxError):
        # 新浪用 ``unicode_escape`` 编码过，literal_eval 吃不下时退回 json
        try:
            import json

            payload = json.loads(text[start:end])
        except ValueError:
            return None
    if not payload:
        return None
    frame = pd.DataFrame(payload)
    if frame.shape[1] < 2:
        return None
    frame = frame.iloc[:, :2]
    frame.columns = ["date", "outstanding_share"]
    frame["date"] = _localize(frame["date"])
    frame["outstanding_share"] = pd.to_numeric(frame["outstanding_share"], errors="coerce")
    frame = frame.dropna(subset=["date"]).drop_duplicates(subset=["date"], keep="last")
    return frame.set_index("date").sort_index()


def fetch_factor(symbol: str, method: str = "hfq") -> pd.DataFrame:
    """下载复权因子（**1 次**请求）。

    Args:
        symbol: 带前缀符号。
        method: ``"hfq"``（后复权）或 ``"qfq"``（前复权）。

    Returns:
        pd.DataFrame: index=date，单列 ``{method}_factor``。

    Raises:
        ValueError: 源端无因子，或字段缺失。

    Note:
        **按列名取 ``d``/``f``，不能按位置。** ETF 记录多带 ``s``/``u``，
        按位置套两个列名会 ``Length mismatch``（见模块 docstring 第 3 条）。
    """
    resp = http_get(URL_FACTOR.format(symbol=symbol, method=method))
    body = resp.text
    if "=" not in body:
        raise ValueError(f"{method} 因子响应格式异常：{body[:80]}")
    payload = body.split("=", 1)[1].split("\n")[0].strip().rstrip(";").strip()
    parsed = ast.literal_eval(payload)
    data = parsed.get("data") if isinstance(parsed, dict) else None
    if not data:
        raise ValueError(f"sina {method} 因子不可用：{symbol}")
    frame = pd.DataFrame(data)
    if "d" not in frame.columns or "f" not in frame.columns:
        raise ValueError(f"sina {method} 因子字段缺失：{list(frame.columns)}")
    frame = frame[["d", "f"]]
    frame.columns = ["date", f"{method}_factor"]
    frame["date"] = _localize(frame["date"])
    frame = frame.dropna(subset=["date"]).drop_duplicates(subset=["date"], keep="last")
    return frame.set_index("date").sort_index()


def fetch_raw_parts(symbol: str, method: str | None = "hfq") -> tuple[pd.DataFrame, pd.DataFrame | None, pd.DataFrame | None]:
    """顺序下载 K 线、股本、复权因子。

    Args:
        symbol: 带前缀符号。
        method: ``hfq``/``qfq`` 时下载因子，其他值跳过。

    Returns:
        tuple: ``(kline, shares, factor)``。

    Note:
        **必须是顺序请求，不能内层并行。** 实测每只股票 3 个请求在当前线程
        顺序发出时，连接可跨股票复用（预热后 12 ms/只）；开内层线程池反而
        因为线程随 ``with`` 销毁、Session 死掉重新 TLS 握手，升到 160 ms/只。
        并发度完全由外层 worker 数控制。
    """
    kline = fetch_kline(symbol)
    shares = fetch_shares(symbol)
    factor = None
    if method in {"hfq", "qfq"}:
        try:
            factor = fetch_factor(symbol, method)
        except (ValueError, KeyError) as exc:
            logger.debug("%s 无 %s 复权因子：%s", symbol, method, exc)
    return kline, shares, factor


def _localize(idx: pd.Index) -> pd.DatetimeIndex:
    """把日期轴统一成 naive 的 ``datetime64[ns]``。

    Args:
        idx: 任意日期索引/列。

    Returns:
        pd.DatetimeIndex: 无时区、``datetime64[ns]``。

    Note:
        **新浪返回的日期带 UTC 时区**（实测 ``datetime64[us, UTC]``）。
        直接和 ``pd.Timestamp("2024-01-01")`` 比较会抛
        ``Invalid comparison between dtype=datetime64[us, UTC] and Timestamp``；
        混进 DuckDB 也会变成带时区列。三处（kline / shares / factor）都要过一遍。
    """
    dt = pd.DatetimeIndex(pd.to_datetime(idx, errors="coerce"))
    if dt.tz is not None:
        dt = dt.tz_convert(None)
    return dt.astype("datetime64[ns]")


def _align_shares(shares: pd.DataFrame, target_index: pd.Index) -> pd.Series:
    """把季频股本对齐到日频 K 线日期轴。

    Args:
        shares: index=date，``outstanding_share`` 列（万股）。
        target_index: 目标日期轴（K 线索引）。

    Returns:
        pd.Series: 与 ``target_index`` 等长、同名索引的股本序列。

    Note:
        **直接 ``join(how="left")`` + ``ffill`` 会整列 NaN。** 原因是股本
        首次公布日晚于 K 线首日时（实测 512690 等 6 只），``ffill`` 前面没有
        任何有效值可传播，``bfill`` 也只往后补、补不回 K 线的第一段。

        正确做法是把「股本日期 ∪ K线日期」拼成新轴后 ffill，再用**最早一条
        股本**填掉比它更早的日子（那时确实还不知道后来的股本，但用它比用
        NaN 更接近真实 —— 这些标的的股本在样本期内基本不变）。
    """
    series = pd.to_numeric(shares["outstanding_share"], errors="coerce").dropna()
    if series.empty:
        return pd.Series(float("nan"), index=target_index)
    series = series.sort_index()
    series = series[~series.index.duplicated(keep="last")]
    target_index = pd.DatetimeIndex(target_index)
    union = series.index.union(target_index)
    aligned = series.reindex(union).ffill().reindex(target_index)
    return aligned.fillna(series.iloc[0])


def build_frame(
    code: str,
    kline: pd.DataFrame,
    shares: pd.DataFrame | None = None,
    factor: pd.DataFrame | None = None,
    start: str = "19900101",
    end: str = "21000101",
) -> pd.DataFrame:
    """把原始件拼成统一行情表（纯计算，不发请求）。

    Args:
        code: 6 位代码。
        kline: :func:`fetch_kline` 的结果。
        shares: :func:`fetch_shares` 的结果；``None`` 时换手率留空。
        factor: 复权因子；``None`` 表示不复权。给 ``hfq_factor`` 时价格**乘**因子，
            给 ``qfq_factor`` 时**除**因子。
        start / end: 日期范围 ``YYYYMMDD``。

    Returns:
        pd.DataFrame: 列 ``code/open/close/high/low/volume/value/turnover/outstanding_shares/outstanding_market``。

    Note:
        有股本数据时按旧口径「任一列缺失即丢行」；没有股本时只要求
        ``open/close/high/low/volume`` 齐全。见模块 docstring 第 4 条。
    """
    has_shares = shares is not None and not shares.empty
    if has_shares:
        work = kline.copy()
        work["outstanding_shares"] = _align_shares(shares, work.index)
        work = work.apply(pd.to_numeric, errors="coerce")
        work["outstanding_shares"] *= 10000  # 万股 -> 股
        work["outstanding_market"] = work["close"] * work["outstanding_shares"]
        work["turnover"] = work["volume"] / work["outstanding_shares"]
    else:
        work = kline.copy()
        work["outstanding_shares"] = float("nan")
        work["outstanding_market"] = float("nan")
        work["turnover"] = float("nan")
    work["code"] = code

    if factor is not None and not factor.empty:
        adjust = "hfq" if "hfq_factor" in factor.columns else "qfq"
        col = f"{adjust}_factor"
        merged = work.join(factor[[col]], how="outer")
        merged[col] = pd.to_numeric(merged[col], errors="coerce")
        # 按时间对齐因子：ffill 让「两次分红之间」用最近一次因子
        merged = merged.ffill()
        required = ["open", "close", "high", "low", col]
        merged = merged.dropna(subset=[c for c in required if c in merged.columns])
        for c in ("open", "high", "low", "close"):
            if c in merged.columns:
                merged[c] = merged[c] * merged[col] if adjust == "hfq" else merged[c] / merged[col]
        work = merged

    decimals = 3 if code.startswith(("1", "5")) else 2
    price_cols = [c for c in ("open", "high", "low", "close") if c in work.columns]
    work[price_cols] = work[price_cols].round(decimals)

    out = work.reset_index()
    if "date" not in out.columns:
        out = out.rename(columns={out.columns[0]: "date"})
    out["date"] = _localize(out["date"])
    keep = [
        "date",
        "code",
        "open",
        "close",
        "high",
        "low",
        "volume",
        "value",
        "turnover",
        "outstanding_shares",
        "outstanding_market",
    ]
    out = out[[c for c in keep if c in out.columns]]
    out = out.loc[(out["date"] >= pd.Timestamp(start)) & (out["date"] <= pd.Timestamp(end))]
    out = out.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
    if has_shares:
        out = out.dropna().reset_index(drop=True)
    else:
        need = [c for c in ("open", "close", "high", "low", "volume") if c in out.columns]
        out = out.dropna(subset=need).reset_index(drop=True)
    return out


def fetch_one(
    code: str,
    start: str = "19900101",
    end: str = "21000101",
) -> tuple[pd.DataFrame, str | None]:
    """抓一只标的的完整行情（不复权 + 后复权）。

    Args:
        code: 6 位代码。
        start / end: 日期范围。

    Returns:
        tuple: ``(frame, error)``。``frame`` 为 ``None`` 时 ``error`` 非空。

    Note:
        **返回 ``(frame, error)`` 而不是抛异常** —— 批量抓取时一只失败不该
        终止整批，但也不能静默跳过（旧实现就是静默跳过，结果「库内数据停在
        2025-08-08」查了很久才发现）。
    """
    try:
        symbol = parse_symbol(code)
        kline, shares, factor = fetch_raw_parts(symbol, "hfq")
        if kline.empty:
            return pd.DataFrame(), f"{code} 源端无 K 线"
        raw = build_frame(code, kline, shares, None, start, end)
        adj = build_frame(code, kline, shares, factor, start, end) if factor is not None else None
        if adj is not None and not adj.empty:
            rename = {
                "open": "hfq_open",
                "close": "hfq_close",
                "high": "hfq_high",
                "low": "hfq_low",
            }
            adj = adj[["date", *rename]].rename(columns=rename)
            raw = raw.merge(adj, on="date", how="left")
        return raw, None
    except Exception as exc:  # noqa: BLE001 - 批量场景要吞掉单只失败
        return pd.DataFrame(), f"{code}: {type(exc).__name__}: {exc}"


def fetch_many(codes: list[str], workers: int = 8, start: str = "19900101", end: str = "21000101") -> tuple[pd.DataFrame, list[str]]:
    """批量抓取。

    Args:
        codes: 代码列表。
        workers: 并发线程数（每线程复用连接，**不要开太大**，新浪会限流）。
        start / end: 日期范围。

    Returns:
        tuple: ``(合并后的 DataFrame, 失败信息列表)``。

    Note:
        并发的是**外层**（每只一个任务），不是内层请求。
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    frames: list[pd.DataFrame] = []
    errors: list[str] = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {pool.submit(fetch_one, code, start, end): code for code in codes}
        for future in as_completed(futures):
            frame, err = future.result()
            if err:
                errors.append(err)
            if frame is not None and not frame.empty:
                frames.append(frame)
    merged = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if errors:
        logger.warning("批量抓取 %d 只失败 %d 只", len(codes), len(errors))
    return merged, errors


__all__ = [
    "URL_FACTOR",
    "URL_KLINE",
    "URL_SHARES",
    "build_frame",
    "fetch_factor",
    "fetch_kline",
    "fetch_many",
    "fetch_one",
    "fetch_raw_parts",
    "fetch_shares",
    "is_etf_code",
    "parse_symbol",
]
