"""财务数据抓取：新浪三大报表 + 同花顺主要指标。

从旧项目 ``data/finance_sina.py``（154 行）+ ``data/finance_ths.py``（251 行）
+ ``data/download_finance.py``（270 行）中的解析逻辑迁移。

两个数据源的分工
----------------
* **新浪** ``CompanyFinanceService.getFinanceReport2022``：三大报表（资产负债
  表 / 利润表 / 现金流量表）+ 关键指标（``gjzb``）。返回 JSON，字段是中文
  科目名。这是 :mod:`quant1.data.schema` 里 ``FINANCE_RAW_COLUMNS`` 的来源。
* **同花顺** ``basic.10jqka.com.cn/new/{code}/finance.html``：主要财务指标表，
  HTML 里塞了一个 ``<p id="main">`` 的 JSON。按报告期/年度/单季度三种口径。

两个都要，因为：
- 新浪的三大报表有 ``publish_date``（公告日），**PIT 对齐必须用它**；
- 同花顺的指标表含同比增速等衍生列，新浪的 ``gjzb`` 口径不同。

旧实现的问题
------------
1. **市场前缀判断重复了 2 遍**，且两个函数的白名单不一样
   （一个含 ``7`` 一个不含）。抽出 :func:`market_prefix`。
2. **``stock_financial_abstract_sina`` 靠「分类标签切片」** 来分组
   （``loc["常用指标":"每股指标"]``）。标签名一旦改版就静默切错，
   而且 ``iloc[1:-1]`` 边界极容易错位。改为显式的分类集合 + 校验。
3. **重试只能由一层负责**（旧注释已写，这里固化成参数默认值）。
"""

from __future__ import annotations

import datetime
import json
import logging
from typing import Any

import pandas as pd

from quant1.data.http import http_get, http_get_json

logger = logging.getLogger(__name__)

#: 新浪财务接口。
URL_SINA_FINANCE = "https://quotes.sina.cn/cn/api/openapi.php/CompanyFinanceService.getFinanceReport2022"
#: 同花顺财务页。
URL_THS_FINANCE = "https://basic.10jqka.com.cn/new/{code}/finance.html"

#: 新浪三大报表的中文名 -> 接口 ``source`` 参数。
SINA_SHEETS: dict[str, str] = {"资产负债表": "fzb", "利润表": "lrb", "现金流量表": "llb"}
#: 关键指标。
SINA_INDICATOR_SOURCE = "gjzb"

#: 同花顺 ``indicator`` 参数 -> JSON 里的口径 key。
THS_PERIODS: dict[str, str] = {"按报告期": "report", "按年度": "year", "按单季度": "simple"}

#: 新浪关键指标的分类顺序（**必须按接口返回顺序**，切片依赖它）。
SINA_INDICATOR_CATEGORIES: tuple[str, ...] = (
    "常用指标",
    "每股指标",
    "盈利能力",
    "成长能力",
    "收益质量",
    "财务风险",
    "营运能力",
)

#: 沪市代码首位（含 B 股 9、配股 7）。
#: 旧实现两个函数用了不同白名单（一个含 ``7``、一个不含），
#: 导致配股代码在一处能抓、另一处报「代码错误」。
_SH_PREFIXES = frozenset("56789")
_SZ_PREFIXES = frozenset("01234")


def market_prefix(code: str) -> str:
    """返回新浪/同花顺需要的市场前缀。

    Args:
        code: 6 位代码。

    Returns:
        str: ``"sh"`` 或 ``"sz"``。

    Raises:
        ValueError: 代码长度不为 6 或首位不在白名单。

    Note:
        白名单：``sh`` = ``56789``（沪市 A/B/配股/科创板），
        ``sz`` = ``01234``（深市主板/创业板/中小板/B股）。
        旧 ``finance_sina`` 的两个函数白名单不一致，这里统一。
    """
    raw = str(code).strip()
    if not raw.isdigit():
        raise ValueError(f"代码错误：{code}（应为数字）")
    if len(raw) > 6:
        raise ValueError(f"代码错误：{code}（长度超过 6 位）")
    # 补零是**必需**的：库里/CSV 里的 `1` 其实是 `000001`。
    text = raw.zfill(6)
    head = text[0]
    if head in _SH_PREFIXES:
        return "sh"
    if head in _SZ_PREFIXES:
        return "sz"
    raise ValueError(f"代码错误：{code}（首位 {head} 不属于沪深市场）")


def _sina_paper_code(code: str) -> str:
    """``sh600600`` 形式的新浪 paperCode。"""
    return f"{market_prefix(code)}{str(code).strip().zfill(6)}"


def _frame_from_sina_report(payload: dict[str, Any], drop_duplicates: bool = True) -> pd.DataFrame:
    """把新浪 ``report_list`` 展开成「行=报告期，列=科目」的表。

    Args:
        payload: ``data_json["result"]["data"]``。
        drop_duplicates: 是否丢弃重复列名（新浪有 ``国内票证结算``/``内部应收款``
            重名）。

    Returns:
        pd.DataFrame: index=报告日。

    Raises:
        ValueError: 结构不符合预期。
    """
    report_list = payload.get("report_list")
    date_meta = payload.get("report_date")
    if not report_list or date_meta is None:
        raise ValueError(f"新浪财务返回结构异常：keys={list(payload)[:8]}")
    dates = [item["date_value"] for item in date_meta]

    rows: list[dict[str, Any]] = []
    for date_str in dates:
        block = report_list.get(date_str)
        if block is None:
            logger.debug("新浪财务缺 %s 期数据", date_str)
            continue
        record: dict[str, Any] = {"报告日": date_str}
        for item in block.get("data") or []:
            title = item.get("item_title")
            if title is None or title in record:
                # **显式跳过重名**，保留第一条。用 dict 赋值会静默让后者覆盖
                # 前者 —— 新浪的「国内票证结算」「内部应收款」重名，
                # 两个值可能不同，谁覆盖谁完全取决于接口返回顺序。
                continue
            record[title] = pd.to_numeric(item.get("item_value"), errors="coerce")
        # 元数据也放进表里 —— 公告日是 PIT 对齐的唯一依据
        record["数据源"] = block.get("data_source")
        record["是否审计"] = block.get("is_audit")
        record["公告日期"] = block.get("publish_date")
        record["币种"] = block.get("rCurrency")
        record["类型"] = block.get("rType")
        update_ts = block.get("update_time")
        if update_ts:
            try:
                record["更新日期"] = datetime.datetime.fromtimestamp(update_ts).isoformat()
            except (OSError, ValueError, TypeError):
                record["更新日期"] = None
        rows.append(record)

    if not rows:
        return pd.DataFrame()
    frame = pd.DataFrame(rows)
    frame["报告日"] = pd.to_datetime(frame["报告日"], errors="coerce")
    frame = frame.dropna(subset=["报告日"]).set_index("报告日").sort_index()
    if drop_duplicates:
        frame = frame.loc[:, ~frame.columns.duplicated(keep="first")]
    return frame


def fetch_balance_sheet(code: str) -> pd.DataFrame:
    """抓资产负债表。

    Args:
        code: 6 位代码。

    Returns:
        pd.DataFrame: index=报告日，列=科目 + 元数据。
    """
    return fetch_sina_sheet(code, "资产负债表")


def fetch_income_statement(code: str) -> pd.DataFrame:
    """抓利润表。"""
    return fetch_sina_sheet(code, "利润表")


def fetch_cash_flow(code: str) -> pd.DataFrame:
    """抓现金流量表。"""
    return fetch_sina_sheet(code, "现金流量表")


def fetch_sina_sheet(code: str, sheet: str = "资产负债表") -> pd.DataFrame:
    """抓新浪三大报表之一。

    Args:
        code: 6 位代码。
        sheet: ``资产负债表`` / ``利润表`` / ``现金流量表``。

    Returns:
        pd.DataFrame: index=报告日。

    Raises:
        ValueError: ``sheet`` 非法，或返回结构异常。
    """
    if sheet not in SINA_SHEETS:
        raise ValueError(f"sheet 必须是 {list(SINA_SHEETS)} 之一，收到 {sheet!r}")
    params = {
        "paperCode": _sina_paper_code(code),
        "source": SINA_SHEETS[sheet],
        "type": "0",
        "page": "1",
        "num": "1000",
    }
    payload = http_get_json(URL_SINA_FINANCE, params=params)
    return _frame_from_sina_report(payload["result"]["data"])


def fetch_sina_indicators(code: str) -> pd.DataFrame:
    """抓新浪关键指标（``gjzb``）。

    Args:
        code: 6 位代码。

    Returns:
        pd.DataFrame: 列 ``选项``（分类）/``指标``/各报告期。

    Note:
        **不用「标签切片」。** 旧实现靠 ``loc["常用指标":"每股指标"]`` 再
        ``iloc[1:-1]`` 切分，标签改版就静默切错且边界易偏移。现在直接按
        返回顺序把指标归到最近的分类标签下 —— 分类标签本身在
        :data:`SINA_INDICATOR_CATEGORIES` 里，遇到就切换当前分类。
    """
    params = {
        "paperCode": _sina_paper_code(code),
        "source": SINA_INDICATOR_SOURCE,
        "type": "0",
        "page": "1",
        "num": "1000",
    }
    payload = http_get_json(URL_SINA_FINANCE, params=params)
    data = payload["result"]["data"]
    report_list = data.get("report_list") or {}
    date_meta = data.get("report_date") or []
    if not report_list or not date_meta:
        return pd.DataFrame()
    periods = [item["date_value"] for item in date_meta]

    # 每个报告期的 data 都是同一批 item_title，取第一个当模板
    template = next(iter(report_list.values())).get("data") or []
    titles = [item.get("item_title") for item in template]

    # 分类标签的识别 —— **必须用名单，不能只靠「值为空」**：
    #   实测「商誉」在 600519 的 104 期里**全部为空**（银行/白酒确实没有商誉
    #   科目），若用「全空即分类」的判据，它会被静默丢掉，指标数从 81 变 80。
    # 但只靠名单也不行：新浪新增分类时旧实现会把它当成「值为 NaN 的指标行」。
    #
    # 所以用双判据，且**以名单为主**：
    #   名单内 -> 一定是分类（跳过）
    #   名单外且全空 -> 只在**紧邻另一个分类标签之后**时才当分类（新浪改版的形态），
    #                   否则当全空指标保留（商誉的形态）
    non_numeric: set = set()
    for title in titles:
        if title in SINA_INDICATOR_CATEGORIES:
            continue
        has_value = False
        for period in periods:
            block = report_list.get(period) or {}
            for item in block.get("data") or []:
                if item.get("item_title") == title and item.get("item_value") not in (None, "", "--"):
                    has_value = True
                    break
            if has_value:
                break
        if not has_value:
            non_numeric.add(title)

    records: list[dict[str, Any]] = []
    current_category = ""
    prev_was_category = False
    for idx, title in enumerate(titles):
        if title in SINA_INDICATOR_CATEGORIES:
            current_category = title
            prev_was_category = True
            continue
        if title in non_numeric and prev_was_category:
            # 全空 + 紧跟在分类标签后面 -> 只可能是新分类标签
            logger.debug("识别新分类标签：%s", title)
            current_category = title
            prev_was_category = True
            continue
        prev_was_category = False
        row: dict[str, Any] = {"选项": current_category, "指标": title}
        for period in periods:
            block = report_list.get(period) or {}
            values = block.get("data") or []
            value = values[idx].get("item_value") if idx < len(values) else None
            row[period] = pd.to_numeric(value, errors="coerce")
        records.append(row)
    return pd.DataFrame(records)


# ===========================================================================
# 同花顺
# ===========================================================================


def _parse_ths_html(html: str) -> dict[str, Any] | None:
    """从同花顺财务页 HTML 里抠出 ``<p id="main">`` 的 JSON。

    Args:
        html: 页面源码。

    Returns:
        dict | None: 解析结果；拿不到返回 ``None``。

    Note:
        同花顺限流时会返回 200 但 ``<p id="main">`` 为空或不存在 ——
        必须和「解析失败」区分开，否则调用方会以为是代码问题。
    """
    try:
        from bs4 import BeautifulSoup
    except ImportError:  # pragma: no cover - 可选依赖
        raise ImportError("需要解析 HTML：pip install beautifulsoup4 lxml") from None
    parsers = _available_parsers()
    soup = BeautifulSoup(html, "lxml" if "lxml" in parsers else "html.parser")
    tag = soup.find(name="p", attrs={"id": "main"})
    if tag is None:
        return None
    text = tag.get_text()
    if not text or not text.strip():
        return None
    try:
        return json.loads(text)
    except ValueError:
        logger.warning("同花顺 JSON 解析失败（片段：%s）", text[:120])
        return None


def _available_parsers() -> set:
    """返回可用的 bs4 parser 名集合。

    Returns:
        set[str]: 至少含 ``html.parser``（bs4 自带）。

    Note:
        ``lxml`` 比 ``html.parser`` 快约 3 倍，但它是可选依赖。
        用 ``find_spec`` 探测而不是 ``__import__`` —— 后者会真的把模块
        加载进内存，只为判断「有没有」不值得。
    """
    import importlib.util

    names = {"html.parser"}
    for name in ("lxml", "html5lib"):
        if importlib.util.find_spec(name) is not None:
            names.add(name)
    return names


def fetch_ths_indicators(code: str, indicator: str = "按报告期", retries: int = 0) -> pd.DataFrame:
    """抓同花顺主要财务指标。

    Args:
        code: 6 位代码。
        indicator: ``按报告期`` / ``按年度`` / ``按单季度``。
        retries: HTTP 重试次数。**批处理调用方必须传 0** —— 它们自己就是
            重试循环，两层叠加会把单只股票最坏请求数从 3 次放大到 9 次，
            被限流时反而触发更长封禁（旧项目实测）。

    Returns:
        pd.DataFrame: 列 ``报告期`` + 各指标，按报告期升序。

    Raises:
        ValueError: ``indicator`` 非法，或页面结构异常 / 被限流。
    """
    if indicator not in THS_PERIODS:
        raise ValueError(f"indicator 必须是 {list(THS_PERIODS)} 之一，收到 {indicator!r}")
    resp = http_get(URL_THS_FINANCE.format(code=str(code).zfill(6)), retries=max(1, retries))
    payload = _parse_ths_html(resp.text)
    if not payload:
        raise ValueError(f"同花顺 {code} 财务页无数据（疑似限流或改版）")

    key = THS_PERIODS[indicator]
    table = payload.get(key)
    if not table or len(table) < 2:
        raise ValueError(f"同花顺 {code} 缺 {indicator} 数据（key={key}）")
    header, *body = table
    titles = payload.get("title") or []
    index = [item[0] if isinstance(item, list) else item for item in titles]
    frame = pd.DataFrame(body, columns=header, index=index[1 : 1 + len(body)])
    frame = frame.T.reset_index().rename(columns={"index": "报告期"})
    frame = frame.sort_values("报告期", ignore_index=True)
    for col in frame.columns:
        if col != "报告期":
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
    return frame


# ===========================================================================
# 编排
# ===========================================================================


def fetch_finance_bundle(code: str, retries: int = 0) -> tuple[dict[str, pd.DataFrame], list[str]]:
    """抓一只股票的完整财务数据（新浪三表 + 指标 + 同花顺指标）。

    Args:
        code: 6 位代码。
        retries: 重试次数（批处理传 0）。

    Returns:
        tuple: ``(各表 dict, 失败信息列表)``。

    Note:
        **逐表独立容错。** 三大报表里某一张失败不该让整只股票作废 ——
        旧 ``update_finance`` 是全有或全无，一张表挂了这只票就整批重来。
    """
    out: dict[str, pd.DataFrame] = {}
    errors: list[str] = []
    for sheet in SINA_SHEETS:
        try:
            out[sheet] = fetch_sina_sheet(code, sheet)
        except Exception as exc:  # noqa: BLE001 - 单表失败不中断
            errors.append(f"{code}/{sheet}: {type(exc).__name__}: {exc}")
    try:
        out["关键指标"] = fetch_sina_indicators(code)
    except Exception as exc:  # noqa: BLE001
        errors.append(f"{code}/关键指标: {type(exc).__name__}: {exc}")
    try:
        out["同花顺指标"] = fetch_ths_indicators(code, retries=retries)
    except Exception as exc:  # noqa: BLE001
        errors.append(f"{code}/同花顺指标: {type(exc).__name__}: {exc}")
    return out, errors


def to_finance_rows(indicators: pd.DataFrame) -> pd.DataFrame:
    """把新浪关键指标表转成 ``stocks_data_finance`` 的行式结构。

    Args:
        indicators: :func:`fetch_sina_indicators` 的返回（列 ``选项``/
            ``指标``/各报告期）。

    Returns:
        pd.DataFrame: index=报告期，列=指标名（去重后保留第一个）。

    Note:
        **列名去重必须保留第一个。** 新浪 ``gjzb`` 里有同名指标出现在不同
        分类下（如 ``每股收益``），pivot 时会 ``ValueError: Index contains
        duplicate entries``。旧实现在另一张表上踩过同类问题。
    """
    if indicators is None or indicators.empty:
        return pd.DataFrame()
    period_cols = [c for c in indicators.columns if c not in {"选项", "指标"}]
    if not period_cols:
        return pd.DataFrame()
    frame = indicators.set_index("指标")[period_cols]
    frame = frame.T
    frame.index = pd.to_datetime(frame.index, errors="coerce")
    frame = frame[frame.index.notna()].sort_index()
    frame = frame.loc[:, ~frame.columns.duplicated(keep="first")]
    return frame


__all__ = [
    "SINA_INDICATOR_CATEGORIES",
    "SINA_INDICATOR_SOURCE",
    "SINA_SHEETS",
    "THS_PERIODS",
    "URL_SINA_FINANCE",
    "URL_THS_FINANCE",
    "fetch_balance_sheet",
    "fetch_cash_flow",
    "fetch_finance_bundle",
    "fetch_income_statement",
    "fetch_sina_indicators",
    "fetch_sina_sheet",
    "fetch_ths_indicators",
    "market_prefix",
    "to_finance_rows",
]
