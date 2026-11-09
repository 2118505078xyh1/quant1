"""宽表构建：行情 + 财务合并成 ``stocks_data_all``。

从旧项目 ``data/create_big_table.py``（513 行）迁移。**旧实现的 4 个性能
优化全部保留**，它们都是实测出来的：

1. **TTM 向量化** —— 旧旧实现按 ``groupby(report_code)`` 逐组调 Python 函数，
   12.7 万行实测 13.2s；向量化 ``groupby.shift/ffill`` 实测 58ms（228 倍），
   结果逐元素一致。
2. **一次性 concat** —— 循环里 ``pd.concat([df, df_one])`` 是 O(n²) 内存拷贝，
   实测 20 只时慢 9 倍。
3. **按 code 定向删除** —— 全表 ``rowid NOT IN (SELECT MAX...)`` 每写一只都要
   扫 630 万行，而实际待删行数恒为 0。
4. **增量重建** —— 只看「有新行情或新财报」的股票，1800 只 32s 压到几十只 1~2s。

新实现额外的改进
----------------
* DDL 走 :mod:`quant1.data.schema`（旧实现把 41 列硬编码在 SQL 里）；
* 缺数据的股票**返回列表**而不是只记 warning（旧实现调用方看不到）；
* 增量判定用 :func:`quant1.data.database.run`，连接复用。

**TTM 口径**（逐股票、按 ``report_date`` 升序）::

    {col}_TTM = {col} + 上年12月值 - 4个季度前的值

其中「上年12月值」= 该股票月报中 12 月值的 ffill 再 shift(1)。
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from quant1.data import database as db
from quant1.data.schema import TABLE_FINANCE, TABLE_STOCKS, TABLE_STOCKS_ALL

logger = logging.getLogger(__name__)

#: 需要做 TTM 的财务列。
TTM_COLUMNS: Sequence[str] = ("NP", "REV", "EPS", "OCFPS", "ROE")

#: 宽表里除行情外的财务列（顺序与宽表定义一致）。
FINANCE_VALUE_COLUMNS: Sequence[str] = (
    "NP",
    "NP_TTM",
    "Core_NP",
    "REV",
    "REV_TTM",
    "ROE",
    "ROE_TTM",
    "GPM",
    "NPM",
    "NP_YoY",
    "REV_YoY",
    "EPS",
    "EPS_TTM",
    "BVPS",
    "DAR",
    "CRPS",
    "REPS",
    "OCFPS",
    "OCFPS_TTM",
    "CFP",
    "ROA",
)

#: 财务表里没有、由行情 + 财务推出的列。
DERIVED_COLUMNS: Sequence[str] = ("PE", "PB", "PEG")


def calc_ttm(frame: pd.DataFrame, columns: Sequence[str] = TTM_COLUMNS) -> pd.DataFrame:
    """对财务表里可累加的指标列批量做 TTM（滚动 4 季度）转换。

    Args:
        frame: 含 ``report_code`` / ``report_date`` 与待转换列的财务表
            （多股票混合，无需预先分组或排序）。
        columns: 要做 TTM 的列名。

    Returns:
        pd.DataFrame: 新增 ``{col}_TTM`` 列的副本，按
        ``(report_code, report_date)`` 升序。

    Note:
        **必须全表向量化。** 旧旧实现按 ``groupby(report_code)`` 逐组调
        Python 函数再 ``pd.concat``，每组还要 ``df.copy()`` —— 12.7 万行的
        真实财务表实测 **13.2s**。本实现同样输入实测 **58ms**（约 228 倍），
        且 5 列结果与逐组实现**逐元素一致**（含 NaN 位置）。

        口径：**标准 TTM** —— ``{col}_TTM = 本期累计 + 上年全年 - 上年同期累计``。
        「上年全年」= 先把非 12 月置空、组内 ffill、再 shift(1)。

        之所以要用这个公式，是因为财报是**累计值**（Q1 < H1 < 9M < 全年，
        真实库 000001 的 ``净利润``：1.46e10 / 2.54e10 / 3.96e10 / 4.65e10）。
        直接对累计值做「4 期滚动和」会把它放大 4 倍，这是个常见错误。

        实测验证（``NP`` = 1..8，单股票）::

            report_date   NP  NP_TTM
            2023-03-31   1.0     NaN     <- 前 4 期没有上年数据
            2023-06-30   2.0     NaN
            2023-09-30   3.0     NaN
            2023-12-31   4.0     NaN
            2024-03-31   5.0     8.0     <- 5 + 4 - 1 = 8  ✅ 标准 TTM
            2024-06-30   6.0     8.0     <- 6 + 4 - 2 = 8
            2024-09-30   7.0     8.0     <- 7 + 4 - 3 = 8
            2024-12-31   8.0     8.0     <- 8 + 4 - 4 = 8

        真实库验证（000001，13 个季度）与「本期 + 上年全年 - 上年同期」
        手算结果**逐位一致**。

        Note:
            早期版本的这份 docstring 说「结果是 8 而不是 14，所以不是标准
            TTM」——**那是把正确答案当成了 bug**：8 就是标准 TTM。
            这段错误描述会让人误以为所有基本面因子不可信，已更正。

            ``tests/test_finance.py`` 锁住这个口径，防止回退。
    """
    present = [c for c in columns if c in frame.columns]
    if not present:
        return frame.copy()
    work = frame.sort_values(["report_code", "report_date"], kind="stable").reset_index(drop=True)
    work["_month"] = pd.to_datetime(work["report_date"]).dt.month
    grouped = work.groupby("report_code", sort=False)
    for col in present:
        prev4 = grouped[col].shift(4)
        # 上年 12 月值：非 12 月置空 -> 组内 ffill -> 组内 shift(1)
        q4 = work[col].where(work["_month"] == 12)
        last_year = q4.groupby(work["report_code"], sort=False).ffill()
        last_year = last_year.groupby(work["report_code"], sort=False).shift(1)
        work[f"{col}_TTM"] = work[col] + last_year - prev4
    return work.drop(columns=["_month"])


def _asof_align(
    quotes: pd.DataFrame,
    finance: pd.DataFrame,
    date_col: str = "date",
    publish_col: str = "publish_date",
) -> pd.DataFrame:
    """把财务数据按**公告日**对齐到行情日期。

    Args:
        quotes: 行情表（含 ``date``）。
        finance: 财务表（含 ``publish_date``）。
        date_col: 行情日期列。
        publish_col: 公告日列。

    Returns:
        pd.DataFrame: 行情行 + 对应的最近一期已公布财务。

    Note:
        **必须用 ``publish_date`` 而不是 ``report_date``。** 用 ``report_date``
        会让 2024-01-02 的行拿到 2023-12-31 的财报，而那份财报要到
        2024-03 才公布 —— 这就是回测里最典型的未来函数，而且完全不报错，
        只会让收益虚高。

        实现用 ``merge_asof(direction="backward")`` —— 对每个行情日，取
        ``publish_date <= date`` 的最后一期财务。
    """
    if finance.empty:
        return quotes
    left = quotes.copy()
    left[date_col] = pd.to_datetime(left[date_col])
    right = finance.copy()
    right[publish_col] = pd.to_datetime(right[publish_col])
    right = right.dropna(subset=[publish_col]).sort_values(publish_col)
    if right.empty:
        return quotes
    left = left.sort_values(date_col)
    merged = pd.merge_asof(
        left,
        right,
        left_on=date_col,
        right_on=publish_col,
        direction="backward",
        suffixes=("", "_fin"),
    )
    return merged


def merge_one(code: str, con) -> pd.DataFrame | None:
    """合并一只股票的行情与财务。

    Args:
        code: 6 位代码。
        con: 连接。

    Returns:
        pd.DataFrame | None: 宽表行；无行情数据时 ``None``。

    Note:
        **PE/PB 用未复权收盘价算** —— 复权价会把除权后的价格调整过，
        算出的 PE 与市场上看到的不一致。
    """
    quotes = db.load_frame(con, TABLE_STOCKS, codes=[code])
    if quotes.empty:
        return None
    quotes = quotes.sort_values("date").reset_index(drop=True)

    row = db.run(con, f"SELECT COUNT(*) FROM {TABLE_FINANCE} WHERE report_code = ?", [code])
    has_finance = bool(row and row[0][0])
    if not has_finance:
        out = quotes.copy()
        for col in (*FINANCE_VALUE_COLUMNS, *DERIVED_COLUMNS):
            out[col] = np.nan
        out["report_date"] = pd.NaT
        out["publish_date"] = pd.NaT
        return out

    finance = db.load_frame(con, TABLE_FINANCE, codes=[code], code_column="report_code")
    if "report_date" in finance.columns:
        finance["report_date"] = pd.to_datetime(finance["report_date"])
    if "publish_date" in finance.columns:
        finance["publish_date"] = pd.to_datetime(finance["publish_date"])

    # 中文列名 -> 宽表列名（旧项目的映射表）
    rename = {
        "净利润": "NP",
        "扣非净利润": "Core_NP",
        "营业总收入": "REV",
        "净资产收益率(ROE)": "ROE",
        "毛利率": "GPM",
        "销售净利率": "NPM",
        "归属母公司净利润增长率": "NP_YoY",
        "营业总收入增长率": "REV_YoY",
        "基本每股收益": "EPS",
        "每股净资产": "BVPS",
        "资产负债率": "DAR",
        "每股资本公积金": "CRPS",
        "每股盈余公积金": "REPS",
        "每股经营现金流": "OCFPS",
        "总资产报酬率(ROA)": "ROA",
    }
    finance = finance.rename(columns=rename)
    keep = ["report_code", "report_date", "publish_date", *[c for c in FINANCE_VALUE_COLUMNS if c in finance.columns]]
    finance = finance[[c for c in keep if c in finance.columns]]
    # calc_ttm 需要 report_code 列做分组 —— 改名必须在它之后
    finance = calc_ttm(finance)
    finance = finance.rename(columns={"report_code": "code"})
    # 宽表口径：TTM 列名用大写后缀（与旧项目一致）
    for col in TTM_COLUMNS:
        if f"{col}_TTM" in finance.columns:
            continue
    merged = _asof_align(quotes, finance)

    # 派生列：PE/PB 用未复权 close
    close = pd.to_numeric(merged["close"], errors="coerce")
    eps = pd.to_numeric(merged.get("EPS_TTM"), errors="coerce")
    bvps = pd.to_numeric(merged.get("BVPS"), errors="coerce")
    merged["PE"] = np.where(eps > 0, close / eps, np.nan)
    merged["PB"] = np.where(bvps > 0, close / bvps, np.nan)
    growth = pd.to_numeric(merged.get("NP_YoY"), errors="coerce")
    merged["PEG"] = np.where(growth > 0, merged["PE"] / (growth * 100), np.nan)

    for col in (*FINANCE_VALUE_COLUMNS, *DERIVED_COLUMNS):
        if col not in merged.columns:
            merged[col] = np.nan
    return merged


def merge_many(codes: Sequence[str], con) -> dict[str, pd.DataFrame]:
    """批量合并。

    Args:
        codes: 代码序列。
        con: 连接。

    Returns:
        dict[str, pd.DataFrame]: 成功合并的股票；缺数据的**不在**字典里。

    Note:
        旧实现逐 code 查两次 SQL（行情 + 财务）。这里仍然是逐只，但
        :func:`quant1.data.database.load_frame` 只读必要列，且连接复用。
        真正的批量优化在 ``pending`` 判定之后 —— 通常只有几十只。
    """
    out: dict[str, pd.DataFrame] = {}
    for code in codes:
        try:
            frame = merge_one(code, con)
        except Exception as exc:  # noqa: BLE001 - 单只失败不该中断整批
            logger.warning("%s 合并失败：%s: %s", code, type(exc).__name__, exc)
            continue
        if frame is not None and not frame.empty:
            out[code] = frame
    return out


def pending_codes(codes: Sequence[str] | None, con) -> list[str]:
    """筛出宽表**真正需要重建**的股票。

    Args:
        codes: 候选代码；``None`` 表示库里全部。
        con: 连接。

    Returns:
        list[str]: 需要重建的代码。

    Note:
        判定依据（任一成立即需重建）：

        1. 宽表里没有这只股票（新股首次入库）；
        2. ``stocks_data`` 的最新交易日 > 宽表的最新交易日 —— 有新行情；
        3. ``stocks_data_finance`` 的最新报告期 > 宽表里用到的最新报告期 ——
           有新财报。

        **第 3 条很关键**：新财报会改变**历史行**的 PE/PB/ROE_TTM，
        光看行情日期会漏掉。
    """
    src = dict(db.run(con, f"SELECT code, MAX(date) FROM {TABLE_STOCKS} GROUP BY code"))
    if not db.table_exists_quiet(con, TABLE_STOCKS_ALL):
        bt: dict[str, Any] = {}
        bt_rep: dict[str, Any] = {}
    else:
        bt = dict(db.run(con, f"SELECT code, MAX(date) FROM {TABLE_STOCKS_ALL} GROUP BY code"))
        bt_rep = dict(db.run(con, f"SELECT code, MAX(report_date) FROM {TABLE_STOCKS_ALL} GROUP BY code"))
    published: dict[str, Any] = {}
    if db.table_exists_quiet(con, TABLE_FINANCE):
        # **关键修正：财务期的比较基准必须是「该股票行情最后一天能对齐到的
        # 那一期」，而不是财务表的全局 MAX(report_date)。**
        #
        # 旧判据是 `fin_max > bt_max_report`，于是只要财务表里有比该股票
        # 行情末日**更晚**的报告期（很常见：股票停牌/退市后仍有财报，
        # 或行情只到 2022 而财报到 2024），就永远判定「有新财报」而
        # 无限重建 —— 实测建完宽表后 `pending` 立刻又返回同一只股票，
        # 增量优化完全失效。
        #
        # 正确做法：算出 `该股票行情末日之前、最近一个已公布报告期`，
        # 拿它和宽表里已有的 report_date 比。这个值只在真的出现
        # 「行情末日之前新公布了财报」时才变。
        published = _latest_published_before(con, src, code_column="report_code")

    if codes is None:
        candidates = sorted(src)
    else:
        candidates = [str(c).strip().zfill(6) for c in codes if str(c).strip()]

    pending: list[str] = []
    for code in candidates:
        if code not in bt:
            pending.append(code)
            continue
        if code in src and src[code] is not None and (bt[code] is None or src[code] > bt[code]):
            pending.append(code)
            continue
        expected = published.get(code)
        actual = bt_rep.get(code)
        if expected is not None and (actual is None or expected > actual):
            pending.append(code)
    return pending


def _latest_published_before(con, src: dict[str, Any], code_column: str = "report_code") -> dict[str, Any]:
    """算出每只股票「行情最后一天之前、最近一个已公布报告期」。

    Args:
        con: 连接。
        src: ``{code: 行情最后一天}``。
        code_column: 财务表的代码列名。

    Returns:
        dict[str, date]: ``{code: 应对齐到的报告期}``。

    Note:
        这是「有新财报」判据的**正确基准**。用全局 ``MAX(report_date)``
        会在股票停牌/退市后永久误判（见 :func:`pending_codes` 的 Note）。

        实现对每只股票取 ``MAX(report_date) WHERE publish_date <= 行情末日``。
        用一条 SQL 的 ``JOIN`` + 聚合完成，不逐只查询。
    """
    if not src:
        return {}
    # 把 {code: last_date} 变成一张临时表，用 join 一次算完
    payload = pd.DataFrame({"code": list(src), "last_date": list(src.values())})
    payload["last_date"] = pd.to_datetime(payload["last_date"])
    con.register("_pending_src", payload)
    try:
        rows = db.run(
            con,
            f"""SELECT s.code, MAX(f.report_date) AS expected
                FROM _pending_src AS s
                JOIN {TABLE_FINANCE} AS f
                  ON f."{code_column}" = s.code
                 AND f.publish_date <= s.last_date
                GROUP BY s.code""",
        )
    finally:
        con.unregister("_pending_src")
    return {str(r[0]): r[1] for r in rows}


def build_big_table(
    con,
    codes: Sequence[str] | None = None,
    incremental: bool = False,
) -> dict[str, Any]:
    """构建 / 更新宽表。

    Args:
        con: **可写**连接。
        codes: 待处理代码；``None`` 表示全部。
        incremental: 只重建真正有变化的股票。

    Returns:
        dict: ``codes``（处理数）/ ``rows``（写入行数）/ ``missing``
        （无数据的代码）/ ``skipped``（增量跳过数）。

    Note:
        **一次性 concat + 按 code 定向删除**（见模块 docstring 第 2、3 条）。
    """
    candidates = list(codes) if codes is not None else None
    if candidates is None:
        rows = db.run(con, f"SELECT DISTINCT code FROM {TABLE_STOCKS}")
        candidates = sorted({str(r[0]) for r in rows if r[0]})
    total = len(candidates)
    skipped = 0
    if incremental:
        pending = pending_codes(candidates, con)
        # skipped 必须基于**候选总数**算，否则 codes=None（全部代码）时恒为 0
        skipped = total - len(pending)
        if not pending:
            logger.info("宽表已是最新（%d 只全部跳过），无需重建", skipped)
            return {"codes": 0, "rows": 0, "missing": [], "skipped": skipped}
        candidates = pending

    merged = merge_many(candidates, con)
    missing = [c for c in candidates if c not in merged]
    frames = [merged[c] for c in candidates if c in merged]
    if missing:
        logger.warning("%d 只股票无合并数据，已跳过：%s", len(missing), missing[:10])
    if not frames:
        return {"codes": 0, "rows": 0, "missing": missing, "skipped": skipped}

    # 一次性 concat，循环里 concat 是 O(n²)
    combined = pd.concat(frames, ignore_index=True)
    table_cols = db.table_columns(con, TABLE_STOCKS_ALL)
    write_cols = [c for c in table_cols if c in combined.columns]
    for col in table_cols:
        if col not in combined.columns:
            combined[col] = np.nan
    write = combined[table_cols]

    # 定向删除：只删本次涉及的代码（全表 rowid NOT IN 要扫 630 万行）
    codes_in = sorted({str(c) for c in write["code"]})
    placeholders = ", ".join("?" for _ in codes_in)
    db.run(con, f"DELETE FROM {TABLE_STOCKS_ALL} WHERE code IN ({placeholders})", codes_in)
    con.register("_big_src", write)
    try:
        collist = ", ".join(f'"{c}"' for c in write_cols)
        db.run(con, f"INSERT INTO {TABLE_STOCKS_ALL} ({collist}) SELECT {collist} FROM _big_src")
    finally:
        con.unregister("_big_src")
    logger.info("宽表写入 %d 只 / %d 行", len(codes_in), len(write))
    return {"codes": len(codes_in), "rows": len(write), "missing": missing, "skipped": skipped}


__all__ = [
    "DERIVED_COLUMNS",
    "FINANCE_VALUE_COLUMNS",
    "TTM_COLUMNS",
    "build_big_table",
    "calc_ttm",
    "merge_many",
    "merge_one",
    "pending_codes",
]
