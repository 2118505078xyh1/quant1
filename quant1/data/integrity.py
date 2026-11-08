"""数据完整性守卫：找出「不报错但让结论错」的数据问题。

从旧项目 ``data/integrity.py``（633 行）迁移。**设计思路完全保留** ——
这是旧项目最有价值的模块之一。

为什么需要这个模块
------------------
旧项目曾连续抓到三个「不报错但结论错」的 bug，全部来自数据假设：

1. 等权基准取面板第一行作股票池 → 全库第一行是 1990-12-19，当天只有
   **3 只股票**，「全市场等权」实际只持有 3 只，报出 15.67% 年化；
2. ``ak.stock_us_daily('QQQ')`` 在 2005-01~2011-04 有 **2307 天空洞且不报错**，
   任何跨过该区间的「长期」计算都被静默截断成「2011 起」；
3. 库内 1801 只股票**零退市** —— 幸存者偏差让所有 A 股策略的基准偏高。

三者的共同点：代码不抛异常、结果看上去完全合理、结论方向可能反转。
所以守卫必须**主动量化**这些假设。

与 refs 里几个库的对照
----------------------
* **qlib** ``data/pit.py``：PIT 数据库在表达式引用了未来期时**直接 raise**
  （"PIT database does not support referring to future period"）。学到的是
  「**拒绝比静默裁剪好**」—— 本模块的 :func:`check_future_leak` 就是这个思路：
  发现 ``publish_date`` 晚于使用日期时不是打 warning，而是标 ``critical``。
* **vnpy** ``alpha/dataset/template.py``：把流程拆成
  ``add_feature`` / ``set_label`` / ``add_processor`` 三段，每段可独立替换。
  学到的是「**检查项要能按名字单独跑**」—— 本模块的
  :func:`run_checks(names=...)` 支持只跑指定检查。
* **rqalpha** 的 ``_get_liquidity_limited_fill``：把「成交约束」建模进撮合，
  而不是事后过滤。学到的是「**约束要在产生数据的地方量化**」。

四个检查
--------
===================== ============================================ ==========
检查                   问题                                         严重度
===================== ============================================ ==========
``survivorship``      股票池只进不出（零退市）→ 基准偏高           ``critical``
``panel_density``     长表不是完整笛卡尔积 → 宽表/rolling 语义漂移  ``warn``
``date_gaps``         个股行情有大段断层 → 长期指标被截断           ``warn``
``price_limits``      涨跌幅越过交易规则 → 未复权/脏数据混入        ``critical``
===================== ============================================ ==========

严重度语义
----------
* ``critical`` —— 会让**结论方向**出错，必须修数据或在使用处显式声明；
* ``warn`` —— 会让**数值**失真，但不一定改变方向，需在报告里注明；
* ``info`` —— 仅记录，供人工核对。
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import pandas as pd

from quant1.data import database as db
from quant1.data.schema import TABLE_STOCKS, TABLE_STOCKS_ALL

logger = logging.getLogger(__name__)

#: 默认检查的表。``stocks_data_all`` 是宽表（含财务），
#: 它存在时用它，否则退回 ``stocks_data``。
MARKET_TABLE = TABLE_STOCKS_ALL

#: A 股涨跌停限制。主板/中小板 10%，创业板（300/301）与科创板（688）20%，
#: ST 股 5%。这里用**最宽**的 20% 作阈值 —— 守卫要抓的是「明显不可能」的
#: 单日涨跌（除权、脏数据、未复权混用），不是精确的规则校验。
#: 用 10% 会把创业板正常涨停误报成脏数据。
LIMIT_MAIN = 0.10
LIMIT_GROWTH = 0.20
#: 容差：涨停价按四舍五入计算，实测会略微越过理论值。
LIMIT_TOLERANCE = 0.005

#: 个股行情断层阈值（自然日）。
#:
#: **不能用小阈值**：A 股长期停牌（重组、ST、重大事项）很常见，实测 1120 处
#: >60 天断层里 99% 分位才 1283 天，最大 2394 天（000156，真实停牌），
#: 它们都是**真实停牌**而非数据缺失。用 60 天会把大量正常停牌误报成问题，
#: 告警噪声一大就没人看了。
#:
#: 真正会扭曲结论的是「超过一个完整年度」的断层 —— 它会让年化、TTM 财务
#: 对齐、年度分组回测全部失真。取 365 天。
GAP_DAYS_WARN = 365
#: 断层影响面阈值：超过这个比例的股票有 >1 年断层时，才判为不通过。
#: 少量个股长期停牌是市场常态，不影响全市场结论。
GAP_AFFECTED_WARN = 0.05

#: 面板密度阈值。低于此值说明长表有大量「日期 × 股票」缺口，
#: 任何「宽表 rolling」类优化都会改变数值语义。
DENSITY_WARN = 0.90

#: 幸存者偏差阈值：「已停止更新」的股票至少要占这个比例，才算库里真的含退市股。
#: 真实 A 股 2014-2025 退市超 200 家（占当时在市约 6%）；旧项目库里
#: 2/1801 = 0.11%，与「零退市」没有区别。取 2% 作下限。
SURVIVORSHIP_MIN_RATIO = 0.02

#: 残缺交易日判定：当日行数 < 近期日中位数 × 该比例，即视为「写了一半的日」。
#: 取 0.5 —— 留出退市/停牌/新上市的余量；真实残缺日实测是 1/1796 ≈ 0.06%，
#: 与「正常日代码数微动」相差三个数量级，这个阈值不需要调。
PARTIAL_DAY_RATIO = 0.5

#: 数据陈旧阈值（交易日）。
STALE_DAYS_WARN = 5

#: 算「单日涨跌幅」允许的最大日期间隔（自然日）。
#:
#: 间隔更大的两天**不能**当成相邻交易日 —— 那是停牌后复牌，两者之间的
#: 涨跌幅是累积值，不是单日。实测 002898 停牌 2000+ 天后复牌，被算出
#: -95.78% 的"单日暴跌"。
#:
#: 取 10 天：覆盖周末（2 天）+ 长假（最长 9 天，如春节/国庆叠加调休）。
#: 超过 10 天必然是停牌或数据缺失。
MAX_GAP_FOR_RETURN = 10


@dataclass(frozen=True)
class CheckResult:
    """单项检查的结果。

    Attributes:
        name: 检查名（英文短名，便于程序判断）。
        title: 中文标题，用于展示。
        severity: ``critical`` / ``warn`` / ``info``。
        ok: 是否通过。
        summary: 一句话结论。
        detail: 可核查的数字。
        hint: 不通过时的处理建议。
    """

    name: str
    title: str
    severity: str
    ok: bool
    summary: str
    detail: dict[str, Any] = field(default_factory=dict)
    hint: str = ""

    @property
    def is_critical_failure(self) -> bool:
        """是否「严重度 critical 且未通过」—— 会让结论方向出错的那种。"""
        return (not self.ok) and self.severity == "critical"

    def to_dict(self) -> dict[str, Any]:
        """转 dict（可 JSON 序列化）。"""
        return asdict(self)


@dataclass(frozen=True)
class IntegrityReport:
    """全部检查的汇总。

    Attributes:
        results: 各项检查结果。
        as_of: 报告生成时间（``YYYY-MM-DD HH:MM:SS``）。
    """

    results: list[CheckResult] = field(default_factory=list)
    as_of: str = ""

    def __len__(self) -> int:
        """检查项数。"""
        return len(self.results)

    def __iter__(self):
        """迭代结果。"""
        return iter(self.results)

    @property
    def has_critical(self) -> bool:
        """是否存在 critical 失败。"""
        return any(r.is_critical_failure for r in self.results)

    @property
    def failures(self) -> list[CheckResult]:
        """所有未通过的检查。"""
        return [r for r in self.results if not r.ok]

    @property
    def passed(self) -> bool:
        """全部通过（含 warn 级）。"""
        return all(r.ok for r in self.results)

    @property
    def text(self) -> str:
        """纯文本报告（终端友好）。"""
        lines = [f"数据完整性报告 {self.as_of}", ""]
        for r in self.results:
            mark = "OK  " if r.ok else ("FAIL" if r.severity == "critical" else "WARN")
            lines.append(f"[{mark}] {r.title}（{r.severity}）")
            lines.append(f"       {r.summary}")
            if r.detail:
                picked = ", ".join(f"{k}={v}" for k, v in list(r.detail.items())[:8])
                lines.append(f"       {picked}")
            if not r.ok and r.hint:
                lines.append(f"       -> {r.hint}")
        return "\n".join(lines)

    def to_frame(self) -> pd.DataFrame:
        """转成 DataFrame（便于写 CSV / 展示）。"""
        return pd.DataFrame(
            [
                {
                    "name": r.name,
                    "title": r.title,
                    "severity": r.severity,
                    "ok": r.ok,
                    "summary": r.summary,
                    "hint": r.hint,
                }
                for r in self.results
            ]
        )

    def to_dict(self) -> dict[str, Any]:
        """转 dict。"""
        return {"as_of": self.as_of, "has_critical": self.has_critical, "results": [r.to_dict() for r in self.results]}


def _market_table(con) -> str:
    """选行情表：**有数据的**宽表优先，退回窄表。

    Args:
        con: 连接。

    Returns:
        str: 表名。

    Raises:
        ValueError: 两张表都没有数据。

    Note:
        **判据必须是「有数据」而不是「表存在」。** ``init_schema`` 会把
        所有表都建出来（空的），若只看存在性，检查会跑在空宽表上、
        报「无数据」—— 而真实数据其实在窄表里。
    """
    candidates = (TABLE_STOCKS_ALL, TABLE_STOCKS)
    existing = [t for t in candidates if db.table_exists_quiet(con, t)]
    if not existing:
        raise ValueError("行情表不存在（stocks_data / stocks_data_all 都没有）")
    for table in existing:
        n = int(db.scalar(con, f"SELECT COUNT(*) FROM {table}") or 0)
        if n > 0:
            return table
    # 都空：返回第一张存在的，让上层报「行情表为空」而不是「表不存在」
    return existing[0]


# ===========================================================================
# 检查项
# ===========================================================================


def check_survivorship(con, as_of: str | None = None) -> CheckResult:
    """幸存者偏差：股票池是否只进不出。

    Args:
        con: 连接。
        as_of: 观察基准日；``None`` 用库内最新日。

    Returns:
        CheckResult: 结果。

    Note:
        **判据是「最后交易日明显早于全库最新日」。** 实测旧项目库里
        1801 只股票只有 2 只停止更新 —— 真实 A 股 2014-2025 退市超 200 家。
        零退市意味着所有 A 股策略的基准都偏高（活下来的公司天然更好）。
    """
    table = _market_table(con)
    latest = db.scalar(con, f"SELECT MAX(date) FROM {table}")
    if latest is None:
        return CheckResult(
            name="survivorship",
            title="幸存者偏差",
            severity="critical",
            ok=False,
            summary="行情表为空",
            hint="先跑数据更新",
        )
    if as_of:
        latest = pd.Timestamp(as_of)
    frame = db.run(
        con,
        f"""SELECT code, MAX(date) AS last_date, MIN(date) AS first_date
            FROM {table} GROUP BY code""",
    )
    if not frame:
        return CheckResult("survivorship", "幸存者偏差", "critical", False, "无代码", hint="先跑数据更新")
    info = pd.DataFrame(frame, columns=["code", "last_date", "first_date"])
    info["last_date"] = pd.to_datetime(info["last_date"])
    info["first_date"] = pd.to_datetime(info["first_date"])
    latest = pd.Timestamp(latest)

    # 停止更新：最后交易日比全库最新日落后超过 60 个自然日（约 1.5 个月，
    # 足以排除「停牌几天」和「今天还没更新」）
    cutoff = latest - pd.Timedelta(days=60)
    dead = info[info["last_date"] < cutoff]
    ratio = len(dead) / len(info)
    ok = ratio >= SURVIVORSHIP_MIN_RATIO
    return CheckResult(
        name="survivorship",
        title="幸存者偏差",
        severity="critical",
        ok=ok,
        summary=(
            f"{len(dead)}/{len(info)} 只股票已停止更新（{ratio:.2%}）"
            + ("，达到下限" if ok else f"，低于 {SURVIVORSHIP_MIN_RATIO:.0%} 下限 —— 库内很可能零退市")
        ),
        detail={
            "n_codes": len(info),
            "n_stopped": len(dead),
            "ratio": round(ratio, 6),
            "threshold": SURVIVORSHIP_MIN_RATIO,
            "latest": str(latest.date()),
        },
        hint="" if ok else "补抓退市股历史（DelistedPool.codes_missing_from），否则所有 A 股基准偏高",
    )


def check_panel_density(
    con,
    start: str | None = None,
    end: str | None = None,
) -> CheckResult:
    """面板密度：长表是否接近完整笛卡尔积。

    Args:
        con: 连接。
        start / end: 限定日期范围。

    Returns:
        CheckResult: 结果。

    Note:
        密度 = 实际行数 / （交易日数 × 代码数）。低于 0.90 说明有大量
        「日期 × 股票」缺口 —— 任何「先 pivot 成宽表再 rolling」的实现
        都会因为 NaN 而改变数值语义（``pandas`` 的 ``corr`` 走 NaN 慢路径，
        且 ``rolling`` 默认 ``min_periods`` 会让结果与非缺失时不同）。
    """
    table = _market_table(con)
    where, params = "", []
    if start:
        where += " AND date >= ?"
        params.append(pd.Timestamp(start))
    if end:
        where += " AND date <= ?"
        params.append(pd.Timestamp(end))
    row = db.run(
        con,
        f"""SELECT COUNT(*) AS n_rows, COUNT(DISTINCT date) AS n_dates,
                   COUNT(DISTINCT code) AS n_codes
            FROM {table} WHERE 1=1{where}""",
        params,
    )
    if not row:
        return CheckResult("panel_density", "面板密度", "warn", False, "查询无结果")
    n_rows, n_dates, n_codes = int(row[0][0] or 0), int(row[0][1] or 0), int(row[0][2] or 0)
    if not n_dates or not n_codes:
        return CheckResult("panel_density", "面板密度", "warn", False, "无数据")
    full = n_dates * n_codes
    density = n_rows / full if full else 0.0
    ok = density >= DENSITY_WARN
    return CheckResult(
        name="panel_density",
        title="面板密度",
        severity="warn",
        ok=ok,
        summary=f"{n_rows:,} 行 / ({n_dates} 日 × {n_codes} 只 = {full:,}) = {density:.4f}",
        detail={
            "n_rows": n_rows,
            "n_dates": n_dates,
            "n_codes": n_codes,
            "density": round(density, 6),
            "threshold": DENSITY_WARN,
        },
        hint="" if ok else "长期停牌/未上市导致缺口是正常的；但 pivot 后 rolling 的语义会漂移，需在文档里声明",
    )


def check_date_gaps(con, min_days: int = GAP_DAYS_WARN) -> CheckResult:
    """个股行情断层：是否有超过 ``min_days`` 自然日的断层。

    Args:
        con: 连接。
        min_days: 断层阈值（自然日）。

    Returns:
        CheckResult: 结果。

    Note:
        **阈值不能小。** A 股长期停牌很常见，实测 >60 天断层里 99% 分位
        才 1283 天、最大 2394 天（000156，真实停牌）—— 它们都是真实停牌，
        不是数据缺失。用 60 天会把大量正常停牌误报成问题。

        真正扭曲结论的是「超过一个完整年度」的断层：年化、TTM 财务对齐、
        年度分组回测全部失真。
    """
    table = _market_table(con)
    rows = db.run(
        con,
        f"""WITH d AS (
                SELECT code, date, LAG(date) OVER (PARTITION BY code ORDER BY date) AS prev_date
                FROM {table}
            )
            SELECT code, prev_date, date, date_diff('day', prev_date, date) AS gap_days
            FROM d WHERE prev_date IS NOT NULL AND date_diff('day', prev_date, date) > ?
            ORDER BY gap_days DESC""",
        [int(min_days)],
    )
    n_codes = int(db.scalar(con, f"SELECT COUNT(DISTINCT code) FROM {table}") or 0)
    if not rows:
        return CheckResult(
            name="date_gaps",
            title="行情断层",
            severity="warn",
            ok=True,
            summary=f"无超过 {min_days} 天的断层",
            detail={"n_codes": n_codes, "n_gaps": 0, "threshold_days": min_days},
        )
    gaps = pd.DataFrame(rows, columns=["code", "prev_date", "date", "gap_days"])
    affected = gaps["code"].nunique()
    ratio = affected / n_codes if n_codes else 0.0
    ok = ratio <= GAP_AFFECTED_WARN
    worst = gaps.iloc[0]
    return CheckResult(
        name="date_gaps",
        title="行情断层",
        severity="warn",
        ok=ok,
        summary=(
            f"{len(gaps)} 处超过 {min_days} 天的断层，涉及 {affected}/{n_codes} 只（{ratio:.2%}）"
            f"；最大 {int(worst['gap_days'])} 天（{worst['code']}）"
        ),
        detail={
            "n_gaps": len(gaps),
            "n_codes_affected": affected,
            "ratio": round(ratio, 6),
            "threshold_ratio": GAP_AFFECTED_WARN,
            "max_gap_days": int(worst["gap_days"]),
            "max_gap_code": str(worst["code"]),
        },
        hint="" if ok else "少量长期停牌是常态；但跨断层做年化/年度分组会失真，需在回测里剔除或声明",
    )


def check_partial_days(con, tail: int = 30) -> CheckResult:
    """残缺交易日：最近若干天里是否有「只写了一部分」的日子。

    Args:
        con: 连接。
        tail: 检查最近多少天。

    Returns:
        CheckResult: 结果。

    Note:
        **这是旧项目踩过的坑。** 增量入库是逐只股票写的，写完最后一只之前
        库里已经有「当天」的行。实测 ``2026-10-26``/``2026-10-27`` 各只有
        1 行，而 ``2026-10-23`` 有 1796 行。拿残缺日去选股，股票池就从
        1796 只变成 1 只，**而且不报错**。
    """
    table = _market_table(con)
    rows = db.run(
        con,
        f"""SELECT date, COUNT(*) AS n FROM {table}
            GROUP BY date ORDER BY date DESC LIMIT ?""",
        [int(tail)],
    )
    if not rows:
        return CheckResult("partial_days", "残缺交易日", "warn", False, "无数据")
    frame = pd.DataFrame(rows, columns=["date", "n"])
    median = float(frame["n"].median())
    threshold = median * PARTIAL_DAY_RATIO
    partial = frame[frame["n"] < threshold]
    ok = partial.empty
    worst = partial.iloc[-1] if not partial.empty else None
    return CheckResult(
        name="partial_days",
        title="残缺交易日",
        severity="warn",
        ok=ok,
        summary=(
            f"最近 {len(frame)} 天中位数 {median:.0f} 行"
            + (f"，{len(partial)} 天残缺（最少 {int(partial['n'].min())} 行）" if not partial.empty else "，无残缺日")
        ),
        detail={
            "n_days": len(frame),
            "median_rows": median,
            "threshold_rows": round(threshold, 1),
            "n_partial": len(partial),
            "worst_date": str(worst["date"]) if worst is not None else None,
            "worst_rows": int(worst["n"]) if worst is not None else None,
        },
        hint="" if ok else "用 latest_complete_date() 而不是 MAX(date)；残缺日是增量写一半的产物",
    )


def check_price_limits(con, sample_codes: Sequence[str] | None = None, limit_days: int = 500) -> CheckResult:
    """涨跌幅是否越过交易规则。

    Args:
        con: 连接。
        sample_codes: 限定代码（``None`` 用 ``limit_days`` 内的全市场）。
        limit_days: 只看最近多少天（全市场扫描太慢）。

    Returns:
        CheckResult: 结果。

    Note:
        **用 20% 而不是 10% 作阈值** —— 创业板/科创板本来就是 20% 涨跌停，
        用 10% 会把正常涨停全报成脏数据。守卫要抓的是「明显不可能」的
        单日涨跌（除权、未复权混用、脏数据），不是精确规则校验。

        用 ``close`` 而不是 ``hfq_close``：复权价连续，除权跳空会被抹平，
        正好掩盖要抓的问题。
    """
    table = _market_table(con)
    latest = db.scalar(con, f"SELECT MAX(date) FROM {table}")
    if latest is None:
        return CheckResult("price_limits", "涨跌停越界", "critical", False, "无数据")
    start = pd.Timestamp(latest) - pd.Timedelta(days=int(limit_days))
    # 参数必须**按 SQL 里 `?` 出现的顺序**排：start -> code IN -> gap -> 阈值
    where = ""
    code_params: list[Any] = []
    if sample_codes:
        placeholders = ", ".join("?" for _ in sample_codes)
        where = f" AND code IN ({placeholders})"
        code_params = [str(c) for c in sample_codes]
    # **必须"回到前一天"再算涨跌幅，而且要求前一天是紧邻交易日。**
    #
    # 第一版只用了 LAG(close)，于是停牌很久后复牌的第一天，LAG 拿到的是
    # 停牌前最后一个价 —— 实测 002898 在 2026-06-26 被算成 -95.78%，
    # 而它当天的真实涨跌是 0.35/0.33 - 1 = +6.06%（相对前一日 6-19 的收盘）。
    # 那个"95.78% 暴跌"纯粹是 2000 多天不交易的累积跌幅。
    #
    # 间隔超过 MAX_GAP_FOR_RETURN 个自然日的，不算"单日涨跌幅"。
    # 同时取 hfq_close —— 用来区分「除权/送股」和「真脏数据」。
    has_hfq = "hfq_close" in set(db.table_columns(con, table))
    hfq_expr = "hfq_close" if has_hfq else "NULL AS hfq_close"
    rows = db.run(
        con,
        f"""WITH d AS (
                SELECT code, date, close, {hfq_expr},
                       LAG(close) OVER (PARTITION BY code ORDER BY date) AS prev_close,
                       LAG(hfq_close) OVER (PARTITION BY code ORDER BY date) AS prev_hfq,
                       LAG(date)  OVER (PARTITION BY code ORDER BY date) AS prev_date
                FROM {table} WHERE date >= ?{where}
            )
            SELECT code, date, prev_close, close, prev_hfq, hfq_close,
                   (close / prev_close - 1) AS ret
            FROM d WHERE prev_close IS NOT NULL AND prev_close > 0
              AND prev_date IS NOT NULL
              AND date_diff('day', prev_date, date) <= ?
              AND ABS(close / prev_close - 1) > ?
            ORDER BY ABS(close / prev_close - 1) DESC""",
        [start, *code_params, MAX_GAP_FOR_RETURN, LIMIT_GROWTH + LIMIT_TOLERANCE],
    )
    if not rows:
        return CheckResult(
            name="price_limits",
            title="涨跌停越界",
            severity="critical",
            ok=True,
            summary=f"近 {limit_days} 天无越过 ±{LIMIT_GROWTH:.0%} 的单日涨跌",
            detail={"threshold": LIMIT_GROWTH, "n_violations": 0},
        )
    frame = pd.DataFrame(rows, columns=["code", "date", "prev_close", "close", "prev_hfq", "hfq_close", "ret"])

    # **区分「除权/送股」与「真脏数据」**：
    # 未复权价跳空但后复权价连续 -> 是除权/送股/份额折算，属正常公司行为。
    # 实测 002594（比亚迪）2025-07-29 从 337 跳到 111.42（1 拆 3），
    # 而 hfq_close 从 349.74 到 351.04（连续）—— 这是正常的，不是脏数据。
    #
    # 只有**两边都跳**才是可疑的。旧实现把所有 >20% 都报成 critical，
    # 结果 111 处里真正的脏数据可能只有几处，告警完全淹没在噪声里。
    both_valid = frame["prev_hfq"].notna() & frame["hfq_close"].notna() & (frame["prev_hfq"] > 0)
    hfq_ret = frame["hfq_close"] / frame["prev_hfq"] - 1
    is_adjustment = both_valid & (hfq_ret.abs() <= LIMIT_GROWTH + LIMIT_TOLERANCE)
    suspicious = frame[~(both_valid & is_adjustment) | ~both_valid].copy()

    n_total = len(frame)
    n_adjust = int(is_adjustment.sum())
    n_suspicious = len(suspicious)
    detail: dict[str, Any] = {
        "n_violations": n_total,
        "n_corporate_action": n_adjust,
        "n_suspicious": n_suspicious,
        "threshold": LIMIT_GROWTH,
        "hfg_checked": has_hfq,
    }
    if n_suspicious:
        worst = suspicious.iloc[0]
        detail.update(
            {
                "max_abs_ret": round(float(suspicious["ret"].abs().max()), 6),
                "max_code": str(worst["code"]),
                "max_date": str(worst["date"]),
            }
        )
        return CheckResult(
            name="price_limits",
            title="涨跌停越界",
            severity="critical",
            ok=False,
            summary=(
                f"{n_suspicious} 处可疑跳空（未复权与后复权**都**越过 ±{LIMIT_GROWTH:.0%}），"
                f"涉及 {suspicious['code'].nunique()} 只；"
                f"最大 {worst['ret']:.2%}（{worst['code']} {worst['date']}）。"
                f"另有 {n_adjust} 处是除权/送股（后复权连续），属正常"
            ),
            detail=detail,
            hint="检查是否未复权价被当复权价用；若价格确实无误，说明该标的有 >20% 的真实单日涨跌（如科创板新股上市首日）",
        )
    return CheckResult(
        name="price_limits",
        title="涨跌停越界",
        severity="critical",
        ok=True,
        summary=(
            f"{n_total} 处越过 ±{LIMIT_GROWTH:.0%} 的未复权跳空**全部**是除权/送股" f"（后复权连续），无真脏数据"
            if n_total
            else f"近 {limit_days} 天无越过 ±{LIMIT_GROWTH:.0%} 的单日涨跌"
        ),
        detail=detail,
    )


def check_staleness(con, max_lag_days: int = STALE_DAYS_WARN) -> CheckResult:
    """数据新鲜度：最新行情距今天数。

    Args:
        con: 连接。
        max_lag_days: 容忍的自然日滞后。

    Returns:
        CheckResult: 结果。

    Note:
        与 :mod:`quant1.data.freshness` 的区别：这里只做「够不够新」的一条
        判据，便于塞进完整性报告；``freshness`` 提供更细的明细。
    """
    table = _market_table(con)
    latest = db.scalar(con, f"SELECT MAX(date) FROM {table}")
    if latest is None:
        return CheckResult("staleness", "数据新鲜度", "warn", False, "无数据")
    latest_ts = pd.Timestamp(latest).normalize()
    today = pd.Timestamp.today().normalize()
    lag = int((today - latest_ts).days)
    ok = lag <= max_lag_days
    return CheckResult(
        name="staleness",
        title="数据新鲜度",
        severity="warn",
        ok=ok,
        summary=f"最新行情 {latest_ts.date()}，距今 {lag} 天" + ("" if ok else f"（超过 {max_lag_days} 天）"),
        detail={"latest": str(latest_ts.date()), "lag_days": lag, "threshold_days": max_lag_days},
        hint="" if ok else "跑 update pipeline 补数据",
    )


def check_future_leak(con, table: str = "stocks_data_all") -> CheckResult:
    """财务数据的未来函数：``publish_date`` 是否晚于 ``date``。

    Args:
        con: 连接。
        table: 宽表名。

    Returns:
        CheckResult: 结果。

    Note:
        **这条来自 qlib ``data/pit.py`` 的思路：拒绝比静默裁剪好。**
        qlib 在 PIT 表达式引用未来期时直接 raise
        （"PIT database does not support referring to future period"）。

        这里检查的是：宽表里每行的 ``publish_date`` 是否 <= ``date``。
        若某行的 ``publish_date`` 晚于 ``date``，说明它在用「还没公布的
        财报」—— 这是回测里最典型的未来函数，而且**完全不报错**，
        只会让收益虚高。

        ``stocks_data_finance`` 原始表天然有 ``publish_date > report_date``
        （那是正常的），所以不能查它。
    """
    if not db.table_exists_quiet(con, table):
        return CheckResult(
            name="future_leak",
            title="财务未来函数",
            severity="critical",
            ok=True,
            summary=f"表 {table} 不存在，跳过",
            detail={"table": table, "skipped": True},
        )
    cols = set(db.table_columns(con, table))
    if not {"date", "publish_date"} <= cols:
        return CheckResult(
            name="future_leak",
            title="财务未来函数",
            severity="critical",
            ok=True,
            summary=f"表 {table} 缺 date/publish_date 列，跳过",
            detail={"table": table, "skipped": True},
        )
    rows = db.run(
        con,
        f"""SELECT COUNT(*) FROM {table}
            WHERE publish_date IS NOT NULL AND date IS NOT NULL
              AND publish_date > date""",
    )
    n_bad = int(rows[0][0] or 0) if rows else 0
    total = int(db.scalar(con, f"SELECT COUNT(*) FROM {table}") or 0)
    ok = n_bad == 0
    return CheckResult(
        name="future_leak",
        title="财务未来函数",
        severity="critical",
        ok=ok,
        summary=(f"{n_bad}/{total} 行的 publish_date 晚于 date" + ("" if ok else " —— 用了尚未公布的财报，回测收益会虚高")),
        detail={"table": table, "n_bad": n_bad, "n_total": total},
        hint="" if ok else "宽表构建时按 publish_date 做 as-of join，不能用 report_date",
    )


#: 检查注册表：``{名字: (函数, 是否需要表存在)}``。
#: 借鉴 vnpy ``AlphaDataset`` 的「三段式可替换」思路 —— 检查项能按名字单独跑。
CHECKS: dict[str, Callable[..., CheckResult]] = {
    "staleness": check_staleness,
    "survivorship": check_survivorship,
    "panel_density": check_panel_density,
    "date_gaps": check_date_gaps,
    "partial_days": check_partial_days,
    "price_limits": check_price_limits,
    "future_leak": check_future_leak,
}

#: 默认检查顺序：便宜的先跑（避免全表扫描先失败）。
DEFAULT_ORDER: Sequence[str] = (
    "staleness",
    "survivorship",
    "panel_density",
    "partial_days",
    "date_gaps",
    "price_limits",
    "future_leak",
)


def run_checks(
    con=None,
    names: Sequence[str] | None = None,
    **kwargs: Any,
) -> IntegrityReport:
    """跑完整性检查。

    Args:
        con: 连接；``None`` 用默认可读连接。
        names: 只跑这些检查；``None`` 跑 :data:`DEFAULT_ORDER`。
        **kwargs: 透传给各检查（不认识的会被忽略）。

    Returns:
        IntegrityReport: 汇总报告。

    Note:
        单项检查抛异常时**不让整份报告失败** —— 记成一个 ``critical``
        失败项。旧项目的实现会让一个检查的异常冒到顶层，结果什么都没得到。
    """
    con = con if con is not None else db.connect()
    selected = list(names) if names else list(DEFAULT_ORDER)
    unknown = [n for n in selected if n not in CHECKS]
    if unknown:
        raise KeyError(f"未知检查项 {unknown}；可用：{sorted(CHECKS)}")

    results: list[CheckResult] = []
    for name in selected:
        func = CHECKS[name]
        try:
            results.append(func(con))
        except Exception as exc:  # noqa: BLE001 - 单项失败不该中断整份报告
            logger.warning("检查 %s 失败：%s: %s", name, type(exc).__name__, exc)
            results.append(
                CheckResult(
                    name=name,
                    title=name,
                    severity="critical",
                    ok=False,
                    summary=f"检查本身出错：{type(exc).__name__}: {exc}",
                    hint="这是检查代码的问题，不是数据问题",
                )
            )
    return IntegrityReport(results=results, as_of=pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"))


__all__ = [
    "CHECKS",
    "DEFAULT_ORDER",
    "DENSITY_WARN",
    "GAP_AFFECTED_WARN",
    "GAP_DAYS_WARN",
    "LIMIT_GROWTH",
    "LIMIT_MAIN",
    "LIMIT_TOLERANCE",
    "MARKET_TABLE",
    "MAX_GAP_FOR_RETURN",
    "PARTIAL_DAY_RATIO",
    "STALE_DAYS_WARN",
    "SURVIVORSHIP_MIN_RATIO",
    "CheckResult",
    "IntegrityReport",
    "check_date_gaps",
    "check_future_leak",
    "check_panel_density",
    "check_partial_days",
    "check_price_limits",
    "check_staleness",
    "check_survivorship",
    "run_checks",
]
