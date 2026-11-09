"""数据管线：行情 / 财务增量判定、披露截止日、分区落盘、库重建。

迁移期与旧项目的对照（临时脚本，跑完即弃）：

- ``is_etf`` 8 个代码：一致
- ``window_years`` 5 个 since：一致
- ``disclosure_deadline`` 5 个报告期：一致；**非法月份新实现报错**
- ``pending_codes`` / ``slice_new_rows`` / ``resolve_codes``：一致
- 真实库 ``latest_dates``：2,392 只，代码集与值**全一致**
- 真实库 ``latest_finance_dates``：2,378 只，值全一致
- ``incomplete_report_codes(2026-09-30)``：13 只缺关键列，集合**完全一致**

本模块修掉 ``disclosure_deadline`` 对非法月份的静默回退（见其测试）。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant1.data import finance_pipeline as F
from quant1.data import pipeline as P

# --------------------------------------------------------------------------
# 代码归一与判定
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("code", "expect"),
    [
        ("510300", True),  # 上交所 ETF
        ("512690", True),
        ("159915", True),  # 深交所 ETF
        ("511010", True),
        ("600519", False),
        ("000001", False),
        ("300750", False),
        ("688111", False),
    ],
)
def test_is_etf(code: str, expect: bool) -> None:
    """ETF 前缀判断。"""
    assert P.is_etf(code) is expect


def test_normalize_code() -> None:
    """代码归一到 6 位字符串（不经过 int，避免丢前导零）。"""
    assert P.normalize_code("000001") == "000001"
    assert P.normalize_code(600519) == "600519"  # type: ignore[arg-type]
    assert P.normalize_code("  1234  ") == "001234"


@pytest.mark.parametrize(
    ("since", "expect"),
    [
        (None, -1),  # 全新股票 → 全历史
        ("2026-10-01", 1),  # 约 1 个月 → int(0)+1 = 1
        ("2025-11-06", 2),  # 正好 1 年 → int(1)+1 = 2
        ("2020-01-01", 7),  # 6.8 年 → int(6)+1 = 7
        ("1995-01-01", -1),  # 超过 30 年 → 全历史
    ],
)
def test_window_years(since: str | None, expect: int) -> None:
    """增量窗口推算：``int(天数//365) + 1``，>= 30 年取全历史。"""
    got = P.window_years(None if since is None else pd.Timestamp(since), today=pd.Timestamp("2026-11-06"))
    assert got == expect


def test_window_years_slack() -> None:
    """多要一年 —— 正好差 N 年时请求 N+1 年，不会漏掉跨年那几天。

    边界：差 365 天整 → ``int(365//365)+1 = 2``；差 364 天 → ``int(0)+1 = 1``。
    """
    today = pd.Timestamp("2026-11-06")
    assert P.window_years(pd.Timestamp("2025-11-06"), today=today) == 2
    assert P.window_years(pd.Timestamp("2025-11-07"), today=today) == 1


# --------------------------------------------------------------------------
# 增量筛选
# --------------------------------------------------------------------------


def test_pending_codes() -> None:
    """库内日期早于基准的都要更新（**严格小于**，等于基准的算已最新）。"""
    existing = {"000001": pd.Timestamp("2026-11-01"), "000002": pd.Timestamp("2026-11-06")}
    got = P.pending_codes(["000001", "000002", "000003"], existing, pd.Timestamp("2026-11-06"))
    assert got == ["000001", "000003"]


def test_pending_codes_none_means_all() -> None:
    """``bench is None`` 时**全部重抓**而不是跳过。

    「无法判断」与「都已最新」是两件事，混淆它们会让增量永远空转 ——
    这正是 ``MAX(date)`` 基准那个 bug 的形态。
    """
    got = P.pending_codes(["a", "b"], {"a": pd.Timestamp("2026-11-06")}, None)
    assert got == ["a", "b"]


def test_pending_codes_preserves_order() -> None:
    """输出保持输入顺序（便于切块与限流）。"""
    targets = ["c", "a", "b"]
    got = P.pending_codes(targets, {}, pd.Timestamp("2026-11-06"))
    assert got == targets


def test_slice_new_rows() -> None:
    """只保留 ``since`` 之后、``until`` 当天及之前的行。"""
    idx = pd.bdate_range("2026-10-01", "2026-11-10")
    frame = pd.DataFrame({"date": idx, "close": np.arange(len(idx), dtype=float)})
    got = P.slice_new_rows(frame, since=pd.Timestamp("2026-11-01"), until=pd.Timestamp("2026-11-06"))
    assert len(got) > 0
    assert got["date"].min() > pd.Timestamp("2026-11-01")
    assert got["date"].max() <= pd.Timestamp("2026-11-06")


def test_slice_new_rows_until_only() -> None:
    """只给 ``until`` 时是纯截断（快照语义）。"""
    idx = pd.bdate_range("2026-10-01", "2026-11-10")
    frame = pd.DataFrame({"date": idx, "v": 1.0})
    got = P.slice_new_rows(frame, until=pd.Timestamp("2026-10-15"))
    assert got["date"].max() <= pd.Timestamp("2026-10-15")


def test_slice_new_rows_empty() -> None:
    """空表返回空表，保持列名。"""
    empty = pd.DataFrame(columns=["date", "close"])
    got = P.slice_new_rows(empty)
    assert got.empty
    assert list(got.columns) == ["date", "close"]


def test_resolve_codes_explicit_not_filtered() -> None:
    """**显式 ``codes`` 不受 ETF 过滤影响。**

    过滤掉会让 ``--codes 510300`` 静默变成「没有需要更新的股票」。
    """
    got = P.resolve_codes(codes=["510300"], include_etf=False)
    assert got == ["510300"]


def test_resolve_codes_pool_filters_etf() -> None:
    """数据库代码池默认剔除 ETF（无财报且抓取慢）。"""
    got = P.resolve_codes(existing=["600519", "510300", "000001"], include_etf=False)
    assert got == ["000001", "600519"]
    got = P.resolve_codes(existing=["600519", "510300", "000001"], include_etf=True)
    assert got == ["000001", "510300", "600519"]


def test_resolve_codes_limit_after_sort() -> None:
    """``limit`` 在排序之后截（结果确定）。"""
    got = P.resolve_codes(existing=["600519", "000001", "300750"], limit=2)
    assert got == ["000001", "300750"]


def test_resolve_codes_dedup() -> None:
    """显式代码去重。"""
    assert P.resolve_codes(codes=["600519", "000001", "600519"]) == ["000001", "600519"]


# --------------------------------------------------------------------------
# 披露截止日
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("period", "expect"),
    [
        ("2024-03-31", "2024-04-30"),
        ("2024-06-30", "2024-08-31"),
        ("2024-09-30", "2024-10-31"),
        ("2024-12-31", "2025-04-30"),  # 年报跨年
        ("2023-12-31", "2024-04-30"),
    ],
)
def test_disclosure_deadline(period: str, expect: str) -> None:
    """法定披露截止日。"""
    assert P.disclosure_deadline(period) == pd.Timestamp(expect)


def test_disclosure_deadline_rejects_bad_month() -> None:
    """非法报告期月份必须报错。

    **旧实现静默回退到「报告期 + 4 个月」**，而那样算出来的日期是错的：
    ``2024-11-30 + 4 个月`` 得到 ``2025-03-30``（因为 2024-11-31 不存在，
    pandas 触发月末调整），比真正的年报截止日 2025-04-30 早了整整 31 天。
    而它不报错 —— 财报会在还没披露的时候就被当成「已披露」。

    这直接违反「无未来函数」：``publish_date`` 早于真实公告日。
    """
    with pytest.raises(ValueError, match="报告期月份必须是"):
        P.disclosure_deadline("2024-05-31")


@pytest.mark.parametrize(
    ("today", "expect"),
    [
        ("2024-04-29", "2023-09-30"),  # 年报还没披露完
        # 2024-04-30 当天：2023 年报与 2024 一季报的截止日都是 4/30，
        # 取更晚的一期 → 一季报。
        ("2024-04-30", "2024-03-31"),
        ("2024-05-01", "2024-03-31"),
        ("2024-08-30", "2024-03-31"),  # 中报还没披露
        ("2024-08-31", "2024-06-30"),  # 中报截止日当天
        ("2024-10-31", "2024-09-30"),
        ("2024-11-15", "2024-09-30"),
        ("2025-01-15", "2024-09-30"),  # 年报要等 4/30
    ],
)
def test_latest_disclosed_period(today: str, expect: str) -> None:
    """「截至今天，最新已披露的报告期」。"""
    assert P.latest_disclosed_period(pd.Timestamp(today)) == pd.Timestamp(expect)


def test_pending_report_periods_new_stock() -> None:
    """全新股票只缺最新一期（往前的历史由接口一次给全）。"""
    got = P.pending_report_periods(None, today=pd.Timestamp("2024-11-15"))
    assert got == [pd.Timestamp("2024-09-30")]


def test_pending_report_periods_advances_by_quarter() -> None:
    """从已有报告期按季推进到最新一期。"""
    got = P.pending_report_periods(pd.Timestamp("2024-03-31"), today=pd.Timestamp("2024-11-15"))
    assert got == [pd.Timestamp("2024-06-30"), pd.Timestamp("2024-09-30")]


def test_pending_report_periods_already_latest() -> None:
    """已是最新时不返回任何期次。"""
    assert P.pending_report_periods(pd.Timestamp("2024-09-30"), today=pd.Timestamp("2024-11-15")) == []


def test_next_period_cycle() -> None:
    """报告期按 3/31 → 6/30 → 9/30 → 12/31 → 次年 3/31 循环。"""
    assert P._next_period(pd.Timestamp("2024-03-31")) == pd.Timestamp("2024-06-30")
    assert P._next_period(pd.Timestamp("2024-06-30")) == pd.Timestamp("2024-09-30")
    assert P._next_period(pd.Timestamp("2024-09-30")) == pd.Timestamp("2024-12-31")
    assert P._next_period(pd.Timestamp("2024-12-31")) == pd.Timestamp("2025-03-31")


# --------------------------------------------------------------------------
# 财务增量
# --------------------------------------------------------------------------


def test_fresh_cutoff() -> None:
    """「算作最新」的下界 = 今天 − 容差天数。"""
    got = F.fresh_cutoff(pd.Timestamp("2024-11-15"), 100)
    assert got == pd.Timestamp("2024-08-07")


def test_select_pending_skips_fresh() -> None:
    """报告期足够新且列完整的跳过。"""
    existing = {"a": pd.Timestamp("2024-09-30"), "b": pd.Timestamp("2020-03-31")}
    pending, skipped = F.select_pending(["a", "b"], existing, incomplete=set(), today=pd.Timestamp("2024-11-15"))
    assert pending == ["b"]
    assert skipped == 1


def test_select_pending_incomplete_forces_refetch() -> None:
    """报告期对但关键列缺失的**必须重抓**。

    报告期对不代表数据全 —— 实测 2021 年前后的补发数据常有这种情况。
    """
    existing = {"a": pd.Timestamp("2024-09-30")}
    pending, skipped = F.select_pending(["a"], existing, incomplete={"a"}, today=pd.Timestamp("2024-11-15"))
    assert pending == ["a"]
    assert skipped == 0


def test_select_pending_unknown_code() -> None:
    """库里没有的代码必然待抓。"""
    pending, skipped = F.select_pending(["x"], {}, incomplete=set(), today=pd.Timestamp("2024-11-15"))
    assert pending == ["x"] and skipped == 0


def test_select_pending_after_limit() -> None:
    """跳过计数与待抓数之和等于传入总数（limit 已在外层切过）。"""
    targets = [f"{i:06d}" for i in range(10)]
    existing = {c: pd.Timestamp("2024-09-30") for c in targets[:7]}
    pending, skipped = F.select_pending(targets, existing, incomplete=set(), today=pd.Timestamp("2024-11-15"))
    assert skipped == 7
    assert len(pending) == 3
    assert skipped + len(pending) == len(targets)


# --------------------------------------------------------------------------
# 落盘
# --------------------------------------------------------------------------


def test_drop_all_na_columns() -> None:
    """整列 NA 的列被丢掉，但分区键要保留。

    pyarrow 会把整列 NA 写成 Arrow ``null`` 类型，于是同一批分区之间、
    以及和目录里历史文件之间出现 ``double``/``null`` 的 schema 冲突，
    入库直接报 ``Unsupported cast from double to null``。
    """
    frame = pd.DataFrame({"a": [1.0, 2.0], "b": [np.nan, np.nan], "report_date": ["2024-03-31"] * 2})
    clean, dropped = F.drop_all_na_columns(frame)
    assert dropped == ["b"]
    assert "b" not in clean.columns
    assert "report_date" in clean.columns


def test_drop_all_na_columns_keeps_non_empty() -> None:
    """没有全空列时原样返回。"""
    frame = pd.DataFrame({"a": [1.0, np.nan]})
    clean, dropped = F.drop_all_na_columns(frame)
    assert dropped == []
    assert list(clean.columns) == ["a"]


def test_partition_by_report_date() -> None:
    """按 ``report_date`` 分区，且**文件里去掉该列**。

    分区列由目录名 ``report_date=...`` 提供。若文件里也留一列，读回时
    pyarrow 会拿「文件里的类型」与「目录推断的类型」比对，一旦不一致
    （``large_string`` vs ``string``）就报
    ``Unable to merge: Field report_date has incompatible types``。
    """
    frame = pd.DataFrame({"report_date": ["2024-03-31", "2024-03-31", "2024-06-30"], "v": [1, 2, 3]})
    parts = F.partition_by_report_date(frame)
    assert sorted(parts) == ["2024-03-31", "2024-06-30"]
    assert all("report_date" not in g.columns for g in parts.values())
    assert sum(len(g) for g in parts.values()) == 3


def test_partition_by_report_date_empty() -> None:
    """空表返回空 dict。"""
    assert F.partition_by_report_date(pd.DataFrame(columns=["report_date", "v"])) == {}


def test_write_partitioned_roundtrip(tmp_path) -> None:
    """落盘后能按 hive 分区读回。"""
    frame = pd.DataFrame(
        {
            "report_date": ["2024-03-31", "2024-06-30"],
            "report_code": ["600519", "000001"],
            "eps": [1.0, 2.0],
            "all_na": [np.nan, np.nan],
        }
    )
    root, written = F.write_partitioned(frame, root=tmp_path)
    assert len(written) == 2
    for path in written:
        assert path.endswith(F.PART_FILE_NAME)
    got = pd.read_parquet(tmp_path / "report_date=2024-03-31" / F.PART_FILE_NAME)
    assert "all_na" not in got.columns
    assert "report_date" not in got.columns
    assert len(got) == 1


def test_write_partitioned_fixed_filename(tmp_path) -> None:
    """同一分区重复写会**覆盖**，不累积随机文件。"""
    frame = pd.DataFrame({"report_date": ["2024-03-31"], "v": [1.0]})
    F.write_partitioned(frame, root=tmp_path)
    F.write_partitioned(frame, root=tmp_path)
    files = list((tmp_path / "report_date=2024-03-31").iterdir())
    assert len(files) == 1


# --------------------------------------------------------------------------
# 汇总
# --------------------------------------------------------------------------


def test_summarize_quotes_blocked() -> None:
    """被时段闸门拦下时的提示要点明原因。"""
    text = P.summarize_quotes({"blocked": True, "reason": "收盘前不更新"})
    assert "收盘前不更新" in text


def test_summarize_quotes_normal() -> None:
    """正常结果包含五个关键数字。"""
    text = P.summarize_quotes({"targets": 100, "pending": 20, "ok": 18, "empty": 1, "fail": 1, "rows": 5000, "elapsed": 3.2})
    assert "目标 100" in text
    assert "新增 5,000 行" in text


def test_finance_summarize() -> None:
    """财务汇总包含跳过数与失败名单。"""
    text = F.summarize(
        {"codes": 10, "skipped": 3, "ok": 6, "fail": 1, "rows": 100, "parquet_dir": "/x", "ingested": 100, "failed_codes": ["000001"]}, "hs300"
    )
    assert "hs300" in text
    assert "000001" in text


def test_empty_result_template() -> None:
    """空结果模板的键固定。"""
    got = F._empty_result()
    assert set(got) == {"codes", "ok", "fail", "rows", "parquet_dir", "ingested", "stopped", "skipped", "failed_codes"}


def test_constants_consistency() -> None:
    """常量之间的关系。"""
    assert len(P.DISCLOSURE_DEADLINE) == 4
    assert P.FULL_HISTORY_YEARS > P.WINDOW_SLACK_YEARS
    assert F.BATCH_PAUSE_RANGE[0] < F.BATCH_PAUSE_RANGE[1]
    assert "扣非净利润" in F.REQUIRED_FINANCE_COLUMNS
    assert P.DEFAULT_CHUNK_SIZE > 0


def test_rebuild_database_signature() -> None:
    """``rebuild_database`` 存在且参数正确。"""
    import inspect

    sig = inspect.signature(P.rebuild_database)
    assert list(sig.parameters) == ["db_path", "keep_backup"]
