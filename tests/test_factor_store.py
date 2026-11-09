"""因子结果持久化：三张表 + 因子名迁移。

迁移期的旧新对照在临时脚本里跑：
- IC 表 3 行：写入/读回/列/数值全一致
- 冗余表 2 行：keep/corr/threshold/sample_dates 一致
- factor_report 3 行：数值一致
- migrate_factor_names：每表 before/renamed/dropped 一致
- 无 CI 重跑保留 CI、显式 clear 才清空 —— 新旧行为一致

**另修了一个旧项目也有的 bug**（NaN vs NULL，见 `test_nan_saved_as_null`）。
"""

from __future__ import annotations

import os

import duckdb
import numpy as np
import pandas as pd
import pytest

from quant1.data import schema
from quant1.factors import store


@pytest.fixture()
def db(tmp_path) -> str:
    """临时空库路径（已建文件 —— 保存函数不静默建库）。"""
    path = str(tmp_path / "factor.duckdb")
    duckdb.connect(path).close()
    return path


def _ic_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "factor": ["f1", "f3", "f14"],
            "IC": [0.05, -0.03, 0.08],
            "IC_std": [0.10, 0.12, 0.09],
            "IC_IR": [0.50, -0.25, 0.89],
            "IC>0占比": [0.6, 0.4, 0.65],
            "n_periods": [100, 90, 110],
            "CI_low": [0.02, -0.05, 0.05],
            "CI_high": [0.08, -0.01, 0.11],
            "CI_width": [0.06, 0.04, 0.06],
            "CI_显著": [True, True, True],
            "方向": ["pos", "neg", "pos"],
            "有效性": ["ok", "ok", "ok"],
            "稳定性": ["high", "mid", "low"],
        }
    )


class _Report:
    """最小可用的 FactorReport 替身（只有 save_factor_reports 读的属性）。"""

    def __init__(self, name: str, top_excess: float = 0.05, ic: float = 0.05) -> None:
        self.name = name
        self.coverage = 0.9
        self.ic = ic
        self.icir = 0.5
        self.ic_pos_ratio = 0.6
        self.g1_cagr = 0.10
        self.g5_cagr = 0.05
        self.spread = 0.05
        self.spread_median = 0.04
        self.top_cagr = 0.12
        self.top_excess = top_excess
        self.monotonic = True
        self.direction = 1
        self.ic_first_half = 0.04
        self.ic_second_half = 0.06


# --------------------------------------------------------------------------
# schema
# --------------------------------------------------------------------------


def test_schema_quotes_reserved_columns() -> None:
    """``end``/``drop`` 是 SQL 关键字，必须加引号。

    漏引号时**建表语句**会直接语法错，而那条路径只在真正写库时才走到 ——
    不碰真实库的单元测试发现不了。
    """
    assert schema.quote_ident("end") == '"end"'
    assert schema.quote_ident("drop") == '"drop"'
    assert schema.quote_ident("factor") == "factor"
    assert '"end"' in schema.DDL_FACTOR_REPORT
    assert '"drop"' in schema.DDL_FACTOR_REDUNDANCY


def test_schema_three_tables() -> None:
    """三张表 DDL 都在。"""
    assert len(schema.ALL_FACTOR_DDL) == 3
    assert schema.TABLE_FACTOR_REPORT in schema.DDL_FACTOR_REPORT
    assert schema.TABLE_FACTOR_IC in schema.DDL_FACTOR_IC
    assert schema.TABLE_FACTOR_REDUNDANCY in schema.DDL_FACTOR_REDUNDANCY


def test_schema_ic_field_count() -> None:
    """IC 表 21 列（旧库实测 21 列）。"""
    assert len(schema.FACTOR_IC_FIELDS) == 21


# --------------------------------------------------------------------------
# 工具函数
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("2024-01-02", "2024-01-02"),
        ("2024-01-02T15:30:00", "2024-01-02"),
        ("", None),
        (None, None),
    ],
)
def test_as_date(value, expected) -> None:
    """带时间的字符串也能解析（只取前 10 字符）。"""
    got = store.as_date(value)
    assert (None if got is None else got.isoformat()) == expected


def test_as_date_passthrough() -> None:
    """``date``/``datetime`` 都能处理。"""
    from datetime import date, datetime

    assert store.as_date(date(2024, 1, 2)) == date(2024, 1, 2)
    assert store.as_date(datetime(2024, 1, 2, 15, 30)) == date(2024, 1, 2)


def test_canonical_factor_maps_alpha() -> None:
    """``Alpha#69`` 映射到注册表编号。"""
    assert store.canonical_factor("Alpha#69").startswith("f")


def test_canonical_factor_unknown_passthrough() -> None:
    """未登记的名字原样返回 —— 未登记的新因子照样要能落库。"""
    assert store.canonical_factor("zzz_not_registered") == "zzz_not_registered"


def test_canonical_factor_already_canonical() -> None:
    """已是编号的原样返回（幂等）。"""
    assert store.canonical_factor("f1") == "f1"


@pytest.mark.parametrize("value", [float("nan"), np.nan, float("inf"), float("-inf"), None])
def test_say_finite_converts_to_null(value) -> None:
    """NaN/inf 全部转 NULL。

    **本模块最重要的一道转换。** DuckDB 的 DOUBLE 能存 NaN，而 NaN 不等于
    NULL：``ORDER BY x DESC`` 把 NaN 排**最前**，``NULLS LAST`` 对 NaN 无效。
    不转换的话算失败的因子会排到表头，看起来像「最强的因子」。
    """
    assert store.say_finite(value) is None


def test_say_finite_keeps_normal() -> None:
    """正常数值原样。"""
    assert store.say_finite(0.05) == 0.05
    assert store.say_finite("0.05") == 0.05


def test_drop_duplicate_reports() -> None:
    """已知重复因子被剔除并告警。"""
    reports = [_Report("f1"), _Report("rev_1m"), _Report("f3")]
    kept = store.drop_duplicate_reports(reports)
    assert [r.name for r in kept] == ["f1", "f3"]


def test_drop_duplicate_reports_empty() -> None:
    """空输入返回空。"""
    assert store.drop_duplicate_reports([]) == []


# --------------------------------------------------------------------------
# IC 表
# --------------------------------------------------------------------------


def test_save_and_load_ic_roundtrip(db: str) -> None:
    """写入后读回，行数与列齐全。"""
    n = store.save_ic_table(_ic_frame(), start="2020-01-01", end="2024-12-31", freq=5, step=5, db_path=db)
    assert n == 3
    got = store.load_ic_table(db)
    assert len(got) == 3
    assert list(got.columns) == [name for name, _ in schema.FACTOR_IC_FIELDS]


def test_save_ic_empty_returns_zero(db: str) -> None:
    """空表不写，返回 0。"""
    assert store.save_ic_table(pd.DataFrame(), start="2020-01-01", end="2024-12-31", freq=5, step=5, db_path=db) == 0


def test_save_ic_same_params_overwrites(db: str) -> None:
    """同参数重跑覆盖旧行，不膨胀。"""
    kw = dict(start="2020-01-01", end="2024-12-31", freq=5, step=5, db_path=db)
    store.save_ic_table(_ic_frame(), **kw)
    frame2 = _ic_frame()
    frame2["IC"] = [0.06, -0.02, 0.09]
    store.save_ic_table(frame2, **kw)
    got = store.load_ic_table(db)
    assert len(got) == 3
    assert 0.06 in got["ic"].tolist()


def test_save_ic_different_freq_kept_separately(db: str) -> None:
    """不同 freq 的 IC 是两个不同的数字，必须分开存。

    混在一起就无法回答「这个因子到底多强」。
    """
    store.save_ic_table(_ic_frame(), start="2020-01-01", end="2024-12-31", freq=5, step=5, db_path=db)
    store.save_ic_table(_ic_frame(), start="2020-01-01", end="2024-12-31", freq=20, step=20, db_path=db)
    # 两次写入的 computed_at 不同，``latest_only=True`` 只会返回后一批 ——
    # 要看全部必须显式关掉。
    assert len(store.load_ic_table(db, latest_only=False)) == 6
    assert len(store.load_ic_table(db, latest_only=False, freq=5)) == 3
    assert len(store.load_ic_table(db, latest_only=False, freq=20)) == 3


def test_save_ic_keeps_ci_when_absent(db: str) -> None:
    """不带 CI 重跑**保留**库内旧 CI。

    曾经的实现是「没有就写 NULL」，一次「只刷新 IC」的重跑会把花时间
    算出的区间静默抹掉。
    """
    kw = dict(start="2020-01-01", end="2024-12-31", freq=5, step=5, db_path=db)
    store.save_ic_table(_ic_frame(), **kw)
    before = store.load_ic_table(db)["ci_low"].tolist()

    no_ci = _ic_frame().drop(columns=["CI_low", "CI_high", "CI_width", "CI_显著"])
    store.save_ic_table(no_ci, **kw)
    after = store.load_ic_table(db)
    assert after["ci_low"].tolist() == before


def test_clear_ic_confidence_explicit(db: str) -> None:
    """显式 clear 才清空。"""
    kw = dict(start="2020-01-01", end="2024-12-31", freq=5, step=5, db_path=db)
    store.save_ic_table(_ic_frame(), **kw)
    assert store.clear_ic_confidence(db) == 3
    assert store.load_ic_table(db)["ci_low"].isna().all()


def test_clear_ic_confidence_by_freq(db: str) -> None:
    """按 freq 只清一部分。"""
    store.save_ic_table(_ic_frame(), start="2020-01-01", end="2024-12-31", freq=5, step=5, db_path=db)
    store.save_ic_table(_ic_frame(), start="2020-01-01", end="2024-12-31", freq=20, step=20, db_path=db)
    assert store.clear_ic_confidence(db, freq=5) == 3
    assert store.load_ic_table(db, latest_only=False, freq=5)["ci_low"].isna().all()
    assert store.load_ic_table(db, latest_only=False, freq=20)["ci_low"].notna().all()


def test_save_ic_nan_saved_as_null(db: str) -> None:
    """**NaN 必须写成 NULL，不是 NaN。**

    DuckDB 的 DOUBLE 能存 NaN，而 NaN 在 ``ORDER BY DESC`` 下排**最前**，
    ``NULLS LAST`` 对 NaN 无效 —— 算失败的因子会被排到表头，看起来像
    「最强的因子」。旧项目也有这个 bug（实测 ``factor_report`` 里
    ``top_excess=NaN`` 的行排在 0.05 之前）。
    """
    frame = _ic_frame()
    frame.loc[0, "IC"] = np.nan
    store.save_ic_table(frame, start="2020-01-01", end="2024-12-31", freq=5, step=5, db_path=db)

    # 用写连接读（DuckDB 不允许同文件混合配置），由 close_all 统一释放
    from quant1.data.database import close_all, connect

    con = connect(db)
    try:
        is_nan = con.execute("SELECT isnan(ic) FROM factor_ic_report WHERE factor = 'f1'").fetchone()[0]
        is_null = con.execute("SELECT ic IS NULL FROM factor_ic_report WHERE factor = 'f1'").fetchone()[0]
    finally:
        close_all()
    assert is_null is True
    assert not is_nan


def test_load_ic_sorts_by_abs(db: str) -> None:
    """按 ``abs(ic)`` 降序 —— 强负相关与强正相关同样重要。"""
    store.save_ic_table(_ic_frame(), start="2020-01-01", end="2024-12-31", freq=5, step=5, db_path=db)
    got = store.load_ic_table(db)
    assert got["factor"].tolist()[0] == "f14"  # |0.08| 最大


def test_load_ic_empty_table(db: str) -> None:
    """表不存在时返回带列的空表，不抛。"""
    got = store.load_ic_table(db)
    assert got.empty
    assert list(got.columns) == [name for name, _ in schema.FACTOR_IC_FIELDS]


# --------------------------------------------------------------------------
# factor_report
# --------------------------------------------------------------------------


def test_save_and_load_reports(db: str) -> None:
    """写入后读回。"""
    reports = [_Report("f1", 0.05), _Report("f3", 0.02)]
    n = store.save_factor_reports(reports, start="2020-01-01", end="2024-12-31", bench_cagr=0.08, hold=20, n_hold=20, db_path=db)
    assert n == 2
    got = store.load_factor_reports(db)
    assert len(got) == 2


def test_save_reports_empty(db: str) -> None:
    """空列表返回 0。"""
    assert store.save_factor_reports([], start="2020-01-01", end="2024-12-31", bench_cagr=0.08, hold=20, n_hold=20, db_path=db) == 0


def test_save_reports_drops_duplicates(db: str) -> None:
    """重复因子被剔除，写入行数少于报告数。"""
    reports = [_Report("f1"), _Report("rev_1m")]
    n = store.save_factor_reports(reports, start="2020-01-01", end="2024-12-31", bench_cagr=0.08, hold=20, n_hold=20, db_path=db)
    assert n == 1


def test_save_reports_nan_top_excess_sorts_last(db: str) -> None:
    """``top_excess=NaN`` 的记录必须排最后，不是最前。

    这是 NaN-vs-NULL 的直接后果：旧实现在这里把算失败的因子排在 0.05 之前。
    """
    reports = [_Report("f1", 0.05), _Report("f3", np.nan), _Report("f14", -0.02)]
    store.save_factor_reports(reports, start="2020-01-01", end="2024-12-31", bench_cagr=0.08, hold=20, n_hold=20, db_path=db)
    got = store.load_factor_reports(db)
    assert got["factor"].tolist() == ["f1", "f14", "f3"]


def test_save_reports_overwrites_same_params(db: str) -> None:
    """同参数重跑覆盖，不膨胀。"""
    kw = dict(start="2020-01-01", end="2024-12-31", bench_cagr=0.08, hold=20, n_hold=20, db_path=db)
    store.save_factor_reports([_Report("f1", 0.05)], **kw)
    store.save_factor_reports([_Report("f1", 0.07)], **kw)
    got = store.load_factor_reports(db)
    assert len(got) == 1
    assert got["top_excess"].iloc[0] == pytest.approx(0.07)


def test_save_reports_null_train_end_overwrites(db: str) -> None:
    """``train_end=NULL`` 也要能覆盖 —— ``IS NOT DISTINCT FROM`` 的作用。

    用 ``=`` 时 ``NULL = NULL`` 是 NULL（不成立），样本内结果永远删不掉，
    每重跑一次就多一批。
    """
    kw = dict(start="2020-01-01", end="2024-12-31", bench_cagr=0.08, hold=20, n_hold=20, train_end=None, db_path=db)
    store.save_factor_reports([_Report("f1", 0.05)], **kw)
    store.save_factor_reports([_Report("f1", 0.06)], **kw)
    assert len(store.load_factor_reports(db)) == 1


def test_save_reports_different_hold_kept_separately(db: str) -> None:
    """不同 hold 分开存。"""
    store.save_factor_reports([_Report("f1")], start="2020-01-01", end="2024-12-31", bench_cagr=0.08, hold=20, n_hold=20, db_path=db)
    store.save_factor_reports([_Report("f1")], start="2020-01-01", end="2024-12-31", bench_cagr=0.08, hold=60, n_hold=20, db_path=db)
    # 两次写入的 computed_at 不同，``latest_only=True`` 只会返回后一批
    assert len(store.load_factor_reports(db, latest_only=False)) == 2
    assert len(store.load_factor_reports(db, latest_only=False, hold=20)) == 1


def test_load_reports_empty(db: str) -> None:
    """表不存在时返回带列的空表。"""
    got = store.load_factor_reports(db)
    assert got.empty
    assert list(got.columns) == [name for name, _ in schema.FACTOR_REPORT_FIELDS]


def test_latest_computed_at(db: str) -> None:
    """最新写入时间。"""
    assert store.latest_computed_at(db) is None
    store.save_factor_reports([_Report("f1")], start="2020-01-01", end="2024-12-31", bench_cagr=0.08, hold=20, n_hold=20, db_path=db)
    assert store.latest_computed_at(db) is not None


def test_clear_factor_reports(db: str) -> None:
    """清空返回删除行数。"""
    store.save_factor_reports([_Report("f1"), _Report("f3")], start="2020-01-01", end="2024-12-31", bench_cagr=0.08, hold=20, n_hold=20, db_path=db)
    assert store.clear_factor_reports(db) == 2
    assert store.load_factor_reports(db).empty


# --------------------------------------------------------------------------
# 冗余表
# --------------------------------------------------------------------------


def test_save_and_load_redundant_pairs(db: str) -> None:
    """写入后按 |corr| 降序读回。"""
    pairs = [("f1", "f3", 0.93), ("f14", "f3", -0.87)]
    n = store.save_redundant_pairs(pairs, start="2020-01-01", end="2024-12-31", threshold=0.9, sample_dates=200, db_path=db)
    assert n == 2
    got = store.load_redundant_pairs(db)
    assert got["corr"].tolist() == pytest.approx([0.93, -0.87])


def test_redundancy_stores_threshold(db: str) -> None:
    """阈值落库 —— 否则半年后无法判断该不该合并。"""
    store.save_redundant_pairs([("f1", "f3", 0.93)], start="2020-01-01", end="2024-12-31", threshold=0.92, sample_dates=200, db_path=db)
    got = store.load_redundant_pairs(db)
    assert got["threshold"].iloc[0] == pytest.approx(0.92)
    assert int(got["sample_dates"].iloc[0]) == 200


def test_redundancy_same_params_overwrites(db: str) -> None:
    """同区间同阈值覆盖，不膨胀。"""
    kw = dict(start="2020-01-01", end="2024-12-31", threshold=0.9, sample_dates=200, db_path=db)
    store.save_redundant_pairs([("f1", "f3", 0.93)], **kw)
    store.save_redundant_pairs([("f1", "f14", 0.95)], **kw)
    got = store.load_redundant_pairs(db)
    assert len(got) == 1
    assert got["keep"].iloc[0] == "f1"


def test_redundancy_skips_incomplete_triples(db: str) -> None:
    """缺成员的三元组被跳过。"""
    n = store.save_redundant_pairs([("f1", None, 0.9)], start="2020-01-01", end="2024-12-31", threshold=0.9, sample_dates=200, db_path=db)
    assert n == 0


def test_load_redundancy_empty(db: str) -> None:
    """空库返回带列的空表。"""
    got = store.load_redundant_pairs(db)
    assert got.empty
    assert list(got.columns) == [name for name, _ in schema.FACTOR_REDUNDANCY_FIELDS]


# --------------------------------------------------------------------------
# 迁移
# --------------------------------------------------------------------------


def test_migrate_is_idempotent(db: str) -> None:
    """已是规范名的库再迁移一次，renamed=0。"""
    store.save_ic_table(_ic_frame(), start="2020-01-01", end="2024-12-31", freq=5, step=5, db_path=db)
    first = store.migrate_factor_names(db)
    second = store.migrate_factor_names(db)
    assert first["factor_ic_report"]["renamed"] == 0
    assert second["factor_ic_report"]["renamed"] == 0
    assert second["factor_ic_report"]["dropped"] == 0


def test_migrate_reports_before_count(db: str) -> None:
    """``before`` 是该表总行数。"""
    store.save_ic_table(_ic_frame(), start="2020-01-01", end="2024-12-31", freq=5, step=5, db_path=db)
    report = store.migrate_factor_names(db)
    assert report["factor_ic_report"]["before"] == 3


def test_migrate_touches_all_three_tables(db: str) -> None:
    """三张表都要处理 —— 漏掉冗余表最隐蔽。"""
    store.save_ic_table(_ic_frame(), start="2020-01-01", end="2024-12-31", freq=5, step=5, db_path=db)
    store.save_redundant_pairs([("f1", "f3", 0.93)], start="2020-01-01", end="2024-12-31", threshold=0.9, sample_dates=200, db_path=db)
    store.save_factor_reports([_Report("f1")], start="2020-01-01", end="2024-12-31", bench_cagr=0.08, hold=20, n_hold=20, db_path=db)
    report = store.migrate_factor_names(db)
    assert set(report) == {schema.TABLE_FACTOR_IC, schema.TABLE_FACTOR_REPORT, schema.TABLE_FACTOR_REDUNDANCY}


def test_migrate_returns_empty_when_db_missing(tmp_path) -> None:
    """库文件不存在时返回空 dict，不抛。"""
    missing = str(tmp_path / "nope.duckdb")
    assert store.migrate_factor_names(missing) == {}


# --------------------------------------------------------------------------
# ensure_ic_columns
# --------------------------------------------------------------------------


def test_ensure_ic_columns_adds_missing(db: str) -> None:
    """旧表缺列时补上，且补成可空。"""
    con = duckdb.connect(db)
    try:
        # 只有 4 列的「旧表」
        con.execute("CREATE TABLE factor_ic_report (factor VARCHAR NOT NULL, start DATE, ic DOUBLE, computed_at TIMESTAMP)")
        store.ensure_ic_columns(con)
        cols = {r[1] for r in con.execute("PRAGMA table_info('factor_ic_report')").fetchall()}
    finally:
        con.close()
    assert {"ci_low", "ci_high", "ci_width", "ci_significant", "n_periods"}.issubset(cols)


def test_ensure_ic_columns_uses_column_index_1(db: str) -> None:
    """``PRAGMA table_info`` 的名字在第 2 列。

    用 ``row[0]`` 会拿到序号，于是每一列都被判为「缺失」并触发
    ``Column with name "factor" already exists``。
    """
    con = duckdb.connect(db)
    try:
        con.execute(schema.DDL_FACTOR_IC)
        # 表已完整 —— 不该重复加列（会抛）
        store.ensure_ic_columns(con)
        store.ensure_ic_columns(con)
    finally:
        con.close()


def test_open_refuses_missing_db(tmp_path) -> None:
    """显式路径且文件不存在时抛错，不静默建空库。

    静默建成一个只有三张因子表的空库，后续 SELECT 返回空表而不是报错 ——
    「我以为在写主库，其实写进了一个刚建的空文件」是最难发现的错误。
    """
    missing = str(tmp_path / "nope.duckdb")
    with pytest.raises(FileNotFoundError):
        store.save_ic_table(_ic_frame(), start="2020-01-01", end="2024-12-31", freq=5, step=5, db_path=missing)


def test_db_path_of() -> None:
    """默认路径解析。"""
    assert store.db_path_of(None) == os.path.normpath(store.db_path_of(None))
    assert store.db_path_of("x/y.duckdb") == os.path.normpath("x/y.duckdb")


@pytest.mark.network
def test_real_db_factor_tables_intact() -> None:
    """真实库的三张因子表可读，且所有因子名都是规范编号。

    实测 144 个因子名全部能在注册表查到（f1~f159 的子集）。
    """
    import duckdb as _duck

    from quant1.data.database import DEFAULT_DATA_DIR

    path = os.path.join(DEFAULT_DATA_DIR, "quant_data.duckdb")
    if not os.path.exists(path):
        pytest.skip("真实库不存在")
    con = _duck.connect(path, read_only=True)
    try:
        for table in (schema.TABLE_FACTOR_IC, schema.TABLE_FACTOR_REPORT, schema.TABLE_FACTOR_REDUNDANCY):
            assert con.execute(f"SELECT count(*) FROM {table}").fetchone()[0] >= 0
        names = {r[0] for r in con.execute(f"SELECT DISTINCT factor FROM {schema.TABLE_FACTOR_IC}").fetchall()}
    finally:
        con.close()
    from quant1.factors.registry import by_name

    unknown = [n for n in names if by_name(n) is None]
    assert not unknown, f"未登记因子名: {sorted(unknown)[:5]}"
