"""粗筛池：选股粗筛 + 路径 + 清理 / 导出 / 补缺。

迁移期与旧项目的对照（临时脚本，跑完即弃）：

- ``pe_predicate`` 5 组 / ``rank_expression`` / ``screen_sql`` 3 组：**逐字一致**
- ``resolve_screen_date`` 4 个日期：一致（含「残缺日返回 None」）
- ``screen_codes`` 3 个日期：2,120 只快照、894/865/697 只入选，**列表相等**
  且连续两次调用**完全可复现**
- ``screen_snapshot``：形状 (2120, 7) / 列 / code / mv / PE / rk 全一致
- ``screened_long_frame`` 2023H1：形状 (101,494, 7) 与数值 maxdiff **0**
- ``summarize_ic``：文本**逐字符**一致（含空表分支）

本模块把粗筛的三个口径固化下来（逐日滚动、确定性 tie-breaker、
不对称 PE 边界），每个都有对应的回归测试。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quant1 import paths
from quant1.data import screen as S
from quant1.scripts import screen as SC

# --------------------------------------------------------------------------
# 路径
# --------------------------------------------------------------------------


def test_data_root_env_override(monkeypatch, tmp_path) -> None:
    """环境变量覆盖数据根目录。"""
    monkeypatch.setenv(paths.DATA_ROOT_ENV, str(tmp_path))
    assert paths.resolve_data_root() == tmp_path.resolve()


def test_data_root_empty_env_is_unset(monkeypatch) -> None:
    """**空串视为未设置** —— ``Path("")`` 会得到当前目录，是静默错位。"""
    monkeypatch.setenv(paths.DATA_ROOT_ENV, "")
    assert paths.resolve_data_root() == Path(paths.DEFAULT_DATA_ROOT)
    monkeypatch.setenv(paths.DATA_ROOT_ENV, "   ")
    assert paths.resolve_data_root() == Path(paths.DEFAULT_DATA_ROOT)


def test_project_root_is_package_parent() -> None:
    """``project_root`` 是 ``quant1/`` 的上一级。"""
    root = paths.project_root()
    assert (root / "quant1" / "paths.py").exists()


def test_derived_paths_under_data_root() -> None:
    """派生的路径都在数据根目录下。"""
    root = paths.resolve_data_root()
    assert paths.stocks_database_path.parent == root
    assert paths.stocks_data_path.parent == root
    assert paths.stocks_data_finance_path.parent == root
    assert paths.stocks_database_path.name == "quant_data.duckdb"


def test_file_size_mb_missing(tmp_path) -> None:
    """文件不存在时返回 0.0，不抛 ``FileNotFoundError``。"""
    assert paths.file_size_mb(tmp_path / "不存在") == 0.0


def test_file_size_mb_real(tmp_path) -> None:
    """真实文件按 1024 进制算 MiB。"""
    target = tmp_path / "a.bin"
    target.write_bytes(b"x" * (2 * 1024 * 1024))
    assert paths.file_size_mb(target) == pytest.approx(2.0)


# --------------------------------------------------------------------------
# PE 判据与排序
# --------------------------------------------------------------------------


def test_pe_predicate_asymmetric() -> None:
    """**下限严格、上限含** —— 这是有意的，不是笔误。

    用户说「市盈率为正数」而 0 不是正数（且 PE=0 通常表示算不出来）；
    说「小于 30」要含 30。两边用同一个符号听起来更一致，但必然有一边是错的。
    """
    assert S.pe_predicate(0.0, 30.0) == "PE > 0.0 AND PE <= 30.0"


@pytest.mark.parametrize(
    ("lo", "hi", "expect"),
    [
        (None, None, "TRUE"),
        (0.0, None, "PE > 0.0"),
        (None, 30.0, "PE <= 30.0"),
        (-1.0, 50.0, "PE > -1.0 AND PE <= 50.0"),
    ],
)
def test_pe_predicate_variants(lo, hi, expect) -> None:
    """四种组合的 SQL 片段。"""
    assert S.pe_predicate(lo, hi) == expect


def test_rank_expression_has_tiebreaker() -> None:
    """市值排名**必须**带确定性 tie-breaker。

    不加 ``code ASC`` 的话，市值并列时 DuckDB 不保证 ``ROW_NUMBER()`` 的
    分配顺序稳定 —— 实测同一函数、同样参数、连续两次调用会得到不同的
    股票集合（差 ``600385`` 一只）。后果是 IC 与回测结果**不可复现**，
    而因为差异只有 1~2 只，数字看起来仍然合理，极难发现。
    """
    expr = S.rank_expression()
    assert expr.endswith("code ASC")
    assert "NULLS LAST" in expr


def test_screen_sql_single_source() -> None:
    """``screen_codes`` 与 ``screen_snapshot`` 共用同一份排序与 PE 判据。

    两处各写一份会得到「明细表按 900 只标合格、实际选股只取到 894 只」
    这种分歧 —— 两个数字都合理，只是不同，极难发现。
    """
    sql = S.screen_sql(2000, 0.0, 30.0)
    assert S.rank_expression() in sql
    assert "PE > 0.0" in sql and "PE <= 30.0" in sql
    assert "rk <= 2000" in sql


def test_screen_sql_unlimited_top_n() -> None:
    """``top_n`` 为 None 时不加上限（用恒真条件而不是省略子句）。"""
    sql = S.screen_sql(None, 0.0, 30.0)
    assert "rk <=" not in sql


# --------------------------------------------------------------------------
# 粗筛（真实库）
# --------------------------------------------------------------------------

needs_db = pytest.mark.skipif(not paths.stocks_database_path.exists(), reason="真实库不存在")


@needs_db
def test_screen_codes_reproducible() -> None:
    """连续两次调用结果**完全一致**（确定性 tie-breaker 的意义）。"""
    a = S.screen_codes("2026-10-23")
    b = S.screen_codes("2026-10-23")
    assert a == b
    assert len(a) > 0


@needs_db
def test_screen_codes_sorted() -> None:
    """返回升序代码列表。"""
    got = S.screen_codes("2026-10-23")
    assert got == sorted(got)


@needs_db
def test_screen_codes_no_limit_superset() -> None:
    """不限 ``top_n`` 时是受限情形的超集。"""
    limited = set(S.screen_codes("2026-10-23", top_n=500))
    unlimited = set(S.screen_codes("2026-10-23", top_n=None))
    assert limited <= unlimited


@needs_db
def test_screen_codes_pe_filter() -> None:
    """放宽 PE 上限会纳入更多股票。"""
    strict = set(S.screen_codes("2026-10-23", pe_max=30.0))
    loose = set(S.screen_codes("2026-10-23", pe_max=None))
    assert strict <= loose


@needs_db
def test_screen_snapshot_conditions_consistent() -> None:
    """明细表里 ``selected`` 必须等于 ``pass_mv & pass_pe``，
    且 ``selected`` 的股票数与 ``screen_codes`` 一致。

    **这是两个函数的交叉验证** —— 它们共用 ``screen_sql`` 的口径，若哪天
    有人改了一处忘了另一处，这条测试会红。
    """
    snap = S.screen_snapshot("2026-10-23")
    assert (snap["selected"] == (snap["pass_mv"] & snap["pass_pe"])).all()
    codes = S.screen_codes("2026-10-23")
    assert set(snap.loc[snap["selected"], "code"]) == set(codes)


@needs_db
def test_screen_snapshot_rank_is_dense() -> None:
    """``rk`` 从 1 连续到当日股票数。"""
    snap = S.screen_snapshot("2026-10-23")
    assert snap["rk"].min() == 1
    assert snap["rk"].max() == len(snap)
    assert snap["rk"].is_unique


@needs_db
def test_screen_codes_bad_date_returns_empty() -> None:
    """无数据的日期返回空列表，不抛异常（让批量脚本能继续）。"""
    assert S.screen_codes("1990-01-01") == []


@needs_db
def test_resolve_screen_date_partial_returns_none() -> None:
    """**残缺交易日返回 ``None``，不悄悄换成更早的日子。**

    换掉会让「按 X 日选股」变成「按 X−3 日」，而调用方无从得知。
    """
    # 库尾的残缺日（文档记录：最后 7 天残缺）
    assert S.resolve_screen_date("2026-11-03") is None


@needs_db
def test_resolve_screen_date_returns_complete_day() -> None:
    """默认返回最近一个完整交易日。"""
    got = S.resolve_screen_date()
    assert got is not None
    assert S.screen_codes(got) != []


@needs_db
def test_screened_long_frame_daily_ranking() -> None:
    """逐日滚动排名 —— 每日入选数不超过 ``top_n``。

    **不能用「最后一天的市值前 N 名」回看历史**：实测今日前 2000 名里有
    911 只在 2015-06-30 还不存在，那是纯粹的前视偏差。
    """
    frame = S.screened_long_frame("2023-01-01", "2023-03-31", top_n=1000)
    assert not frame.empty
    per_day = frame.groupby("date").size()
    assert per_day.max() <= 1000


@needs_db
def test_screened_long_frame_extra_columns() -> None:
    """额外列会被带出来。"""
    frame = S.screened_long_frame("2023-01-01", "2023-01-31", top_n=100, extra_columns=["PB", "ROE_TTM"])
    assert "PB" in frame.columns
    assert "ROE_TTM" in frame.columns


@needs_db
def test_screened_long_frame_missing_columns_degrade() -> None:
    """缺列时**降级**（丢掉该列）而不是整张查询失败。

    「库缺财务列」与「因子全都没用」是两回事，但两者都表现为空表时无法区分。
    """
    frame = S.screened_long_frame("2023-01-01", "2023-01-31", top_n=100, extra_columns=["不存在的列", "PB"])
    assert not frame.empty
    assert "不存在的列" not in frame.columns
    assert "PB" in frame.columns


# --------------------------------------------------------------------------
# IC 摘要
# --------------------------------------------------------------------------


def _ic_table() -> pd.DataFrame:
    """一张两行的 IC 表。"""
    return pd.DataFrame(
        {
            "factor": ["f1", "f2"],
            "IC": [0.05, -0.10],
            "IC_IR": [0.5, -0.9],
            "IC>0占比": [0.6, 0.4],
            "n_periods": [100, 100],
            "方向": ["正向", "反向"],
            "有效性": ["有效", "强"],
            "稳定性": ["稳定", "优秀"],
        }
    )


def test_summarize_ic_sorted_by_abs() -> None:
    """按 ``|IC|`` 降序（−0.10 在 +0.05 之前）。"""
    text = SC.summarize_ic(_ic_table())
    lines = text.split("\n")
    assert lines[1].startswith("f2")
    assert lines[2].startswith("f1")


def test_summarize_ic_nan_as_dash() -> None:
    """``NaN`` 显示为 ``-``。"""
    table = _ic_table()
    table.loc[0, "IC"] = np.nan
    text = SC.summarize_ic(table)
    assert "-" in text


def test_summarize_ic_empty() -> None:
    """空表返回 ``(空表)`` 而不是崩。"""
    assert SC.summarize_ic(pd.DataFrame()) == "(空表)"
    assert SC.summarize_ic(None) == "(空表)"  # type: ignore[arg-type]


def test_summarize_ic_with_ci_footer() -> None:
    """带置信区间时**必须**点明「显著 ≠ 更强」。

    区间重叠不代表无差异 —— 这是统计学的经典陷阱，不说明会被误用。
    """
    table = _ic_table()
    table["CI_low"] = [0.01, -0.15]
    table["CI_high"] = [0.09, -0.05]
    table["CI_显著"] = [True, True]
    text = SC.summarize_ic(table, with_ci=True)
    assert "不代表比其他因子强" in text
    assert "区间重叠 ≠ 无差异" in text


def test_short_name_known() -> None:
    """已知因子名映射到统一编号。"""
    got = SC.short_name("ret20")
    assert got and got != "ret20"


def test_short_name_unknown_passthrough() -> None:
    """未知名字原样返回。"""
    assert SC.short_name("完全不存在") == "完全不存在"


# --------------------------------------------------------------------------
# 清理
# --------------------------------------------------------------------------


def test_clean_directory(tmp_path) -> None:
    """删掉匹配后缀的文件。"""
    (tmp_path / "a.xlsx").write_text("x")
    (tmp_path / "b.png").write_text("x")
    (tmp_path / "keep.py").write_text("x")
    n = SC.clean_directory(tmp_path)
    assert n == 2
    assert (tmp_path / "keep.py").exists()


def test_clean_directory_dry_run(tmp_path) -> None:
    """``dry_run`` 只报数不删。"""
    (tmp_path / "a.xlsx").write_text("x")
    n = SC.clean_directory(tmp_path, dry_run=True)
    assert n == 1
    assert (tmp_path / "a.xlsx").exists()


def test_clean_directory_not_recursive(tmp_path) -> None:
    """**不递归子目录** —— 子目录可能是别的任务的产物，递归删会误伤。"""
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "a.xlsx").write_text("x")
    (tmp_path / "b.xlsx").write_text("x")
    n = SC.clean_directory(tmp_path)
    assert n == 1
    assert (sub / "a.xlsx").exists()


def test_clean_directory_missing(tmp_path) -> None:
    """目录不存在时报错，而不是静默返回 0。"""
    with pytest.raises(NotADirectoryError):
        SC.clean_directory(tmp_path / "不存在")


def test_clean_directory_custom_suffix(tmp_path) -> None:
    """自定义后缀。"""
    (tmp_path / "a.log").write_text("x")
    (tmp_path / "b.xlsx").write_text("x")
    n = SC.clean_directory(tmp_path, suffixes=["*.log"])
    assert n == 1
    assert (tmp_path / "b.xlsx").exists()


# --------------------------------------------------------------------------
# 补缺 / 导出
# --------------------------------------------------------------------------


def test_supported_codes_filters_bj() -> None:
    """北交所（``8``/``4`` 开头）无行情来源，被剔除。"""
    got = SC.supported_codes(["600519", "000001", "300750", "688111", "830799", "430047"])
    assert got == ["600519", "000001", "300750", "688111"]


def test_supported_codes_preserves_order() -> None:
    """保持原顺序。"""
    got = SC.supported_codes(["300750", "600519", "000001"])
    assert got == ["300750", "600519", "000001"]


def test_backfill_batch_empty() -> None:
    """空列表直接返回，不发请求。"""
    got = SC.backfill_batch([])
    assert got["requested"] == 0
    assert got["failed"] == []


def test_export_library_writes_header(tmp_path) -> None:
    """导出的 markdown **必须**带「请勿手改」警告。

    JSON 才是权威，markdown 是渲染结果 —— 手改会在下次重生成时被覆盖。
    """
    out = tmp_path / "lib.md"
    path = SC.export_library(out)
    assert path == out
    text = out.read_text(encoding="utf-8")
    assert "自动生成，请勿手改" in text
    assert "排序规则" in text


def test_library_header_mentions_scoring() -> None:
    """表头说明打分公式（否则没人知道排序依据）。"""
    assert "0.45*夏普" in SC.LIBRARY_HEADER
    assert "不用纯夏普排序" in SC.LIBRARY_HEADER


def test_constants() -> None:
    """常量之间的关系。"""
    assert set(SC.SUPPORTED_PREFIXES) == {"00", "30", "60", "68"}
    assert SC.DEFAULT_BATCH > 0
    assert 0 < SC.DEFAULT_CORR_THRESHOLD < 1
    assert SC.DEFAULT_FREQ > 0


@needs_db
def test_gap_codes_sorted() -> None:
    """缺口代码升序且都是 6 位。"""
    got = SC.gap_codes()
    assert got == sorted(got)
    assert all(len(c) == 6 and c.isdigit() for c in got[:20])
