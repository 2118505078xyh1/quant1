"""宽表构建测试：TTM、PIT 对齐、增量判定。"""

from __future__ import annotations

import pandas as pd
import pytest

from quant1.data import big_table as bt
from quant1.data import database as db
from quant1.data import schema


def _seed_quotes(con, code="000001", n=100, start="2021-01-01", step_days=7, price=10.0):
    rows = [(pd.Timestamp(start) + pd.Timedelta(days=i * step_days), code, price + i * 0.01) for i in range(n)]
    db.upsert(con, schema.TABLE_STOCKS, pd.DataFrame(rows, columns=["date", "code", "close"]))


def _seed_finance(con, code="000001", years=range(2021, 2025), np_base=100.0):
    rows = []
    for year in years:
        for month, day in ((3, 31), (6, 30), (9, 30), (12, 31)):
            report = pd.Timestamp(f"{year}-{month:02d}-{day}")
            rows.append((report, report + pd.Timedelta(days=90), code, np_base + year))
    db.upsert(
        con,
        schema.TABLE_FINANCE,
        pd.DataFrame(rows, columns=["report_date", "publish_date", "report_code", "净利润"]),
    )


# ===========================================================================
# TTM
# ===========================================================================


class TestTTM:
    """TTM 必须与旧项目逐元素一致 —— 改了会让所有历史回测数字变化。"""

    def _frame(self):
        return pd.DataFrame(
            {
                "report_code": ["000001"] * 8,
                "report_date": pd.to_datetime(
                    [
                        "2023-03-31",
                        "2023-06-30",
                        "2023-09-30",
                        "2023-12-31",
                        "2024-03-31",
                        "2024-06-30",
                        "2024-09-30",
                        "2024-12-31",
                    ]
                ),
                "NP": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            }
        )

    def test_first_four_quarters_are_nan(self):
        """不足 4 个季度时无法算 TTM。"""
        out = bt.calc_ttm(self._frame(), ["NP"])
        assert out["NP_TTM"].iloc[:4].isna().all()

    def test_matches_legacy_values(self):
        """**回归**：数值必须与旧项目 ``_calc_ttm`` 一致（实测全是 8.0）。

        Note:
            这个结果**不是标准 TTM**（标准应为 5+10-1=14），但旧项目就是
            这么算的。迁移时不改 —— 改了会让所有历史回测数字变化。
            详见 :func:`quant1.data.big_table.calc_ttm` 的 Note。
        """
        out = bt.calc_ttm(self._frame(), ["NP"])
        assert out["NP_TTM"].iloc[4:].tolist() == [8.0, 8.0, 8.0, 8.0]

    def test_handles_multiple_codes_independently(self):
        frame = self._frame()
        other = frame.copy()
        other["report_code"] = "600519"
        other["NP"] *= 10
        out = bt.calc_ttm(pd.concat([frame, other], ignore_index=True), ["NP"])
        a = out[out["report_code"] == "000001"]["NP_TTM"].iloc[4:].tolist()
        b = out[out["report_code"] == "600519"]["NP_TTM"].iloc[4:].tolist()
        assert a == [8.0, 8.0, 8.0, 8.0]
        assert b == [80.0, 80.0, 80.0, 80.0]

    def test_missing_quarters_do_not_break(self):
        """缺一个季度时不能抛，只是那一期 TTM 为 NaN。"""
        frame = self._frame().drop(index=1).reset_index(drop=True)
        out = bt.calc_ttm(frame, ["NP"])
        assert len(out) == 7
        assert "NP_TTM" in out.columns

    def test_missing_column_ignored(self):
        """表里没有的列不报错，直接跳过。"""
        out = bt.calc_ttm(self._frame(), ["NP", "不存在的列"])
        assert "NP_TTM" in out.columns
        assert "不存在的列_TTM" not in out.columns

    def test_empty_frame(self):
        empty = pd.DataFrame({"report_code": [], "report_date": [], "NP": []})
        out = bt.calc_ttm(empty, ["NP"])
        assert out.empty

    def test_sorted_output(self):
        frame = self._frame().sample(frac=1.0, random_state=0)
        out = bt.calc_ttm(frame, ["NP"])
        assert out["report_date"].is_monotonic_increasing


# ===========================================================================
# PIT 对齐
# ===========================================================================


class TestPITAlignment:
    """财务必须按公布日对齐 —— 用 report_date 是典型未来函数。"""

    def test_no_finance_before_publish(self):
        """**核心不变量**：财报公布前的行情行不能有财务数据。"""
        con = db.connect_memory()
        schema.init_schema(con)
        db.upsert(
            con,
            schema.TABLE_STOCKS,
            pd.DataFrame(
                {
                    "date": pd.to_datetime(["2024-01-02", "2024-04-02"]),
                    "code": ["000001", "000001"],
                    "close": [10.0, 11.0],
                }
            ),
        )
        db.upsert(
            con,
            schema.TABLE_FINANCE,
            pd.DataFrame(
                {
                    "report_date": pd.to_datetime(["2023-12-31"]),
                    "publish_date": pd.to_datetime(["2024-03-15"]),  # 3-15 才公布
                    "report_code": ["000001"],
                    "净利润": [100.0],
                    "每股净资产": [5.0],
                }
            ),
        )
        merged = bt.merge_one("000001", con)
        assert pd.isna(merged.iloc[0]["NP"]), "2024-01-02 时财报还没公布"
        assert pd.isna(merged.iloc[0]["publish_date"])
        assert merged.iloc[1]["NP"] == pytest.approx(100.0), "2024-04-02 已公布"
        assert merged.iloc[1]["publish_date"] == pd.Timestamp("2024-03-15")

    def test_takes_latest_published(self):
        con = db.connect_memory()
        schema.init_schema(con)
        db.upsert(
            con,
            schema.TABLE_STOCKS,
            pd.DataFrame({"date": pd.to_datetime(["2024-09-01"]), "code": ["000001"], "close": [10.0]}),
        )
        db.upsert(
            con,
            schema.TABLE_FINANCE,
            pd.DataFrame(
                {
                    "report_date": pd.to_datetime(["2023-12-31", "2024-06-30"]),
                    "publish_date": pd.to_datetime(["2024-03-15", "2024-08-20"]),
                    "report_code": ["000001", "000001"],
                    "净利润": [100.0, 60.0],
                }
            ),
        )
        merged = bt.merge_one("000001", con)
        assert merged.iloc[0]["NP"] == pytest.approx(60.0), "应取 8-20 公布的那期"

    def test_no_finance_at_all(self):
        """无财务数据的股票要返回行情 + 全 NaN 财务列，而不是 None。"""
        con = db.connect_memory()
        schema.init_schema(con)
        _seed_quotes(con, n=5)
        merged = bt.merge_one("000001", con)
        assert merged is not None
        assert len(merged) == 5
        for col in ("NP", "PE", "PB", "ROE"):
            assert col in merged.columns
            assert merged[col].isna().all()

    def test_missing_quotes_returns_none(self):
        con = db.connect_memory()
        schema.init_schema(con)
        assert bt.merge_one("999999", con) is None

    def test_pe_pb_use_unadjusted_close(self):
        """PE/PB 用未复权价 —— 复权价算出的 PE 与市场看到的不一致。"""
        con = db.connect_memory()
        schema.init_schema(con)
        db.upsert(
            con,
            schema.TABLE_STOCKS,
            pd.DataFrame(
                {
                    "date": pd.to_datetime(["2024-09-02"]),
                    "code": ["000001"],
                    "close": [10.0],
                    "hfq_close": [30.0],  # 复权价是 3 倍
                }
            ),
        )
        db.upsert(
            con,
            schema.TABLE_FINANCE,
            pd.DataFrame(
                {
                    "report_date": pd.to_datetime(["2024-06-30"]),
                    "publish_date": pd.to_datetime(["2024-08-20"]),
                    "report_code": ["000001"],
                    "每股净资产": [5.0],
                }
            ),
        )
        merged = bt.merge_one("000001", con)
        assert merged.iloc[0]["PB"] == pytest.approx(10.0 / 5.0), "PB 应用 close 而非 hfq_close"


# ===========================================================================
# 增量判定
# ===========================================================================


class TestPendingCodes:
    """增量判定 —— 旧项目在这里有个会让优化完全失效的 bug。"""

    def test_all_pending_when_table_missing(self):
        con = db.connect_memory()
        schema.init_schema(con)
        _seed_quotes(con, n=10)
        assert bt.pending_codes(None, con) == ["000001"]

    def test_nothing_pending_right_after_build(self):
        """**回归（实测踩到）**：建完宽表后 pending 必须为空。

        Note:
            旧判据是比较「财务表全局 MAX(report_date)」与「宽表 MAX(report_date)」。
            只要财务表里有比该股票行情末日更晚的报告期（股票停牌/退市后仍
            有财报，或行情只到 2022 而财报到 2024），就**永远**判定有新财报，
            无限重建 —— 增量优化完全失效（1800 只每次全量重算 32s）。
        """
        con = db.connect_memory()
        schema.init_schema(con)
        _seed_quotes(con, n=100)  # 行情到 2022-11 左右
        _seed_finance(con, years=range(2021, 2025))  # 财报到 2024-12
        assert len(bt.pending_codes(None, con)) == 1
        bt.build_big_table(con, incremental=False)
        assert bt.pending_codes(None, con) == [], "建完宽表后不该再 pending"

    def test_pending_after_new_quote(self):
        con = db.connect_memory()
        schema.init_schema(con)
        _seed_quotes(con, n=50)
        _seed_finance(con)
        bt.build_big_table(con, incremental=False)
        # 追加一天更晚的行情（但仍在财报覆盖范围内）
        db.upsert(
            con,
            schema.TABLE_STOCKS,
            pd.DataFrame(
                {
                    "date": pd.to_datetime([db.scalar(con, "SELECT MAX(date) FROM stocks_data")]) + pd.Timedelta(days=7),
                    "code": ["000001"],
                    "close": [99.0],
                }
            ),
        )
        assert bt.pending_codes(None, con) == ["000001"]

    def test_pending_after_new_report(self):
        """新财报会改变**历史行**的 PE/PB/ROE_TTM，必须重建。"""
        con = db.connect_memory()
        schema.init_schema(con)
        _seed_quotes(con, n=100)
        _seed_finance(con, years=range(2021, 2023))
        bt.build_big_table(con, incremental=False)
        assert bt.pending_codes(None, con) == []
        # 加一期「报告期晚于当前已对齐的期、且在行情末日之前已公布」的新财报。
        #
        # 注意：不能随便插一期 —— 若插入的报告期早于已对齐的期，
        # MAX(report_date) 不变，pending 当然还是空（我第一次就写错了）。
        # 必须让「末日之前最近一期已公布报告期」真的变大。
        last_quote = pd.Timestamp(db.scalar(con, "SELECT MAX(date) FROM stocks_data"))
        aligned = db.scalar(con, "SELECT MAX(report_date) FROM stocks_data_all")
        new_report = pd.Timestamp(aligned) + pd.Timedelta(days=90)
        assert new_report < last_quote, "构造前提：新报告期必须早于行情末日"
        db.upsert(
            con,
            schema.TABLE_FINANCE,
            pd.DataFrame(
                {
                    "report_date": [new_report],
                    "publish_date": [new_report + pd.Timedelta(days=30)],
                    "report_code": ["000001"],
                    "净利润": [999.0],
                }
            ),
        )
        assert bt.pending_codes(None, con) == ["000001"]

    def test_future_report_does_not_trigger(self):
        """行情末日**之后**才公布的财报不该触发重建（用不到它）。"""
        con = db.connect_memory()
        schema.init_schema(con)
        _seed_quotes(con, n=50)  # 行情到 2021-12 左右
        _seed_finance(con, years=range(2021, 2022))
        bt.build_big_table(con, incremental=False)
        last_quote = pd.Timestamp(db.scalar(con, "SELECT MAX(date) FROM stocks_data"))
        db.upsert(
            con,
            schema.TABLE_FINANCE,
            pd.DataFrame(
                {
                    "report_date": [last_quote + pd.Timedelta(days=100)],
                    "publish_date": [last_quote + pd.Timedelta(days=200)],
                    "report_code": ["000001"],
                    "净利润": [999.0],
                }
            ),
        )
        assert bt.pending_codes(None, con) == [], "公布日晚于行情末日，用不到"

    def test_subset_filter(self):
        con = db.connect_memory()
        schema.init_schema(con)
        _seed_quotes(con, code="000001", n=10)
        _seed_quotes(con, code="600519", n=10)
        assert sorted(bt.pending_codes(["000001"], con)) == ["000001"]
        assert bt.pending_codes([], con) == []


# ===========================================================================
# 端到端
# ===========================================================================


class TestBuildBigTable:
    def test_build_and_idempotent(self):
        con = db.connect_memory()
        schema.init_schema(con)
        _seed_quotes(con, n=50)
        _seed_finance(con)
        first = bt.build_big_table(con, incremental=False)
        assert first["codes"] == 1
        n_rows = db.row_count(con, schema.TABLE_STOCKS_ALL)
        second = bt.build_big_table(con, incremental=False)
        assert db.row_count(con, schema.TABLE_STOCKS_ALL) == n_rows, "重复构建不该增加行数"
        assert second["rows"] == first["rows"]

    def test_incremental_skips_unchanged(self):
        con = db.connect_memory()
        schema.init_schema(con)
        _seed_quotes(con, n=30)
        _seed_finance(con)
        bt.build_big_table(con, incremental=False)
        result = bt.build_big_table(con, incremental=True)
        assert result["codes"] == 0
        assert result["skipped"] == 1

    def test_missing_codes_reported(self):
        con = db.connect_memory()
        schema.init_schema(con)
        _seed_quotes(con, n=10)
        result = bt.build_big_table(con, codes=["000001", "999999"], incremental=False)
        assert "999999" in result["missing"]
        assert result["codes"] == 1

    def test_has_all_schema_columns(self):
        con = db.connect_memory()
        schema.init_schema(con)
        _seed_quotes(con, n=10)
        _seed_finance(con)
        bt.build_big_table(con, incremental=False)
        cols = set(db.table_columns(con, schema.TABLE_STOCKS_ALL))
        assert {"PE", "PB", "PEG", "report_date", "publish_date", "NP", "ROE_TTM"} <= cols

    def test_empty_source(self):
        con = db.connect_memory()
        schema.init_schema(con)
        result = bt.build_big_table(con, incremental=False)
        assert result["codes"] == 0
        assert result["rows"] == 0
