"""历史数据裁剪测试。"""

from __future__ import annotations

import pandas as pd
import pytest

from quant1.data import compact, schema
from quant1.data import database as db


def _seed(con, rows):
    db.upsert(con, schema.TABLE_STOCKS, pd.DataFrame(rows, columns=["date", "code", "close", "outstanding_market"]))


class TestQualifyingCodes:
    def test_no_threshold_keeps_all(self):
        con = db.connect_memory()
        schema.init_schema(con)
        _seed(con, [(pd.Timestamp("2024-01-01"), "000001", 10.0, 1e9)])
        result = compact.qualifying_codes(con, min_market_cap=None)
        assert result["codes"] is None
        assert result["kept"] == 1

    def test_filters_by_max_market_cap(self):
        """判据是「历史上任意一天达标即保留」，不是「最后一天达标」。"""
        con = db.connect_memory()
        schema.init_schema(con)
        rows = [
            # 曾经是大盘股（2015 年 60 亿），现在跌到 10 亿 -> 应保留
            (pd.Timestamp("2015-01-01"), "000001", 10.0, 6e9),
            (pd.Timestamp("2024-01-01"), "000001", 2.0, 1e9),
            # 一直小盘 -> 剔除
            (pd.Timestamp("2024-01-01"), "000002", 5.0, 1e9),
        ]
        _seed(con, rows)
        result = compact.qualifying_codes(con, min_market_cap=5e9)
        assert result["codes"] == ["000001"]
        assert result["kept"] == 1
        assert result["dropped"] == 1

    def test_keep_no_cap_by_default(self):
        """**核心不变量**：无股本数据的股票默认保留。

        实测全库 2392 只里有 266 只（占 9.5%）的 outstanding_market 整只
        NULL —— 股价与成交量齐全，只是新浪股本接口不给数据。若把 NULL 当
        「不满足门槛」，它们会被静默删掉，且删的是「有行情无股本」而非真的小。
        """
        con = db.connect_memory()
        schema.init_schema(con)
        _seed(con, [(pd.Timestamp("2024-01-01"), "000003", 10.0, None)])
        result = compact.qualifying_codes(con, min_market_cap=5e9, keep_no_cap=True)
        assert result["codes"] == ["000003"]
        assert result["no_cap"] == 1
        assert result["dropped"] == 0

    def test_drop_no_cap_when_disabled(self):
        con = db.connect_memory()
        schema.init_schema(con)
        _seed(con, [(pd.Timestamp("2024-01-01"), "000003", 10.0, None)])
        result = compact.qualifying_codes(con, min_market_cap=5e9, keep_no_cap=False)
        assert result["codes"] == []
        assert result["no_cap"] == 1
        assert result["dropped"] == 1


class TestPlan:
    def _seeded(self):
        con = db.connect_memory()
        schema.init_schema(con)
        rows = []
        for code, cap in (("000001", 6e9), ("000002", 1e9), ("000003", None)):
            for i in range(10):
                rows.append((pd.Timestamp("2005-01-01") + pd.Timedelta(days=i * 365), code, 10.0, cap))
        _seed(con, rows)
        return con

    def test_plan_counts(self):
        con = self._seeded()
        result = compact.plan(con, since="2010-01-01", min_market_cap=5e9, keep_no_cap=True)
        assert result["tables"][schema.TABLE_STOCKS]["total"] == 30
        assert result["tables"][schema.TABLE_STOCKS]["keep"] == 8
        assert result["deleted"][schema.TABLE_STOCKS] == 22

    def test_plan_does_not_modify(self):
        con = self._seeded()
        compact.plan(con, since="2010-01-01")
        assert db.row_count(con, schema.TABLE_STOCKS) == 30

    def test_plan_without_cap_filter_only_date(self):
        con = self._seeded()
        result = compact.plan(con, since="2010-01-01", min_market_cap=None)
        # 3 只 × 4 天（2010 起）
        assert result["tables"][schema.TABLE_STOCKS]["keep"] == 12

    def test_missing_tables_reported(self):
        con = db.connect_memory()
        schema.init_schema(con)
        result = compact.plan(con)
        assert all(v["total"] == 0 for v in result["tables"].values())


class TestTruncate:
    def _seeded(self):
        con = db.connect_memory()
        schema.init_schema(con)
        rows = []
        for code, cap in (("000001", 6e9), ("000002", 1e9)):
            for i in range(10):
                rows.append((pd.Timestamp("2005-01-01") + pd.Timedelta(days=i * 365), code, 10.0, cap))
        _seed(con, rows)
        return con

    def test_dry_run_does_not_modify(self):
        con = self._seeded()
        result = compact.truncate(con, since="2010-01-01", dry_run=True, min_market_cap=5e9)
        assert db.row_count(con, schema.TABLE_STOCKS) == 20
        assert result["saved_mb"] == 0.0
        assert result["deleted"][schema.TABLE_STOCKS] == 16

    def test_truncate_removes_rows(self):
        con = self._seeded()
        result = compact.truncate(con, since="2010-01-01", min_market_cap=5e9)
        assert result["deleted"][schema.TABLE_STOCKS] == 16
        # 2010 起只剩 4 个日期点（2010/2011/2012/2013 各一天）× 1 只保留的股票
        assert db.row_count(con, schema.TABLE_STOCKS) == 4
        assert db.run(con, "SELECT DISTINCT code FROM stocks_data") == [("000001",)]

    def test_truncate_date_filter_only(self):
        con = self._seeded()
        compact.truncate(con, since="2010-01-01", min_market_cap=None)
        assert db.row_count(con, schema.TABLE_STOCKS) == 8  # 2 只 × 4 个日期点
        assert db.scalar(con, "SELECT MIN(date) FROM stocks_data") >= pd.Timestamp("2010-01-01").date()

    def test_truncate_is_idempotent(self):
        con = self._seeded()
        compact.truncate(con, since="2010-01-01", min_market_cap=5e9)
        n = db.row_count(con, schema.TABLE_STOCKS)
        result = compact.truncate(con, since="2010-01-01", min_market_cap=5e9)
        assert db.row_count(con, schema.TABLE_STOCKS) == n
        assert result["deleted"][schema.TABLE_STOCKS] == 0

    def test_preserves_schema(self):
        """重建不能丢列 —— CREATE TABLE AS SELECT 会带全列，但要确认。"""
        con = self._seeded()
        before = set(db.table_columns(con, schema.TABLE_STOCKS))
        compact.truncate(con, since="2010-01-01", min_market_cap=None)
        assert set(db.table_columns(con, schema.TABLE_STOCKS)) == before

    def test_keeps_no_cap_company(self):
        con = db.connect_memory()
        schema.init_schema(con)
        rows = [(pd.Timestamp("2020-01-01"), "000003", 10.0, None)]
        _seed(con, rows)
        compact.truncate(con, since="2010-01-01", min_market_cap=5e9, keep_no_cap=True)
        assert db.row_count(con, schema.TABLE_STOCKS) == 1


class TestInventory:
    def test_lists_tables(self):
        con = db.connect_memory()
        schema.init_schema(con)
        _seed(con, [(pd.Timestamp("2024-01-01"), "000001", 10.0, 1e9)])
        frame = compact.table_inventory(con)
        assert set(frame["table"]) >= {schema.TABLE_STOCKS, schema.TABLE_FINANCE}
        row = frame[frame["table"] == schema.TABLE_STOCKS].iloc[0]
        assert row["n_rows"] == 1
        assert row["n_codes"] == 1


class TestFileSize:
    def test_missing_file_is_zero(self):
        assert compact.file_size_mb("/nonexistent/path.duckdb") == 0.0

    def test_reads_real_file(self, tmp_path):
        target = tmp_path / "x.bin"
        target.write_bytes(b"0" * 1024 * 1024)
        assert compact.file_size_mb(str(target)) == pytest.approx(1.0)

    def test_counts_wal(self, tmp_path):
        target = tmp_path / "x.duckdb"
        target.write_bytes(b"0" * 1024 * 1024)
        (tmp_path / "x.duckdb.wal").write_bytes(b"0" * 1024 * 1024)
        assert compact.file_size_mb(str(target)) == pytest.approx(2.0)
