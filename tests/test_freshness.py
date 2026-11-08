"""数据新鲜度测试。"""

from __future__ import annotations

import dataclasses

import pandas as pd
import pytest

from quant1.data import database as db
from quant1.data import freshness as fresh
from quant1.data import schema


def _seed_market(con, n_days=30, n_codes=20, start="2024-01-01", table=schema.TABLE_STOCKS):
    rows = []
    for i in range(n_days):
        date = pd.Timestamp(start) + pd.Timedelta(days=i)
        for j in range(n_codes):
            rows.append((date, f"{j:06d}", 10.0 + j * 0.01))
    frame = pd.DataFrame(rows, columns=["date", "code", "close"])
    db.upsert(con, table, frame)


class TestMarketFreshness:
    def test_fresh_when_recent(self):
        """today 传与数据同一天 -> 新鲜。"""
        con = db.connect_memory()
        schema.init_schema(con)
        _seed_market(con, n_days=10, start="2024-01-01")
        result = fresh.load_market_freshness(con, today="2024-01-10")
        assert result.is_fresh is True
        assert result.lag_days == 0
        assert result.latest == "2024-01-10"

    def test_stale_when_old(self):
        con = db.connect_memory()
        schema.init_schema(con)
        _seed_market(con, n_days=10, start="2024-01-01")
        result = fresh.load_market_freshness(con, today="2024-06-01")
        assert result.is_fresh is False
        assert result.lag_days > 100

    def test_uses_complete_date_not_max(self):
        """**核心不变量**：必须用完整交易日，不能用 ``MAX(date)``。

        增量入库是逐只写的，写完最后一只前库里已有「当天」的行。
        实测库里最后 7 天都是残缺的（最少 325 行 vs 中位数 2118 行）。
        用 ``MAX(date)`` 会显示「数据很新」，实际根本没法用。
        """
        con = db.connect_memory()
        schema.init_schema(con)
        _seed_market(con, n_days=30, n_codes=100, start="2024-01-01")
        # 加一个残缺日：只写了 1 只
        db.upsert(
            con,
            schema.TABLE_STOCKS,
            pd.DataFrame({"date": pd.to_datetime(["2024-02-15"]), "code": ["000001"], "close": [10.0]}),
        )
        assert db.scalar(con, "SELECT MAX(date) FROM stocks_data") == pd.Timestamp("2024-02-15").date()
        result = fresh.load_market_freshness(con, today="2024-02-15")
        assert result.latest == "2024-01-30", "应回退到最后一个完整交易日"
        assert result.lag_days == 16

    def test_missing_table(self):
        con = db.connect_memory()
        result = fresh.load_market_freshness(con, table="no_such_table")
        assert result.latest is None
        assert result.is_fresh is False
        assert result.n_rows == 0

    def test_empty_table(self):
        con = db.connect_memory()
        schema.init_schema(con)
        result = fresh.load_market_freshness(con)
        assert result.latest is None
        assert result.n_rows == 0

    def test_counts(self):
        con = db.connect_memory()
        schema.init_schema(con)
        _seed_market(con, n_days=10, n_codes=20)
        result = fresh.load_market_freshness(con)
        assert result.n_codes == 20
        assert result.n_rows == 200


class TestFinanceFreshness:
    def _seed(self, con, rows):
        frame = pd.DataFrame(rows, columns=["report_date", "publish_date", "report_code", "净利润"])
        frame["report_date"] = pd.to_datetime(frame["report_date"])
        frame["publish_date"] = pd.to_datetime(frame["publish_date"])
        db.upsert(con, schema.TABLE_FINANCE, frame)

    def test_fresh(self):
        con = db.connect_memory()
        schema.init_schema(con)
        self._seed(con, [("2024-09-30", "2024-10-31", "000001", 100.0)])
        result = fresh.load_finance_freshness(con, today="2024-11-15")
        assert result.latest_report == "2024-09-30"
        assert result.latest_publish == "2024-10-31"
        assert result.lag_days == 46
        assert result.is_fresh is True, "财报按季公布，120 天内算新鲜"

    def test_stale(self):
        con = db.connect_memory()
        schema.init_schema(con)
        self._seed(con, [("2023-09-30", "2023-10-31", "000001", 100.0)])
        result = fresh.load_finance_freshness(con, today="2024-11-15")
        assert result.is_fresh is False

    def test_missing_table(self):
        con = db.connect_memory()
        result = fresh.load_finance_freshness(con)
        assert result.latest_report is None

    def test_empty_table(self):
        con = db.connect_memory()
        schema.init_schema(con)
        result = fresh.load_finance_freshness(con)
        assert result.latest_report is None


class TestStaleStocks:
    def test_finds_stale(self):
        con = db.connect_memory()
        schema.init_schema(con)
        rows = []
        # 000000 只有 2024-01-01 的数据
        rows.append((pd.Timestamp("2024-01-01"), "000000", 10.0))
        # 其余 19 只延续到 2024-01-30
        for i in range(30):
            rows.append((pd.Timestamp("2024-01-01") + pd.Timedelta(days=i), "000001", 10.0))
        db.upsert(
            con,
            schema.TABLE_STOCKS,
            pd.DataFrame(rows, columns=["date", "code", "close"]),
        )
        stale = fresh.load_stale_stocks(con, max_lag_days=20)
        assert len(stale) == 1
        assert stale[0].code == "000000"
        assert stale[0].lag_days == 29

    def test_none_stale(self):
        con = db.connect_memory()
        schema.init_schema(con)
        _seed_market(con, n_days=30, n_codes=5)
        assert fresh.load_stale_stocks(con, max_lag_days=30) == []

    def test_limit(self):
        con = db.connect_memory()
        schema.init_schema(con)
        rows = []
        for j in range(20):
            rows.append((pd.Timestamp("2024-01-01"), f"{j:06d}", 10.0))
        for i in range(10):
            rows.append((pd.Timestamp("2024-02-01") + pd.Timedelta(days=i), "999999", 10.0))
        db.upsert(con, schema.TABLE_STOCKS, pd.DataFrame(rows, columns=["date", "code", "close"]))
        assert len(fresh.load_stale_stocks(con, limit=5)) == 5

    def test_missing_table(self):
        con = db.connect_memory()
        assert fresh.load_stale_stocks(con, table="no_such_table") == []


class TestSnapshot:
    def test_text_report(self):
        con = db.connect_memory()
        schema.init_schema(con)
        _seed_market(con, n_days=10, n_codes=5, start="2024-01-01")
        snap = fresh.load_freshness(con, today="2024-01-10")
        assert "A 股行情" in snap.text
        assert "ETF 行情" in snap.text
        assert "财务" in snap.text
        assert "[OK  ]" in snap.text

    def test_is_all_fresh(self):
        con = db.connect_memory()
        schema.init_schema(con)
        _seed_market(con, n_days=10, n_codes=5, start="2024-01-01")
        snap = fresh.load_freshness(con, today="2024-01-10")
        # 财务表空 -> 不新鲜
        assert snap.is_all_fresh is False
        assert snap.market.is_fresh is True

    def test_to_dict_json_serializable(self):
        import json

        con = db.connect_memory()
        schema.init_schema(con)
        _seed_market(con, n_days=10, n_codes=5, start="2024-01-01")
        snap = fresh.load_freshness(con, today="2024-01-10")
        payload = snap.to_dict()
        json.dumps(payload)  # 不抛即通过
        assert payload["market"]["n_codes"] == 5

    def test_to_frame(self):
        con = db.connect_memory()
        schema.init_schema(con)
        _seed_market(con, n_days=10, n_codes=5, start="2024-01-01")
        frame = fresh.load_freshness(con, today="2024-01-10").to_frame()
        assert list(frame["part"]) == ["market", "etf"]

    def test_etf_uses_own_table(self):
        con = db.connect_memory()
        schema.init_schema(con)
        _seed_market(con, n_days=10, n_codes=5, start="2024-01-01")
        _seed_market(con, n_days=5, n_codes=3, start="2024-01-20", table=schema.TABLE_ETF)
        snap = fresh.load_freshness(con, today="2024-01-24")
        assert snap.market.latest == "2024-01-10"
        assert snap.etf.latest == "2024-01-24"
        assert snap.etf.table == schema.TABLE_ETF


class TestStaleStockDataclass:
    def test_immutable(self):
        item = fresh.StaleStock(code="000001", last_date="2024-01-01", lag_days=10)
        with pytest.raises(dataclasses.FrozenInstanceError):
            item.code = "x"

    def test_to_dict(self):
        item = fresh.StaleStock(code="000001", last_date="2024-01-01", lag_days=10)
        assert item.to_dict() == {"code": "000001", "last_date": "2024-01-01", "lag_days": 10}
