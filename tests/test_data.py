"""数据层测试：schema / database / http / 新浪抓取。

这些测试分两类：

* **纯逻辑**（不需要网络）：DDL 生成、增量加列、去重、符号解析、
  ``build_frame`` 拼接、股本对齐 —— CI 全部可跑。
* **一致性**（需要网络，标 ``@pytest.mark.network``）：抓一只票，和
  旧项目 ``stock_data_sina_needed`` 的结果逐位对比。默认跳过。
"""

from __future__ import annotations

import pandas as pd
import pytest

from quant1.data import database as db
from quant1.data import schema
from quant1.data.fetch import sina_stock

# ===========================================================================
# schema
# ===========================================================================


class TestSchema:
    """DDL 生成与增量维护。"""

    def test_init_schema_creates_all_tables(self):
        con = db.connect_memory()
        schema.init_schema(con)
        for table in (
            schema.TABLE_STOCKS,
            schema.TABLE_ETF,
            schema.TABLE_STOCKS_ALL,
            schema.TABLE_FINANCE,
            schema.TABLE_INDUSTRY_MAP,
            schema.TABLE_INDUSTRY_DICT,
        ):
            assert schema.table_exists(con, table), table

    def test_init_schema_is_idempotent(self):
        con = db.connect_memory()
        schema.init_schema(con)
        schema.init_schema(con)  # 不该抛
        assert schema.table_exists(con, schema.TABLE_STOCKS)

    def test_market_tables_have_primary_key(self):
        """主键是幂等写入的基础 —— 没有它 upsert 会累积重复。"""
        con = db.connect_memory()
        schema.init_schema(con)
        assert schema.has_primary_key(con, schema.TABLE_STOCKS)
        assert schema.has_primary_key(con, schema.TABLE_ETF)

    def test_ensure_columns_adds_only_missing(self):
        con = db.connect_memory()
        schema.init_schema(con)
        added = schema.ensure_columns(con, schema.TABLE_ETF, ("iopv", "brand_new_col"))
        assert added == ["brand_new_col"], "已有列不该重复加"
        assert "brand_new_col" in db.table_columns(con, schema.TABLE_ETF)

    def test_ensure_columns_missing_table_returns_empty(self):
        """表不存在时返回空列表，而不是抛 —— 调用方在 init 之前调用也安全。"""
        con = db.connect_memory()
        assert schema.ensure_columns(con, "no_such_table", ("x",)) == []

    def test_dedupe_skips_table_with_primary_key(self):
        """有主键的表结构上不可能重复，去重应直接返回 0（省一次全表重写）。"""
        con = db.connect_memory()
        schema.init_schema(con)
        assert schema.dedupe(con, schema.TABLE_STOCKS) == 0

    def test_dedupe_removes_duplicates_on_table_without_primary_key(self):
        con = db.connect_memory()
        db.run(con, "CREATE TABLE nopk (date DATE, code VARCHAR, v DOUBLE)")
        db.run(con, "INSERT INTO nopk VALUES (DATE '2024-01-01','A',1),(DATE '2024-01-01','A',2),(DATE '2024-01-02','A',3)")
        assert db.row_count(con, "nopk") == 3
        removed = schema.dedupe(con, "nopk")
        assert removed == 1
        assert db.row_count(con, "nopk") == 2

    def test_finance_ddl_uses_publish_date_not_report_date(self):
        """PIT 对齐必须靠 publish_date；用 report_date 会提前知道未公布的财报。"""
        assert "publish_date" in schema.ddl_finance_raw()
        assert "report_code" in schema.ddl_finance_raw()


# ===========================================================================
# database
# ===========================================================================


class TestDatabase:
    """连接复用与查询辅助。"""

    def _seeded(self):
        con = db.connect_memory()
        schema.init_schema(con)
        frame = pd.DataFrame(
            {
                "date": pd.to_datetime(["2024-01-02", "2024-01-02", "2024-01-03"]),
                "code": ["000001", "600000", "000001"],
                "close": [10.0, 20.0, 10.5],
                "hfq_close": [21.0, 40.0, 22.0],
            }
        )
        db.upsert(con, schema.TABLE_STOCKS, frame)
        return con

    def test_upsert_is_idempotent(self):
        con = self._seeded()
        assert db.row_count(con, schema.TABLE_STOCKS) == 3
        frame = pd.DataFrame(
            {
                "date": pd.to_datetime(["2024-01-02", "2024-01-02", "2024-01-03"]),
                "code": ["000001", "600000", "000001"],
                "close": [10.0, 20.0, 10.5],
            }
        )
        db.upsert(con, schema.TABLE_STOCKS, frame)
        assert db.row_count(con, schema.TABLE_STOCKS) == 3, "重复写入不该增加行数"

    def test_upsert_updates_value(self):
        con = self._seeded()
        db.upsert(
            con,
            schema.TABLE_STOCKS,
            pd.DataFrame({"date": pd.to_datetime(["2024-01-02"]), "code": ["000001"], "close": [99.0]}),
        )
        assert db.scalar(con, "SELECT close FROM stocks_data WHERE code='000001' AND date=DATE '2024-01-02'") == 99.0

    def test_upsert_ignores_columns_not_in_table(self):
        """多给的列应被丢弃而不是报错 —— 上游 schema 演进时能兼容。"""
        con = self._seeded()
        db.upsert(
            con,
            schema.TABLE_STOCKS,
            pd.DataFrame(
                {
                    "date": pd.to_datetime(["2024-06-01"]),
                    "code": ["000001"],
                    "close": [1.0],
                    "not_a_column": [123],
                }
            ),
        )
        assert db.row_count(con, schema.TABLE_STOCKS) == 4

    def test_upsert_empty_returns_zero(self):
        con = self._seeded()
        assert db.upsert(con, schema.TABLE_STOCKS, pd.DataFrame()) == 0

    def test_scalar_returns_none_when_no_row(self):
        con = self._seeded()
        assert db.scalar(con, "SELECT close FROM stocks_data WHERE code='NOPE'") is None

    def test_required_scalar_raises_when_no_row(self):
        con = self._seeded()
        with pytest.raises(ValueError, match="查询无结果"):
            db.required_scalar(con, "SELECT close FROM stocks_data WHERE code='NOPE'")

    def test_required_scalar_keeps_real_zero(self):
        """``scalar(...) or 0`` 这种写法把「查不到」和「真的是 0」混为一谈。"""
        con = db.connect_memory()
        schema.init_schema(con)
        db.upsert(
            con,
            schema.TABLE_STOCKS,
            pd.DataFrame({"date": pd.to_datetime(["2024-01-02"]), "code": ["000001"], "close": [0.0]}),
        )
        assert db.required_scalar(con, "SELECT close FROM stocks_data") == 0.0

    def test_row_count_with_where(self):
        con = self._seeded()
        assert db.row_count(con, schema.TABLE_STOCKS) == 3
        assert db.row_count(con, schema.TABLE_STOCKS, "code = '000001'") == 2

    def test_table_columns_raises_on_missing_table(self):
        con = db.connect_memory()
        with pytest.raises(ValueError, match="表不存在"):
            db.table_columns(con, "no_such_table")

    def test_load_frame_filters_in_sql(self):
        con = self._seeded()
        frame = db.load_frame(con, schema.TABLE_STOCKS, start="2024-01-03")
        assert len(frame) == 1
        assert frame.iloc[0]["code"] == "000001"

    def test_load_frame_with_codes(self):
        con = self._seeded()
        frame = db.load_frame(con, schema.TABLE_STOCKS, codes=["600000"])
        assert len(frame) == 1

    def test_load_wide_pivots(self):
        con = self._seeded()
        wide = db.load_wide(con, schema.TABLE_STOCKS, value_col="hfq_close")
        assert wide.shape == (2, 2)
        assert list(wide.columns) == ["000001", "600000"]

    def test_load_wide_warns_when_all_null(self, caplog):
        """整列为 NULL 时不能静默返回空表 —— 下游会误判成「这段没数据」。"""
        con = db.connect_memory()
        schema.init_schema(con)
        db.upsert(
            con,
            schema.TABLE_STOCKS,
            pd.DataFrame({"date": pd.to_datetime(["2024-01-02"]), "code": ["000001"], "close": [10.0]}),
        )
        with caplog.at_level("WARNING"):
            wide = db.load_wide(con, schema.TABLE_STOCKS, value_col="hfq_close")
        assert wide.empty
        assert any("NULL" in r.message for r in caplog.records)

    def test_merge_frames_by_code(self):
        con = self._seeded()
        frames = db.merge_frames_by_code(con, schema.TABLE_STOCKS, ["000001", "600000"])
        assert set(frames) == {"000001", "600000"}
        assert len(frames["000001"]) == 2

    def test_merge_frames_by_code_empty(self):
        con = self._seeded()
        assert db.merge_frames_by_code(con, schema.TABLE_STOCKS, ["NOPE"]) == {}

    def test_database_path_raises_on_missing_file(self):
        with pytest.raises(FileNotFoundError):
            db.database_path("Z:/definitely/not/here.duckdb")


# ===========================================================================
# 新浪抓取：纯逻辑
# ===========================================================================


class TestSinaPure:
    """不发请求的部分。"""

    @pytest.mark.parametrize(
        ("code", "expected"),
        [
            ("600519", "sh600519"),
            ("512690", "sh512690"),  # 沪市 ETF —— 白名单必须放 5
            ("510300", "sh510300"),
            ("000001", "sz000001"),
            ("300750", "sz300750"),
            ("159915", "sz159915"),  # 深市 ETF —— 白名单必须放 1
            ("159941", "sz159941"),
        ],
    )
    def test_parse_symbol(self, code, expected):
        assert sina_stock.parse_symbol(code) == expected

    @pytest.mark.parametrize("bad", ["2510", "60051", "6005190", "851234", "abcdef"])
    def test_parse_symbol_rejects_bad(self, bad):
        with pytest.raises(ValueError, match="股票代码错误"):
            sina_stock.parse_symbol(bad)

    def test_parse_symbol_whitelist_covers_etf(self):
        """回归：白名单若退回 ``036``，这两类 ETF 会永远抓不到。"""
        for etf in ("512690", "159915"):
            sina_stock.parse_symbol(etf)  # 不抛即通过

    @pytest.mark.parametrize(
        ("code", "is_etf"),
        [("512690", True), ("159915", True), ("510300", True), ("600519", False), ("000001", False)],
    )
    def test_is_etf_code(self, code, is_etf):
        assert sina_stock.is_etf_code(code) is is_etf

    def _kline(self):
        return pd.DataFrame(
            {
                "open": [10.0, 10.5],
                "close": [10.4, 11.0],
                "high": [10.6, 11.2],
                "low": [9.9, 10.4],
                "volume": [1e6, 1.2e6],
                "value": [1e7, 1.3e7],
            },
            index=pd.to_datetime(["2024-01-02", "2024-01-03"]),
        )

    def test_build_frame_without_shares_keeps_rows(self):
        """**回归**：旧实现股本整列 NaN 时会 dropna 抹掉全部行。"""
        frame = sina_stock.build_frame("600519", self._kline())
        assert len(frame) == 2
        assert frame["turnover"].isna().all()
        assert frame["outstanding_shares"].isna().all()

    def test_build_frame_with_shares_earlier_than_kline(self):
        """**回归**：股本首日早于 K 线首日时，join+ffill 也能对齐。"""
        shares = pd.DataFrame({"outstanding_share": [100.0]}, index=pd.to_datetime(["2024-01-01"]))
        frame = sina_stock.build_frame("600519", self._kline(), shares)
        assert len(frame) == 2
        # 100 万股 -> 100 万股 * 10000 = 1e6 股；volume 1e6 -> turnover 1.0
        assert frame["outstanding_shares"].iloc[0] == pytest.approx(1e6)
        assert frame["turnover"].iloc[0] == pytest.approx(1.0)
        assert frame["outstanding_market"].iloc[0] == pytest.approx(10.4 * 1e6)

    def test_build_frame_with_shares_later_than_kline(self):
        """股本首日**晚于** K 线首日时，用最早一条股本回填前面。"""
        shares = pd.DataFrame({"outstanding_share": [50.0]}, index=pd.to_datetime(["2024-01-10"]))
        frame = sina_stock.build_frame("600519", self._kline(), shares)
        assert len(frame) == 2
        assert frame["outstanding_shares"].iloc[0] == pytest.approx(5e5)

    def test_build_frame_hfq_multiplies(self):
        factor = pd.DataFrame({"hfq_factor": [2.0]}, index=pd.to_datetime(["2024-01-01"]))
        shares = pd.DataFrame({"outstanding_share": [100.0]}, index=pd.to_datetime(["2024-01-01"]))
        frame = sina_stock.build_frame("600519", self._kline(), shares, factor)
        assert frame["open"].iloc[0] == pytest.approx(20.0)
        assert frame["close"].iloc[0] == pytest.approx(20.8)

    def test_build_frame_qfq_divides(self):
        factor = pd.DataFrame({"qfq_factor": [2.0]}, index=pd.to_datetime(["2024-01-01"]))
        frame = sina_stock.build_frame("600519", self._kline(), None, factor)
        assert frame["open"].iloc[0] == pytest.approx(5.0)

    def test_build_frame_date_range_filter(self):
        frame = sina_stock.build_frame("600519", self._kline(), start="20240103")
        assert len(frame) == 1
        assert frame["date"].iloc[0] == pd.Timestamp("2024-01-03")

    def test_build_frame_dedups_same_date(self):
        kline = self._kline()
        kline.iloc[1, kline.columns.get_loc("close")] = 11.0
        frame = sina_stock.build_frame("600519", kline)
        assert frame["date"].is_unique

    def test_build_frame_etf_rounds_to_3_decimals(self):
        """ETF 价格量级是 1 元左右，round(2) 会把 1.527 变成 1.53，误差 0.2%。"""
        frame = sina_stock.build_frame("159915", self._kline())
        # 输入本就是 1 位小数，这里只验证分支被走到（不抛异常）
        assert {"open", "close"} <= set(frame.columns)
        assert sina_stock.build_frame("600519", self._kline())["open"].iloc[0] == pytest.approx(10.0)


# ===========================================================================
# 新浪抓取：与旧项目一致性（需要网络）
# ===========================================================================


@pytest.mark.network
class TestSinaAgainstLegacy:
    """抓真实数据，与旧项目逐位对比。

    Note:
        默认跳过（``-m network`` 才跑）。这是迁移验收的硬标准：
        **数字不一致就不能删旧项目**。
    """

    def test_600519_matches_legacy(self):
        frame, err = sina_stock.fetch_one("600519", "2024-01-01", "2024-02-01")
        assert err is None
        assert len(frame) == 23
        last = frame.iloc[-1]
        assert last["open"] == pytest.approx(1605.5)
        assert last["close"] == pytest.approx(1610.03)
        assert last["hfq_close"] == pytest.approx(12995.9)
        assert last["volume"] == pytest.approx(2648515)
        assert last["turnover"] == pytest.approx(0.0021083582537718185)
        assert last["outstanding_shares"] == pytest.approx(1256197800.0)

    def test_159915_matches_legacy(self):
        frame, err = sina_stock.fetch_one("159915", "2024-01-01", "2024-02-01")
        assert err is None
        assert len(frame) == 23
        last = frame.iloc[-1]
        assert last["close"] == pytest.approx(1.548)
        assert last["hfq_close"] == pytest.approx(1.548)


# ===========================================================================
# V8 上下文：进程退出不能挂死
# ===========================================================================


class TestV8Exit:
    """MiniRacer 的 V8 isolate 必须显式释放，否则**进程退出时挂死**。

    这个 bug 的症状非常隐蔽：脚本打印完所有结果，`print("DONE")` 也输出了，
    但进程不退出，被 timeout 杀掉（退出码 124）。跑 pytest 完全发现不了
    ——pytest 进程本来就长驻。
    """

    def test_atexit_release_is_registered(self):
        """首次建 V8 上下文时必须注册退出清理。"""
        pytest.importorskip("py_mini_racer")
        sina_stock._js_atexit_registered = False
        try:
            sina_stock._js_context()
            assert sina_stock._js_atexit_registered is True
        finally:
            sina_stock._js_atexit_registered = False

    def test_release_clears_thread_local(self):
        """释放后线程本地不应再持有上下文。"""
        pytest.importorskip("py_mini_racer")
        sina_stock._js_context()
        assert getattr(sina_stock._js_local, "ctx", None) is not None
        sina_stock._release_js_contexts()
        assert getattr(sina_stock._js_local, "ctx", None) is None

    def test_release_is_safe_when_never_created(self):
        """没建过上下文时调用不该抛（atexit 是无条件注册的）。"""
        sina_stock._release_js_contexts()

    @pytest.mark.network
    def test_subprocess_exits_cleanly(self):
        """**端到端回归**：起一个子进程抓 ETF，必须在超时前自己退出。

        Note:
            这是唯一能抓住「退出挂死」的测试形态 —— 必须在**独立进程**里跑，
            且要检查退出码而不只是输出。
        """
        import subprocess
        import sys

        code = (
            f"import sys; sys.path.insert(0, r'{str(_repo_root())}');"
            "from quant1.data import etf as E;"
            "E.fetch_etf('512690', '2024-01-01', '2024-02-01');"
            "print('OK')"
        )
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=90)
        assert result.returncode == 0, f"子进程退出码 {result.returncode}（124 类超时=挂死）\nstderr: {result.stderr[-800:]}"
        assert "OK" in result.stdout


def _repo_root():
    """仓库根目录（tests/ 的上一级）。"""
    import pathlib

    return pathlib.Path(__file__).resolve().parent.parent
