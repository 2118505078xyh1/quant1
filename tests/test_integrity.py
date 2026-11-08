"""数据完整性守卫测试。

每个检查项都覆盖「通过」与「不通过」两支 —— 只测通过等于没测。
"""

from __future__ import annotations

import pandas as pd
import pytest

from quant1.data import database as db
from quant1.data import integrity as integ
from quant1.data import schema


def _seed(con, rows):
    """把 ``(date, code, close)`` 三元组写进 stocks_data。"""
    frame = pd.DataFrame(rows, columns=["date", "code", "close"])
    frame["date"] = pd.to_datetime(frame["date"])
    db.upsert(con, schema.TABLE_STOCKS, frame)


def _clean_panel(n_days=30, n_codes=20, start="2024-01-01", price=10.0):
    """整块无缺口的干净面板。"""
    rows = []
    for i in range(n_days):
        date = pd.Timestamp(start) + pd.Timedelta(days=i)
        for j in range(n_codes):
            rows.append((date, f"{j:06d}", price + j * 0.01))
    return rows


class TestMarketTableSelection:
    """表选择必须看「有数据」而不是「表存在」。"""

    def test_prefers_table_with_data(self):
        con = db.connect_memory()
        schema.init_schema(con)  # 所有表都建出来，但都是空的
        _seed(con, _clean_panel(n_days=3, n_codes=2))
        assert integ._market_table(con) == schema.TABLE_STOCKS

    def test_prefers_wide_table_when_both_have_data(self):
        con = db.connect_memory()
        schema.init_schema(con)
        _seed(con, _clean_panel(n_days=3, n_codes=2))
        db.upsert(
            con,
            schema.TABLE_STOCKS_ALL,
            pd.DataFrame({"date": pd.to_datetime(["2024-01-01"]), "code": ["000001"], "close": [10.0]}),
        )
        assert integ._market_table(con) == schema.TABLE_STOCKS_ALL

    def test_raises_when_no_table(self):
        con = db.connect_memory()
        with pytest.raises(ValueError, match="行情表不存在"):
            integ._market_table(con)


class TestSurvivorship:
    """幸存者偏差：零退市会让所有 A 股基准偏高。"""

    def test_fails_when_zero_delisted(self):
        """**这是旧项目库的真实状态**：1801 只股票零退市。"""
        con = db.connect_memory()
        schema.init_schema(con)
        _seed(con, _clean_panel(n_days=30, n_codes=20))
        result = integ.check_survivorship(con)
        assert result.ok is False
        assert result.severity == "critical"
        assert result.is_critical_failure is True
        assert "低于" in result.summary

    def test_passes_when_enough_stopped(self):
        """5 只是「停止更新」的（落后全库最新日 > 60 天）。"""
        con = db.connect_memory()
        schema.init_schema(con)
        stopped = {f"{j:06d}" for j in range(5)}
        # 全部 100 只有 2024-01-01~01-10 的数据
        rows = []
        for i in range(10):
            date = pd.Timestamp("2024-01-01") + pd.Timedelta(days=i)
            for j in range(100):
                rows.append((date, f"{j:06d}", 10.0 + j * 0.01))
        # 其余 95 只延续到 2024-03-11（全库最新日）；停止更新的最后交易日 01-10
        # 落后 61 天 > 60 天缓冲 -> 判定为「已停止更新」
        for i in range(60):
            date = pd.Timestamp("2024-01-12") + pd.Timedelta(days=i)
            for j in range(100):
                code = f"{j:06d}"
                if code in stopped:
                    continue
                rows.append((date, code, 10.0 + j * 0.01))
        _seed(con, rows)
        result = integ.check_survivorship(con)
        assert result.detail["n_stopped"] == 5, result.detail
        assert result.ok is True

    def test_stopped_uses_60_day_buffer(self):
        """落后 30 天不算退市 —— 只是最近没更新。"""
        con = db.connect_memory()
        schema.init_schema(con)
        rows = _clean_panel(n_days=30, n_codes=50)
        # 10 只只落后 30 天
        rows = [r for r in rows if not (int(r[1]) < 10 and r[0] > pd.Timestamp("2024-01-01"))]
        _seed(con, rows)
        result = integ.check_survivorship(con)
        assert result.detail["n_stopped"] == 0

    def test_empty_table(self):
        con = db.connect_memory()
        schema.init_schema(con)
        result = integ.check_survivorship(con)
        assert result.ok is False
        assert "为空" in result.summary


class TestPanelDensity:
    """面板密度：长表是否接近完整笛卡尔积。"""

    def test_full_panel_density_one(self):
        con = db.connect_memory()
        schema.init_schema(con)
        _seed(con, _clean_panel(n_days=30, n_codes=20))
        result = integ.check_panel_density(con)
        assert result.detail["density"] == pytest.approx(1.0)
        assert result.ok is True

    def test_sparse_panel_fails(self):
        """奇数代码只在单数日出现 -> 密度 0.5。

        Note:
            不能用 ``rows[::2]`` 切片 —— upsert 按主键去重后行数不变，
            密度还是 1.0。必须让「日期 × 代码」组合本身变少。
        """
        con = db.connect_memory()
        schema.init_schema(con)
        rows = []
        for i in range(30):
            date = pd.Timestamp("2024-01-01") + pd.Timedelta(days=i)
            for j in range(20):
                if j % 2 == 1 and i % 2 == 1:
                    continue  # 奇码奇日缺失
                rows.append((date, f"{j:06d}", 10.0 + j * 0.01))
        _seed(con, rows)
        result = integ.check_panel_density(con)
        assert result.detail["density"] == pytest.approx(0.75, abs=0.02)
        assert result.ok is False
        assert "rolling" in result.hint

    def test_date_range_filter(self):
        con = db.connect_memory()
        schema.init_schema(con)
        _seed(con, _clean_panel(n_days=30, n_codes=10))
        result = integ.check_panel_density(con, start="2024-01-10", end="2024-01-20")
        assert result.detail["n_dates"] == 11


class TestPartialDays:
    """残缺交易日 —— 旧项目踩过的真实坑。"""

    def test_detects_partial_day(self):
        """实测：2026-10-26 只有 1 行，中位数 1796 行。"""
        con = db.connect_memory()
        schema.init_schema(con)
        rows = _clean_panel(n_days=30, n_codes=100)
        rows.append((pd.Timestamp("2024-02-15"), "000001", 10.0))  # 只写了一只
        _seed(con, rows)
        result = integ.check_partial_days(con)
        assert result.ok is False
        assert result.detail["n_partial"] >= 1
        assert result.detail["worst_date"] == "2024-02-15"
        assert "latest_complete_date" in result.hint

    def test_clean_passes(self):
        con = db.connect_memory()
        schema.init_schema(con)
        _seed(con, _clean_panel(n_days=30, n_codes=50))
        result = integ.check_partial_days(con)
        assert result.ok is True
        assert result.detail["n_partial"] == 0

    def test_threshold_is_half_median(self):
        con = db.connect_memory()
        schema.init_schema(con)
        rows = _clean_panel(n_days=20, n_codes=100)
        # 60 行 > 中位数 100 的一半（50），不该算残缺
        for j in range(60):
            rows.append((pd.Timestamp("2024-02-01"), f"{j:06d}", 10.0))
        _seed(con, rows)
        result = integ.check_partial_days(con)
        assert result.ok is True, "超过中位数一半的日子不该判为残缺"


class TestDateGaps:
    """行情断层。"""

    def test_detects_long_gap(self):
        con = db.connect_memory()
        schema.init_schema(con)
        rows = []
        # 000001 有两年断层
        for i in range(10):
            rows.append((pd.Timestamp("2020-01-01") + pd.Timedelta(days=i), "000001", 10.0))
        for i in range(10):
            rows.append((pd.Timestamp("2023-01-01") + pd.Timedelta(days=i), "000001", 10.0))
        # 000002 连续
        for i in range(10):
            rows.append((pd.Timestamp("2023-01-01") + pd.Timedelta(days=i), "000002", 10.0))
        _seed(con, rows)
        result = integ.check_date_gaps(con, min_days=365)
        assert result.detail["n_gaps"] == 1
        assert result.detail["max_gap_code"] == "000001"
        assert result.detail["max_gap_days"] > 1000

    def test_short_gap_ignored(self):
        """60 天停牌是常态，不该报 —— 阈值取 365 就是为了这个。"""
        con = db.connect_memory()
        schema.init_schema(con)
        rows = []
        for i in range(10):
            rows.append((pd.Timestamp("2023-01-01") + pd.Timedelta(days=i), "000001", 10.0))
        for i in range(10):
            rows.append((pd.Timestamp("2023-03-15") + pd.Timedelta(days=i), "000001", 10.0))
        _seed(con, rows)
        result = integ.check_date_gaps(con, min_days=365)
        assert result.detail["n_gaps"] == 0

    def test_ratio_threshold(self):
        """少量长期停牌是常态，不影响全市场结论。"""
        con = db.connect_memory()
        schema.init_schema(con)
        rows = []
        for j in range(100):
            code = f"{j:06d}"
            base = pd.Timestamp("2023-01-01")
            if j < 2:  # 只有 2/100 = 2% 有断层，低于 5% 阈值
                for i in range(5):
                    rows.append((base + pd.Timedelta(days=i), code, 10.0))
                for i in range(5):
                    rows.append((pd.Timestamp("2025-01-01") + pd.Timedelta(days=i), code, 10.0))
            else:
                for i in range(10):
                    rows.append((base + pd.Timedelta(days=i), code, 10.0))
        _seed(con, rows)
        result = integ.check_date_gaps(con, min_days=365)
        assert result.detail["n_gaps"] == 2
        assert result.ok is True, "2% 影响面应通过"


class TestPriceLimits:
    """涨跌停越界：必须区分除权与脏数据。"""

    def _seed_with_hfq(self, con, rows):
        frame = pd.DataFrame(rows, columns=["date", "code", "close", "hfq_close"])
        frame["date"] = pd.to_datetime(frame["date"])
        db.upsert(con, schema.TABLE_STOCKS, frame)

    def test_clean_passes(self):
        con = db.connect_memory()
        schema.init_schema(con)
        _seed(con, _clean_panel(n_days=30, n_codes=10))
        result = integ.check_price_limits(con)
        assert result.ok is True
        assert result.detail["n_violations"] == 0

    def test_corporate_action_is_not_suspicious(self):
        """**这是最关键的测试**：比亚迪 2025-07-29 从 337 跌到 111.42（1 拆 3）。

        未复权价跳 -67%，但后复权价连续（349.74 -> 351.04）。
        旧实现把它报成 critical 脏数据；现在应识别为除权，不判失败。
        """
        con = db.connect_memory()
        schema.init_schema(con)
        rows = [
            ("2025-07-28", "002594", 337.0, 349.74),
            ("2025-07-29", "002594", 111.42, 351.04),
        ]
        self._seed_with_hfq(con, rows)
        result = integ.check_price_limits(con)
        assert result.detail["n_violations"] == 1
        assert result.detail["n_corporate_action"] == 1
        assert result.detail["n_suspicious"] == 0
        assert result.ok is True, "除权不是脏数据"

    def test_real_dirty_data_is_suspicious(self):
        """两边都跳 = 可疑。"""
        con = db.connect_memory()
        schema.init_schema(con)
        rows = [
            ("2025-01-02", "000001", 10.0, 10.0),
            ("2025-01-03", "000001", 3.0, 3.0),  # 未复权与后复权都跌 70%
        ]
        self._seed_with_hfq(con, rows)
        result = integ.check_price_limits(con)
        assert result.detail["n_suspicious"] == 1
        assert result.ok is False
        assert "可疑" in result.summary

    def test_cross_gap_is_excluded(self):
        """**回归**：停牌 2000 天后复牌不该算「单日涨跌 -95%」。

        实测 002898 在 2026-06-26 被算出 -95.78%，纯粹是跨断层累积跌幅。
        """
        con = db.connect_memory()
        schema.init_schema(con)
        rows = [
            ("2019-01-02", "002898", 8.0, 8.0),
            ("2026-06-26", "002898", 0.35, 0.39),  # 间隔 2700+ 天
        ]
        self._seed_with_hfq(con, rows)
        result = integ.check_price_limits(con)
        assert result.detail["n_violations"] == 0, "跨断层不该算单日涨跌"

    def test_ten_day_gap_boundary(self):
        """间隔 <= 10 天仍算相邻（覆盖春节/国庆长假）。"""
        con = db.connect_memory()
        schema.init_schema(con)
        rows = [
            ("2025-09-30", "000001", 10.0, 10.0),
            ("2025-10-10", "000001", 3.0, 3.0),  # 隔 10 天
        ]
        self._seed_with_hfq(con, rows)
        result = integ.check_price_limits(con)
        assert result.detail["n_violations"] == 1

    def test_without_hfq_column_falls_back(self):
        """表里没有 hfq_close 时，全部按「可疑」处理（无法区分）。"""
        con = db.connect_memory()
        schema.init_schema(con)
        rows = [("2025-01-02", "000001", 10.0), ("2025-01-03", "000001", 3.0)]
        db.upsert(
            con,
            schema.TABLE_STOCKS,
            pd.DataFrame({"date": pd.to_datetime([r[0] for r in rows]), "code": [r[1] for r in rows], "close": [r[2] for r in rows]}),
        )
        result = integ.check_price_limits(con)
        # 有 hfq_close 列（schema 建的），但全为 NULL -> both_valid 为 False -> 可疑
        assert result.detail["n_suspicious"] == 1


class TestFutureLeak:
    """财务未来函数 —— 思路来自 qlib PIT（拒绝比静默裁剪好）。"""

    def test_skips_missing_table(self):
        con = db.connect_memory()
        result = integ.check_future_leak(con, table="no_such_table")
        assert result.ok is True
        assert result.detail["skipped"] is True

    def test_skips_missing_columns(self):
        con = db.connect_memory()
        schema.init_schema(con)
        result = integ.check_future_leak(con, table=schema.TABLE_STOCKS)
        assert result.ok is True
        assert result.detail["skipped"] is True

    def test_detects_leak(self):
        con = db.connect_memory()
        schema.init_schema(con)
        db.upsert(
            con,
            schema.TABLE_STOCKS_ALL,
            pd.DataFrame(
                {
                    "date": pd.to_datetime(["2024-01-02", "2024-01-03"]),
                    "code": ["000001", "000001"],
                    "publish_date": pd.to_datetime(["2023-10-30", "2024-04-30"]),  # 第二天用了未公布财报
                }
            ),
        )
        result = integ.check_future_leak(con, table=schema.TABLE_STOCKS_ALL)
        assert result.ok is False
        assert result.severity == "critical"
        assert result.detail["n_bad"] == 1

    def test_clean_passes(self):
        con = db.connect_memory()
        schema.init_schema(con)
        db.upsert(
            con,
            schema.TABLE_STOCKS_ALL,
            pd.DataFrame(
                {
                    "date": pd.to_datetime(["2024-01-02"]),
                    "code": ["000001"],
                    "publish_date": pd.to_datetime(["2023-10-30"]),
                }
            ),
        )
        result = integ.check_future_leak(con, table=schema.TABLE_STOCKS_ALL)
        assert result.ok is True


class TestStaleness:
    def test_old_data_fails(self):
        con = db.connect_memory()
        schema.init_schema(con)
        _seed(con, _clean_panel(n_days=5, start="2020-01-01", n_codes=3))
        result = integ.check_staleness(con)
        assert result.ok is False
        assert result.detail["lag_days"] > 1000

    def test_empty_table(self):
        con = db.connect_memory()
        schema.init_schema(con)
        result = integ.check_staleness(con)
        assert result.ok is False


class TestReport:
    def _report(self, ok_results, fail_result):
        return integ.IntegrityReport(results=[*ok_results, fail_result], as_of="2024-01-01 00:00:00")

    def _ok(self, name="x", severity="warn"):
        return integ.CheckResult(name=name, title=name, severity=severity, ok=True, summary="ok")

    def _fail(self, name="y", severity="critical"):
        return integ.CheckResult(name=name, title=name, severity=severity, ok=False, summary="bad", hint="fix it")

    def test_has_critical_only_counts_critical_failures(self):
        warn_fail = self._fail("w", severity="warn")
        report = self._report([self._ok()], warn_fail)
        assert report.has_critical is False, "warn 失败不算 critical"
        assert report.passed is False

    def test_has_critical_true(self):
        report = self._report([self._ok()], self._fail())
        assert report.has_critical is True

    def test_failures_list(self):
        report = self._report([self._ok()], self._fail())
        assert len(report.failures) == 1

    def test_text_contains_hint(self):
        report = self._report([self._ok()], self._fail())
        assert "fix it" in report.text
        assert "FAIL" in report.text

    def test_frames_and_dicts(self):
        report = self._report([self._ok()], self._fail())
        frame = report.to_frame()
        assert list(frame.columns) == ["name", "title", "severity", "ok", "summary", "hint"]
        payload = report.to_dict()
        assert payload["has_critical"] is True

    def test_iterable(self):
        report = self._report([self._ok()], self._fail())
        assert len(list(report)) == 2


class TestRunChecks:
    def test_runs_default_order(self):
        con = db.connect_memory()
        schema.init_schema(con)
        _seed(con, _clean_panel(n_days=30, n_codes=20))
        report = integ.run_checks(con)
        names = [r.name for r in report]
        assert names == list(integ.DEFAULT_ORDER)

    def test_subset_by_name(self):
        """借鉴 vnpy AlphaDataset 的「可替换段」：检查项能单独跑。"""
        con = db.connect_memory()
        schema.init_schema(con)
        _seed(con, _clean_panel(n_days=5, n_codes=3))
        report = integ.run_checks(con, names=["panel_density", "partial_days"])
        assert [r.name for r in report] == ["panel_density", "partial_days"]

    def test_unknown_name_raises(self):
        con = db.connect_memory()
        schema.init_schema(con)
        with pytest.raises(KeyError, match="未知检查项"):
            integ.run_checks(con, names=["no_such_check"])

    def test_single_check_failure_does_not_abort_report(self, monkeypatch):
        """**关键**：一个检查抛异常不该让整份报告什么都没有。"""

        def boom(con):
            raise RuntimeError("数据库炸了")

        monkeypatch.setitem(integ.CHECKS, "panel_density", boom)
        con = db.connect_memory()
        schema.init_schema(con)
        _seed(con, _clean_panel(n_days=5, n_codes=3))
        report = integ.run_checks(con, names=["panel_density", "staleness"])
        assert len(report) == 2, "两项都要有结果"
        failed = report.results[0]
        assert failed.ok is False
        assert failed.severity == "critical"
        assert "数据库炸了" in failed.summary
        assert "检查代码" in failed.hint

    def test_all_checks_registered(self):
        assert set(integ.CHECKS) == set(integ.DEFAULT_ORDER), "注册表与默认顺序必须一致"
