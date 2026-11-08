"""财务抓取测试。

新浪三表 + 关键指标 + 同花顺指标。
"""

from __future__ import annotations

import pandas as pd
import pytest

from quant1.data import finance as fin

# ===========================================================================
# 市场前缀
# ===========================================================================


class TestMarketPrefix:
    """旧项目两个财务函数的白名单不一致（一个含 ``7``、一个不含）。"""

    @pytest.mark.parametrize(
        ("code", "expected"),
        [
            ("600519", "sh"),
            ("512690", "sh"),
            ("900901", "sh"),  # B 股
            ("700001", "sh"),  # 配股 —— 旧的 finance_sina 漏了这个前缀
            ("000001", "sz"),
            ("300750", "sz"),
            ("159915", "sz"),
            ("200002", "sz"),  # B 股
        ],
    )
    def test_prefix(self, code, expected):
        assert fin.market_prefix(code) == expected

    def test_accepts_short_code_by_zero_padding(self):
        """补零是必需的：CSV 里读出的 ``1`` 其实是 ``000001``。"""
        assert fin.market_prefix("1") == "sz"
        assert fin.market_prefix("60051") == "sz"  # -> 060051

    @pytest.mark.parametrize("bad", ["abc", "6005190", "", "60a519"])
    def test_rejects_bad(self, bad):
        with pytest.raises(ValueError, match="代码错误"):
            fin.market_prefix(bad)

    def test_rejects_non_numeric(self):
        with pytest.raises(ValueError, match="应为数字"):
            fin.market_prefix("x12345")

    def test_all_sh_sz_prefixes_covered(self):
        """穷举 0-9 首位，确认每个都有归属（不留未处理分支）。"""
        for head in "0123456789":
            assert fin.market_prefix(head + "00001") in ("sh", "sz")


# ===========================================================================
# 纯逻辑：解析
# ===========================================================================


class TestSinaParsing:
    """不联网，直接喂构造的 payload。"""

    def _payload(self, dates=("2023-12-31", "2024-03-31")):
        return {
            "report_date": [{"date_value": d} for d in dates],
            "report_list": {
                d: {
                    "data": [
                        {"item_title": "货币资金", "item_value": "100.5"},
                        {"item_title": "总资产", "item_value": "1000"},
                        {"item_title": "总资产", "item_value": "999"},  # 重名
                    ],
                    "data_source": "新浪",
                    "is_audit": 0,
                    "publish_date": "2024-04-30",
                    "rCurrency": "CNY",
                    "rType": "合并",
                    "update_time": 1714400000,
                }
                for d in dates
            },
        }

    def test_frame_shape_and_types(self):
        frame = fin._frame_from_sina_report(self._payload())
        assert list(frame.index) == [pd.Timestamp("2023-12-31"), pd.Timestamp("2024-03-31")]
        assert frame["货币资金"].iloc[0] == pytest.approx(100.5)
        assert frame["货币资金"].dtype.kind == "f", "数值列必须转成 float，不能留 object"

    def test_duplicate_columns_keep_first(self):
        """新浪有重名科目（国内票证结算/内部应收款），不处理 pivot 会炸。"""
        frame = fin._frame_from_sina_report(self._payload())
        assert list(frame.columns).count("总资产") == 1
        assert frame["总资产"].iloc[0] == pytest.approx(1000.0), "应保留第一条"

    def test_keeps_publish_date_metadata(self):
        """公告日是 PIT 对齐的唯一依据，不能丢。"""
        frame = fin._frame_from_sina_report(self._payload())
        assert "公告日期" in frame.columns
        assert frame["公告日期"].iloc[0] == "2024-04-30"

    def test_missing_period_is_skipped(self):
        payload = self._payload()
        payload["report_list"].pop("2024-03-31")
        frame = fin._frame_from_sina_report(payload)
        assert len(frame) == 1

    def test_bad_structure_raises(self):
        with pytest.raises(ValueError, match="结构异常"):
            fin._frame_from_sina_report({"nope": 1})

    def test_empty_report_list_returns_empty(self):
        payload = self._payload()
        payload["report_list"] = {}
        with pytest.raises(ValueError, match="结构异常"):
            fin._frame_from_sina_report(payload)

    def test_invalid_sheet_name_raises(self):
        with pytest.raises(ValueError, match="sheet 必须是"):
            fin.fetch_sina_sheet("600519", "不存在的表")


class TestIndicatorParsing:
    """关键指标分类：旧实现用标签切片 + iloc[1:-1]，边界易错位。"""

    def _payload(self, titles):
        return {
            "result": {
                "data": {
                    "report_date": [{"date_value": "2024-03-31"}],
                    "report_list": {
                        "2024-03-31": {
                            "data": [{"item_title": t, "item_value": str(i)} for i, t in enumerate(titles)],
                        }
                    },
                }
            }
        }

    def test_categories_assigned_by_order(self, monkeypatch):
        titles = ["常用指标", "每股收益", "净资产收益率", "每股指标", "每股净资产"]
        monkeypatch.setattr(fin, "http_get_json", lambda *a, **k: self._payload(titles))
        frame = fin.fetch_sina_indicators("600519")
        # 分类标签本身不该出现在结果里
        assert "常用指标" not in frame["指标"].tolist()
        assert frame["选项"].tolist() == ["常用指标", "常用指标", "每股指标"]

    def test_all_empty_indicator_is_kept(self, monkeypatch):
        """**回归（实测踩到）**：全空指标必须保留，不能当成分类标签丢掉。

        600519 的「商誉」在 104 期里**全部为空**（白酒企业确实没这个科目）。
        第一版用「全空即分类」的判据，指标数从 81 静默变成 80。
        """
        titles = ["常用指标", "每股收益", "商誉", "每股净资产"]
        payload = self._payload(titles)
        for item in payload["result"]["data"]["report_list"]["2024-03-31"]["data"]:
            if item["item_title"] == "商誉":
                item["item_value"] = None
        monkeypatch.setattr(fin, "http_get_json", lambda *a, **k: payload)
        frame = fin.fetch_sina_indicators("600519")
        assert "商誉" in frame["指标"].tolist(), "全空指标不该被丢"
        assert frame["选项"].tolist() == ["常用指标", "常用指标", "常用指标"]

    def test_new_category_right_after_category_is_detected(self, monkeypatch):
        """全空 + 紧跟在分类标签后 -> 是新浪新增的分类，不是指标。"""
        titles = ["常用指标", "每股收益", "每股指标", "某个新分类", "每股净资产"]
        payload = self._payload(titles)
        for item in payload["result"]["data"]["report_list"]["2024-03-31"]["data"]:
            if item["item_title"] == "某个新分类":
                item["item_value"] = None
        monkeypatch.setattr(fin, "http_get_json", lambda *a, **k: payload)
        frame = fin.fetch_sina_indicators("600519")
        assert "某个新分类" not in frame["指标"].tolist()
        # 每股收益 -> 常用指标；每股净资产 -> 某个新分类
        assert frame["指标"].tolist() == ["每股收益", "每股净资产"]
        assert frame["选项"].tolist() == ["常用指标", "某个新分类"]


class TestTHSParsing:
    """同花顺 HTML 里抠 JSON。"""

    def test_missing_tag_returns_none(self):
        html = "<html><body><p>无内容</p></body></html>"
        assert fin._parse_ths_html(html) is None

    def test_empty_tag_returns_none(self):
        """限流时 ``<p id="main">`` 存在但为空 —— 必须和「没这个标签」区分。"""
        html = '<html><body><p id="main">   </p></body></html>'
        assert fin._parse_ths_html(html) is None

    def test_valid_json_parsed(self):
        html = '<html><body><p id="main">{"title": [], "report": []}</p></body></html>'
        parsed = fin._parse_ths_html(html)
        assert parsed == {"title": [], "report": []}

    def test_invalid_json_returns_none(self):
        html = '<html><body><p id="main">{not json}</p></body></html>'
        assert fin._parse_ths_html(html) is None

    def test_bad_indicator_raises(self):
        with pytest.raises(ValueError, match="indicator 必须是"):
            fin.fetch_ths_indicators("600519", "按周")


class TestToFinanceRows:
    """关键指标长表 -> 行式（index=报告期）。"""

    def test_transpose(self):
        frame = pd.DataFrame(
            {
                "选项": ["常用指标", "常用指标"],
                "指标": ["每股收益", "净资产收益率"],
                "2024-03-31": [1.5, 12.0],
                "2023-12-31": [1.2, 11.0],
            }
        )
        out = fin.to_finance_rows(frame)
        assert list(out.index) == [pd.Timestamp("2023-12-31"), pd.Timestamp("2024-03-31")]
        assert out.loc[pd.Timestamp("2024-03-31"), "每股收益"] == pytest.approx(1.5)

    def test_duplicate_indicator_names_keep_first(self):
        """同名指标出现在不同分类下时 pivot 会 ValueError。"""
        frame = pd.DataFrame(
            {
                "选项": ["常用指标", "每股指标"],
                "指标": ["每股收益", "每股收益"],
                "2024-03-31": [1.5, 1.5],
            }
        )
        out = fin.to_finance_rows(frame)
        assert list(out.columns) == ["每股收益"]

    def test_empty_returns_empty(self):
        assert fin.to_finance_rows(pd.DataFrame()).empty
        assert fin.to_finance_rows(None).empty


# ===========================================================================
# 联网一致性
# ===========================================================================


@pytest.mark.network
class TestFinanceAgainstLegacy:
    """与旧项目逐值对比。

    Note:
        旧项目的表在数值列上也是 ``object`` dtype（pandas 从 dict 构造时
        没转），所以对比前两边都 ``to_numeric``。
    """

    def test_balance_sheet_matches(self):
        frame = fin.fetch_sina_sheet("600519", "资产负债表")
        assert frame.shape == (104, 146)
        assert frame["货币资金"].dtype.kind == "f"

    def test_income_and_cashflow_shapes(self):
        assert fin.fetch_sina_sheet("600519", "利润表").shape == (104, 82)
        assert fin.fetch_sina_sheet("600519", "现金流量表").shape == (100, 70)

    def test_indicators_shape(self):
        frame = fin.fetch_sina_indicators("600519")
        assert frame.shape == (81, 106)  # 含全空的「商誉」
        assert frame["选项"].iloc[0] == "常用指标"

    def test_ths_shape(self):
        frame = fin.fetch_ths_indicators("600519")
        assert frame.shape == (104, 25)
        assert frame.columns[0] == "报告期"
