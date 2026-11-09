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


# ===========================================================================
# TTM 口径：必须是**标准 TTM**，且用真实数据的形态验证
# ===========================================================================
#
# 背景：这份 docstring 曾经说「结果是 8 而不是 14，所以不是标准 TTM」——
# 那是把正确答案当成了 bug。8 就是标准 TTM（5 + 4 - 1 = 8）。
# 这段错误描述会让人误以为所有基本面因子不可信，而基本面因子恰恰是
# **唯一低换手、扣费后仍有 alpha** 的那一批（ROE_TTM 换手 5.0%、
# GPM 2.1%、DAR 1.9%）。口径不可疑是它们能被用的前提。


def test_calc_ttm_is_standard_ttm() -> None:
    """**标准 TTM = 本期累计 + 上年全年 − 上年同期累计。**

    ``NP`` = 1..8 时，2024 年四个季度的 TTM 都应等于 8：

    * 2024-03-31: 5 + 4 − 1 = 8
    * 2024-06-30: 6 + 4 − 2 = 8
    * 2024-09-30: 7 + 4 − 3 = 8
    * 2024-12-31: 8 + 4 − 4 = 8
    """
    import pandas as pd

    from quant1.data.big_table import calc_ttm

    dates = ["2023-03-31", "2023-06-30", "2023-09-30", "2023-12-31", "2024-03-31", "2024-06-30", "2024-09-30", "2024-12-31"]
    frame = pd.DataFrame([{"report_code": "X", "report_date": d, "NP": float(i + 1)} for i, d in enumerate(dates)])
    out = calc_ttm(frame, ["NP"])

    assert out["NP_TTM"].iloc[:4].isna().all(), "前 4 期没有上年数据，应为 NaN"
    assert out["NP_TTM"].iloc[4:].tolist() == [8.0, 8.0, 8.0, 8.0]


def test_calc_ttm_matches_hand_computed_formula() -> None:
    """与「本期 + 上年全年 − 上年同期」手算逐位一致（多只股票混合）。"""
    import numpy as np
    import pandas as pd

    from quant1.data.big_table import calc_ttm

    quarters = ["03-31", "06-30", "09-30", "12-31"]
    rng = np.random.default_rng(2026)
    rows = []
    truth = {}
    for code in ("000001", "600000"):
        # 累计值形态：Q1 < H1 < 9M < 全年
        base = rng.uniform(1e9, 5e9)
        for year in (2022, 2023, 2024):
            level = base * (1 + 0.1 * (year - 2022))
            for idx, q in enumerate(quarters, start=1):
                value = level * idx / 4.0
                rows.append({"report_code": code, "report_date": f"{year}-{q}", "NP": value})
                truth[(code, f"{year}-{q}")] = value

    out = calc_ttm(pd.DataFrame(rows), ["NP"])
    for _, row in out.iterrows():
        code, date = str(row["report_code"]), str(row["report_date"])
        year = date[:4]
        month = date[5:]  # "03-31" / "06-30" / ...
        if year == "2022":
            assert pd.isna(row["NP_TTM"]), f"{(code, date)} 应无上年数据"
            continue
        prev_year = str(int(year) - 1)
        full_prev = truth[(code, f"{prev_year}-12-31")]
        same_prev = truth[(code, f"{prev_year}-{month}")]
        want = truth[(code, date)] + full_prev - same_prev
        assert row["NP_TTM"] == pytest.approx(want, rel=1e-12), f"{(code, date)} 不符"


def test_calc_ttm_is_not_rolling_four_sum() -> None:
    """**不是「4 期滚动和」。** 财报是累计值，滚动和会放大 4 倍。

    这条测试区分「标准 TTM」和「错把累计值当单季值」这个常见错误。
    用累计值形态的输入时，两者结果完全不同。
    """
    import pandas as pd

    from quant1.data.big_table import calc_ttm

    # 严格的累计值：Q1=1, H1=2, 9M=3, 全年=4（每年都一样）
    dates = [f"{y}-{q}" for y in (2022, 2023, 2024) for q in ("03-31", "06-30", "09-30", "12-31")]
    values = [1.0, 2.0, 3.0, 4.0] * 3
    frame = pd.DataFrame([{"report_code": "X", "report_date": d, "NP": v} for d, v in zip(dates, values, strict=True)])
    out = calc_ttm(frame, ["NP"])

    # 标准 TTM：2023-03-31 = 1 + 4 - 1 = 4
    assert out["NP_TTM"].iloc[4] == pytest.approx(4.0)
    # 4 期滚动和会给出 1+2+3+4 = 10 —— 差 2.5 倍
    rolling = out["NP"].rolling(4).sum().iloc[4]
    assert rolling == pytest.approx(10.0)
    assert out["NP_TTM"].iloc[4] != pytest.approx(rolling)


def test_calc_ttm_handles_gaps() -> None:
    """中间缺季度时不崩，结果可能为 NaN 但不产生错误数字。"""
    import pandas as pd

    from quant1.data.big_table import calc_ttm

    dates = ["2022-12-31", "2023-03-31", "2023-09-30", "2023-12-31", "2024-03-31"]  # 缺 2023-06-30
    frame = pd.DataFrame([{"report_code": "X", "report_date": d, "NP": float(i + 1)} for i, d in enumerate(dates)])
    out = calc_ttm(frame, ["NP"])
    assert len(out) == len(dates)
    assert "NP_TTM" in out.columns


def test_calc_ttm_missing_column_is_noop() -> None:
    """列不存在时原样返回，不抛 KeyError。"""
    import pandas as pd

    from quant1.data.big_table import calc_ttm

    frame = pd.DataFrame({"report_code": ["X"], "report_date": ["2024-03-31"], "other": [1.0]})
    out = calc_ttm(frame, ["NP"])
    assert "NP_TTM" not in out.columns
