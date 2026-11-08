"""行业分类测试。

包括板块归并规则（纯数据，必须 20 类且无未匹配）与抓取/入库的纯逻辑部分。
"""

from __future__ import annotations

import pandas as pd
import pytest

from quant1.data import database as db
from quant1.data import industry as ind
from quant1.data import schema, sectors

# ===========================================================================
# 归并规则
# ===========================================================================


class TestSectorRules:
    """20 类粗行业规则表。改规则表时这些测试是第一道防线。"""

    def test_at_most_20_sectors(self):
        """超过 20 类说明规则该合并了 —— 行业中性化会因每组样本太少失效。"""
        assert len(sectors.sector_names()) <= sectors.MAX_SECTORS

    def test_exactly_20_sectors(self):
        """实测就是 20 类。变化时应该显式确认，不该静默漂移。"""
        assert len(sectors.sector_names()) == 20

    def test_sector_names_unique(self):
        names = sectors.sector_names()
        assert len(names) == len(set(names))

    def test_unknown_sector_not_in_names(self):
        """兜底类不能同时是一个真实粗行业名，否则无法区分「未匹配」。"""
        assert sectors.UNKNOWN_SECTOR not in sectors.sector_names()

    @pytest.mark.parametrize(
        ("board", "expected"),
        [
            ("光伏设备", "电力设备"),
            ("白酒Ⅲ", "食品饮料"),
            ("装修装饰Ⅱ", "建材建筑"),
            ("半导体", "电子"),
            ("银行", "金融"),
            ("房地产开发", "房地产"),
            ("游戏", "传媒"),
            ("中药Ⅲ", "医药生物"),
        ],
    )
    def test_known_boards(self, board, expected):
        assert sectors.sector_of(board) == expected

    def test_unmatched_returns_unknown(self):
        assert sectors.sector_of("莫须有的板块名") == sectors.UNKNOWN_SECTOR
        assert sectors.sector_of("") == sectors.UNKNOWN_SECTOR

    def test_order_matters_specific_first(self):
        """规则按顺序匹配，具体关键词必须在宽泛的前面。"""
        # 「光伏设备」同时含「光伏」和「设备」，必须命中电力设备而非机械设备
        assert sectors.sector_of("光伏设备") == "电力设备"

    #: 合并类：类名是人为归纳的，真实板块里不存在同名板块。
    #: 这两个类名不该出现在关键词里（写进去是多余的，也不必要）。
    MERGED_SECTORS = {"周期资源", "公用交运"}

    def test_single_named_sectors_contain_own_name(self):
        """非合并类的关键词里必须带上自己的类名。

        理由：有些板块名本身就等于类名（如板块就叫「家用电器」「社会服务」），
        不带自己的名字这些板块会落到「其他」。
        """
        for name, keywords in sectors.SECTOR_RULES:
            if name in self.MERGED_SECTORS:
                continue
            assert any(name in kw or kw in name for kw in keywords), f"{name} 的关键词里没有自己的类名"

    def test_merged_sectors_are_declared(self):
        """合并类的数量要显式固定 —— 多了说明规则在漂移。"""
        actual = {name for name, keywords in sectors.SECTOR_RULES if not any(name in kw or kw in name for kw in keywords)}
        assert actual == self.MERGED_SECTORS

    def test_build_sector_map(self):
        mapping = sectors.build_sector_map(["光伏设备", "白酒Ⅲ", "莫须有"])
        assert mapping["光伏设备"] == "电力设备"
        assert mapping["莫须有"] == sectors.UNKNOWN_SECTOR

    def test_unmatched_lists_names(self):
        """未匹配要能列出名字 —— 只给总数排查不了。"""
        found = sectors.unmatched(["光伏设备", "单片机", "莫须有"])
        assert found == ["单片机", "莫须有"]

    def test_coverage(self):
        report = sectors.coverage(["光伏设备", "白酒Ⅲ", "莫须有"])
        assert report["total"] == 3
        assert report["matched"] == 2
        assert report["unmatched"] == 1
        assert report["n_sectors"] == 2

    #: 允许的单字关键词：都是**元素名/金属名**，本身就是完整语义，
    #: 不存在「更长的词包含它但属于别的行业」这种误伤。
    #: 「农」「电」「金」这类才叫误伤风险（会命中大量无关板块）。
    ALLOWED_SINGLE_CHARS = {"锂", "钨", "钼", "铜", "铝", "镍", "钴"}

    def test_single_char_keywords_are_whitelisted(self):
        """单字关键词只允许是元素名，且必须显式白名单。

        单字关键词会误伤（如「农」命中「农商行」以外的很多词），
        但元素名不会 —— 没有哪个非金属板块名里带「钨」。
        """
        found = set()
        for _name, keywords in sectors.SECTOR_RULES:
            for kw in keywords:
                if len(kw) == 1:
                    found.add(kw)
        assert found <= self.ALLOWED_SINGLE_CHARS, f"新增了未白名单的单字关键词：{found - self.ALLOWED_SINGLE_CHARS}"


# ===========================================================================
# 行业编号
# ===========================================================================


class TestIndustryIds:
    """编号必须稳定 —— 用抓取顺序编号会让历史回测与缓存全部失效。"""

    def _mapping(self):
        return pd.DataFrame(
            {
                "code": ["600519", "000001", "300750"],
                "industry_name": ["食品饮料", "金融", "电力设备"],
            }
        )

    def test_ids_follow_sorted_names(self):
        _, dictionary = ind.assign_industry_ids(self._mapping())
        # 排序：电力设备 < 金融 < 食品饮料（按 unicode）
        assert dictionary["industry_name"].tolist() == sorted(["食品饮料", "金融", "电力设备"])
        assert dictionary["industry_id"].tolist() == [1, 2, 3]

    def test_ids_stable_under_row_reorder(self):
        """**核心不变量**：输入行序变化，编号不能变。"""
        first, _ = ind.assign_industry_ids(self._mapping())
        reordered = self._mapping().iloc[::-1].reset_index(drop=True)
        second, _ = ind.assign_industry_ids(reordered)
        assert dict(zip(first["code"].tolist(), first["industry_id"].tolist(), strict=True)) == dict(
            zip(second["code"].tolist(), second["industry_id"].tolist(), strict=True)
        )

    def test_ids_are_not_stable_under_subset(self):
        """**已知限制（记录下来，不要当成 bug 修）**：只给部分行业时编号会不同。

        原因：编号 = 「该次输入中行业名排序名次 + 1」。输入只有食品饮料时
        它排第一 -> id=1；输入三个行业时它排第三 -> id=3。

        **这是设计取舍，不是缺陷**：
        * 好处：一次抓全时编号紧凑、可复现；
        * 代价：分两次抓并 ``upsert`` 会把同一个行业写成两个 id。

        所以 :func:`quant1.data.industry.run` **必须一次抓全**。
        这个测试存在的意义是把这个前提**固化下来** —— 将来若有人加了
        「增量抓行业」的功能，这条测试会失败，提醒他必须先读库内已有
        行业字典再分配编号。
        """
        full, full_dict = ind.assign_industry_ids(self._mapping())
        subset = self._mapping().iloc[:1]  # 只有食品饮料
        partial, partial_dict = ind.assign_industry_ids(subset)
        assert partial["industry_id"].iloc[0] == 1
        assert full["industry_id"].iloc[0] == 3
        # 关键点：同一个行业名，两次跑得到不同 id
        assert partial_dict["industry_name"].iloc[0] == full_dict["industry_name"].iloc[2]
        assert partial_dict["industry_id"].iloc[0] != full_dict["industry_id"].iloc[2]

    def test_existing_dictionary_preserves_ids(self):
        """传入已有字典时旧 id 必须复用 —— 这是增量抓取的正确姿势。"""
        _, dictionary = ind.assign_industry_ids(self._mapping())
        existing = dict(zip(dictionary["industry_name"].tolist(), dictionary["industry_id"].tolist(), strict=True))
        subset = self._mapping().iloc[:1]  # 只抓食品饮料
        partial, partial_dict = ind.assign_industry_ids(subset, existing=existing)
        assert int(partial["industry_id"].iloc[0]) == existing["食品饮料"]
        # 字典要包含已有但本次没出现的行业（它们仍在库里）
        assert len(partial_dict) == len(existing)

    def test_new_sector_gets_id_after_max(self):
        """新行业接在最大 id 之后，不能挤占已有编号。"""
        _, dictionary = ind.assign_industry_ids(self._mapping())
        existing = dict(zip(dictionary["industry_name"].tolist(), dictionary["industry_id"].tolist(), strict=True))
        new = pd.DataFrame({"code": ["X"], "industry_name": ["新能源"]})
        mapping, dictionary2 = ind.assign_industry_ids(new, existing=existing)
        assert int(mapping["industry_id"].iloc[0]) == max(existing.values()) + 1
        assert len(dictionary2) == len(existing) + 1

    def test_existing_dictionary_keeps_ids_across_calls(self):
        """连续两次增量抓取，id 全程稳定。"""
        _, d1 = ind.assign_industry_ids(self._mapping())
        e1 = dict(zip(d1["industry_name"].tolist(), d1["industry_id"].tolist(), strict=True))
        # 第二次：只抓一个已有行业 + 一个新行业
        second = pd.DataFrame({"code": ["X", "Y"], "industry_name": ["金融", "新能源"]})
        m2, d2 = ind.assign_industry_ids(second, existing=e1)
        e2 = dict(zip(d2["industry_name"].tolist(), d2["industry_id"].tolist(), strict=True))
        assert e2["金融"] == e1["金融"]
        assert e2["新能源"] == max(e1.values()) + 1
        assert int(m2.loc[m2["code"] == "金融" if False else 0, "industry_id"]) == e1["金融"]

    def test_dict_ids_are_int32(self):
        _, dictionary = ind.assign_industry_ids(self._mapping())
        assert dictionary["industry_id"].dtype == "int32"

    def test_map_has_updated_column(self):
        mapping, _ = ind.assign_industry_ids(self._mapping())
        assert "updated" in mapping.columns

    def test_empty_mapping(self):
        empty = pd.DataFrame({"code": [], "industry_name": []})
        mapping, dictionary = ind.assign_industry_ids(empty)
        assert len(mapping) == 0
        assert len(dictionary) == 0


class TestLoadIndustryDict:
    """增量抓行业依赖库内字典。"""

    def test_missing_table_returns_empty(self):
        con = db.connect_memory()
        assert ind.load_industry_dict(con) == {}

    def test_roundtrip(self):
        con = db.connect_memory()
        schema.init_schema(con)
        mapping = pd.DataFrame({"code": ["600519", "000001"], "industry_name": ["食品饮料", "金融"]})
        industry_map, industry_dict = ind.assign_industry_ids(mapping)
        ind.save_industry(con, industry_map, industry_dict)
        loaded = ind.load_industry_dict(con)
        assert loaded == dict(zip(industry_dict["industry_name"].tolist(), industry_dict["industry_id"].tolist(), strict=True))


# ===========================================================================
# 入库与查询
# ===========================================================================


class TestIndustryStorage:
    def _seeded(self):
        con = db.connect_memory()
        schema.init_schema(con)
        mapping = pd.DataFrame(
            {
                "code": ["600519", "000001", "300750"],
                "industry_name": ["食品饮料", "金融", "电力设备"],
            }
        )
        industry_map, industry_dict = ind.assign_industry_ids(mapping)
        ind.save_industry(con, industry_map, industry_dict)
        return con, industry_map

    def test_save_and_load(self):
        con, _ = self._seeded()
        frame = ind.load_industry_map(con)
        assert len(frame) == 3
        assert set(frame.columns) >= {"code", "industry_id", "industry_name"}

    def test_save_is_idempotent(self):
        con, industry_map = self._seeded()
        _, dictionary = ind.assign_industry_ids(industry_map)
        before = ind.load_industry_map(con).shape
        ind.save_industry(con, industry_map, dictionary)
        assert ind.load_industry_map(con).shape == before

    def test_load_missing_table_returns_empty(self):
        con = db.connect_memory()
        assert ind.load_industry_map(con).empty

    def test_industry_id_of(self):
        con, _ = self._seeded()
        lookup = ind.industry_id_of(con)
        assert set(lookup) == {"600519", "000001", "300750"}
        assert lookup["600519"] == 3  # 食品饮料

    def test_industry_id_of_empty(self):
        con = db.connect_memory()
        assert ind.industry_id_of(con) == {}

    def test_stale_codes(self):
        """库里有行情但没行业的代码 —— 改规则或抓取失败时会非空。"""
        con, industry_map = self._seeded()
        db.upsert(
            con,
            schema.TABLE_STOCKS,
            pd.DataFrame(
                {
                    "date": pd.to_datetime(["2024-01-02"] * 4),
                    "code": ["600519", "000001", "300750", "688981"],
                }
            ),
        )
        assert ind.stale_codes(con, industry_map) == ["688981"]

    def test_stale_codes_all_covered(self):
        con, industry_map = self._seeded()
        db.upsert(
            con,
            schema.TABLE_STOCKS,
            pd.DataFrame({"date": pd.to_datetime(["2024-01-02"]), "code": ["600519"]}),
        )
        assert ind.stale_codes(con, industry_map) == []


# ===========================================================================
# 抓取层纯逻辑（不发请求）
# ===========================================================================


class TestFetchGuards:
    def test_fetch_one_board_swallows_and_returns_none(self, monkeypatch):
        """接口失败（含「返回空表」这种伪成功）必须返回 None，不能抛。

        Note:
            东财限流时返回空表而不是报错。若当成成功，这个行业的股票会
            静默变成「无行业」。
        """
        import sys
        import types

        fake = types.ModuleType("akshare")

        def boom(**kwargs):
            raise ConnectionError("限流")

        fake.stock_board_industry_cons_em = boom
        monkeypatch.setitem(sys.modules, "akshare", fake)
        name, frame = ind.fetch_one_board("测试板块", retries=0)
        assert name == "测试板块"
        assert frame is None

    def test_fetch_board_names_raises_on_empty(self, monkeypatch):
        import sys
        import types

        fake = types.ModuleType("akshare")
        fake.stock_board_industry_name_em = lambda: pd.DataFrame()
        monkeypatch.setitem(sys.modules, "akshare", fake)
        with pytest.raises(RuntimeError, match="板块列表为空"):
            ind.fetch_board_names()

    def test_require_akshare_message(self, monkeypatch):
        import sys

        monkeypatch.setitem(sys.modules, "akshare", None)
        with pytest.raises(RuntimeError, match="pip install akshare"):
            ind._require_akshare()
