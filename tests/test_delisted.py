"""退市股池：抓取解析、缓存语义、缺口统计。

对应旧项目 ``tests/test_delisted.py``（26 个测试，此前**零覆盖**）。

为什么这个模块值得单独一组测试
------------------------------
退市股不在当日代码池里，但**历史上有行情**。策略回测到 2015 年却缺了当年
退市的票，等于幸存者偏差 —— 而这个偏差**不会报错**，只会让回测结果好看。

抓取层还有三个容易静默出错的地方：
1. 两个交易所源端**列名不一致**（沪 ``公司代码``/``暂停上市日期``；
   深 ``证券代码``/``终止上市日期``）；
2. 缓存键必须含「是否含 B 股」开关，否则一次含 B 股的查询会污染后续；
3. **抓取失败不能缓存「空」** —— 否则源端挂一次，当天所有更新都误以为
   「没有退市股」。
"""

from __future__ import annotations

import sys
import types

import pandas as pd
import pytest

from quant1.data import codes as C

# ===========================================================================
# 测试道具
# ===========================================================================


def _fake_akshare(monkeypatch, sh=None, sz=None, sh_exc=None, sz_exc=None, sh_calls=None):
    """往 ``sys.modules`` 塞一个假 akshare。

    Args:
        monkeypatch: pytest 的 monkeypatch。
        sh / sz: 沪 / 深市场返回的 DataFrame。
        sh_exc / sz_exc: 对应市场抛的异常。
        sh_calls: 传入 list 则记录沪市调用次数。
    """
    mod = types.ModuleType("akshare")

    def _sh():
        if sh_calls is not None:
            sh_calls.append(1)
        if sh_exc:
            raise sh_exc
        return sh

    def _sz(symbol=None):  # noqa: ARG001 - 签名对齐
        if sz_exc:
            raise sz_exc
        return sz

    mod.stock_info_sh_delist = _sh
    mod.stock_info_sz_delist = _sz
    monkeypatch.setitem(sys.modules, "akshare", mod)


def _sh_frame(codes, names=None, dates=None, code_col="公司代码", name_col="公司简称", date_col="暂停上市日期"):
    """构造沪市源端形状的表。"""
    n = len(codes)
    return pd.DataFrame(
        {
            code_col: codes,
            name_col: names if names is not None else [f"名{i}" for i in range(n)],
            date_col: dates if dates is not None else ["2020-01-05"] * n,
        }
    )


@pytest.fixture(autouse=True)
def _clear_cache():
    """每个测试前后都清缓存，避免相互污染。"""
    C.clear_delisted_cache()
    yield
    C.clear_delisted_cache()


# ===========================================================================
# 抓取解析
# ===========================================================================


def test_normalizes_both_markets(monkeypatch) -> None:
    """**两市场列名不一致**，都要统一成 ``DelistedInfo``。

    沪：``公司代码``/``公司简称``/``暂停上市日期``
    深：``证券代码``/``证券简称``/``终止上市日期``
    """
    sh = _sh_frame(["600001"], names=["甲公司"], dates=["2020-01-05"])
    sz = pd.DataFrame({"证券代码": ["000002"], "证券简称": ["乙公司"], "终止上市日期": ["2021-06-30"]})
    _fake_akshare(monkeypatch, sh=sh, sz=sz)
    by_code = {i.code: i for i in C.fetch_delisted_codes(use_cache=False)}
    assert by_code["600001"].name == "甲公司"
    assert by_code["600001"].delist_date == "2020-01-05"
    assert by_code["600001"].exchange == "sh"
    assert by_code["000002"].name == "乙公司"
    assert by_code["000002"].delist_date == "2021-06-30"
    assert by_code["000002"].exchange == "sz"


def test_excludes_b_shares_by_default(monkeypatch) -> None:
    """默认剔除 B 股（``900``/``200``）—— 它们不在 A 股面板口径内。"""
    _fake_akshare(monkeypatch, sh=_sh_frame(["600001", "900901"]), sz=pd.DataFrame())
    assert [i.code for i in C.fetch_delisted_codes(use_cache=False)] == ["600001"]


def test_can_include_b_shares(monkeypatch) -> None:
    """显式要求时可以保留 B 股。"""
    _fake_akshare(monkeypatch, sh=_sh_frame(["600001", "900901"]), sz=pd.DataFrame())
    got = C.fetch_delisted_codes(include_b_share=True, use_cache=False)
    assert "900901" in [i.code for i in got]


def test_survives_one_market_failing(monkeypatch) -> None:
    """**单个市场失败不拖垮另一个。**

    沪市偶发超时不该让整个退市名单为空 —— 那会让当天的更新以为什么都不用补，
    而漏掉的正是「回测里缺失的幸存者」。
    """
    sz = pd.DataFrame({"证券代码": ["000002"], "证券简称": ["乙"], "终止上市日期": ["2021-06-30"]})
    _fake_akshare(monkeypatch, sh_exc=TimeoutError("超时"), sz=sz)
    assert [i.code for i in C.fetch_delisted_codes(use_cache=False)] == ["000002"]


def test_both_markets_failing_returns_empty(monkeypatch) -> None:
    """两个源都失败返回空列表，不抛异常（调用方应能继续显示其他信息）。"""
    _fake_akshare(monkeypatch, sh_exc=OSError("x"), sz_exc=OSError("y"))
    assert C.fetch_delisted_codes(use_cache=False) == []


def test_missing_akshare_returns_empty(monkeypatch) -> None:
    """缺 akshare 时返回空列表 + warning，而不是 ``ImportError`` 穿透。"""
    monkeypatch.setitem(sys.modules, "akshare", None)
    assert C.fetch_delisted_codes(use_cache=False) == []


def test_dedupes_codes(monkeypatch) -> None:
    """跨市场重复的代码只保留一条（源端改版时可能重复）。"""
    sh = _sh_frame(["600001"], names=["甲"])
    sz = pd.DataFrame({"证券代码": ["600001"], "证券简称": ["甲重复"], "终止上市日期": ["2020-01-05"]})
    _fake_akshare(monkeypatch, sh=sh, sz=sz)
    assert [i.code for i in C.fetch_delisted_codes(use_cache=False)] == ["600001"]


def test_result_is_sorted(monkeypatch) -> None:
    """结果按代码升序（下游「先补谁」的顺序要确定）。"""
    _fake_akshare(monkeypatch, sh=_sh_frame(["600003", "600001", "600002"]), sz=pd.DataFrame())
    got = [i.code for i in C.fetch_delisted_codes(use_cache=False)]
    assert got == sorted(got)


def test_skips_unparseable_codes(monkeypatch) -> None:
    """非 6 位数字的代码跳过（源端偶尔给 ``None`` / 空串 / 带后缀）。"""
    sh = _sh_frame(["600001", None, "", "abc", "600002.SH"])
    _fake_akshare(monkeypatch, sh=sh, sz=pd.DataFrame())
    # 600002.SH -> 按 '.' 切第一段 -> 600002
    assert [i.code for i in C.fetch_delisted_codes(use_cache=False)] == ["600001", "600002"]


def test_int_code_is_zero_padded(monkeypatch) -> None:
    """源端给 ``int(1)`` 时也要变成 6 位字符串（深市常见）。"""
    _fake_akshare(monkeypatch, sh=_sh_frame([1]), sz=pd.DataFrame())
    assert C.fetch_delisted_codes(use_cache=False)[0].code == "000001"


def test_missing_code_column_is_skipped(monkeypatch, caplog) -> None:
    """源端改版导致缺代码列时记 warning 并跳过，不抛 ``KeyError``。"""
    _fake_akshare(monkeypatch, sh=pd.DataFrame({"x": [1]}), sz=pd.DataFrame())
    with caplog.at_level("WARNING"):
        assert C.fetch_delisted_codes(use_cache=False) == []
    assert "缺列" in caplog.text


def test_empty_frame_is_skipped(monkeypatch) -> None:
    """空表跳过，不产生空记录。"""
    _fake_akshare(monkeypatch, sh=pd.DataFrame(), sz=pd.DataFrame())
    assert C.fetch_delisted_codes(use_cache=False) == []


# ===========================================================================
# 日期规范化
# ===========================================================================


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("2020-01-05", "2020-01-05"),
        (pd.Timestamp("2020-01-05"), "2020-01-05"),
        (None, None),
        (pd.NaT, None),
        ("NaT", None),
        ("--", None),
        ("", None),
    ],
)
def test_date_normalization(raw, expected) -> None:
    """**无法解析时返回 ``None``，不原样保留字符串。**

    原样返回会让缓存里混进 ``"NaT"`` / ``"--"``，下游排序或日期比较时才炸，
    那时已离根因很远。
    """
    assert C._to_date_text(raw) == expected


# ===========================================================================
# 缓存
# ===========================================================================


def test_caches_within_process(monkeypatch) -> None:
    """同进程内第二次调用不再抓 —— 退市名单一天最多变一次，抓一次要 5 秒。"""
    calls: list[int] = []
    _fake_akshare(monkeypatch, sh=_sh_frame(["600001"]), sz=pd.DataFrame(), sh_calls=calls)
    C.fetch_delisted_codes()
    C.fetch_delisted_codes()
    assert len(calls) == 1, "第二次应命中缓存"


def test_cache_keyed_by_b_share_flag(monkeypatch) -> None:
    """**缓存键含 B 股开关。**

    否则先查含 B 股的名单，随后「不含 B 股」的查询会命中错误的缓存，
    把 B 股混进 A 股口径。
    """
    _fake_akshare(monkeypatch, sh=_sh_frame(["600001", "900901"]), sz=pd.DataFrame())
    with_b = C.fetch_delisted_codes(include_b_share=True)
    without_b = C.fetch_delisted_codes(include_b_share=False)
    assert "900901" in [i.code for i in with_b]
    assert "900901" not in [i.code for i in without_b]


def test_bypasses_cache_when_asked(monkeypatch) -> None:
    """``use_cache=False`` 每次都抓。"""
    calls: list[int] = []
    _fake_akshare(monkeypatch, sh=_sh_frame(["600001"]), sz=pd.DataFrame(), sh_calls=calls)
    C.fetch_delisted_codes(use_cache=False)
    C.fetch_delisted_codes(use_cache=False)
    assert len(calls) == 2


def test_failure_is_not_cached(monkeypatch) -> None:
    """**抓取失败不缓存「空」。**

    否则源端挂一次，当天所有更新都会误以为「没有退市股」，而漏掉的正是
    回测里缺失的幸存者。
    """
    state = {"fail": True}

    def _sh():
        if state["fail"]:
            raise OSError("源端挂了")
        return _sh_frame(["600001"])

    mod = types.ModuleType("akshare")
    mod.stock_info_sh_delist = _sh
    mod.stock_info_sz_delist = lambda symbol=None: pd.DataFrame()  # noqa: ARG005
    monkeypatch.setitem(sys.modules, "akshare", mod)

    assert C.fetch_delisted_codes() == []
    state["fail"] = False
    assert [i.code for i in C.fetch_delisted_codes()] == ["600001"]


def test_cache_returns_a_copy(monkeypatch) -> None:
    """缓存返回副本 —— 调用方原地修改不该污染下次结果。"""
    _fake_akshare(monkeypatch, sh=_sh_frame(["600001"]), sz=pd.DataFrame())
    first = C.fetch_delisted_codes()
    first.clear()
    assert len(C.fetch_delisted_codes()) == 1


def test_clear_cache(monkeypatch) -> None:
    """``clear_delisted_cache`` 真的清空。"""
    _fake_akshare(monkeypatch, sh=_sh_frame(["600001"]), sz=pd.DataFrame())
    C.fetch_delisted_codes()
    assert C._DELISTED_CACHE
    C.clear_delisted_cache()
    assert not C._DELISTED_CACHE


# ===========================================================================
# DelistedPool
# ===========================================================================


def test_a_share_prefixes_are_exactly_036() -> None:
    """A 股首位只有 ``0``/``3``/``6``（不含 B 股 ``200``/``900``）。"""
    assert set(C.A_SHARE_PREFIXES) == {"0", "3", "6"}


@pytest.mark.parametrize(
    ("code", "expected"),
    [("600001", True), ("000002", True), ("300750", True), ("900901", False), ("200001", False), ("12345", False), ("", False)],
)
def test_is_a_share(code, expected) -> None:
    """``0``/``3``/``6`` 开头且 6 位才算 A 股。"""
    assert C.DelistedInfo(code=code).is_a_share is expected


def test_a_share_codes_sorted_deduped() -> None:
    """``a_share_codes`` 排序去重，且过滤掉 B 股。"""
    pool = C.DelistedPool(infos=[C.DelistedInfo(code=c) for c in ("600002", "900901", "000001", "600002", "300750")])
    assert pool.a_share_codes == ["000001", "300750", "600002"]


def test_codes_missing_from() -> None:
    """缺口 = 名单里有、库里没有。"""
    from unittest.mock import MagicMock

    con = MagicMock()
    con.execute.return_value.fetchall.return_value = [("600001",), ("000002",)]
    pool = C.DelistedPool(infos=[C.DelistedInfo(code=c) for c in ("600001", "000002", "300750")])
    assert pool.codes_missing_from(con) == ["300750"]


def test_missing_empty_when_all_present() -> None:
    """全部已入库时返回空列表（不是把整份名单当缺口）。"""
    from unittest.mock import MagicMock

    con = MagicMock()
    con.execute.return_value.fetchall.return_value = [("600001",)]
    assert C.DelistedPool(infos=[C.DelistedInfo(code="600001")]).codes_missing_from(con) == []


def test_coverage() -> None:
    """覆盖率报告。"""
    from unittest.mock import MagicMock

    con = MagicMock()
    con.execute.return_value.fetchall.return_value = [("600001",)]
    got = C.DelistedPool(infos=[C.DelistedInfo(code=c) for c in ("600001", "000002")]).coverage(con)
    assert got == {"total": 2, "covered": 1, "missing": 1, "ratio": 0.5}


def test_coverage_empty_pool() -> None:
    """空池的覆盖率是 1.0（没有缺口），不是除零。"""
    from unittest.mock import MagicMock

    got = C.DelistedPool().coverage(MagicMock())
    assert got["total"] == 0 and got["ratio"] == 1.0


def test_pool_len_and_iter() -> None:
    """``len`` 与迭代。"""
    pool = C.DelistedPool(infos=[C.DelistedInfo(code="600001"), C.DelistedInfo(code="000002")])
    assert len(pool) == 2
    assert [i.code for i in pool] == ["600001", "000002"]


def test_to_dict_roundtrip() -> None:
    """``DelistedInfo`` 能 JSON 往返（缓存用）。"""
    info = C.DelistedInfo(code="600001", name="甲", delist_date="2020-01-05", exchange="sh")
    assert C.DelistedInfo.from_dict(info.to_dict()) == info


def test_missing_delisted_codes_uses_pool() -> None:
    """``missing_delisted_codes`` 只是 ``DelistedPool`` 的便捷包装。"""
    from unittest.mock import MagicMock

    con = MagicMock()
    con.execute.return_value.fetchall.return_value = [("600001",)]
    got = C.missing_delisted_codes([C.DelistedInfo(code="600001"), C.DelistedInfo(code="300750")], con=con)
    assert got == ["300750"]


def test_missing_delisted_codes_empty_input() -> None:
    """给空名单直接返回空列表，不查库。"""
    assert C.missing_delisted_codes([]) == []
