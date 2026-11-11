"""因子总数与 ETF 价格口径（分红 / 拆股）的事实锁定。

两个问题各自对应一组断言：

1. **项目有几个因子** —— `registry` 是唯一权威，160 个；
2. **ETF 回测含不含分红** —— **不含**。`price_fix` 只修拆股/份额折算，
   库里也没有任何分红字段。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant1.paths import project_root

PACKAGE = project_root() / "quant1"


# ===========================================================================
# 因子总数
# ===========================================================================


def test_registry_is_the_single_authority_with_160_factors() -> None:
    """`registry()` 返回 **160** 个因子，三个来源之和必须相等。

    这条锁住「36 + alpha 101 + 动物园 23」其实是**同一个注册表的三部分**，
    不是三套并行系统。任何一处增删都会让这条红。
    """
    from collections import Counter

    from quant1.factors import registry

    factors = registry.registry()
    assert len(factors) == 160, f"registry 应有 160 个因子，实际 {len(factors)}"
    by_source = Counter(f.source for f in factors)
    assert by_source["builtin"] == 36
    assert by_source["formula"] == 101
    assert by_source["zoo"] == 23
    assert sum(by_source.values()) == len(factors)


def test_registry_ids_are_contiguous_and_unique() -> None:
    """编号必须是 ``f1``~``f160`` 连续且不重复 —— 下游按编号引用。"""
    from quant1.factors import registry

    factors = registry.registry()
    ids = [f.fid for f in factors]
    assert len(set(ids)) == len(ids), "编号有重复"
    assert ids == [f"f{i}" for i in range(1, len(ids) + 1)], "编号应连续"


def test_alpha_count_matches_alpha_bodies() -> None:
    """registry 的 ``formula`` 数量必须等于 `ALPHA_BODIES`（101）。

    两者分属 `registry.py` 与 `alphas.py`，靠 `_alpha_defs()` 桥接。
    若哪天加了一个 alpha 但没进 registry，这条会红。
    """
    from quant1.factors import alphas, registry

    n_formula = sum(1 for f in registry.registry() if f.source == "formula")
    assert n_formula == len(alphas.ALPHA_BODIES) == 101


def test_every_registry_factor_has_category_and_direction() -> None:
    """每个因子都必须有类别与方向 —— 缺了就无法做依赖体检与方向校正。"""
    from quant1.factors import registry

    for f in registry.registry():
        assert f.category, f"{f.fid} 缺 category"
        assert f.direction in (-1, 0, 1), f"{f.fid} direction 非法：{f.direction}"


def test_known_zoo_specs_superset_is_documented() -> None:
    """`zoo_factor_specs()` 比 registry 的 zoo 部分**多 3 个派生量**。

    这不是 bug，但必须被记录 —— 否则会误以为「动物园有 26 个」或「只有 23 个」。
    多出来的 3 个是由 ``close`` 直接算出的派生量，不需要额外原始列，
    所以没进 registry 的「原始因子」清单。
    """
    from quant1.factors import dashboard_specs, registry

    reg_zoo = {f.legacy for f in registry.registry() if f.source == "zoo"}
    spec_zoo = {s.zoo_name for s in dashboard_specs.zoo_factor_specs() if s.zoo_name}
    assert reg_zoo.issubset(spec_zoo), "registry 的 zoo 应是 specs 的子集"
    extra = spec_zoo - reg_zoo
    assert extra == {"rng20", "vol20", "vol60"}, f"多出来的派生量应恰好是这 3 个，实际 {extra}"


def test_dropped_duplicates_recorded() -> None:
    """已知重复因子必须被显式记录，而不是悄悄消失。"""
    from quant1.factors import registry

    assert registry.DROPPED_DUPLICATES == {"rev_1m": "mom20"}


# ===========================================================================
# 统一的元数据层（三种来源共用一套 FactorDef）
# ===========================================================================


def test_all_160_factors_have_complete_metadata() -> None:
    """**三种来源的元数据必须全部齐备** —— 这是「统一风格」的实际含义。

    统一不是「放一个文件」，而是 builtin / formula / zoo 三种不同表示
    （Expression 对象 / 源码字符串 / Python 函数）都能被同一套 `FactorDef`
    描述。若某个新加因子漏了 `category` 或 `required`，依赖体检就会静默漏掉它。
    """
    from quant1.factors import registry

    fields = ("fid", "legacy", "category", "direction", "describe", "source", "required")
    for factor in registry.registry():
        for name in fields:
            value = getattr(factor, name, None)
            assert value not in (None, "", ()), f"{factor.fid}（{factor.source}）的 {name} 为空"


def test_required_columns_are_populated_for_every_factor() -> None:
    """``required`` 一个都不能空 —— 它是依赖体检的唯一依据。

    空 ``required`` 会让依赖体检报告「依赖齐全」，而实际缺列时一行都算不出来
    （旧项目踩过：alpha 与 builtin 的 required 是空元组，119 个因子全被报成「齐全」）。
    """
    from quant1.factors import registry

    empty = [f.fid for f in registry.registry() if not f.required]
    assert not empty, f"这些因子的 required 为空：{empty[:10]}"


def test_three_sources_use_three_distinct_mechanisms() -> None:
    """三种来源的**执行机制确实不同** —— 这是「不该合并文件」的技术依据。

    这条测试的意义在于：如果哪天有人真把三者合并成一种表示，这里会红，
    提醒重新评估「宽表 vs 长表」「字符串 vs 对象 vs 函数」的取舍。
    """
    # builtin：Expression 对象
    from quant1.core.expression import Expression
    from quant1.factors import alphas, calc, library

    assert isinstance(library.FACTORS["mom5"], Expression)
    # formula：源码字符串
    assert isinstance(alphas.ALPHA_BODIES[3], str)
    assert "rank" in alphas.ALPHA_BODIES[3]
    # zoo：Python 函数
    assert callable(calc.ZOO_FACTORS["BP"])
    assert not isinstance(calc.ZOO_FACTORS["BP"], str)


def test_unification_is_documented() -> None:
    """「为什么不合并成一个文件」必须有文档，不能只在对话里说过。

    全项目只有 ``README.md`` 与 ``HISTORY.md`` 两个 Markdown，所以这段论证
    落在 ``HISTORY.md`` 的 3.4 节。
    """
    doc = (project_root() / "HISTORY.md").read_text(encoding="utf-8")
    for needle in ("registry", "宽表", "字符串", "长表", "2,200"):
        assert needle in doc, f"文档缺关键论证：{needle}"


# ===========================================================================
# ETF 价格口径：拆股 vs 分红
# ===========================================================================


def test_etf_table_has_no_dividend_column() -> None:
    """**库表里没有任何分红字段** —— 这是「回测不含分红」的根源。

    有分红数据才可能做真正的前复权。这里直接查 DDL 级事实：如果哪天加了
    分红列，这条会红，提醒去更新 `price_fix` 与文档。
    """
    from quant1.data.database import connect

    try:
        con = connect(None, read_only=True)
        cols = [r[0] for r in con.execute("DESCRIBE etf_data").fetchall()]
    except Exception as exc:  # noqa: BLE001 - 库不可用时跳过
        pytest.skip(f"数据库不可用：{exc}")
    lowered = {c.lower() for c in cols}
    for banned in ("dividend", "cash_div", "div_yield", "ex_dividend_date", "div"):
        assert banned not in lowered, f"etf_data 出现了分红字段 {banned}，应更新 price_fix 与文档"


def test_hfq_columns_are_empty_in_db() -> None:
    """**库里 `hfq_close` 覆盖率 0%** —— 回测靠 `adjust_panel` 现算。

    这条是理解整个价格口径的前提：新浪不给 ETF 复权价，所以
    `quant1.data.price_fix` 是必需的，不是可选的。
    """
    from quant1.data.database import connect

    try:
        con = connect(None, read_only=True)
        row = con.execute("SELECT count(*) total, count(hfq_close) non_null FROM etf_data").fetchone()
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"数据库不可用：{exc}")
    total, non_null = int(row[0]), int(row[1])
    if total == 0:
        pytest.skip("etf_data 为空")
    assert non_null == 0, f"hline hfq_close 应该全空（实测 {non_null}/{total} 有值），口径可能已变"


def test_adjust_panel_only_fixes_splits_not_dividends() -> None:
    """**`adjust_panel` 只修拆股，分红一分不补** —— 用合成数据证明。

    构造两只标的：A 有 1:10 拆分，B 只有 3% 分红式下跌（在 15% 阈值下，
    且不是整数比，所以**不该**被当成拆分裂）。断言：

    * A 被修（年化从 −90% 左右拉回 0）；
    * B **完全不动** —— 如果哪天有人给 price_fix 加了分红逻辑，这条会红。
    """
    from quant1.data.price_fix import adjust_panel

    dates = pd.bdate_range("2020-01-01", periods=200)
    # A：前 100 天 20 元，后 100 天 2 元（1:10 拆分）
    a_close = np.concatenate([np.full(100, 20.0), np.full(100, 2.0)])
    # B：一次性 −3% 的除息式下跌（比值 0.97，非整数、不到 15% 阈值）
    b_close = np.concatenate([np.full(100, 10.0), np.full(100, 9.7)])

    frame = pd.concat(
        [
            pd.DataFrame({"date": dates, "code": "A", "close": a_close, "open": a_close, "high": a_close, "low": a_close}),
            pd.DataFrame({"date": dates, "code": "B", "close": b_close, "open": b_close, "high": b_close, "low": b_close}),
        ],
        ignore_index=True,
    )
    out = adjust_panel(frame)
    a_hfq = out.loc[out["code"] == "A", "hfq_close"].to_numpy()
    b_hfq = out.loc[out["code"] == "B", "hfq_close"].to_numpy()

    # A 被修：修复后全段应无 10 倍跳变
    a_ratio = float(np.nanmax(a_hfq) / np.nanmin(a_hfq))
    assert a_ratio == pytest.approx(1.0, abs=1e-9), "A 的拆分应被拉平"
    # B 原样：−3% 不是拆分，不该被改
    np.testing.assert_array_equal(b_hfq, b_close, err_msg="B 没有拆分，不该被任何修改")
    assert not np.allclose(b_hfq[:100], b_hfq[100:]), "B 的除息式下跌应被保留（即没修分红）"


def test_split_detection_threshold_excludes_dividend_sized_drops() -> None:
    """15% 阈值意味着**分红级下跌（1%~5%）永远不会被当作拆分**。

    这是「分红没被处理」的机制解释：`detect_splits` 只抓 >15% 的跳变，
    而分红通常只有 1~5%，根本进不了检测范围。
    """
    from quant1.data.price_fix import SPLIT_THRESHOLD, detect_splits

    assert SPLIT_THRESHOLD == 0.15
    dates = pd.bdate_range("2020-01-01", periods=100)
    # 模拟 4% 分红除息
    prices = pd.Series(np.concatenate([np.full(50, 10.0), np.full(50, 9.6)]), index=dates)
    assert detect_splits(prices) == [], "4% 除息不该被识别为拆分"


def test_large_drop_beyond_25pct_counts_as_split_regardless_of_ratio() -> None:
    """超过 25% 的跳变**无条件**视为份额调整（A 股 ETF 单日最多 20%）。"""
    from quant1.data.price_fix import detect_splits

    dates = pd.bdate_range("2020-01-01", periods=50)
    # −34% 跳变，比值 0.66 不在白名单上，但幅度超 25%
    prices = pd.Series(np.concatenate([np.full(25, 3.0), np.full(25, 1.98)]), index=dates)
    got = detect_splits(prices)
    assert len(got) == 1, "超过 25% 的跳变应被识别"
    assert got[0][1] == pytest.approx(0.66, abs=0.01)


# ===========================================================================
# 文档存在性
# ===========================================================================


def test_price_basis_is_documented() -> None:
    """价格口径的缺口必须有文档，不能只活在代码注释里。"""
    doc = (project_root() / "HISTORY.md").read_text(encoding="utf-8")
    for needle in ("157", "分红", "hfq_close", "覆盖率", "拆股"):
        assert needle in doc, f"文档缺关键事实：{needle}"
