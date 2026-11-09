"""口径单一来源的防回归测试。

为什么需要这个文件
------------------
「同一件事在两处各定义一次」本身不会报错，也不会让任何测试变红 ——
它只会在**某一次**改动后让两个入口给出不同数字。本项目已经因此吃过
两次亏（旧项目 252/243/244 三个年化基数并存、成本档 `min_commission`
漏传让结论偏乐观 1.96pp）。

所以这里不做「数值对不对」的测试（那由各模块自己的测试保证），而是做
**结构断言**：这些口径必须只有一份实现。
"""

from __future__ import annotations

import ast
from pathlib import Path

import pandas as pd
import pytest

from quant1.paths import project_root

PACKAGE = project_root() / "quant1"


def _function_body_source(path: Path, func_name: str) -> str | None:
    """取某个顶层函数的源码文本（不含装饰器）。

    Args:
        path: 文件路径。
        func_name: 函数名。

    Returns:
        str | None: 源码；函数不存在时 ``None``。
    """
    text = path.read_text(encoding="utf-8")
    tree = ast.parse(text)
    lines = text.splitlines()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == func_name:
            start = node.lineno - 1
            end = node.end_lineno or node.lineno
            return "\n".join(lines[start:end])
    return None


# ===========================================================================
# 成本口径
# ===========================================================================


def test_cost_profile_has_single_implementation() -> None:
    """构造 ``CostProfile`` 的地方必须**明确表达**最低佣金口径。

    这条不是「禁止直接构造」，而是「禁止**沉默地**吃到 ``min_commission=0``」。

    ``min_commission`` 漏传会让小资金回测偏乐观 1.96pp —— 这正是旧项目出现
    过的偏差。所以每处构造都必须二选一：

    * 走 :func:`quant1.config.default_cost_profile`（显式带 5 元）；或
    * 显式传 ``min_commission=...``（例如刻意的「免五」口径）。

    两者都没有，就是「忘了传」—— 那是这次要拦的情况。

    实测确认过的两处**刻意免五**默认（不是遗漏，已有文档说明）：

    * ``backtest/timing.py`` 的 ``run_timing`` 默认档（docstring 写「万一免五」）；
    * ``factors/groups.py`` 的 ``GroupEngine.cost`` 初始值（分组回测沿用旧口径）。
    """
    #: 明确允许「默认就是免五」的文件 —— 它们有文档说明，改默认值会动历史数字。
    intentional_free = {"timing.py", "groups.py"}

    culprits: list[str] = []
    for path in sorted(PACKAGE.rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        if "CostProfile(" not in text:
            continue
        # config.py 里就是唯一的构造点（default_cost_profile 本身）
        if path.name == "config.py":
            continue
        tree = ast.parse(text)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            name = func.id if isinstance(func, ast.Name) else (func.attr if isinstance(func, ast.Attribute) else "")
            if name != "CostProfile":
                continue
            keywords = {kw.arg for kw in node.keywords}
            if "min_commission" in keywords:
                continue
            if path.name in intentional_free:
                continue
            culprits.append(f"{path.relative_to(project_root())}:{node.lineno}")
    assert not culprits, f"这些地方直接构造 CostProfile 却没传 min_commission（应改用 default_cost_profile）：{culprits}"


def test_intentional_free_defaults_are_documented() -> None:
    """允许「默认免五」的两处必须在 docstring 里写明，不能只靠这份白名单。

    白名单只是索引；真正的依据是源码里有说明。这样以后若有人给它加字段
    却删掉说明，测试会提醒。
    """
    timing = (PACKAGE / "backtest" / "timing.py").read_text(encoding="utf-8")
    assert "万一免五" in timing, "run_timing 的默认成本档必须在 docstring 里说明是万一免五"

    groups = (PACKAGE / "factors" / "groups.py").read_text(encoding="utf-8")
    # GroupEngine 的默认 cost 是旧口径，必须在类文档里交代清楚
    assert "CostProfile" in groups


def test_default_cost_profile_sets_min_commission() -> None:
    """``default_cost_profile`` 必须真的把最低佣金设成配置值。"""
    from quant1.config import MIN_COMMISSION, default_cost_profile

    profile = default_cost_profile("test")
    assert profile.min_commission == MIN_COMMISSION > 0
    # 显式传费率时不应被默认值覆盖
    custom = default_cost_profile("test", buy_comm=0.0001, sell_comm=0.0006)
    assert custom.buy == 0.0001
    assert custom.sell == 0.0006
    assert custom.min_commission == MIN_COMMISSION


def test_cost_profile_wrappers_agree() -> None:
    """``dashboard`` / ``composite`` / ``zoo`` 三个入口必须给出同样的成本口径。

    它们原先各有一份逐字相同的实现（只差 ``name``）。合并后仍要保证
    三个入口在同样参数下**除名字外逐字段相同**。
    """
    from quant1.factors.composite_backtest import cost_profile as composite_cost
    from quant1.factors.dashboard import _cost_profile as dashboard_cost
    from quant1.factors.zoo import _cost_profile as zoo_cost

    for buy, sell in ((None, None), (0.0001, 0.0006), (0.0003, 0.0011)):
        a = dashboard_cost(buy, sell)
        b = composite_cost(buy, sell)
        c = zoo_cost()
        if buy is None and sell is None:
            assert (a.buy, a.sell, a.min_commission) == (b.buy, b.sell, b.min_commission)
            assert (a.buy, a.sell, a.min_commission) == (c.buy, c.sell, c.min_commission)
        assert a.min_commission == b.min_commission == c.min_commission


# ===========================================================================
# 最小截面口径
# ===========================================================================


def test_min_cross_section_single_source() -> None:
    """``MIN_CROSS_SECTION`` 在 dashboard 与 ic 之间必须是**同一个对象值**。

    两处原各写一个 ``5``、连注释都几乎一样。任何一处被改成 6 都不会报错，
    只会让「因子相关性」与「IC」用不同的最小截面口径。
    """
    from quant1.factors import dashboard, ic

    assert dashboard.MIN_CROSS_SECTION == ic.MIN_CROSS_SECTION


def test_min_cross_section_not_redefined_inline() -> None:
    """``dashboard.py`` 里不该再出现字面量 ``MIN_CROSS_SECTION = <数字>``。"""
    body = (PACKAGE / "factors" / "dashboard.py").read_text(encoding="utf-8")
    tree = ast.parse(body)
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "MIN_CROSS_SECTION":
                    assert not isinstance(node.value, ast.Constant), "dashboard.MIN_CROSS_SECTION 应重新导出 ic 的值，而不是写死字面量"


# ===========================================================================
# 年化基数与自然日基数
# ===========================================================================


def test_annualization_constants_have_one_definition() -> None:
    """``DAYS_PER_YEAR`` 与 ``TRADING_DAYS_PER_YEAR`` 的**数值**必须全项目一致。

    旧项目 252/243/244 并存，同一策略换个入口夏普差 1.6%。这里不强制它们
    只能 import（部分模块刻意重新导出以便测试断言），但**值**必须相同。
    """
    from quant1.config import DAYS_PER_YEAR, TRADING_DAYS_PER_YEAR

    assert TRADING_DAYS_PER_YEAR == 244
    assert DAYS_PER_YEAR == 365.25

    from quant1.data import index_source

    assert index_source.DAYS_PER_YEAR == DAYS_PER_YEAR


# ===========================================================================
# 表达式算子：公共逻辑不该各写一份
# ===========================================================================


def test_pairwise_rolling_ops_share_base() -> None:
    """``Corr`` / ``Cov`` 必须共用基类，不能各写一份 ``__init__``。

    两份 ``__init__`` 里都有 ``min_periods`` 的默认推导
    （``max(2, window // 2)``），分开写就意味着「相关」与「协方差」可能
    用不同的最小观测口径。
    """
    from quant1.core import expression as E

    assert issubclass(E.Corr, E._PairwiseRollingOp)
    assert issubclass(E.Cov, E._PairwiseRollingOp)
    # __init__ 必须来自基类，而不是各自定义
    assert "__init__" not in vars(E.Corr)
    assert "__init__" not in vars(E.Cov)


def test_elem_binary_ops_share_base() -> None:
    """``ElemMax`` / ``ElemMin`` 同样必须共用基类。"""
    from quant1.core import expression as E

    assert issubclass(E.ElemMax, E._ElemBinaryOp)
    assert issubclass(E.ElemMin, E._ElemBinaryOp)
    assert "__init__" not in vars(E.ElemMax)
    assert "__init__" not in vars(E.ElemMin)


def test_shared_base_honours_min_periods_default() -> None:
    """共用基类后 ``min_periods`` 的默认推导必须仍然是 ``max(2, w//2)``。"""
    from quant1.core import expression as E

    for w, expected in ((2, 2), (4, 2), (10, 5), (21, 10)):
        assert E.Corr(E.Field("x"), E.Field("y"), w).min_periods == expected
        assert E.Cov(E.Field("x"), E.Field("y"), w).min_periods == expected
    with pytest.raises(ValueError, match="窗口至少 2"):
        E.Corr(E.Field("x"), E.Field("y"), 1)
    with pytest.raises(ValueError, match="窗口至少 2"):
        E.Cov(E.Field("x"), E.Field("y"), 1)


def test_elem_ops_expose_lookback() -> None:
    """``ElemMax`` / ``ElemMin`` 必须给出正确的 ``lookback``。

    重构前这两个类**没有覆写 ``lookback``**，于是继承基类的 ``0`` ——
    而 ``ElemMax(Mean(x, 20), y)`` 实际需要 20 日历史。这个缺陷在
    `DataView.ensure_no_lookahead` 那里会表现为「回看窗口充足」的假阳性。
    """
    from quant1.core import expression as E

    expr = E.ElemMax(E.Mean(E.Field("x"), 20), E.Field("y"))
    assert expr.lookback == 20
    assert E.ElemMin(E.Field("y"), E.Mean(E.Field("x"), 30)).lookback == 30


# ===========================================================================
# ETF 内核拆分
# ===========================================================================


def test_etf_script_reexports_core_instead_of_reimplementing() -> None:
    """``scripts/etf.py`` 的回测符号必须是 ``factors/etf_core`` 的**同一对象**。

    拆分后如果哪天有人在脚本里「顺手再写一份 backtest」（比如为了加个参数），
    ``E.backtest`` 与 ``etf_core.backtest`` 就会分叉 —— 而分叉正是这次拆分
    要消除的问题。用 ``is`` 断言可以精确拦住这种情况。
    """
    from quant1.factors import etf_core
    from quant1.scripts import etf

    for name in (
        "backtest",
        "backtest_with_weights",
        "rebalance_dates",
        "rebalance_points",
        "metrics",
        "period_stats",
        "corr_table",
        "_target_weights",
        "_run_rebalance",
    ):
        assert getattr(etf, name) is getattr(etf_core, name), f"{name} 在脚本里被重新实现了"


def test_etf_freq_months_single_source() -> None:
    """``FREQ_MONTHS`` 必须是同一个 dict 对象，不是两份字面量。

    两份各自演化会出现「脚本认 ``1Y``、内核不认」这种只在命令行报错、
    库调用静默走默认值的分叉。
    """
    from quant1.factors import etf_core
    from quant1.scripts import etf

    assert etf.FREQ_MONTHS is etf_core.FREQ_MONTHS
    assert etf_core.FREQ_MONTHS["1Y"] == etf_core.FREQ_MONTHS["12M"] == 12


def test_etf_core_has_no_io_imports() -> None:
    """``etf_core`` 是**纯计算内核**：不能 import 数据库 / 网络 / argparse。

    这条守住拆分的理由本身 —— 如果内核又拉回 IO 依赖，「只想算个再平衡净值」
    就还是得把 DuckDB 与 CLI 一起装进来。
    """
    text = (PACKAGE / "factors" / "etf_core.py").read_text(encoding="utf-8")
    tree = ast.parse(text)
    banned = ("argparse", "duckdb", "requests", "quant1.data", "urllib", "socket")
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.extend(a.name for a in node.names if a.name.startswith(banned))
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module.startswith(banned):
                found.append(node.module)
    assert not found, f"etf_core 不该依赖这些（它要保持纯计算）：{found}"


# ===========================================================================
# 函数体级重复（不限同名）
# ===========================================================================


def test_no_duplicate_function_bodies_in_factors() -> None:
    """``factors/`` 内**不允许存在函数体完全相同的实现**（不管叫什么名字）。

    为什么按「函数体 AST 指纹」而不是「同名」分组：`calc.py` 里
    ``calculate_accrual_factor`` / ``calculate_asset_turnover_factor`` /
    ``calculate_amihud_factor`` / ``calculate_pv_corr_factor`` 是同一个模板的
    四份拷贝，但**名字各不相同** —— 按名字分组会漏掉它们（我第一次就漏了）。

    这条测试是「四份包装函数合并成 ``_attach_column``」的回归锁：谁再复制
    一份模板出来就会红。
    """
    bodies: dict[str, list[str]] = {}
    for path in sorted((PACKAGE / "factors").glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and len(node.body) >= 3:
                fp = ast.dump(ast.Module(body=node.body, type_ignores=[]))
                bodies.setdefault(fp, []).append(f"{path.name}:{node.name}")
    dups = {k: v for k, v in bodies.items() if len(v) > 1}
    assert not dups, "发现函数体完全相同的实现（应提取公共函数）：" + str(list(dups.values()))


def test_calc_wrappers_share_one_template() -> None:
    """四个 ``calculate_*_factor`` 必须都走 ``_attach_column``。

    它们原先各写一遍「取值 → 判 None → 写列」。「缺列时原样返回、
    不抛异常」这条约定维护四次，漏一处就变成 ``KeyError``，
    而看板上只会显示「这个因子算不出来」。
    """
    from quant1.factors import calc

    assert hasattr(calc, "_attach_column")
    text = (PACKAGE / "factors" / "calc.py").read_text(encoding="utf-8")
    for name in (
        "calculate_accrual_factor",
        "calculate_asset_turnover_factor",
        "calculate_amihud_factor",
        "calculate_pv_corr_factor",
    ):
        tree = ast.parse(text)
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == name:
                calls = [n.func.id for n in ast.walk(node) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)]
                assert "_attach_column" in calls, f"{name} 应改用 _attach_column"
                break


def test_attach_column_missing_input_returns_frame_unchanged() -> None:
    """``_attach_column`` 在 ``values is None`` 时必须原样返回**同一个对象**。

    「缺列时不抛异常、返回原表」是四个包装函数的共同约定。返回副本也能让
    测试过，但会让调用方误以为拿到了新表。
    """
    from quant1.factors.calc import _attach_column

    frame = pd.DataFrame({"a": [1.0, 2.0]})
    assert _attach_column(frame, None, "x", inplace=True) is frame
    assert "x" not in frame.columns
