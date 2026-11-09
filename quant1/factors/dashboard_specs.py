"""因子看板的**元数据与规格**层。

分开的理由：这一层只回答「有哪些因子、它们是什么、要读哪些原始列」，
不需要任何数据就能回答 —— 所以它能在**取数之前**给用户提示「库里没有
``PEG`` 列，这几个因子这次不会有值」。

``dashboard.py`` 那一层才需要真实数据（算 IC、跑分组回测）。
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from quant1.factors.cross_section import FactorSpec

logger = logging.getLogger(__name__)

#: 所有因子都要的行情列。
#:
#: ``hfq_close`` 也在里面 —— 动量/波动/通道类因子一律走复权价，
#: 不复权会在除权日产生假跳变（实测单日 -30% 的假跌幅）。
BASE_COLUMNS: tuple[str, ...] = ("date", "code", "open", "close", "high", "low", "hfq_open", "hfq_close", "volume")

#: 101 alpha 需要的全部列。
#:
#: **为什么 alpha 要整套列而 zoo 只各要几列**：alpha 是论文公式的逐字翻译，
#: 101 个公式合起来用到 ``open``/``high``/``low``/``volume``/``value``/市值，
#: 没法按公式拆依赖（拆了就要维护 101 条依赖声明，改公式时会漏）。
#:
#: 但**缺任何一列就整批跳过**，不是「算能算的」：面板缺 ``high`` 时算出的
#: ``Alpha#40`` 与别处算的不是同一个东西，却顶着同样的列名 —— 这种差异
#: 极难发现。宁可不给值。
ALPHA_REQUIRED_COLUMNS: tuple[str, ...] = (
    "open",
    "close",
    "high",
    "low",
    "hfq_open",
    "hfq_close",
    "volume",
    "value",
    "outstanding_market",
)

#: 因子类别（UI 分组顺序）。
FACTOR_CATEGORIES: tuple[str, ...] = ("动量", "均线", "通道", "估值", "成长", "质量", "流动性", "量价")

#: 宽表里可直接当因子用的原始列（不需要任何计算）。
RAW_FACTOR_COLUMNS: tuple[str, ...] = (
    "PB",
    "PE",
    "NP_YoY",
    "REV_YoY",
    "ROE_TTM",
    "GPM",
    "CFP",
    "turnover",
    "value",
    "ROA",
    "NPM",
    "DAR",
    "PEG",
    "OCFPS_TTM",
    "EPS_TTM",
    "BVPS",
    "REV_TTM",
    "NP_TTM",
    "outstanding_shares",
    "outstanding_market",
)


@dataclass(frozen=True)
class FactorMeta:
    """因子的**元数据**：类别 / 预期方向 / 数据源依赖。

    为什么单独立一张表而不是塞进 :class:`FactorSpec`：``Spec`` 描述的是
    「怎么算」（kind/period），元数据描述的是「它是什么、从哪来、缺什么
    会没值」。两者生命周期不同 —— 元数据要在**取数之前**就能查到。

    Attributes:
        key: 因子列名，与 :class:`FactorSpec.key` 对应。
        category: 所属类别，取值见 :data:`FACTOR_CATEGORIES`。
        direction: 预期方向，``+1`` 越大越好 / ``-1`` 越小越好 /
            ``0`` 方向不预设（由 IC 检验决定）。
        required: 需要的**原始**列。取数前用它与数据库实际列名比对。
        describe: 一句话说明。
    """

    key: str
    category: str
    direction: int = 0
    required: tuple[str, ...] = ()
    describe: str = ""


#: 18 个手写元数据（带中文描述）。
#:
#: **新增基础因子必须在这里登记** —— ``tests/test_dashboard.py`` 会断言
#: ``default_factor_specs()`` 里的每个 key 都能查到。
FACTOR_META: dict[str, FactorMeta] = {
    m.key: m
    for m in (
        FactorMeta("MV20", "动量", +1, ("close",), "20 日动量（复权收盘价变化率）"),
        FactorMeta("MV60", "动量", +1, ("close",), "60 日动量（复权收盘价变化率）"),
        FactorMeta("ma20", "均线", +1, ("close",), "收盘价 / 20 日均线 偏离度"),
        FactorMeta("bbic", "通道", +1, ("close",), "BBI 多空均线偏离度（3/6/12/24）"),
        FactorMeta("boll_down20", "通道", +1, ("close",), "布林带下轨位置"),
        FactorMeta("PB", "估值", -1, ("PB",), "市净率 —— 越低越好"),
        FactorMeta("PE", "估值", -1, ("PE",), "市盈率 —— 越低越好"),
        FactorMeta("NP_YoY", "成长", +1, ("NP_YoY",), "归母净利润同比增速"),
        FactorMeta("ROE_TTM", "质量", +1, ("ROE_TTM",), "净资产收益率（TTM）"),
        FactorMeta("GPM", "质量", +1, ("GPM",), "销售毛利率"),
        FactorMeta("DAR", "质量", -1, ("DAR",), "资产负债率 —— 越低越稳"),
        FactorMeta("CFP", "质量", +1, ("CFP",), "现金含量（经营现金流 / 每股收益）"),
        FactorMeta("turnover", "流动性", -1, ("turnover",), "换手率"),
        FactorMeta("value", "流动性", -1, ("value",), "成交额"),
        FactorMeta("accrual", "质量", -1, ("OCFPS_TTM", "EPS_TTM"), "应计利润（1 − 现金流/利润），高应计 = 盈利质量差"),
        FactorMeta("asset_turnover", "质量", +1, ("REV_TTM", "BVPS", "outstanding_shares"), "资产周转率（收入 / 净资产）"),
        FactorMeta("amihud20", "流动性", +1, ("close", "value"), "Amihud 非流动性（20 日）"),
        FactorMeta("pvcorr20", "量价", 0, ("close", "volume"), "量价相关性（20 日），方向不预设"),
    )
}


def factor_meta(key: str) -> FactorMeta:
    """查一个因子的元数据；未在 :data:`FACTOR_META` 登记时回退到统一注册表。

    Args:
        key: 因子列名。

    Returns:
        FactorMeta: 先查 :data:`FACTOR_META`（18 个基础因子）；查不到再去
        :mod:`quant1.factors.registry` 查 101 个 alpha 与 zoo 因子；
        两边都没有才返回 ``category="其他"`` 的占位。

    Note:
        两级回退而不是把 101 个 alpha 也塞进 ``FACTOR_META``：后者是手写的、
        带中文描述的元数据表，而 alpha 的类别与公式说明已由注册表从公式本身
        推导出来（见 ``classify_alpha``）。两处各写一份必然分叉。

        zoo 因子走同一条回退路径，但**依赖列不同**：alpha 一律要整套行情列，
        zoo 因子各自只需要少数几列（``vol20`` 只要 ``close``）。用 alpha 的
        依赖表会让每个 zoo 因子都被报成「缺依赖列」，所以这里读注册表里
        登记的 ``required``。
    """
    meta = FACTOR_META.get(key)
    if meta is not None:
        return meta

    from quant1.factors import registry as _registry

    found = _registry.by_name(key)
    if found is None:
        return FactorMeta(key, "其他", 0, (), "")

    if found.alpha_no is not None:
        # alpha 的方向一律取 0（不预设）：它们的 IC 普遍偏弱（最强仅 0.033），
        # 预设方向会让看板把一个未经检验的符号当成先验。
        #
        # ``key`` 保持传入的原值（即列名），**不要换成 ``found.fid``**：
        # 这个字段是 DataFrame 的列名，而 alpha 列仍叫 ``Alpha#40``。
        return FactorMeta(key, found.category, 0, ALPHA_REQUIRED_COLUMNS, found.describe)

    # zoo 因子：方向与依赖列都已在注册表里写死（传统异象有理论符号），
    # 直接用，不再压成 0。
    return FactorMeta(key, found.category, found.direction, found.required, found.describe)


def factor_categories(specs: Iterable[FactorSpec]) -> dict[str, list[str]]:
    """把一组因子按类别分组，供 UI 分节展示。

    Args:
        specs: 因子规格。

    Returns:
        dict[str, list[str]]: ``{类别: [因子名, ...]}``；只含实际出现的类别，
        顺序遵循 :data:`FACTOR_CATEGORIES`（未知类别排在最后）。
    """
    groups: dict[str, list[str]] = {}
    for spec in specs:
        groups.setdefault(factor_meta(spec.key).category, []).append(spec.key)
    known = [c for c in FACTOR_CATEGORIES if c in groups]
    unknown = [c for c in groups if c not in FACTOR_CATEGORIES]
    return {c: groups[c] for c in known + unknown}


def missing_metadata_dependencies(keys: Iterable[str], available_columns: Iterable[str]) -> dict[str, list[str]]:
    """比对因子依赖与实际可用列，报告「哪些因子这次不会有值」。

    这是 :func:`available_factor_specs` 的**前置提示版**：后者只能在算完之后
    说「列不在 df 里」，而本函数在**取数之前**就能告诉用户原因 ——
    例如库里没有 ``PEG`` 列，界面应在勾选框旁边直接标灰，而不是等用户
    点了计算之后发现结果里少一行。

    Args:
        keys: 待检查的因子名。
        available_columns: 数据库 / 数据表现有列名。

    Returns:
        dict[str, list[str]]: ``{因子名: [缺失的列, ...]}``；依赖齐全的因子
        不出现在结果里（空 dict 表示全部可用）。
    """
    have = set(available_columns)
    missing: dict[str, list[str]] = {}
    for key in keys:
        need = [c for c in factor_meta(key).required if c not in have]
        if need:
            missing[key] = need
    return missing


def default_factor_specs(*, include_alphas: bool = False, include_zoo: bool = False) -> tuple[FactorSpec, ...]:
    """看板默认勾选的因子集合（覆盖动量 / 均线 / 通道 / 基本面）。

    Args:
        include_alphas: 为 ``True`` 时追加 101 个 Formulaic Alphas。
            **默认关闭**，两个理由：

            1. **成本**：101 个 alpha 在 200 股 × 500 日上实测 4.3s ——
               而 18 个基础因子只要 0.2s。
            2. **信噪比**：独立脚本实测最强 Alpha#40 的 IC 仅 0.033，无一
               达到 ``|IC| > 0.05``。它们是论文里为 0.6~6.4 天高频交易设计的，
               不是 A 股选股信号。与 18 个基础因子平铺在同一个排名里，会让
               弱信号稀释真正有用的因子。

        include_zoo: 为 ``True`` 时追加 26 个经典因子（价值 / 质量 / 成长 /
            动量 / 波动 / 流动性）。**默认关闭**的理由与 alpha 不同：这批
            因子**确实有用**（EP/BP/动量是经典异象），但默认开会让看板首次
            加载多读一批财务列（``PEG`` / ``NP_TTM`` / ``ROA`` 等），而多数库
            并没有这些列。需要研究时显式开启，或传 ``zoo_factor_specs([...])``
            只取必要的那几个。

    Returns:
        tuple[FactorSpec, ...]: 因子规格元组。
    """
    specs: tuple[FactorSpec, ...] = (
        FactorSpec("MV20", "movement", 20),
        FactorSpec("MV60", "movement", 60),
        FactorSpec("ma20", "ma", 20),
        FactorSpec("bbic", "bbic"),
        FactorSpec("boll_down20", "boll_down", 20),
        FactorSpec("PB", "raw"),
        FactorSpec("PE", "raw"),
        FactorSpec("NP_YoY", "raw"),
        FactorSpec("ROE_TTM", "raw"),
        FactorSpec("GPM", "raw"),
        FactorSpec("DAR", "raw"),
        FactorSpec("CFP", "raw"),
        FactorSpec("turnover", "raw"),
        FactorSpec("value", "raw"),
        # 质量类（杜邦分解 + 应计）：与估值/动量相关性低，是真正独立的信息源。
        FactorSpec("accrual", "accrual"),
        FactorSpec("asset_turnover", "asset_turnover"),
        # 量价背离 / 流动性类：旧因子集完全没有这个维度。
        FactorSpec("amihud20", "amihud", 20),
        FactorSpec("pvcorr20", "pv_corr", 20),
    )
    if include_alphas:
        specs += alpha_factor_specs()
    if include_zoo:
        specs += zoo_factor_specs()
    return specs


def alpha_factor_specs(indices: Sequence[int] | None = None) -> tuple[FactorSpec, ...]:
    """把 101 个 Formulaic Alphas 包装成 :class:`FactorSpec`。

    Args:
        indices: 只取这些论文编号；``None`` 为全部 101 个。

    Returns:
        tuple[FactorSpec, ...]: 每项 ``kind="alpha"`` 且填好 ``alpha_no``。

    Raises:
        ValueError: ``indices`` 里含不在 1~101 范围内的编号。

    Note:
        ``alpha_no`` 单独一个字段而不是从 key 里解析数字：key 是对外的展示名
        （``"Alpha#40"``），改展示名不该连带改变计算；而 alpha_no 是计算身份。
    """
    from quant1.factors.alphas import ALPHA_BODIES

    nums = sorted(ALPHA_BODIES) if indices is None else sorted({int(i) for i in indices})
    bad = [n for n in nums if n not in ALPHA_BODIES]
    if bad:
        raise ValueError(f"未知的 alpha 编号：{bad}（有效范围见 ALPHA_BODIES）")
    return tuple(FactorSpec(f"Alpha#{n}", "alpha", alpha_no=n) for n in nums)


def zoo_factor_specs(names: Sequence[str] | None = None) -> tuple[FactorSpec, ...]:
    """把 :mod:`quant1.factors.calc` 的经典因子包装成 :class:`FactorSpec`。

    Args:
        names: 只取这些 zoo 名；``None`` 为全部。

    Returns:
        tuple[FactorSpec, ...]: 每项 ``kind="zoo"`` 且填好 ``zoo_name``。

    Raises:
        ValueError: ``names`` 里有 ``ZOO_FACTORS`` 不认识的名字。

    Note:
        ``key`` 用 **zoo 名**而不是统一编号（``f120``）：本函数的定位是
        「让这些因子能进看板计算」，而统一编号是注册表的职责。两者混在一起
        会让「改编号」变成「改计算」。需要统一编号时由调用方自己映射。
    """
    from quant1.factors.calc import ZOO_FACTORS

    wanted = sorted(ZOO_FACTORS) if names is None else list(names)
    bad = [n for n in wanted if n not in ZOO_FACTORS]
    if bad:
        raise ValueError(f"未知的 zoo 因子：{bad}（可选：{sorted(ZOO_FACTORS)}）")
    return tuple(FactorSpec(n, "zoo", zoo_name=n) for n in wanted)


def require_period(spec: FactorSpec) -> int:
    """取出因子的滚动窗口，并在缺失时报错。

    ``FactorSpec.period`` 是 ``int | None``（``raw``/``bbic`` 无窗口），而
    所有构造函数的签名都要求 ``int``。直接写 ``int(spec.period)`` 会得到
    ``TypeError: int() argument must be ... NoneType`` —— 报错位置离原因很远。

    Args:
        spec: 带窗口的因子规格。

    Returns:
        int: 滚动窗口长度。

    Raises:
        ValueError: ``spec.period`` 为 ``None``。
    """
    if spec.period is None:
        raise ValueError(f"因子 {spec.key!r}（kind={spec.kind!r}）需要 period，但未提供")
    return int(spec.period)


def spec_columns(specs: Iterable[FactorSpec]) -> list[str]:
    """求出一组因子所需的**原始**列（raw 因子之外的都要读出来）。

    Args:
        specs: 因子规格。

    Returns:
        list[str]: 排序后的列名列表。

    Note:
        zoo 因子的依赖列从注册表取（``FactorDef.required``），不在本函数里
        再抄一份 —— 注册表已经是「这个因子要哪些原始列」的唯一事实来源。
    """
    needed = set(BASE_COLUMNS)
    for spec in specs:
        if spec.kind == "raw":
            needed.add(spec.key)
        elif spec.kind == "accrual":
            needed.update({"OCFPS_TTM", "EPS_TTM"})
        elif spec.kind == "asset_turnover":
            needed.update({"REV_TTM", "BVPS", "outstanding_shares"})
        elif spec.kind == "alpha":
            needed.update(ALPHA_REQUIRED_COLUMNS)
        elif spec.kind == "zoo":
            from quant1.factors import registry as _registry

            name = spec.zoo_name or spec.key
            found = next((f for f in _registry.registry() if f.legacy == name), None)
            if found is not None:
                needed.update(found.required)
            # 价格型 zoo 因子要复权价；``price_column`` 优先 ``hfq_close``，
            # 而它已在 BASE_COLUMNS 里。
        # amihud / pv_corr 只用 BASE_COLUMNS 里的 close/value/volume
    return sorted(needed)


__all__ = [
    "ALPHA_REQUIRED_COLUMNS",
    "BASE_COLUMNS",
    "FACTOR_CATEGORIES",
    "FACTOR_META",
    "RAW_FACTOR_COLUMNS",
    "FactorMeta",
    "alpha_factor_specs",
    "default_factor_specs",
    "factor_categories",
    "factor_meta",
    "missing_metadata_dependencies",
    "require_period",
    "spec_columns",
    "zoo_factor_specs",
]
