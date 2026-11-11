"""因子注册表 —— 全局唯一编号 + 分类 + 方向。

从旧项目 ``factors/registry.py``（589 行）迁移。

编号规则
--------
**``f{序号}`` 是对外唯一的因子名，编号只追加不重排。** 一旦某个因子拿到
``f42``，它永远是 ``f42`` —— 重排会让所有历史回测、缓存、报告里的引用
全部指向错误的因子。

三个来源按固定顺序接续编号：

1. ``builtin`` —— :data:`quant1.factors.library.FACTORS` 里的 36 个基础因子
2. ``formula`` —— 101 个公式 alpha（``Alpha#1``...``Alpha#101``）
3. ``zoo`` —— 传统异象因子（:data:`ZOO_SPECS`）

旧项目的教训
------------
1. **编号不能按常量硬算。** 旧实现按「18 / 101」这两个常量续接编号，但公式
   文件缺失时 alpha 会整体消失，此时 zoo 必须紧接在 builtin 后面编号 ——
   否则会出现 ``f120`` 前面只有 18 个因子的空洞，而编号连续性测试直接红。
   新实现按**已构建出的实际条数**续接。

2. **别名不占新编号。** ``ROE`` 与 ``ROE_TTM`` 算的是同一个东西，只登记
   别名（:data:`ALIASES`），不占新编号。返回 ``by_name("ROE")`` 时返回
   **被指向的那一条** —— 返回独立的一条会让「同一因子」重新分裂。

3. **重复因子要删除而不是改名。** ``rev_1m`` 与 ``-ret20`` 逐位相同，而
   ``ret20`` 本身映射到 ``f1``。改名会让报告里出现两行主键相同、IC 互为
   相反数的记录（实测两者参数完全一致），下游按主键读会随机取到一行。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import pandas as pd

logger = logging.getLogger(__name__)

#: 编号前缀。
ID_PREFIX = "f"

#: 类别顺序（决定 :func:`summary` 与排序键里的类别次序）。
CATEGORY_ORDER: tuple[str, ...] = (
    "动量",
    "反转",
    "通道",
    "形态",
    "量价",
    "波动",
    "流动性",
    "估值",
    "成长",
    "质量",
    "行业中性",
)

#: zoo 名字 -> **既有因子的旧名**。这些名字与既有因子算的是同一个东西，
#: 只登记别名，不占新编号。
#:
#: **必须映射到「旧名」而不是「编号」。** 旧项目用 ``{"ROE": "f9"}`` 这种
#: 编号映射，一旦 builtin 因子的顺序变了（新项目把因子库换成了 33 个量价
#: 因子），``f9`` 就变成了完全不相干的东西 —— 实测 ``ROE`` 被指到
#: ``boll_down20``（通道类），语义完全错位。
#:
#: 用旧名映射后，即使编号漂移，只要那个因子还在注册表里就能正确解析；
#: 不在了就返回 ``None``（而不是指到错误的因子上）。
ALIASES: dict[str, str] = {
    # 名字 -> 被指向的因子旧名
    "ROE": "ROE_TTM",
    "CFP_raw": "CFP",
    "log_value": "log_mv",
    "ret20": "mom20",
    "ret60": "mom60",
}

#: 库里的历史行属于**重复因子**，迁移时应当删除而不是改名。
#: 值同样用「旧名」而不是编号 —— 理由见 :data:`ALIASES`。
DROPPED_DUPLICATES: dict[str, str] = {"rev_1m": "mom20"}

#: 每个基础因子的方向（``+1`` 越大越好 / ``-1`` 越小越好 / ``0`` 不预设）。
#: 来自 :data:`quant1.factors.library.DEFAULT_SIGNS`，缺失的按 ``+1``。
_BUILTIN_DIRECTION: dict[str, int] = {}

#: 需要哪些原始列的说明（zoo 因子用）。
ZOO_SPECS: tuple[tuple[str, str, int, tuple[str, ...], str], ...] = (
    # ---------- 估值 ----------
    ("EP", "估值", +1, ("PE",), "盈利收益率 1/PE（仅 PE>0 的样本）"),
    ("BP", "估值", +1, ("PB",), "账面市值比 1/PB（仅 PB>0 的样本）"),
    ("SP", "估值", +1, ("REV_TTM", "outstanding_market"), "营收市值比 REV_TTM / 总市值"),
    ("PEG_inv", "估值", +1, ("PEG",), "PEG 倒数 1/PEG（仅 PEG>0 的样本）"),
    ("OCF_yield", "估值", +1, ("OCFPS_TTM", "close"), "现金流收益率 每股经营现金流 / 原始价"),
    # ---------- 质量 ----------
    ("ROA", "质量", +1, ("ROA",), "总资产收益率"),
    ("NPM", "质量", +1, ("NPM",), "销售净利率"),
    ("OCF_to_NP", "质量", +1, ("OCFPS_TTM", "outstanding_shares", "NP_TTM"), "经营现金流 / 净利润（盈利质量）"),
    # ---------- 成长 ----------
    ("REV_YoY", "成长", +1, ("REV_YoY",), "营业收入同比增速"),
    ("NP_YoY_accel", "成长", +1, ("NP_YoY",), "净利润同比增速的 250 日变化（成长加速度）"),
    # ---------- 动量 / 反转 ----------
    ("ret5", "动量", +1, ("close",), "5 日动量"),
    ("ret10", "动量", +1, ("close",), "10 日动量"),
    ("ret120", "动量", +1, ("close",), "120 日动量"),
    ("ret250", "动量", +1, ("close",), "250 日动量"),
    ("mom_2_12", "动量", +1, ("close",), "2-12 月动量（ret250 - ret20，跳过最近一个月）"),
    ("dist_high250", "通道", +1, ("close",), "距 52 周高点 当前价 / 过去 250 日最高价"),
    ("dist_low250", "通道", +1, ("close",), "距 52 周低点 当前价 / 过去 250 日最低价"),
    # ---------- 波动 ----------
    #
    # **vol20 / vol60 不在这里** —— builtin 因子库已有同名同义因子
    # （``f24``/``f25``）。旧项目把它们列了两次，导致 ``legacy`` 重复，
    # ``by_name("vol20")`` 会返回先遇到的那一条（builtin），zoo 那条永远
    # 查不到，白占一个编号。
    ("vol250", "波动", -1, ("close",), "250 日已实现波动"),
    ("skew60", "波动", 0, ("close",), "60 日收益偏度（方向不预设）"),
    ("maxdd250", "波动", +1, ("close",), "250 日窗口内最大回撤（负数，越接近 0 越好）"),
    # ---------- 流动性 ----------
    ("turnover_ma20", "流动性", -1, ("turnover",), "换手率 20 日均值"),
    ("log_mv", "流动性", -1, ("outstanding_market",), "对数总市值 log1p(总市值)"),
    ("turnover_chg", "流动性", -1, ("turnover",), "换手率相对 250 日均值的变化率"),
    #
    # ---------- 已验证不编号的 6 个候选（重要，别再重做）----------
    #
    # 用 high/low/outstanding_shares 等既有因子从未用过的原始列构造，理论上
    # 应该是新信息源。实测全部未达门槛，**故意不占 f 编号**：
    #
    #   rng20       IC -0.0722  ICIR -0.378   与 vol20 秩相关 **0.903**！
    #               对 vol20 正交化后 IC 只剩 -0.0292 / ICIR -0.272
    #               （|ICIR| < 0.3 门槛），分年度保留率 7%~248% —— 残差是噪声。
    #   rng_chg20   IC -0.0144  ICIR -0.157
    #   gap20       IC +0.0177  ICIR +0.221
    #   intrabar20  IC -0.0137  ICIR -0.106
    #   shares_chg  IC -0.0060  ICIR -0.064
    #   hl_corr20   IC +0.0276  ICIR +0.254
    #
    # **结论**：日内振幅与收盘价波动在 A 股是**同一个风险因子的不同测量**。
    # 波动率就是波动率，换个算法不产生新 alpha。
)


@dataclass(frozen=True)
class FactorDef:
    """注册表里的一行。

    Attributes:
        fid: 全局唯一编号，也就是**对外唯一的因子名**，如 ``"f1"`` / ``"f19"``。
        legacy: 旧名（``"mom20"`` / ``"Alpha#1"`` / ``"vol20"``），只为兼容旧数据与日志。
        category: 类别，取值见 :data:`CATEGORY_ORDER`。
        direction: 预期方向 ``+1`` / ``-1`` / ``0``（不预设）。
        describe: 一句话说明。
        source: 来源 ``"builtin"`` / ``"formula"`` / ``"zoo"``。
        alpha_no: alpha 的论文编号；非 alpha 为 ``None``。
        basis: 分类依据（formula 才有），便于复核。
        required: 计算所需的**原始列**。空元组表示「未知」。
    """

    fid: str
    legacy: str
    category: str
    direction: int
    describe: str
    source: str
    alpha_no: int | None = None
    basis: str = ""
    required: tuple[str, ...] = ()

    @property
    def sort_key(self) -> tuple[int, int]:
        """排序键：先按类别在 :data:`CATEGORY_ORDER` 里的次序，再按序号。"""
        try:
            rank = CATEGORY_ORDER.index(self.category)
        except ValueError:
            rank = len(CATEGORY_ORDER)
        return (rank, fid_number(self.fid))


def fid(n: int) -> str:
    """把序号格式化成 ``f12`` 形式的编号（不补零）。"""
    return f"{ID_PREFIX}{n}"


def fid_number(fid_text: str) -> int:
    """从编号里取出序号；不是本项目编号格式时返回一个极大的数（排到末尾）。

    Args:
        fid_text: ``"f12"`` / ``"F12"`` / ``"factor12"`` / 任意字符串。

    Returns:
        int: 序号；解析不出来时 ``10**9``。

    Note:
        **返回极大值而不是抛异常或 0。** 排序键里混进一个外来字符串时，
        正确的行为是「排不准的排到最后」，而不是让整份表崩掉，
        更不能把它排到第一条（``0`` 会那样）。
    """
    text = str(fid_text).strip().lower()
    if text.startswith("factor"):
        text = ID_PREFIX + text[len("factor") :]
    if text.startswith(ID_PREFIX):
        rest = text[len(ID_PREFIX) :]
        if rest.isdigit():
            return int(rest)
    # 纯数字也接受
    if text.isdigit():
        return int(text)
    return 10**9


#: builtin 因子的公式里出现哪些原始列名，就依赖哪些列。
#:
#: 为什么从公式文本推断而不是手写一张表：builtin 的 ``describe`` 就是公式
#: 体（``std(((hfq_close / delay(hfq_close, 1)) - 1), 20)``），列名已经写在
#: 里面了。再抄一份依赖表必然分叉 —— 改公式忘了改表，这个因子就会被报成
#: 「依赖齐全」而实际算不出来。
_BUILTIN_COLUMN_TOKENS: tuple[str, ...] = (
    "hfq_close",
    "hfq_open",
    "hfq_high",
    "hfq_low",
    "close",
    "open",
    "high",
    "low",
    "volume",
    "value",
    "turnover",
    "outstanding_market",
    "outstanding_shares",
    "PB",
    "PE",
    "NP_YoY",
    "REV_YoY",
    "ROE_TTM",
    "GPM",
    "NPM",
    "DAR",
    "CFP",
    "ROA",
    "EPS_TTM",
    "OCFPS_TTM",
    "BVPS",
    "REV_TTM",
    "NP_TTM",
)


#: 101 alpha 需要的全部原始列（见 ``builtin_required`` 的同名说明）。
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


def builtin_required(formula: str, name: str | None = None) -> tuple[str, ...]:
    """推断 builtin 因子依赖哪些原始列。

    Args:
        formula: 公式体（兜底扫描用）。
        name: 因子名。给出时优先读取表达式树的 :attr:`Expression.dependencies`。

    Returns:
        tuple[str, ...]: 依赖的原始列名（按字母序）。

    Note:
        **优先走表达式树，字符串扫描只做兜底。** 公式文本扫描会漏掉
        ``Field("SomeNewColumn")`` 这类新列，也会把说明文字里的词误判成依赖；
        表达式树是编译期信息，改公式时自动同步。

        ``close`` 会匹配到 ``hfq_close`` 里，所以兜底扫描先查 ``hfq_*`` 再查
        裸名，且同一个词根只算一次 —— 否则每个用 ``hfq_close`` 的因子都会被
        额外报成依赖 ``close``，而 ``missing_metadata_dependencies`` 会对一个
        其实不存在的缺失反复告警。
    """
    if name is not None:
        try:
            from quant1.factors import library as lib

            deps = tuple(sorted(str(d) for d in lib.get(name).dependencies))
        except Exception:  # noqa: BLE001 - 依赖推断失败时退回公式扫描
            deps = ()
        if deps:
            return deps

    found: list[str] = []
    remaining = formula
    for token in _BUILTIN_COLUMN_TOKENS:
        if token in remaining:
            found.append(token)
            # 把这个 token 从待查文本里挖掉，避免 ``close`` 命中 ``hfq_close``。
            remaining = remaining.replace(token, "@@SEEN@@")
    return tuple(sorted(found))


def _builtin_defs() -> list[FactorDef]:
    """从 :mod:`quant1.factors.library` 构造基础因子定义。"""
    from quant1.factors import library as lib

    out: list[FactorDef] = []
    for i, name in enumerate(lib.FACTORS, 1):
        category = _category_of(name)
        direction = int(lib.DEFAULT_SIGNS.get(name, 1.0)) if lib.DEFAULT_SIGNS else 1
        out.append(
            FactorDef(
                fid=fid(i),
                legacy=name,
                category=category,
                direction=direction if direction in (-1, 0, 1) else 0,
                describe=_describe(name),
                source="builtin",
                # 依赖列优先从表达式树读取，公式文本扫描兜底 —— 改公式时自动同步。
                required=builtin_required(_describe(name), name=name),
            )
        )
    return out


def _describe(name: str) -> str:
    """生成因子的可读公式说明。

    Args:
        name: 因子名。

    Returns:
        str: 公式文本（如 ``"((hfq_close / delay(hfq_close, 20)) - 1)"``）。

    Note:
        旧项目直接存 ``FACTORS[name]``（一个 ``Expression`` 对象），
        ``to_frame()`` 里打印出来是 ``<Delay>`` 这种无法阅读的东西。
        ``Expression.to_string()`` 是为此新增的。
    """
    from quant1.factors import library as lib

    try:
        return lib.get(name).to_string()
    except Exception:  # noqa: BLE001 - 说明文本不该让注册表构建失败
        expr = lib.FACTORS.get(name)
        return str(expr)


def _category_of(name: str) -> str:
    """查因子属于哪个类别；找不到归到「量价」。"""
    from quant1.factors import library as lib

    for category, members in lib.CATEGORIES.items():
        if name in members:
            return category if category in CATEGORY_ORDER else "量价"
    return "量价"


def _alpha_defs(start_index: int) -> list[FactorDef]:
    """把 101 个公式 alpha 追加到注册表。"""
    from quant1.factors.alphas import alpha_body, alpha_numbers

    out: list[FactorDef] = []
    for i, num in enumerate(alpha_numbers(), start_index + 1):
        body = alpha_body(num)
        category, basis = classify_alpha(body)
        out.append(
            FactorDef(
                fid=fid(i),
                legacy=f"Alpha#{num}",
                category=category,
                # alpha 的方向由 IC 检验决定，不预设
                direction=0,
                describe=body.replace("\n", " ")[:120],
                source="formula",
                alpha_no=num,
                basis=basis,
                # alpha 公式合起来用到整套行情列，**无法按公式拆依赖**：
                # 拆了就要维护 101 条依赖声明，改公式时必漏。空元组会让
                # ``missing_metadata_dependencies`` 把全部 alpha 报成「依赖齐全」，
                # 而它们实际缺 high/low 时一行都算不出来。
                required=ALPHA_REQUIRED_COLUMNS,
            )
        )
    return out


def _zoo_defs(start_index: int) -> list[FactorDef]:
    """把 zoo 因子追加到注册表。"""
    return [
        FactorDef(
            fid=fid(start_index + i),
            legacy=name,
            category=cat,
            direction=direction,
            describe=describe,
            source="zoo",
            required=required,
        )
        for i, (name, cat, direction, required, describe) in enumerate(ZOO_SPECS, 1)
    ]


def classify_alpha(formula: str) -> tuple[str, str]:
    """按公式用到的输入特征给 alpha 归类。

    Args:
        formula: 公式体。

    Returns:
        tuple: ``(类别, 依据)``。依据是一句可复核的理由。

    Note:
        判定顺序**从具体到一般**，所以规则表里前面的条件会先命中。例如
        ``Alpha#67`` 虽然含 ``correlation``，但因为有 ``indneutralize``
        会先被判成「行业中性」。

    Examples:
        >>> classify_alpha("-1 * ts_rank(rank(low), 9)")[0]
        '通道'
        >>> classify_alpha("rank(decay_linear(correlation(vwap, volume, 5), 3))")[0]
        '量价'
    """
    text = formula.lower()

    def has(*words: str) -> bool:
        return any(w in text for w in words)

    # ``_ind(`` 是本项目对 ``indneutralize`` 的简写（见 ``alphas._build_namespace``）。
    # **两个都要认**：公式体为省字写成了 ``_ind(x, p)``，只匹配原文会让 18 个
    # 行业中性 alpha 全部落到后面的规则里 —— 实测 22 个 alpha 类别判错，
    # 其中 ``Alpha#48`` 被判成「动量」、17 个被判成「量价」。
    if has("indneutralize", "_ind("):
        return "行业中性", "含 indneutralize（论文的 IndClass）"
    if has("volume", "adv") and has("correlation", "covariance", "decay_linear", "ts_rank"):
        return "量价", "成交量/成交额进入滚动相关或加权"
    if has("volume") and has("correlation", "covariance"):
        return "量价", "价格与成交量的滚动相关/协方差"
    # **``adv`` + ``volume`` 必须排在 ``stddev`` 之前。** 旧实现把 ``stddev``
    # 放在前面，导致 ``Alpha#21``（``volume/adv(20)`` 三档判断，公式里同时有
    # stddev 做辅助）被判成「波动」，而它的实质是量能相对水平。
    #
    # ``ts_argmax`` 也必须在 ``stddev`` 之前：``Alpha#1`` 的核心是
    # ``ts_argmax(signed_power(cond, 2), 5)``（找极值位置，属通道类），
    # stddev 只是 ``cond`` 的一个分支。
    if has("adv") and has("volume"):
        return "流动性", "volume/adv 比值（量能相对水平）"
    if has("ts_argmax", "ts_argmin"):
        return "通道", "用 ts_argmax/ts_argmin 定位极值位置"
    if has("ts_max", "ts_min", "ts_rank") and has("low", "high"):
        return "通道", "价格在区间极值中的位置"
    # **开高低收 / vwap 的相对关系也排在 ``stddev`` 之前**：
    # ``Alpha#18``、``Alpha#34`` 里的 stddev 只是辅助项，主体是
    # ``close - open`` / ``vwap`` 与价格的位置关系。
    if has("open", "high", "low", "close") and has("vwap", "-"):
        return "形态", "开高低收 / vwap 的相对关系（影线、实体、日内位置）"
    if has("stddev"):
        return "波动", "含 stddev"
    if has("returns") and not has("volume", "adv"):
        return "反转", "只用 returns（短期收益反转）"
    if has("delta") and has("close") and not has("open", "high", "low", "vwap"):
        return "动量", "delta(close) 价格变化"
    return "动量", "rank/价格位置的组合（默认归动量）"


_REGISTRY: list[FactorDef] | None = None


def load_registry() -> list[FactorDef]:
    """构建**完整**注册表（builtin + formula + zoo），按编号排序。

    Returns:
        list[FactorDef]: 全部因子定义。

    Note:
        编号按「已构建出的**实际条数**」续接，不是按常量硬算 —— 见模块
        docstring 第 1 条教训。
    """
    builtin = _builtin_defs()
    alphas = _alpha_defs(len(builtin))
    return builtin + alphas + _zoo_defs(len(builtin) + len(alphas))


def registry() -> list[FactorDef]:
    """返回缓存的完整注册表（避免每次都重建）。"""
    global _REGISTRY
    if _REGISTRY is None:
        _REGISTRY = load_registry()
    return _REGISTRY


def clear_cache() -> None:
    """清空注册表缓存（测试用）。"""
    global _REGISTRY
    _REGISTRY = None


def by_id(fid_text: str) -> FactorDef | None:
    """按编号查因子；``factor12`` / ``f12`` / ``12`` 都认。

    Args:
        fid_text: 编号。

    Returns:
        FactorDef | None: 查不到时 ``None``。
    """
    number = fid_number(fid_text)
    if number < 10**9:
        expect = fid(number)
        return next((f for f in registry() if f.fid == expect), None)
    # 解析不出序号时退回字面比较（兼容外部手工构造的编号）
    return next((f for f in registry() if f.fid.lower() == str(fid_text).strip().lower()), None)


def by_name(name: str) -> FactorDef | None:
    """按名字查因子：新名、旧名或别名都认。

    Args:
        name: 因子名、旧名或别名。

    Returns:
        FactorDef | None: 查不到时 ``None``。

    Note:
        **别名返回被指向的那一条**（``"ROE"`` 返回 f9 的 ``FactorDef``，
        其 ``legacy`` 仍是原名字）。这是刻意的：别名的语义就是「同一个因子
        的另一个写法」，返回独立的一条会让「同一因子」重新分裂。

        同时接受新旧两套名字是**迁移期必需**而不是兼容性洁癖：迁移脚本要按
        旧名把库里的历史行换算成新名，若这里只认新名，历史行就再也对不上
        注册表了。
    """
    text = str(name).strip()
    for item in registry():
        if item.fid == text.lower() or item.legacy == text:
            return item
    target = ALIASES.get(text)
    if target is not None:
        return next((f for f in registry() if f.legacy == target), None)
    return None


def by_category(category: str) -> list[FactorDef]:
    """按类别筛，结果按编号排序。"""
    return sorted((f for f in registry() if f.category == category), key=lambda f: fid_number(f.fid))


def categories() -> list[str]:
    """注册表里实际出现的类别（按 :data:`CATEGORY_ORDER` 排）。"""
    present = {f.category for f in registry()}
    ordered = [c for c in CATEGORY_ORDER if c in present]
    return ordered + sorted(present - set(CATEGORY_ORDER))


def grouped() -> dict[str, list[FactorDef]]:
    """``{类别: [定义]}``，类别按 :data:`CATEGORY_ORDER` 排。"""
    return {c: by_category(c) for c in categories()}


def summary() -> pd.DataFrame:
    """各类别的因子数量汇总。

    Returns:
        pd.DataFrame: 列 ``category``/``n``/``n_builtin``/``n_formula``/``n_zoo``。
    """
    rows = []
    for category in categories():
        members = by_category(category)
        rows.append(
            {
                "category": category,
                "n": len(members),
                "n_builtin": sum(1 for f in members if f.source == "builtin"),
                "n_formula": sum(1 for f in members if f.source == "formula"),
                "n_zoo": sum(1 for f in members if f.source == "zoo"),
            }
        )
    return pd.DataFrame(rows)


def to_frame() -> pd.DataFrame:
    """完整注册表转 DataFrame（按 :attr:`FactorDef.sort_key` 排序）。"""
    items = sorted(registry(), key=lambda f: f.sort_key)
    return pd.DataFrame(
        [
            {
                "fid": f.fid,
                "legacy": f.legacy,
                "category": f.category,
                "direction": f.direction,
                "source": f.source,
                "alpha_no": f.alpha_no,
                "describe": f.describe,
                "required": ",".join(f.required),
            }
            for f in items
        ]
    )


def migrate_name(name: str) -> str | None:
    """把旧名/别名换算成当前编号。

    Args:
        name: 旧名、别名或已有编号。

    Returns:
        str | None: 新编号；查不到时 ``None``。

    Note:
        已被删除的重复因子（:data:`DROPPED_DUPLICATES`）**也返回它指向的编号**
        —— 因为它们是同一个因子，历史行应该合并到那一条，而不是丢弃。
    """
    text = str(name).strip()
    if text in DROPPED_DUPLICATES:
        target = by_name(DROPPED_DUPLICATES[text])
        return target.fid if target is not None else None
    item = by_name(text)
    return item.fid if item is not None else None


__all__ = [
    "ALIASES",
    "CATEGORY_ORDER",
    "DROPPED_DUPLICATES",
    "ID_PREFIX",
    "ZOO_SPECS",
    "FactorDef",
    "by_category",
    "by_id",
    "by_name",
    "categories",
    "classify_alpha",
    "clear_cache",
    "fid",
    "fid_number",
    "grouped",
    "load_registry",
    "migrate_name",
    "registry",
    "summary",
    "to_frame",
]
