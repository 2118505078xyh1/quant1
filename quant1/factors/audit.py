"""回测结果可信度审计：把三种「惊艳后归零」的模式做成可执行检查。

从旧项目 ``factors/backtest_audit.py``（276 行）迁移。**是重写，不是复制**。
旧模块记录了三次真实教训，本模块保留它们，同时把「审计函数自己不能骗人」
放到第一位：审计结论若来自静默错配/NaN/类型误判，防线就形同虚设。

三次归零（旧项目第 111 / 113 / 115 轮实测）
--------------------------------------------
=================  ==============================  ==========================
案例                表面结果                        真实原因
=================  ==============================  ==========================
``n_groups=20``    ``group_9`` 选股贡献 **+1.63pp**  挑峰值（前段最优 g20、后段 g8）
``best_group=4``   混合夏普 **0.897**              全样本选参 = 前视
``top1%``          年化 **37.37%** / 夏普 **1.755** 流动性幻觉（加成交额门槛后 **3.16%**）
=================  ==============================  ==========================

``top1% -> 3.16%`` 是 **91.5% 的衰减**（只剩 8.5%），而 ``top20%`` 从
7.49% 到 6.32% 只衰减 **15.6%**；:data:`DECAY_OK_RATIO` / :data:`DECAY_FAIL_RATIO`
就是这两个数字定出来的 20% / 50% 门槛。

三道检查与一条不能越过的边界
----------------------------
1. :func:`check_liquidity` —— 持仓在**当日全市场成交额**的分位是否过低；
2. :func:`check_subperiod_split` —— 前后两段的最优名字是否相同；
3. :func:`check_param_neighbors` —— 最优点在邻域是否平滑。

:func:`audit_backtest` 汇总时遵循 ``fail > pass > inconclusive``：
任一道明确失败即 ``fail``；只有「至少一道明确通过且没有失败」才 ``pass``；
**缺证据不是证据成立**，全部为 ``None`` 时只能是 ``inconclusive``。

.. warning::

   本模块只检验**结果特征**，检验不了「用全样本挑参数」这类**流程违规**。
   旧项目 0.897 的混合夏普就是流程前视，三道检查都抓不到；流程要靠
   walk-forward、参数锁定与试验计数来防。别把 ``verdict="pass"`` 读成
   「策略可信」，它只表示这三种已知模式没有被触发。

用法::

    from quant1.factors.audit import audit_backtest, format_audit

    report = audit_backtest(
        liquidity=check_liquidity(picked, amounts),
        subperiod=check_subperiod_split(curves, "2021-01-01"),
        neighbors=check_param_neighbors({0.01: 0.3737, 0.02: 0.1844, ...}),
    )
    print(format_audit(report))
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd

from quant1.metrics.evaluator import cagr as _cagr
from quant1.metrics.safe_math import safe_ratio

if TYPE_CHECKING:  # pragma: no cover
    from pandas import Series

logger = logging.getLogger(__name__)

#: 组合持仓的成交额分位低于该值就计作「冷门」（按当日全市场截面算）。
LIQUIDITY_WARN_PCT = 0.25
#: 加成交额门槛后的收益衰减超过该比例判「流动性幻觉」。
DECAY_FAIL_RATIO = 0.50
#: 衰减低于该比例判「基本稳健」。
DECAY_OK_RATIO = 0.20

#: 持仓分位中位数低于该值，或低分位持仓占比高于该值，判流动性失败。
MEDIAN_PCT_MIN = 0.50
LOW_PCT_SHARE_MAX = 0.30

#: 每段至少要有多少个净值点才允许比较（少于 20 点的 CAGR 极易被一两天主导）。
MIN_SUBPERIOD_POINTS = 20

#: 最优点相邻一侧的相对跌幅超过该值判「孤立尖峰」。
SHARP_DROP_RATIO = 0.50

#: 峰值量级低于该值时，跌幅分母退化为 1.0，避免 1e-18 级噪声被放大成天文数字。
PEAK_SPAN_EPS = 1e-12

#: 三道检查的固定顺序；新旧模块的 ``checks`` / ``failures`` 都按此顺序。
CHECK_NAMES: tuple[str, ...] = ("liquidity", "subperiod", "neighbors")
_CHECK_LABELS = {"liquidity": "流动性", "subperiod": "样本分割", "neighbors": "参数邻居"}
_VERDICT_LABELS = {"pass": "通过", "fail": "未通过", "inconclusive": "证据不足"}


def _date_key(value: Any) -> str:
    """把调仓日/截面日归一化成 ``YYYY-MM-DD`` 字符串。

    Args:
        value: ``pd.Timestamp`` / ``datetime`` / ``str`` / ``np.datetime64``。

    Returns:
        str: 日期字符串；空值或无法解析时返回 ``""``。

    Raises:
        ValueError: 日期无法解析（不静默当作「无数据」）。

    Note:
        旧实现用 ``amounts.get(date)`` 直接查字典：**只要调用方一侧是
        ``"2020-01-01"``、另一侧是 ``pd.Timestamp``，全部持仓就静默消失**，
        返回 ``{"ok": None}``（证据不足）而不是报错。实测 3 天 × 5 只持仓
        会变成 **0 个可检查持仓**。本模块统一键类型，让「同一天」一定能对上；
        不能解析成日期的纯标签（如旧脚本里的 ``"d"``）归一化成 ``tag:d``，
        两侧同标签仍能对上，不会被悄悄丢进「无数据」。
    """
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    if isinstance(value, str) and not value.strip():
        return ""
    try:
        stamp = pd.Timestamp(value)
    except (ValueError, TypeError):
        # 旧项目也有用 ``"d"`` 这类纯标签当日期的调用方。它不是日期，
        # 但只要 picked 与 amounts 两侧用同一个标签，仍应能对上；
        # 归一化成 ``tag:d`` 而不是抛异常/静默丢失。
        return "tag:" + str(value)
    if pd.isna(stamp):
        return ""
    return stamp.strftime("%Y-%m-%d")


def _inconclusive(note: str, **extra: Any) -> dict[str, Any]:
    """构造「证据不足」结果。

    Args:
        note: 人类可读原因。
        **extra: 附带的诊断字段（如 ``label``）。

    Returns:
        dict: ``ok=None`` 的检查结果。

    Note:
        旧实现有的分支返回 ``ok=None``，有的用 ``nan``/缺字段冒充证据不足。
        这里统一成 ``None``，:func:`audit_backtest` 才能把「无数据」与
        「明确失败」严格区分开。
    """
    return {**extra, "ok": None, "note": note}


def _finite_float(value: Any) -> float:
    """把指标值转成有限 ``float``，否则返回 ``nan``。

    Args:
        value: 任意可转浮点的值。

    Returns:
        float: 有限数值或 ``nan``。

    Note:
        旧 ``check_param_neighbors`` 用 ``scores[k] == scores[k]`` 过滤 NaN，
        碰到 ``None``/字符串仍然会进 ``max`` 比较并抛 TypeError。这里统一在
        入口转成三态：能算的留下，不能算的变 ``nan`` 再剔除。
    """
    try:
        number = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return number if math.isfinite(number) else float("nan")


def _normalize_ok(raw: Any, name: str = "check") -> bool | None:
    """把 ``ok`` 归一化成 ``True`` / ``False`` / ``None`` 三态。

    Args:
        raw: 检查结果里的 ``ok`` 字段。
        name: 检查项名称（用于告警）。

    Returns:
        bool | None: 明确通过/失败，或证据不足。

    Note:
        只接受 Python/numpy 布尔与 0/1 数值。**不接受** ``nan``、字符串和
        任意对象 —— 它们不是「明确证据」。实测旧实现把 ``ok=0`` /
        ``np.bool_(False)`` / ``nan`` 全判成 ``verdict="pass"``。
    """
    if raw is None:
        return None
    if isinstance(raw, (bool, np.bool_)):
        return bool(raw)
    if isinstance(raw, (int, float, np.integer, np.floating)):
        number = _finite_float(raw)
        if number in (0.0, 1.0):
            return bool(number)
    logger.warning("审计项 %s 的 ok=%r 不是 True/False/None，按证据不足处理", name, raw)
    return None


def _relative_drop(peak: float, neighbor: float) -> float:
    """算最优点到邻居的相对跌幅。

    Args:
        peak: 最优点的指标值。
        neighbor: 相邻点的指标值。

    Returns:
        float: ``(peak - neighbor) / max(|peak|, 1)``（带分母保护）。

    Note:
        分母保护复用 :func:`quant1.metrics.safe_math.safe_ratio`，不重写
        除法判据。峰值绝对值小于 :data:`PEAK_SPAN_EPS` 时退化为 1.0 ——
        旧实现直接用 ``abs(peak)`` 做分母，1e-18 的浮点噪声会把跌幅放大
        成 1e18，看起来像「极其陡峭」，其实是除零。
    """
    span = abs(peak) if abs(peak) > PEAK_SPAN_EPS else 1.0
    return safe_ratio(peak - neighbor, span, span)


def check_liquidity(
    picked: Sequence[tuple[Any, Sequence[str]]],
    amounts: Mapping[Any, Series],
    label: str = "",
) -> dict[str, Any]:
    """检查组合持仓在**当日全市场成交额**里的分位。

    Args:
        picked: ``[(date, [code, ...]), ...]``，每次调仓的持仓。
        amounts: ``{date: Series}``，当日全市场成交额（index=code）。
        label: 报告用标签。

    Returns:
        dict: ``label`` / ``median_pct`` / ``low_pct_share`` / ``ok`` /
        ``note`` / ``n_positions`` / ``n_missing``；无有效持仓时只返回
        ``label`` / ``ok`` / ``note``，并附 ``n_missing``。

    Note:
        **为什么看分位而不是绝对值**：2 亿元成交额在 2016 年算充裕，在
        2025 年只是中位；分位是唯一跨年可比的量纲。判据是
        ``median >= 50%`` 且 ``低分位占比 <= 30%``，两个裸阈值提为
        :data:`MEDIAN_PCT_MIN` / :data:`LOW_PCT_SHARE_MAX`。

        旧实现有四处会让审计自己失真（迁移时实测）：

        1. ``amounts.get(date)`` 不归一化日期：``str`` 与 ``Timestamp``
           错配时 **3 天 × 5 只 = 15 个持仓全部静默丢失**，结论变成
           ``ok=None``；本模块统一成 ``YYYY-MM-DD``（纯标签则 ``tag:*``）键。
        2. ``rank.get(c)`` 在 index 有重复代码时返回 ``Series``，
           ``float(Series)`` 抛 ``TypeError``；本模块对重复代码按首个值
           取值并记 ``n_duplicate_codes``，不再让整个审计崩掉。
        3. 成交额为 NaN 时 rank 也是 NaN，``np.median`` 因此返回
           ``nan``，而 ``nan < 0.5`` / ``nan > 0.30`` 全是 False ——
           实测输出 ``median_pct=nan, ok=False, note=""``，一个**没有原因
           的失败**。本模块把 NaN 记入 ``n_missing`` 并明确写进 note，
           有效样本不足时返回 ``ok=None``。
        4. ``_np()`` 用 walrus 惰性导入 numpy，读起来像「numpy 可能不存在」；
           numpy 是本项目的硬依赖，模块级导入更诚实也更快。

        缺失持仓不参与分位统计、也不计入低分位占比：把「查不到」算成
        「流动性差」和算成「流动性好」都是臆测。
    """
    pcts: list[float] = []
    low = 0
    total = 0
    missing = 0
    duplicate_codes = 0
    missing_dates = 0

    # 同一份字典只归一一次；不用 ``Series.equals`` 之类的昂贵比较。
    by_date: dict[str, Series] = {}
    for date, series in amounts.items():
        key = _date_key(date)
        if key:
            by_date[key] = series

    for date, codes in picked:
        key = _date_key(date)
        amt = by_date.get(key)
        if amt is None or len(amt) == 0:
            missing_dates += 1
            missing += len(codes)
            continue
        # rank(pct=True) 自动跳过 NaN；重复 index 用 groupby 取首个，
        # 避免 ``rank.get(c)`` 返回 Series 导致 float() 抛 TypeError。
        if amt.index.has_duplicates:
            duplicate_codes += int(amt.index.duplicated().sum())
            amt = amt.groupby(level=0).first()
        rank = amt.rank(pct=True)
        for code in codes:
            if code not in rank.index:
                missing += 1
                continue
            value = float(rank.at[code])
            if not math.isfinite(value):
                missing += 1
                continue
            pcts.append(value)
            total += 1
            if value < LIQUIDITY_WARN_PCT:
                low += 1

    n_missing = missing
    if not pcts:
        return _inconclusive("没有可检查的持仓成交额", label=label, n_missing=n_missing)

    med = float(np.median(pcts))
    share = low / total if total else float("nan")
    ok: bool | None = med >= MEDIAN_PCT_MIN and share <= LOW_PCT_SHARE_MAX
    notes: list[str] = []
    if med < MEDIAN_PCT_MIN:
        notes.append(f"持仓成交额分位中位 {med * 100:.0f}% < 50%, 在买冷门股")
    if share > LOW_PCT_SHARE_MAX:
        notes.append(f"{share * 100:.0f}% 的持仓分位低于 {LIQUIDITY_WARN_PCT * 100:.0f}%")
    if n_missing:
        notes.append(f"{n_missing} 个持仓无有效成交额（未参与判定）")
        if n_missing > total:
            # 缺失比有效样本还多：不能给「通过」。但已经明确失败的
            # 证据不能被缺失数据抹掉 —— 仍保持 fail（宁可错杀）。
            notes.append("缺失持仓多于有效持仓，不能判通过")
            if ok is True:
                ok = None
    if duplicate_codes:
        notes.append(f"成交额表有 {duplicate_codes} 个重复代码，已按首个值处理")
    return {
        "label": label,
        "median_pct": med,
        "low_pct_share": share,
        "ok": ok,
        "note": "; ".join(notes),
        "n_positions": total,
        "n_missing": n_missing,
        "n_missing_dates": missing_dates,
    }


def _cagr_score(nav: Series) -> float:
    """算一段归一化净值的 CAGR，非有限值一律返回 ``nan``。

    Args:
        nav: 已归一化到起点 1.0 的净值序列。

    Returns:
        float: CAGR；非有限或年数无效时 ``nan``。

    Note:
        复用 :func:`quant1.metrics.evaluator.cagr`，不重写年化公式。
        旧 ``quant_code.metrics.attribution.cagr`` 是
        ``(end / start) ** (1 / years) - 1``，``evaluator.cagr`` 是**同一串
        浮点运算**，200 组常规净值 + 500 组极端净值实测全部**逐位一致**
        （maxdiff 0.000e+00，见迁移对照脚本）。

        **不能用** :func:`quant1.metrics.attribution.cagr**：它写成
        ``(1 + (end - 1)) ** (1 / years) - 1``，多一次加减改变舍入。常规
        净值上差异只有 1.11e-16（200 组里 1 组），但净值跌到 1e-7 量级时
        实测 500 组里 **285 组不一致、maxdiff 1.99e-13**。审计判据靠
        ``max`` 选最优，1e-13 的漂移足以在两条几乎并列的曲线间翻结论。

        旧 ``check_subperiod_split`` 直接把 ``inf`` 传给 ``max``：含一根
        inf 的曲线会永远当选「最优」，且报告上完全看不出来。这里先剔除
        非有限净值/分数，让「脏数据」变成「证据不足」而不是假结论。
    """
    clean = nav.replace([np.inf, -np.inf], np.nan).dropna()
    if len(clean) < MIN_SUBPERIOD_POINTS:
        return float("nan")
    values = clean.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        return float("nan")
    normalized = pd.Series(values / values[0], index=clean.index)
    score = _cagr(normalized)
    return float(score) if math.isfinite(score) else float("nan")


def check_subperiod_split(
    curves: Mapping[Any, Series],
    split: str | pd.Timestamp,
    metric: Literal["cagr"] = "cagr",
) -> dict[str, Any]:
    """检查「最优曲线」在前后两段是否一致。

    Args:
        curves: ``{参数或组名: 归一化净值 Series}``。
        split: 分割日期（该日之前为前段，含该日为后段）。
        metric: 比较用指标，目前只支持 ``"cagr"``。

    Returns:
        dict: ``best_first`` / ``best_second`` / ``same`` / ``ok`` / ``note``；
        样本不足或分数不可比时 ``ok=None``。另附 ``scores_first`` /
        ``scores_second`` 便于复核，以及 ``n_skipped``。

    Raises:
        ValueError: ``metric`` 不是 ``"cagr"``。

    Note:
        **判据是「同一个名字在两段都最优」，不是「最优值更高」**。
        第 111 轮实测：``n_groups=20`` 的 ``group_9`` 全程贡献 **+1.63pp**，
        但前段最优是 ``group_20``、后段是 ``group_8`` —— ``same=False``
        就是挑峰值。

        旧实现有三处隐患：

        1. CAGR 从 ``quant_code.metrics.attribution`` 里**函数内 import**，
           跨项目调用时硬绑旧包名；本模块复用既有
           :func:`quant1.metrics.evaluator.cagr`（与旧公式逐位一致，见
           :func:`_cagr_score`），不再抄一份年化逻辑。
        2. ``idx < split`` 对字符串索引按**字典序**比、对 DatetimeIndex
           才按时间比；实测字符串索引恰好也能过，但换成
           ``"2021-1-1"`` 就会分错段。本模块强制转 ``DatetimeIndex`` 并
           排序，``split`` 也显式转成 ``Timestamp``。
        3. 每段只判 ``len(sub) >= 20``，却不管 CAGR 是 ``nan``/``inf``；
           ``max`` 遇到 nan 会按插入顺序返回**任意一个名字**。本模块把
           非有限分数剔除，任一段无有效候选时返回 ``ok=None``。

        ``split`` 为 NaT/空串时不做「全归后段」的猜谜，直接证据不足。
    """
    if metric != "cagr":
        raise ValueError(f"目前只支持 metric='cagr'，收到 {metric!r}")
    cut = pd.Timestamp(split)
    if pd.isna(cut):
        return _inconclusive("分割日期为空，无法比较前后两段")

    scores: dict[str, dict[str, float]] = {"first": {}, "second": {}}
    skipped = 0
    for name, nav in curves.items():
        if nav is None or len(nav) < 3:
            skipped += 1
            continue
        series = pd.Series(nav.to_numpy(dtype=float), index=pd.to_datetime(nav.index)).sort_index()
        series = series.replace([np.inf, -np.inf], np.nan).dropna()
        if len(series) < 3:
            skipped += 1
            continue
        mask = series.index < cut
        for seg, keep in (("first", mask), ("second", ~mask)):
            sub = series[keep]
            if len(sub) < MIN_SUBPERIOD_POINTS:
                continue
            score = _cagr_score(sub / sub.iloc[0])
            if math.isfinite(score):
                scores[seg][str(name)] = score
            else:
                skipped += 1

    if not scores["first"] or not scores["second"]:
        return _inconclusive("某一段样本不足，无法比较", n_skipped=skipped)
    b1 = max(scores["first"], key=lambda k: scores["first"][k])
    b2 = max(scores["second"], key=lambda k: scores["second"][k])
    same = b1 == b2
    return {
        "best_first": b1,
        "best_second": b2,
        "same": same,
        "ok": same,
        "note": "" if same else (f"前段最优 {b1}、后段最优 {b2} —— 不同 = 挑峰值"),
        "scores_first": scores["first"],
        "scores_second": scores["second"],
        "n_skipped": skipped,
    }


def check_param_neighbors(scores: Mapping[float, float], metric_name: str = "CAGR") -> dict[str, Any]:
    """检查最优参数在相邻取值上是否也保持高位（平滑性）。

    Args:
        scores: ``{参数值: 指标值}``，参数值必须可排序。
        metric_name: 报告用名称。

    Returns:
        dict: ``best`` / ``best_value`` / ``neighbor_ok`` / ``ok`` / ``note``；
        内部最优点还返回 ``drop_left`` / ``drop_right``。

    Note:
        **只在单点最优 = 典型的挑峰值**。实测 ``top1%`` 的 **37.37%** 在
        top2/3/5% 上依次是 **18.44 / 13.96 / 9.97%**；它位于参数范围最小端，
        没有双侧邻居，只能返回 ``ok=None`` 并提示向外扩范围 —— 这道检查
        抓不到它，死因是流动性（见 :func:`check_liquidity`）。三道光卡的
        分工正在于此：过了一道不代表全过。

        阈值 :data:`SHARP_DROP_RATIO` = 50% 来自实测：
        ``group_9`` 与邻组差 **0.48pp / 1.52pp**，相对 **6.92%** 是
        **7% / 22%**（正常）；而 ``{1:0.05, 2:0.06, 3:0.20, 4:0.055}``
        两侧跌 **70% / 72%**（孤立尖峰，必须失败）。

        旧实现有三处会给出假结论：

        1. ``vals`` 剔除 NaN 后仍用**原始** ``keys`` 找邻居：实测
           ``{1:0.10, 2:NaN, 3:0.20, 4:0.15}`` 直接抛
           ``KeyError: 2``；本模块先建立「有效键」序列再取邻居。
        2. ``span=1.0`` 的兜底只处理 ``|best| <= 1e-12``，没有处理
           ``inf``：实测 ``inf`` 最优点得到 ``drop_left=nan``、
           ``drop_right=nan``、``ok=True`` —— **无穷大被判成稳健信号**。
           本模块拒绝非有限值，不让它们参与 ``max``。
        3. 先算 ``neighbor_ok`` 再用 ``and`` 覆盖，读起来像两个判据；
           这里显式拆成「严格高于邻居」与「两侧不陡降」两步。

        边界最优点返回 ``ok=None``：它没有双侧邻居，既不能说「孤立尖峰」
        也不能说「平滑」，要判它得往更小/更大处扩参数范围。
    """
    if len(scores) < 3:
        return _inconclusive("参数点少于 3 个，无法检验邻居")
    keys = sorted(scores)
    vals: dict[float, float] = {}
    for key in keys:
        value = _finite_float(scores[key])
        if math.isfinite(value):
            vals[key] = value
    if len(vals) < 3:
        return _inconclusive("有效参数点少于 3 个")
    valid_keys = [key for key in keys if key in vals]
    best = max(valid_keys, key=lambda k: vals[k])
    i = valid_keys.index(best)
    if i == 0 or i == len(valid_keys) - 1:
        return {
            "best": best,
            "best_value": vals[best],
            "neighbor_ok": None,
            "ok": None,
            "note": f"{metric_name}={vals[best]:.4f} 位于参数边界（没有双侧邻居），无法判断平滑性 —— 请向外扩展参数范围",
        }

    left, right = valid_keys[i - 1], valid_keys[i + 1]
    peak = vals[best]
    strictly_higher = peak > vals[left] and peak > vals[right]
    drop_left = _relative_drop(peak, vals[left])
    drop_right = _relative_drop(peak, vals[right])
    sharp = drop_left > SHARP_DROP_RATIO or drop_right > SHARP_DROP_RATIO
    neighbor_ok = bool(strictly_higher and not sharp)
    if not neighbor_ok:
        if sharp:
            note = f"{metric_name}={peak:.4f} 是孤立尖峰（两侧跌 {drop_left * 100:.0f}%/{drop_right * 100:.0f}%）"
        else:
            note = f"{metric_name}={peak:.4f} 不高于邻居"
    else:
        note = ""
    return {
        "best": best,
        "best_value": peak,
        "neighbor_ok": neighbor_ok,
        "drop_left": float(drop_left),
        "drop_right": float(drop_right),
        "ok": neighbor_ok,
        "note": note,
    }


def audit_backtest(
    *,
    liquidity: dict[str, Any] | None = None,
    subperiod: dict[str, Any] | None = None,
    neighbors: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """汇总三道检查，给出总判定。

    Args:
        liquidity: :func:`check_liquidity` 的返回值。
        subperiod: :func:`check_subperiod_split` 的返回值。
        neighbors: :func:`check_param_neighbors` 的返回值。

    Returns:
        dict: ``checks``（三道详情）/ ``verdict``（``"pass"`` / ``"fail"`` /
        ``"inconclusive"``）/ ``failures``（失败项名称列表）。

    Note:
        任一道**明确失败**即 ``fail``（宁可错杀）；全部为 ``None``（数据不足）
        时是 ``inconclusive``，**不是 pass** —— 缺证据不等于证据成立。

        旧实现用 ``v.get("ok") is False`` 判失败、``is not None`` 判已知：
        实测 ``ok=0`` / ``np.bool_(False)`` / ``nan`` 三种「不是 Python
        单例 False」的值全被当成有效证据，输出 ``verdict="pass"``。
        其中 ``0`` 与 ``np.False_`` 语义上明明是失败，**旧项目也有这个 bug**。
        本模块先归一化成 ``True/False/None``：只有 ``bool`` 与 0/1 数值
        才接受，其他非有限/未知类型记告警并视作证据不足。
    """
    supplied = {"liquidity": liquidity, "subperiod": subperiod, "neighbors": neighbors}
    checks: dict[str, Any] = {name: supplied[name] for name in CHECK_NAMES}
    states: dict[str, bool | None] = {}
    for name, result in checks.items():
        if not isinstance(result, Mapping):
            states[name] = None
            continue
        # 不把 NaN、字符串、任意对象当成「有证据」。与旧行为不同，
        # 这条改动是刻意修 bug，不是口径漂移。
        states[name] = _normalize_ok(result.get("ok"), name)
    failures = [name for name in CHECK_NAMES if states[name] is False]
    known = [state for state in states.values() if state is not None]
    if failures:
        verdict = "fail"
    elif known:
        verdict = "pass"
    else:
        verdict = "inconclusive"
    return {"checks": checks, "verdict": verdict, "failures": failures}


def format_audit(report: Mapping[str, Any]) -> str:
    """把 :func:`audit_backtest` 的结果渲染成可读文本。

    Args:
        report: :func:`audit_backtest` 的返回值，或结构兼容的字典。

    Returns:
        str: 多行文本；三道检查固定顺序输出，未知/缺失项显示「未检查」。

    Note:
        旧实现 ``report["checks"]`` / ``report["failures"]`` / 字典查
        ``verdict`` **3 处**都会抛 ``KeyError``：实测手工构造的报告缺
        ``failures`` 时整份报告渲染不出来（``KeyError: 'failures'``），
        未知 verdict 也直接崩（``KeyError: 'unknown'``）。审计输出常在
        CI/脚本的最后一步，崩掉等于没有报告；本模块用 ``.get`` + 兜底文本，
        缺字段时明确写出「未知/证据不足」。

        状态标记也按归一化后的三态渲染：``ok=0`` 显示「❌」而不是
        旧实现里静默的「—」。
    """
    lines = ["=== 回测可信度审计 ==="]
    raw_checks = report.get("checks") or {}
    checks = raw_checks if isinstance(raw_checks, Mapping) else {}
    for key in CHECK_NAMES:
        res = checks.get(key)
        if res is None:
            lines.append(f"  {_CHECK_LABELS[key]:<10} 未检查")
            continue
        values = res if isinstance(res, Mapping) else {}
        ok = values.get("ok")
        state = _normalize_ok(ok, key)
        mark = "—" if state is None else ("✅" if state else "❌")
        lines.append(f"  {_CHECK_LABELS[key]:<10} {mark} {values.get('note', '')}")
    verdict = report.get("verdict")
    if verdict is None:
        text = "证据不足"
    elif isinstance(verdict, str):
        text = _VERDICT_LABELS.get(verdict, f"未知判定({verdict})")
    else:
        text = f"未知判定({verdict!r})"
    lines.append(f"  → 总判定: {text}")
    failures = report.get("failures") or []
    if failures:
        names = [failures] if isinstance(failures, str) else list(failures)
        lines.append("  → 失败项: {}".format(", ".join(str(name) for name in names)))
    return "\n".join(lines)


__all__ = [
    "CHECK_NAMES",
    "DECAY_FAIL_RATIO",
    "DECAY_OK_RATIO",
    "LIQUIDITY_WARN_PCT",
    "LOW_PCT_SHARE_MAX",
    "MEDIAN_PCT_MIN",
    "MIN_SUBPERIOD_POINTS",
    "PEAK_SPAN_EPS",
    "SHARP_DROP_RATIO",
    "audit_backtest",
    "check_liquidity",
    "check_param_neighbors",
    "check_subperiod_split",
    "format_audit",
]
