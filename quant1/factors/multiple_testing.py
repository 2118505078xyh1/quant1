"""多重检验折算 —— 回答「试了 N 个假设后，还剩几个真的显著」。

从旧项目 ``factors/multiple_testing.py``（269 行）迁移。**数学部分逐位
保留**（三组方法与旧项目交叉验证一致）。

为什么需要它
------------
Harvey, Liu & Zhu (2016, RFS 29(1):5-68) 的核心结论：

    「新因子需要越过**高得多的门槛：t 统计量 > 3.0**（p = 0.27%）」
    并在稳健性检验下给出**最低门槛 3.18**，同时说 3.0 **可能仍然偏低**。

理由不是 t 分布本身变了，而是**研究者试了很多次**：发表出来的因子是
「从几百次未记录的尝试里挑出的幸存者」。用单次检验的 α=0.05（t≈1.96）
衡量它，等于假装只试过一次。

旧项目已明确犯过同类错误三次（挑分组数 / 挑组号 / 挑 top 比例），
所以这条不是学术洁癖，是**必须的自我审判**。

三种折算
--------
1. ``bonferroni`` —— 最保守：``α / m``。控制**族错误率（FWER）**，
   即「至少犯一次假阳性」的概率。m 大时过于严苛。
2. ``holm`` —— 逐步 Bonferroni，一致地比 Bonferroni 有力，仍控制 FWER。
3. ``bhy`` —— Benjamini-Hochberg-Yekutieli，控制**错误发现率（FDR）**，
   允许「发现的因子里有 q 比例是假的」。

    **为什么用 BY 而不是普通 BH**：因子之间的相关性未知且很强 —— 同一批
    alpha 族内秩相关实测 0.34。BH 只在独立或正相关下成立，任意相关下需要
    BY 的 ``c(m) = Σ 1/i`` 修正。宁严勿松。

三者都要求输入**原始 p 值**，且 **m 必须是真实尝试次数**。
漏报尝试次数是这套方法唯一的失效点 —— 所以 :func:`effective_trials`
默认**把已知的扫描次数算进去**，而不是只用因子个数。
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

#: Harvey-Liu-Zhu (2016) 推荐的 t 门槛（主结论）。
HARVEY_T_MAIN = 3.0
#: 同一篇在稳健性检验下的最低门槛。
HARVEY_T_ROBUST = 3.18

#: 支持的折算方法。
METHODS: tuple[str, ...] = ("bonferroni", "holm", "bhy")


def t_to_p(t: float) -> float:
    """把 t 值转成**双尾** p 值（正态近似）。

    Args:
        t: t 统计量。

    Returns:
        float: 双尾 p 值；``t`` 非有限时返回 ``nan``。

    Note:
        用正态近似而不是精确 t 分布 —— Harvey 的 3.0 门槛本身也是按正态/
        大样本口径给的。用 ``erfc`` 而不是 ``scipy.stats.norm``：少一个
        可选依赖，而 ``erfc`` 就是它的闭式表达。
    """
    if not math.isfinite(t):
        return float("nan")
    return float(math.erfc(abs(t) / math.sqrt(2.0)))


def p_to_t(p: float) -> float:
    """双尾 p 值反推 ``|t|``（正态近似）。

    Args:
        p: p 值。

    Returns:
        float: ``|t|``；``p`` 非有限或不在 (0,1] 时返回 ``nan``。

    Note:
        ``erfc`` 的反函数不存在闭式，用二分求解。精度 1e-12，足够对照
        Harvey 门槛（3.0 / 3.18）。
    """
    if not math.isfinite(p) or not (0 < p <= 1):
        return float("nan")
    if p == 1.0:
        return 0.0
    lo, hi = 0.0, 40.0
    for _ in range(200):
        mid = (lo + hi) / 2.0
        if t_to_p(mid) > p:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-12:
            break
    return (lo + hi) / 2.0


def bonferroni(pvalues: Sequence[float], alpha: float = 0.05) -> tuple[float, list[bool]]:
    """Bonferroni 校正：``α/m``，控制 FWER。

    Args:
        pvalues: 原始 p 值序列。
        alpha: 目标族错误率。

    Returns:
        tuple: ``(校正后阈值, 各假设是否拒绝)``。

    Note:
        ``m`` 只数**有限**的 p 值 —— 缺失的假设没有参与检验，不该惩罚它。
    """
    m = sum(1 for p in pvalues if math.isfinite(p))
    if m == 0:
        return float("nan"), [False] * len(pvalues)
    thr = alpha / m
    return thr, [bool(math.isfinite(p) and p <= thr) for p in pvalues]


def holm(pvalues: Sequence[float], alpha: float = 0.05) -> tuple[list[float], list[bool]]:
    """Holm 逐步校正，控制 FWER，一致地比 Bonferroni 有力。

    Args:
        pvalues: 原始 p 值序列。
        alpha: 目标族错误率。

    Returns:
        tuple: ``(各假设的校正阈值, 是否拒绝)``。阈值按原顺序返回；
        被前面拒绝的假设阻断后，后继阈值记为 ``nan`` 且不拒绝
        （Holm 的「逐步停止」规则）。
    """
    arr = np.asarray(pvalues, dtype=float)
    finite = np.isfinite(arr)
    m = int(finite.sum())
    if m == 0:
        return [float("nan")] * len(arr), [False] * len(arr)
    order = np.argsort(np.where(finite, arr, np.inf))
    thrs: list[float] = [float("nan")] * len(arr)
    rejects: list[bool] = [False] * len(arr)
    blocked = False
    rank = 0
    for idx in order:
        if not finite[idx]:
            continue
        rank += 1
        thr = alpha / (m - rank + 1)
        thrs[idx] = thr
        if blocked:
            continue
        if arr[idx] <= thr:
            rejects[idx] = True
        else:
            blocked = True
    return thrs, rejects


def bhy(pvalues: Sequence[float], alpha: float = 0.05) -> tuple[float, list[bool]]:
    """Benjamini-Hochberg-Yekutieli 校正，控制 FDR。

    Args:
        pvalues: 原始 p 值序列。
        alpha: 目标错误发现率。

    Returns:
        tuple: ``(实际生效的 p 值界线, 各假设是否拒绝)``。
    """
    arr = np.asarray(pvalues, dtype=float)
    finite = np.isfinite(arr)
    m = int(finite.sum())
    if m == 0:
        return float("nan"), [False] * len(arr)
    c_m = float(np.sum(1.0 / np.arange(1, m + 1)))
    order = np.argsort(np.where(finite, arr, np.inf))
    rejects = [False] * len(arr)
    cut_rank = 0
    cut_p = float("nan")
    for rank, idx in enumerate(order, start=1):
        if not finite[idx]:
            continue
        thr = alpha * rank / (m * c_m)
        if arr[idx] <= thr:
            cut_rank = rank
            cut_p = float(arr[idx])
    if cut_rank > 0:
        for idx in order[:cut_rank]:
            if finite[idx]:
                rejects[idx] = True
    return cut_p, rejects


def effective_trials(
    n_factors: int,
    n_group_scans: int = 0,
    n_weight_scans: int = 0,
    n_pool_scans: int = 0,
) -> int:
    """估计**真实尝试次数** ``m``。

    Args:
        n_factors: 评估过的因子个数。
        n_group_scans: 分组数/组号扫描过的组合数。
        n_weight_scans: 权重方法×权重扫描过的组合数。
        n_pool_scans: 因子池/窗口等其它扫描次数。

    Returns:
        int: ``m`` 的估计（至少 1）。

    Note:
        **这是整套方法唯一的软肋**：``m`` 只能估计，无法精确知道（未记录的
        尝试不计入）。所以本函数给出的是**下限**，真实 m 通常更大，即
        **真实折算会更严**。报结论时应说明用的是哪个 m。
    """
    total = max(int(n_factors), 0) + max(int(n_group_scans), 0) + max(int(n_weight_scans), 0) + max(int(n_pool_scans), 0)
    return max(total, 1)


def multiple_testing_report(
    pvalues: dict[str, float],
    *,
    alpha: float = 0.05,
    m: int | None = None,
    methods: Sequence[str] = METHODS,
) -> pd.DataFrame:
    """对一批假设做三种折算，输出对照表。

    Args:
        pvalues: ``{假设名: 双尾 p 值}``。
        alpha: 目标水平。
        m: 真实尝试次数。``None`` 时取 ``len(pvalues)`` ——
            **这会低估 m 从而偏松**，报结论时应显式传更大的值。
        methods: 要跑的折算方法。

    Returns:
        pd.DataFrame: 每假设一行，含 ``hypothesis``/``p``/``t``/各方法的
        ``reject_*`` 与 ``thr_*``，按 p 升序。

    Note:
        ``m`` 大于假设数时，等价于**给所有 p 值乘 ``m/len(pvalues)``**
        再走标准流程 —— 这是把「未记录的尝试」折算进来的一种近似：
        试了 500 次只报了 100 次，那 100 次的 p 值应该按 500 次的口径惩罚。
    """
    names = list(pvalues)
    if not names:
        return pd.DataFrame(columns=["hypothesis", "p", "t"])
    raw = [float(pvalues[k]) for k in names]
    m_eff = int(m) if m is not None else len(names)
    scale = m_eff / len(names)
    scaled = [min(1.0, p * scale) if math.isfinite(p) else float("nan") for p in raw]

    out: dict[str, list] = {
        "hypothesis": names,
        "p": raw,
        "t": [p_to_t(p) for p in raw],
    }
    if "bonferroni" in methods:
        thr, rejects = bonferroni(scaled, alpha)
        out["reject_bonferroni"] = rejects
        out["thr_bonferroni"] = [thr] * len(names)
    if "holm" in methods:
        thrs, rejects = holm(scaled, alpha)
        out["reject_holm"] = rejects
        out["thr_holm"] = thrs
    if "bhy" in methods:
        _, rejects = bhy(scaled, alpha)
        out["reject_bhy"] = rejects

    frame = pd.DataFrame(out)
    return frame.sort_values("p", na_position="last").reset_index(drop=True)


def harvey_verdict(t: float, threshold: float = HARVEY_T_MAIN) -> str:
    """按 Harvey-Liu-Zhu 门槛给出结论文本。

    Args:
        t: t 统计量。
        threshold: 门槛（``3.0`` 主结论 / ``3.18`` 稳健性下界）。

    Returns:
        str: 结论文本。
    """
    if not math.isfinite(t):
        return "t 无效"
    if abs(t) >= HARVEY_T_ROBUST:
        return f"|t|={abs(t):.2f} >= {HARVEY_T_ROBUST}，通过 Harvey 稳健门槛"
    if abs(t) >= threshold:
        return f"|t|={abs(t):.2f} >= {threshold}，通过 Harvey 主门槛"
    return f"|t|={abs(t):.2f} < {threshold}，**未**通过 Harvey 门槛（按单次检验口径的 p 值不算证据）"


def survival_summary(pvalues: dict[str, float], *, alpha: float = 0.05, m: int | None = None) -> dict[str, int]:
    """汇总「各方法下有多少假设存活」。

    Args:
        pvalues: ``{假设名: p 值}``。
        alpha: 目标水平。
        m: 真实尝试次数。

    Returns:
        dict: ``{"total": 总数, "bonferroni": n, "holm": n, "bhy": n, "none": 未校正存活数}``。
    """
    report = multiple_testing_report(pvalues, alpha=alpha, m=m)
    if report.empty:
        return {"total": 0, "bonferroni": 0, "holm": 0, "bhy": 0, "none": 0}
    return {
        "total": len(report),
        "bonferroni": int(report["reject_bonferroni"].sum()),
        "holm": int(report["reject_holm"].sum()),
        "bhy": int(report["reject_bhy"].sum()),
        "none": int((report["p"] <= alpha).sum()),
    }


__all__ = [
    "HARVEY_T_MAIN",
    "HARVEY_T_ROBUST",
    "METHODS",
    "bhy",
    "bonferroni",
    "effective_trials",
    "harvey_verdict",
    "holm",
    "multiple_testing_report",
    "p_to_t",
    "survival_summary",
    "t_to_p",
]
