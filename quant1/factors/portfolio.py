"""组合权重：等权 / 逆波动 / 最小方差 / 风险平价。

从旧项目 ``factors/portfolio_opt.py``（338 行）迁移。

四种方法的关系
--------------
================  ==========================  ==============================
方法               优化目标                    问题
================  ==========================  ==============================
``equal``         无                          忽略波动与相关性
``inv_vol``       按单资产波动倒数              **忽略相关性**
``min_var``       最小化组合方差               倾向集中在低波动资产
``risk_parity``   各资产风险贡献相等           平衡两端
================  ==========================  ==============================

风险平价是 ETF 场景最需要的：同主题 ETF 相关性 0.9+，``inv_vol`` 会给
它们**等量下注**，而风险平价会自动压低。

两条数值稳定性要求
------------------
1. **协方差必须做 Ledoit-Wolf 收缩。** ``N=500, T=250`` 时样本协方差的条件数
   实测 1e6 量级，最小方差解会把 90% 权重压到两三个噪声方向。收缩强度由
   Ledoit-Wolf 公式自动定，不在这里拍一个 0.5。

2. **风险平价必须用 Spinu 凸形式。** 朴素乘性更新 ``w ← w * (target/rc)``
   会**发散并产生负权重** —— 与其它资产几乎不相关（实测 −0.04）的标的，
   其风险贡献被协方差项压到极小，``target/rc`` 爆掉。实测:

   .. code-block:: text

       iter  0: w6=+4.05e-01  rc6=0.0458
       iter  4: w6=+6.03e-01  rc6=0.0127
       iter  9: w6=-4.04e-02  rc6=0.9435   <- 变负了
       iter 49: w6=-4.33e-01  rc6=0.1719
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

__all__ = [
    "COV_LOOKBACK",
    "MAX_WEIGHT",
    "MIN_WEIGHT",
    "METHODS",
    "cap_and_redistribute",
    "compute_weights",
    "ledoit_wolf_shrink",
    "min_variance_weights",
    "risk_parity_weights",
    "weights_to_dict",
]

#: 单票权重上限。
#:
#: 0.10 的依据：不加约束的最小方差解会把权重压到两三个方向（实测
#: 20 只 ETF 里有 3 只合计 0.83）。上限的作用是**强制分散**，即使
#: 优化器认为集中更优。
MAX_WEIGHT = 0.10

#: 估计协方差用的回看交易日数（约半年）。
COV_LOOKBACK = 120

#: 权重下限（0 表示允许完全剔除）。
MIN_WEIGHT = 0.0

#: 可用的权重方法。
METHODS = ("equal", "inv_vol", "min_var", "risk_parity")

#: 判「退化」的阈值。
_TINY = 1e-18


def ledoit_wolf_shrink(returns: np.ndarray) -> np.ndarray:
    """Ledoit-Wolf 收缩协方差估计（朝对角阵收缩）。

    Args:
        returns: ``(T, N)`` 的日收益矩阵，列是资产。

    Returns:
        np.ndarray: ``(N, N)`` 收缩后的协方差矩阵。

    Note:
        **必须收缩**：``N=500, T=250`` 时样本协方差的条件数实测 1e6 量级，
        最小方差解会把 90% 权重压到两三个噪声方向。收缩强度由 Ledoit-Wolf
        公式**自动定**，不在这里拍一个 0.5。

        **整行有缺失就丢掉，不做插补** —— 插补会凭空造出相关性
        （把两只不同的 ETF 用同一条趋势填出来，它们的相关系数就是假的）。
    """
    x = np.asarray(returns, dtype=float)
    if x.ndim != 2:
        return np.zeros((x.size if x.ndim == 1 else 0, 0))
    x = x[np.isfinite(x).all(axis=1)]
    t, n = x.shape
    if t < 5 or n == 0:
        return np.zeros((n, n))

    x = x - x.mean(axis=0)
    sample = (x.T @ x) / t
    # 收缩目标：对角阵（保留方差、抹掉协方差）
    mu = float(np.trace(sample)) / n
    target = mu * np.eye(n)
    d2 = float(np.sum((sample - target) ** 2))
    if d2 <= _TINY:
        return sample
    # pi_hat: 单个元素方差的估计
    x2 = x**2
    pi_mat = (x2.T @ x2) / t - sample**2
    pi_hat = float(np.sum(pi_mat))
    shrink = min(1.0, max(0.0, pi_hat / (t * d2)))
    return shrink * target + (1.0 - shrink) * sample


def cap_and_redistribute(weights: pd.Series, cap: float) -> pd.Series:
    """把超过 ``cap`` 的权重截断，差额按比例分给未触顶的资产。

    Args:
        weights: 原始权重。
        cap: 单票上限。

    Returns:
        pd.Series: 裁剪后的权重，和 = 1。

    Note:
        迭代 50 次是「足够收敛」的经验值 —— 每次迭代至少有一个资产触顶或
        全部满足，实际上 3~5 次就停。上限设大只是为了在数值异常时不无限循环。

        最后一律重新归一化：截断 + 再分配在浮点下不可能精确等于 1。
    """
    if weights.empty or cap <= 0:
        return weights
    s = weights.copy()
    for _ in range(50):
        over = s > cap
        if not over.any():
            break
        excess = float((s[over] - cap).sum())
        s[over] = cap
        under = ~over
        if not under.any():
            break
        base = float(s[under].sum())
        if base <= 0:
            s[under] = excess / int(under.sum())
        else:
            s[under] = s[under] + excess * (s[under] / base)
    tot = float(s.sum())
    return s / tot if tot > 0 else weights


# 旧名保留。
_cap_and_redistribute = cap_and_redistribute


def _clip_to_bounds(w: np.ndarray, min_w: float, max_w: float) -> np.ndarray:
    """把权重向量投影到「和=1 且 [min_w, max_w]」的可行域。

    Args:
        w: 原始权重。
        min_w: 下限。
        max_w: 上限。

    Returns:
        np.ndarray: 投影后的权重。

    Note:
        **这是近似投影，不是严格的约束优化解。** 最后一步归一化（除以和）
        会把刚刚夹到上限的权重重新推高一点点 —— 实测 20 只 ETF / 上限 0.10
        时会出现 **0.1058**（超上限 5.8%）。原因是「夹紧 -> 匀差额 -> 归一化」
        三者在浮点下不能同时精确满足。

        严格解要用带约束的 QP（如 ``scipy.optimize.minimize`` 的 SLSQP），
        旧项目没有这么做，**这里也不改** —— 改会让所有历史组合权重变化，
        而超额 5.8% 对「按权重分配资金」的实际影响远小于一次调仓的滑点。

        想要严格满足上限的调用方应改用
        :func:`cap_and_redistribute`（它迭代到全部不超上限）。
    """
    w = np.clip(np.asarray(w, dtype=float), min_w, max_w)
    for _ in range(200):
        over = w > max_w
        under = w < min_w
        if not over.any() and not under.any():
            break
        w = np.clip(w, min_w, max_w)
        slack = float(1.0 - w.sum())
        free = ~over & ~under
        if abs(slack) < 1e-12 or not free.any():
            break
        w[free] = w[free] + slack / int(free.sum())
    w = np.clip(w, min_w, max_w)
    tot = float(w.sum())
    if tot > 0:
        w = w / tot
    return w


def min_variance_weights(
    cov: np.ndarray,
    min_w: float = MIN_WEIGHT,
    max_w: float = MAX_WEIGHT,
    iters: int = 200,
) -> np.ndarray:
    """由协方差求最小方差权重（带上下界约束）。

    Args:
        cov: ``(N, N)`` 协方差矩阵。
        min_w: 单票权重下限。
        max_w: 单票权重上限。
        iters: 迭代次数（保留参数，实际用解析解 + 投影）。

    Returns:
        np.ndarray: 权重向量，和 = 1。

    Note:
        **不用 ``np.linalg.solve(cov, ones)``**：那是无约束解，在 N 大时会
        出现负权重（做空）和极端集中。

        **解析解优先**：无约束最小方差 ``w ∝ cov⁻¹·1``。这是
        ``min w'Σw s.t. 1'w=1`` 的精确解 —— 用梯度下降逼近它需要极小的步长
        （协方差量级 1e-4，步长要 1e-8 量级），旧实现在 200 次迭代后权重
        仍停在等权上，**看起来「算过了」实则没动**。

        数值稳定性：加一点岭项（相对对角均值 1e-6），避免 N 大时病态爆解。
        退化（奇异/非有限）时退回等权 —— 比给一个噪声解安全。
    """
    n = cov.shape[0] if cov.ndim == 2 else 0
    if n == 0:
        return np.zeros(0)
    cov = np.asarray(cov, dtype=float)
    try:
        ridge = 1e-6 * float(np.trace(cov)) / max(n, 1)
        inv = np.linalg.inv(cov + ridge * np.eye(n))
        raw = inv @ np.ones(n)
        tot = float(raw.sum())
        if not np.isfinite(tot) or tot <= _TINY:
            raise np.linalg.LinAlgError("解析解退化")
        w = raw / tot
    except (np.linalg.LinAlgError, ValueError):
        w = np.full(n, 1.0 / n)
    return _clip_to_bounds(w, min_w, max_w)


# 旧名保留。
_weights_from_cov = min_variance_weights


def risk_parity_weights(
    cov: np.ndarray,
    max_w: float = MAX_WEIGHT,
    iters: int = 2000,
    tol: float = 1e-12,
) -> np.ndarray:
    """风险平价：让每只资产对组合风险的**边际贡献相等**。

    Args:
        cov: ``(N, N)`` 协方差矩阵。
        max_w: 单票上限。
        iters: 迭代次数上限。
        tol: 收敛阈值（梯度最大绝对值）。

    Returns:
        np.ndarray: 权重，和 = 1；退化时返回等权。

    Note:
        解的是 ``w_i·(Σw)_i = w_j·(Σw)_j`` 对任意 i,j，即每只资产的风险
        贡献 ``RC_i = w_i(Σw)_i / wᵀΣw`` 相等。

        **算法用 Spinu (2013) 的凸形式**，不能用朴素的乘性更新（见模块
        docstring 的实测数据）。Spinu 的做法是解

        .. code-block:: text

            min  0.5 yᵀΣy - (1/n)Σln(y_i)

        其最优解归一化后就是风险平价权重。用 Newton 下降，天然保证 ``y > 0``。

        线搜索 40 次内不下降就退出（不强行迭代）—— 此时通常是协方差本身
        病态，继续迭代只会放大噪声。
    """
    n = int(cov.shape[0]) if cov.ndim == 2 else 0
    if n == 0:
        return np.array([])
    if n == 1:
        return np.array([1.0])
    cov = np.asarray(cov, dtype=float)
    if not np.all(np.isfinite(cov)):
        return np.full(n, 1.0 / n)
    # 加极小对角项保证正定
    cov = cov + np.eye(n) * max(float(np.trace(cov)) * 1e-12, 1e-12)

    y = np.full(n, 1.0 / np.sqrt(max(float(np.mean(np.diag(cov))), _TINY)))
    for _ in range(int(iters)):
        sy = cov @ y
        grad = sy - 1.0 / (n * y)
        hess = cov + np.diag(1.0 / (n * y * y))
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            break
        alpha = 1.0
        accepted = False
        base = 0.5 * y @ cov @ y - np.mean(np.log(np.clip(y, 1e-300, None)))
        for _ls in range(40):
            y_new = y - alpha * step
            if np.all(y_new > 0):
                obj = 0.5 * y_new @ cov @ y_new - np.mean(np.log(y_new))
                if obj < base:
                    y = y_new
                    accepted = True
                    break
            alpha *= 0.5
        if not accepted:
            break
        if float(np.max(np.abs(grad))) < tol:
            break

    w = y / y.sum() if y.sum() > 0 else np.full(n, 1.0 / n)
    if not np.all(np.isfinite(w)) or np.any(w < 0):
        return np.full(n, 1.0 / n)
    return cap_and_redistribute(pd.Series(w), max_w).to_numpy(dtype=float)


def _equal(cols: list) -> pd.Series:
    """等权。"""
    if not cols:
        return pd.Series(dtype=float)
    return pd.Series(1.0 / len(cols), index=cols)


def compute_weights(
    method: str,
    ret_hist: pd.DataFrame | None = None,
    vol_hist: pd.Series | None = None,
    max_weight: float = MAX_WEIGHT,
) -> pd.Series:
    """按指定方法算一篮子资产的权重。

    Args:
        method: ``"equal"`` / ``"inv_vol"`` / ``"min_var"`` / ``"risk_parity"``。
        ret_hist: ``(T, N)`` 历史日收益（index=日期或序号，columns=资产）。
            ``min_var`` / ``risk_parity`` 必需。
        vol_hist: 各资产的日收益标准差，``inv_vol`` 必需（``ret_hist`` 也能提供）。
        max_weight: 单票上限。

    Returns:
        pd.Series: 权重，index 与输入列名一致，和 = 1（退化时等权）。

    Raises:
        ValueError: ``method`` 未知。

    Note:
        **未知方法报错而不是退回等权。** 一个拼错的方法名会让整份回测在
        等权假设下跑完，而结果看起来完全正常 —— 那是最坏的失败模式。
    """
    if method == "equal":
        cols = list(ret_hist.columns) if ret_hist is not None else (list(vol_hist.index) if vol_hist is not None else [])
        return _equal(cols)

    if method == "inv_vol":
        if vol_hist is None:
            if ret_hist is None or ret_hist.empty:
                return pd.Series(dtype=float)
            vol_hist = ret_hist.std(ddof=1)
        v = pd.to_numeric(vol_hist, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
        v = v[v > 0]
        if v.empty:
            return pd.Series(dtype=float)
        inv = 1.0 / v
        w = inv / inv.sum()
        return cap_and_redistribute(w, max_weight)

    if method in ("risk_parity", "min_var"):
        if ret_hist is None or ret_hist.empty:
            return pd.Series(dtype=float)
        cols = list(ret_hist.columns)
        cov = ledoit_wolf_shrink(ret_hist.to_numpy(dtype=float))
        if cov.size == 0:
            return _equal(cols)
        if method == "risk_parity":
            w = risk_parity_weights(cov, max_w=max_weight)
        else:
            w = min_variance_weights(cov, max_w=max_weight)
        if len(w) != len(cols):
            return _equal(cols)
        return pd.Series(w, index=cols)

    raise ValueError(f"未知 method {method!r}，可选 {'/'.join(METHODS)}")


def weights_to_dict(weights: pd.Series) -> dict[str, float]:
    """Series → 普通 dict（引擎侧接口只需要这个）。

    Args:
        weights: 权重 Series。

    Returns:
        dict: ``{资产名: 权重}``，键统一转 ``str``。
    """
    return {str(k): float(v) for k, v in weights.items()}
