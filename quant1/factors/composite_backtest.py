"""多因子**合成打分与走前选择** —— 把因子研究落地成可交易策略。

为什么单独一个模块
------------------
:mod:`quant1.factors.dashboard` 回答「哪个因子好」；本模块回答「把几个好
因子合起来，明年该怎么买」。后者的核心难点是**防前视**：选因子、定方向、
算相关矩阵这三件事只要用到了目标年的数据，整条回测就不可信。

三个前视入口与对应封堵
----------------------
1. **选因子** —— 只用 ``year-lookback .. year-1`` 的 IC（:func:`rolling_factor_selection`）。
2. **定方向** —— ``signs`` 来自训练期 IC，**不**在目标年重算。
3. **去冗余** —— 相关矩阵也必须只含训练期信息（``corr_from_training=True``
   按每个目标年的训练窗口现算）。

旧实现踩过的坑：默认 ``best_group=n_groups``（最高分位）。实测 A 股
2016-2025 上 group_4 最好（5.87%）而 group_5 是第 4（4.93%）；
2020-2025 上 group_5 是**最差**组（6.78% vs 均值 8.46%）。截面因子是弱信号
（IC 约 0.05，排序正确率仅 52%），极端分位对应的是极端风险而非最强 alpha。
本实现保留默认值（改了会让所有历史结果对不上），但**显式告警**。
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np
import pandas as pd

from quant1.factors.cross_section import FactorSpec, orthogonalize_factors

logger = logging.getLogger(__name__)

#: 走前选择里「训练期 |IC| 低于该值就不选」的默认门槛。
DEFAULT_MIN_ABS_IC = 0.02
#: 走前选择默认最多选几个因子。
DEFAULT_MAX_FACTORS = 5
#: 去冗余默认相关阈值。
DEFAULT_CORR_THRESHOLD = 0.8
#: 现算相关矩阵时默认采样多少个交易日。
DEFAULT_CORR_SAMPLE_DATES = 40


def _batched_cross_sectional_ranks(data: pd.DataFrame, factors: Sequence[str]) -> np.ndarray:
    """按日期对多因子批量排名，返回 ``pct=True`` 的原长表序秩矩阵。

    不假设每天股票数相同：先为每个日期分配截面槽位，再一次性对
    「日期 ×（因子 × 槽位）」矩阵按行排名。缺失日期和缺失因子值保持 NaN。

    Args:
        data: 长表。
        factors: 因子列名。

    Returns:
        np.ndarray: 形状 ``(len(data), len(factors))`` 的 pct 秩。

    Note:
        **每个「日期 × 因子」必须独立一行**：若把多个因子横排在同一行，
        ``DataFrame.rank`` 会跨因子竞争秩次，结果不是逐因子截面秩。
    """
    n_rows = len(data)
    if n_rows == 0:
        return np.empty((0, len(factors)), dtype=float)
    values = np.column_stack([pd.to_numeric(data[key], errors="coerce").to_numpy(dtype=float) for key in factors])
    date_inverse, _ = pd.factorize(data["date"], sort=True)
    # factorize 用 -1 表示 NaT；groupby.rank 对 NaT 行返回 NaN。把这些行放进
    # 一个额外、最终丢弃的槽位组，避免负数索引污染最后一个真实日期。
    n_dates = int(date_inverse.max()) + 1
    missing_date = date_inverse < 0
    safe_inverse = np.where(missing_date, n_dates, date_inverse)
    n_groups = n_dates + 1
    counts = np.bincount(safe_inverse, minlength=n_groups)
    order = np.argsort(safe_inverse, kind="stable")
    starts = np.cumsum(counts) - counts
    slots: np.ndarray = np.empty(n_rows, dtype=np.intp)
    slots[order] = np.arange(n_rows, dtype=np.intp) - np.repeat(starts, counts)

    width = int(counts.max())
    n_factors = len(factors)
    wide: np.ndarray = np.full((n_groups, width, n_factors), np.nan, dtype=float)
    wide[safe_inverse, slots] = values
    by_factor = wide.transpose(0, 2, 1)
    ranked = pd.DataFrame(by_factor.reshape(n_groups * n_factors, width)).rank(axis=1, pct=True)
    ranked_wide = ranked.to_numpy(dtype=float).reshape(n_groups, n_factors, width).transpose(0, 2, 1)
    result: np.ndarray = np.asarray(ranked_wide[safe_inverse, slots], dtype=float)
    result[missing_date] = np.nan
    return result


def build_composite_score(
    data: pd.DataFrame,
    factors: Sequence[str],
    weights: Sequence[float] | None = None,
    rank_space: bool = True,
    winsorize: float = 0.01,
    signs: dict[str, float] | None = None,
) -> pd.Series:
    """把多个因子合成一个打分列（在**秩空间**等权 / 加权平均）。

    为什么要在秩空间合成：各因子的量纲与分布天差地别（``value`` 是 1e8 量级
    的成交额，``PB`` 是 1 附近的比值，``amihud20`` 是极度右偏的 1e-9 量级）。
    直接对原值 z-score 加权会让重尾因子凭几个极值主导整个打分。

    Args:
        data: 已构造完因子列的长表。
        factors: 参与合成的因子列名。
        weights: 权重，``None`` 表示等权。
        rank_space: 是否先转成截面秩再加权（默认 ``True``，推荐）。
        winsorize: ``rank_space=False`` 时的单侧截断分位数。
        signs: **方向符号** 因子名 -> ``+1`` / ``-1``。``None`` 表示全部
            ``+1``（因子值越大越好）。

    Returns:
        pd.Series: 与 ``data`` 同索引的合成打分；全缺失的日期为 ``NaN``。

    Raises:
        ValueError: 因子数与权重数不一致，或权重全为 0。

    Note:
        **方向必须按 IC 符号定向**，否则合成出来的打分是反的。实测单因子
        分组：``value`` IC=-0.12 → 最低分组 +45.7%、最高分组 -36.7%
        （价差 -82pp），即**因子值越低收益越高**；而 ``amihud20`` IC=+0.09
        → 价差 +96pp。若不传 ``signs``，把这两类因子直接相加会互相抵消。

        ``rank_space=False`` 分支**不能**改成「numpy 批量算 mean/std」：
        pandas 的 ``Series.mean()/std()`` 走 nanops 的成对求和，与 ``np.mean``
        相差 1~2 ulp；打分只差 1e-16 就足以改变 ``mergesort`` 的并列顺序，
        进而改变分组与净值（实测 180 组里 170 组不一致）。
    """
    if not factors:
        return pd.Series(np.nan, index=data.index, dtype=float)
    if weights is None:
        weights = [1.0] * len(factors)
    if len(weights) != len(factors):
        raise ValueError(f"因子数（{len(factors)}）与权重数（{len(weights)}）不一致")
    if sum(abs(w) for w in weights) <= 0:
        raise ValueError("权重不能全部为 0")

    available = [(key, float(w)) for key, w in zip(factors, weights, strict=True) if key in data.columns]
    if not available:
        return pd.Series(np.nan, index=data.index, dtype=float)
    keys = [key for key, _ in available]
    used_weights = np.asarray([w for _, w in available], dtype=float)
    directions = np.asarray([1.0 if signs is None else float(signs.get(key, 1.0)) for key in keys], dtype=float)

    if rank_space:
        # 多因子共享一次日期离散化和一次批量 rank，不再每因子建立
        # SeriesGroupBy。权重只在有效秩上归一化，保留逐行缺失语义。
        ranked = _batched_cross_sectional_ranks(data, keys)
        normed = ranked * 2.0 - 1.0
        valid = np.isfinite(normed)
        numerator = np.nansum(normed * (directions * used_weights), axis=1)
        denominator = (valid * np.abs(used_weights)).sum(axis=1)
        values = np.divide(numerator, denominator, out=np.full(len(data), np.nan), where=denominator > 0)
        return pd.Series(values, index=data.index, dtype=float)

    score: np.ndarray = np.zeros(len(data), dtype=float)
    weight_sum: np.ndarray = np.zeros(len(data), dtype=float)
    for j, key in enumerate(keys):
        col = pd.to_numeric(data[key], errors="coerce").astype(float)

        def _z(s: pd.Series, _w: float = winsorize) -> pd.Series:
            """单个截面的去极值 + 标准化（总体标准差）。"""
            if s.notna().sum() < 5:
                return pd.Series(np.nan, index=s.index)
            arr = s.to_numpy(dtype=float).reshape(-1, 1)
            with np.errstate(invalid="ignore"):
                lo = np.nanquantile(arr, _w, axis=0)
                hi = np.nanquantile(arr, 1 - _w, axis=0)
            clipped = s.clip(float(lo[0]), float(hi[0]))
            std = clipped.std(ddof=0)
            return (clipped - clipped.mean()) / std if std > 1e-12 else pd.Series(np.nan, index=s.index)

        normed = col.groupby(data["date"]).transform(_z).to_numpy(dtype=float)
        valid = np.isfinite(normed)
        score[valid] += directions[j] * used_weights[j] * normed[valid]
        weight_sum[valid] += abs(used_weights[j])
    values = np.divide(score, weight_sum, out=np.full(len(data), np.nan), where=weight_sum > 0)
    return pd.Series(values, index=data.index, dtype=float)


def _rank_signal_days(codes: np.ndarray, dates: np.ndarray, scores: np.ndarray, ascending: bool = True) -> dict[object, np.ndarray]:
    """按信号日对各截面做一次稳定排序，返回 ``{日期: 成分股数组}``。

    ``GroupEngine`` 每个调仓日只需要一份按打分排好序的 ``code`` 列表，
    逐次建 ``DataFrame`` 再 ``sort_values`` 是纯开销。这里是等价的批量做法：

    * 先丢弃打分缺失的股票，与 ``dropna`` 一致；
    * 并列时用稳定排序保持原行序，与 ``sort_values(kind="mergesort")`` 一致；
    * 按日期分组，只排序一次，不做任何跨日期的比较。

    Args:
        codes: 与 ``scores`` 等长的股票代码数组。
        dates: 对应的信号日期数组。
        scores: 合成打分；``NaN`` 表示当日不可交易、需剔除。
        ascending: 升序（分组 1 最低分）还是降序。

    Returns:
        Dict[object, np.ndarray]: 日期到已排序股票代码数组的映射。
    """
    result: dict[object, np.ndarray] = {}
    if len(codes) == 0:
        return result
    values = np.asarray(scores, dtype=float)
    valid = ~np.isnan(values)
    if not valid.all():
        codes = codes[valid]
        dates = dates[valid]
        values = values[valid]
    if len(codes) == 0:
        return result
    # 日期 -> 连续编号；stable argsort 后同日期内的行序保持不变。
    date_codes, date_inverse = np.unique(dates, return_inverse=True)
    order = np.argsort(date_inverse, kind="stable")
    sorted_dates = date_inverse[order]
    boundaries: np.ndarray = np.flatnonzero(np.diff(sorted_dates)) + 1
    starts = np.concatenate(([0], boundaries))
    stops = np.concatenate((boundaries, [len(order)]))
    for start, stop, date in zip(starts, stops, date_codes, strict=True):
        rows = order[start:stop]
        # mergesort + 传入原序位 = 并列时保留原行序。降序对 -values
        # 同样用稳定排序，不能用 simple reverse 打乱并列顺序。
        keys = values[rows] if ascending else -values[rows]
        inner = np.argsort(keys, kind="mergesort")
        result[pd.Timestamp(date)] = codes[rows[inner]]
    return result


def composite_group_backtest(
    data: pd.DataFrame,
    factors: Sequence,
    n_groups: int = 5,
    freq: int = 20,
    weights: Sequence[float] | None = None,
    orthogonalize: bool = False,
    rank_space: bool = True,
    ic_table: pd.DataFrame | None = None,
    cash: float = 10_000_000,
    buy_comm: float | None = None,
    sell_comm: float | None = None,
    weight_by: str = "equal",
    adjusted: bool = True,
):
    """用**多因子合成打分**跑分组回测（防未来函数）。

    与 :func:`~quant1.factors.dashboard.group_backtest` 的区别：后者固定用
    9 因子基本面打分；本函数接受任意因子列表，并可先做**截面正交化**再
    合成 —— 这样每个因子贡献的是**增量信息**，而不是重复计入同一个风格暴露。

    Args:
        data: 已构造完因子列的长表，需含 ``date``/``code``/``open``/``close``。
        factors: 参与合成的因子（``FactorSpec`` 或列名）。
        n_groups: 分组数。
        freq: 调仓间隔（交易日）。
        weights: 权重，``None`` 表示等权（或按 ``weight_by``）。
        orthogonalize: 合成前是否先做逐日截面正交化（默认 ``False``）。
            开启后因子顺序即正交化顺序，第一个因子完整保留。
        rank_space: 正交化 / 合成是否走秩空间，默认 ``True``。
        ic_table: :func:`~quant1.factors.dashboard.factor_ic_table` 的输出。
            给了就按各因子 ``IC`` 的符号自动定向（**强烈建议传**），不给则
            假定所有因子「越大越好」—— 对 ``value`` 这类负 IC 因子会得到
            完全相反的结果。
        cash: 初始资金。
        weight_by: 权重方式，仅当 ``weights=None`` 时生效：
            ``"equal"`` / ``"ic"`` 按 ``|IC|`` 加权 / ``"icir"`` 按 ``|IC_IR|``。
        buy_comm: 买入费率。
        sell_comm: 卖出费率。
        adjusted: 是否用后复权价撮合与估值，默认 ``True``。

    Returns:
        pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:
            默认返回净值表（``group_1`` 最低分 … ``group_N`` 最高分）；
            ``return_turnover=True`` 时返回 ``(净值, 逐日单边换手率)``。

    Raises:
        ValueError: 全部因子列都不存在，或 ``weight_by`` 非法。

    Note:
        **换手率是策略能不能落地的一票否决项**：年化换手 20 倍的策略即使
        超额漂亮，也基本是在给券商打工。它无法从净值反推 —— 净值同时含
        涨跌与成交，所以必须由引擎在成交时记录。

        实现上**没有逐段重跑回测**，而是先用每年选出的因子生成打分列，再
        一次性回测整段。两者数值完全等价（分段只影响选因子的训练集，打分
        本身是逐日独立的），但一次性回测的费率计算是连续的，不会在每年
        边界凭空产生一次「全仓换手」。
    """
    from quant1.factors.groups import GroupEngine

    if weight_by not in ("equal", "ic", "icir"):
        raise ValueError(f"weight_by 必须是 equal/ic/icir，收到 {weight_by!r}")

    # 与 factor_ic_table 保持一致：同时接受因子列名与 FactorSpec。
    names = [f.key if hasattr(f, "key") else str(f) for f in factors]
    keys = [k for k in names if k in data.columns]
    if not keys:
        raise ValueError(f"以下因子列均不存在于数据中：{names}")

    # 只处理真正会调仓的信号日：引擎在 dates[:-1:freq] 打分，最后一个交易日
    # 没有次日开盘可成交。非信号日无需正交化或合成。
    normalized_dates = pd.to_datetime(data["date"])
    date_positions = pd.factorize(normalized_dates, sort=True, use_na_sentinel=False)[0]
    n_dates = int(date_positions.max()) + 1 if len(data) else 0
    signal_dates = np.arange(0, max(0, n_dates - 1), freq, dtype=np.intp)
    signal_mask = np.isin(date_positions, signal_dates)
    signal_work = data.loc[signal_mask].reset_index(drop=True)
    signal_dates_normalized = normalized_dates.loc[signal_mask].reset_index(drop=True)

    if orthogonalize:
        specs = [FactorSpec(k, "raw") for k in keys]
        orth = orthogonalize_factors(signal_work, specs, base=keys[0], rank_space=rank_space)
        # 价格列必须**原样保留**（含 hfq_*）：引擎按 adjusted 口径挑列，
        # 这里若只留 open/close，正交化分支就会静默退回不复权。
        keep = [c for c in ("date", "code", "open", "close", "hfq_open", "hfq_close") if c in signal_work.columns]
        signal_work = pd.concat([signal_work[keep], orth], axis=1)
        synth_keys = [f"{k}_orth" for k in keys]
    else:
        synth_keys = keys

    # 按 IC 符号定向：IC<0 表示该因子值越低收益越高，合成时要取反。
    signs: dict[str, float] | None = None
    if ic_table is not None and not ic_table.empty:
        ic_sign = {str(r["factor"]): float(r["IC"]) for _, r in ic_table.iterrows()}
        signs = {k: (-1.0 if ic_sign.get(k.replace("_orth", ""), 0.0) < 0 else 1.0) for k in synth_keys}
        if weights is None and weight_by in ("ic", "icir"):
            col = "IC" if weight_by == "ic" else "IC_IR"
            vals = {str(r["factor"]): float(r[col]) for _, r in ic_table.iterrows()}
            weights = [abs(vals.get(k.replace("_orth", ""), 0.0)) for k in synth_keys]
            if sum(weights) <= 0:  # 全部无效时退回等权，避免除零
                weights = None

    # 合成打分只依赖当日截面，因此信号日批量计算与逐日回调计算等价。
    # 回调按 date/code 取值，不能假定长表恰好按日期排序。
    single_rank_fast = False
    single_direction = 1.0
    if rank_space and len(synth_keys) == 1:
        one_weight = 1.0 if weights is None else float(weights[0])
        one_sign = 1.0 if signs is None else float(signs.get(synth_keys[0], 1.0))
        # 仅对有限、非零权重使用单调性捷径；异常输入仍由通用合成函数
        # 处理，避免改变 0/NaN/inf 权重的历史行为。
        single_rank_fast = bool(np.isfinite(one_weight) and np.isfinite(one_sign) and one_weight != 0)
        single_direction = float(np.sign(one_weight * one_sign))

    if single_rank_fast:
        prepared_values = pd.to_numeric(signal_work[synth_keys[0]], errors="coerce").to_numpy(dtype=float)
    else:
        prepared_values = build_composite_score(signal_work, synth_keys, weights=weights, rank_space=rank_space, signs=signs).to_numpy(dtype=float)

    # 每个信号日的成分股与排序结果只依赖当日截面，可一次算完。
    # 排序键与 pandas 一致：丢弃 NaN 打分，``mergesort`` 等价保证并列时
    # 保留原始行序（即当日截面在长表中的先后），不是任意顺序。
    ascending = True
    if single_rank_fast:
        # rank(pct=True) 是单调变换；单因子可直接按原值排序。
        # 方向为 0 时旧实现把有效值得分全置 0，稳定排序等于保留原顺序。
        ascending = single_direction > 0
        if single_direction == 0:
            prepared_values = np.where(np.isnan(prepared_values), np.nan, 0.0)
    ranked_codes = _rank_signal_days(signal_work["code"].to_numpy(), signal_dates_normalized.to_numpy(), prepared_values, ascending)

    def _score(cross: pd.DataFrame) -> pd.DataFrame:
        """当日截面：直接返回预排序好的信号日成分股。

        Note:
            **必须带 ``score`` 列。** ``GroupEngine._rebalance_with_signal``
            会先校验 ``code``/``score`` 两列都在，再 ``sort_values("score")``。
            只给 ``code`` 会在引擎深处抛 ``KeyError: score_func 必须返回含
            'code' 与 'score' 列的表``，看不出是「我已排好序、不需要再排」。

            这里给的是**秩**（0..n-1）而不是原始打分：引擎会再排一次，
            用秩能让「已排好的顺序」在再排序时保持不变（稳定排序 + 严格递增）。
        """
        date = cross["date"].iloc[0]
        codes = ranked_codes.get(date)
        if codes is None:
            return pd.DataFrame({"code": np.asarray([], dtype=object), "score": np.asarray([], dtype=float)})
        return pd.DataFrame({"code": codes, "score": np.arange(len(codes), dtype=float)})

    engine = GroupEngine(n_groups=n_groups, freq=freq, adjusted=adjusted, score_func=_score)
    engine.cost = cost_profile(buy_comm, sell_comm)
    # **必须显式 add_frame**：``GroupEngine.run`` 不会自己装载数据，
    # 漏掉这一步会抛 ``RuntimeError: 请先调用 add_frame()``。
    engine.add_frame(data)
    result = engine.run(cash=cash)
    return result.frame


def cost_profile(buy_comm: float | None, sell_comm: float | None):
    """构造费率配置，**显式**补上最低佣金 —— 理由见 dashboard 里的同名函数。"""
    from quant1.config import DEFAULT_BUY_COMM, DEFAULT_SELL_COMM, MIN_COMMISSION
    from quant1.core.types import CostProfile

    return CostProfile(
        name="composite",
        buy=DEFAULT_BUY_COMM if buy_comm is None else float(buy_comm),
        sell=DEFAULT_SELL_COMM if sell_comm is None else float(sell_comm),
        min_commission=MIN_COMMISSION,
    )


def rolling_factor_selection(
    data: pd.DataFrame,
    specs: Sequence,
    freq: int = 20,
    step: int = 1,
    lookback_years: int = 2,
    min_abs_ic: float = DEFAULT_MIN_ABS_IC,
    max_factors: int | None = None,
    corr: pd.DataFrame | None = None,
    corr_threshold: float = 0.7,
    corr_from_training: bool = False,
    corr_sample_dates: int = DEFAULT_CORR_SAMPLE_DATES,
) -> pd.DataFrame:
    """**滚动（走前）因子选择**：每年只用**此前** N 年的 IC 来选因子。

    这是防止过拟合的正道：用全样本 IC 挑出来的因子，其 IC 本身就已经包含了
    「它在这段样本里表现好」的信息，再拿同一段样本回测等于自己考自己。

    Args:
        data: 已构造完因子列的长表。
        specs: 全部候选因子。
        freq: IC 收益窗口（交易日）。
        step: IC 调仓点间隔。
        lookback_years: 回看年数 ``N``。第 y 年用 ``[y-N, y-1]`` 的 IC。
        min_abs_ic: 训练集上 ``|IC|`` 低于该值的因子不选。
        max_factors: 每年最多选几个（按 ``|IC_IR|`` 取前 N）。
        corr: 因子相关矩阵，给了就顺便剔除冗余。**必须只含训练期信息**。
        corr_threshold: 相关阈值。
        corr_from_training: 为 ``True`` 且未传 ``corr`` 时，按**每个目标年的
            训练窗口**现算截面相关矩阵。默认 ``False``（不传 ``corr`` 就完全
            不去冗余）。
        corr_sample_dates: 现算相关时最多采样多少个交易日。

    Returns:
        pd.DataFrame: 每个**目标年**一行，列含 ``year`` / ``factors``（选中
        因子列表）/ ``n_factors`` / ``train_years`` / ``train_ic``（因子名 ->
        训练期平均 IC）/ ``signs``（因子名 -> ``+1``/``-1``）。训练区间不足
        的年份不出现。

    Raises:
        ValueError: ``lookback_years < 1``，或 ``corr`` 与 ``corr_from_training``
            同时给出。

    Note:
        ``signs`` 是给下游合成打分用的**方向符号** —— 让下游不必再去目标年
        重算 IC（那正是最隐蔽的一处前视污染）。

        ``lookback_years=1`` 最激进（只用去年），``>=3`` 更稳但可用年份更少。
        5 年样本配 ``lookback_years=2`` 只能产出 3 个可用年份。

        这里只输出**因子清单**，不直接给收益 —— 调用方应拿每一年的清单去跑
        :func:`composite_group_backtest`，才能得到真正的样本外表现。
    """
    from quant1.factors.dashboard import factor_correlation_pairs, factor_ic_table

    if lookback_years < 1:
        raise ValueError(f"lookback_years 必须 >= 1，收到 {lookback_years}")
    if corr_from_training and corr is not None:
        raise ValueError("corr 与 corr_from_training 只能二选一：前者由调用方提供，后者按训练窗口现算")

    empty = pd.DataFrame(columns=["year", "factors", "n_factors", "train_years", "train_ic", "signs"])

    table = factor_ic_table(data, specs, freq=freq, step=step, by_year=True)
    if table.empty:
        return empty

    year_cols = sorted(c for c in table.columns if c.startswith("IC_") and c[3:].isdigit())
    if len(year_cols) <= lookback_years:
        return empty

    # 因子名 -> 各年 IC
    ic_by_year: dict[str, dict[int, float]] = {}
    strength_all: dict[str, float] = {}
    for _, row in table.iterrows():
        name = str(row["factor"])
        ic_by_year[name] = {int(c[3:]): float(row[c]) for c in year_cols if pd.notna(row[c])}
        strength_all[name] = abs(float(row["IC_IR"])) if pd.notna(row["IC_IR"]) else 0.0

    # 只转换一次：每个目标年都要用它在训练窗口里切片。
    year_values = pd.to_datetime(data["date"]).dt.year.to_numpy()

    rows = []
    for pos in range(lookback_years, len(year_cols)):
        target_year = int(year_cols[pos][3:])
        train_years = [int(year_cols[k][3:]) for k in range(pos - lookback_years, pos)]

        # 只用训练年份算 IC 均值与稳定性 → 不含目标年信息
        scored: list[tuple[str, float, float]] = []
        for name, per_year in ic_by_year.items():
            vals = [per_year[y] for y in train_years if y in per_year]
            if len(vals) < max(1, lookback_years):
                continue
            mean_ic = float(np.mean(vals))
            if abs(mean_ic) < min_abs_ic:
                continue
            std = float(np.std(vals, ddof=1)) if len(vals) > 1 else float("nan")
            ic_ir = mean_ic / std if std and std > 1e-12 else float("nan")
            # 稳定性取训练期 IR；样本太少（只有 1 年）时用 |IC| 兜底排序
            score = abs(ic_ir) if ic_ir == ic_ir else abs(mean_ic)
            scored.append((name, mean_ic, score))

        scored.sort(key=lambda t: -t[2])
        picked = [name for name, _, _ in scored]

        # 可选：剔除与已选因子高度相关的。两种来源都只允许训练期信息：
        #   * ``corr`` 由调用方提供（必须已按训练期算好）；
        #   * ``corr_from_training=True`` 时在这里按 train_years 现算。
        active_corr: pd.DataFrame | None = None
        train_data: pd.DataFrame | None = None
        if corr is not None and not corr.empty:
            active_corr = corr
        elif corr_from_training and corr_threshold < 1.0:
            # 惰性模式：不预先算完整 N×N 矩阵，只在去冗余循环真正需要某对时
            # 才算那一对。实测 119 因子 × 40 采样日时完整矩阵占整个回测
            # 54.6s/91.0s = 60%（pandas 的 spearman 在大量 NaN 下走慢路径）。
            train_mask = np.isin(year_values, train_years)
            candidate_data = data.loc[train_mask]
            if not candidate_data.empty:
                train_data = candidate_data

        if active_corr is not None and not active_corr.empty:
            kept: list[str] = []
            for name in picked:
                if name not in active_corr.index:
                    # 相关矩阵里没有这个因子（例如训练窗口内全缺失）：保守保留，
                    # 不能因为「查不到」就当作「不相关」而剔除。
                    kept.append(name)
                    continue
                # NaN 表示「该因子对在采样日没有有效截面」，不是「相关为 0」；
                # 把它当成高相关而剔除会无声丢掉因子，所以保守保留。
                pairs = [active_corr.loc[name, k] for k in kept if k in active_corr.columns]
                if all(pd.isna(value) or abs(float(value)) < corr_threshold for value in pairs):
                    kept.append(name)
            picked = kept
        elif train_data is not None:
            # 惰性去冗余：每步只算「当前候选 vs 已保留」这一组对。
            # ``max_factors`` 达到后立即停止，这也是完整矩阵模式下被浪费的部分。
            kept = []
            for name in picked:
                if max_factors is not None and len(kept) >= max_factors:
                    break
                if not kept:
                    kept.append(name)
                    continue
                needed = [(name, k) for k in kept]
                got = factor_correlation_pairs(train_data, specs, needed, sample_dates=corr_sample_dates)
                if all(pd.isna(v) or abs(float(v)) < corr_threshold for v in (got.get(p, float("nan")) for p in needed)):
                    kept.append(name)
            picked = kept

        if max_factors is not None:
            picked = picked[:max_factors]
        if not picked:
            continue
        ic_of = {name: mean for name, mean, _ in scored}
        rows.append(
            {
                "year": target_year,
                "factors": picked,
                "n_factors": len(picked),
                "train_years": f"{train_years[0]}-{train_years[-1]}",
                "train_ic": {name: ic_of[name] for name in picked},
                "signs": {name: (1.0 if ic_of[name] >= 0 else -1.0) for name in picked},
            }
        )
    return pd.DataFrame(rows, columns=["year", "factors", "n_factors", "train_years", "train_ic", "signs"])


def group_backtest_attribution(values: pd.DataFrame, column: str = "group_5", window_years: int = 3) -> dict[str, object]:
    """把分组回测的净值曲线交给 :mod:`quant1.metrics.attribution` 做年度归因。

    这是「因子研究」与「绩效归因」的接缝：:func:`composite_group_backtest`
    返回各组净值，这里直接把某一组（默认最高分组）按自然年切开，给出逐年
    收益 / 贡献 / 最大回撤 / 夏普 —— 用来回答「这个多因子组合的收益是哪几年
    赚的」，而不只是一个总收益数字。

    Args:
        values: 净值表（索引为日期）。
        column: 要归因的净值列，默认 ``"group_5"``。
        window_years: 滚动窗口年数，``0`` 表示不计算。

    Returns:
        dict: ``yearly`` / ``rolling`` / ``text`` / ``total_return``。

    Raises:
        ValueError: ``column`` 不在净值表中。

    Note:
        年度收益**几何链接后精确等于总收益** —— 这里只是把同一条净值曲线按年
        切开再链接，没有重新撮合，所以不存在跨年强制平仓带来的误差。
    """
    from quant1.metrics.attribution import attribution_as_text, rolling_windows, yearly_attribution

    if column not in values.columns:
        raise ValueError(f"净值列 {column!r} 不存在，可用列：{list(values.columns)}")

    work = values.rename(columns={column: "strategy_value"})[["strategy_value"]]
    yearly = yearly_attribution(work, column="strategy_value")
    rolling = rolling_windows(work, window_years=window_years) if window_years and window_years > 0 else None
    return {
        "yearly": yearly,
        "rolling": rolling,
        "text": attribution_as_text(yearly, rolling),
        "total_return": float(values[column].iloc[-1] - 1.0) if len(values) else float("nan"),
    }


def walk_forward_composite(
    data: pd.DataFrame,
    specs: Sequence,
    freq: int = 20,
    lookback_years: int = 2,
    min_abs_ic: float = DEFAULT_MIN_ABS_IC,
    max_factors: int | None = DEFAULT_MAX_FACTORS,
    n_groups: int = 5,
    corr_threshold: float = DEFAULT_CORR_THRESHOLD,
    buy_comm: float | None = None,
    sell_comm: float | None = None,
    best_group: int | None = None,
    corr_from_training: bool = False,
    corr_sample_dates: int = DEFAULT_CORR_SAMPLE_DATES,
    cash: float = 10_000_000,
) -> dict[str, object]:
    """**滚动窗口多因子复合策略**：每年用过去 N 年选因子，下一年用它交易。

    这是把「因子研究」真正落地成可交易策略的关键一步。前视偏差有两个入口，
    这里都堵住了：

    1. **选因子**只能用 ``year - lookback .. year - 1`` 的 IC
       （:func:`rolling_factor_selection` 内部已按年切分）；
    2. **调仓**用的是当日收盘算出的打分，但成交在次日开盘
       （:class:`~quant1.factors.groups.GroupEngine` 的既有约定）。

    Args:
        data: 已构造完因子列的长表，需含 ``date``/``code``/``open``/``close``/
            ``hfq_close``。必须横跨至少 ``lookback_years + 1`` 个自然年。
        specs: 候选因子池。
        freq: 调仓间隔（交易日）。
        lookback_years: 选因子用的历史年数。
        min_abs_ic: 入选因子的最低 ``|IC|``。
        max_factors: 每年最多选几个因子。
        n_groups: 分组数。
        corr_threshold: 剔除高相关因子时的阈值。
        corr_from_training: 为 ``True`` 时按**每个目标年的训练窗口**现算截面
            相关矩阵来去冗余。
        corr_sample_dates: 现算相关时最多采样多少个交易日。
        buy_comm: 买入费率。
        sell_comm: 卖出费率。
        best_group: 用哪一组代表多因子组合，``None`` 表示最高分位
            ``n_groups``。**默认值在 A 股 2018-2025 上不是最优**（见下方 Note）。
        cash: 初始资金。

    Returns:
        dict[str, object]: ``selection`` / ``values`` / ``score`` / ``yearly`` /
        ``attribution`` / ``text``。

    Raises:
        ValueError: 缺列、数据横跨年份不足，或滚动打分全为空。

    Note:
        **默认 ``best_group=n_groups`` 是已知次优选择**：走前口径实测
        ``freq=5`` 时 group_3 最好（1.280）而 group_5 只有 0.639，``freq=20``
        时 group_4 最好（1.557）而 group_5 是 1.250。截面因子是弱信号
        （IC 约 0.05，排序正确率仅 52%），极端分位对应的是极端风险而非最强
        alpha —— 最高分位是「动量最强/最贵」，最低分位是「跌最惨/可能有雷」，
        两端都差。传 ``best_group=3`` 或 ``4`` 可改用中间分位。

        本实现**不改默认值**（改了会让所有历史结果对不上），而是显式告警。
    """
    from quant1.factors.composite_backtest import build_composite_score

    # 引擎按次日开盘成交，缺 ``open`` 时会在 ``add_frame`` 深处抛
    # ``KeyError: "The following 'values' labels are not columns"``，
    # 看不出是哪一步出的问题。这里提前校验并点名缺哪列。
    missing = [col for col in ("date", "code", "open", "close", "hfq_close") if col not in data.columns]
    if missing:
        raise ValueError(f"walk_forward_composite 需要 date/code/open/close/hfq_close 列，缺少：{missing}")

    selection = rolling_factor_selection(
        data,
        specs,
        freq=freq,
        lookback_years=lookback_years,
        min_abs_ic=min_abs_ic,
        max_factors=max_factors,
        corr_threshold=corr_threshold,
        corr_from_training=corr_from_training,
        corr_sample_dates=corr_sample_dates,
    )
    if selection.empty:
        # ``selection`` 为空有两个完全不同的原因，旧提示一律归咎于「年份不够」，
        # 会让人在年份充足时反复检查日期范围。这里分开报告。
        years = sorted(pd.to_datetime(data["date"]).dt.year.unique().tolist())
        train_years = len(years) - lookback_years
        if train_years < 1:
            raise ValueError(f"数据不足以做滚动窗口：需要至少 {lookback_years + 1} 个自然年，当前只有 {years}")
        raise ValueError(
            f"滚动窗口没有选出任何因子：数据横跨 {len(years)} 个自然年（{years[0]}-{years[-1]}），"
            f"可训练年份 {train_years} 个，但所有候选因子的训练期 |IC| 都低于 "
            f"min_abs_ic={min_abs_ic}。可降低 min_abs_ic 或检查因子列是否有有效截面。"
        )

    # 逐行打分：每年用该年选中的因子，方向由**训练期** IC 符号决定。
    # 关键：``signs`` 来自 ``selection``（已在训练期内算好），**不**在这里
    # 重算 —— 若用目标年的 IC 定向就是直接偷看答案。
    year_of_row = pd.to_datetime(data["date"]).dt.year.to_numpy()
    score = pd.Series(np.nan, index=data.index, dtype=float)
    for row in selection.itertuples(index=False):
        factors = [f for f in row.factors if f in data.columns]
        if not factors:
            continue
        mask = year_of_row == int(row.year)
        if not mask.any():
            continue
        sub = data.loc[mask]
        signs = {f: float(row.signs.get(f, 1.0)) for f in factors}
        score.loc[mask] = build_composite_score(sub, factors, rank_space=True, signs=signs).to_numpy()

    if not np.isfinite(score.to_numpy()).any():
        raise ValueError("滚动打分全为空 —— 请检查候选因子是否真的在数据里")

    work = data.copy()
    work["composite"] = score
    # 只回测**有打分**的区间（首个可评估年份之后）—— 训练期没有打分，
    # 把它一起回测会得到一段「持股不动」的平坦净值，既无意义又容易被
    # 误读成「策略前一年不亏」。
    first_year = int(selection["year"].min())
    work = work[pd.to_datetime(work["date"]).dt.year >= first_year].reset_index(drop=True)

    values = composite_group_backtest(
        work,
        ["composite"],
        n_groups=n_groups,
        freq=freq,
        rank_space=True,
        cash=cash,
        buy_comm=buy_comm,
        sell_comm=sell_comm,
    )
    # 用哪一组代表多因子组合。默认仍是最高分位（向后兼容，有测试钉死），
    # 但**实测在 A 股上最高分位不是最好的那一组** —— 显式告警，让调用方
    # 自己决定，而不是悄悄给一个次优的默认。
    if best_group is None:
        best_group = n_groups
        logger.warning(
            "best_group 未指定，回退到最高分位 group_%d —— 这是已知次优选择："
            "2016-2025 实测 group_4 最好（5.87%%）而 group_5 是第 4（4.93%%）；"
            "2020-2025 group_5 是**最差**组（6.78%% vs 均值 8.46%%）。"
            "要正确口径请显式传 best_group=4（或 3）。",
            n_groups,
        )
    if not 1 <= best_group <= n_groups:
        raise ValueError(f"best_group 必须在 1..{n_groups} 之间，收到 {best_group}")
    best_col = f"group_{best_group}"
    attribution = group_backtest_attribution(values, column=best_col) if best_col in values.columns else {}

    # 逐年多空价差：用户习惯的「哪几年真的赚钱」视图。
    # 直接从同一条净值曲线切年 —— 与分别回测每年不同，这里不存在年边界
    # 重新撮合带来的噪声。
    yearly_rows: list[dict[str, object]] = []
    if best_col in values.columns and "group_1" in values.columns:
        year_index = pd.to_datetime(values.index).year
        for year in sorted(set(year_index)):
            mask = year_index == year
            top = values.loc[mask, best_col]
            bottom = values.loc[mask, "group_1"]
            if len(top) < 2:
                continue
            top_ret = float(top.iloc[-1] / top.iloc[0] - 1.0) * 100
            bottom_ret = float(bottom.iloc[-1] / bottom.iloc[0] - 1.0) * 100
            picked = selection.loc[selection["year"] == year, "factors"]
            # 列名保留 ``top_*`` 是向后兼容（已有调用方按此读），但实际指向
            # ``best_group`` 那一组 —— 传 ``best_group=3`` 时它就不是最高分了。
            yearly_rows.append(
                {
                    "year": int(year),
                    "top_return": top_ret,
                    "bottom_return": bottom_ret,
                    "spread": top_ret - bottom_ret,
                    "n_factors": int(selection.loc[selection["year"] == year, "n_factors"].iloc[0]) if len(picked) else 0,
                }
            )
    yearly = pd.DataFrame(yearly_rows)

    lines = [f"=== 滚动窗口选因子（每年用前 {lookback_years} 年）==="]
    for row in selection.itertuples(index=False):
        lines.append(f"  {int(row.year)}: {', '.join(row.factors)}")
    if not yearly.empty:
        lines.append("")
        lines.append("=== 逐年多空价差（样本外）===")
        for row in yearly.itertuples(index=False):
            lines.append(
                f"  {int(row.year)}: 选定组 {row.top_return:+.1f}% / 最低组 {row.bottom_return:+.1f}% → 价差 {row.spread:+.1f}pp ({int(row.n_factors)} 因子)"
            )
        avg = float(yearly["spread"].mean())
        wins = int((yearly["spread"] > 0).sum())
        lines.append(f"  平均 {avg:+.2f}pp，为正 {wins}/{len(yearly)} 年")
    if attribution.get("text"):
        lines.append("")
        lines.append(str(attribution["text"]))

    return {
        "selection": selection,
        "values": values,
        "score": score,
        "yearly": yearly,
        "attribution": attribution,
        "text": "\n".join(lines),
    }


__all__ = [
    "DEFAULT_CORR_SAMPLE_DATES",
    "DEFAULT_CORR_THRESHOLD",
    "DEFAULT_MAX_FACTORS",
    "DEFAULT_MIN_ABS_IC",
    "build_composite_score",
    "composite_group_backtest",
    "group_backtest_attribution",
    "rolling_factor_selection",
    "walk_forward_composite",
]
