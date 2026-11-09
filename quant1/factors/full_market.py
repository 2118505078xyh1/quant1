"""全市场多因子回测的编排层：加载 → 造因子 → 算 IC → 分组回测。

从旧项目 ``factors/full_market.py``（598 行）迁移。

**本模块不重写任何因子或回测逻辑** —— 它只是把已有四步串起来，并在中间
插入进度回调与取消检查点。这样 UI 展示的数字与因子看板、命令行跑出来的
**必然一致**（同一份实现）。

为什么需要这一层
----------------
UI 里若各自调四个函数，就没法在阶段之间报进度，也没法在用户点取消时在安全
位置停下。全市场实测 99 秒（1800 只 / 1990 年起），没有进度反馈用户会以为
卡死。

样本外口径是关键
----------------
**``train_end`` 的默认值是「自动走前」，不是全样本。**

全样本 IC 定方向 = 用将要预测的那段数据决定预测方向，所有指标都会一致地
好看。实测（260 只 / 2015-2026）同一套因子在全样本口径下样本内 **+7.09%/年**，
而改成走前口径后 2023-2026 变成 **−3.13%/年且反号**。

区间不足以做走前检验时**抛错，不静默退回全样本** —— 那会把有前视偏差的
结果伪装成正常结果。
"""

from __future__ import annotations

import logging
import time
import traceback
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from quant1.metrics.performance import TRADING_DAYS_PER_YEAR, safe_ratio

logger = logging.getLogger(__name__)

__all__ = [
    "MIN_DAYS_FOR_VERDICT",
    "MIN_OOS_YEARS",
    "MIN_TRAIN_YEARS",
    "STAGES",
    "FullMarketRequest",
    "FullMarketResult",
    "FullMarketRunner",
    "resolve_train_end",
    "split_sample_metrics",
    "stages",
    "summarize_groups",
    "summary_frame",
]

#: 四个阶段的展示名，顺序即执行顺序。
STAGES = ("加载行情", "构造因子", "计算 IC", "分组回测")

#: 自动走前的最小训练期（年）。
#:
#: 训练期短于 3 年时 IC 只有几十个点，ICIR 几乎没有判别力。
MIN_TRAIN_YEARS = 3.0

#: 自动走前的最小样本外（年）。
#:
#: 样本外短于 1 年时穿越不了一次完整的市场风格切换。
MIN_OOS_YEARS = 1.0

#: 判「样本足够做检验」的最小天数。
#:
#: 20 个交易日的年化收益标准误约 30%（日波动 6% 时），再少就无法区分
#: 「策略失效」与「运气不好」。
MIN_DAYS_FOR_VERDICT = 20


@dataclass
class FullMarketRequest:
    """一次全市场多因子回测的全部参数。

    Attributes:
        start_date: 回测起始日期。
        end_date: 回测结束日期。
        n_groups: 分组数。
        freq: 调仓间隔（交易日）。
        max_codes: 最多取多少只股票；``0`` 表示全市场。
        orthogonalize: 合成前是否逐日截面正交化。
        rank_space: 是否在秩空间合成。
        weight_by: 权重方式（``equal``/``ic``/``icir``）。
        train_end: **样本内截止日**（含当日），形如 ``"2022-12-31"``。

            * ``None``（默认）：**自动走前** —— 按 :func:`resolve_train_end`
              的规则从 ``start_date``/``end_date`` 推导切分点，保证样本外
              至少有 1 年。这是**正确的默认值**。
            * ``"full"``：**显式要求**全样本口径（不分段）。**含前视偏差**，
              因为因子方向由它自己将要预测的那段数据决定。仅在「快速看一眼
              全样本自洽结果」时使用，报告里必须标注口径。
            * 其它日期字符串：用该日作为切分点。

            非 ``"full"`` 时：因子**方向与权重只用** ``start_date..train_end``
            的 IC 决定，但回测仍在**全区间**跑 —— 这样才能把后半段的样本外
            表现与前半段对比。
    """

    start_date: str = "1990-01-01"
    end_date: str = "2026-12-31"
    n_groups: int = 5
    freq: int = 20
    max_codes: int = 0
    orthogonalize: bool = False
    rank_space: bool = True
    weight_by: str = "equal"
    train_end: str | None = None

    def resolved_train_end(self) -> str | None:
        """把 ``train_end`` 解析成实际使用的日期。

        Returns:
            ``str | None``: ``None`` 表示走全样本口径（仅当
            ``train_end == "full"``）；否则为 ``YYYY-MM-DD`` 形式的切分日。

        Raises:
            ValueError: 区间太短，无法同时满足「训练期 ≥ 3 年」与
                「样本外 ≥ 1 年」。此时**不静默退回全样本**。
        """
        return resolve_train_end(self.start_date, self.end_date, self.train_end)


def resolve_train_end(start_date: str, end_date: str, train_end: str | None) -> str | None:
    """把 ``train_end`` 参数解析成实际切分日。

    Args:
        start_date: 回测起始日。
        end_date: 回测结束日。
        train_end: 用户传入的 ``train_end``。

    Returns:
        ``str | None``: ``YYYY-MM-DD`` 切分日，或 ``None`` 表示全样本。

    Raises:
        ValueError: 区间不足 ``MIN_TRAIN_YEARS + MIN_OOS_YEARS`` 年，且用户
            没有显式指定 ``train_end``。

    Note:
        规则：

        * ``train_end == "full"`` → 返回 ``None``（全样本口径，调用方需自己标注）。
        * ``train_end`` 是具体日期 → 原样返回（**不做区间校验**）。用户显式
          指定的切分点应该被尊重，即使它落在区间外 —— 那样会得到空训练期
          并报错，比静默改切分点更容易发现。
        * ``train_end is None`` → **自动推导**：从 ``end_date`` 往前留
          ``MIN_OOS_YEARS`` 年作为样本外；若这样得到的训练期不足
          ``MIN_TRAIN_YEARS`` 年，改为从 ``start_date`` 往后加
          ``MIN_TRAIN_YEARS`` 年。两者无法同时满足时抛 ``ValueError``。

        **优先「从末尾留 1 年做样本外」** —— 样本外越近越能反映当下的市场
        结构。只有区间刚够时才退回「从头保证 3 年训练」。
    """
    if train_end is not None:
        return None if str(train_end).strip().lower() == "full" else str(train_end)

    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date)
    total_years = (end - start).days / 365.25
    required = MIN_TRAIN_YEARS + MIN_OOS_YEARS
    if total_years < required:
        raise ValueError(
            f"区间 {start_date} ~ {end_date} 只有 {total_years:.1f} 年，不足以做样本外检验"
            f"（需要至少 {required:.0f} 年 = 训练 {MIN_TRAIN_YEARS:.0f} 年 + 样本外 {MIN_OOS_YEARS:.0f} 年）。"
            "若确实要跑全样本口径，请显式传 train_end='full' 并自行承担前视偏差。"
        )

    candidate = end - pd.DateOffset(years=int(MIN_OOS_YEARS))
    train_years = (candidate - start).days / 365.25
    if train_years < MIN_TRAIN_YEARS:
        candidate = start + pd.DateOffset(years=int(MIN_TRAIN_YEARS))
    return candidate.strftime("%Y-%m-%d")


@dataclass
class FullMarketResult:
    """全市场回测的产出。

    Attributes:
        nav: 各分组净值（``group_1`` … ``group_N``）。
        ic_table: 因子 IC/ICIR 表（**训练期口径**；``train_end`` 为空时是全区间）。
        summary: 各分组绩效摘要。
        turnover: 各分组**逐日单边换手率**，与 ``nav`` 同形。
        is_metrics: 样本内/外一致性检验结果，见 :func:`split_sample_metrics`。
            全样本口径时为空字典。
        train_end_used: **实际使用**的切分日。``None`` 表示跑了全样本口径
            （含前视偏差）。**UI 必须把它展示出来** —— 读者有权知道这份报告
            是走前还是自洽。
        n_codes: 实际参与回测的股票数。
        n_rows: 载入的行数。
        elapsed: 总耗时（秒）。
        stage_times: 各阶段耗时。
        cancelled: 是否因取消而提前结束。
        error: 失败时的异常文本；成功为 ``None``。
    """

    nav: pd.DataFrame | None = None
    ic_table: pd.DataFrame | None = None
    summary: dict[str, Any] = field(default_factory=dict)
    turnover: pd.DataFrame | None = None
    is_metrics: dict[str, Any] = field(default_factory=dict)
    train_end_used: str | None = None
    n_codes: int = 0
    n_rows: int = 0
    elapsed: float = 0.0
    stage_times: dict[str, float] = field(default_factory=dict)
    cancelled: bool = False
    error: str | None = None

    @property
    def ok(self) -> bool:
        """是否成功产出净值（未取消、无错误、nav 非空）。"""
        return self.error is None and not self.cancelled and self.nav is not None and not self.nav.empty


def _segment_stats(part: pd.Series) -> tuple:
    """算一段净值的 ``(cagr, sharpe, max_dd, days)``。

    Args:
        part: 净值序列（调用方已按区间切好）。

    Returns:
        tuple: 样本不足时三项统计为 ``nan``，``days`` 仍是实际点数。

    Note:
        两段必须**各自归一化**（除以该段首值），否则样本外段会被样本内段的
        涨幅抬起来，看不出它自己涨没涨。

        ``ddof=1`` 需要至少 2 个观测，否则 numpy 发 RuntimeWarning 并返回
        nan。这里显式判断，让「样本太短」表现为 NaN 而不是一条警告。

        夏普的分母保护走 :func:`safe_ratio` 而不是手写 ``std > 0``：恒定净值
        时 std 是浮点噪声（实测 1e-18），手写判据会给出 1.28e14 的夏普。
        这个坑在绩效模块踩过一次，又在 ``summarize_groups`` 踩过一次 ——
        **所以不写第二份实现**。
    """
    if len(part) < 2 or float(part.iloc[0]) <= 0:
        return (float("nan"), float("nan"), float("nan"), len(part))

    norm = part / float(part.iloc[0])
    days = len(norm) - 1
    years = days / TRADING_DAYS_PER_YEAR
    cagr = float(norm.iloc[-1] ** (1 / years) - 1) if years > 0 and norm.iloc[-1] > 0 else float("nan")

    daily = norm.pct_change().to_numpy()[1:]
    std = float(daily.std(ddof=1)) if daily.size >= 2 else float("nan")
    scale = float(np.abs(daily).mean()) if daily.size else 0.0
    sharpe = safe_ratio(float(daily.mean()), std, scale) * (TRADING_DAYS_PER_YEAR**0.5)

    running = norm.cummax()
    max_dd = float((norm / running - 1).min())
    return (cagr, sharpe, max_dd, len(part))


def split_sample_metrics(nav: pd.DataFrame, train_end: str, *, column: str | None = None) -> dict[str, Any]:
    """把净值曲线按 ``train_end`` 切成样本内/外两段，对比它们的一致性。

    Args:
        nav: 各分组净值，index 为日期。
        train_end: 样本内截止日（含当日）。
        column: 用哪一列做检验；``None`` 表示最高分位 ``group_{N}``
            （列名中序号最大者）。

    Returns:
        dict: ``train_end``/``column``/``is_cagr``/``oos_cagr``/``is_sharpe``/
        ``oos_sharpe``/``is_max_dd``/``oos_max_dd``/``is_days``/``oos_days``/
        ``consistent``/``verdict``。

    Note:
        **为什么这是「一票否决项」**：样本内好看而样本外崩掉的策略就是过拟合。
        前面所有指标（超额、Sharpe、Calmar）在过拟合策略上都可能很漂亮 ——
        因为它们算的是**同一段**被拟合过的数据。只有把后段单独拎出来，
        才能看出它到底学到了什么。

        切分点是 ``train_end`` **之后第一个交易日**。

        ``consistent`` 的判据是「两段 CAGR 同号**且**样本外不低于样本内的一半」。
        只要求「不低一半」而不是「不低于」，是因为两段的市场环境本就不同，
        完全要求不低于会把「样本外微降」误判成失效。

        任一段不足 :data:`MIN_DAYS_FOR_VERDICT` 天时 ``consistent=None``
        —— **不下结论，不是判失败**。「没检验」与「检验了但不一致」在 UI 上
        必须区分显示。
    """
    out: dict[str, Any] = {
        "train_end": str(train_end),
        "column": "",
        "is_cagr": float("nan"),
        "oos_cagr": float("nan"),
        "is_sharpe": float("nan"),
        "oos_sharpe": float("nan"),
        "is_max_dd": float("nan"),
        "oos_max_dd": float("nan"),
        "is_days": 0,
        "oos_days": 0,
        "consistent": None,
        "verdict": "样本不足，无法检验",
    }
    if nav is None or nav.empty:
        return out

    if column is None:
        groups = [c for c in nav.columns if str(c).startswith("group_")]
        if not groups:
            return out
        # 取序号最大的那一列（最高分位），**而不是最后插入的列** ——
        # 列顺序取决于 DataFrame 的构造方式，不保证按组号排列。
        column = max(groups, key=lambda c: int(str(c).split("_")[-1]) if str(c).split("_")[-1].isdigit() else -1)
    out["column"] = str(column)
    if column not in nav.columns:
        return out

    series = nav[column].dropna()
    if not isinstance(series.index, pd.DatetimeIndex):
        try:
            series.index = pd.to_datetime(series.index)
        except (TypeError, ValueError):
            out["verdict"] = "净值索引不是日期，无法切分样本外"
            return out

    cut = pd.Timestamp(train_end)
    is_cagr, is_sharpe, is_dd, is_days = _segment_stats(series.loc[series.index <= cut])
    oos_cagr, oos_sharpe, oos_dd, oos_days = _segment_stats(series.loc[series.index > cut])
    out.update(
        {
            "is_cagr": is_cagr,
            "oos_cagr": oos_cagr,
            "is_sharpe": is_sharpe,
            "oos_sharpe": oos_sharpe,
            "is_max_dd": is_dd,
            "oos_max_dd": oos_dd,
            "is_days": int(is_days),
            "oos_days": int(oos_days),
        }
    )

    if is_days < MIN_DAYS_FOR_VERDICT or oos_days < MIN_DAYS_FOR_VERDICT or not (np.isfinite(is_cagr) and np.isfinite(oos_cagr)):
        out["verdict"] = "样本不足，无法检验"
        return out

    same_sign = (is_cagr > 0) == (oos_cagr > 0)
    holds_up = oos_cagr >= is_cagr * 0.5
    out["consistent"] = bool(same_sign and holds_up)
    if not same_sign:
        out["verdict"] = f"样本内外反号（IS {is_cagr:+.1%} / OOS {oos_cagr:+.1%}）—— 方向不可信"
    elif not holds_up:
        out["verdict"] = f"样本外明显衰减（IS {is_cagr:+.1%} / OOS {oos_cagr:+.1%}）—— 疑似过拟合"
    else:
        out["verdict"] = f"样本外保持一致（IS {is_cagr:+.1%} / OOS {oos_cagr:+.1%}）"
    return out


def summarize_groups(nav: pd.DataFrame, turnover: pd.DataFrame | None = None) -> dict[str, Any]:
    """按分组算展示用的绩效指标。

    Args:
        nav: 各分组净值。
        turnover: 各分组**逐日单边换手率**。``None`` 时不算换手。

    Returns:
        dict: ``{分组名: {...}}``，每项含 ``total_return``/``max_drawdown``/
        ``cagr``/``sharpe``；传了 ``turnover`` 时额外含
        ``annualized_turnover``。

    Note:
        本函数**不替代** :mod:`quant1.metrics.performance` 的完整绩效计算 ——
        分组回测的输出是净值曲线而非成交记录，拿不到交易笔数等指标。

        但「轻量」不等于「只要两列」：判断一个因子组合能不能用，至少要知道
        **年化多少、波动调整后多少、换手多少**。只给 ``total_return`` 与
        ``max_drawdown`` 时，一个年化 8% 但年换手 30 倍的组合看起来和
        年换手 2 倍的组合完全一样。

        年化用**几何**口径：``(1+total)**(244/天数) - 1``。用算术
        ``total * 244/天数`` 会在高收益段系统性高估 —— 实测 20 期 ±50% 交替
        时算术给 +5%、几何给 **−5.13%**。

        年化用**日收益个数**而不是净值点数 —— 245 个点只有 244 个收益。
        用 ``size`` 会把年化算小 1/245（实测 27.49% vs 真实 27.73%），
        而且这个偏差随样本长度变化，不是常数。
    """
    out: dict[str, Any] = {}
    for column in nav.columns:
        series = nav[column].dropna()
        if series.empty:
            continue
        first = float(series.iloc[0])
        total = float(series.iloc[-1] / first - 1.0) if first else 0.0
        drawdown = float((series / series.cummax() - 1.0).min())

        n = int(series.size) - 1
        if n >= 2 and first > 0 and series.iloc[-1] > 0:
            cagr = float((series.iloc[-1] / first) ** (TRADING_DAYS_PER_YEAR / n) - 1.0)
        else:
            cagr = float("nan")

        daily = series.pct_change().to_numpy()[1:]
        # 单点净值时 ``daily`` 是空数组，``.mean()`` 会发
        # ``RuntimeWarning: Mean of empty slice``。显式判空而不是靠警告。
        if daily.size >= 2:
            std = float(daily.std(ddof=1))
            mean = float(daily.mean())
            scale = float(np.abs(daily).mean())
        else:
            std = mean = scale = float("nan")
        sharpe = safe_ratio(mean, std, scale) * (TRADING_DAYS_PER_YEAR**0.5)

        item: dict[str, Any] = {"total_return": total, "max_drawdown": drawdown, "cagr": cagr, "sharpe": sharpe}
        if turnover is not None and column in turnover.columns:
            per_day = turnover[column].dropna()
            item["annualized_turnover"] = float(per_day.mean() * TRADING_DAYS_PER_YEAR) if not per_day.empty else float("nan")
        out[str(column)] = item
    return out


class FullMarketRunner:
    """把「加载 → 因子 → IC → 分组回测」串成一条可报进度、可取消的链路。

    Args:
        request: 回测参数。
        progress: ``(阶段序号, 阶段总数, 文本)`` 回调。
        should_stop: 返回 ``True`` 时在**阶段之间**停止。

    Note:
        四个阶段各由 ``factor_dashboard`` 的对应函数完成，本类只负责编排。
        **取消检查放在阶段之间**（不是阶段内部）—— 阶段内部中途停下会留下
        半成品数据，而阶段边界是天然的干净状态。
    """

    def __init__(
        self,
        request: FullMarketRequest,
        progress: Callable[[int, int, str], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> None:
        self._request = request
        self._progress = progress
        self._should_stop = should_stop

    def _say(self, stage_index: int, text: str) -> None:
        """发一条阶段进度。"""
        if self._progress is not None:
            self._progress(stage_index, len(STAGES), text)

    def _stopped(self) -> bool:
        """是否已被要求停止。"""
        return self._should_stop is not None and bool(self._should_stop())

    def run(self) -> FullMarketResult:
        """执行完整链路。

        Returns:
            FullMarketResult: 结果。**失败时 ``error`` 非空而不是抛异常** ——
            调用方（后台线程）需要把错误转成信号，不该让异常穿出线程。
        """
        # 延迟导入：``factor_dashboard`` 会拖进全市场加载与分组回测的重依赖，
        # 而本模块只是编排层，导入它不该顺带拉起那些。
        from quant1.factors import dashboard as fd

        result = FullMarketResult()
        started = time.perf_counter()
        req = self._request
        # 0 = 不限。不要传 10**9：加载函数只要 ``max_codes > 0`` 就会走
        # ``SELECT DISTINCT code ... LIMIT N`` 子查询，全市场白扫 800 万行。
        limit = req.max_codes if req.max_codes and req.max_codes > 0 else 0

        try:
            self._say(1, f"{STAGES[0]}... ({req.start_date} ~ {req.end_date}, {'全市场' if limit <= 0 else f'前 {limit} 只'})")
            t0 = time.perf_counter()
            specs = fd.default_factor_specs()
            raw = fd.load_cross_section(req.start_date, req.end_date, specs, max_codes=limit)
            result.stage_times[STAGES[0]] = time.perf_counter() - t0
            result.n_rows = len(raw)
            result.n_codes = int(raw["code"].nunique()) if "code" in raw else 0
            if raw.empty:
                result.error = f"区间 {req.start_date} ~ {req.end_date} 内没有行情数据"
                return result
            if self._stopped():
                result.cancelled = True
                return result

            self._say(2, f"{STAGES[1]}... ({result.n_codes} 只 / {result.n_rows:,} 行)")
            t0 = time.perf_counter()
            # 全市场 800 万行 × 23 列约 0.86GB；raw 在构造完因子后不再使用，
            # 传 inplace=True 省掉整表副本。del 只删别名，防止后续误用。
            data = fd.build_factor_dataframe(raw, specs, inplace=True)
            del raw
            result.stage_times[STAGES[1]] = time.perf_counter() - t0
            if self._stopped():
                result.cancelled = True
                return result

            self._say(3, f"{STAGES[2]}... (freq={req.freq})")
            t0 = time.perf_counter()
            # **样本外口径的关键一步**：IC 只在训练期算。
            # 旧实现用全区间 IC 定方向/权重，等于把未来的信息泄回过去 ——
            # 那样算出的超额都是假的。
            # 不要在这里 ``data.loc[dates <= cut]``：全市场训练期切片约
            # 1.27GB，而 IC 计算能只构建训练期的面板，既保持同样的数值口径，
            # 又省掉整表副本。
            cut = req.resolved_train_end()
            if cut and not (data["date"] <= pd.Timestamp(cut)).any():
                result.error = f"训练期 {req.start_date} ~ {cut} 内没有数据，无法算 IC"
                return result
            ic_table = fd.factor_ic_table(data, specs, freq=req.freq, end_date=cut)
            result.ic_table = ic_table
            result.train_end_used = cut
            result.stage_times[STAGES[2]] = time.perf_counter() - t0
            if self._stopped():
                result.cancelled = True
                return result

            keys = [spec.key for spec in specs if spec.key in data.columns]
            if not keys:
                result.error = "没有可用的因子列"
                return result

            self._say(4, f"{STAGES[3]}... ({len(keys)} 个因子, {req.n_groups} 组)")
            t0 = time.perf_counter()
            nav, turnover = fd.composite_group_backtest(
                data,
                keys,
                n_groups=req.n_groups,
                freq=req.freq,
                orthogonalize=req.orthogonalize,
                rank_space=req.rank_space,
                ic_table=ic_table,
                weight_by=req.weight_by,
                return_turnover=True,
            )
            result.stage_times[STAGES[3]] = time.perf_counter() - t0
            result.nav = nav
            result.turnover = turnover
            result.summary = summarize_groups(nav, turnover=result.turnover)
            # 样本内/外一致性：回测跑的是**全区间**，但方向来自训练期，
            # 因此后半段是真正的样本外。这是唯一能发现过拟合的指标。
            if cut:
                result.is_metrics = split_sample_metrics(nav, cut)
        except Exception:
            result.error = traceback.format_exc()
        result.elapsed = time.perf_counter() - started
        return result


def stages() -> Sequence[str]:
    """返回阶段名列表（供 UI 建阶段清单）。

    Returns:
        tuple[str, ...]: 四个阶段名。
    """
    return STAGES


#: ``summary_frame`` 的输出列（顺序固定）。
SUMMARY_COLUMNS = (
    "group",
    "total_return",
    "cagr",
    "sharpe",
    "max_drawdown",
    "annualized_turnover",
    "is_cagr",
    "oos_cagr",
    "consistent",
    "verdict",
)


def summary_frame(result: FullMarketResult) -> pd.DataFrame:
    """把分组摘要转成可排序的表格。

    Args:
        result: :meth:`FullMarketRunner.run` 的产出。

    Returns:
        pd.DataFrame: 无结果时返回带完整列名的空表（保持列稳定，调用方
        不必判空就能直接取列）。

    Note:
        这张表是判断「这个因子组合能不能用」的主界面，因此列要够判断。
        只给 ``total_return``/``max_drawdown`` 时，一个年化 8% 但年换手
        30 倍的组合看起来和年换手 2 倍的组合**完全一样**。

        ``consistent`` 缺失时保持 ``None`` 而不是 ``False``：样本不足（任一段
        < 20 天）或根本没跑检验时 :func:`split_sample_metrics` 不会写这个键。
        若在这里填 ``False`` 就会把「没检验」显示成「不一致」—— 一次误判
        足以让人放弃一个本来可用的因子。

        只在确实算过换手时才保留 ``annualized_turnover`` 列 —— 否则会给
        调用方一列全 NaN 的假列。
    """
    is_m = result.is_metrics or {}
    rows: list[dict[str, Any]] = []
    for group, metrics in result.summary.items():
        row: dict[str, Any] = {"group": group, **metrics}
        same = is_m.get("column") == group
        row["is_cagr"] = is_m.get("is_cagr") if same else float("nan")
        row["oos_cagr"] = is_m.get("oos_cagr") if same else float("nan")
        row["consistent"] = is_m.get("consistent") if same else None
        row["verdict"] = is_m.get("verdict") if same else ""
        rows.append(row)

    columns = list(SUMMARY_COLUMNS)
    frame = pd.DataFrame(rows)
    if "annualized_turnover" not in frame.columns:
        columns.remove("annualized_turnover")
    # 分两步：``reindex`` 补齐缺失列（空结果时一行数据都没有，直接按列名取
    # 会 KeyError），再显式取子集删掉多余列 —— ``reindex`` 本身只**重排**不
    # 删除，``summarize_groups`` 的键将来若增加，多出的键会漏进表格把数值列
    # 挤歪。
    return frame.reindex(columns=columns)[columns]
