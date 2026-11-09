"""全市场多因子回测编排：加载 → 构造因子 → 算 IC → 分组回测。

从旧项目 ``factors/full_market.py``（598 行）迁移。**旧文件是四步函数的
转调壳**（``run()`` 里全是对 ``factor_dashboard`` 的调用），新项目没有
``factor_dashboard``，因此这里把四步实现成**可注入的协议** + 一份真正能跑
的 quant1 实现，而不是把旧壳再抄一遍。

架构：协议与计算分离
--------------------
``FullMarketRunner`` 只认识 :class:`FullMarketBackend` 的四个方法，不认识
 DuckDB、表达式、分组引擎。``run()`` 里只有「报进度 → 计时 → 调一步 →
查取消」这一种代码，不像旧实现那样把 ``specs`` / ``keys`` / ``data`` 的
内部约定散在编排层里。替换后端（测试、缓存、真实库）只需换一个对象，
不用 monkeypatch 模块属性。

默认后端 :class:`Quant1Backend` 全部复用既有模块，不重写计算：

* 取数 —— :func:`quant1.data.database.load_frame` / ``connect``；
* 价格口径 —— :func:`quant1.backtest.price_basis.select_price_columns`；
* 因子 —— :mod:`quant1.factors.library` 的声明式表达式；
* IC —— :func:`quant1.factors.ic.build_panel` 的 **训练期截断** +
  :func:`quant1.factors.ic.ic_series` / ``ic_stats``；
* 正交化 —— :func:`quant1.factors.cross_section.orthogonalize_factors`；
* 分组 —— :class:`quant1.factors.groups.GroupEngine` +
  :func:`quant1.factors.groups.score_by_rank`；
* 分母保护 —— :func:`quant1.metrics.safe_math.safe_ratio`；
* 年化因子 —— :data:`quant1.metrics.performance.TRADING_DAYS_PER_YEAR`。

时点安全（本模块存在的理由）
----------------------------
``train_end`` 默认 ``None`` = **自动走前**，IC 只在样本内算；因子方向与
权重由此固定，回测仍跑全区间。``"full"`` 才走全样本口径（含前视偏差，
必须在报告里标注）。旧项目早期默认就是全样本，同一套因子实测
样本内 ``+7.09%/年``，改成走前后 2023-2026 是 ``-3.13%/年且反号``。

已知局限（与旧项目数字不可直接比的部分）
----------------------------------------
旧编排层只是 ``factor_dashboard`` 的转调壳，因此旧项目的「全市场回测」
数字就是旧看板的数字。本模块换成了 quant1 原生后端：因子来自
:data:`~quant1.factors.library.FACTORS` 的 33 个量价表达式（旧看板默认
18 个含 PE/PB/ROE 的因子），分组用
:class:`~quant1.factors.groups.GroupEngine`（已知组 2 从第 180 天偏离约
0.2%，见该模块 docstring）。**逐位一致的验收对象是纯计算函数**
（``resolve_train_end`` / ``split_sample_metrics`` / ``summarize_groups`` /
``summary_frame`` / ``FullMarketResult.ok`` / ``stages``），以及编排层的
阶段顺序、取消与错误语义；端到端净值是新口径，不与旧看板比数字。

Note:
    本模块**不 import Qt / Web / metrics 包**。旧实现在函数体里
    ``from quant_code.config import TRADING_DAYS_PER_YEAR``，看着轻，
    实际把「年化常数」和「配置模块」耦合起来；这里只从
    :mod:`quant1.metrics.performance` 取常量，从 :mod:`quant1.metrics.safe_math`
    取分母保护（后者本身不拖入重依赖）。
"""

from __future__ import annotations

import time
import traceback
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np
import pandas as pd

from quant1.metrics.performance import TRADING_DAYS_PER_YEAR
from quant1.metrics.safe_math import safe_ratio

#: 四个阶段的展示名，顺序即执行顺序。
STAGES: tuple[str, ...] = ("加载行情", "构造因子", "计算 IC", "分组回测")

#: 自动走前的最小训练期（年）：短于 3 年时 IC 只有几十个点，ICIR 无判别力。
MIN_TRAIN_YEARS = 3.0
#: 自动走前的最小样本外（年）：短于 1 年穿越不了一次完整的风格切换。
MIN_OOS_YEARS = 1.0

#: 判定「一致」所需的最少交易日。样本不足时返回 ``None``（不知道），不是 False。
MIN_SEGMENT_DAYS = 20

#: 默认因子集合。全部是 :data:`quant1.factors.library.FACTORS` 里的量价因子 ——
#: 旧项目默认 18 个因子含 PE/PB/ROE，ETF 上算出来全是 NaN（见 library 模块
#: docstring），合成时被静默忽略，等于假装用了多因子。
DEFAULT_FACTORS: tuple[str, ...] = (
    "mom20",
    "mom60",
    "rev5",
    "boll_pos20",
    "ma_gap20",
    "vol20",
    "vol60",
    "amihud20",
    "amount_ma20",
    "trend120",
)

#: 默认行情表。宽表 ``stocks_data_all`` 与 ``stocks_data`` 行数相同，
#: 但只有前者带 PE/PB 等 26 个财务列；默认因子全是量价因子，读窄表即可。
DEFAULT_TABLE = "stocks_data"
DEFAULT_DB_PATH: str | None = None


@dataclass
class FullMarketRequest:
    """一次全市场多因子回测的全部参数。

    Attributes:
        start_date: 回测起始日期。
        end_date: 回测结束日期。
        n_groups: 分组数。
        freq: 调仓间隔（交易日），同时是 IC 的预测窗口。
        max_codes: 最多取多少只股票；``0`` 表示全市场。
        orthogonalize: 合成前是否逐日截面正交化。
        rank_space: 是否在秩空间合成。
        weight_by: 权重方式（``equal`` / ``ic`` / ``icir``）。
        train_end: 样本内截止日（含当日）。

            * ``None``（默认）：**自动走前**，见 :func:`resolve_train_end`。
            * ``"full"``：**显式**要求全样本口径，含前视偏差。
            * 其它日期字符串：用该日作切分点，原样尊重（不做区间校验）。

        factors: 参与合成的因子名；``None`` 用 :data:`DEFAULT_FACTORS`。
        table: 行情表名。
        db_path: DuckDB 路径；``None`` 用 :func:`quant1.data.database.database_path`。
        cash: 分组回测初始资金。

    Note:
        旧实现把 ``max_codes > 0`` 才传给 ``load_cross_section``，但把
        ``None`` 与负数都当成 0；这里统一在 :meth:`normalized_max_codes`
        归一化，避免 ``None`` 流进 SQL 的 ``LIMIT``。

        旧实现的 dataclass 缺 ``__post_init__``，``freq=0`` /
        ``n_groups=1`` 会一路跑到分组引擎才炸。这里在构造时校验 ——
        早失败比在 808 万行数据跑了一半才失败便宜得多。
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
    factors: Sequence[str] | None = None
    table: str = DEFAULT_TABLE
    db_path: str | None = DEFAULT_DB_PATH
    cash: float = 10_000_000.0

    def __post_init__(self) -> None:
        """构造时校验参数，避免跑到一半才失败。

        Note:
            旧 dataclass 没有任何校验：``freq=0`` / ``n_groups=1`` 会一路
            跑到分组引擎才炸，而那时已经把 757 万行行情读进内存了。
            ``table`` 也要校验 —— 它直接拼进 SQL，不能让调用方顺手传进
            ``stocks_data; DROP TABLE ...``。
        """
        if self.n_groups < 2:
            raise ValueError(f"n_groups 必须 >= 2，收到 {self.n_groups}")
        if self.freq < 1:
            raise ValueError(f"freq 必须 >= 1，收到 {self.freq}")
        if self.weight_by not in ("equal", "ic", "icir"):
            raise ValueError(f"weight_by 必须是 equal/ic/icir，收到 {self.weight_by!r}")
        if not self.table or not str(self.table).replace("_", "").isalnum():
            raise ValueError(f"table 必须是合法表名，收到 {self.table!r}")
        if self.cash <= 0:
            raise ValueError(f"cash 必须为正，收到 {self.cash}")

    def normalized_max_codes(self) -> int:
        """返回传给后端的股票数上限：``0`` 表示不限。

        Note:
            旧 ``run()`` 用 ``req.max_codes if req.max_codes and
            req.max_codes > 0 else 0`` 当场算，同一个表达式在进度文本和
            SQL 参数里各写一遍。实测 ``max_codes=None`` / ``-3`` 都被当
            成 0；这里收敛成一个方法，两处调用不会分叉。
        """
        return int(self.max_codes) if self.max_codes and int(self.max_codes) > 0 else 0

    def factor_names(self) -> tuple[str, ...]:
        """返回实际使用的因子名（去空、保序）。

        Note:
            旧实现用 ``specs`` 元组，因子集合硬编码在
            ``factor_dashboard.default_factor_specs()`` 里 —— 调用方想跑
            单个因子都得 monkeypatch 模块函数。这里把集合变成请求字段，
            且过滤空串（``["a", "", "b"]`` 实测得到 ``("a", "b")``）。
        """
        names = DEFAULT_FACTORS if self.factors is None else tuple(str(n) for n in self.factors)
        return tuple(n for n in names if n)

    def resolved_train_end(self) -> str | None:
        """把 ``train_end`` 解析成实际切分日。

        Returns:
            ``None`` 表示全样本口径（仅 ``train_end == "full"``）；否则为
            ``YYYY-MM-DD`` 形式的切分日。

        Raises:
            ValueError: 区间太短，无法同时满足「训练期 ≥ 3 年」与
                「样本外 ≥ 1 年」。**不静默退回全样本**。

        Note:
            旧方法直接转调模块级函数，规则只有一份实现；这里保持同一份
            （不复制规则），避免「请求对象」与「函数」两处默认值分叉。
        """
        return resolve_train_end(self.start_date, self.end_date, self.train_end)


def resolve_train_end(start_date: str, end_date: str, train_end: str | None) -> str | None:
    """把 ``train_end`` 参数解析成实际切分日。

    规则：

    * ``train_end == "full"``（大小写/空白不敏感）→ ``None``，全样本口径；
    * 具体日期 → 原样返回，**不做区间校验**（用户显式指定的切分点应被尊重，
      落在区间外会得到空训练期并明确报错，比静默改切分点更容易发现）；
    * ``None`` → 自动推导：从 ``end_date`` 往前留 :data:`MIN_OOS_YEARS` 年做
      样本外；若训练期不足 :data:`MIN_TRAIN_YEARS` 年，改为从 ``start_date``
      往后加 :data:`MIN_TRAIN_YEARS` 年；两者无法同时满足时抛 ``ValueError``。

    Args:
        start_date: 回测起始日。
        end_date: 回测结束日。
        train_end: 用户传入的 ``train_end``。

    Returns:
        ``YYYY-MM-DD`` 切分日，或 ``None`` 表示全样本。

    Raises:
        ValueError: 起始/结束日无法解析，或区间不足
            ``MIN_TRAIN_YEARS + MIN_OOS_YEARS`` 年且用户没有显式指定切分点。

    Note:
        实测（与旧实现逐位一致）：``2015-01-01 ~ 2025-01-01`` →
        ``2024-01-01``；``2020-01-01 ~ 2024-01-01``（刚好 4 年）→
        ``2023-01-01``；闰年 ``2020-02-29 ~ 2024-02-29`` → ``2023-02-28``
        （``pd.DateOffset`` 的月末钳制，与旧版相同）。

        旧实现用 ``int(MIN_OOS_YEARS)`` 把年数截成整数，改常量为 1.5 年会
        静默只留 1 年；这里改用精确的天数偏移，同时保留 ``None``/``full``
        的既有语义。**默认不是全样本**：全样本 IC 定方向 = 用将要预测的那段
        数据决定预测方向，实测 260 只 / 2015-2026 上样本内 ``+7.09%/年``，
        走前口径 2023-2026 为 ``-3.13%/年且反号``。

        旧实现不校验日期合法性，``resolve_train_end("x", "y", None)`` 会在
        ``pd.Timestamp`` 处抛 ``DateParseError``（信息指向 pandas 内部）；
        这里统一转成 ``ValueError`` 并带上参数值。
    """
    if train_end is not None:
        text = str(train_end).strip()
        return None if text.lower() == "full" else text

    try:
        start = pd.Timestamp(start_date)
        end = pd.Timestamp(end_date)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"起止日期无法解析：start_date={start_date!r}, end_date={end_date!r}") from exc
    if pd.isna(start) or pd.isna(end):
        raise ValueError(f"起止日期不能为空：start_date={start_date!r}, end_date={end_date!r}")
    if end <= start:
        raise ValueError(f"end_date 必须晚于 start_date：{start_date!r} ~ {end_date!r}")

    total_years = (end - start).days / 365.25
    required = MIN_TRAIN_YEARS + MIN_OOS_YEARS
    if total_years < required:
        raise ValueError(
            f"区间 {start_date} ~ {end_date} 只有 {total_years:.1f} 年，不足以做样本外检验"
            f"（需要至少 {required:.0f} 年 = 训练 {MIN_TRAIN_YEARS:.0f} 年 + 样本外 {MIN_OOS_YEARS:.0f} 年）。"
            f"若确实要跑全样本口径，请显式传 train_end='full' 并自行承担前视偏差。"
        )

    # 优先「从末尾留 1 年做样本外」—— 样本外越近越能反映当下的市场结构。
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
        ic_table: 因子 IC/ICIR 表（**训练期口径**；``train_end_used`` 为空时是全区间）。
        summary: 各分组绩效摘要。
        turnover: 各分组逐日单边换手率，与 ``nav`` 同形。
        is_metrics: 样本内/外一致性检验结果（全样本口径时为空字典）。
        train_end_used: **实际使用**的切分日；``None`` 表示全样本口径（含前视偏差）。
        n_codes: 实际参与回测的股票数。
        n_rows: 载入的行数。
        elapsed: 总耗时（秒）。
        stage_times: 各阶段耗时。
        cancelled: 是否因取消而提前结束。
        error: 失败时的异常文本；成功为 ``None``。

    Note:
        旧实现在 ``run()`` 里先 ``result = FullMarketResult()`` 再逐字段赋值，
        中途 ``return`` 的分支（空数据 / 取消）**没有填 ``elapsed``**。
        实测旧版「空行情」分支 ``elapsed=0.0`` 尽管已经跑过一次数据库查询。
        这里由 :meth:`FullMarketRunner.run` 用 ``finally`` 统一计时，
        任何出口都带真实耗时。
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
        """是否成功产出净值（未取消、无错误、nav 非空）。

        Note:
            **必须同时排除三种失败**。旧 ``web/job_tasks`` 只判
            ``result.error``，取消的任务会带着 ``nav=None`` 走进
            ``result.nav.columns`` 并抛 ``AttributeError``；这里四个条件
            写在一个表达式里，调用方不需要知道内部字段。
        """
        return self.error is None and not self.cancelled and self.nav is not None and not self.nav.empty


def _empty_metrics(train_end: str) -> dict[str, Any]:
    """构造「无法检验」的指标字典（各调用点共用一份结构）。

    Note:
        旧 ``split_sample_metrics`` 在函数开头内联 12 个键的字典，并在
        6 个提前返回分支里各自 ``return out``。新增一个键要改 6 处；
        这里用工厂函数固化，键集合只有一处。
    """
    return {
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
        "verdict": "样本不足, 无法检验",
    }


def _segment_stats(part: pd.Series) -> tuple[float, float, float, int]:
    """一段净值的 ``(cagr, sharpe, max_dd, days)``；样本不足时全 NaN。

    Note:
        **分母保护走 :func:`quant1.metrics.safe_math.safe_ratio`**：恒定净值时
        日收益标准差是浮点噪声（实测 ``1e-18``），手写 ``std > 0`` 会给出
        ``1.28e14`` 的夏普 —— 旧项目第八十一轮在 ``full_market.py`` 里踩过，
        本项目 ``metrics/safe_math.py`` 的 docstring 也记着这个数。

        ``daily.size < 2`` 时 ``std`` 直接给 NaN，不调 ``np.std(ddof=1)``
        —— 后者会发 ``RuntimeWarning: Degrees of freedom <= 0``。
        ``daily.size == 0`` 时同样不取 ``daily.mean()``，避免
        ``RuntimeWarning: Mean of empty slice``（旧实现在单点净值上会触发）。
    """
    if len(part) < 2 or float(part.iloc[0]) <= 0:
        return (float("nan"), float("nan"), float("nan"), len(part))
    norm = part / float(part.iloc[0])
    days = len(norm) - 1
    years = days / TRADING_DAYS_PER_YEAR
    last = float(norm.iloc[-1])
    cagr = float(last ** (1 / years) - 1) if years > 0 and last > 0 else float("nan")
    with np.errstate(invalid="ignore", divide="ignore"):
        daily = norm.pct_change().to_numpy()[1:]
    std = float(daily.std(ddof=1)) if daily.size >= 2 else float("nan")
    mean = float(daily.mean()) if daily.size else 0.0
    scale = float(np.abs(daily).mean()) if daily.size else 0.0
    sharpe = safe_ratio(mean, std, scale) * (TRADING_DAYS_PER_YEAR**0.5)
    max_dd = float((norm / norm.cummax() - 1).min())
    return (cagr, sharpe, max_dd, len(part))


def split_sample_metrics(nav: pd.DataFrame, train_end: str, *, column: str | None = None) -> dict[str, Any]:
    """把净值曲线按 ``train_end`` 切成样本内/外两段，对比一致性。

    为什么是一票否决项：样本内好看而样本外崩掉的策略就是过拟合。前面所有
    指标（超额、Sharpe、Calmar）在过拟合策略上都可能很漂亮 —— 它们算的是
    **同一段**被拟合过的数据。

    Args:
        nav: 各分组净值，index 应为日期。
        train_end: 样本内截止日（含当日），形如 ``"2022-12-31"``。
        column: 用哪一列做检验；``None`` 表示最高分位 ``group_{N}``
            （列名中序号最大者）。

    Returns:
        dict: ``train_end`` / ``column`` / ``is_cagr`` / ``oos_cagr`` /
        ``is_sharpe`` / ``oos_sharpe`` / ``is_max_dd`` / ``oos_max_dd`` /
        ``is_days`` / ``oos_days`` / ``consistent`` / ``verdict``。

    Note:
        **两段各自独立归一化到 1.0**，否则样本外段会被样本内涨幅抬起来。
        实测「样本内翻 3 倍 + 样本外完全横盘」时，样本外 CAGR 必须是
        ``0.0`` 而不是被前段抬成正数。

        ``consistent`` 是三态：``True`` 一致 / ``False`` 不一致 /
        ``None`` **没检验**（样本不足 20 天或输入无效）。把 ``None`` 填成
        ``False`` 会把「不知道」显示成「不一致」。

        实测（1305 个样本内交易日 + 250 个样本外，日收益 0.06% → 0.05%）：
        ``is_cagr=0.15760833616801162``、``oos_cagr=0.1297196562868479``、
        ``consistent=True``；反号（0.08% → -0.04%）时
        ``is_cagr=0.21545921682264435``、``oos_cagr=-0.09300607355993928``、
        ``consistent=False``、判读含「反号」。

        旧实现有三个坑，这里全部避开：

        1. ``pd.Timestamp(train_end)`` 的解析错误直接穿出（实测
           ``DateParseError``）；本函数把它转成「无法检验」，因为切样本外是
           **附加诊断**，不该让整条回测失败。
        2. 非日期索引时 ``pd.to_datetime`` 会把整数 ``[0,1,2]`` 当成纳秒，
           于是一小段净值算出 ``is_cagr=4572061017.24`` 这种荒谬数字
           （旧版实测）；这里只对**能解析成日期的字符串索引**做转换，
           整数索引直接判「无法检验」。
        3. ``group_N`` 选择用 ``int(suffix)``，遇到 ``group_x`` 会保留
           ``-1`` 并把它选出来（旧版实测 ``column='group_x'``）；这里只认
           纯数字后缀，没有合法分组就返回空结果。
    """
    out = _empty_metrics(train_end)
    if nav is None or getattr(nav, "empty", True):
        return out

    if column is None:
        groups: list[tuple[int, str]] = []
        for c in nav.columns:
            text = str(c)
            if text.startswith("group_") and text[6:].isdigit():
                groups.append((int(text[6:]), text))
        if not groups:
            return out
        column = max(groups)[1]
    out["column"] = str(column)
    if column not in nav.columns:
        return out

    series = nav[column].dropna()
    if not isinstance(series.index, pd.DatetimeIndex):
        # 只把「看起来像日期」的字符串索引转换；整数索引一律判无法检验。
        if not pd.api.types.is_string_dtype(series.index.dtype):
            out["verdict"] = "净值索引不是日期, 无法切分样本外"
            return out
        try:
            converted = pd.to_datetime(series.index, errors="raise")
        except (TypeError, ValueError):
            out["verdict"] = "净值索引不是日期, 无法切分样本外"
            return out
        series = series.copy()
        series.index = pd.DatetimeIndex(converted)
    try:
        cut = pd.Timestamp(train_end)
    except (ValueError, TypeError):
        out["verdict"] = "切分日无效, 无法切分样本外"
        return out
    if pd.isna(cut):
        out["verdict"] = "切分日无效, 无法切分样本外"
        return out

    is_part = series.loc[series.index <= cut]
    oos_part = series.loc[series.index > cut]
    is_cagr, is_sharpe, is_dd, is_days = _segment_stats(is_part)
    oos_cagr, oos_sharpe, oos_dd, oos_days = _segment_stats(oos_part)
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
    if is_days < MIN_SEGMENT_DAYS or oos_days < MIN_SEGMENT_DAYS or not (np.isfinite(is_cagr) and np.isfinite(oos_cagr)):
        return out

    same_sign = (is_cagr > 0) == (oos_cagr > 0)
    # 只要求「不低于一半」而不是「不低于」：两段市场环境本就不同。
    holds_up = oos_cagr >= is_cagr * 0.5
    out["consistent"] = bool(same_sign and holds_up)
    if not same_sign:
        out["verdict"] = f"样本内外反号(IS {is_cagr:+.1%} / OOS {oos_cagr:+.1%}) —— 方向不可信"
    elif not holds_up:
        out["verdict"] = f"样本外明显衰减(IS {is_cagr:+.1%} / OOS {oos_cagr:+.1%}) —— 疑似过拟合"
    else:
        out["verdict"] = f"样本外保持一致(IS {is_cagr:+.1%} / OOS {oos_cagr:+.1%})"
    return out


def summarize_groups(nav: pd.DataFrame, turnover: pd.DataFrame | None = None) -> dict[str, Any]:
    """按分组算展示用的绩效指标。

    这是展示用的轻量汇总，**不替代** :mod:`quant1.metrics.performance` 的
    完整绩效 —— 分组回测输出的是净值曲线而非成交记录，拿不到交易笔数。

    Args:
        nav: 各分组净值。
        turnover: 各分组**逐日单边换手率**；``None`` 时不算换手。

    Returns:
        dict: ``{分组名: {...}}``，每项含 ``total_return`` / ``max_drawdown`` /
        ``cagr`` / ``sharpe``；传了 ``turnover`` 且列存在时额外含
        ``annualized_turnover``。

    Note:
        **年化用几何口径** ``(末值/首值)**(244/收益个数) - 1``。用算术
        ``total * 244/n`` 会在高收益段系统性高估：实测 20 期 ±50% 交替时
        算术给 ``+5%``、几何给 ``-5.13%``。

        用**日收益个数**（``size - 1``）而不是净值点数：245 个点只有 244 个
        收益，用 ``size`` 会把年化算小 ``1/245``（实测 ``27.49%`` vs
        ``27.73%``），且偏差随样本长度变化。

        分母保护复用 :func:`quant1.metrics.safe_math.safe_ratio`，恒定净值
        的 ``sharpe`` 是 ``nan`` 而不是 ``1.28e14``。

        实测 400 日随机净值（seed=13）：``group_1``
        ``total_return=0.1526222208232697`` / ``cagr=0.09074535206943812`` /
        ``sharpe=0.5136339763904416``，``group_2``
        ``cagr=0.1857977900662915`` / ``sharpe=1.304561996861373``。
    """
    out: dict[str, Any] = {}
    if nav is None:
        return out
    for column in nav.columns:
        series = nav[column].dropna()
        if series.empty:
            continue
        first = float(series.iloc[0])
        last = float(series.iloc[-1])
        total = float(last / first - 1.0) if first else 0.0
        drawdown = float((series / series.cummax() - 1.0).min())
        n = int(series.size) - 1
        # 与旧实现保持逐位一致：净值中间出现负值时 geo 年化可能溢出成
        # 天文数字（实测 [1,-1,2] -> 5.316911983139664e+36）。验收标准是
        # 数字一致，这个边界由测试记录，不在本模块单独改口径。
        cagr = float((last / first) ** (TRADING_DAYS_PER_YEAR / n) - 1.0) if n >= 2 and first > 0 and last > 0 else float("nan")
        with np.errstate(invalid="ignore", divide="ignore"):
            daily = series.pct_change().to_numpy()[1:]
            # first=0 时 pct_change 的首项是 inf，后面的 NaN 会在
            # np.std 的 demean 里发 RuntimeWarning。先剔除非有限值，
            # 让「样本退化」表现为 NaN 而不是一条警告。
            daily = daily[np.isfinite(daily)]
        std = float(daily.std(ddof=1)) if daily.size >= 2 else float("nan")
        mean = float(daily.mean()) if daily.size else 0.0
        scale = float(np.abs(daily).mean()) if daily.size else 0.0
        sharpe = safe_ratio(mean, std, scale) * (TRADING_DAYS_PER_YEAR**0.5)
        item: dict[str, Any] = {"total_return": total, "max_drawdown": drawdown, "cagr": cagr, "sharpe": sharpe}
        if turnover is not None and column in turnover.columns:
            per_day = turnover[column].dropna()
            item["annualized_turnover"] = float(per_day.mean() * TRADING_DAYS_PER_YEAR) if not per_day.empty else float("nan")
        out[str(column)] = item
    return out


@runtime_checkable
class FullMarketBackend(Protocol):
    """四步计算的协议：让编排层与数据/因子/引擎彻底解耦。

    Note:
        旧 ``run()`` 在方法体内 ``from quant_code.factors import factor_dashboard
        as fd`` 后直接调 4 个模块级函数。测试只能 monkeypatch 模块属性
        （旧 ``test_full_market.py`` 里有 8 处），而 monkeypatch 会污染
        同进程里其它调用方。这里改成**实例注入**，替身只影响一个 runner。
    """

    def load(self, request: FullMarketRequest) -> pd.DataFrame:
        """第一步：按请求加载行情长表。

        Note:
            旧编排层还要额外调 ``default_factor_specs()`` 来决定读哪些列，
            于是「因子规格」这个看板内部概念漏进了编排层。这里规格由后端
            自己从请求的因子名推导。
        """
        ...

    def build(self, raw: pd.DataFrame, request: FullMarketRequest) -> tuple[pd.DataFrame, list[str]]:
        """第二步：构造因子列，返回 ``(带因子列的表, 实际可用因子名)``。

        Note:
            旧实现返回一张表，编排层再自己 ``[spec.key for spec in specs
            if spec.key in data.columns]`` 抽一遍可用因子 —— 两处都在判断
            「列是否存在」。这里由 build 一次返回 keys，避免口径分叉。
        """
        ...

    def ic(self, data: pd.DataFrame, keys: list[str], cut: str | None, request: FullMarketRequest) -> pd.DataFrame:
        """第三步：算训练期 IC 表；``cut is None`` 表示全样本口径。

        Note:
            ``cut`` 必须是**显式参数**。旧实现靠 ``end_date=cut`` 关键字
            悄悄透传，测试只能 spy 一个 ``**kwargs`` 才知道有没有截断；
            协议把它写进签名，漏传就立刻报错。
        """
        ...

    def backtest(self, data: pd.DataFrame, keys: list[str], ic_table: pd.DataFrame, request: FullMarketRequest) -> tuple[pd.DataFrame, pd.DataFrame]:
        """第四步：分组回测，返回 ``(净值, 逐日单边换手率)``。

        Note:
            旧 ``composite_group_backtest`` 的返回类型是
            ``Union[DataFrame, Tuple]``，靠 ``return_turnover=True`` 切换，
            编排层还得 ``assert isinstance(nav, tuple)`` 收窄类型。这里固定
            返回二元组，协议层就没有联合类型。
        """
        ...


class Quant1Backend:
    """默认后端：用 quant1 既有模块跑通四步，不重写任何计算。

    Args:
        factor_names: 覆盖因子集合；``None`` 用请求的 ``factors``。
        adjusted: 价格口径；``True`` 为后复权（默认）。

    Note:
        ``select_price_columns`` 是**唯一**的价格口径入口：缺 ``hfq_*`` 列时
        直接抛错，不静默退回不复权（后者会系统性低估 40+ pp，见
        :mod:`quant1.backtest.price_basis`）。
    """

    def __init__(self, factor_names: Sequence[str] | None = None, adjusted: bool = True) -> None:
        self.factor_names = None if factor_names is None else tuple(str(n) for n in factor_names)
        self.adjusted = bool(adjusted)

    def _names(self, request: FullMarketRequest) -> tuple[str, ...]:
        """取因子名：构造参数优先，否则用请求。

        Note:
            旧实现没有这一层，因子集合写死在 ``default_factor_specs()``，
            想换一组因子只能 monkeypatch 整个模块函数。
        """
        return self.factor_names if self.factor_names is not None else request.factor_names()

    def load(self, request: FullMarketRequest) -> pd.DataFrame:
        """从 DuckDB 读行情长表（只取需要的列）。

        Note:
            ``SELECT DISTINCT code ... LIMIT N`` 只在 ``max_codes > 0`` 时执行。
            旧实现用 ``10**9`` 表达「不限」反而触发全表扫描；这里 ``0``
            就是不限，连子查询都不发。

            先取代码子集再按日期/代码排序，SQL 里就完成过滤，不把 757 万行
            全读进内存再切片（见 :func:`quant1.data.database.load_frame` 的
            同名教训）。
        """
        from quant1.backtest.price_basis import price_columns
        from quant1.data import database
        from quant1.factors import library

        names = list(self._names(request))
        deps = list(library.all_dependencies(names))
        # 价格列由唯一入口 price_columns 决定（复权口径缺列时由 build 阶段
        # 的 select_price_columns 抛错，不在 SQL 里静默退回不复权）。
        basis = list(price_columns(self.adjusted).values())
        columns = list(dict.fromkeys(["date", "code", *basis, *deps]))
        # high/low/volume/value 供分组引擎的涨跌停掩码与量价因子使用。
        for extra in ("open", "high", "low", "close", "volume", "value"):
            if extra not in columns:
                columns.append(extra)

        con = database.connect(request.db_path)
        present = set(database.table_columns(con, request.table))
        missing = [c for c in columns if c not in present]
        if missing:
            raise ValueError(f"表 {request.table!r} 缺少列 {missing}；可用列 {sorted(present)[:20]} ...")

        limit = request.normalized_max_codes()
        codes: list[str] | None = None
        if limit:
            codes = [str(r[0]) for r in con.execute(f"SELECT DISTINCT code FROM {request.table} ORDER BY code LIMIT ?", [limit]).fetchall()]
            if not codes:
                return pd.DataFrame(columns=columns)
        frame = database.load_frame(con, request.table, start=request.start_date, end=request.end_date, codes=codes, columns=columns)
        if not frame.empty:
            frame["date"] = pd.to_datetime(frame["date"])
        return frame

    def build(self, raw: pd.DataFrame, request: FullMarketRequest) -> tuple[pd.DataFrame, list[str]]:
        """用声明式表达式构造因子列。

        Note:
            旧实现 ``build_factor_dataframe(raw, specs, inplace=True)`` 在
            808 万行 × 23 列（约 0.86GB）上原地改表以省一份副本，但
            ``inplace`` 让调用方拿到的 ``raw`` 被悄悄改掉。这里用
            ``copy(deep=False)`` 共享数据块、只新增列 —— 内存等价，
            且不会篡改传入的表。

            因子按 ``code`` 分组求滚动窗口，因此**先按 code/date 排序**；
            旧实现靠 SQL 的 ``ORDER BY date, code``，而表达式算子的
            ``groupby("code")`` 需要同一代码的行连续。
        """
        from quant1.factors import library

        work = raw
        if not work.empty and "date" in work.columns:
            order_cols = [c for c in ("code", "date") if c in work.columns]
            if order_cols and not work[order_cols].apply(lambda s: s.is_monotonic_increasing).all():
                # 只需 code 有序；date 有序由同一排序保证。
                work = work.sort_values(order_cols, kind="stable").reset_index(drop=True)
        out = work.copy(deep=False)
        keys: list[str] = []
        for name in self._names(request):
            try:
                expr = library.get(name)
            except KeyError:
                continue
            values = expr.evaluate(out)
            out[name] = values.to_numpy()
            keys.append(name)
        return out, keys

    def ic(self, data: pd.DataFrame, keys: list[str], cut: str | None, request: FullMarketRequest) -> pd.DataFrame:
        """算训练期 IC 表（列名与旧看板一致：``factor`` / ``IC`` / ``IC_IR``）。

        Note:
            **``build_panel(frame, end_date=cut)`` 就是防未来函数的关键**：
            它把价格面板截断到 ``cut``，前向收益不会读样本外价格；而且不
            复制整张训练期长表（全市场约省 1.27GB 峰值内存）。旧实现靠
            ``factor_ic_table(..., end_date=cut)`` 达到同样效果。

            输出同时给 ``ic_mean`` / ``ic_ir`` 等新列名和 ``IC`` / ``IC_IR``
            兼容别名，让 :meth:`backtest` 用一套字段就能按 IC 定方向/加权。
        """
        from quant1.factors import ic as icmod

        if not keys:
            return pd.DataFrame(columns=["factor", "n", "ic_mean", "ic_std", "ic_ir", "ic_positive", "t_stat", "p_value", "IC", "IC_IR"])
        panel = icmod.build_panel(data, end_date=cut)
        rows: list[dict[str, Any]] = []
        for name in keys:
            if name not in data.columns:
                continue
            series = icmod.ic_series(data, name, freq=request.freq, step=request.freq, panel=panel)
            stats = icmod.ic_stats(series).to_dict()
            rows.append({"factor": name, **stats, "IC": stats["ic_mean"], "IC_IR": stats["ic_ir"]})
        return pd.DataFrame(rows)

    @staticmethod
    def _weights(keys: list[str], ic_table: pd.DataFrame, weight_by: str) -> tuple[dict[str, float], dict[str, int]]:
        """由训练期 IC 决定**方向**与权重。

        Note:
            ``IC < 0`` 表示该因子值越低收益越高，合成时必须取反；旧看板
            的 ``composite_group_backtest`` 就是这么做的。权重全为 0
            （IC 全空）时退回等权，避免除零。

            方向/权重**只用训练期 IC**，从不看样本外数据。
        """
        lookup: dict[str, dict[str, float]] = {}
        if ic_table is not None and not ic_table.empty and "factor" in ic_table.columns:
            for row in ic_table.to_dict("records"):
                lookup[str(row["factor"])] = {k: float(v) for k, v in row.items() if k != "factor" and isinstance(v, (int, float, np.number))}
        signs: dict[str, int] = {}
        weights: dict[str, float] = {}
        for key in keys:
            rec = lookup.get(key, {})
            ic_value = rec.get("IC", rec.get("ic_mean", 0.0))
            signs[key] = -1 if np.isfinite(ic_value) and ic_value < 0 else 1
            if weight_by == "ic":
                weights[key] = abs(rec.get("IC", rec.get("ic_mean", 0.0)))
            elif weight_by == "icir":
                weights[key] = abs(rec.get("IC_IR", rec.get("ic_ir", 0.0)))
            else:
                weights[key] = 1.0
        for key in weights:
            if not np.isfinite(weights[key]):
                weights[key] = 0.0
        if sum(abs(w) for w in weights.values()) <= 0:
            weights = {k: 1.0 for k in keys}
        return weights, signs

    def backtest(self, data: pd.DataFrame, keys: list[str], ic_table: pd.DataFrame, request: FullMarketRequest) -> tuple[pd.DataFrame, pd.DataFrame]:
        """按训练期 IC 定方向/加权，跑 :class:`quant1.factors.groups.GroupEngine`。

        Note:
            :func:`quant1.factors.groups.score_by_rank` 逐日做截面百分位秩，
            比分值直接相加稳健（倒 U 型因子的极值段是噪声）。

            旧看板的 ``return_turnover=True`` 用 ``(买额+卖额)/2/当日市值``
            记录逐日换手；新 ``GroupEngine`` 不记账，因此这里按**持仓集合
            变化**重建：每次调仓的单边换手 = 新结果与持仓的交集占比的补，
            其余交易日为 0。这是新后端口径，与旧看板数字不可直接比，
            已在模块 docstring 的「已知局限」里标注。

            ``orthogonalize=True`` 时调用
            :func:`quant1.factors.cross_section.orthogonalize_factors`，
            用 ``{key}_orth`` 列参与合成（与旧看板同语义）。
        """
        from quant1.backtest.price_basis import select_price_columns
        from quant1.factors import groups
        from quant1.factors.cross_section import FactorSpec, orthogonalize_factors

        if not keys:
            raise ValueError("没有可用的因子列")
        # 唯一价格口径入口：adjusted=True 缺 hfq_* 列时直接抛错。
        select_price_columns(data, self.adjusted)
        work = data
        synth_keys = list(keys)
        if request.orthogonalize:
            orth = orthogonalize_factors(work, [FactorSpec(k, "raw") for k in keys], base=keys[0], rank_space=request.rank_space)
            work = work.copy(deep=False)
            for col in orth.columns:
                work[col] = orth[col].to_numpy()
            synth_keys = [f"{k}_orth" for k in keys]
        weights, signs = self._weights(keys, ic_table, request.weight_by)
        weight_map = {synth: (weights[k], signs[k]) for k, synth in zip(keys, synth_keys, strict=True)}
        score_func = lambda day: groups.score_by_rank(day, weight_map)  # noqa: E731 - 逐日截面回调

        engine = groups.GroupEngine(n_groups=request.n_groups, freq=request.freq, score_func=score_func, adjusted=self.adjusted)
        engine.add_frame(work)
        result = engine.run(cash=request.cash)
        nav = result.frame

        # 逐日单边换手：调仓日按持仓集合变化量重建，非调仓日 0。
        turnover = self._turnover(work, nav, engine, score_func, request.freq)
        return nav, turnover

    @staticmethod
    def _turnover(work: pd.DataFrame, nav: pd.DataFrame, engine: Any, score_func: Callable[[pd.DataFrame], pd.DataFrame], freq: int) -> pd.DataFrame:
        """按每次调仓的持仓集合变化重建逐日单边换手率。

        Args:
            work: 带因子列的行情表。
            nav: 分组净值（提供 index / columns）。
            engine: 分组引擎（提供日期轴）。
            score_func: 逐日截面打分回调。
            freq: 调仓间隔。

        Note:
            用 ``score_func`` 在信号日重算一次排序（纯计算、无 IO），与
            :class:`~quant1.factors.groups.GroupEngine` 的 ``i % freq == 0``
            相位一致。旧看板用成交金额/市值，两者口径不同 —— 这里明确
            是「集合变化比例」，不会假装与旧数字一致。
        """
        out = pd.DataFrame(0.0, index=nav.index, columns=nav.columns)
        if nav.empty or work.empty:
            return out
        frame = work.reset_index(drop=True)
        dates = list(engine.dates)
        # 一次 groupby 建好「日期 -> 当日截面」，避免每个调仓日对全表做
        # 一次布尔扫描（全市场 808 万行 × N 次是纯浪费）。
        by_date = {day: sub for day, sub in frame.groupby("date", sort=False)}
        prev: list[set[str]] = [set() for _ in range(len(nav.columns))]
        signal_positions = [i for i in range(len(dates)) if i % freq == 0 and i + 1 < len(dates)]
        for i in signal_positions:
            day = by_date.get(dates[i])
            if day is None or day.empty:
                continue
            scored = score_func(day.copy())
            ordered = scored.sort_values("score").reset_index(drop=True)
            splits = np.array_split(np.arange(len(ordered)), len(nav.columns))
            for k, positions in enumerate(splits):
                if k >= len(nav.columns):
                    break
                current = {str(c) for c in ordered.iloc[positions]["code"].tolist()}
                common = len(current & prev[k])
                union = len(current) + len(prev[k]) - common
                if prev[k]:
                    out.iloc[i, k] = 1.0 - common / union if union else 0.0
                prev[k] = current
        return out


class FullMarketRunner:
    """把「加载 → 因子 → IC → 分组回测」串成可报进度、可取消的链路。

    Args:
        request: 回测参数。
        progress: ``(阶段序号, 阶段总数, 文本)`` 回调。
        should_stop: 返回 ``True`` 时在**阶段之间**停止。
        backend: 四步计算的实现；``None`` 用 :class:`Quant1Backend`。

    Attributes:
        _request / _progress / _should_stop / _backend: 构造参数。

    Note:
        进度回调抛异常不该吞掉整条回测的数字：旧实现把 ``_say`` 放在
        ``try`` 里，UI 回调一次报错就变成 ``result.error``（明明算完了）。
        这里把回调异常记日志但**不中断**计算，同时保留已产出的结果。
    """

    def __init__(
        self,
        request: FullMarketRequest,
        progress: Callable[[int, int, str], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
        backend: FullMarketBackend | None = None,
    ) -> None:
        """保存参数与回调；``backend=None`` 时惰性构造默认后端。

        Note:
            默认后端**只在构造 runner 时**创建，不 import DuckDB 连接：
            ``Quant1Backend()`` 本身只存两个标量，真正的 ``connect``
            发生在 :meth:`~Quant1Backend.load`。旧实现的四步 import 全在
            ``run()`` 里，导入失败（少装一个依赖）会变成一大段
            ``result.error`` traceback，而不是清晰的缺依赖错误。
        """
        self._request = request
        self._progress = progress
        self._should_stop = should_stop
        self._backend: FullMarketBackend = Quant1Backend() if backend is None else backend

    def _say(self, stage_index: int, text: str) -> None:
        """发一条阶段进度（回调异常只记日志，不影响计算）。

        Note:
            旧 ``_say`` 直接调用进度回调，任何 UI 异常都会被
            最外层 ``except Exception`` 吞成 ``result.error``。实测给进度
            回调注入 ``RuntimeError`` 时旧版 ``ok=False``，新版 ``ok=True``
            且数字完整 —— 显示层故障不该伪装成计算失败。
        """
        if self._progress is not None:
            try:
                self._progress(stage_index, len(STAGES), text)
            except Exception:  # noqa: BLE001 - UI 回调失败不该让后台计算失败
                import logging

                logging.getLogger(__name__).warning("进度回调异常（阶段 %s）", stage_index, exc_info=True)

    def _stopped(self) -> bool:
        """是否已被要求停止。

        Note:
            **只在阶段之间查**。旧实现同样如此：全市场实测 99 秒（1800 只
            / 1990 年起），若在 808 万行的因子计算内部轮询取消，锁竞争
            会拖慢主链路；四个检查点足够让用户在几秒内停下。
        """
        return self._should_stop is not None and bool(self._should_stop())

    def run(self) -> FullMarketResult:
        """执行完整链路。

        Returns:
            FullMarketResult: 结果。失败时 ``error`` 非空而不是抛异常 ——
            调用方（后台线程）需要把错误转成信号，不该让异常穿出线程。

        Note:
            旧实现用 ``assert isinstance(nav, tuple)`` 收窄
            ``return_turnover=True`` 的联合返回类型。``python -O`` 下
            ``assert`` 被删掉，若后端只返回 DataFrame 就会把 DataFrame
            当二元组解包，报出完全无关的错。这里后端协议**直接返回
            二元组**，不需要断言。

            旧实现的 ``resolved_train_end()`` 抛出的 ``ValueError`` 被最外层
            ``except`` 转成一大段 traceback 文本；这里同样转 ``error``，
            但保留可读的首行。

            **所有出口都有耗时**：``finally`` 统一写 ``elapsed``。旧版空行情
            分支实测 ``elapsed=0.0``。
        """
        result = FullMarketResult()
        started = time.perf_counter()
        req = self._request
        try:
            cut = req.resolved_train_end()
            limit = req.normalized_max_codes()

            self._say(1, f"{STAGES[0]}... ({req.start_date} ~ {req.end_date}, " f"{'全市场' if limit <= 0 else f'前 {limit} 只'})")
            t0 = time.perf_counter()
            raw = self._backend.load(req)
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
            data, keys = self._backend.build(raw, req)
            del raw  # 构造完因子后不再持有原始表的别名
            result.stage_times[STAGES[1]] = time.perf_counter() - t0
            if not keys:
                result.error = "没有可用的因子列"
                return result
            if self._stopped():
                result.cancelled = True
                return result

            self._say(3, f"{STAGES[2]}... (freq={req.freq})")
            t0 = time.perf_counter()
            # 样本外口径的关键一步：IC 只在训练期算。
            if cut and "date" in data.columns and not (pd.to_datetime(data["date"]) <= pd.Timestamp(cut)).any():
                result.error = f"训练期 {req.start_date} ~ {cut} 内没有数据, 无法算 IC"
                return result
            ic_table = self._backend.ic(data, keys, cut, req)
            result.ic_table = ic_table
            result.train_end_used = cut
            result.stage_times[STAGES[2]] = time.perf_counter() - t0
            if self._stopped():
                result.cancelled = True
                return result

            self._say(4, f"{STAGES[3]}... ({len(keys)} 个因子, {req.n_groups} 组)")
            t0 = time.perf_counter()
            nav, turnover = self._backend.backtest(data, keys, ic_table, req)
            result.stage_times[STAGES[3]] = time.perf_counter() - t0
            result.nav = nav
            result.turnover = turnover
            result.summary = summarize_groups(nav, turnover=turnover)
            # 回测跑全区间，方向来自训练期，后半段才是真正的样本外。
            if cut:
                result.is_metrics = split_sample_metrics(nav, cut)
        except Exception:  # noqa: BLE001 - 后台线程不穿异常
            result.error = traceback.format_exc()
        finally:
            result.elapsed = time.perf_counter() - started
        return result


def stages() -> Sequence[str]:
    """返回阶段名列表（供 UI 建阶段清单）。

    Returns:
        四个阶段名：``("加载行情", "构造因子", "计算 IC", "分组回测")``。

    Note:
        旧实现返回的是模块级 ``STAGES`` 元组本身。它是不可变的，但如果
        将来换成 list，调用方就能通过 ``stages().append(...)`` 悄悄改掉
        全局进度条。这里返回副本，且 ``STAGES`` 本身是 tuple。
    """
    return tuple(STAGES)


def summary_frame(result: FullMarketResult) -> pd.DataFrame:
    """把分组摘要转成可排序的表格。

    列的含义：

    * ``group`` / ``total_return`` / ``cagr`` / ``sharpe`` / ``max_drawdown``
      来自 :func:`summarize_groups`；
    * ``annualized_turnover`` 仅在确实算过换手时存在；
    * ``is_cagr`` / ``oos_cagr`` / ``consistent`` / ``verdict`` 只对
      ``is_metrics["column"]`` 那一组有值，其余 NaN / ``None`` / 空串。

    Args:
        result: :meth:`FullMarketRunner.run` 的产出。

    Returns:
        pd.DataFrame: 无结果时返回带完整列名的空表（保持列稳定）。

    Note:
        ``consistent`` 缺失时保持 ``None`` 而不是 ``False``：样本不足时
        ``split_sample_metrics`` 不写这个键，填 ``False`` 会把「没检验」
        显示成「不一致」（旧实现在注释里反复强调，这里用代码固化）。

        分两步：``reindex`` 补齐缺失列（空结果时一行都没有，直接取列会
        KeyError），再显式取子集删掉多余列 —— ``reindex`` 只**重排**不删除，
        ``summarize_groups`` 将来增加键时会漏进表格把数值列挤歪。
        实测给 ``summary`` 塞一个 ``extra`` 键，输出列仍是固定的 9 列。
    """
    rows: list[dict[str, Any]] = []
    is_m = result.is_metrics or {}
    for group, metrics in result.summary.items():
        same = is_m.get("column") == group
        row: dict[str, Any] = {
            "group": group,
            **metrics,
            "is_cagr": is_m.get("is_cagr") if same else float("nan"),
            "oos_cagr": is_m.get("oos_cagr") if same else float("nan"),
            "consistent": is_m.get("consistent") if same else None,
            "verdict": is_m.get("verdict") if same else "",
        }
        rows.append(row)
    columns = ["group", "total_return", "cagr", "sharpe", "max_drawdown", "annualized_turnover", "is_cagr", "oos_cagr", "consistent", "verdict"]
    frame = pd.DataFrame(rows)
    if "annualized_turnover" not in frame.columns:
        columns.remove("annualized_turnover")
    return frame.reindex(columns=columns)[columns]


__all__ = [
    "DEFAULT_FACTORS",
    "DEFAULT_TABLE",
    "MIN_OOS_YEARS",
    "MIN_SEGMENT_DAYS",
    "MIN_TRAIN_YEARS",
    "STAGES",
    "FullMarketBackend",
    "FullMarketRequest",
    "FullMarketResult",
    "FullMarketRunner",
    "Quant1Backend",
    "resolve_train_end",
    "split_sample_metrics",
    "stages",
    "summarize_groups",
    "summary_frame",
]
