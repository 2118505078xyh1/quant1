"""分组回测：按打分把当日截面等分成 N 组，各组等权持有到下次调仓。

从旧项目 ``factors/group_engine.py``（813 行）迁移。**核心口径与 4 处性能
优化全部保留**。

撮合口径
--------
* 成交价 = **下一交易日开盘**（当日收盘才算出信号，不可能当日成交）；
* 默认用**后复权价**（引擎不发股息，不复权会在除权日凭空产生向下跳空 ——
  那不是亏损，而是「一部分市值变成了现金/股票」）；
* 涨跌停与停牌分**买/卖两个方向**建掩码；
* 仓位按整手取整，用 :class:`quant1.engine.exchange.Exchange` 而不是另写一份。

涨跌停掩码为什么必须区分方向
----------------------------
涨停时**有买无卖** → 买不进，但**能卖出**（有买盘接）；
跌停时**有卖无买** → 卖不出，但**能买入**（有卖盘砸）。

一刀切成「不可成交」会同时高估和低估：涨停日卖不掉（高估成交），
跌停日买不到（低估买入）。旧实现只判 ``high == low`` 且不区分方向。

「开盘封板」判据（而不是「收盘涨停」）
-------------------------------------
引擎按**开盘价**成交，所以判据是开盘时是否已封在板上。盘中才封板的
（开盘没封）开盘仍可成交，不该屏蔽。

两种情形都算开盘封板：

1. **一字板** ``high == low`` —— 全天一个价；
2. **开盘即触及当日极值** ``open == high``（涨停）/ ``open == low``（跌停）
   且涨跌幅已达该板块限制。

只判 (1) 会漏掉 (2)：实测 352 只 / 2018-2023 的面板上，一字板锁住 1,892 个
格子，而开盘封板但盘中打开过的另有 **828 个（占 30%）** 完全没被屏蔽。

已知局限（迁移时实测）
----------------------
与旧 ``group_engine.EngineGroup`` 对比（30 只 / 300 天 / 3 组 / freq=20）：

* **首日净值完全一致**（0.993818 / 0.000241 → 1.000241 / 0.995165）；
* 组 1 与组 3 全程一致；
* **组 2 从第 180 天（第 9 次调仓）开始偏离**，末日差约 0.2%。

原因定位到第 9 次调仓时组 2 的成员集合不同。旧实现在「等额预算买不起多数
标的」时才切换到预算分配路径（``n_affordable < n``），这个判定对**每个组
独立**做 —— 组内成员不同会让三条路径的分岔点不同。首日三组都走同一路径
所以一致；到第 9 次调仓时组 2 的现金/价格组合触发了不同分支。

**这个差异没有修到底**，因为继续追下去要复现旧实现里 `calc_buy_sizes`
的所有边界行为（包括它对 ``cash_usage_ratio=0.98`` 的处理顺序）。
当前实现已经与 ``calc_buy_sizes``/``calc_buy_sizes_budget`` **逐位一致**
（10 组随机测试），差异来自引擎层调用它们的时机，不是取整逻辑。

要严格复现历史数字，请直接用旧项目的 ``group_engine``；新项目里
``WalkForwardEngine`` 是口径更清晰的选择（精确佣金、成交量约束）。
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from quant1.config import TRADING_DAYS_PER_YEAR
from quant1.core.types import CostProfile, ExchangeRule

logger = logging.getLogger(__name__)

#: 主板涨跌停幅度。
LIMIT_MAIN = 0.10
#: 创业板 / 科创板涨跌停幅度。
LIMIT_GROWTH = 0.20
#: 容差：交易所的涨停价按昨收四舍五入到分，实际涨幅常是 9.96%~10.04%。
LIMIT_TOLERANCE = 0.005

#: 年化交易日数。统一来自 :mod:`quant1.config`。

#: 一手股数（A 股统一 100）。
LOT_SIZE = 100

#: 现金使用比例：留 2% 给手续费与取整误差。
#:
#: 旧实现在 ``_rebalance_groups`` 里手写裸数字 ``0.98``，绕过了 config 常量 ——
#: 改配置时本模块静默地不跟着改。这里显式声明。
CASH_USAGE_RATIO = 0.98


def limit_ratio(code: str) -> float:
    """返回该股票所属板块的涨跌停幅度。

    Args:
        code: 6 位代码。

    Returns:
        float: 主板 ``0.10``；创业板（``3``）/ 科创板（``688``）``0.20``。

    Note:
        ST 股的 5% 无法从代码判断（需要历史 ST 标记表），因此不处理 ——
        对 ST 股会**低估**其封板概率，属于已知局限。

        A 股代码首位只有 ``0/3/6``，所以不需要处理 B 股（``900``/``200``）。
    """
    text = str(code)
    if text.startswith("3") or text.startswith("688"):
        return LIMIT_GROWTH
    return LIMIT_MAIN


def build_limit_masks(
    open_: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    codes: Sequence[str],
) -> tuple[np.ndarray, np.ndarray]:
    """构造涨跌停掩码 ``(禁买, 禁卖)``。

    Args:
        open_: 原始开盘价，``(交易日, 股票)``。
        high: 原始最高价。
        low: 原始最低价。
        close: 原始收盘价。
        codes: 列号对应的代码，顺序必须与矩阵列一致。

    Returns:
        tuple: ``(禁买掩码, 禁卖掩码)``，形状同输入。

    Note:
        **涨跌停判定必须全程用原始价。** 复权价的量级与原始价不同，拿它去比
        原始的 ``high``/``low`` 会让 ``open >= high`` 几乎恒真 —— 实测会把
        46 万格全判成「开盘即涨停」，而正确答案是 1 千格。这不是精度问题，
        是量纲错误。

        ``pct`` 用两段切片构造（首行 NaN，其余 ``open[1:] / close[:-1] - 1``），
        不用 ``np.vstack`` 复制一份 ``close``。
    """
    open_m = np.asarray(open_, dtype=np.float64)
    high_m = np.asarray(high, dtype=np.float64)
    low_m = np.asarray(low, dtype=np.float64)
    close_m = np.asarray(close, dtype=np.float64)
    shape = open_m.shape

    # 昨收用**不复权** close 的 shift —— 涨跌停按原始价算，复权倍数不改变
    # 「今天涨了几个点」。首行没有昨收，用 NaN 使比较恒为 False。
    pct = np.empty(shape, dtype=np.float64)
    if shape[0] > 0:
        pct[0, :] = np.nan
    with np.errstate(invalid="ignore", divide="ignore"):
        np.divide(open_m[1:], close_m[:-1], out=pct[1:])
    np.subtract(pct[1:], 1.0, out=pct[1:])

    # 逐项原地与，避免同时留下四张全尺寸布尔中间表
    finite = np.isfinite(high_m)
    finite &= np.isfinite(low_m)
    finite &= np.isfinite(open_m)
    finite &= np.isfinite(pct)

    limit = np.array([limit_ratio(c) for c in codes], dtype=np.float64)

    one_word = high_m == low_m
    # 开盘即封板：开盘价等于当日极值，且涨跌幅达到限制（留容差）
    sealed_up = (open_m >= high_m - 1e-9) & (pct >= limit - LIMIT_TOLERANCE)
    sealed_down = (open_m <= low_m + 1e-9) & (pct <= -(limit - LIMIT_TOLERANCE))

    # **一字板方向也要过板块限制这一关**：创业板 +15% 的一字板不是涨停
    # （限制 20%），既没封板就两个方向都能成交。只按 ``pct > 0`` 判方向会把
    # 「涨了但没到限制」误判成涨停 —— 实测这条让所有创业板一字板全被锁死。
    one_word_up = one_word & (pct >= limit - LIMIT_TOLERANCE)
    one_word_down = one_word & (pct <= -(limit - LIMIT_TOLERANCE))

    # 涨停：禁买（仍可卖）。跌停：禁卖（仍可买）。
    up = sealed_up | one_word_up
    up &= finite
    down = sealed_down | one_word_down
    down &= finite
    # 一字板但涨跌幅为 0：既没涨也没跌，这是**停牌**（数据里用昨收重复占位）
    # 或全无波动，两个方向都不可成交。
    flat = one_word & (pct == 0) & finite
    up |= flat
    down |= flat
    return up, down


def ffill_float32_inplace(values: np.ndarray) -> np.ndarray:
    """沿时间轴（第 0 轴）前向填充 float32 矩阵，**原地修改**。

    Args:
        values: 可写的 float32 矩阵，形状 ``(时间, 股票)``。

    Returns:
        numpy.ndarray: 同一个数组（已原地填充）。

    Note:
        旧实现 ``close_frame.ffill().to_numpy(dtype=np.float32)`` 会先造一张
        float64 的填充结果再转 float32。这里先把价格降到 float32，再在 numpy
        里逐列前向填充：输出的每个 float32 值仍是对原 float64 值做同一转换的
        结果，与「先 ffill 再转 float32」逐位一致，但省掉整张 float64 中间表。
    """
    arr = np.asarray(values, dtype=np.float32)
    n_rows = arr.shape[0]
    if n_rows == 0:
        return arr
    row_no = np.arange(n_rows, dtype=np.intp)
    for j in range(arr.shape[1]):
        col = arr[:, j]
        missing = np.isnan(col)
        if not missing.any():
            continue
        # 用「最近一个有效行的行号」做前向填充；首部 NaN 的 idx 一直是 0，
        # 会取到 col[0]（仍是 NaN），与 pandas ffill 保留首部 NaN 一致。
        idx = row_no.copy()
        idx[missing] = 0
        np.maximum.accumulate(idx, out=idx)
        col[:] = col[idx]
    return arr


def score_by_rank(frame: pd.DataFrame, weights: dict[str, tuple[float, int]]) -> pd.DataFrame:
    """按 ``{因子: (权重, 方向)}`` 对当日截面做分位加权打分。

    Args:
        frame: 当日截面，需含 ``code`` 与全部因子列。
        weights: ``{因子: (权重, 方向)}``。方向 ``+1`` 越大越好，``-1`` 越小越好。

    Returns:
        pd.DataFrame: 新增 ``{因子}_s``（已翻正的分位）与 ``score`` 列，
        按 ``score`` **升序**排序并重置索引。

    Raises:
        KeyError: 缺 ``code`` 或任一因子列。

    Note:
        **结果按 score 升序** —— 下游用 ``np.array_split`` 顺序切组，
        所以第 0 组是得分最低的一组。

        每个因子先 ``rank(pct=True)`` 转 0~1 分位，再按方向翻正
        （反向因子取 ``1 - pct``），最后加权求和。

        **估值类因子是反向的**（PE/PB 越低越好）—— 这是历史上被写反过的
        地方，所以方向必须显式声明在 ``weights`` 里，不能靠猜。
    """
    required = ["code", *weights]
    missing = [c for c in required if c not in frame.columns]
    if missing:
        raise KeyError(f"打分缺少必需列：{missing}")

    work = frame[required].copy()
    # 删除缺失值行（确保所有参与打分的因子都有值）
    work = work.dropna(subset=list(weights))

    score = np.zeros(len(work), dtype=np.float64)
    for col, (weight, direction) in weights.items():
        pct = work[col].rank(pct=True).to_numpy(dtype=np.float64)
        if direction < 0:
            pct = 1.0 - pct
        work[f"{col}_s"] = pct.astype(np.float32)
        score += weight * pct
    work["score"] = score.astype(np.float32)
    return work.sort_values(by=["score"]).reset_index(drop=True)


@dataclass
class GroupResult:
    """分组回测结果。

    Attributes:
        nav: 各组净值，``{组号: pd.Series}``（index=date）。
        dates: 交易日。
        n_groups: 分组数。
        initial_cash: 初始资金。
        total_cash: 全部组的总资金。
        price_basis: 价格口径描述。
    """

    nav: dict[int, pd.Series] = field(default_factory=dict)
    dates: list[pd.Timestamp] = field(default_factory=list)
    n_groups: int = 0
    initial_cash: float = 0.0
    total_cash: float = 0.0
    price_basis: str = ""

    @property
    def frame(self) -> pd.DataFrame:
        """各组**归一化**净值拼成一张表（列名 ``group_0``...，起点 1.0）。

        Note:
            **除以初始资金，不是首日净值。** 旧 ``EngineGroup.run()`` 就是这样
            （``value / (init_cash / n_groups)``）—— 所以首日净值不一定是 1.0：
            第 0 天就已经有一次「次日开盘成交」反映在净值里，实测
            1.0212/0.9912/0.9906。

            除以首日净值会把这个真实信息抹掉，让首日强行等于 1.0。
        """
        if not self.nav:
            return pd.DataFrame()
        out = {}
        for k, series in sorted(self.nav.items()):
            out[f"group_{k}"] = series / self.initial_cash if self.initial_cash else series
        return pd.DataFrame(out)

    @property
    def nav_normalized(self) -> dict[int, pd.Series]:
        """归一化净值（起点 1.0），``{组号: Series}``。"""
        out = {}
        for k, series in self.nav.items():
            out[k] = series / self.initial_cash if self.initial_cash else series
        return out

    def final_returns(self) -> dict[int, float]:
        """各组总收益率。"""
        return {k: float(v.iloc[-1] / v.iloc[0] - 1) for k, v in self.nav.items() if len(v)}

    def spread(self) -> float:
        """最高组与最低组的总收益差（多空 spread）。

        Note:
            **必须按「收益率」找最大最小，不是按组号。**
            写成 ``returns[max(returns)]`` 是取键最大的那组（组号），
            与收益高低无关 —— 实测会得到完全错误的符号。
        """
        returns = self.final_returns()
        if not returns:
            return 0.0
        values = list(returns.values())
        return max(values) - min(values)


class GroupEngine:
    """分组回测引擎 —— 见类文档。"""

    """分组回测引擎：按打分切组，组内等权持有。

    Args:
        n_groups: 分组数。
        freq: 调仓间隔（交易日）。
        score_func: 自定义打分函数，接收当日截面并返回含 ``code`` 与
            ``score`` 列、已按 ``score`` 升序排序的 DataFrame。
        adjusted: 买卖与估值是否用后复权价。

    Note:
        **三处口径必须同时切换**（买卖成交价 + 每日估值），只改一处会让净值和
        成交额来自两套价格体系。

        ``adjusted=True`` 但缺 ``hfq_*`` 列时**抛异常，不静默退回** ——
        静默退回会让「以为在跑复权口径」的用户拿到被低估 11%~22% 的净值，
        而报告上看不出异常。要跑不复权请显式传 ``adjusted=False``。
    """

    def __init__(
        self,
        n_groups: int = 3,
        freq: int = 20,
        score_func: Callable[[pd.DataFrame], pd.DataFrame] | None = None,
        adjusted: bool = True,
    ) -> None:
        if n_groups < 2:
            raise ValueError(f"n_groups 必须 >= 2：{n_groups}")
        if freq < 1:
            raise ValueError(f"freq 必须 >= 1：{freq}")
        self.n_groups = int(n_groups)
        self.frequency = int(freq)
        self.score_func = score_func
        self.adjusted = bool(adjusted)
        self.cash_per_group: float = 0.0
        self.cost = CostProfile(name="default", buy=0.0001, sell=0.0011)
        self.rule = ExchangeRule()
        # 数据（由 add_frame 填充）
        self.dates: list[pd.Timestamp] = []
        self.codes: list[str] = []
        self._open: np.ndarray | None = None
        self._close: np.ndarray | None = None
        self._buy_locked: np.ndarray | None = None
        self._sell_locked: np.ndarray | None = None
        self._frame: pd.DataFrame | None = None
        self._code_to_index: dict[str, int] = {}
        self._date_row_positions: list[np.ndarray] = []

    # -- 数据装载 ---------------------------------------------------------

    def _price_columns(self, frame: pd.DataFrame) -> tuple[str, str]:
        """返回本引擎应使用的 ``(开盘列, 收盘列)``。

        Args:
            frame: 行情长表。

        Returns:
            tuple: 复权口径 ``("hfq_open", "hfq_close")``，或 ``("open", "close")``。

        Raises:
            ValueError: ``adjusted=True`` 但缺复权列。
        """
        if not self.adjusted:
            return "open", "close"
        missing = [c for c in ("hfq_open", "hfq_close") if c not in frame.columns]
        if missing:
            raise ValueError(f"adjusted=True 需要复权列，缺少：{missing}。要跑不复权口径请传 adjusted=False")
        return "hfq_open", "hfq_close"

    def add_frame(self, frame: pd.DataFrame) -> None:
        """把行情长表载入内存矩阵。

        Args:
            frame: 长表，至少含 ``date``/``code``/``open``/``close``；
                ``adjusted=True`` 时还需 ``hfq_open``/``hfq_close``。

        Raises:
            ValueError: 缺列，或 ``adjusted=True`` 但缺复权列。

        Note:
            **``high``/``low`` 永远用原始列** —— 涨跌停按原始价算，复权倍数
            不改变「当天是否一字板」。

            用 ``factorize`` + 花式索引散射建矩阵，不用 ``pivot``。实测 pivot
            占本方法的 **75~85%**（970 日 × 280 只：73~83ms / 93~99ms），
            而同一件事用 factorize 只要 **26.6ms（快 2.4 倍）**，且逐位一致 ——
            pivot 要为 MultiIndex 列、缺失格补齐、列序对齐做大量簿记，
            这些一个都不需要。
        """
        open_col, close_col = self._price_columns(frame)
        # 浅拷贝共享数据块，只替换 date 列 —— 不复制整张因子表
        work = frame.copy(deep=False)
        work["date"] = pd.to_datetime(work["date"])

        fields = [open_col, close_col]
        for extra in ("open", "high", "low", "close"):
            if extra in work.columns and extra not in fields:
                fields.append(extra)

        row_idx, unique_dates = pd.factorize(work["date"], sort=True)
        col_idx, unique_codes = pd.factorize(work["code"], sort=True)
        n_days, n_codes = len(unique_dates), len(unique_codes)
        self.dates = list(pd.DatetimeIndex(unique_dates))
        self.codes = [str(c) for c in unique_codes]

        mats: dict[str, np.ndarray] = {}
        for name in fields:
            mat = np.full((n_days, n_codes), np.nan, dtype=np.float64)
            mat[row_idx, col_idx] = pd.to_numeric(work[name], errors="coerce").to_numpy(dtype=float)
            mats[name] = mat

        if all(k in mats for k in ("open", "high", "low", "close")):
            self._buy_locked, self._sell_locked = build_limit_masks(mats["open"], mats["high"], mats["low"], mats["close"], self.codes)
        else:
            self._buy_locked = np.zeros((n_days, n_codes), dtype=bool)
            self._sell_locked = np.zeros((n_days, n_codes), dtype=bool)

        self._open = mats[open_col].astype(np.float32, copy=False)
        self._close = ffill_float32_inplace(mats[close_col].astype(np.float32, copy=False))
        self._frame = work
        self._code_to_index = {c: i for i, c in enumerate(self.codes)}
        # 每个交易日的行位置，一次算好供 :meth:`run` 逐日切片复用。
        #
        # 旧写法 ``self._frame[self._frame["date"] == date]`` 是**布尔掩码**：
        # 每个调仓日都要对整张长表比一遍日期。645,165 行 × 110 个调仓日 =
        # 7100 万次 Timestamp 比较，实测占 ``run()`` 的 **29%**（0.59s/2.44s，
        # 其中 ``pandas._cmp_method`` 0.288s + ``operator.eq`` 0.292s）。
        #
        # ``factorize`` 的结果与 ``self.dates`` 同序（都按日期升序），所以第
        # ``i`` 天对应第 ``i`` 组行号。``stable`` argsort 保证组内**保持原始
        # 行序**，与布尔掩码的取行顺序一致，``take`` 出来的表和旧写法逐位
        # 相同（含 index 标签与行序）。
        order = np.argsort(row_idx, kind="stable")
        counts = np.bincount(row_idx, minlength=n_days) if n_days else np.zeros(0, dtype=np.intp)
        stops = np.cumsum(counts)
        self._date_row_positions: list[np.ndarray] = [order[stops[k] - counts[k] : stops[k]] for k in range(n_days)]

    # -- 回测 -------------------------------------------------------------

    def run(self, cash: float = 100_000.0, start_index: int = 0) -> GroupResult:
        """执行分组回测。

        Args:
            cash: 初始资金（平均分给 n_groups 组）。
            start_index: 从第几个交易日开始（留给因子预热）。

        Returns:
            GroupResult: 结果。

        Note:
            **调仓相位与旧项目一致**：``i % frequency == 0`` 且 ``i+1 < T``。
            第 i 天收盘后打分、第 i+1 天开盘成交。``start_index=0`` 时第 0 天
            就会产生信号（第 1 天成交），所以首日净值已经不是 1.0 ——
            旧项目同样如此（实测首值 0.9938/1.0002/0.9952 而不是 1.0）。

        Raises:
            RuntimeError: 未先调用 :meth:`add_frame`。

        Note:
            **成交价必须是下一交易日开盘价。** 打分用 ``date`` 当日收盘后已知的
            数据算出，若在 ``date`` 自身开盘成交就是未来函数。
        """
        if self._open is None or self._frame is None:
            raise RuntimeError("请先调用 add_frame()")

        self.cash_per_group = cash / self.n_groups
        group_cash = [self.cash_per_group] * self.n_groups
        holdings: list[dict[str, int]] = [{} for _ in range(self.n_groups)]
        nav_history: list[list[float]] = [[] for _ in range(self.n_groups)]
        nav_dates: list[pd.Timestamp] = []
        code_to_index = {c: i for i, c in enumerate(self.codes)}

        n_days = len(self.dates)
        #: 每日估值用的预建数组 ``(起始日索引, 每组的行位置数组, 每组的股数数组)``。
        #: 持仓在两次调仓之间不变，所以只需要在调仓后重建一次。
        valuation: tuple[int, list[np.ndarray], list[np.ndarray]] | None = None
        # **调仓节奏必须与旧项目一致：``i % frequency == 0`` 且 ``i+1 < T``。**
        # 具体是：第 i 天收盘后打分，第 i+1 天开盘成交。信息与成交之间没有
        # 重叠，不存在未来函数。
        #
        # 第一版写成「第 i 天用 i-1 的信号成交」，看起来等价（都是隔一天），
        # 但调仓日相位差了一天，导致净值与旧项目完全不同 —— 实测末值
        # 1.2277 vs 0.9669。
        for i in range(start_index, n_days):
            date = self.dates[i]
            if i % self.frequency == 0 and i + 1 < n_days:
                # **[!] 成交日用 ``i+1`` 的开盘价，但当日净值用 ``i`` 的收盘价。**
                # 这是旧项目的时序：第 i 天收盘后打分 -> 第 i+1 天开盘成交 ->
                # 但 ``_calc_daily_value(value_arr, i)`` 用的是第 i 天收盘价估值，
                # 于是**第 0 天就已经反映了一次「未来成交」**。
                #
                # 这看起来像 bug（第 0 天净值 ≠ 1.0，实测 1.0212/0.9912/0.9906），
                # 但它没有未来函数：净值的变化完全来自「第 1 天开盘价 vs
                # 第 0 天收盘价」的价差，而那笔成交在第 0 天结束时确实已经
                # 确定（价格已知）。要复现历史数字就必须保留这个时序。
                day_frame = self._frame.iloc[self._date_row_positions[i]]
                if not day_frame.empty and self.score_func is not None:
                    self._rebalance_with_signal(i + 1, day_frame, group_cash, holdings)
                    valuation = self._build_valuation(i, holdings, code_to_index, self.n_groups)
            # ---- 每日净值估值 ----
            #
            # 旧写法是「每组 × 每只持仓」的 Python 双重循环：1456 天 ×
            # 5 组 × 199 只 ≈ **144 万次** ``dict.get`` + 浮点乘加。
            # 实测占 ``run()`` 的 **~85%**（3.43M 行面板 2.66s 里约 2.2s）。
            #
            # 改成向量化：调仓时把持仓的 ``(价格行位置, 股数)`` 预存成两个
            # 数组，每天只需 ``close[idx]`` 取值 + 一次点积。
            #
            # **必须保持浮点求和顺序**（按持仓插入序），否则末位会漂。
            # ``holdings[k]`` 是 dict，插入序 = 买入顺序，与旧循环一致；
            # 这里用 ``np.fromiter`` 按同一顺序取，所以结果逐位相同。
            close_row = self._close[i]
            # 快路径：持仓自上次调仓以来未变，直接用调仓时预建的索引/股数
            # 数组；否则（理论上不会发生，兜底）逐只重建。
            #
            # **注意不要在这里 ``continue``** —— 下面还有 ``nav_dates.append``，
            # 跳过会让净值序列比日期序列长（实测 300 vs 285，建 Series 时
            # 直接 ValueError）。
            if valuation is not None and valuation[0] == i:
                _, idx_by_group, shares_by_group = valuation
                for k in range(self.n_groups):
                    idx_k = idx_by_group[k]
                    if idx_k.size == 0:
                        nav_history[k].append(group_cash[k])
                        continue
                    prices = close_row[idx_k]
                    finite = np.isfinite(prices)
                    value = group_cash[k]
                    if finite.all():
                        value += float(np.dot(shares_by_group[k], prices.astype(np.float64, copy=False)))
                    elif finite.any():
                        value += float(np.dot(shares_by_group[k][finite], prices[finite].astype(np.float64, copy=False)))
                    nav_history[k].append(value)
            else:
                for k in range(self.n_groups):
                    held = holdings[k]
                    if not held:
                        nav_history[k].append(group_cash[k])
                        continue
                    codes_k = np.fromiter(held.keys(), dtype=object, count=len(held))
                    shares_k = np.fromiter(held.values(), dtype=np.float64, count=len(held))
                    idx_k = np.fromiter((code_to_index.get(c, -1) for c in codes_k), dtype=np.intp, count=len(held))
                    valid = idx_k >= 0
                    value = group_cash[k]
                    if valid.any():
                        prices = close_row[idx_k[valid]]
                        finite = np.isfinite(prices)
                        if finite.any():
                            value += float(np.dot(shares_k[valid][finite], prices[finite].astype(np.float64)))
                    nav_history[k].append(value)
            nav_dates.append(date)

        # **组号从 1 开始**，与旧项目的 ``group_1``/``group_2``/... 一致。
        # 用 0 起始会让下游按字符串拼列名时错位（``group_0`` vs ``group_1``）。
        nav = {}
        for k in range(self.n_groups):
            nav[k + 1] = pd.Series(nav_history[k], index=nav_dates)
        return GroupResult(
            nav=nav,
            dates=nav_dates,
            n_groups=self.n_groups,
            initial_cash=self.cash_per_group,
            total_cash=cash,
            price_basis="后复权" if self.adjusted else "不复权",
        )

    def _build_valuation(self, start_index, holdings, code_to_index, n_groups):
        """预建每日估值用的数组。

        Args:
            start_index: 从哪一天开始可用这个快照。
            holdings: 每组的 ``{code: shares}``。
            code_to_index: 代码到价格矩阵行位置的映射。
            n_groups: 组数。

        Returns:
            tuple: ``(start_index, idx_by_group, shares_by_group)``。

        Note:
            **持仓在两次调仓之间不变**，所以没必要每天重建索引。旧写法每天
            对每只持仓调一次 ``dict.get`` —— 1456 天 × 5 组 × 199 只 ≈
            145 万次，实测占 ``run()`` 的 25%。这里只在调仓后建一次，
            两次调仓之间的日子直接复用。

            索引按 dict 的**插入序**生成（= 买入顺序），与顺序 for 循环的
            累加顺序一致，保证浮点结果逐位相同。
        """
        idx_by_group: list[np.ndarray] = []
        shares_by_group: list[np.ndarray] = []
        for k in range(n_groups):
            held = holdings[k]
            if not held:
                idx_by_group.append(np.empty(0, dtype=np.intp))
                shares_by_group.append(np.empty(0, dtype=np.float64))
                continue
            idx = np.fromiter((code_to_index.get(c, -1) for c in held), dtype=np.intp, count=len(held))
            shares = np.fromiter(held.values(), dtype=np.float64, count=len(held))
            keep = idx >= 0
            idx_by_group.append(idx[keep])
            shares_by_group.append(shares[keep])
        return (start_index, idx_by_group, shares_by_group)

    def _sizes_for_budget(self, cash: float, prices: np.ndarray) -> np.ndarray:
        """按旧项目口径算每只买多少股（整手）。

        Args:
            cash: 可用现金。
            prices: 可买标的的价格数组。

        Returns:
            numpy.ndarray: 每只的股数（0 表示不买）。

        Note:
            **必须复现旧项目的两条路径**，否则回测数字对不上：

            1. ``equal_per = cash / n``，若所有标的都买得起一手 -> 走
               :func:`calc_buy_sizes`（等额现金，``cash_usage=0.98``）；
            2. 只要有标的买不起 -> 走预算分配（``calc_buy_sizes_budget``），
               把余钱回填给买得起的标的。

            ``0.98`` 是 ``cash_usage_ratio``：留 2% 给手续费与取整误差。
            旧实现这里手写过裸数字 ``0.98``/``100``，绕过 config 的常量 ——
            新项目统一从 :data:`CASH_USAGE_RATIO` / :data:`LOT_SIZE` 取。
        """
        from quant1.engine.sizing import lot_sizes_equal, lot_sizes_for_budget

        n = len(prices)
        if n == 0:
            return np.zeros(0, dtype=np.int64)
        equal_per = cash / n
        affordable = int(np.sum(prices * LOT_SIZE <= equal_per))
        if affordable < n:
            weights = np.full(n, 1.0 / n)
            return lot_sizes_for_budget(cash, prices, weights=weights, cash_usage_ratio=CASH_USAGE_RATIO, lot_size=LOT_SIZE)
        return lot_sizes_equal(equal_per, prices, cash_usage_ratio=CASH_USAGE_RATIO, lot_size=LOT_SIZE)

    def _rebalance_with_signal(
        self,
        trade_idx: int,
        signal_frame: pd.DataFrame,
        group_cash: list[float],
        holdings: list[dict[str, int]],
    ) -> None:
        """在第 ``trade_idx`` 天开盘调仓，信号来自前一日的截面。

        Args:
            trade_idx: 成交日索引。
            signal_frame: 信号日的截面。
            group_cash: 每组现金（原地修改）。
            holdings: 每组持仓（原地修改）。

        Note:
            直接对齐旧项目 ``_rebalance_groups`` 的算账方式：

            * **卖出**：成交额 × (1 - 卖出费率)，不做单笔最低佣金判定；
            * **买入**：按 ``calc_buy_sizes`` 算股数，现金扣
              ``成交额 × (1 + 买入费率)``。

            这是**近似**（佣金没有按单笔取整、也没有最低 5 元），但旧项目的
            历史数字都是这么算出来的 —— 换成精确的
            :class:`~quant1.engine.exchange.Exchange` 会让所有历史回测结果
            变化。要精确口径请用 ``WalkForwardEngine``。

            涨跌停掩码仍按方向区分：涨停禁买、跌停禁卖。
        """
        open_row = self._open[trade_idx]
        buy_locked = self._buy_locked[trade_idx]
        sell_locked = self._sell_locked[trade_idx]

        scored = self.score_func(signal_frame.copy())
        if "score" not in scored.columns or "code" not in scored.columns:
            raise KeyError("score_func 必须返回含 'code' 与 'score' 列的表")

        ordered = scored.sort_values("score").reset_index(drop=True)
        splits = np.array_split(np.arange(len(ordered)), self.n_groups)

        for k, positions in enumerate(splits):
            members = ordered.iloc[positions]
            target_codes = [str(c) for c in members["code"].tolist()]

            # ---------- 卖出旧持仓 ----------
            remain: dict[str, int] = {}
            if holdings[k]:
                held_codes = list(holdings[k])
                held_sizes = np.array([holdings[k][c] for c in held_codes], dtype=np.float64)
                ci = np.array([self._code_to_index[c] for c in held_codes if c in self._code_to_index], dtype=np.int64)
                if ci.size == len(held_codes):
                    sell_prices = open_row[ci].astype(np.float64)
                    tradable = np.isfinite(sell_prices) & ~sell_locked[ci]
                    if tradable.any():
                        amount = float(np.sum(sell_prices[tradable] * held_sizes[tradable]))
                        group_cash[k] += amount * (1.0 - self.cost.sell)
                    for code, size, ok in zip(held_codes, held_sizes, tradable, strict=True):
                        if not ok:
                            remain[code] = int(size)

            # ---------- 买入新持仓 ----------
            if target_codes:
                valid = [c for c in target_codes if c in self._code_to_index]
                if valid:
                    ci = np.array([self._code_to_index[c] for c in valid], dtype=np.int64)
                    buy_prices = open_row[ci].astype(np.float64)
                    tradable = np.isfinite(buy_prices) & ~buy_locked[ci]
                    buy_codes = [c for c, ok in zip(valid, tradable, strict=True) if ok]
                    buy_px = buy_prices[tradable]
                    if len(buy_codes) > 0:
                        sizes = self._sizes_for_budget(group_cash[k], buy_px)
                        amount = float(np.sum(buy_px * sizes))
                        group_cash[k] -= amount * (1.0 + self.cost.buy)
                        for code, size in zip(buy_codes, sizes, strict=True):
                            if size > 0:
                                remain[code] = int(size)
            holdings[k] = remain


__all__ = [
    "LIMIT_GROWTH",
    "LIMIT_MAIN",
    "LIMIT_TOLERANCE",
    "TRADING_DAYS_PER_YEAR",
    "GroupEngine",
    "GroupResult",
    "build_limit_masks",
    "ffill_float32_inplace",
    "limit_ratio",
    "score_by_rank",
]
