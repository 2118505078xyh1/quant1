"""绩效评估 —— 类封装，指标口径全部写死来源。

学自 vnpy.alpha 的 ``factor_performance.py``：绩效评价是**一个模块的事**，
不是散在各处的函数。旧项目 ``metrics/`` 有 11 个文件、2066 行，
职责边界不清晰。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    import pandas as pd

from quant1.config import TRADING_DAYS_PER_YEAR

#: 年化换算的交易日数。**统一 244**，与 :mod:`quant1.metrics.performance` 一致。
TRADING_DAYS = TRADING_DAYS_PER_YEAR
#: 默认无风险利率（年化）。中国 10 年国债约 2%。
DEFAULT_RF = 0.02


@dataclass(frozen=True)
class Metrics:
    """一组绩效指标。

    Args:
        cagr: 年化收益。
        sharpe: 夏普（已扣无风险利率）。
        max_dd: 最大回撤（负值）。
        calmar: 卡玛（CAGR / |MaxDD|）。
        vol: 年化波动。
        total: 累计收益。
        n_days: 样本天数。
        calmar_days: 用于诊断的样本长度。

    Note:
        **``sharpe`` 一律扣无风险利率。** 旧项目有个默认 ``rf=0`` 的版本，
        与扣 rf 的版本混用过，导致同一策略出现过两个夏普值（0.931 vs 0.838）。
        本项目不给 ``rf=0`` 的选项，只保留扣 rf 的口径。
    """

    cagr: float
    sharpe: float
    max_dd: float
    calmar: float
    vol: float
    total: float
    n_days: int

    def __repr__(self) -> str:
        """人类可读的一行摘要。"""
        return (
            f"年化 {self.cagr * 100:6.2f}%  夏普 {self.sharpe:6.3f}  "
            f"回撤 {abs(self.max_dd) * 100:5.1f}%  卡玛 {self.calmar:5.2f}  波动 {self.vol * 100:5.1f}%"
        )

    def as_dict(self) -> dict[str, float]:
        """转成 dict（写文件用）。"""
        return {
            "cagr": self.cagr,
            "sharpe": self.sharpe,
            "max_dd": self.max_dd,
            "calmar": self.calmar,
            "vol": self.vol,
            "total": self.total,
            "n_days": self.n_days,
        }


def max_drawdown(nav: pd.Series) -> float:
    """最大回撤（负值）。

    Args:
        nav: 净值序列。

    Returns:
        float: 最大回撤，如 ``-0.253`` 表示最大跌 25.3%。
    """
    s = nav.dropna()
    if len(s) < 2:
        return 0.0
    return float((s / s.cummax() - 1.0).min())


def cagr(nav: pd.Series, days_per_year: int = TRADING_DAYS) -> float:
    """年化收益（几何）。

    Args:
        nav: 净值序列。
        days_per_year: 每年交易日数。

    Returns:
        float: 年化收益；样本 <2 或净值非正时返回 ``nan``。

    Note:
        用**实际天数**而不是「点数」—— 旧项目 ``_stats`` 把序列每个点当一天，
        于是只有 5 个点的 walk-forward 净值算出了夏普 3.98 这种荒谬数字。
    """
    s = nav.dropna()
    if len(s) < 2:
        return float("nan")
    if not (s.index[0] != s.index[-1]):
        return float("nan")
    total = float(s.iloc[-1] / s.iloc[0])
    if total <= 0:
        return float("nan")
    if hasattr(s.index, "to_series"):
        days = (s.index[-1] - s.index[0]).days
        years = days / 365.25
    else:  # pragma: no cover - 兜底：整数索引时按交易日估
        years = len(s) / days_per_year
    if years <= 1e-9:
        return float("nan")
    return float(total ** (1.0 / years) - 1.0)


class Evaluator:
    """绩效评估器。

    Args:
        rf: 年化无风险利率。
        days_per_year: 每年交易日数。

    Note:
        **输入必须是日频净值。** 若给的是「每期一个点」的净值，
        先调用 :meth:`from_periods` 或自己补成日频 —— 否则夏普会被
        ``sqrt(244)`` 放大数十倍。
    """

    def __init__(self, rf: float = DEFAULT_RF, days_per_year: int = TRADING_DAYS) -> None:
        """保存参数。"""
        if rf < 0:
            raise ValueError(f"无风险利率不能为负：{rf}")
        self.rf = float(rf)
        self.days_per_year = int(days_per_year)

    def evaluate(self, nav: pd.Series) -> Metrics:
        """算全部指标。

        Args:
            nav: **日频**净值序列。

        Returns:
            Metrics: 指标组。
        """
        s = nav.dropna()
        if len(s) < 3:
            return Metrics(*(float("nan"),) * 7)  # type: ignore[arg-type]
        c = cagr(s, self.days_per_year)
        dd = max_drawdown(s)
        ret = s.pct_change(fill_method=None).dropna()
        sd = float(ret.std(ddof=1))
        mu = float(ret.mean())
        rf_daily = self.rf / self.days_per_year
        sharpe = float((mu - rf_daily) / sd * math.sqrt(self.days_per_year)) if sd > 1e-12 else float("nan")
        vol = sd * math.sqrt(self.days_per_year)
        return Metrics(
            cagr=c,
            sharpe=sharpe,
            max_dd=dd,
            calmar=(c / abs(dd)) if abs(dd) > 1e-9 else float("nan"),
            vol=vol,
            total=float(s.iloc[-1] / s.iloc[0] - 1.0),
            n_days=len(s),
        )

    def compare(self, nav_a: pd.Series, nav_b: pd.Series, name_a: str = "A", name_b: str = "B") -> str:
        """对比两个净值序列。

        Args:
            nav_a / nav_b: 两个日频净值。
            name_a / name_b: 显示名。

        Returns:
            str: 对比表文本。
        """
        ma, mb = self.evaluate(nav_a), self.evaluate(nav_b)
        lines = [
            f"{'':16}{name_a:>14}{name_b:>14}{'差异':>14}",
            f"{'年化':16}{ma.cagr * 100:13.2f}%{mb.cagr * 100:13.2f}%{(ma.cagr - mb.cagr) * 100:13.2f}pp",
            f"{'夏普':16}{ma.sharpe:14.3f}{mb.sharpe:14.3f}{ma.sharpe - mb.sharpe:14.3f}",
            f"{'最大回撤':16}{abs(ma.max_dd) * 100:13.1f}%{abs(mb.max_dd) * 100:13.1f}%{(abs(ma.max_dd) - abs(mb.max_dd)) * 100:13.1f}pp",
            f"{'卡玛':16}{ma.calmar:14.2f}{mb.calmar:14.2f}{ma.calmar - mb.calmar:14.2f}",
        ]
        return "\n".join(lines)


def yearly_returns(nav: pd.Series) -> pd.Series:
    """按自然年拆收益。

    Args:
        nav: 日频净值。

    Returns:
        pd.Series: index=年份，value=当年收益。
    """
    import pandas as pd

    s = nav.dropna()
    if s.empty:
        return pd.Series(dtype=float)
    return s.groupby(s.index.year).apply(lambda x: float(x.iloc[-1] / x.iloc[0] - 1.0))


def subperiod_stability(nav: pd.Series, split: str, evaluator: Evaluator | None = None) -> dict[str, dict[str, float]]:
    """分期稳健性：把区间切成两段，看指标是否同向。

    Args:
        nav: 日频净值。
        split: 切分点（如 ``"2020-01-01"``）。
        evaluator: 评估器。

    Returns:
        dict: ``{"first": {...}, "second": {...}}``。

    Note:
        这是旧项目最重要的验收习惯：**「不得挑窗口」**。任何结论必须
        同时报告两段，**两段同号才算达标**。旧项目实测过 22 年窗口
        的「跑赢纳指 8.38pp」全部来自 2015 单年，剔除后立刻变 −11.92pp。
    """
    import pandas as pd

    ev = evaluator or Evaluator()
    s = nav.dropna()
    cut = pd.Timestamp(split)
    return {
        "first": ev.evaluate(s[s.index < cut]).as_dict(),
        "second": ev.evaluate(s[s.index >= cut]).as_dict(),
    }


__all__ = [
    "DEFAULT_RF",
    "TRADING_DAYS",
    "Evaluator",
    "Metrics",
    "cagr",
    "max_drawdown",
    "subperiod_stability",
    "yearly_returns",
]
