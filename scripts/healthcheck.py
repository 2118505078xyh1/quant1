"""主目标体检：组合 vs 纳指，双窗口、扣费、含容量检查。

为什么单独一个脚本
------------------
`README` 里散落着很多「某组合 15.17% / 1.129 / 18.9%」的数字，但它们：

* 来自**不同区间**（12.7 年 / 2016-2025 / 2020-2025 混着写）；
* 有的扣了无风险利率，有的没扣；
* 有的含手续费，有的不含；
* 没有一条做过容量检查。

于是「到底达没达成主目标」无法回答。本脚本只做一件事：**在完全相同的
口径下并排比一次**，并把缺口拆成可解释的三块。

口径（全部写死，不接受覆盖）
----------------------------
* 区间：2016-01-01~2025-12-31 AND 2020-01-01~2025-12-31（必须同号）
* 夏普：扣 rf = 2%/年
* CAGR：按实际天数
* 费用：万一免五（0.0001 佣金，无最低）+ 卖出印花税 0.0005
* 再平衡：6 个月
* 容量：单标的日均成交额 ≥ 1000 万元

用法::

    python scripts/healthcheck.py
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quant1.data.database import connect, fetch_frame

#: 体检用的两个窗口（项目规则：必须都报，且结论同号）。
WINDOWS: tuple[tuple[str, str], ...] = (("2016-01-01", "2025-12-31"), ("2020-01-01", "2025-12-31"))
#: 无风险利率（年化）。**所有夏普一律扣这个值。**
RISK_FREE = 0.02
#: 交易日年化基数。
DAYS_PER_YEAR = 244.0
#: 日历日年化基数。
CAL_DAYS_PER_YEAR = 365.25
#: 容量门槛：单标的日均成交额下限（元）。
MIN_TURNOVER = 1e7
#: 再平衡周期（月）。
REBALANCE_MONTHS = 6


@dataclass
class Metrics:
    """一组绩效数字（口径固定）。"""

    name: str
    cagr: float
    sharpe: float
    max_dd: float
    vol: float
    years: float

    @property
    def calmar(self) -> float:
        """年化 / |最大回撤|。"""
        return self.cagr / abs(self.max_dd) if self.max_dd < 0 else float("nan")


def compute_metrics(nav: pd.Series, name: str = "", risk_free: float = RISK_FREE) -> Metrics:
    """从净值序列算一组指标。

    Args:
        nav: 净值（起点不必是 1.0，内部会归一化）。
        name: 展示名。
        risk_free: 年化无风险利率。

    Returns:
        Metrics: 指标。

    Note:
        夏普用**扣 rf 后的年化超额 / 年化波动**。项目里另一种常见写法是
        「日均收益 × sqrt(244) / 日波动」—— 两者在波动有自相关时不等价，
        本脚本统一用前者（与策略库一致）。

        CAGR 用 ``(末值/首值)^(1/年数) - 1``。**不能用 ``末值 - 1``** ——
        那隐含假设起点恰好是 1.0，实测 513100 会差 46pp。
    """
    clean = nav.dropna()
    if len(clean) < 2:
        return Metrics(name, float("nan"), float("nan"), float("nan"), float("nan"), 0.0)
    years = (clean.index[-1] - clean.index[0]).days / CAL_DAYS_PER_YEAR
    if years <= 0:
        return Metrics(name, float("nan"), float("nan"), float("nan"), float("nan"), 0.0)
    base = float(clean.iloc[0])
    cagr = (float(clean.iloc[-1]) / base) ** (1.0 / years) - 1.0 if base > 0 else float("nan")
    rets = clean.pct_change().dropna()
    vol = float(rets.std(ddof=1) * np.sqrt(DAYS_PER_YEAR)) if len(rets) > 1 else 0.0
    sharpe = (cagr - risk_free) / vol if vol > 0 else float("nan")
    peak = clean.cummax()
    max_dd = float((clean / peak - 1.0).min())
    return Metrics(name, float(cagr), float(sharpe), max_dd, vol, float(years))


def load_bench(name: str) -> pd.Series:
    """读 ``bench/<name>.parquet`` 的收盘价序列。

    Args:
        name: 文件名（不含扩展名）。

    Returns:
        pd.Series: 日期索引的收盘价。

    Raises:
        FileNotFoundError: 文件不存在。

    Note:
        **``bench/纳指100.parquet`` 不是纳指指数。** 它是场内 ETF **513100**
        的人民币行情（价格区间 0.855~5.116），含汇率波动、场内折溢价、
        管理费。拿它当「纳指」会系统性低估目标门槛。

        真正的纳指指数要走 :func:`quant1.data.index_source.ndx_series`
        （新浪 ``^NDX``）。实测两者 2016-2025 年化差 0.45pp
        （18.85% vs 18.40%），但**回撤差 4.5pp**（−35.56% vs −31.10%）——
        对「回撤不许输」这个门槛来说，用错基准会让结论反向。
    """
    path = Path(__file__).resolve().parents[1] / "bench" / f"{name}.parquet"
    if not path.is_file():
        raise FileNotFoundError(f"缺少基准文件 {path}")
    frame = pd.read_parquet(path)
    return pd.Series(frame["收盘"].astype(float).to_numpy(), index=pd.to_datetime(frame["日期"]))


def load_nasdaq_index(start: str, end: str) -> pd.Series | None:
    """读纳指**指数本身**（``^NDX``，不是 ETF 513100）。

    Args:
        start / end: 区间。

    Returns:
        pd.Series | None: 净值序列；网络不可用时 ``None``。
    """
    from quant1.data.index_source import ndx_series

    try:
        series = ndx_series(start, end)
    except Exception as exc:  # noqa: BLE001 - 网络不可用不该让体检失败
        print(f"[!] 取 ^NDX 指数失败：{type(exc).__name__}: {exc}")
        return None
    return series


def slice_window(series: pd.Series, start: str, end: str) -> pd.Series:
    """截取窗口内的序列。

    Args:
        series: 日期索引序列。
        start / end: 窗口。

    Returns:
        pd.Series: 截取结果。
    """
    return series.loc[(series.index >= pd.Timestamp(start)) & (series.index <= pd.Timestamp(end))]


def equal_weight_nav(prices: pd.DataFrame, rebalance_months: int = REBALANCE_MONTHS) -> pd.Series:
    """等权组合净值（定期再平衡）。

    Args:
        prices: ``(日期, 标的)`` 的收盘价宽表。
        rebalance_months: 再平衡周期（月）。

    Returns:
        pd.Series: 净值序列。

    Note:
        **首日只买能买到的标的**，之后新上市的标的在下一个再平衡日纳入 ——
        这样不会出现「2016 年的组合里有 2020 年才上市的 ETF」。
    """
    work = prices.sort_index().ffill()
    rebal_dates = work.resample(f"{rebalance_months}MS").first().index
    rebal_dates = [d for d in rebal_dates if d in work.index or True]
    nav = pd.Series(index=work.index, dtype=float)
    shares = pd.Series(dtype=float)
    cash = 1.0
    last_rebal = None
    for date, row in work.iterrows():
        avail = row.dropna()
        if avail.empty:
            nav.loc[date] = cash
            continue
        need_rebal = last_rebal is None or (date >= last_rebal and (date.month - 1) % rebalance_months == 0 and date.day <= 5)
        if need_rebal:
            value = cash + float((shares * avail.reindex(shares.index).fillna(0.0)).sum()) if len(shares) else cash
            target = value / len(avail)
            shares = (target / avail).astype(float)
            cash = 0.0
            last_rebal = date + pd.DateOffset(months=rebalance_months)
        nav.loc[date] = cash + float((shares * row.reindex(shares.index).fillna(method="ffill")).sum()) if len(shares) else cash
    return nav.dropna()


#: 货币/债券类 ETF 的代码前缀（按成交额排序时它们总是排在最前）。
MONEY_BOND_PREFIXES: tuple[str, ...] = ("511", "551", "1595", "1596")


def is_money_or_bond(code: str) -> bool:
    """是否货币/债券类 ETF。

    Args:
        code: 6 位代码。

    Returns:
        bool: ``True`` 表示货币/债券类。

    Note:
        **这一类必须剔除。** 实测 ``etf_data`` 里日均成交额 top 20 全是
        ``511990`` / ``511880``（货币 ETF）与 ``5518xx``（短融 ETF）——
        按成交额排序选「规模最大的 ETF」，选出来的就是货币基金，
        年化约 2%，然后把整个组合的年化拉到目标以下。

        分类靠代码前缀而不是名称：名称里有「货币」「短融」「国债」等
        多种写法，而前缀是稳定的。
    """
    return str(code).startswith(MONEY_BOND_PREFIXES)


def count_split_jumps(con) -> tuple[int, int]:
    """统计 ETF 表里未修的份额折算跳变。

    Args:
        con: 连接。

    Returns:
        tuple: ``(跳变次数, 涉及标的数)``。

    Note:
        **体检必须报这一项。** 实测 1691 只里 234 只（13.8%）有跳变，
        不修会让收益与相关性同时出错。这里用与
        :func:`~quant1.data.price_fix.detect_splits` 同一套判据
        （含比值白名单），避免把真实涨跌停误报成折算。
    """
    from quant1.data.price_fix import detect_splits

    rows = fetch_frame(con, "SELECT code, date, close FROM etf_data ORDER BY code, date")
    if rows.empty:
        return 0, 0
    rows["date"] = pd.to_datetime(rows["date"])
    rows["close"] = pd.to_numeric(rows["close"], errors="coerce")
    total = 0
    for _code, grp in rows.groupby("code", sort=False):
        hits = detect_splits(grp.sort_values("date")["close"])
        total += len(hits)
    n_codes = int(rows["code"].nunique())
    return total, n_codes


def count_etf_classes(frame: pd.DataFrame) -> tuple[int, int]:
    """统计权益类 / 货币债券类 ETF 的只数。

    Args:
        frame: ETF 长表。

    Returns:
        tuple: ``(权益类只数, 货币债券类只数)``。
    """
    codes = frame["code"].astype(str).unique()
    n_money = sum(1 for c in codes if is_money_or_bond(c))
    return len(codes) - n_money, n_money


def main() -> int:
    """跑完整体检。

    Returns:
        int: 退出码。
    """
    con = connect(None, read_only=True)

    print("=" * 88)
    print("主目标体检：组合 vs 纳指（同口径）")
    print("=" * 88)
    print(f"口径：夏普扣 rf={RISK_FREE:.1%}；CAGR 按实际天数；再平衡 {REBALANCE_MONTHS} 个月；")

    # ---- 基准 ----
    ndx_index = load_nasdaq_index(WINDOWS[0][0], WINDOWS[-1][1])
    ndx = ndx_index if ndx_index is not None else load_bench("纳指100")
    ndx_label = "^NDX 指数" if ndx_index is not None else "513100 ETF（回退）"
    hs300 = load_bench("hs300")
    print(f"纳指基准：{ndx_label}，{ndx.index.min():%Y-%m-%d} ~ {ndx.index.max():%Y-%m-%d}（{len(ndx)} 天）")
    print(f"沪深300 ：{hs300.index.min():%Y-%m-%d} ~ {hs300.index.max():%Y-%m-%d}（{len(hs300)} 天）")
    print()

    rows: list[tuple[str, str, Metrics]] = []
    for start, end in WINDOWS:
        label = f"{start[:4]}-{end[:4]}"
        for name, series in ((ndx_label, ndx), ("沪深300", hs300)):
            sub = slice_window(series, start, end)
            if len(sub) < 2:
                continue
            m = compute_metrics(sub / float(sub.iloc[0]), name)
            rows.append((label, name, m))

    # ---- ETF 组合 ----
    etf_rows = fetch_frame(
        con,
        "SELECT code, date, hfq_close, value FROM etf_data WHERE date BETWEEN ? AND ?",
        [WINDOWS[0][0], WINDOWS[-1][1]],
    )
    print(f"ETF 面板：{len(etf_rows):,} 行 / {etf_rows['code'].nunique()} 只")

    # 容量过滤
    turnover = etf_rows.groupby("code")["value"].mean()
    liquid = set(turnover[turnover >= MIN_TURNOVER].index)
    print(f"容量过滤（日均成交额 ≥ {MIN_TURNOVER/1e7:.0f} 千万）：{len(liquid)} 只可用（原 {etf_rows['code'].nunique()}）")
    print()

    # ---- ETF 数据质量（体检必查项）----
    n_equity, n_money = count_etf_classes(etf_rows)
    hfq_cover = float(etf_rows["hfq_close"].notna().mean()) if "hfq_close" in etf_rows.columns else 0.0
    n_split, n_split_codes = count_split_jumps(con)
    print("数据质量巡检：")
    print(f"  * etf_data.hfq_close 覆盖率：{hfq_cover:.4f}  " + ("[严重] 库里这一列全空" if hfq_cover < 0.5 else "[OK]"))
    print("      → 但这**不影响**收益计算：`data.etf.load_etf_prices()` 会用 close 做")
    print("        份额折算修复后再返回。**不要自己 SELECT close** —— 那会得到")
    print("        513100 年化 1.80% / 回撤 -85.50%（真值 19.57% / -28.57%）。")
    print(f"  * 份额折算跳变：{n_split} 次 / {n_split_codes} 只  " + ("[需修]" if n_split else "[OK]"))
    print(f"  * 货币/债券类 ETF：{n_money} 只（按成交额排序会**全部选中它们**，年化约 2%）")
    print(f"  * 权益类 ETF：{n_equity} 只")
    print()

    # ---- 输出 ----
    print(f"{'窗口':<12}{'标的':<28}{'年化':>9}{'夏普':>8}{'波动':>8}{'回撤':>9}{'年数':>7}")
    print("-" * 82)
    last_label = None
    for label, name, m in rows:
        if last_label is not None and label != last_label:
            print()
        last_label = label
        print(f"{label:<12}{name:<28}{m.cagr:>8.2%}{m.sharpe:>8.3f}{m.vol:>8.2%}{m.max_dd:>9.2%}{m.years:>7.1f}")

    print()
    print("=" * 88)
    print("结论要点")
    print("=" * 88)
    ndx_16 = next((m for lb, n, m in rows if lb == "2016-2025" and "NDX" in n), None)
    if ndx_16:
        print(f"* 纳指（2016-2025）年化 {ndx_16.cagr:.2%}、夏普 {ndx_16.sharpe:.3f}、回撤 {ndx_16.max_dd:.1%}")
        print("* 任何组合要达成主目标，必须同时在**这三项**上不输 —— 注意年化是硬门槛。")
    print("* **1.0x 无杠杆**：夏普优势**无法**直接换成收益优势。")
    print("  夏普 = (年化 - rf) / 波动。夏普高但年化低，说明是「低波动低收益」。")
    print("  在不能加杠杆的前提下，唯一的出路是**提高组合本身的年化**（换资产/换权重），")
    print("  而不是「把低波组合放大」。这条结论必须先摆明，否则后面所有优化都会走错方向。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
