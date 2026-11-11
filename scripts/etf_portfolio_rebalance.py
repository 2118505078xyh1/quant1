"""再平衡扩展：70/30 组合的半年 / 年度再平衡，并加纳指对照。

## 这是什么，不是什么

这是 P3（``scripts/etf_portfolio_switch.py``）跑完之后的**事后探索**，
不是 P3 的预登记检验。P3 的结论（「70/30 + A 股袖子 MA44 切换」跑输静态
70/30）不因本脚本改变。本脚本只回答一个后续问题：

    **同样的 70/30，如果每半年 / 每年把权重拉回 70/30，结果会不会不同？**

## 本次预登记（跑之前写死，跑完不挑频率）

* 资金 100 万：513100 70 万 + A 股袖子 30 万。
* 袖子：默认 512890；159943 的**已登记 MA44 执行信号**为 1 时切到 159943，
  回到 0 时切回 512890。信号、lag、成本、撮合规则与 P3 完全一致。
* **只跑两个频率**：每 126 个交易日（半年）与每 252 个交易日（年度），
  从 2019-01-18 起算，首次再平衡分别在第 126 / 252 个交易日**开盘**。
  不跑季度、月度、阈值再平衡，也不扫描权重。
* 再平衡日按**当日开盘价**估值：总市值 = 两腿现金 + 持仓市值；目标
  513100 = 70%、袖子 = 30%。偏离超过总市值 0.5% 才动手；成交后两腿
  权重都在 1% 以内算完成。
* 再平衡与袖子切换同日发生时，**先完成切换，再做再平衡**；切换未完成
  则跳过本次再平衡并记录，不追补。
* 单次再平衡只做一次尝试：卖出受成交量上限约束，买不完的现金留在腿内，
  不自动续做；结果里报告「完成 / 部分 / 跳过」。
* 成本仍用 ``etf_cost_profile`` + ``etf_exchange_rule``，两次换手都计入。

## 纳指对照（三种口径，不能混着读）

======================  ==========================================  ================
序列                     含义                                          用途
======================  ==========================================  ================
``^NDX``（美元价格）      纳斯达克 100 指数本身，**不含股息、不含汇率**   指数参照
``^NDX`` 人民币折算       上面的指数 × USD/CNY 央行中间价（近似）        人民币参照
513100 场内价             QDII ETF 的人民币成交价，含汇率/折溢价/费用   可投资参照
======================  ==========================================  ================

**^NDX 是价格指数，不含股息；513100 也不保证把股息分出来。** 三者都不是
「纳指全收益」，所以不要把差额全部归因于策略。人民币折算用的是
``akshare.currency_boc_sina`` 的央行中间价，按 A 股交易日 ffill；
这是近似，不建模 QDII 额度、盘后波动与场内溢价。

## 已试 / 未试

* **已试**：P3 的 70/30 不再平衡、静态 70/30 + MA44 袖子切换；本脚本的
  半年 / 年度再平衡（各有「不切换」与「MA44 切换」两版）。
* **未试**：季度 / 月度再平衡、阈值再平衡、按波动率调权重、其他进攻腿、
  A 股袖子做空/对冲、513100 溢价折价建模、样本外滚动。**没有这些变体的
  证据，不要从本脚本外推。**

用法::

    python scripts/etf_portfolio_rebalance.py
"""

from __future__ import annotations

import argparse
import contextlib
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quant1.config import etf_cost_profile, etf_exchange_rule
from quant1.core.types import OrderSide
from quant1.engine.exchange import Exchange
from quant1.metrics.performance import assemble_metrics
from quant1.strategy.runner import TRADE_COLUMNS
from scripts.etf_portfolio_switch import (
    COMBO_CASH,
    DEFENSIVE_CODE,
    OFFENSIVE_CODE,
    SLEEVE_CASH,
    US_CASH,
    US_CODE,
    Book,
    PortfolioResult,
    align_frames,
    attach_metrics,
    build_exec_signal,
    combine_results,
    load_frames,
    run_buy_hold,
    run_switch,
)

#: 预登记的两个再平衡频率（交易日）。
REBALANCE_PERIODS = (("半年", 126), ("年度", 252))
#: 触发再平衡的最小偏离（占总市值）。
TRIGGER_TOLERANCE = 0.005
#: 判定一次再平衡完成的最大偏离（占总市值）。
COMPLETE_TOLERANCE = 0.01


def _new_exchange() -> Exchange:
    """新建一套 ETF 撮合器（每次回测独立账本，不能共用现金）。"""
    return Exchange(rule=etf_exchange_rule(), cost=etf_cost_profile())


def rebalance_legs(
    us: Book,
    sleeve: Book,
    asset: str,
    date: pd.Timestamp,
    aligned: dict[str, pd.DataFrame],
    trigger: float = TRIGGER_TOLERANCE,
    complete: float = COMPLETE_TOLERANCE,
) -> tuple[str, tuple[float, float] | None, tuple[float, float] | None]:
    """把两条腿拉回 70/30；返回 ``(状态, 再平衡前权重, 再平衡后权重)``。

    只在两腿之间转移现金与持仓，不新增外部资金。卖出所得先转入目标腿，
    再买入；买入受成交量上限约束，买不完的现金留在腿内。
    """
    us_value = us.value_at_open([US_CODE], date, aligned)
    sleeve_value = sleeve.value_at_open([asset], date, aligned)
    total = us_value + sleeve_value
    if total <= 0:
        return "blocked: no value", None, None
    before = (us_value / total, sleeve_value / total)
    us_gap = 0.7 * total - us_value
    sleeve_gap = 0.3 * total - sleeve_value
    if abs(us_gap) <= trigger * total and abs(sleeve_gap) <= trigger * total:
        return "within tolerance", before, before

    if us_gap < 0:
        # 纳指腿超配：卖 513100，把现金转给袖子，再买袖子。
        cash_before = us.cash
        us.sell_amount(US_CODE, -us_gap, date, aligned)
        proceeds = us.cash - cash_before
        if proceeds <= 0:
            return "blocked: US sell", before, before
        transfer = min(proceeds, max(sleeve_gap, 0.0))
        if transfer > 0:
            us.cash -= transfer
            sleeve.cash += transfer
            sleeve.buy(asset, transfer, date, aligned)
    else:
        # 袖子超配：卖袖子，把现金转给纳指腿，再买 513100。
        cash_before = sleeve.cash
        sleeve.sell_amount(asset, -sleeve_gap, date, aligned)
        proceeds = sleeve.cash - cash_before
        if proceeds <= 0:
            return "blocked: sleeve sell", before, before
        transfer = min(proceeds, max(us_gap, 0.0))
        if transfer > 0:
            sleeve.cash -= transfer
            us.cash += transfer
            us.buy(US_CODE, transfer, date, aligned)

    us_after = us.value_at_open([US_CODE], date, aligned)
    sleeve_after = sleeve.value_at_open([asset], date, aligned)
    total_after = us_after + sleeve_after
    after = (us_after / total_after, sleeve_after / total_after)
    if abs(after[0] - 0.7) <= complete and abs(after[1] - 0.3) <= complete:
        return "ok", before, after
    return "partial", before, after


def run_rebalanced(
    switch: bool,
    period: int | None,
    dates: pd.DatetimeIndex,
    aligned: dict[str, pd.DataFrame],
    exec_signal: pd.Series,
    label: str,
) -> tuple[PortfolioResult, list[tuple[pd.Timestamp, str, tuple[float, float] | None, tuple[float, float] | None]]]:
    """跑一条组合腿：可选 MA44 袖子切换 + 固定交易日再平衡。

    Args:
        switch: 袖子是否做 MA44 切换；``False`` 时始终持有 512890。
        period: 再平衡周期（交易日）；``None`` 表示不再平衡。
        dates: 回测交易日。
        aligned: 对齐后的三只 ETF 行情。
        exec_signal: 159943 的 T+1 执行信号（0/1）。
        label: 结果标签。

    Returns:
        tuple: ``(组合结果, 再平衡日志)``。日志每项为
        ``(日期, 状态, 再平衡前权重, 再平衡后权重)``。
    """
    us = Book(_new_exchange(), US_CASH)
    sleeve = Book(_new_exchange(), SLEEVE_CASH)
    asset: str | None = None
    pending_from: str | None = None
    navs: list[float] = []
    positions: list[float] = []
    days_offense = 0
    days_defense = 0
    days_cash = 0
    rebalance_indices = set(range(period, len(dates), period)) if period else set()
    rebalance_log: list[tuple[pd.Timestamp, str, tuple[float, float] | None, tuple[float, float] | None]] = []

    for index, date in enumerate(dates):
        desired = OFFENSIVE_CODE if switch and int(exec_signal.at[date]) == 1 else DEFENSIVE_CODE

        # 1. 袖子的初始建仓 / 切换（与 P3 的 run_switch 同语义）。
        if asset is None:
            if sleeve.buy(desired, sleeve.cash, date, aligned):
                if pending_from is not None and desired != pending_from:
                    sleeve.switch_count += 1
                pending_from = None
                asset = desired
        elif desired != asset:
            if sleeve.can_trade(desired, date, OrderSide.BUY, aligned) and sleeve.can_trade(asset, date, OrderSide.SELL, aligned):
                remaining = sleeve.sell_all(asset, date, aligned)
                if remaining == 0:
                    pending_from, asset = asset, None
                    if sleeve.buy(desired, sleeve.cash, date, aligned):
                        if pending_from is not None and desired != pending_from:
                            sleeve.switch_count += 1
                        pending_from = None
                        asset = desired

        # 2. 纳指腿的初始建仓（成交量足够时一次买满）。
        if us.shares.get(US_CODE, 0) == 0:
            us.buy(US_CODE, US_CASH, date, aligned)

        # 3. 到点再平衡；切换未完成则跳过并记录。
        if index in rebalance_indices:
            if asset is None:
                rebalance_log.append((date, "skipped: switch pending", None, None))
            else:
                status, before, after = rebalance_legs(us, sleeve, asset, date, aligned)
                rebalance_log.append((date, status, before, after))

        if asset == OFFENSIVE_CODE:
            days_offense += 1
        elif asset == DEFENSIVE_CODE:
            days_defense += 1
        else:
            days_cash += 1

        us_nav, us_position = us.snapshot(date, aligned)
        sleeve_nav, sleeve_position = sleeve.snapshot(date, aligned)
        navs.append(us_nav + sleeve_nav)
        positions.append(us_position + sleeve_position)

    value_df = pd.DataFrame(
        {
            "strategy_value": np.asarray(navs, dtype=float) / COMBO_CASH,
            "position_value": np.asarray(positions, dtype=float) / COMBO_CASH,
        },
        index=dates,
    )
    trade_rows = us.trades + sleeve.trades
    if trade_rows:
        trade_df = pd.DataFrame(trade_rows)[TRADE_COLUMNS].sort_values("date").reset_index(drop=True)
    else:
        trade_df = pd.DataFrame(columns=TRADE_COLUMNS)

    result = PortfolioResult(
        label=label,
        initial_cash=COMBO_CASH,
        value_df=value_df,
        trade_df=trade_df,
        switch_count=sleeve.switch_count,
        partial_sell_days=sleeve.partial_sell_days,
        sell_blocked_days=sleeve.sell_blocked_days,
        buy_capped=us.buy_capped + sleeve.buy_capped,
        sell_capped=us.sell_capped + sleeve.sell_capped,
        buy_rejections=_merge_rejections(us.buy_rejections, sleeve.buy_rejections),
        sell_rejections=_merge_rejections(us.sell_rejections, sleeve.sell_rejections),
        days_offense=days_offense,
        days_defense=days_defense,
        days_cash=days_cash,
        rebalance_count=len(rebalance_log),
    )
    return result, rebalance_log


def _merge_rejections(left: dict[str, int], right: dict[str, int]) -> dict[str, int]:
    """合并两本账的拒绝原因计数。"""
    out = dict(left)
    for key, value in right.items():
        out[key] = out.get(key, 0) + value
    return out


def _index_result(label: str, series: pd.Series) -> PortfolioResult:
    """把一条指数/ETF 价格序列包成与组合结果同口径的绩效对象。"""
    clean = series.dropna().astype(float)
    if len(clean) < 2:
        raise ValueError(f"{label} 有效点不足")
    values = clean / clean.iloc[0]
    value_df = pd.DataFrame(
        {
            "strategy_value": values.to_numpy(dtype=float),
            "hold_value": values.to_numpy(dtype=float),
            "position_value": values.to_numpy(dtype=float),
        },
        index=clean.index,
    )
    trade_df = pd.DataFrame(columns=TRADE_COLUMNS)
    result = PortfolioResult(label=label, initial_cash=COMBO_CASH, value_df=value_df, trade_df=trade_df)
    result.metrics = assemble_metrics(
        value_df,
        trade_df,
        values.to_numpy(dtype=float),
        COMBO_CASH,
        label,
    )
    return result


def load_usdcny(start: pd.Timestamp, end: pd.Timestamp) -> pd.Series | None:
    """取 USD/CNY 央行中间价（元/美元）；失败返回 ``None``。

    ``akshare.currency_boc_sina`` 的列名是中文且按版本可能乱码，所以按
    **位置**取「央行中间价」（第 5 列），缺失时退到「中行折算价」（第 6 列）。
    原始单位是「元 / 100 美元」，这里除以 100。
    """
    try:
        import akshare as ak
    except ImportError:
        return None
    try:
        # akshare 内部用 tqdm 写 stderr；不包起来会把 43 行进度条插进结果表。
        with contextlib.redirect_stderr(io.StringIO()):
            raw = ak.currency_boc_sina(
                symbol="美元",
                start_date=start.strftime("%Y%m%d"),
                end_date=end.strftime("%Y%m%d"),
            )
    except Exception:  # noqa: BLE001 - 网络/接口异常类型不稳定
        return None
    if raw is None or raw.empty or raw.shape[1] < 6:
        return None
    dates = pd.to_datetime(raw.iloc[:, 0])
    mid = pd.to_numeric(raw.iloc[:, 4], errors="coerce")
    fallback = pd.to_numeric(raw.iloc[:, 5], errors="coerce")
    rate = mid.fillna(fallback) / 100.0
    out = pd.Series(rate.to_numpy(dtype=float), index=pd.DatetimeIndex(dates)).dropna().sort_index()
    if out.empty or float(out.median()) < 3.0 or float(out.median()) > 12.0:
        return None
    return out


def ndx_rows(dates: pd.DatetimeIndex) -> list[PortfolioResult]:
    """构造纳指对照行：美元价格指数与人民币折算。"""
    from quant1.data.index_source import ndx_series

    start, end = dates[0], dates[-1]
    ndx = ndx_series(str(start.date()), str(end.date()))
    if ndx is None or len(ndx) < 2:
        print("  警告：取不到 ^NDX，跳过纳指指数对照。")
        return []
    # 按 A 股交易日估值：美股休市日沿用上一收盘；这是中国投资者实际看到的节奏。
    grid = ndx.index.union(dates)
    ndx_on_dates = ndx.reindex(grid).ffill().bfill().reindex(dates)
    rows = [_index_result("纳指100 ^NDX（美元价格，不含股息）", ndx_on_dates)]

    fx = load_usdcny(start, end)
    if fx is None:
        print("  警告：取不到 USD/CNY，跳过「纳指人民币折算」行。")
        return rows
    fx_on_dates = fx.reindex(fx.index.union(dates)).ffill().bfill().reindex(dates)
    rmb = ndx_on_dates * fx_on_dates
    rows.append(_index_result("纳指100 人民币折算（价格，不含股息）", rmb))
    return rows


def _cost_of(result: PortfolioResult) -> float:
    """Σ佣金 + Σ冲击（滑点已含在成交价里，不重复计）。"""
    if result.trade_df.empty:
        return 0.0
    return float(result.trade_df["commission"].sum() + result.trade_df["impact"].sum())


def _print_table(rows: list[PortfolioResult], title: str) -> None:
    """打印对比表。"""
    print(title)
    print(
        f"{'策略':<34} {'CAGR':>8} {'夏普':>7} {'最大回撤':>9} {'暴露':>8} {'期末(万)':>9} "
        f"{'成交':>5} {'平仓':>5} {'胜率':>7} {'切换':>5} {'再平衡':>6} {'成本(元)':>10}"
    )
    print("-" * 132)
    for result in rows:
        metrics = result.metrics
        closed = int(metrics["tot_trades"])
        win = f"{metrics['win_ratio'] * 100:>6.1f}%" if closed else "     —"
        print(
            f"{result.label:<34} "
            f"{metrics['strategy_cagr'] * 100:>7.2f}% "
            f"{metrics['strategy_sharpe']:>7.3f} "
            f"{metrics['strategy_max_dd'] * 100:>8.2f}% "
            f"{metrics['equity_exposure'] * 100:>7.2f}% "
            f"{metrics['end_value'] / 10000:>9.2f} "
            f"{len(result.trade_df):>5} {closed:>5} {win} {result.switch_count:>5} {result.rebalance_count:>6} {_cost_of(result):>10,.0f}"
        )
    print()


def _print_excess(label: str, base: PortfolioResult, variant: PortfolioResult) -> None:
    """打印相对基准的增量。"""
    a = base.metrics
    b = variant.metrics
    print(
        f"{label}：CAGR {b['strategy_cagr'] * 100 - a['strategy_cagr'] * 100:+.2f}pp，"
        f"夏普 {b['strategy_sharpe'] - a['strategy_sharpe']:+.3f}，"
        f"最大回撤 {b['strategy_max_dd'] * 100 - a['strategy_max_dd'] * 100:+.2f}pp，"
        f"成本 {_cost_of(variant) - _cost_of(base):+,.0f} 元"
    )


def _rebalance_summary(name: str, log: list[tuple[pd.Timestamp, str, tuple[float, float] | None, tuple[float, float] | None]]) -> None:
    """打印一个再平衡频率的诊断。"""
    if not log:
        print(f"  {name}：无再平衡。")
        return
    counts: dict[str, int] = {}
    deviations: list[float] = []
    for _date, status, _before, after in log:
        counts[status] = counts.get(status, 0) + 1
        if after is not None:
            deviations.append(abs(after[0] - 0.7))
    detail = " / ".join(f"{key} {value}" for key, value in counts.items())
    avg_dev = float(np.mean(deviations)) if deviations else float("nan")
    worst_dev = float(np.max(deviations)) if deviations else float("nan")
    print(f"  {name}：{detail}；再平衡后 |纳指权重-70%| 平均 {avg_dev:.2%} / 最大 {worst_dev:.2%}。")


def main(argv: list[str] | None = None) -> int:
    """加载数据、跑不再平衡 / 半年 / 年度三种组合，并打印纳指对照。"""
    parser = argparse.ArgumentParser(description="70/30 组合再平衡 + 纳指对照")
    parser.parse_args(argv)

    print("=" * 132)
    print("70/30 组合再平衡扩展（事后探索，不改 P3 预登记结论）")
    print("=" * 132)

    frames, quality = load_frames()
    calendar, aligned = align_frames(frames)
    common_start = max(frame.index.min() for frame in frames.values())
    common_end = min(frame.index.max() for frame in frames.values())
    dates = calendar[(calendar >= common_start) & (calendar <= common_end)]
    _, exec_signal = build_exec_signal(frames, calendar)

    print("\n[窗口与数据]")
    print(f"  {dates[0].date()} ~ {dates[-1].date()}，{len(dates)} 个交易日（约 {len(dates) / 244:.1f} 年）。")
    print(
        f"  159943 质量：corr {quality.corr:.4f} / max_gap {quality.max_gap:.2%} / "
        f"跟踪误差 {quality.tracking_error:+.2%} / 中位成交额 {quality.median_turnover:,.0f} 元。"
    )
    print("  513100 / 512890 不在 ETF_INDEX，无跟踪指数交叉校验；只做 ±10.5% 物理上限检查。")
    print("  ^NDX 为美元价格指数（不含股息）；人民币折算用央行中间价，均为近似。")

    # 不再平衡的两条基准（与 P3 的 run3 同实现）。
    us_leg = run_buy_hold(US_CODE, US_CASH, dates, aligned, "513100 70万买入持有")
    sleeve_a = run_buy_hold(DEFENSIVE_CODE, SLEEVE_CASH, dates, aligned, "袖子A 512890")
    sleeve_b = run_switch(DEFENSIVE_CODE, OFFENSIVE_CODE, exec_signal, SLEEVE_CASH, dates, aligned, "袖子B MA44切换")
    combo_a = combine_results("组合A 70/30 不再平衡", [us_leg, sleeve_a], COMBO_CASH)
    combo_b = combine_results("组合B 70/30 + MA44 不再平衡", [us_leg, sleeve_b], COMBO_CASH)
    attach_metrics(combo_a, combo_a.value_df["strategy_value"], "combo_A_no_rebalance")
    attach_metrics(combo_b, combo_b.value_df["strategy_value"], "combo_B_no_rebalance")

    # 再平衡变体：各频率 × 是否切换。
    rebalanced: list[PortfolioResult] = []
    logs: dict[str, list[tuple[pd.Timestamp, str, tuple[float, float] | None, tuple[float, float] | None]]] = {}
    for name, period in REBALANCE_PERIODS:
        for switch in (False, True):
            label = f"70/30 {'+ MA44 ' if switch else ''}{name}再平衡"
            result, log = run_rebalanced(switch, period, dates, aligned, exec_signal, label)
            attach_metrics(result, combo_b.value_df["strategy_value"] if switch else combo_a.value_df["strategy_value"], label)
            result.rebalance_count = len(log)
            rebalanced.append(result)
            logs[label] = log

    # 100% 513100 与纳指对照。
    us_100 = run_buy_hold(US_CODE, COMBO_CASH, dates, aligned, "513100 100万买入持有")
    attach_metrics(us_100, us_100.value_df["strategy_value"], "513100_100")
    ndx = ndx_rows(dates)
    for row in ndx:
        # 基准用自身，excess 为 0；绝对指标仍可比。
        attach_metrics(row, row.value_df["strategy_value"], row.label)

    print("\n[组合结果]")
    _print_table([combo_a, combo_b, *rebalanced], "")
    print("[单腿 / 纳指对照]")
    _print_table([us_100, *ndx], "")

    print("[相对「不再平衡」的增量]")
    for result in rebalanced:
        base = combo_b if "MA44" in result.label else combo_a
        _print_excess(f"{result.label} - {base.label}", base, result)

    print("\n[再平衡诊断]")
    for name, _period in REBALANCE_PERIODS:
        for switch in (False, True):
            label = f"70/30 {'+ MA44 ' if switch else ''}{name}再平衡"
            _rebalance_summary(label, logs[label])

    print("\n[读法]")
    print("  1. 再平衡基准是「同样的 70/30、不再平衡」；不是纳指，也不是 513100。")
    print("  2. 再平衡只在第 126 / 252 个交易日开盘执行一次；买不完不追补，结果里的")
    print("     「partial」就是容量/整手约束留下的残差。")
    print("  3. ^NDX 是美元价格指数，不含股息；人民币折算用央行中间价，且按 A 股交易日")
    print("     ffill，不能等同于 QDII 的真实可投资回报。513100 场内价才是可投资参照。")
    print("  4. 窗口只有约 7.8 年、单一历史路径；两个频率是用户指定的，不是扫描出来的。")
    print("  5. 本脚本是 P3 之后的事后探索，不改变 P3 的预登记结论。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
