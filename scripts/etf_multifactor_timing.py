"""多因子时序择时（单标的）：159943 深证成指 ETF。

## 与 ``scripts/multi_factor_cta.py`` 的区别

那边是**截面**问题（31 只里挑 top-k）：秩平均有意义。
本脚本是**时序**问题（1 只标的：买不买）：截面秩恒 0.5，没有意义。
单标的多因子的诚实形态是「**方向硬门 + 质量确认**」，不是秩平均。

## 预登记（跑之前写死，跑完不做「挑最好」）

三个票，全部用 registry 因子（f1~f160 内的名字），全部建在 ``hfq_close``
上（与撮合价同源；``total_close`` 与它只差一个常数归一化因子，R²/CV/MA
差值这类**尺度不变**量在两者上逐位等价）：

====  ==========================  ============================  ========
票    因子                         判据                           含义
====  ==========================  ============================  ========
V1    ``ma_gap60`` (f14)          ``> 0``                        趋势方向（向上）
V2    ``rsquare60`` (f34)         ``> 0.5``                      趋势「干净」（解释 ≥ 一半方差）
V3    ``cv20 < cv60`` (f35/f36)   ``cv20 < cv60``                短窗离散低于长窗 = 企稳
====  ==========================  ============================  ========

**headline 方案（预登记）：``V1 ∧ (V2 ∨ V3)``。** 为什么不是盲目多数决：
R²/CV 是**无方向**的质量量（阴跌同样高 R²、同样「平稳」），只靠质量票
凑满 2/3 会在明确下跌趋势里持仓接飞刀。V1 是硬门：方向不对一律空仓；
方向对时，质量票**至少一张**（干净或企稳）才持有。

消融家族按嵌套严格度展开（headline 夹在中间，不是菜单）::

    V1 ⊃ V1∧V2 ⊃ V1∧(V2∨V3) ⊃ V1∧V2∧V3      （逐层变严格）

## 已试 / 未试（诚实清单）

* **已试**（`HISTORY.md` 3.6）：159943 MA44 状态择时 —— CAGR 2.99% /
  回撤 −23.64% / 暴露 23.16% / 138 笔；指数口径 MA53 交叉验证 3.10%。
* **已试（本脚本，2026-11-11）：R² / CV 进 registry 后的引擎内多因子择时
  —— 结论是负的**：预登记的 ``V1∧(V2∨V3)`` 在 159943 与 159901 上都跑输
  纯方向门，质量票（R²>0.5、``cv20<cv60``）一致为负贡献（详见 HISTORY
  3.6 的「多因子时序择时首试」小节）。消融家族跑完即停，不再加变体。
* 每个变体都报**切换成本**（Σ佣金+Σ冲击，同一费率档，两次换手均计入），
  与 MA44 同口径可比。

## 执行链路（与 ``run_etf_timing`` 逐位一致）

信号：因子在 T 日 ``hfq_close`` 上算出（当日收盘后可知）；
执行：T+1 开盘成交（``lag=1``）；成本：``etf_cost_profile`` + 成交量上限；
预热：因子在全历史上算（2016 之前的数据做预热），净值只统计区间内。

用法::

    python scripts/etf_multifactor_timing.py
    python scripts/etf_multifactor_timing.py --code 159901
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

if __package__ == "" or __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quant1.backtest.timing import run_timing
from quant1.config import etf_cost_profile, etf_exchange_rule
from quant1.data.etf_quote import load_etf_quote
from quant1.factors import library
from quant1.metrics.performance import assemble_metrics
from quant1.strategy.etf_backtest import PRICE_COLUMNS, _buy_hold_values
from quant1.strategy.runner import timing_to_frames

#: 预登记窗口：主窗口与研究阶段 / HISTORY 3.6 的「可信数字」同区间。
PRIMARY_START = "2016-01-04"
#: 次窗口（敏感性用，不参与任何选择）。
SECONDARY_START = "2020-01-02"

#: headline 方案的三个票用到 registry 里的哪些因子。
FACTOR_NAMES = ("ma_gap60", "rsquare60", "cv20", "cv60")

#: V2 的阈值：R² 解释一半方差。**惯例锚点，不是调出来的**；报告里明示。
R2_THRESHOLD = 0.5

#: 初始资金与 MA44 基线一致（容量约束才可比）。
INITIAL_CASH = 1_000_000.0


def factor_frame(quotes: pd.DataFrame, code: str) -> pd.DataFrame:
    """把 registry 因子算到单标的长表上。

    Args:
        quotes: :func:`load_etf_quote` 的行情表（index=date）。
        code: 标的代码（进 ``code`` 列，满足表达式引擎的长表约定）。

    Returns:
        pd.DataFrame: ``date`` + :data:`FACTOR_NAMES` 各列。

    Note:
        **预热段保留 NaN**：60 日窗口在前 59 根不足，投票时显式按空仓处理
        （与 :func:`quant1.strategy.etf_timing.ma_state_signal` 的「预热填 0」
        同一约定，但在这里用 NaN 标记、由投票函数统一转 0，避免两处口径）。
    """
    work = quotes.reset_index() if quotes.index.name == "date" else quotes.copy()
    panel = (
        pd.DataFrame(
            {
                "date": pd.to_datetime(work["date"]),
                "code": code,
                "hfq_close": pd.to_numeric(work["hfq_close"], errors="coerce").to_numpy(),
            }
        )
        .sort_values("date")
        .reset_index(drop=True)
    )
    out = panel[["date"]].copy()
    for name in FACTOR_NAMES:
        out[name] = library.FACTORS[name].evaluate(panel).to_numpy()
    return out


def votes(factors: pd.DataFrame) -> pd.DataFrame:
    """三张票（0/1）：方向 / 质量 / 平稳。预热期显式 0。"""
    v1 = (factors["ma_gap60"] > 0.0).astype(int)
    v2 = (factors["rsquare60"] > R2_THRESHOLD).astype(int)
    v3 = (factors["cv20"] < factors["cv60"]).astype(int)
    # NaN 参与比较得 False（空仓），再显式把预热行清零 —— 双保险
    warm = factors[list(FACTOR_NAMES)].isna().any(axis=1)
    out = pd.DataFrame({"date": factors["date"], "v1": v1, "v2": v2, "v3": v3})
    for col in ("v1", "v2", "v3"):
        out.loc[warm.to_numpy(), col] = 0
    return out


def signal_from_votes(v: pd.DataFrame, rule: str) -> pd.DataFrame:
    """按预登记规则把票合成状态信号。

    Args:
        v: :func:`votes` 的输出。
        rule: ``"V1"`` / ``"V1&V2"`` / ``"V1&V3"`` /
            ``"V1&(V2|V3)"``（headline）/ ``"V1&V2&V3"``。

    Returns:
        pd.DataFrame: ``date``/``signal``（0/1 状态）。
    """
    if rule == "V1":
        sig = v["v1"]
    elif rule == "V1&V2":
        sig = (v["v1"] & v["v2"]).astype(int)
    elif rule == "V1&V3":
        sig = (v["v1"] & v["v3"]).astype(int)
    elif rule == "V1&(V2|V3)":
        sig = (v["v1"] & ((v["v2"] | v["v3"]).astype(int))).astype(int)
    elif rule == "V1&V2&V3":
        sig = (v["v1"] & v["v2"] & v["v3"]).astype(int)
    else:
        raise ValueError(f"未登记的规则 {rule!r}")
    return pd.DataFrame({"date": v["date"], "signal": sig.astype(int)})


def run_custom(quotes: pd.DataFrame, sig: pd.DataFrame, code: str, start: str, label: str) -> dict:
    """用修好的引擎跑一次自定义信号择时（与 ``run_etf_timing`` 同链路）。"""
    work = quotes.reset_index() if quotes.index.name == "date" else quotes.copy()
    work["date"] = pd.to_datetime(work["date"])
    work = work.sort_values("date").reset_index(drop=True)
    merged = work.merge(sig[["date", "signal"]], on="date", how="left")
    merged["signal"] = merged["signal"].fillna(0).astype(int)
    lo = pd.Timestamp(start)
    merged = merged[merged["date"] >= lo].reset_index(drop=True)
    if merged.empty:
        raise ValueError(f"{code} 在 {start} 之后无有效行情")

    timing = run_timing(
        merged[["date", *PRICE_COLUMNS, "volume"]],
        merged[["date", "signal"]],
        cash=INITIAL_CASH,
        cost=etf_cost_profile(),
        rule=etf_exchange_rule(),
        adjusted=True,  # 行情表已给 hfq_*（总收益口径）
        cash_usage=1.0,
        lag=1,  # T 日收盘算信号，T+1 开盘成交
    )
    value_df, trade_df = timing_to_frames(timing)
    value_df = value_df.loc[value_df.index >= lo]
    bench = _buy_hold_values(merged)
    metrics = assemble_metrics(value_df, trade_df, bench, INITIAL_CASH, label)
    # 切换成本：每笔佣金 + 冲击（滑点已含在成交价里）
    switch_cost = float(trade_df["commission"].sum() + trade_df["impact"].sum()) if len(trade_df) else 0.0
    return {"metrics": metrics, "trade_df": trade_df, "switch_cost": switch_cost}


def row(metrics: dict, trade_df: pd.DataFrame, switch_cost: float, label: str) -> str:
    """一行汇总。"""
    trades = int(metrics.get("tot_trades", 0))
    return (
        f"{label:<14} CAGR {metrics['strategy_cagr'] * 100:>7.2f}%  Sharpe {metrics['strategy_sharpe']:>6.3f}"
        f"  MaxDD {metrics['strategy_max_dd'] * 100:>7.2f}%  暴露 {metrics['equity_exposure'] * 100:>6.2f}%"
        f"  交易 {trades:>4} 笔  胜率 {metrics['win_ratio'] * 100:>5.1f}%"
        f"  切换成本 {switch_cost:>10,.0f} 元"
    )


def main() -> int:
    """加载 159943（网络）→ 因子 → 预登记变体 → 汇总表。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code", default="159943", help="ETF 代码（默认 159943）")
    args = parser.parse_args()
    code = args.code

    quotes, quality = load_etf_quote(code, check=False)
    out: list[str] = [
        f"== {code} 多因子时序择时（预登记：V1∧(V2∨V3) headline，R² 阈值 {R2_THRESHOLD}）==",
        f"数据：{len(quotes)} 根 bar，{quotes.index[0].date()} ~ {quotes.index[-1].date()}",
        f"质量：corr={quality.corr:.4f} max_gap={quality.max_gap:.4%} 折算 {quality.n_splits} 次 分红 {quality.n_dividends} 次",
        "",
    ]

    factors = factor_frame(quotes, code)
    v = votes(factors)

    rules = ("V1", "V1&V2", "V1&V3", "V1&(V2|V3)", "V1&V2&V3")
    for start, tag in ((PRIMARY_START, "2016+"), (SECONDARY_START, "2020+")):
        out.append(f"---- 窗口 {tag}（{start} 起，费率/规则/资金与 MA44 基线完全一致）----")
        # MA44 基线：直接走 run_etf_timing（与 HISTORY 3.6 同链路，用于对表）
        from quant1.strategy.etf_backtest import run_etf_timing

        base = run_etf_timing(quotes, period=44, code=code, start_date=start, quality=quality)
        base_cost = float(base.trade_df["commission"].sum() + base.trade_df["impact"].sum()) if len(base.trade_df) else 0.0
        out.append(row(base.metrics, base.trade_df, base_cost, "MA44 基线"))
        for r in rules:
            sig = signal_from_votes(v, r)
            got = run_custom(quotes, sig, code, start, f"{r}@{tag}")
            out.append(row(got["metrics"], got["trade_df"], got["switch_cost"], r))
        out.append("")

    # 暴露合理性：所有变体都是满仓/空仓二态，暴露必须 ≤100%
    out.append("注：全部变体为满仓/空仓二态（equity_exposure ≤ 100%）；")
    out.append("    切换成本 = Σ佣金 + Σ冲击（滑点已含在成交价，与 MA44 同口径可比）。")
    text = "\n".join(out)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
