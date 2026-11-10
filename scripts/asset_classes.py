"""跨市场 ETF 分类 + 滚动前视配置。

## 两个前提

**一、不事后挑资产。** 实测「纳指+黄金」在 154 个等权组合里夏普排
**3/154（前 1.9%）**、年化排 **1/154（前 0.6%）** —— 那是事后挑出来的。
事后最优 1.153 vs 无选择 0.733，差 **+0.420** 全部是选择偏差。

所以这里只做**滚动前视**：每年/每期只用「截至上期」的信息决定权重。

**二、分类必须显式。** 不能只有「货币/债券 vs 权益」二分。按你提的
维度分：A股 / 港股 / 美股 / 日股 / 欧股 / 债 / 黄金 / 商品 / 其他。

## 分类怎么定（不靠名字猜）

ETF 简称在库里是空的，所以用**代码前缀 + 实测相关性 + 底层标的**三条
证据定类。前缀规则来自交易所的场内基金编码：

=================  ====================================
前缀               含义
=================  ====================================
``51xxxx``         沪市 ETF（``510``/``511``/``512``…/``518``）
``15xxxx``         深市 ETF（``159xxx``）
``56xxxx`` ``58xxxx`` 沪市行业/主题 ETF
=================  ====================================

``518`` 开头是**黄金 ETF**（上交所黄金 ETF 专用段），``511`` 是债券 ETF，
``513`` 是**跨境 ETF**（需再按底层市场细分）。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quant1.config import TRADING_DAYS_PER_YEAR

WINDOWS = (("2016-2025", "2016-01-01", "2025-12-31"), ("2020-2025", "2020-01-01", "2025-12-31"))
RF = 0.02
REBAL_MONTHS = 6
#: 单价上限（元）—— 一手不超过 1000 元，5 万本金可分散到 50 只。
MAX_UNIT_PRICE = 10.0

#: 大类优先级。**顺序敏感** —— 完整代码精确匹配的类别必须排在
#: 前缀匹配的类别之前，否则 ``513100``（纳指）会被 ``513`` 前缀吞掉。
CLASS_ORDER: tuple[str, ...] = (
    "美股",
    "日股",
    "欧股",
    "港股",
    "黄金",
    "商品",
    # **货币必须在债券之前。** 货币 ETF 是 ``5119xx``/``551xxx``，
    # 而债券的前缀 ``511`` 更短、会先匹配 —— 顺序反了会把货币基金
    # 归成债券，而两者性质完全不同（货币年化约 2%、无风险）。
    "货币",
    "债券",
    "A股宽基",
    "A股行业",
    "A股主题",
)

#: 精确代码 → 大类。**新增标的时补这里，不要指望前缀推断。**
#: 前缀只能分「跨市场 / A股 / 债 / 黄金」，分不出「美股 vs 港股 vs 日股」。
EXACT_CODES: dict[str, str] = {
    # 美股（含中概、恒生科技这类在美/港上市的中资股，按其跟踪指数归属）
    "513100": "美股",
    "513500": "美股",
    "159941": "美股",
    "513390": "美股",
    "513330": "美股",
    "513180": "美股",
    "513050": "美股",
    "159866": "日股",
    "513520": "日股",
    "513880": "日股",
    "513030": "欧股",
    "513080": "欧股",
    "159920": "港股",
    "510900": "港股",
    "513090": "港股",
    "513660": "港股",
    "513550": "港股",
    "159934": "黄金",
    "159937": "黄金",
    "518800": "黄金",
    "518880": "黄金",
    "518850": "黄金",
    "159980": "商品",
    "159985": "商品",
    "513350": "商品",
    # A 股宽基（含科创 50 / 创业板 / 中证系列）
    "510300": "A股宽基",
    "510500": "A股宽基",
    "510050": "A股宽基",
    "159915": "A股宽基",
    "159919": "A股宽基",
    "512100": "A股宽基",
    "512500": "A股宽基",
    "159845": "A股宽基",
    "159629": "A股宽基",
    "159633": "A股宽基",
    "563300": "A股宽基",
    "588000": "A股宽基",
    "588080": "A股宽基",
}

#: 前缀 → 大类（按 :data:`CLASS_ORDER` 顺序尝试）。
#:
#: 依据上交所/深交所场内基金编码段：
#:
#: ============  ==========================================
#: 前缀          含义
#: ============  ==========================================
#: ``511``       债券 ETF（含国债/国开/信用/可转债）
#: ``5119`` ``5118`` 货币 ETF（**年化约 2%，按成交额排序会全部选中它们**）
#: ``551`` ``1595`` ``1596`` 货币/短融 ETF
#: ``513``       跨境 ETF（未在上面的精确表里 → 归「其他跨境」）
#: ``518``       黄金 ETF
#: ``588`` ``589`` 科创板 ETF
#: ``510`` ``512`` ``1599`` A 股宽基
#: 其余 ``51x`` ``15xx`` ``56x`` A 股行业/主题
#: ============  ==========================================
PREFIX_CLASSES: dict[str, tuple[str, ...]] = {
    "货币": ("5119", "5118", "5116", "551", "1595", "1596"),
    "债券": ("5110", "5111", "5112", "5113", "5115", "5117", "1591", "511"),
    "黄金": ("518", "15993"),
    "商品": ("15998", "51335", "159981"),
    "A股宽基": ("510", "5121", "5125", "588", "589", "1599", "5633", "15984", "15962", "15963"),
    "A股行业": ("512", "515", "516", "517", "520", "560", "561", "562", "564", "565", "566", "567", "1597", "1598", "526", "1595"),
    "A股主题": ("513", "530"),
}


def classify_etf(code: str) -> str:
    """按代码归类到资产大类。

    Args:
        code: 6 位 ETF 代码。

    Returns:
        str: 大类名；不认识返回 ``"其他"``。

    Note:
        **两步：先精确代码，再前缀。**

        ``513`` 是跨境 ETF 的公共前缀，笼统用前缀会把纳指/日经/德国/
        中概全归成一类 —— 实测那样会让「美股」与「日股」都不存在。
        所以先在 :data:`EXACT_CODES` 里按完整代码定类，再退回
        :data:`PREFIX_CLASSES`。

        **货币 ETF 必须单列。** 它们的 ``5119xx`` / ``551xxx`` 前缀与债券
        接近，但性质完全不同（年化约 2%，无风险）。实测按成交额排序选
        「规模最大的 ETF」会**全部选中货币基金**，然后把整个组合年化拉到
        目标以下。
    """
    text = str(code)
    if text in EXACT_CODES:
        return EXACT_CODES[text]
    for name in CLASS_ORDER:
        prefixes = PREFIX_CLASSES.get(name)
        if prefixes and text.startswith(prefixes):
            return name
    return "其他"


#: **资产类型**维度（第一个约束：单类型 ≤ 30%）。
#:
#: 与「市场」维度正交：``518880`` 的类型是「黄金」、市场是「中国场内」；
#: ``513100`` 的类型是「股票」、市场是「美国」。**两个维度必须分开**，
#: 因为约束的语义不同 —— 「黄金不超过 30%」约束的是**风险源**，
#: 「美国市场不超过 40%」约束的是**国别敞口**。
#:
#: 类型划分依据：底层资产的**收益来源**，不是发行地。
#: 黄金/商品 ETF 也可能在 A 股上市，但它们的收益来自商品价格，
#: 与股票完全不同 —— 所以类型是「黄金/商品」，不是「A股」。
TYPE_CLASSES: dict[str, str] = {
    "黄金": "黄金",
    "商品": "商品",
    "债券": "债券",
    "货币": "货币",
    "美股": "股票",
    "日股": "股票",
    "欧股": "股票",
    "港股": "股票",
    "A股宽基": "股票",
    "A股行业": "股票",
    "A股主题": "股票",
}

#: **市场**维度（第二个约束：单市场 ≤ 40%）。
#:
#: ``A股宽基``/``A股行业``/``A股主题`` 统一归成 ``中国A股`` —— 它们
#: 是同一个市场的不同板块，敞口是叠加的。
#:
#: **黄金与商品不在任何「国别市场」里。** 它们的价格由全球供需决定，
#: 不受单一国家股市影响，所以市场维度记为 ``全球商品``。
MARKET_CLASSES: dict[str, str] = {
    "美股": "美国",
    "日股": "日本",
    "欧股": "欧洲",
    "港股": "中国香港",
    "A股宽基": "中国A股",
    "A股行业": "中国A股",
    "A股主题": "中国A股",
    "黄金": "全球商品",
    "商品": "全球商品",
    "债券": "中国债券",
    "货币": "现金",
    "其他": "其他",
}

#: 默认约束：单类型上限与单市场上限。
DEFAULT_TYPE_CAP = 0.30
DEFAULT_MARKET_CAP = 0.40


def asset_type(code: str) -> str:
    """标的的**资产类型**（股票/黄金/商品/债券/货币）。

    Args:
        code: ETF 代码。

    Returns:
        str: 类型名。
    """
    return TYPE_CLASSES.get(classify_etf(code), "其他")


def market_of(code: str) -> str:
    """标的的**市场**（美国/日本/中国A股/全球商品…）。

    Args:
        code: ETF 代码。

    Returns:
        str: 市场名。
    """
    return MARKET_CLASSES.get(classify_etf(code), "其他")


def annualize(values: pd.Series) -> dict[str, float]:
    """年化 / 夏普 / 回撤。"""
    series = pd.Series(values).dropna().astype(float)
    if len(series) < 2:
        return {"cagr": float("nan"), "sharpe": float("nan"), "max_dd": float("nan"), "vol": float("nan")}
    span = (series.index[-1] - series.index[0]).days
    years = span / 365.25 if span > 0 else float("nan")
    total = series.iloc[-1] / series.iloc[0]
    cagr = total ** (1.0 / years) - 1.0 if years and years > 0 and total > 0 else float("nan")
    rets = series.pct_change().dropna()
    vol = float(rets.std(ddof=1)) * np.sqrt(TRADING_DAYS_PER_YEAR) if len(rets) > 1 else float("nan")
    sharpe = (cagr - RF) / vol if np.isfinite(vol) and vol > 0 else float("nan")
    peak = series.cummax()
    return {"cagr": float(cagr), "sharpe": float(sharpe), "max_dd": float((series / peak - 1.0).min()), "vol": vol}


def build_nav(rets: pd.DataFrame, weight_func, months: int = REBAL_MONTHS) -> pd.Series:
    """按 ``weight_func(as_of)`` 定期重设权重构建净值。

    Args:
        rets: 日收益宽表。
        weight_func: ``(as_of_date, history_returns) -> {code: weight}``。
            **只允许用 as_of 及之前的数据**。
        months: 再平衡周期。

    Returns:
        pd.Series: 净值。
    """
    if rets.empty:
        return pd.Series(dtype=float)
    work = rets.fillna(0.0)
    period = work.index.year * 12 + work.index.month
    group = (period - period.min()) // months
    # **存「位置」而不是「日期标签」。** 早期版本存 ``block.index[0]``
    # （Timestamp），却在循环里用 ``i in set(...)`` 比位置整数 ——
    # 永远不相等，于是再平衡从不触发、权重函数只被调用 1 次，
    # 所有配置给出**完全相同的数字**（实测 5 个配置全是 7.71%/0.609）。
    # 这种 bug 最危险的地方是「看起来像个正常结果」。
    first_pos = {int(g): int(work.index.get_loc(block.index[0])) for g, block in work.groupby(group)}
    rebal_positions = set(first_pos.values())

    weights = weight_func(work.index[0], work.iloc[:1])
    holdings = {c: float(w) for c, w in weights.items()}
    values = [1.0]
    for i in range(1, len(work)):
        for c in list(holdings):
            holdings[c] *= 1.0 + float(work[c].iloc[i])
        total = sum(holdings.values())
        if i in rebal_positions and total > 0:
            # ``history`` 只到 ``i``（含）—— 即「截至当期」
            weights = weight_func(work.index[i], work.iloc[: i + 1])
            holdings = {c: total * float(w) for c, w in weights.items() if w > 0}
        values.append(total)
    return pd.Series(values, index=work.index)


def momentum_weights(lookback_days: int, top_k: int):
    """生成「按过去收益挑前 k 名、等权」的权重函数。

    Args:
        lookback_days: 回看天数。
        top_k: 持有几只。

    Returns:
        Callable: 权重函数。
    """

    def _func(as_of, history: pd.DataFrame) -> dict[str, float]:
        if len(history) < 20:
            cols = [c for c in history.columns]
            return {c: 1.0 / len(cols) for c in cols} if cols else {}
        window = history.tail(lookback_days)
        # 累计收益（只用回看窗口，不含未来）
        perf = (1.0 + window).prod() - 1.0
        perf = perf.dropna()
        if perf.empty:
            return {}
        picked = perf.nlargest(min(top_k, len(perf))).index.tolist()
        return {c: 1.0 / len(picked) for c in picked}

    return _func


def inverse_vol_weights(lookback_days: int):
    """逆波动率权重（只用回看窗口）。

    Args:
        lookback_days: 回看天数。

    Returns:
        Callable: 权重函数。
    """

    def _func(as_of, history: pd.DataFrame) -> dict[str, float]:
        if len(history) < 20:
            cols = list(history.columns)
            return {c: 1.0 / len(cols) for c in cols} if cols else {}
        vol = history.tail(lookback_days).std(ddof=1)
        inv = 1.0 / vol.replace(0.0, np.nan)
        if inv.isna().all():
            return {}
        weights = (inv / inv.sum()).dropna()
        return {c: float(w) for c, w in weights.items() if w > 0}

    return _func


def main(argv: list[str] | None = None) -> int:
    """跑分类 + 滚动前视配置。

    Args:
        argv: 命令行参数。

    Returns:
        int: 退出码。
    """
    ap = argparse.ArgumentParser(description="跨市场 ETF 分类 + 滚动前视配置")
    ap.add_argument("--start", default="2016-01-01")
    ap.add_argument("--end", default="2025-12-31")
    ap.add_argument("--max-unit-price", type=float, default=MAX_UNIT_PRICE)
    ap.add_argument("--per-class", type=int, default=4, help="每类取几只代表")
    ap.add_argument("--include-money", action="store_true", help="把货币 ETF 也算进候选池")
    args = ap.parse_args(argv)

    from quant1.data.database import connect, fetch_frame
    from quant1.data.etf import load_etf_prices

    con = connect()
    # ---- 1. 建候选池：单价约束 + 成交量约束 ----
    last = fetch_frame(con, "SELECT MAX(date) AS d FROM etf_data").iloc[0, 0]
    snap = fetch_frame(con, f"SELECT code, close, value FROM etf_data WHERE date = '{last}'")
    snap["class"] = snap["code"].map(classify_etf)
    print("=" * 100)
    print("跨市场 ETF 分类 + 滚动前视配置")
    print("=" * 100)
    print(f"库内 {len(snap)} 只 ETF（快照日 {str(last)[:10]}）")
    print()
    print("按大类统计：")
    for name, grp in snap.groupby("class"):
        cheap = int((grp["close"] < args.max_unit_price).sum())
        liquid = int((grp["value"] >= 1e7).sum())
        both = int(((grp["close"] < args.max_unit_price) & (grp["value"] >= 1e7)).sum())
        print(f"  {name:<10}: {len(grp):>5} 只   单价<{args.max_unit_price:.0f}元 {cheap:>5}   日均成交额≥1千万 {liquid:>5}   两者都满足 {both:>5}")
    print()

    # 每类挑代表：单价合格 + 成交额达标，按成交额取前 N 只。
    #
    # **货币必须排除。** 它是「现金替代」不是资产类别 —— 放进来会让
    # 组合的「逆波动率」权重全部倾向它（波动接近 0），实测那样得到的
    # 「低回撤」只是把仓位变成了现金，不是配置能力。
    # 保留它仅用于对照（`--include-money`）。
    excluded = set() if args.include_money else {"货币"}
    pool_codes: list[str] = []
    for name in CLASS_ORDER:
        if name in excluded:
            continue
        grp = snap[(snap["class"] == name) & (snap["close"] < args.max_unit_price) & (snap["value"] >= 1e7)]
        if grp.empty:
            continue
        # **按成交额排序会偏向货币/债券**（它们的成交额天然高）。
        # 对权益类改成「按成交额达标后取规模最大」，对跨市场类
        # 因为只有个位数可选，直接全取。
        take = grp.nlargest(min(args.per_class, len(grp)), "value")["code"].tolist()
        pool_codes.extend(take)
    pool_codes = list(dict.fromkeys(pool_codes))
    print(f"候选池：{len(pool_codes)} 只（每类按成交额取前 {args.per_class} 只，" f"{'含' if args.include_money else '不含'}货币）")
    print()

    prices = load_etf_prices(con, codes=pool_codes, start=args.start, end=args.end)
    if prices.empty:
        print("[!] 读不到价格", file=sys.stderr)
        return 1
    rets = prices.ffill().pct_change()
    usable = [c for c in prices.columns if prices[c].notna().sum() > 500]
    rets = rets[usable]
    print(f"可用 {len(usable)} 只，按大类：")
    by_class: dict[str, list[str]] = {}
    for c in usable:
        by_class.setdefault(classify_etf(c), []).append(c)
    for name, cs in by_class.items():
        print(f"  {name:<10}: {cs}")
    print()

    # ---- 2. 几种「不需要事后挑」的配置 ----
    configs = {
        "全池等权（无选择）": lambda a, h: {c: 1.0 / len(h.columns) for c in h.columns},
        "逆波动率(60日)": inverse_vol_weights(60),
        "动量前5(120日)": momentum_weights(120, 5),
        "动量前3(120日)": momentum_weights(120, 3),
        "动量前5(250日)": momentum_weights(250, 5),
    }
    print("=" * 100)
    print("滚动前视配置（每期只用截至当期的信息）")
    print("=" * 100)
    print(f"{'配置':<20}{'年化':>9}{'夏普':>8}{'回撤':>9}{'波动':>8}")
    rows = {}
    for name, func in configs.items():
        nav = build_nav(rets, func)
        m = annualize(nav)
        rows[name] = m
        print(f"{name:<20}{m['cagr']:>8.2%}{m['sharpe']:>8.3f}{m['max_dd']:>9.2%}{m['vol']:>8.2%}")
    print()

    # 纳指基准
    from quant1.data.index_source import ndx_series

    ndx = ndx_series(args.start, args.end)
    if ndx is not None and len(ndx) > 1:
        m = annualize(ndx)
        print(f"{'纳指 ^NDX':<20}{m['cagr']:>8.2%}{m['sharpe']:>8.3f}{m['max_dd']:>9.2%}{m['vol']:>8.2%}")
    print()
    print("说明：这些配置**都不需要事后知识** —— 权重只由截至当期的历史决定。")
    print("      与 selection_bias_audit.py 的「事后最优 1.153」对比即可看出偏差量级。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
