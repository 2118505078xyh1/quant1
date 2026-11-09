"""技术指标计算（纯函数，无 UI 依赖）。

从旧项目 ``indicators.py``（487 行，其中大半是给前端的 UI 声明元数据）+
``backtest/data_handler.py::calculate_indicators``（175 行实现）迁移。

**只迁移计算逻辑，不迁移 UI 声明。** 旧项目的 ``INDICATOR_DEFS`` 是给
Web 前端用的（``key``/``label``/``group``/``render``/``outputs``/``params``），
属于展示层。新项目的参数字典直接就是默认值，改参数传 ``**overrides``。

实现细节上的取舍（全部保留旧项目的理由）
----------------------------------------
1. **RSI 用 Wilder 平滑**（``alpha = 1/n``）而不是简单均值 —— 后者会让 RSI
   在长周期上对最近的价格变化反应过快，与通达信/同花顺对不上。
2. **只涨不跌时 RSI = 100 而不是 NaN。** ``loss=0`` 时 ``rs`` 为 inf，
   ``100 - 100/(1+inf)`` 会得到 NaN，所以显式补 100。
3. **KDJ 用 ``ewm(com=n-1)``** —— 等价于通达信的 ``SMA(X, N, 1)``。
4. **+DM/-DM 互相排斥**（Wilder 原始定义）：同时满足时按幅度取大者。
5. **OBV 用 ``sign`` 而不是布尔索引** —— 让 NaN（停牌）自然传播，
   停牌日的量不被算进去。
6. **``sma_diff`` 只有一条均线时给 0 而不是 NaN** —— 「差」在数学上就是 0，
   给 NaN 会让整条线消失，用户以为指标坏了。
7. **``turnover_pct`` 是数据源自带的 ``turnover`` × 100**，不是算出来的。
   放在这一层是为了让「声明的列」与「算完有的列」严格一致。
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

logger = __import__("logging").getLogger(__name__)

#: 默认参数。旧项目把它们声明在 ``INDICATOR_DEFS`` 的 ``params`` 里，
#: 这里直接当默认值 —— 改参数由调用方 ``calculate_indicators(df, sma_periods=[5,20])``。
DEFAULT_PARAMS: dict[str, Any] = {
    "sma_periods": [5, 10, 20, 60],
    "ema_periods": [12, 26],
    "boll_period": 20,
    "boll_mult": 2.0,
    "donchian_period": 20,
    "macd_fast": 12,
    "macd_slow": 26,
    "macd_signal": 9,
    "rsi_n": 14,
    "kdj_n": 9,
    "kdj_k": 3,
    "kdj_d": 3,
    "cci_n": 14,
    "atr_n": 14,
    "dmi_n": 14,
    "wr_n": 14,
    "bias_n": 6,
    "roc_n": 12,
    "mfi_n": 14,
}

#: 每个指标产出的列名（供测试与文档核对）。
INDICATOR_OUTPUTS: dict[str, list[str]] = {
    "sma": ["sma_{period}"],
    "ema": ["ema_{period}"],
    "boll": ["boll_upper", "boll_mid", "boll_lower", "bbw"],
    "donchian": ["donchian_upper", "donchian_mid", "donchian_lower"],
    "macd": ["macd", "signal", "hist"],
    "rsi": ["rsi"],
    "kdj": ["kdj_k", "kdj_d", "kdj_j"],
    "cci": ["cci"],
    "atr": ["atr"],
    "dmi": ["plus_di", "minus_di", "adx"],
    "wr": ["wr"],
    "bias": ["bias"],
    "roc": ["roc"],
    "mfi": ["mfi"],
    "obv": ["obv"],
}

#: 必需的输入列（大小写不敏感匹配）。
REQUIRED_COLUMNS = ("open", "high", "low", "close", "volume")


def _div(numerator: pd.Series, denominator: pd.Series | float) -> pd.Series:
    """安全除法：分母为 0 时返回 NaN，而不是 inf。

    Args:
        numerator: 分子。
        denominator: 分母。可以是 ``Series`` 也可以是标量。

    Returns:
        pd.Series: 结果。

    Note:
        ``pandas`` 默认 ``0/0 = NaN`` 但 ``x/0 = inf``。inf 会污染后续
        所有计算（``rolling.mean()`` 遇 inf 直接变 inf），所以统一转 NaN。

        **必须支持标量分母。** 旧实现的签名是
        ``_div(numerator, denominator)`` 且显式分支处理标量
        （``np.nan if not denominator else denominator``）。新实现曾只写
        ``denominator.where(...)`` —— 传标量直接
        ``AttributeError: 'float' object has no attribute 'where'``。
        当前调用点恰好都是 Series，所以没暴露，但契约是错的。
    """
    if isinstance(denominator, pd.Series):
        denom: pd.Series | float = denominator.where(denominator != 0)
    else:
        denom = float("nan") if not denominator else denominator
    return numerator / denom


def standardize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """把列名标准化成小写 ``open/high/low/close/volume``。

    Args:
        frame: 原始表（可能是 ``Open``/``Close``，也可能是 ``hfq_open``）。

    Returns:
        pd.DataFrame: 列名标准化后的副本。只保留**一套**价格列。

    Raises:
        ValueError: 缺少必需列。

    Note:
        旧项目要求调用方先调 ``standardize_dataframe``。现在合并进来 ——
        少一步手工操作就少一类「忘了标准化导致 KeyError」的 bug。

        **原始价与复权价同名时必须只留一套，不能两套都映射成 ``open``。**
        宽表 ``stocks_data_all`` 同时有 ``open`` 与 ``hfq_open``，早前的实现
        会重命名出**两个** ``open`` 列，于是
        ``work["sma_5"] = close.rolling(...)``  抛
        ``ValueError: Cannot set a DataFrame with multiple columns to the
        single column sma_5`` —— 报错信息指向指标赋值，根因却在列名映射，
        很难一眼看出。

        **优先取原始列**（``open``），复权列只在原始列缺失时当回退。
        这保留了旧项目的口径 —— 旧实现把 ``open`` 重命名成 CamelCase
        ``Open``，而 ``hfq_open`` 不在重命名表里所以保持原名，两者本就
        不会撞名；指标算的是**不复权价**。改成一律取复权价会让
        ``sma_5`` 等 33 列与旧项目差 **1.3e4** 量级（601519 实测）——
        那不是精度问题，是换了一套价格。
    """
    work = frame.copy()
    # 第一遍：为每个逻辑列选源列名。**原始列优先**，复权列只在没有原始列时当回退。
    chosen: dict[str, str] = {}
    extra: dict[str, str] = {}
    for col in work.columns:
        low = str(col).lower()
        if low == "turnover":
            extra["turnover"] = col
            continue
        for base in REQUIRED_COLUMNS:
            if low == base and base not in chosen:
                chosen[base] = col
                break
    for col in work.columns:
        low = str(col).lower()
        for base in REQUIRED_COLUMNS:
            if low == f"hfq_{base}" and base not in chosen:
                chosen[base] = col
                break
    missing = [c for c in REQUIRED_COLUMNS if c not in chosen]
    if missing:
        raise ValueError(f"缺少必需列 {missing}；实际列 {list(frame.columns)[:12]}")
    # 第二遍：按位置顺序重建，避免重命名后再 drop 走到重名列的歧义。
    keep = set(chosen.values())
    rename = {src: base for base, src in chosen.items()}
    cols = [c for c in work.columns if c in keep]
    out = work.loc[:, cols].rename(columns=rename)
    for base, src in extra.items():
        if src not in out.columns and src in work.columns:
            out[base] = work[src].to_numpy()
    return out


def normalize_params(overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """合并默认参数与覆盖值，并做类型校验。

    Args:
        overrides: 覆盖值。支持扁平键（``macd_fast``）与嵌套键
            （``macd_params={"fast": 10}``）两种写法。

    Returns:
        dict: 完整参数。

    Raises:
        ValueError: 未知参数名，或周期 <= 0。

    Note:
        **未知参数名要报错。** 旧实现是静默忽略 —— 用户传
        ``{"macd_fastt": 10}`` 会以为改了参数，实际跑的还是默认值。
    """
    params = {k: (list(v) if isinstance(v, list) else v) for k, v in DEFAULT_PARAMS.items()}
    if not overrides:
        return params
    flat: dict[str, Any] = {}
    for key, value in overrides.items():
        # 嵌套写法：{prefix}_params: {suffix: value} -> {prefix}_{suffix}
        if key.endswith("_params") and isinstance(value, dict):
            prefix = key[: -len("_params")]
            for sub, sub_value in value.items():
                flat[f"{prefix}_{sub}"] = sub_value
        else:
            flat[key] = value
    unknown = sorted(set(flat) - set(params))
    if unknown:
        raise ValueError(f"未知指标参数 {unknown}；可用：{sorted(params)}")
    params.update(flat)
    for key, value in params.items():
        if key.endswith("_periods"):
            if not isinstance(value, (list, tuple)) or not value:
                raise ValueError(f"{key} 必须是非空列表，收到 {value!r}")
            if any(int(v) <= 0 for v in value):
                raise ValueError(f"{key} 的周期必须 > 0，收到 {value!r}")
            params[key] = [int(v) for v in value]
        elif isinstance(value, (int, float)) and key.split("_")[-1] in {"period", "n", "fast", "slow", "signal", "k", "d"}:
            if value <= 0:
                raise ValueError(f"{key} 必须 > 0，收到 {value}")
    return params


def calculate_indicators(frame: pd.DataFrame, **overrides: Any) -> pd.DataFrame:
    """计算全部技术指标。

    Args:
        frame: 行情表，至少含 ``open/high/low/close/volume``
            （大小写不敏感；``hfq_open`` 等复权列也接受）。
        **overrides: 指标参数覆盖（如 ``sma_periods=[5, 20]``）。

    Returns:
        pd.DataFrame: 原数据的副本 + 各指标列。

    Raises:
        ValueError: 缺必需列，或参数非法。

    Examples:
        >>> df = pd.DataFrame({
        ...     "open": [1.0] * 30, "high": [1.1] * 30, "low": [0.9] * 30,
        ...     "close": list(range(1, 31)), "volume": [100] * 30,
        ... })
        >>> out = calculate_indicators(df, sma_periods=[5], rsi_n=6)
        >>> "sma_5" in out.columns and "rsi" in out.columns
        True
    """
    work = standardize_columns(frame)
    p = normalize_params(overrides)

    close, high, low, volume = work["close"], work["high"], work["low"], work["volume"]

    # ---------- 主图：均线 ----------
    for period in p["sma_periods"]:
        work[f"sma_{period}"] = close.rolling(window=period).mean()
    for period in p["ema_periods"]:
        work[f"ema_{period}"] = close.ewm(span=period, adjust=False).mean()

    # ---------- 主图：布林带 ----------
    # 布林带是**一个**指标、三条线共用同一个 period 与倍数。拆开会让
    # 「只画下轨」这种没有技术分析含义的组合出现。
    work["boll_mid"] = close.rolling(window=p["boll_period"]).mean()
    std = close.rolling(window=p["boll_period"]).std()
    work["boll_upper"] = work["boll_mid"] + p["boll_mult"] * std
    work["boll_lower"] = work["boll_mid"] - p["boll_mult"] * std
    # BBW 与布林带共用 period/倍数 —— 它就是「带有多宽」
    work["bbw"] = _div(work["boll_upper"] - work["boll_lower"], work["boll_mid"])

    # ---------- 主图：唐奇安通道 ----------
    work["donchian_upper"] = high.rolling(window=p["donchian_period"]).max()
    work["donchian_lower"] = low.rolling(window=p["donchian_period"]).min()
    work["donchian_mid"] = (work["donchian_upper"] + work["donchian_lower"]) / 2

    # ---------- MACD ----------
    ema_fast = close.ewm(span=p["macd_fast"], adjust=False).mean()
    ema_slow = close.ewm(span=p["macd_slow"], adjust=False).mean()
    work["macd"] = ema_fast - ema_slow
    work["signal"] = work["macd"].ewm(span=p["macd_signal"], adjust=False).mean()
    work["hist"] = work["macd"] - work["signal"]

    # ---------- RSI（Wilder 平滑） ----------
    delta = close.diff()
    gain = delta.where(delta > 0, 0).ewm(alpha=1 / p["rsi_n"], adjust=False).mean()
    loss = -delta.where(delta < 0, 0).ewm(alpha=1 / p["rsi_n"], adjust=False).mean()
    rs = _div(gain, loss)
    work["rsi"] = 100 - _div(pd.Series(100.0, index=work.index), 1 + rs)
    # 只涨不跌：loss=0 -> rs=inf -> 上面得到 NaN，显式补 100
    work.loc[(loss == 0) & (gain > 0), "rsi"] = 100.0
    work.loc[(loss == 0) & (gain == 0), "rsi"] = np.nan

    # ---------- KDJ（ewm(com=n-1) 等价通达信 SMA(X,N,1)） ----------
    low_n = low.rolling(window=p["kdj_n"]).min()
    high_n = high.rolling(window=p["kdj_n"]).max()
    rsv = _div(close - low_n, high_n - low_n) * 100
    work["kdj_k"] = rsv.ewm(com=p["kdj_k"] - 1, adjust=False).mean()
    work["kdj_d"] = work["kdj_k"].ewm(com=p["kdj_d"] - 1, adjust=False).mean()
    work["kdj_j"] = 3 * work["kdj_k"] - 2 * work["kdj_d"]

    # ---------- CCI ----------
    tp = (high + low + close) / 3
    ma_tp = tp.rolling(window=p["cci_n"]).mean()
    md_tp = (tp - ma_tp).abs().rolling(window=p["cci_n"]).mean()
    work["cci"] = _div(tp - ma_tp, 0.015 * md_tp)

    # ---------- ATR / DMI（共用真实波幅） ----------
    h_l = high - low
    h_pc = (high - close.shift(1)).abs()
    l_pc = (low - close.shift(1)).abs()
    tr = pd.concat([h_l, h_pc, l_pc], axis=1).max(axis=1)

    work["atr"] = tr.rolling(window=p["atr_n"]).mean()

    dmi_n = p["dmi_n"]
    # +DM/-DM 互相排斥 —— 同时满足时按幅度取大者（Wilder 原始定义）
    up_move = high - high.shift(1)
    down_move = low.shift(1) - low
    plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0.0), index=work.index)
    minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0.0), index=work.index)
    atr_wilder = tr.ewm(alpha=1 / dmi_n, adjust=False).mean()
    plus_di = 100 * _div(plus_dm.ewm(alpha=1 / dmi_n, adjust=False).mean(), atr_wilder)
    minus_di = 100 * _div(minus_dm.ewm(alpha=1 / dmi_n, adjust=False).mean(), atr_wilder)
    dx = 100 * _div((plus_di - minus_di).abs(), plus_di + minus_di)
    work["plus_di"] = plus_di
    work["minus_di"] = minus_di
    work["adx"] = dx.ewm(alpha=1 / dmi_n, adjust=False).mean()

    # ---------- 威廉 %R ----------
    # 值域 -100~0（越接近 -100 越超卖）。取通行的负值口径，与通达信一致。
    wr_high = high.rolling(window=p["wr_n"]).max()
    wr_low = low.rolling(window=p["wr_n"]).min()
    work["wr"] = -100 * _div(wr_high - close, wr_high - wr_low)

    # ---------- BIAS / ROC ----------
    bias_ma = close.rolling(window=p["bias_n"]).mean()
    work["bias"] = 100 * _div(close - bias_ma, bias_ma)
    work["roc"] = 100 * _div(close - close.shift(p["roc_n"]), close.shift(p["roc_n"]))

    # ---------- MFI（带量的 RSI） ----------
    raw_money_flow = tp * volume
    direction = tp.diff()
    positive_sum = raw_money_flow.where(direction > 0, 0.0).rolling(window=p["mfi_n"]).sum()
    negative_sum = raw_money_flow.where(direction < 0, 0.0).rolling(window=p["mfi_n"]).sum()
    money_ratio = _div(positive_sum, negative_sum)
    work["mfi"] = 100 - _div(pd.Series(100.0, index=work.index), 1 + money_ratio)
    work.loc[(negative_sum == 0) & (positive_sum > 0), "mfi"] = 100.0

    # ---------- OBV ----------
    # 用 sign 而不是布尔索引：让 NaN（停牌）自然传播，停牌日的量不被算进去。
    work["obv"] = (np.sign(close.diff().fillna(0.0)) * volume).fillna(0.0).cumsum()

    # ---------- 换手率 ----------
    # 不是算出来的，是数据源自带的（turnover 存小数，0.0017 = 0.17%）。
    if "turnover" in work.columns:
        work["turnover_pct"] = work["turnover"] * 100

    # ---------- SMA 差 ----------
    # 只有一条均线时给 0（而不是 NaN）：「差」在数学上就是 0。
    sma_periods = p["sma_periods"]
    if len(sma_periods) >= 2:
        work["sma_diff"] = work[f"sma_{sma_periods[0]}"] - work[f"sma_{sma_periods[1]}"]
    else:
        work["sma_diff"] = 0.0

    return work


def find_macd_cross(macd: pd.Series, signal: pd.Series) -> pd.DataFrame:
    """标记 MACD 与信号线的金叉/死叉。

    Args:
        macd: DIF 序列。
        signal: DEA 序列。

    Returns:
        pd.DataFrame: 两列布尔（``golden`` / ``dead``），index 与输入一致。

    Note:
        **只在「前一天明确在另一侧」时才算交叉。** 用 ``<=``/``>=`` 会把
        「连续三天都在同侧」也算成交叉，因为等号成立。必须用严格不等号
        判断前一天，再判断今天越过去了。
    """
    diff = macd - signal
    prev = diff.shift(1)
    golden = (prev < 0) & (diff > 0)
    dead = (prev > 0) & (diff < 0)
    return pd.DataFrame({"golden": golden, "dead": dead}, index=macd.index)


def all_output_columns(params: dict[str, Any] | None = None) -> list[str]:
    """列出给定参数下会产出的全部指标列名。

    Args:
        params: 参数覆盖。

    Returns:
        list[str]: 列名。

    Note:
        供测试核对「声明的列」与「实际算出的列」严格一致 —— 旧项目
        ``tests/test_indicators.py`` 就是干这个的。
    """
    p = normalize_params(params)
    cols: list[str] = []
    for key, outs in INDICATOR_OUTPUTS.items():
        for out in outs:
            if "{period}" in out:
                periods = p["sma_periods"] if key == "sma" else p["ema_periods"]
                cols.extend(out.format(period=period) for period in periods)
            else:
                cols.append(out)
    cols.append("sma_diff")
    return cols


__all__ = [
    "DEFAULT_PARAMS",
    "INDICATOR_OUTPUTS",
    "REQUIRED_COLUMNS",
    "all_output_columns",
    "calculate_indicators",
    "find_macd_cross",
    "normalize_params",
    "standardize_columns",
]
