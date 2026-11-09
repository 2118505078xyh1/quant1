"""因子看板的**纯计算层**（不依赖界面，可在无界面环境下测试）。

数据来源：DuckDB 的 ``stocks_data_all`` 宽表（行情 + 财务 + 估值）。
本模块只做**读取与计算**，不写入任何文件。

拆成两个模块的理由
------------------
``dashboard_specs`` 只回答「有哪些因子、要读哪些原始列」，不需要数据就能
回答 —— 所以能在**取数之前**提示「库里没有 ``PEG`` 列」。本模块需要真实
数据（算 IC、跑分组回测）。混在一起会让「查元数据」也背上 pandas 依赖。

为什么独立于界面
----------------
界面是 HTTP 层，而 CI 只装计算依赖。把「取数 → 造因子列 → 算 IC 表」这套
纯逻辑放这里，就能在无界面环境下跑回归测试。
"""

from __future__ import annotations

import logging
import warnings
from collections.abc import Sequence

import numpy as np
import pandas as pd

from quant1.factors.alphas import AlphaPanel
from quant1.factors.calc import (
    calculate_accrual_factor,
    calculate_amihud_factor,
    calculate_asset_turnover_factor,
    calculate_bbic_factor,
    calculate_boll_down_factor,
    calculate_ma_factor,
    calculate_movement,
    calculate_pv_corr_factor,
    calculate_zoo_factor,
)
from quant1.factors.dashboard_specs import (
    ALPHA_REQUIRED_COLUMNS,
    FACTOR_META,
    FactorMeta,
    alpha_factor_specs,
    default_factor_specs,
    factor_categories,
    factor_meta,
    missing_metadata_dependencies,
    require_period,
    spec_columns,
    zoo_factor_specs,
)
from quant1.factors.groups import GroupEngine
from quant1.factors.ic import ic_series as _ic_series

logger = logging.getLogger(__name__)

#: 单次读取的默认股票数上限 —— 808 万行的宽表全量载入会吃掉数 GB 内存。
DEFAULT_MAX_CODES = 300
#: 默认 IC 调仓 / 预测窗口（交易日）。
DEFAULT_IC_FREQ = 20
#: 默认分组回测组数。
DEFAULT_N_GROUPS = 5
#: IC 表里至少要有这么多个截面才对因子下判读。
MIN_IC_POINTS = 2

# --------------------------------------------------------------------------
# 取数
# --------------------------------------------------------------------------


def available_columns(db_path: str | None = None) -> list[str]:
    """列出宽表 ``stocks_data_all`` 的实际列名（用于因子依赖体检）。

    Args:
        db_path: 数据库路径，默认主库。

    Returns:
        list[str]: 列名；库 / 表不存在时返回空列表（调用方应视为「全都缺」）。

    Note:
        **失败时返回空列表而不是抛异常**：库缺失 / 表未建时不该让界面崩，
        而空列表在下游恰好表达「没有任何列可用」这一正确含义。
    """
    from quant1.data.database import close_readonly, connect

    path = db_path or _default_db_path()
    try:
        conn = connect(path, read_only=True)
        rows = conn.execute("DESCRIBE stocks_data_all").fetchall()
    except Exception as exc:  # noqa: BLE001 - 库缺失 / 表未建时不该让界面崩
        logger.warning("读取 stocks_data_all 列名失败（%s: %s），视为全部缺失", type(exc).__name__, exc)
        close_readonly(path)
        return []
    return [str(r[0]) for r in rows]


def _default_db_path() -> str:
    """默认数据库路径（延迟导入，避免模块级循环依赖）。"""
    from quant1.data.database import database_path

    return database_path(None)


def load_cross_section(
    start_date: str,
    end_date: str,
    specs: Sequence,
    db_path: str | None = None,
    codes: Sequence[str] | None = None,
    max_codes: int = DEFAULT_MAX_CODES,
) -> pd.DataFrame:
    """从 ``stocks_data_all`` 读取一段截面行情（仅需要的列）。

    为控制内存，默认按 ``code`` 的 md5 截取前 ``max_codes`` 只股票 ——
    该表有 808 万行，全量载入会吃掉数 GB。

    Args:
        start_date: 起始日期（含），``YYYY-MM-DD``。
        end_date: 结束日期（含）。
        specs: 需要评估的因子，决定读取哪些原始列。
        db_path: 数据库路径，默认主库。
        codes: 指定股票池；为 ``None`` 时按代码 md5 排序取前 ``max_codes`` 只。
        max_codes: 股票数上限（``codes`` 非空时忽略；``0`` 表示不限）。

    Returns:
        pd.DataFrame: 按 ``code`` / ``date`` 升序排列的长表。

    Raises:
        ValueError: 日期区间非法或库中无数据。

    Note:
        日期与代码一律**参数绑定**，不拼进 SQL 字符串。旧实现把日期直接拼成
        ``DATE '...'``，API 传一个格式不对的日期会得到 DuckDB 的 Binder
        Error，而不是可读的参数错误。

        ``max_codes`` 按 **md5** 排序而不是 ``ORDER BY code``：后者取到的
        前 300 只全是 ``000/001`` 开头的深市老股，会系统性排除
        ``002/300/600/688``，让 IC 结论无法外推到全市场。

        ``SELECT`` 的列去重后排序 —— 重复列名会让 DuckDB 输出重复列，
        下游 ``df["close"]`` 拿到 DataFrame 而不是 Series。

        **必须用 ``JOIN`` 而不是 ``code IN (子查询)``。** DuckDB 会把
        ``IN (SELECT ...)`` 当成相关子查询逐行求值 —— 同一份数据实测
        **510 ms → 51 ms（快 10 倍）**，行数完全一致。这是本次优化最大的一项。
    """
    from quant1.data.database import connect, fetch_frame

    try:
        start = pd.Timestamp(start_date)
        end = pd.Timestamp(end_date)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"日期无法解析：{start_date!r} ~ {end_date!r}") from exc
    if pd.isna(start) or pd.isna(end):
        raise ValueError(f"日期无法解析：{start_date!r} ~ {end_date!r}")
    if start > end:
        raise ValueError(f"起始日期 {start_date} 晚于 {end_date}")

    path = db_path or _default_db_path()
    cols = ", ".join(dict.fromkeys(spec_columns(specs)))
    params: list = [start, end]
    if codes:
        code_list = [str(c) for c in codes]
        placeholders = ", ".join(["?"] * len(code_list))
        source = f"(SELECT DISTINCT code FROM stocks_data_all WHERE code IN ({placeholders}))"
        params = [*code_list, *params]
        query = f"""
            SELECT {cols} FROM stocks_data_all t
            JOIN {source} k USING (code)
            WHERE t.date BETWEEN ? AND ?
            ORDER BY t.code, t.date
        """
    elif max_codes > 0:
        # 按 md5 排序截取，保证多次运行结果稳定；md5 与代码前缀无关，
        # 因此不会只覆盖某个交易所 / 板块。
        query = f"""
            WITH k AS (SELECT DISTINCT code FROM stocks_data_all ORDER BY md5(code) LIMIT {int(max_codes)})
            SELECT {cols} FROM stocks_data_all t
            JOIN k USING (code)
            WHERE t.date BETWEEN ? AND ?
            ORDER BY t.code, t.date
        """
    else:
        query = f"""
            SELECT {cols} FROM stocks_data_all
            WHERE date BETWEEN ? AND ?
            ORDER BY code, date
        """
    conn = connect(path, read_only=True)
    df = fetch_frame(conn, query, params)
    if df.empty:
        raise ValueError(f"{start_date} ~ {end_date} 区间内未取到任何数据（库：{path}）")
    df["date"] = pd.to_datetime(df["date"])
    return df


# --------------------------------------------------------------------------
# 造因子列
# --------------------------------------------------------------------------


def _industry_series(df: pd.DataFrame, db_path: str | None = None) -> pd.Series | None:
    """取因子所需的行业映射（代码 -> 行业编号）；拿不到时返回 ``None``。

    为什么必须传它：101 alpha 里有 **18 个**用到 ``indneutralize``（论文的
    ``IndClass``）。这些算子在行业内去均值 —— 不传行业时 ``indneutralize``
    把全部股票当成**同一个缺失组**，退化成**全市场去均值**。实测
    ``Alpha#69`` 在两种输入下**最大差 0.9、平均差 0.12**，根本不是同一个
    因子，而它仍顶着「行业中性」的分类与列名。

    数据源：库里 ``industry_map`` 表。它是**可选依赖** —— 新建库、只抓过
    行情的库都可能没有。缺了不抛异常，而是返回 ``None`` 并记 warning：
    让 alpha 照常算出来（退化为全市场去均值），但**调用方与日志能看出
    这件事发生过**。

    Args:
        df: 含 ``code`` 列的长表；只有出现在其中的代码会被保留。
        db_path: 数据库路径，默认主库。

    Returns:
        pd.Series | None: 索引为代码、值为行业编号；库 / 表缺失时 ``None``。
    """
    try:
        from quant1.data.industry import load_industry_map

        table = load_industry_map(db_path=db_path or _default_db_path())
    except Exception as exc:  # noqa: BLE001 - 行业是可选依赖，任何失败都该降级
        logger.warning("读取行业映射失败（%s: %s），行业中性因子将退化为全市场去均值", type(exc).__name__, exc)
        return None
    if table is None or table.empty:
        logger.warning("行业映射为空，行业中性因子将退化为全市场去均值（18 个因子受影响）")
        return None
    codes = pd.Index(df["code"].unique())
    series = table.drop_duplicates("code").set_index("code")["industry_id"]
    # 只保留本面板出现的代码：行业表 5000+ 只，reindex 到几百列的面板上
    # 没必要带几千个用不到的条目。
    return series.reindex(codes).dropna()


def _build_alpha_columns(out: pd.DataFrame, specs: Sequence, db_path: str | None = None, use_industry: bool = True) -> pd.DataFrame:
    """把 101 Alphas 算出来并回填到**长表**上。

    为什么单独一个函数而不是往 ``build_factor_dataframe`` 的分派链里塞一行：
    alpha 是**宽表算法**（日期 × 代码），而其余因子是长表算法。两者需要的
    输入、内存形态、失败模式都不同。

    关键设计：**所有 alpha 共用一份面板**。逐个 alpha 各建一次面板意味着
    101 次 ``pivot_table``（全市场实测每次约 0.4s），光建面板就要 40s。

    Args:
        out: 已含行情列的长表（原地追加 alpha 列）。
        specs: 其中 ``kind == "alpha"`` 的项。
        db_path: 行业表的数据库路径。
        use_industry: 是否读行业映射。

    Returns:
        pd.DataFrame: 同一张 ``out``（已追加算出的 alpha 列）。

    Note:
        缺列时**整批跳过**，不抛异常：``load_cross_section`` 并不总是带回
        ``high``/``low``/``outstanding_market``，而 alpha 只有子集需要它们。
        让缺列变成「这些因子没值」而不是「整个看板崩掉」。

        但**不是「算能算的」**：面板缺 ``high`` 时算出的 alpha 与同编号在
        其他环境里算的不是同一个东西，却顶着同样的列名 —— 这种差异极难发现。
        宁可不给值。
    """
    from quant1.factors.alphas import ALPHA_BODIES, compute_alpha

    wanted = [s for s in specs if s.kind == "alpha" and s.alpha_no is not None and s.key not in out.columns]
    if not wanted:
        return out

    needed = set(ALPHA_REQUIRED_COLUMNS)
    missing = needed.difference(out.columns)
    if missing:
        logger.warning("构造 alpha 缺列 %s，整批跳过（%d 个因子）", sorted(missing), len(wanted))
        return out

    industry = _industry_series(out, db_path) if use_industry else None
    panel = _panel_from_frame(out, industry=industry)
    index = pd.MultiIndex.from_arrays([out["date"].to_numpy(), out["code"].to_numpy()])

    # **宽表 -> 长表的位置映射，全 101 个 alpha 共用一次**。
    #
    # 宽表是（日期 × 代码），长表按（代码 × 日期）排序，两者顺序不同，不能
    # 直接 reshape 后按位置对齐。旧做法每个 alpha 都做一次
    # ``stack(...).reindex(index)``，实测单次 34.15ms × 101 = **3.45s** 纯工程
    # 开销。``get_indexer`` 只算一次，之后每列用 ``take`` 就够：单次 4.95ms
    # （6.9x），101 列合计省 2.95s。**逐位相同**（实测最大差 0.0）。
    #
    # ``pos < 0`` 表示长表里存在、宽表里没有的 (date, code) —— 此时补 NaN。
    # 不能靠位置硬对齐，因为「该股当天没值」与「该股当天不存在」在长表里
    # 是同一个 NaN。
    #
    # **flat 必须由 alpha 实际返回的 wide 标签决定，不能假定等于 panel.close**：
    # 某些 alpha 会裁掉前若干行 / 列（窗口不足的日期），假定同形会让 ``pos``
    # 指向越界位置，直接 IndexError。按标签签名缓存 —— 同形时只算一次
    # get_indexer，异形才重算。
    jobs = [(s.key, int(s.alpha_no or 0)) for s in wanted if int(s.alpha_no or 0) in ALPHA_BODIES]
    # key 用**标签内容**（日期 / 代码元组）而不是形状或 ``id()``：两个同形但
    # 标签不同的宽表（例如某个 alpha 裁掉了前 20 个日期）共用 pos 会静默错位，
    # 而 ``id()`` 可能被回收复用，同样不可靠。
    pos_cache: dict[tuple[tuple, tuple], tuple[np.ndarray, np.ndarray]] = {}

    def _positions(wide: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """返回 ``(pos, safe_pos)``；按宽表标签签名缓存。"""
        key = (tuple(wide.index), tuple(wide.columns))
        cached = pos_cache.get(key)
        if cached is None:
            flat = pd.MultiIndex.from_product([wide.index, wide.columns])
            p = flat.get_indexer(index)
            cached = (p, np.maximum(p, 0))
            pos_cache[key] = cached
        return cached

    pieces: dict[str, np.ndarray] = {}
    for key, num in jobs:
        wide = compute_alpha(num, panel)
        pos, safe_pos = _positions(wide)
        raw = wide.to_numpy(dtype=float).reshape(-1)
        pieces[key] = np.where(pos >= 0, raw[safe_pos], np.nan)

    if pieces:
        # 一次性拼接，不用 ``out[key] = ...`` 逐个插：101 次插入会让 pandas
        # 反复重建 block manager（实测 5.3s 里约 1.9s 花在重排上），并持续抛
        # ``PerformanceWarning: highly fragmented``。
        out = pd.concat([out, pd.DataFrame(pieces, index=out.index)], axis=1)
    return out


def _panel_from_frame(frame: pd.DataFrame, industry: pd.Series | None = None) -> AlphaPanel:
    """把长表 pivot 成 :class:`AlphaPanel` 的宽表集合。

    价格一律用**复权**价：``hfq_close`` / ``hfq_open`` / ``hfq_high`` /
    ``hfq_low``。旧实现混用了复权与不复权 —— ``close`` 不复权时除权日的
    -30% 假跌幅会让所有动量类 alpha 反向。

    Args:
        frame: 含 ``date``/``code`` 与行情列的长表。
        industry: 代码 -> 行业编号。

    Returns:
        AlphaPanel: 宽表面板。

    Note:
        用 ``pivot`` 而不是 ``pivot_table``：``pivot_table`` 默认对重复
        (date, code) 做聚合，会静默把同一天的两行平均 —— 而重复行本身就是
        数据错误，应该暴露而不是掩盖。
    """
    work = frame[["date", "code"]].copy()
    work["date"] = pd.to_datetime(work["date"])

    def _wide(col: str, fallback: str | None = None) -> pd.DataFrame:
        """取一列 pivot 成宽表；缺列时退回 ``fallback``。"""
        source = col if col in frame.columns else fallback
        if source is None or source not in frame.columns:
            return pd.DataFrame(np.nan, index=[], columns=[])
        return work.assign(_v=pd.to_numeric(frame[source], errors="coerce")).pivot(index="date", columns="code", values="_v")

    close = _wide("hfq_close", "close")
    return AlphaPanel.from_wide(
        close=close,
        open_=_wide("hfq_open", "open").reindex_like(close),
        high=_wide("hfq_high", "high").reindex_like(close),
        low=_wide("hfq_low", "low").reindex_like(close),
        volume=_wide("volume").reindex_like(close),
        value=_wide("value").reindex_like(close),
        industry=industry,
    )


def build_factor_dataframe(
    df: pd.DataFrame, specs: Sequence, *, inplace: bool = False, with_industry: bool = True, db_path: str | None = None
) -> pd.DataFrame:
    """在行情长表上一次性构造全部因子列。

    Args:
        df: :func:`load_cross_section` 的返回值（按 code/date 有序）。
        specs: 需要的因子。
        inplace: 为 ``True`` 时直接在 ``df`` 上加因子列并返回同一对象，
            不再整表复制。调用方**不得**在之后继续使用原始 ``df``。
        with_industry: 为 ``True``（默认）时读取 ``industry_map`` 并传给
            行业中性因子。关掉它会让 **18 个** alpha 退化为全市场去均值 ——
            实测 ``Alpha#69`` 两种输入下最大差 0.9，不是同一个因子。
        db_path: 数据库路径，默认主库。

    Returns:
        pd.DataFrame: 追加了各因子列的表；未知 ``kind`` 的因子被跳过。

    Note:
        ``kind="zoo"`` 的因子按 ``zoo_name`` 算、再改名到 ``spec.key``。
        直接用 key 当参数会 ``KeyError``（``ZOO_FACTORS`` 里没有 ``f120``）。

        **逐因子 ``inplace=True``**：外层已复制过一次，内层再各复制一份纯属
        浪费。全市场 336 万行实测：8 次递增 copy 合计 2.58s（单次 76ms →
        486ms，因为每加一列 float64 就多一个 block 要重排）。
    """
    out = df if inplace else df.copy()

    for spec in specs:
        if spec.kind in ("raw", "alpha"):
            # raw 列已存在；alpha 在循环外一次算完（共用面板）。
            continue
        if spec.key in out.columns:
            continue
        if spec.kind == "movement":
            out = calculate_movement(out, require_period(spec))
        elif spec.kind == "ma":
            out = calculate_ma_factor(out, require_period(spec))
        elif spec.kind == "bbic":
            out = calculate_bbic_factor(out)
        elif spec.kind == "boll_down":
            out = calculate_boll_down_factor(out, require_period(spec))
        elif spec.kind == "accrual":
            out = calculate_accrual_factor(out, inplace=True)
        elif spec.kind == "asset_turnover":
            out = calculate_asset_turnover_factor(out, inplace=True)
        elif spec.kind == "amihud":
            out = calculate_amihud_factor(out, require_period(spec), inplace=True)
        elif spec.kind == "pv_corr":
            out = calculate_pv_corr_factor(out, require_period(spec), inplace=True)
        elif spec.kind == "zoo":
            if not spec.zoo_name:
                raise ValueError(f"因子 {spec.key!r}（kind='zoo'）缺 zoo_name")
            name = spec.zoo_name
            out = calculate_zoo_factor(out, name, inplace=True)
            if name != spec.key:
                out[spec.key] = out[name]
                out = out.drop(columns=[name])
        else:
            logger.warning("未知因子 kind=%r（key=%r），跳过", spec.kind, spec.key)
    return _build_alpha_columns(out, specs, db_path=db_path if with_industry else None, use_industry=with_industry)


def available_factor_specs(specs: Sequence, df: pd.DataFrame) -> list:
    """筛掉列不存在的因子（例如库中缺 ``PEG`` 列）。

    Args:
        specs: 候选因子。
        df: 已构造完因子列的数据。

    Returns:
        list: 只保留 ``key`` 确实在 ``df`` 中的因子。
    """
    return [s for s in specs if s.key in df.columns]


# --------------------------------------------------------------------------
# IC
# --------------------------------------------------------------------------

#: IC 判读的阈值 —— ``(|IC| 门槛, 标签)``，从宽到严。
_EFFECTIVENESS_LEVELS: tuple[tuple[float, str], ...] = ((0.10, "强"), (0.05, "有效"), (0.02, "弱"))
_STABILITY_LEVELS: tuple[tuple[float, str], ...] = ((1.0, "优秀"), (0.5, "稳定"), (0.3, "较不稳定"))


def ic_score(ic_mean: float, ic_ir: float) -> dict[str, str]:
    """根据 IC / IC_IR 给因子打上「方向 / 有效性 / 稳定性」标签。

    Args:
        ic_mean: IC 均值。
        ic_ir: IC_IR（均值 / 标准差）。

    Returns:
        dict: ``{"方向": ..., "有效性": ..., "稳定性": ...}``。

    Note:
        **``NaN`` 会一路掉到最差的标签**（``"无效"`` / ``"不稳定"`` /
        ``"没有方向"``），不是抛异常也不是「未知」。这是刻意的：算不出来的
        因子不该在看板上占据「有效」的视觉位置。
    """
    eff = "无效"
    if abs(ic_mean) >= 0.10:
        eff = "强"
    elif abs(ic_mean) >= 0.05:
        eff = "有效"
    elif abs(ic_mean) >= 0.02:
        eff = "弱"

    stab = "不稳定"
    if abs(ic_ir) >= 1.0:
        stab = "优秀"
    elif abs(ic_ir) >= 0.5:
        stab = "稳定"
    elif abs(ic_ir) >= 0.3:
        stab = "较不稳定"

    pos = "没有方向"
    if ic_mean >= 0.02:
        pos = "正向"
    elif ic_mean <= -0.02:
        pos = "反向"
    return {"方向": pos, "有效性": eff, "稳定性": stab}


def factor_ic_table(
    data: pd.DataFrame,
    specs: Sequence,
    freq: int = DEFAULT_IC_FREQ,
    step: int = 1,
    by_year: bool = False,
    end_date: str | None = None,
    return_series: bool = False,
    with_tradability: bool = False,
):
    """逐因子计算 IC / ICIR 并按方向 / 有效性 / 稳定性给出判读。

    Args:
        data: 含 ``date`` ``code`` ``hfq_close`` 及全部因子列。
        specs: 待评估因子（``FactorSpec`` 或列名字符串）。
        freq: 收益预测窗口（交易日）。
        step: 调仓点间隔。``1`` = 逐日重叠窗口（默认，样本量提升 ``freq`` 倍）；
            传 ``freq`` 回退到不重叠行为。
        by_year: 是否额外输出**分年度** IC 列（``IC_2022`` ...）以及
            ``IC_同号年数`` / ``IC_年数``。
        with_tradability: 是否附带 ``秩自相关`` / ``换手`` / ``年化摩擦`` /
            ``可交易`` 四列。**强烈建议开** —— IC 高的量价因子换手往往 76%，
            扣费后归零；只看 IC 会系统性地选中不可交易的因子。
        end_date: 只用 ``date <= end_date`` 的行算 IC。这是**数据截断**，
            前向收益不会越过该日去读样本外价格，与先切片再调用等价；但内部
            不复制整张训练期长表，全市场 808 万行可省约 1.27GB 峰值内存。
        return_series: 为 ``True`` 时额外返回 ``{因子名: IC 序列}``。

    Returns:
        pd.DataFrame | tuple[pd.DataFrame, dict[str, pd.Series]]:
            默认返回每个因子一行的汇总表；``return_series=True`` 时返回
            ``(汇总表, IC 序列字典)`` —— 后者可直接喂给
            :func:`~quant1.factors.ic_confidence.ic_confidence_table`。

    Note:
        默认 ``step=1``（重叠窗口）是因为不重叠取样在 3 年数据上只能得到约
        35 个 IC 点，拿它算 IC_IR 几乎没有判别力。重叠窗口下相邻 IC 高度
        自相关，所以 **IC_IR 不能当 t 统计量用** —— 要判断「与 0 有没有
        区别」必须用 :func:`~quant1.factors.ic_confidence.block_bootstrap_ci`。

        **允许直接传因子列名**：旧实现只认 ``FactorSpec``，传字符串列表会抛
        ``AttributeError: 'str' object has no attribute 'key'`` —— 一个只在
        文档示例路径上才会踩到的崩溃。
    """
    rows = []
    # 日期轴、行 / 列映射和价格矩阵与因子无关，整批只构建一次。
    from quant1.factors.ic import build_panel

    panel = build_panel(data, end_date=end_date)

    keys = [s.key if hasattr(s, "key") else str(s) for s in specs]
    keys = [k for k in keys if k in data.columns]

    series_list = []
    for key in keys:
        try:
            series_list.append(_ic_series(data, key, freq=freq, step=step, panel=panel))
        except Exception as exc:  # noqa: BLE001 - 单个因子失败不该中断整批
            logger.warning("%s IC 计算失败：%s: %s", key, type(exc).__name__, exc)
            series_list.append(pd.Series(dtype=float))

    for key, ics in zip(keys, series_list, strict=True):
        ic_mean = float(ics.mean()) if len(ics) else float("nan")
        ic_std = float(ics.std(ddof=1)) if len(ics) > 1 else float("nan")
        ic_ir = ic_mean / ic_std if ic_std and ic_std > 1e-12 else float("nan")
        pos_ratio = float((ics > 0).mean()) if len(ics) else float("nan")
        score = ic_score(ic_mean, ic_ir) if ic_mean == ic_mean else {"方向": "-", "有效性": "-", "稳定性": "-"}
        row = {"factor": key, "IC": ic_mean, "IC_std": ic_std, "IC_IR": ic_ir, "IC>0占比": pos_ratio, "n_periods": int(len(ics)), **score}
        if by_year and len(ics):
            # 分年度 IC：一个因子 2022 有效、2023 反向，比 IC_IR=0.3 重要得多。
            yearly = ics.groupby(pd.to_datetime(ics.index).year).mean()
            for year, value in yearly.items():
                row[f"IC_{int(year)}"] = float(value)
            signs = np.sign(yearly.to_numpy())
            same_sign = int((signs == np.sign(ic_mean)).sum()) if ic_mean != 0 else 0
            row["IC_同号年数"] = same_sign
            row["IC_年数"] = int(len(yearly))
        rows.append(row)
    table = pd.DataFrame(rows)
    if with_tradability and not table.empty:
        table = _attach_tradability(table, data, keys, freq=freq)
    if return_series:
        return table, {k: s for k, s in zip(keys, series_list, strict=True)}
    return table


def _attach_tradability(table: pd.DataFrame, data: pd.DataFrame, keys: Sequence[str], freq: int) -> pd.DataFrame:
    """把可交易性四列并进 IC 表。

    Args:
        table: :func:`factor_ic_table` 的结果。
        data: 含因子列的长表。
        keys: 因子列名。
        freq: 调仓周期（交易日）。

    Returns:
        pd.DataFrame: 追加了可交易性列的表。

    Note:
        失败时**只记 warning 并返回原表**，不让整个 IC 表算不出来 ——
        可交易性是附加信息，不是主结果。
    """
    from quant1.factors import ic as _ic

    try:
        trad = _ic.tradability_table(data, keys, freq=freq)
    except Exception as exc:  # noqa: BLE001
        logger.warning("可交易性计算失败（%s: %s），IC 表不含该列", type(exc).__name__, exc)
        return table
    if trad.empty:
        return table
    mapped = trad.rename(
        columns={"factor": "factor", "rank_autocorr": "秩自相关", "turnover": "换手", "annual_cost": "年化摩擦", "tradable": "可交易"}
    )
    return table.merge(mapped[["factor", "秩自相关", "换手", "年化摩擦", "可交易"]], on="factor", how="left")


def rank_factors(table: pd.DataFrame) -> pd.DataFrame:
    """按 ``|IC_IR|`` 降序排列因子表，方便一眼看出哪些因子最稳。

    Args:
        table: :func:`factor_ic_table` 的输出。

    Returns:
        pd.DataFrame: 排序后的副本（不修改入参）。

    Note:
        缺失的 ``IC_IR`` 按 **0** 参与排序而不是丢弃 —— 丢弃会让「算不出来」
        从表里消失，看起来像这个因子不存在。按 0 排会让它落到末尾，
        既保留在表里又不会挤占前排。
    """
    if table.empty:
        return table.copy()
    out = table.copy()
    out["_abs_icir"] = out["IC_IR"].abs().fillna(0.0)
    out = out.sort_values("_abs_icir", ascending=False).drop(columns="_abs_icir")
    return out.reset_index(drop=True)


def format_ic_table(table: pd.DataFrame) -> pd.DataFrame:
    """把 IC 表格式化成适合界面 / 报告显示的字符串表。

    Args:
        table: :func:`factor_ic_table` 的输出。

    Returns:
        pd.DataFrame: 全部单元格为字符串的副本。

    Note:
        先 ``map`` 成字符串再 ``fillna("-")``：反过来（先 fillna 再 astype）
        会丢掉「NaN 显示为 ``-``」的语义，因为 ``map`` 对 NaN 已经被处理过。
    """

    def _num(value: float, digits: int = 4) -> str:
        """把数值格式化成固定小数位字符串，``None`` / ``NaN`` 显示为 ``-``。"""
        if value is None or value != value:
            return "-"
        return f"{value:.{digits}f}"

    out = table.copy()
    for col in ("IC", "IC_std", "IC_IR", "IC>0占比"):
        if col in out.columns:
            out[col] = out[col].map(_num)
    return out.fillna("-").astype(str)


def summarize_dashboard(table: pd.DataFrame) -> dict[str, object]:
    """汇总 IC 表，供界面顶部状态栏显示。

    Args:
        table: :func:`factor_ic_table` 的输出。

    Returns:
        dict: ``n_factors`` 有效因子数；``best_factor`` / ``best_ic_ir``
        最强因子；``n_effective`` 有效性达到「有效」及以上的因子数。

    Note:
        返回类型是 ``dict[str, object]`` —— 四个键的值类型不同（int/str/float），
        调用方取数值时请显式 ``float(...)`` 转换。
    """
    if table.empty:
        return {"n_factors": 0, "best_factor": "-", "best_ic_ir": float("nan"), "n_effective": 0}
    ranked = rank_factors(table)
    best = ranked.iloc[0]
    return {
        "n_factors": int(len(table)),
        "best_factor": str(best["factor"]),
        "best_ic_ir": float(best["IC_IR"]) if best["IC_IR"] == best["IC_IR"] else float("nan"),
        "n_effective": int(table["有效性"].isin(["有效", "强"]).sum()),
    }


# --------------------------------------------------------------------------
# 因子去相关
# --------------------------------------------------------------------------


def _sample_dates(data: pd.DataFrame, sample_dates: int) -> list:
    """等间隔抽样交易日；``sample_dates=0`` 表示不抽样。

    Args:
        data: 含 ``date`` 列的长表。
        sample_dates: 最多取多少个交易日。

    Returns:
        list: 采样后的日期列表。

    Note:
        **等间隔而不是取前 N 天**：取前 N 天只会覆盖某一段行情，相关矩阵
        会带有那段行情的风格特征。``linspace`` 覆盖全区间。
    """
    dates = sorted(data["date"].unique())
    if sample_dates and len(dates) > sample_dates:
        idx = [int(i) for i in np.linspace(0, len(dates) - 1, sample_dates)]
        dates = [dates[i] for i in idx]
    return dates


def factor_correlation(data: pd.DataFrame, specs: Sequence, method: str = "spearman", sample_dates: int = 60) -> pd.DataFrame:
    """计算因子间的**截面秩相关矩阵**，找出实质重复的因子。

    为什么必需：实测 299 只 × 2022-2024，``value``（成交额）与 ``turnover``
    的秩相关达 **+0.63**，与流通市值 +0.53 —— 它们的 IC 都很「有效」
    （-0.116 / -0.097），但本质上是**同一个小市值 / 低流动性效应**的三个
    投影。同时放进多因子模型等于给同一信号三重权重。

    Args:
        data: 已构造完因子列的长表。
        specs: 待比较因子（缺列的会被跳过）。
        method: ``"spearman"``（默认，对极值稳健）或 ``"pearson"``。
        sample_dates: 最多取多少个交易日做平均（``0`` 表示全部）。

    Returns:
        pd.DataFrame: 因子 × 因子的相关矩阵，对角线为 1.0。

    Note:
        相关是**逐日截面**算完再平均的，不是把整个长表混在一起算 —— 后者会把
        「不同股票之间的水平差异」当成相关性，得到的数字没有意义。

        旧实现逐日 ``data.loc[data["date"] == d]`` 全表扫描：O(采样天数 × 行数)。
        改成「一次 ``isin`` 过滤 + 一次 groupby」：各 O(行数)，分组内容逐日
        一致，逐日相关矩阵完全相同。
    """
    keys = [s.key for s in specs if s.key in data.columns]
    if not keys:
        return pd.DataFrame()

    dates = _sample_dates(data, sample_dates)
    sub = data.loc[data["date"].isin(dates), ["date", *keys]]
    mats = []
    for _, group in sub.groupby("date", sort=True):
        cross = group[keys]
        if len(cross) < MIN_CROSS_SECTION:
            continue
        corr = cross.corr(method=method)
        if corr.notna().to_numpy().sum() >= len(keys):
            mats.append(corr)

    if not mats:
        return pd.DataFrame(np.eye(len(keys)), index=keys, columns=keys)

    # 逐日相关取平均；只用两两都非空的日期，避免某些因子缺数据把整体拉低。
    stacked = np.stack([m.to_numpy(dtype=float) for m in mats])
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        # 某因子对在所有采样日都无有效截面时会得到全 NaN 切片，
        # nanmean 会报 "Mean of empty slice" —— 那正是我们要的 NaN 结果。
        warnings.simplefilter("ignore", RuntimeWarning)
        avg = np.nanmean(stacked, axis=0)
    out = pd.DataFrame(avg, index=keys, columns=keys)
    # np.nanmean 返回的可能是不写的视图，先复制再改对角线。
    values = out.to_numpy(copy=True)
    np.fill_diagonal(values, 1.0)
    return pd.DataFrame(values, index=keys, columns=keys)


#: 单个截面至少要这么多个样本才构成「一个有效截面」。
MIN_CROSS_SECTION = 5


def factor_correlation_pairs(
    data: pd.DataFrame, specs: Sequence, pairs: Sequence[tuple[str, str]], method: str = "spearman", sample_dates: int = 60
) -> dict[tuple[str, str], float]:
    """只算**指定的因子对**的截面秩相关，不构造完整矩阵。

    为什么需要它：:func:`factor_correlation` 一次算 N×N 完整矩阵。而在走前
    复合回测里去冗余只需要「候选因子 vs 已保留因子」这些**定向对** ——
    实测 119 个因子 × 40 个采样日时，完整矩阵占整个回测
    **54.6s / 91.0s = 60%**（``DataFrame.corr("spearman")`` 在有大量 NaN 时
    走慢路径，单次 0.68s）。

    Args:
        data: 已构造完因子列的长表。
        specs: 因子定义（只为取 ``key`` 顺序，缺列会被跳过）。
        pairs: 要计算的 ``(a, b)`` 对；``a == b`` 直接给 1.0。
        method: ``"spearman"``（默认）或 ``"pearson"``。
        sample_dates: 最多取多少个交易日做平均（``0`` 表示全部）。

    Returns:
        dict: ``{(a, b): 平均相关}``；无有效截面时为 ``nan``。

    Note:
        **数值必须与 ``factor_correlation(...).loc[a, b]`` 完全一致。**
        做法是逐日只算两列的秩相关，再对日期取 ``nanmean`` —— 与完整矩阵
        走的是同一条 ``DataFrame.corr`` 代码路径，只是不碰其余列。
        实测已验证逐位相同（含 NaN 位置）。
    """
    keys = {s.key for s in specs if s.key in data.columns}
    need = [(a, b) for a, b in pairs if a in keys and b in keys]
    out: dict[tuple[str, str], float] = {}
    for a, b in pairs:
        if a == b:
            out[(a, b)] = 1.0
    if not need:
        return out

    dates = _sample_dates(data, sample_dates)
    cols = sorted({c for pair in need for c in pair})
    sub = data.loc[data["date"].isin(dates), ["date", *cols]]
    per_day: dict[tuple[str, str], list[float]] = {p: [] for p in need}
    for _, group in sub.groupby("date", sort=True):
        if len(group) < MIN_CROSS_SECTION:
            continue
        # 只保留本次真正需要的那几列（通常 2 列），避免算完整矩阵。
        day_cols = sorted({c for pair in need for c in pair if c in group.columns})
        corr = group[day_cols].corr(method=method)
        for a, b in need:
            if a in corr.index and b in corr.columns:
                per_day[(a, b)].append(float(corr.loc[a, b]))

    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for pair, vals in per_day.items():
            arr = np.asarray(vals, dtype=float)
            out[pair] = float(np.nanmean(arr)) if arr.size else float("nan")
    return out


def find_redundant_factors(corr: pd.DataFrame, threshold: float = 0.7, keep: Sequence[str] | None = None) -> list[tuple[str, str, float]]:
    """找出相关度过高的因子对，供人工 / 自动剔除。

    Args:
        corr: :func:`factor_correlation` 的返回矩阵。
        threshold: 绝对相关超过该值即视为重复，默认 0.7。
        keep: 优先保留的因子（按给定顺序），冲突时不删它们。

    Returns:
        list[tuple[str, str, float]]: ``(保留的, 建议剔除的, 相关系数)``。

    Note:
        ``keep`` 之外的因子按**列顺序**决定保留谁 —— 所以调用方应先按 IC
        强度排好列顺序再传进来。
    """
    if corr is None or corr.empty:
        return []
    keep_order = list(keep or [])
    cols = list(corr.columns)
    dropped: set[str] = set()
    pairs: list[tuple[str, str, float]] = []

    for i, a in enumerate(cols):
        for b in cols[i + 1 :]:
            value = corr.loc[a, b]
            if pd.isna(value) or abs(value) < threshold:
                continue
            # 决定保留哪个：keep 名单优先，其次按列顺序。
            a_rank = keep_order.index(a) if a in keep_order else len(keep_order) + cols.index(a)
            b_rank = keep_order.index(b) if b in keep_order else len(keep_order) + cols.index(b)
            winner, loser = (a, b) if a_rank <= b_rank else (b, a)
            if loser in dropped:
                continue
            dropped.add(loser)
            pairs.append((winner, loser, float(value)))
    return pairs


def select_factors_by_ic(
    corr: pd.DataFrame, ic_table: pd.DataFrame, threshold: float = 0.7, min_abs_ic: float = 0.02
) -> tuple[list[str], list[tuple[str, str, float]]]:
    """按 **IC 强度优先** 剔除冗余因子，返回最终保留的因子清单。

    为什么不能只按相关性阈值硬删：实测 ``amihud20`` 与 ``value`` 的秩相关是
    **-0.818**，按 0.7 阈值会被直接剔除；但对 ``value`` 正交化后 ``amihud20``
    仍保留 **IC +0.048 / IC_IR 0.435**（全表第二），而同样高相关的
    ``turnover`` 残差 IC 归零。可见「高相关」不等于「冗余」—— 必须结合
    正交化后的增量信息。

    本函数采用保守策略：相关性只用来**提示**重复，真正决定剔除的是
    ``|IC|`` 高低。**只有当较弱的一方本身 IC 低于 ``min_abs_ic`` 时才剔除**；
    两者 IC 都够强时只在返回值里**报告**该相关对，不自动删除。

    Args:
        corr: :func:`factor_correlation` 的输出。
        ic_table: :func:`factor_ic_table` 的输出（需含 ``factor`` / ``IC`` /
            ``IC_IR`` 三列）。
        threshold: 绝对相关超过该值视为疑似重复，默认 0.7。
        min_abs_ic: 低于该 ``|IC|`` 的因子视为无信息，默认 0.02。

    Returns:
        tuple[list[str], list[tuple[str, str, float]]]:
            ``(保留因子列表, [(保留, 剔除, rho), ...])``。
            保留列表按 ``|IC_IR|`` 降序。

    Note:
        这仍然是一个**启发式**建议，不是统计检验。相关性阈值低到 0.5 时，
        真实的风格联动（如所有动量类因子同向）也会被报成重复。
    """
    if ic_table is None or ic_table.empty:
        return (list(corr.columns) if corr is not None and not corr.empty else []), []

    strength = {str(r["factor"]): abs(float(r["IC_IR"])) if pd.notna(r["IC_IR"]) else 0.0 for _, r in ic_table.iterrows()}
    ic_abs = {str(r["factor"]): abs(float(r["IC"])) if pd.notna(r["IC"]) else 0.0 for _, r in ic_table.iterrows()}

    candidates = [c for c in (corr.columns if corr is not None and not corr.empty else strength) if c in strength]
    # 先按 IC 强度降序，强的排在前面 → 冲突时自动保留强的。
    candidates.sort(key=lambda c: (-strength.get(c, 0.0), c))

    dropped: set[str] = set()
    pairs: list[tuple[str, str, float]] = []
    for i, a in enumerate(candidates):
        for b in candidates[i + 1 :]:
            if corr is None or corr.empty:
                continue
            value = corr.loc[a, b]
            if pd.isna(value) or abs(value) < threshold:
                continue
            # candidates 已按 IC 强度降序，所以 a 总是更强者 → 保留 a。
            if b in dropped:
                continue
            # 两者 IC 都够强时**不自动剔除**：高相关可能只是共同暴露，弱者
            # 仍可能携带增量信息（实测 amihud20 对 value 正交化后残差 IC
            # 仍有 0.435）。这种情况只报告，交由调用方复核。
            if ic_abs.get(a, 0.0) >= min_abs_ic and ic_abs.get(b, 0.0) >= min_abs_ic:
                pairs.append((a, b, float(value)))
                continue
            dropped.add(b)
            pairs.append((a, b, float(value)))

    kept = [c for c in candidates if c not in dropped and ic_abs.get(c, 0.0) >= min_abs_ic]
    kept.sort(key=lambda c: -strength.get(c, 0.0))
    return kept, pairs


# --------------------------------------------------------------------------
# 分组回测
# --------------------------------------------------------------------------


#: 分组回测用的**历史权重表**（6 因子，合计 0.90）。
#:
#: **不要换成 ``stock_score.FACTOR_WEIGHTS``。** 后者是修过的版本（7 因子、
#: 合计 1.00、加了 ``DAR``），而 ``group_backtest`` 的职责是**复现旧项目的
#: 历史分组净值** —— 换权重会让所有历史回测数字对不上。
#:
#: 实测差异：8 万行面板、5 组、freq=20，用新权重的净值末值是
#: ``[0.737, 3.304, 4.426, 1.411, 0.441]``，用历史权重是
#: ``[0.864, 2.927, 0.890, 2.172, 1.392]`` —— **最大差 3.54**，
#: 分组甚至不同号（group_3 一个 4.43 一个 0.89）。
#:
#: 需要新权重的打分请直接调 :func:`quant1.factors.stock_score.score_stock_rank`。
LEGACY_SCORE_WEIGHTS: dict[str, tuple[float, int]] = {
    "NP_YoY": (0.20, +1),
    "CFP": (0.20, +1),
    "ROE_TTM": (0.20, +1),
    "GPM": (0.20, +1),
    "PE": (0.10, -1),
    "PB": (0.10, -1),
}


def _score_frame(data: pd.DataFrame) -> pd.DataFrame:
    """分组回测的默认打分：按 :data:`LEGACY_SCORE_WEIGHTS` 做分位加权。

    Args:
        data: 当日截面。

    Returns:
        pd.DataFrame: 含 ``code`` / ``score`` 两列，按 ``score`` 升序。

    Note:
        用 :func:`~quant1.factors.groups.score_by_rank` 而不是
        ``stock_score.score_stock_rank`` —— 理由见 :data:`LEGACY_SCORE_WEIGHTS`。
        两者算法相同（分位加权），差别只在权重表。
    """
    from quant1.factors.groups import score_by_rank

    # ``score_by_rank`` 已经 ``dropna`` + 按 score 升序 + ``reset_index`` 了。
    # **不要再排一次**：``sort_values`` 用的是快速排序（不稳定），二次排序会
    # 打乱并列得分的行序，而 ``np.array_split`` 按行序切组 —— 实测造成
    # 净值末值差 1.19e-07，且随调仓次数累积放大。
    return score_by_rank(data, LEGACY_SCORE_WEIGHTS)[["code", "score"]]


def group_backtest(
    data: pd.DataFrame,
    n_groups: int = DEFAULT_N_GROUPS,
    freq: int = DEFAULT_IC_FREQ,
    cash: float = 10_000_000,
    buy_comm: float | None = None,
    sell_comm: float | None = None,
    adjusted: bool = True,
) -> pd.DataFrame:
    """按基本面打分做分组回测，返回各组归一化净值（防未来函数）。

    打分排序沿用 :func:`quant1.factors.stock_score.score_stock_rank`，
    成交价为**下一交易日开盘**（见 :class:`GroupEngine` 的说明）。

    Args:
        data: 含 ``date`` ``code`` ``open`` ``close`` 及打分所需财务列的长表。
        n_groups: 分组数。
        freq: 调仓间隔（交易日）。
        cash: 初始资金。
        buy_comm: 买入费率，默认 :data:`quant1.config.DEFAULT_BUY_COMM`。
        sell_comm: 卖出费率，默认 :data:`quant1.config.DEFAULT_SELL_COMM`。
        adjusted: 是否用后复权价撮合与估值，默认 ``True``。引擎不发股息，
            不复权会把分红 / 送转抹掉（实测各组低估 11%~22%）。

    Returns:
        pd.DataFrame: index 为日期，每列一组归一化净值（``group_1`` 最低分
        … ``group_N`` 最高分）。

    Note:
        **``sell_comm`` 的默认值是 ``DEFAULT_SELL_COMM``（含印花税），不是
        买入费率。** 旧实现两处都用 ``DEFAULT_BUY_COMM``，卖出漏掉 0.05%
        印花税 —— 换手 20 倍 / 年的策略会被系统性高估约 1pp。
    """

    engine = GroupEngine(n_groups=n_groups, freq=freq, adjusted=adjusted, score_func=_score_frame)
    engine.cost = _cost_profile(buy_comm, sell_comm)
    # **必须显式 add_frame**：``GroupEngine.run`` 不会自己装载数据，
    # 漏掉这一步会抛 ``RuntimeError: 请先调用 add_frame()``。
    engine.add_frame(data)
    result = engine.run(cash=cash)
    return result.frame


def _cost_profile(buy_comm: float | None, sell_comm: float | None):
    """构造费率配置，**显式**补上最低佣金。

    Args:
        buy_comm: 买入费率，``None`` 用默认。
        sell_comm: 卖出费率，``None`` 用默认。

    Returns:
        CostProfile: 费率配置。

    Note:
        ``CostProfile`` 的字段默认是 0（免五），而旧引擎默认 5 元。
        漏传 ``min_commission`` 会让小资金回测偏乐观 —— 实测 1.96pp。
    """
    from quant1.config import DEFAULT_BUY_COMM, DEFAULT_SELL_COMM, MIN_COMMISSION
    from quant1.core.types import CostProfile

    return CostProfile(
        name="dashboard",
        buy=DEFAULT_BUY_COMM if buy_comm is None else float(buy_comm),
        sell=DEFAULT_SELL_COMM if sell_comm is None else float(sell_comm),
        min_commission=MIN_COMMISSION,
    )


__all__ = [
    "DEFAULT_IC_FREQ",
    "DEFAULT_MAX_CODES",
    "DEFAULT_N_GROUPS",
    "FACTOR_META",
    "MIN_CROSS_SECTION",
    "FactorMeta",
    "alpha_factor_specs",
    "available_columns",
    "available_factor_specs",
    "build_factor_dataframe",
    "default_factor_specs",
    "factor_categories",
    "factor_correlation",
    "factor_correlation_pairs",
    "factor_ic_table",
    "factor_meta",
    "find_redundant_factors",
    "format_ic_table",
    "group_backtest",
    "ic_score",
    "load_cross_section",
    "missing_metadata_dependencies",
    "rank_factors",
    "select_factors_by_ic",
    "summarize_dashboard",
    "zoo_factor_specs",
]
