"""价值过滤器实验：防前视的财务贴取 + 过滤器裁剪。

迁移期与旧项目的对照（临时脚本，跑完即弃）：

- ``FIN_COLUMNS`` / ``FIN_FIELDS``：一致
- 真实库 ``load_finance_panel`` 2018-2025：**87,027 行 / 2,366 只**，
  列 / code / publish_date / 6 个财务列 maxdiff **0.000e+00**
- ``attach_latest_finance``：逐值一致、行序保持、**无前视**
  （2023-01-10 无财报、2023-05-10 用 0.30、2024-05-10 用 0.31）
- ``apply_filter``：无过滤 / ROE>10% 四条路径行数一致
- ``build_report``：行数与每行数值单元格一致（文案与全角标点是有意润色）

本模块的核心是**财务前视偏差**的处理（见
:func:`test_attach_latest_finance_no_lookahead`）。
"""

from __future__ import annotations

import pandas as pd
import pytest

from quant1.scripts import value_filter as V


def _finance(codes: tuple[str, ...] = ("600519",)) -> pd.DataFrame:
    """造一份财务表：三期，ROE 递增。"""
    rows = []
    for code in codes:
        for publish, roe in (("2023-04-28", 0.30), ("2024-04-28", 0.31), ("2025-04-28", 0.32)):
            rows.append(
                {
                    "code": code,
                    "publish_date": pd.Timestamp(publish),
                    "roe": roe,
                    "debt": 0.2,
                    "gpm": 0.9,
                    "bvps": 1.0,
                    "eps": 1.0,
                    "cfps": 1.0,
                }
            )
    return pd.DataFrame(rows)


def _panel(codes: tuple[str, ...] = ("600519",), dates: tuple[str, ...] = ("2023-01-10", "2023-05-10", "2024-01-10", "2024-05-10")) -> pd.DataFrame:
    """造一份行情表。"""
    rows = []
    for code in codes:
        for i, d in enumerate(dates):
            rows.append({"date": pd.Timestamp(d), "code": code, "close": float(i + 1)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# 贴财务
# --------------------------------------------------------------------------


def test_attach_latest_finance_no_lookahead() -> None:
    """**财报要到披露日才可见** —— 这是本模块存在的理由。

    年报 12-31 的报告实际要到次年 4 月底才披露。按 ``report_date`` 对齐等于
    提前 4 个月知道业绩 —— 这是最典型的财务前视偏差，而且它让回测结果
    「变好」，所以很容易被接受下来。

    这里用披露日验证：2023-01-10 还没披露 2022 年报 → 无数据；
    2023-05-10 已过 2023-04-28 → 用 0.30。
    """
    out = V.attach_latest_finance(_panel(), _finance())
    by_date = dict(zip(out["date"], out["roe"], strict=True))
    assert pd.isna(by_date[pd.Timestamp("2023-01-10")])
    assert by_date[pd.Timestamp("2023-05-10")] == 0.30
    assert by_date[pd.Timestamp("2024-01-10")] == 0.30  # 还没到 2024-04-28
    assert by_date[pd.Timestamp("2024-05-10")] == 0.31


def test_attach_latest_finance_uses_most_recent() -> None:
    """同一日有多期已披露时取**最近**一期。"""
    fin = _finance()
    # 额外加一期更晚披露的
    extra = fin.iloc[[0]].copy()
    extra["publish_date"] = pd.Timestamp("2023-05-05")
    extra["roe"] = 0.99
    out = V.attach_latest_finance(_panel(), pd.concat([fin, extra], ignore_index=True))
    by_date = dict(zip(out["date"], out["roe"], strict=True))
    assert by_date[pd.Timestamp("2023-05-10")] == 0.99


def test_attach_latest_finance_preserves_row_order() -> None:
    """**贴完财务后行序不变。**

    下游大量代码按行位置对齐（``codes[mask]``、位置索引缓存），行序被打乱
    会让它们静默错位 —— 数字看起来正常，实际全是错的。
    """
    panel = _panel(codes=("000001", "600519"))
    original = list(panel["close"])
    out = V.attach_latest_finance(panel, _finance(codes=("000001", "600519")))
    assert list(out["close"]) == original


def test_attach_latest_finance_per_code() -> None:
    """每只股票各自找自己的最近一期（不能跨股票）。"""
    fin = _finance(codes=("600519", "000001"))
    fin.loc[fin["code"] == "000001", "roe"] = 0.05
    out = V.attach_latest_finance(_panel(codes=("600519", "000001")), fin)
    latest = out[out["date"] == pd.Timestamp("2024-05-10")]
    values = dict(zip(latest["code"], latest["roe"], strict=True))
    assert values["600519"] == 0.31
    assert values["000001"] == 0.05


def test_attach_latest_finance_missing_code_is_nan() -> None:
    """库里有行情但没有财报的股票填 NaN，不报错。"""
    out = V.attach_latest_finance(_panel(codes=("600519", "999999")), _finance())
    rows = out[out["code"] == "999999"]
    assert rows["roe"].isna().all()


def test_attach_latest_finance_requires_columns() -> None:
    """缺 ``date`` / ``code`` 时报错并点名。"""
    with pytest.raises(ValueError, match="需要 date/code 列"):
        V.attach_latest_finance(pd.DataFrame({"close": [1.0]}), _finance())


def test_attach_latest_finance_all_fields() -> None:
    """六个财务列都被贴上。"""
    out = V.attach_latest_finance(_panel(), _finance())
    for col in V.FIN_FIELDS:
        assert col in out.columns


# --------------------------------------------------------------------------
# 过滤器
# --------------------------------------------------------------------------


def test_apply_filter_all_passes() -> None:
    """无过滤时全通过（前提是每日至少 2 只）。"""
    panel = V.attach_latest_finance(_panel(codes=("600519", "000001")), _finance(codes=("600519", "000001")))
    spec = V.FilterSpec("all", lambda d: pd.Series(True, index=d.index))
    got = V.apply_filter(panel, spec)
    assert len(got) == len(panel)


def test_apply_filter_drops_thin_days() -> None:
    """**每日只剩 1 只时整日丢弃。**

    只剩 1 只股票的截面无法分组，留着会让下游在 ``np.array_split`` 里得到
    空组 —— 而那不会报错。
    """
    panel = V.attach_latest_finance(_panel(), _finance())
    spec = V.FilterSpec("all", lambda d: pd.Series(True, index=d.index))
    assert V.apply_filter(panel, spec).empty


def test_apply_filter_roe_threshold() -> None:
    """ROE 阈值按**小数**写（库里的 ROE 是 0.30 而非 30）。

    写成 ``roe > 10`` 会筛出 0 只，而报告里只会显示「数据不足」。
    """
    panel = V.attach_latest_finance(_panel(codes=("600519", "000001")), _finance(codes=("600519", "000001")))
    loose = V.apply_filter(panel, V.FilterSpec("loose", lambda d: d["roe"] > 0.10))
    tight = V.apply_filter(panel, V.FilterSpec("tight", lambda d: d["roe"] > 0.31))
    assert len(loose) >= len(tight)
    assert len(loose) > 0


def test_apply_filter_wrong_scale_returns_empty() -> None:
    """错误量纲（``roe > 10``）筛出 0 只 —— 这条测试记录这个陷阱。"""
    panel = V.attach_latest_finance(_panel(codes=("600519", "000001")), _finance(codes=("600519", "000001")))
    wrong = V.apply_filter(panel, V.FilterSpec("wrong", lambda d: d["roe"] > 10))
    assert wrong.empty


def test_apply_filter_handles_float_condition() -> None:
    """浮点条件（含 NaN）被安全转 bool。"""
    panel = V.attach_latest_finance(_panel(codes=("600519", "000001")), _finance(codes=("600519", "000001")))
    # 500519 没财报 → roe 是 NaN
    spec = V.FilterSpec("nan", lambda d: d["roe"] * 1.0)
    got = V.apply_filter(panel, spec)
    assert got["roe"].notna().all()


def test_apply_filter_min_codes_per_day() -> None:
    """``min_codes_per_day`` 可调。"""
    panel = V.attach_latest_finance(_panel(codes=("600519", "000001")), _finance(codes=("600519", "000001")))
    spec = V.FilterSpec("all", lambda d: pd.Series(True, index=d.index))
    assert len(V.apply_filter(panel, spec, min_codes_per_day=1)) == len(panel)


def test_default_filters_four_layers() -> None:
    """默认四层对照（无过滤 / ROE / ROE+负债 / 三条件）。"""
    assert len(V.DEFAULT_FILTERS) == 4
    assert V.DEFAULT_FILTERS[0].name.startswith("无过滤")
    assert "ROE" in V.DEFAULT_FILTERS[1].name


def test_default_filters_are_cumulative() -> None:
    """条件越多的过滤器通过的行越少。"""
    panel = V.attach_latest_finance(
        _panel(codes=tuple(f"{600000 + i:06d}" for i in range(6))), _finance(codes=tuple(f"{600000 + i:06d}" for i in range(6)))
    )
    counts = [len(V.apply_filter(panel, spec)) for spec in V.DEFAULT_FILTERS]
    assert counts[0] >= counts[1] >= counts[3]


# --------------------------------------------------------------------------
# 报告
# --------------------------------------------------------------------------


def _report() -> str:
    """用固定 Cell 生成一份报告。"""
    cell = V.Cell(label="测试", n_codes=100, n_days=500, groups={"group_1": 1.0}, annual={"group_1": 0.05}, best_group=1)
    bench = {"annual": 0.03, "max_dd": -0.2, "total": 0.4}
    meta = {"start": "2018-01-01", "end": "2025-12-31", "freq": 20, "n_groups": 5, "buy": 0.0003, "sell": 0.0008, "min_comm": 5.0}
    return V.build_report([cell], bench, meta)


def test_build_report_has_sections() -> None:
    """报告含标题 / 区间 / 基准 / 表头 / 读法。"""
    text = _report()
    assert "价值过滤器" in text
    assert "2018-01-01 ~ 2025-12-31" in text
    assert "基准" in text
    assert "格子" in text
    assert "读法" in text


def test_build_report_costs() -> None:
    """成本行含买卖费率与最低佣金。"""
    text = _report()
    assert "0.0300%" in text
    assert "0.0800%" in text
    assert "5 元佣金" in text


def test_build_report_insufficient_marker() -> None:
    """数据不足的格子显式标出，不显示成 0%。"""
    cell = V.Cell(label="空", n_codes=0, n_days=0)
    bench = {"annual": 0.0, "max_dd": 0.0, "total": 0.0}
    meta = {"start": "a", "end": "b", "freq": 20, "n_groups": 5, "buy": 0.0, "sell": 0.0, "min_comm": 0.0}
    assert "数据不足" in V.build_report([cell], bench, meta)


def test_build_report_no_emoji() -> None:
    """**不含 emoji** —— Windows GBK 控制台会直接抛 ``UnicodeEncodeError``。"""
    assert all(ord(ch) < 0x1F000 for ch in _report())


def test_build_report_reading_guide() -> None:
    """读法必须点明三种机制（区分度 / 砍 beta / 与基准比）。"""
    text = _report()
    assert "beta" in text
    assert "基准" in text
    assert "区分度" in text


# --------------------------------------------------------------------------
# 常量与格子
# --------------------------------------------------------------------------


def test_fin_columns_unicode_names() -> None:
    """库里的财务列名是中文（含括号），映射表必须与之一致。

    中文列名含括号，拼进 SQL 必须加双引号 —— 所以这里用绑定参数绕开。
    """
    assert V.FIN_COLUMNS["净资产收益率(ROE)"] == "roe"
    assert V.FIN_COLUMNS["资产负债率"] == "debt"
    assert len(V.FIN_FIELDS) == 6


def test_cell_defaults() -> None:
    """``Cell`` 的默认值。"""
    cell = V.Cell(label="x", n_codes=1, n_days=1)
    assert cell.groups == {}
    assert cell.annual == {}
    assert cell.best_group == 0


def test_run_cell_skips_thin_panel() -> None:
    """股票数或天数不足时直接跳过，返回空 Cell。"""
    from quant1.factors.dashboard_specs import default_factor_specs

    panel = _panel(codes=("600519", "000001"))
    cell = V.run_cell(panel, "薄", list(default_factor_specs())[:3])
    assert cell.annual == {}
    assert cell.n_codes == 2


def test_constants() -> None:
    """常量之间的关系。"""
    assert V.FINANCE_WARMUP_DAYS >= 730  # 至少两期财报
    assert V.MIN_CELL_DAYS >= 250
    assert V.MIN_CELL_CODES_FACTOR >= 3
