"""容量研究：从成交记录解析外推「这个策略能做多大」。

为什么这个模块重要
------------------
回测只回答「在给定资金下赚多少」，不回答「资金放大 100 倍还成不成立」。
而这个问题的答案是**非线性**的：

* 佣金/滑点是线性的 —— 规模翻倍，成本恰好翻倍；
* 市场冲击是**二次**的 —— 参与率翻倍，冲击成本变 4 倍，
  资金翻倍 → 参与率翻倍 → 冲击占比变 **4 倍**；
  年化拖累随资金**平方**增长。

所以「回测 5 万赚 20%」和「实盘 5000 万能赚 20%」是两件完全不同的事。
"""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pytest

from quant1.core.types import OrderSide, Trade
from quant1.metrics.capacity import CapacityModel, participation_frame


def _trades(n: int = 200, seed: int = 7, span_days: float = 1.2, turnover_range=(2e7, 3e8)) -> list[Trade]:
    """构造一组真实量级的成交（日成交额 2000 万 ~ 3 亿）。"""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        date = datetime(2022, 1, 3) + timedelta(days=int(i * span_days))
        price = float(rng.uniform(5, 50))
        shares = int(rng.uniform(1, 20)) * 100
        amount = price * shares
        out.append(
            Trade(
                date=date,
                code=f"{i % 30:06d}",
                side=OrderSide.BUY,
                shares=shares,
                price=price,
                amount=amount,
                commission=amount * 1e-4,
                day_turnover=float(rng.uniform(*turnover_range)),
            )
        )
    return out


def test_participation_frame_columns() -> None:
    """参与率表要能直接做容量分析。"""
    frame = participation_frame(_trades())
    assert list(frame.columns) == ["date", "code", "side", "amount", "day_turnover", "participation"]
    # 参与率 = 成交额 / 当日成交额
    assert np.allclose(frame["participation"], frame["amount"] / frame["day_turnover"])


def test_participation_drops_unknown_turnover() -> None:
    """**未知成交额的成交被丢弃，而不是当成 0 或 ``inf``。**

    两种错误做法各有一个后果：
    * 当成 0 → 参与率 ``inf`` → 整个容量估算变 ``inf``（容量无穷大的假象）；
    * 当成「忽略该字段」→ 拿残缺的成交集算容量，**高估**容量。

    所以 ``day_turnover=0``（旧回测没采集该字段）的记录必须**整条丢弃**，
    并在结果里体现「可用的成交有多少条」。
    """
    unknown = Trade(
        date=datetime(2023, 1, 3), code="000001", side=OrderSide.BUY, shares=100, price=10.0, amount=1000.0, commission=0.1, day_turnover=0.0
    )
    known = Trade(
        date=datetime(2023, 1, 4), code="000001", side=OrderSide.BUY, shares=100, price=10.0, amount=1000.0, commission=0.1, day_turnover=100_000.0
    )
    frame = participation_frame([unknown, known])
    assert len(frame) == 1, "未知成交额的记录必须被丢弃"
    assert frame["participation"].iloc[0] == pytest.approx(0.01)

    # 全是未知成交额 → 空表，而不是一堆 NaN
    assert participation_frame([unknown]).empty


def test_drag_is_quadratic_in_capital() -> None:
    """**年化拖累与资金成平方关系** —— 容量约束比佣金早发作的原因。

    资金 ×10 → 拖累 ×100。
    """
    model = CapacityModel.from_trades(_trades(), base_capital=50_000, impact_coeff=0.1)
    base = model.drag(50_000)
    assert model.drag(500_000) == pytest.approx(base * 100)
    assert model.drag(5_000_000) == pytest.approx(base * 10_000)


def test_drag_zero_when_no_coefficient() -> None:
    """``impact_coeff=0`` → 拖累恒为 0（不建模冲击时不虚增成本）。"""
    model = CapacityModel.from_trades(_trades(), base_capital=50_000, impact_coeff=0.0)
    assert model.drag(1e9) == 0.0


def test_drag_guards() -> None:
    """负资金返回 ``nan``；零成交时返回 0。

    零成交要显式传 ``years`` —— 没有成交就推断不出时长，那是**调用方必须
    提供**的信息，不能默认成某个值。
    """
    model = CapacityModel.from_trades(_trades(), base_capital=50_000, impact_coeff=0.1)
    assert np.isnan(model.drag(-1.0))
    empty = CapacityModel.from_trades([], base_capital=50_000, years=1.0, impact_coeff=0.1)
    assert empty.drag(1e6) == 0.0
    assert empty.n_trades == 0


def test_capital_for_drag_inverts_drag() -> None:
    """``capital_for_drag`` 是 ``drag`` 的精确反函数。"""
    model = CapacityModel.from_trades(_trades(), base_capital=50_000, impact_coeff=0.1)
    for target in (0.005, 0.01, 0.02, 0.05):
        cap = model.capital_for_drag(target)
        assert model.drag(cap) == pytest.approx(target, rel=1e-9)


def test_capital_for_drag_monotone() -> None:
    """允许的拖累越大，能放的钱越多。"""
    model = CapacityModel.from_trades(_trades(), base_capital=50_000, impact_coeff=0.1)
    caps = [model.capital_for_drag(d) for d in (0.005, 0.01, 0.02, 0.05)]
    assert caps == sorted(caps)


def test_capital_for_drag_guards() -> None:
    """负阈值报错；无冲击时返回 ``inf``；阈值 0 返回 0。"""
    model = CapacityModel.from_trades(_trades(), base_capital=50_000, impact_coeff=0.1)
    with pytest.raises(ValueError, match="max_drag"):
        model.capital_for_drag(-0.01)
    assert model.capital_for_drag(0.0) == 0.0
    free = CapacityModel.from_trades(_trades(), base_capital=50_000, impact_coeff=0.0)
    assert free.capital_for_drag(0.01) == float("inf")


def test_table_flags_are_distinct() -> None:
    """**两个布尔标记不能混用。**

    * ``exceeds_daily_volume``：物理上成交不了（参与率 ≥ 100%）；
    * ``extrapolation_invalid``：模型外推失效（参与率 > 10%）。

    实测资金放大 100 倍时，参与率 34.6% —— 物理上做得到，但二次公式
    已经不可信，会给出 ``annual_drag = 8.5%`` 这种看着「能用」而实际
    毫无意义的数字。
    """
    model = CapacityModel.from_trades(_trades(), base_capital=50_000, impact_coeff=0.1)
    table = model.table([5e4, 5e5, 5e6, 5e7])
    assert set(table.columns) == {
        "capital",
        "scale",
        "max_participation",
        "annual_drag",
        "annual_drag_bps",
        "exceeds_daily_volume",
        "extrapolation_invalid",
    }
    # 基准规模：两个标记都 False
    assert not table["exceeds_daily_volume"].iloc[0]
    assert not table["extrapolation_invalid"].iloc[0]
    # 放大 100 倍：物理可行，但外推失效 —— 这是最容易误读的一格
    assert not table["exceeds_daily_volume"].iloc[2]
    assert table["extrapolation_invalid"].iloc[2]
    # 放大 1000 倍：物理上做不到
    assert table["exceeds_daily_volume"].iloc[3]


def test_table_scale_column() -> None:
    """``scale`` 就是资金倍数，便于手工核对。"""
    model = CapacityModel.from_trades(_trades(), base_capital=50_000, impact_coeff=0.1)
    table = model.table([50_000, 500_000])
    assert table["scale"].tolist() == [1.0, 10.0]


def test_from_trades_infers_years() -> None:
    """从首末成交日推断时长 —— 不传 ``years`` 也能工作。"""
    model = CapacityModel.from_trades(_trades(span_days=1.2), base_capital=50_000, impact_coeff=0.1)
    assert model.years > 0.5
    assert model.n_trades == 200


def test_from_trades_rejects_nonpositive_span() -> None:
    """单日成交无法推断时长 → 明确报错，不静默算出 ``inf``。"""
    trades = _trades(n=5, span_days=0.0)
    with pytest.raises(ValueError, match="years"):
        CapacityModel.from_trades(trades, base_capital=50_000, impact_coeff=0.1)


def test_drag_scales_with_turnover_liquidity() -> None:
    """**同样的策略，标的越不流动，容量越小。**

    日成交额差 10 倍 → 参与率差 10 倍 → 冲击差 100 倍。
    """
    liquid = CapacityModel.from_trades(_trades(turnover_range=(2e8, 3e9)), base_capital=50_000, impact_coeff=0.1)
    illiquid = CapacityModel.from_trades(_trades(turnover_range=(2e7, 3e8)), base_capital=50_000, impact_coeff=0.1)
    assert liquid.drag(1e7) < illiquid.drag(1e7)
    assert illiquid.capital_for_drag(0.01) < liquid.capital_for_drag(0.01)
