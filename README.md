"""quant1 —— 面向对象重写的量化研究框架。

**新建目录，不改动旧项目 ``quant_code/``。** 两者共用同一个 DuckDB。

## 为什么重写

旧项目 6 万行、77 个测试文件，问题是**职责边界不清**：

| 文件 | 行数 | 问题 |
|---|---|---|
| `factors/factor_dashboard.py` | 2083 | 因子计算 + 选股 + 回测 + 报告全在一起 |
| `scripts/factor_zoo.py` | 1597 | 因子定义与算子实现混在一起 |
| `factors/factor_calc.py` | 1240 | 一个因子一个函数，加因子成本高 |
| `metrics/` | 11 个文件 | 指标函数散落，口径不统一 |

新框架按**四个开源项目**的架构重写（学结构，不抄代码）：

* **qlib**（微软，50.1k★）: `Expression` + 运算符重载 → 因子声明式化
* **vnpy.alpha**（46.3k★）: `DataProxy` + `add_feature/set_label` → 关注点分离
* **rqalpha**（6.9k★）: `BaseSlippage` ABC + 撮合七步 + `volume_limit` → 交易规则建模
* **akquant**（2.6k★）: Rust 引擎分层（本项目暂不需要，但目录组织可参考）

## 目录结构

```
quant1/
├── core/
│   ├── types.py        核心数据类型（CostProfile/ExchangeRule/Trade/RejectReason）
│   ├── expression.py   声明式因子引擎（33 个算子，可任意组合）
│   └── data_view.py    带**强制时点截断**的数据视图
├── data/
│   ├── database.py     DuckDB 连接（只读复用）
│   └── price_fix.py    ETF 份额折算修复（内建旧项目的教训）
├── factors/
│   └── library.py      33 个因子，**每个一行表达式**
├── engine/
│   ├── exchange.py     撮合（涨跌停/停牌/成交量上限/滑点/整手/拒绝原因）
│   ├── sizing.py       仓位控制（可插拔：TopN/VolTarget/FixedGross）
│   └── walk_forward.py 回测主循环
└── metrics/
    └── evaluator.py    绩效评估（类封装，口径写死）
```

## 与旧项目的关键差别

### 1. 因子：从 30~80 行到 1 行

```python
# 旧项目 factors/factor_calc.py
def calculate_boll_down_factor(df, M=20):
    ma = df.groupby("code")["close"].transform(lambda s: s.rolling(M).mean())
    std = df.groupby("code")["close"].transform(lambda s: s.rolling(M).std())
    return ma - 2 * std

# 本项目 factors/library.py
"boll_down20": Mean(CLOSE, 20) - 2.0 * Std(CLOSE, 20),
```

依赖列、回看窗口**自动推导**：

```python
expr = FACTORS["pv_corr20"]
expr.dependencies   # ('hfq_close', 'volume')
expr.lookback       # 20
```

### 2. 时点截断：从「靠人记住」到「类型约束」

旧项目被未来函数咬过 **三次**（都记在 `docs/history*.md`）：

1. `size_proxy` 取数据末尾 60 日 → 用 2026 成交额排名决定 2022 持仓，夏普虚高 0.24
2. 「历史≥750日」用全样本天数 → 只有 1 天数据的 ETF 被当成「有 3 年历史」
3. `corr_matrix(start="")` → NaT 比较全 False，聚类静默失效

本项目把截断做成**构造时校验**：

```python
DataView(df, as_of="2023-06-01")   # 若 df 有 6 月后数据 -> 直接报错
view.as_of("2022-12-22")           # 返回新对象，原视图不受影响
```

### 3. 撮合：从「买不起就跳过」到「必须给原因」

旧引擎的 `calc_buy_sizes` 给每只标的**等额**现金，买不起一手的跳过且
**不把钱分给别人**。实测 5 万本金分 5 组、组内 15 只时：

```
每只 667 元，A 股中位价 13.30 元（1 手 1330 元）
-> 整组买不进 -> 净值恒为 1、换手 0.0x
```

**看起来像「策略没信号」，实际是「钱不够买」。**

本项目：

* `RejectReason` 枚举记录每一种未成交原因；
* `HoldResult.n_affordable` 记录「预算够买一手的标的数」；
* `BacktestResult.small_capital_warning()` 主动告警；
* 两阶段买入（分配 + 余钱回填），实测现金利用率 79.8% → **98.4%**。

### 4. 成交量上限：旧项目完全没有

旧项目实测 top1% 策略年化 **37.37%**，加「成交额≥1000万」过滤后崩到
**3.16%**（衰减 91.5%）。那个过滤是**事后**加的，因为撮合时没建模。

本项目在 `ExchangeRule.volume_limit_pct` 里建模：

```
无限        年化 10.91%
上限 5%     年化 -17.43%   <- 容量幻觉在回测里就暴露
```

### 5. 绩效口径：写死，不给选项

* 夏普**一律**扣无风险利率（旧项目有 rf=0 与 rf=2% 两个版本，同一策略出现过 0.931 / 0.838 两个夏普）；
* CAGR **必须**按实际天数年化（旧项目把序列每个点当一天，5 个点的净值序列算出夏普 3.98）。

## 快速开始

```python
from quant1 import DataView, ExchangeRule, CostProfile
from quant1.data.price_fix import apply_to_view
from quant1.engine import WalkForwardEngine, TopN
from quant1.factors import library as lib
from quant1.metrics import Evaluator

view = apply_to_view(DataView.from_db("2021-01-01", "2026-11-06", table="etf_data"))

comp = lib.composite(["mom20", "vol20", "mom60"])

def score(view, date):
    return comp.evaluate(view.frame).groupby(view.frame["code"]).last()

engine = WalkForwardEngine(
    rule=ExchangeRule(limit_pct=None),          # ETF 无涨跌停
    cost=CostProfile("etf_wan1", buy=0.0001, sell=0.0001),
    score_func=score,
    sizer=TopN(n=5),
)
result = engine.run(view, "2022-01-01", "2026-11-06", freq_months=6)
print(Evaluator().evaluate(result.daily_nav))
print(result.rejection_report())
print(result.small_capital_warning())
```

## 已知未完成

本框架覆盖了**研究链路**（数据 → 因子 → 撮合 → 评估），但旧项目还有这些
没有迁移：

* 数据抓取（`data/update_*.py`，akshare 接口）—— 继续用旧项目，共用数据库
* Web 界面（`web/`）
* 因子 IC/IR 批量计算（`factors/factor_ic.py`）
* 多重检验（Bonferroni/BHY）
* 分组回测（5 分组 / 10 分组）

**建议**：先用本项目验证「因子 → 回测」这条主链路，确认数字与旧项目一致
（对照测试见 `tests/test_parity.py`，待补），再逐步迁移其余部分。
"""

__version__ = "0.1.0"
