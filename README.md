# quant1 —— 面向对象重写的量化研究框架

**新建目录，不改动旧项目 `quant_code/`。** 两者共用同一个 DuckDB
（`<code_root>/quant/data/quant_data.duckdb`），新项目**不重新下载数据**。

| 指标 | 数值 |
|---|---|
| 迁移进度 | **88 / 109 个文件**（另 **3 个**有意删除），约 34,913 / 36,158 行（**96.6%**） |
| 代码规模 | 88 个文件 / 38,468 行（不含测试；测试 54 个文件 / 20,179 行） |
| 测试 | **2,055 passed** + 15 network（`pytest -m network` 单独跑） |
| 质量门 | ruff（`E,F,W,I,UP,B`）+ black，line-length 150，全绿 |

进度明细、硬规则、逐条 bug 与决策推导全部在 **[`HISTORY.md`](HISTORY.md)**。
**全项目只有这两个 Markdown** —— 光是「是什么、怎么用」，史是「为什么、踩过什么」。

## 为什么重写

旧项目 6 万行，问题是**职责边界不清**：

| 旧文件 | 行数 | 问题 |
|---|---|---|
| `factors/factor_dashboard.py` | 2173 | 因子计算 + 选股 + 回测 + 报告全在一起（已拆成 3 个模块） |
| `scripts/factor_zoo.py` | 1597 | 因子定义与算子实现混在一起 |
| `factors/factor_calc.py` | 1240 | 一个因子一个函数，加因子成本高（已拆成 by_code + calc） |
| `metrics/` | 11 个文件 | 指标函数散落，口径不统一 |

架构参考四个开源项目（**学结构，不抄代码**）：

* **qlib**（微软）: `Expression` + 运算符重载 → 因子声明式化
* **vnpy.alpha**: `DataProxy` + `add_feature/set_label` → 关注点分离
* **rqalpha**: `BaseSlippage` ABC + 撮合七步 + `volume_limit` → 交易规则建模
* **akquant**: 引擎分层（本项目暂不需要 Rust，但目录组织可参考）

**迁移是重写不是复制**：每个文件都要问「旧实现有什么坑，新实现怎么避免」。
涉及计算的模块必须有**对照测试**——用同一份数据跑新旧两版，确认数字一致
才算完成。删除旧项目的前提是全部 `[x]` + 对照通过 + 旧测试等价覆盖。

## 目录结构

```
quant1/
├── core/
│   ├── types.py          CostProfile / ExchangeRule / Trade / RejectReason
│   ├── expression.py     声明式因子引擎（36 个表达式类，to_string 可读）
│   └── data_view.py      带**强制时点截断**的数据视图
├── config.py             费率档 / 初始资金 / 印花税 / 最低佣金
├── data/
│   ├── schema.py         唯一 DDL 权威 + 增量加列
│   ├── database.py       DuckDB 连接（只读复用 + 写连接单例）
│   ├── http.py           重试 + FetchError（保留 __cause__）
│   ├── codes.py          代码池 / 退市股 / latest_complete_date
│   ├── fetch/sina_stock.py  个股日线（V8 解码 + atexit 释放）
│   ├── finance.py        财务三表 + 关键指标 + 同花顺
│   ├── sectors.py        20 类行业规则 / industry.py 行业抓取
│   ├── etf.py            ETF 抓取 + 覆盖率
│   ├── etf_quote.py      ETF 实时行情 + 折算/分红校正 + 质量闸门
│   ├── big_table.py      宽表 + TTM + PIT 对齐
│   ├── integrity.py      7 项完整性守卫
│   ├── freshness.py      新鲜度快照（用 latest_complete_date）
│   ├── compact.py        裁剪 + VACUUM
│   ├── price_fix.py      ETF 份额折算修复（159915 + 159943 教训）
│   ├── pipeline.py       行情增量 / 大表重建 / 库重建
│   ├── finance_pipeline.py  财务增量 + 分区落盘
│   ├── index_source.py   纳指基准（`^NDX` 指数本身，非 ETF 行情）
│   └── screen.py         选股粗筛（逐日滚动 + 确定性 tie-breaker）
├── paths.py              唯一路径来源（环境变量可覆盖）
├── factors/
│   ├── ops.py            19 个算子（逐位一致，无 numba）
│   ├── alphas.py         101 个公式 alpha（公式体数据表）
│   ├── registry.py       159 因子注册表（f1~f159）
│   ├── library.py        36 个基础因子（表达式化）
│   ├── indicators.py     31 列技术指标
│   ├── ic.py             IC/IR（全市场逐位一致，比旧快 32%）
│   ├── multiple_testing.py  Bonferroni / Holm / BHY
│   ├── ic_confidence.py  移动块自助法置信区间
│   ├── cross_section.py  截面正交化 + 行业/市值中性化
│   ├── groups.py         分组回测（涨跌停掩码分方向）
│   ├── portfolio.py      Ledoit-Wolf / 最小方差 / 风险平价
│   ├── universe.py       ETF 池（as_of 严格）
│   ├── by_code.py        按股票滚动内核（前缀和/合并多周期）
│   ├── calc.py           8 基础因子 + 26 zoo 因子
│   ├── dashboard_specs.py  元数据/规格（取数前就能查依赖）
│   ├── dashboard.py      取数 → 造列 → IC → 相关矩阵
│   ├── composite_backtest.py  合成打分 + 走前选择
│   └── zoo.py            全市场面板 + 分位回测 + 等权基准
├── engine/
│   ├── exchange.py       撮合（涨跌停/停牌/成交量上限/滑点/整手/拒绝原因）
│   ├── sizing.py         仓位（lot_sizes_equal / lot_sizes_for_budget）
│   └── walk_forward.py   组合调仓主循环
├── backtest/
│   ├── timing.py         单标的择时引擎（lag 显式声明）
│   └── price_basis.py    价格口径（唯一入口，缺列直接抛错）
├── strategy/
│   ├── classic.py        SMA/DMA/BOLL/DONCHIAN/MACD（事件语义）
│   ├── etf_timing.py     ETF 择时信号（状态语义，MA44）
│   ├── etf_backtest.py   ETF 择时回测（接入 TimingEngine，lag=1）
│   ├── runner.py         注册表 + 回测流水线 + 参数网格
│   ├── manifest.py       运行清单（git / 参数 / 数据区间 / 指标 / 产物 / 容量 / 成本假设）
│   ├── multi.py          批量扫描（横向/纵向，按需并行）
│   └── examples.py       CLI 单次回测
├── scripts/
│   ├── screen.py         粗筛 IC / 补缺 / 清理 / 导出（4 脚本合并）
│   ├── value_filter.py   价值过滤 + 多因子对比实验
│   ├── etf.py            ETF 六类组合（回测/风险平价/仓位/聚类）
│   ├── etf_timing.py     ETF 择时 CLI（信号/回测/扫描/对比/容量）
│   ├── sweep.py          参数扫描（含公平对照，揭示短样本假象）
│   └── weekly.py         周线四方案对照（共用同一撮合内核）
├── web/                  HTTP 接口（可选依赖，计算层不依赖 web 框架）
│   ├── jobs.py           任务状态机（状态最后赋值，序列化 NaT→None）
│   ├── tasks.py          6 类 handler（只调既有函数，不实现算法）
│   ├── payload.py        pandas → JSON（表格/序列/IC 结果三种形状）
│   ├── server.py         FastAPI 路由 + 参数校验
│   └── __main__.py       启动入口（默认绑 127.0.0.1）
└── metrics/
    ├── performance.py    全套绩效（口径写死）
    ├── attribution.py    年度归因 + 滚动窗口
    ├── strategy_library.py  策略库（硬门槛 + 尝试计数）
    ├── scoring.py        策略打分
    ├── research.py       IS/OOS 一致性 + CAPM 归因
    ├── safe_math.py      safe_ratio（相对量级保护）
    └── logs.py / plotting.py / html_report.py  报告三件套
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

依赖列、回看窗口**自动推导**：`expr.dependencies` / `expr.lookback`。

101 个公式 alpha 更进一步：**公式体存成字符串数据表**，由统一执行器
compile + exec。消除了 101 份函数壳，且公式逐字符保留 → 结果必然一致。

### 2. 时点截断：从「靠人记住」到「类型约束」

旧项目被未来函数咬过**三次**：`size_proxy` 取数据末尾 60 日（**夏普虚高
0.24**）；「历史≥750日」用全样本天数（1 天数据的 ETF 被当成 3 年）；`corr_matrix(start="")`
让 `pd.Timestamp("")` 变 NaT、比较全 False，**聚类静默失效**。

本项目把截断做成**构造时校验**：

```python
DataView(df, as_of="2023-06-01")   # 若 df 有 6 月后数据 -> 直接报错
build_universe_asof(frame, as_of)  # as_of 必填，无默认值
```

### 3. 撮合：从「买不起就跳过」到「必须给原因」

旧引擎的 `calc_buy_sizes` 给每只标的**等额**现金，买不起一手的跳过且
**不把钱分给别人**。实测 5 万本金分 5 组、组内 15 只：每只 667 元，
A 股中位价 13.30 元（1 手 1330 元）→ **整组买不进 → 净值恒为 1、换手 0.0x**。

**看起来像「策略没信号」，实际是「钱不够买」。**

本项目：`RejectReason` 枚举记录每一种未成交原因；`HoldResult.n_affordable`
记录「预算够买一手的标的数」；`BacktestResult.small_capital_warning()` 主动
告警；两阶段买入（分配 + 余钱回填）把现金利用率从 79.8% 提到 **98.4%**。

### 4. 成交量上限：旧项目完全没有

旧项目实测 top1% 策略年化 **37.37%**，加「成交额≥1000万」过滤后崩到
**3.16%**（衰减 91.5%）。那个过滤是**事后**加的，因为撮合时没建模。
本项目在 `ExchangeRule.volume_limit_pct` 里建模 —— 上限 5% 时年化
**−17.43%**，容量幻觉在回测里就暴露。

**冲击成本（可选，默认关闭）**：`CostProfile.impact_coeff` 用平方律
`coeff × (成交额 / 当日成交额)²` 加进成交价。滑点与规模无关，冲击随下单占比
二次增长。`impact_coeff=0`（默认）时与旧行为**逐位一致**；`Trade.impact` 只做
归因，不再重复扣现金。它的价值是回答「这个策略能做多大」，不是精确成本。

### 4.1 TopkDropout：实测后决定**暂不实现**

真实库实测（2021-2025 / 300 只 / 持仓 5 只 / 万一免五）结论是它**不是瓶颈**：
6M 调仓一年只调 2 次，全卖全买的成本上限 `2 × 0.07% = 0.14%/年`；高重合率
因子（ROE_TTM 47%）最多省 **0.066pp/年**，而组合年化落后纳指 1.67pp —— 差
24 倍。锁在 `tests/test_rebalance_overlap.py`，**不引入未经验证的复杂度**。

### 4.2 主目标：1.0x 无杠杆下**未达成**，但拆出了有用的三分

**先纠正一处过时内容**：本节曾写「A 股 20% + 纳指 + **杠杆 1.2** 三指标
全胜」。那个结论**依赖融资**，而项目约束是**完全不能融资、只能 1.0x**
（提交 `5d1ba22` 已推翻）。去掉杠杆后年化是加权平均，A 股腿只有纳指
一半，混进去必然稀释。

**① 选股按相对收益重测**（`scripts/composite_vs_ashare.py`）：超额年化
2016-2025 **+4.28pp** / 2020-2025 **+12.17pp**，超额夏普 **+0.190** / **+0.596**
（双窗口同号）。**A 股选股有效**，输给纳指的是 **A 股 beta**
（3.32%/1.73% vs 18.85%/19.06%），是市场选择问题，不是选股能力问题。

**② 组合层无杠杆的最好结果**：夏普与回撤能赢纳指，**年化赢不了**。
`scripts/multi_factor_cta.py` 的 CTA+多因子夏普 0.738 vs 纳指 0.759、
回撤 −27.6% vs −35.6%，年化 9.4% vs 18.9%。稀释是结构性的 ——
年化是加权平均，再平衡红利补不上 5~11pp 的收益差。

**③ 所以「组合含全球资产超越纳指」在 1.0x 下的诚实表述是：**
**夏普与回撤可以赢，年化不行。** 见 4.4 / 4.5 节的实测。

另：**最高分位反而最差**（2020-2025 group_5 7.80% vs group_4 15.31%），
代表分位取 group_4；分组单调性真实存在（2016-2025 五组 −2.27% / 10.14% /
13.81% / 15.31% / 7.80%，中间三组单调）。

### 4.3 容量、价格口径与运行清单

细节见 **[`HISTORY.md` 3.3 节](HISTORY.md#33-容量价格口径与运行清单)**：
**容量**（`drag(C) ∝ C²`，601898/5 万上限 576 万，`base_capital` 必须与成交
同源否则结论差 90 倍）；**价格口径**（成交用不复权 `open`、估值用复权
`hfq_close` 并按买入日因子折算；混用会让 000001 放大 154 倍）；**运行清单**
（v2 加 `execution` + `capacity`，指纹对 1e-6 敏感）。

### 4.4 资产配置：**必须滚动前视，事后挑资产会造假 0.42 夏普**

**反面教材（我上一版犯的错）**：曾写「纳指 + 黄金三指标全胜纳指」。
`scripts/selection_bias_audit.py` 枚举 8 只候选的 **154 个等权组合**：
「纳指+黄金」夏普排 **3/154（前 1.9%）**、年化 **1/154** —— 事后挑的证据。
事后最优 1.153 vs 无选择 0.733，差 **+0.420** 全是选择偏差。

**正确做法**（`scripts/asset_classes.py`，31 只跨市场 ETF，滚动前视）：

| 配置 | 年化 | 夏普 | 回撤 |
|---|---|---|---|
| 全池等权（无选择） | 6.20% | 0.386 | −24.45% |
| **动量前5(120日)** | **12.19%** | **0.685** | −25.83% |
| 纳指 `^NDX` | 18.85% | 0.759 | −35.56% |

**没有配置打赢纳指夏普**，年化差 6.66pp；唯一稳的正面结论是回撤更浅。

**ETF 分类**两步：精确代码（`513` 是跨境公共前缀，只用前缀会把纳指/日经/
德国归成一类）+ 前缀。**货币必须单列**（`5119xx` 与债券 `511xxx` 重叠）：
它年化约 2%、几乎无波动，混进债券会让逆波动率权重全倾向它。

### 4.5 纯多因子 ETF 配置：低波动双窗口赢纳指，但**效力主要来自黄金**

`scripts/pure_multifactor.py`（时点严格选池、月频、持 3 只、单只 ≤30% /
单类型 ≤30% / 单市场 ≤40%）。

| 因子 | 2016-25 夏普 | 2020-25 夏普 | 回撤 |
|---|---|---|---|
| **低波动** | **0.922** | **1.103** | −9.28% |
| 低波动+动量 | 0.384 | 0.437 | −12.93% |
| 动量 | 0.175 | 0.038 | −31.73% |
| 四因子 | 0.106 | −0.031（**不同号**） | −22.26% |
| 类夏普 | −0.116 | −0.399 | −27.57% |
| 纳指 `^NDX` | 0.759 | 0.676 | −35.56% |

低波动双窗口同号、回撤只有纳指 1/4。

**但两个必须一起读的对照：**

**① 剔除黄金/商品后，低波动从 0.922 崩到 0.242**（2020-25: 1.103→0.233）
—— 它捕捉的不是一般性「低波动溢价」，而是「选到了黄金」。

**② 三重约束把 56% 逼成现金，代价 9~11pp 年化：**

| 版本 | 年化 | 夏普 | 平均仓位 |
|---|---|---|---|
| 有约束 | 7.54% / 9.52% | 0.922 / 1.103 | **43.4%** |
| 无约束 | 16.59% / 20.66% | 1.179 / 1.440 | 97.6% |

**无约束版的 16.59% 不能算成绩**：调仓记录显示**9 年里 6 年全仓黄金**，
剔除黄金/商品后年化崩到 **6.83%**、夏普 **0.297** —— 它跑赢纳指靠的是
黄金 2024 +27.5% / 2025 +56.9%，不是多因子能力。且它 **69% 是黄金**，
**违反你的单类型 ≤30% 约束**。合规版本年化只有 7.5%/9.5%，**差纳指
9~11pp**；能赢的只有夏普与回撤。

**CTA 作为过滤器 vs 作为因子**：做成因子**失败**（夏普 −0.057 ~ 0.009，且
拖累 vol：0.923→0.210）—— 信息重复（`ts_trend` 与 `mom` 共线），且「排序」
丢掉了 CTA 的核心能力（全部向下时空仓）。**CTA 的价值在开关，不在排序。**
没有未来函数：篡改 300 天后的收益，前 250 天权重不变。

## 快速开始

### 单标的策略回测

```python
from quant1.strategy import run_backtest, save_outputs

result = run_backtest(
    code="601898",
    strategy_name="双均线策略",
    params={"short_period": 2, "long_period": 23},
    start_date="2020-01-01",
    end_date="2024-12-31",
    bench=None,               # None/"none" = 股票自身买入持有
)
print(result.metrics["strategy_cagr"], result.metrics["strategy_sharpe"])
print(result.yearly)          # 年度归因（prod(1+r)-1 严格等于总收益）
save_outputs(result, "outputs/")   # 四件套：xlsx / html / png / manifest.json
```

CLI：`python -m quant1.strategy.examples --code 601898 --short 2 --long 23`

### 组合回测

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

### ETF 池（时点严格）

```python
from quant1.factors.universe import build_universe_asof, corr_matrix, cluster_by_corr, pick_representatives

univ = build_universe_asof(frame, as_of="2022-12-22", min_days=250)
cm   = corr_matrix(frame, list(univ["code"]), "2020-01-01", "2022-12-22")
reps = pick_representatives(univ, cluster_by_corr(cm))
```

### 组合权重

```python
from quant1.factors.portfolio import compute_weights

w = compute_weights("risk_parity", ret_hist=returns, max_weight=0.10)
# 也支持 "equal" / "inv_vol" / "min_var"
```

### ETF 单标的择时（实盘级口径）

指数夏普是纸面数字：真金白银还要算份额折算、现金分红、跟踪误差与成本；`data.etf_quote.load_etf_quote`
用新浪权威 `s`/`u` 字段一次校正折算/分红，不匹配跟踪指数即抛异常；
`strategy.etf_backtest.run_etf_timing` 接 `TimingEngine` 真实撮合，`etf_timing.current_signal` 回答「现在该不该买」。
用法：`load_etf_quote("159901")` → `run_etf_timing(quotes, period=44, code="159901")` → `current_signal`；
CLI `python -m quant1.scripts.etf_timing signal|backtest|scan|compare|capacity`。
口径：`total_close > MA(44)` → 仓位 1/0，T 收盘定信号、**T+1 开盘**成交（lag=1），开→开复利；
**5bp/边**（ETF 免印花税，独立费率档）、qlib 二次冲击 + 单日成交量上限 10%；闸门 `corr ≥ 0.90` / 单日偏离 ≤ 10.5% / 跟踪误差 ≤ ±3%。买入信号判定与 159901 MA44 对账见 `HISTORY.md` 3.6。

## 验证：数字一致性

**计算模块的验收标准是「与旧项目逐位一致」**，而不仅仅是通过测试。

| 模块 | 对照结果 |
|---|---|
| 新浪个股日线 | 600519 全部字段一致（hfq_close 12995.9 / turnover 0.0021083582537718185） |
| 财务三表 | 资产负债表 (104,146) / 利润表 (104,82) / 现金流量表 (100,70) 逐值差异 **0** |
| 同花顺指标 | (104,25) 逐值差异 0 |
| 31 列技术指标 | 逐值差异 **0**，NaN 位置一致（3 组 seed） |
| IC 全市场 | 1,557,953 行 / 2260 只 / 727 天 / 687 点 **最大差异 0**；0.54s vs 旧 0.79s（**快 32%**） |
| 101 个 formula alpha | **101/101 逐位一致**（2 组 seed） |
| 19 个算子 | maxdiff ≤ 4.44e-16 |
| 时序算子对齐 | date-major 面板上与 `groupby.rolling` 逐位一致（Mean/Std/Ref/Corr/TSRank/Slope/Resi…） |
| 运行清单 | NaN/inf → `null`，标准 JSON 可读；指纹同结果稳定、改一个点即变（v2 含 `execution` 与 `capacity`） |
| 159 因子注册表 / 多重检验 | 编号/名称/分类全一致；60 随机 p 值阈值与拒绝集完全相同 |
| 绩效指标 | key 完全一致，数值零差异（3 组 seed） |
| 5 个经典策略 | **5/5 逐位一致**（500 bar × 3 seed） |
| 端到端策略回测 | **7/7 逐位一致**，最大净值差 **0.0**（修复价格精度后） |
| 趋势退出 | 4 个真实指数（hs300/hs500/hs1000/纳指100）逐位一致；空仓 30.9%/29.7%/38.1%/8.9% |
| HTTP 重试 | 5xx 重试 / 4xx 不重试 / 指数退避 / session 单例（21 项，全离线） |
| 退市股池 | 两市场列名映射 / B 股过滤 / 单源失败降级 / 缓存键含开关（42 项） |
| 策略信号 | 无未来函数 / warmup 裁剪 / 不改输入 / 事件非状态（68 项） |
| numba 引擎等价 | 5 只 × 3 周期 = 15 组，净值 maxdiff **恰好 0.0**（对应 `lag=0`） |
| 归因 / 策略库 | 逐位一致（max_dd 差 5.55e-17 来自求和结合律） |
| 组合权重 / 正交化 / 中性化 | 5 seed × 4 方法全 `array_equal`；4 组截面变换 maxdiff **0.000e+00** |
| ETF 池 / 组合层 | 真实库 21/21、corr 40×40 maxdiff **0**；再平衡日 7 组列表相等，走前净值 `equals` **True** |
| 按股票滚动内核 | 28 项 maxdiff **0.000e+00**（前缀和/多周期合并/回撤） |
| 8 基础因子 + 26 zoo | **34/34 maxdiff 0.000e+00**（3 组周期） |
| 因子看板 | 真实库 40,548 行：造列 18 因子、IC 18×4 统计量 maxdiff **0** |
| 多因子合成 / 走前 | 合成打分 maxdiff **0**；净值相对差 **5.9e-08**（float32 上限） |
| 因子动物园 | 面板 7 个数组 `array_equal`；30 个候选因子 maxdiff **0**；4 组回测逐位一致 |
| 数据管线 / 选股粗筛 | `latest_dates` 2,392 只、缺列集合全一致；`screen_sql` 逐字一致，894/865/697 只列表相等 |
| CAPM 归因 | beta/r2/t/n **逐位一致**；alpha 差异**精确等于 252/244**（年化口径统一） |
| 财务贴取 | 87,027 行 / 2,366 只 maxdiff **0**；`merge_asof` 无前视 |
| 参数扫描 | 网格/汇总/分档 22 项全一致；真库 3 只 × 14 组合 42 行**逐位一致** |
| 纳指基准 / 周度四方案 | 解析与年化公式逐项对照；真库 116 只 / 969 天，12 组合年化差 ≤ **2.78e-08** |
| Web 序列化 | `jsonable` 19 类 / `frame_payload` / `series_payload`（含抽稀）44 项一致 |
| 容量外推 | 同源时上限 576 万；混用（100 万成交 + 5 万 base）退化为 6.4 万，差 **90 倍** |
| 价格口径 / 部分成交 | 恒因子 20 倍下 `adjusted` 两口径 nav **逐值相等**；真库 8 只蓝筹 5 年差 **15.8%**；`nav`/`daily_nav` 调仓日 max diff `0.000000`；限流下 FIFO 重放持仓与 `equity` 逐日一致（旧实现丢股使净值低 **25%**） |
| **ETF 择时层** | 159901 MA44 2016+：引擎夏普 0.370（rf=3%/244d）/ 0.441（rf=2%/252d），与研究阶段 vectorized 实现 0.424 **同口径一致**；7 只标的 corr 与跟踪误差见 HISTORY.md 3.6 |

## 迁移中发现并修复的 bug

**44 条，逐条含「问题 / 后果」**，完整表格见
**[`HISTORY.md` 第四部分](HISTORY.md#第四部分迁移中发现并修复的-bug)**。旧项目也存在其中大部分。

其中**静默失效**（不报错、只是数字悄悄变了）的有 12 条，是这个项目最贵的教训：

| 现象 | 根因 | 差多少 |
|---|---|---|
| 净值曲线看起来像归零 | `nav` 写的是建仓后残余现金 | 现金≈0 |
| 100 万跑出 2280 万 nav | 不复权成交 + 复权估值 | 复权因子 154 倍 |
| 相关性全 NaN → 聚类空表 | `hfq_close` 覆盖率 0，只判「列存在」 | 静默退化 |
| 119 个因子报「依赖齐全」 | alpha/builtin 的 `required` 是空元组 | 缺列时一行算不出 |
| 回测好看 | `fetch_delisted_codes` 根本没迁 | 幸存者偏差 |
| 因子完全失真 | 时序算子按 `(code,date)` 排序后按位置写回 date-major 索引 | 值错配到别股 |
| 财报未披露就被当已披露 | `disclosure_deadline` 对非标准报告期静默回退 | 早 31 天 |
| 前端显示字面量 `"NaT"` | `jsonable` 不认 `pd.NaT`（MRO 绕过所有分支） | 无报错线索 |
| `PB` 的 IC 从 +0.27 变 −0.09 | `FUNDAMENTAL_BOUNDS` 被当成取值范围 | 符号反了 |
| 259 处拆股漏修 | `detect_splits` 只认整数比 | 22 只差 >20pp |
| 增量判定永久失效 | `HAVING` 带位置参数 DuckDB 静默返回空集 | 永不更新 |
| 净值低 25% | 部分成交时 `holdings.pop(code)` 丢股 | 无现金补偿 |

## 为什么不迁移三个文件

HISTORY.md 第二部分里标 `[-]`：

* **`factors/formula_kernels.py`**（216 行 numba 内核）：`ops.py` 已用纯 numpy
  实现全部 19 个算子并验证逐位一致，且**去掉 numba 后更快**（IC 计算
  0.54s vs 0.79s）。旧项目的 numba 分支还硬编码不复权价，导致
  「本机跑」与「CI 跑」结论不同 —— 实测 601898/DMA 凭空产生
  **−113.95pp** 的假负超额。
* **`factors/native_backend.py`**（113 行 Rust 探针）：它自己的 docstring
  写着「不进入生产因子链路，目前只用于验证能编译/能 import/缺扩展能降级」。
  重建这个探针没有收益，还会引入「本机无编译器、只静态同步公式、
  从未编译验证」的腐烂路径（旧项目第九十九轮已整体删除过）。
* **`backtest/cerebro_numba.py`**（476 行 numba 撮合引擎）：它的撮合语义已被
  `engine/exchange.py` + `run_timing(lag=0)` 完整覆盖 —— 15 组（5 只 × 3 周期）
  净值 maxdiff **恰好 0.0**，成交笔数也逐笔相同。旧模块自己 docstring 就写着
  「**本模块的类目前没有生产调用者**」，而生产走的是 `run_engine` →
  `run_compatible` → 失败时回退纯 Python 撮合，所以 numba 路径不是收益项，
  是一个「跑得快点但随时可能 TypingError」的分支。

  **`lag=0` 不是猜的**：旧 `cerebro_numba` 的语义是「信号当日开盘成交」，
  对应新引擎的 `lag=0`。写成 `lag=1` 会让首笔交易晚一天（02-21 → 02-22），
  净值差 **1.44**。

## 已知局限

* **`etf_data.hfq_close` 全空**（1691 只，覆盖率 0.0000）。`corr_matrix`
  已加回退 + 告警。**库里的根因仍未修**（需要接 `fund_etf_fund_info_em` 拉全量
  复权价，1691 只 × 100s 太慢）—— 但单标的择时不再依赖它：走
  `data.etf_quote.load_etf_quote` 实时抓取并用新浪权威的 `s`/`u` 字段校正
  折算与分红（见 HISTORY.md 3.6）。
* **ETF 真实市值无数据源**（`outstanding_market` 覆盖率 0）。规模门槛用
  60 日成交额中位数作代理。
* **`min_var` 的 `max_weight` 不是硬约束**：`n·cap < 1` 时上限与「和=1」
  矛盾；即使可行，投影最后的归一化仍会推出 0.1058（超上限 5.8%）。
  严格解需带约束 QP，旧项目也没做，**这里不改**（改会让所有历史权重变化）。
* **分组回测的浮点末位差 5.9e-08**：`GroupEngine` 把开/收盘价存成
  **float32**（383 万行内存减半），旧项目用 float64。相对差 2e-8 ≈ float32
  eps，是预期内的；要逐位一致需改回 float64，代价是内存翻倍。
  （注意：这与上面第 34 条的 `round(3)` 不是同一回事 —— 那条是
  **timing 引擎**的价格精度，已修；这条是 **GroupEngine** 的矩阵 dtype，
  旧项目自己也是 float32，所以两边一致、不需要修。）
* **回测复权价默认 `True`**：引擎不建模股息，用不复权价会系统性低估
  40+ pp（601898 +91.33% vs +152.8%）。

## 环境

```bash
export PYTHONIOENCODING=utf-8      # Windows 控制台必须
python -m pytest                    # 2,055 passed（默认跳过 network）
python -m pytest -m network         # 跑需要真实网络的测试
python -m ruff check . && python -m black --check .
```

* Python 3.13，DuckDB，pandas 3.x
* 真实库：`stocks_data` 7,578,998 行 / 2392 只 / 8417 天（1990-12-19 ~ 2026-11-03）；
  `etf_data` 1,525,993 行 / 1691 只
* **Windows 下 `$tmp` 在 bash heredoc 里会展开成空** → 脚本用 `write` 工具落盘再跑

## 旧项目已删除

`<code_root>/quant/quant_code` 于 2026-11-09 删除（186 个 .py / 61,260 行 / 242 commits）。
删前四件事：**搬数据**（`bench/` 8 基准 + 股票池 parquet）、**冻基线**（旧实现确定性输出
→ `tests/baseline/` 1.4 MB，新测试靠它证明逐位一致）、**归档历史**（git bundle 242 commits
/ 11 MB → `archives/legacy_quant_code.bundle`，已验证可恢复）、**归档测试**（75 文件 /
1,272 测试 → `docs/legacy_tests.tar.gz`）。

**决定性验证**：`PYTHONPATH` 只含本项目时（旧项目不可导入），**1,760 passed**。

### 为什么删除旧项目这一套更省 · 还留了什么

原 6 个测试用 `importorskip("quant_code.*")` 做真实逐位对比；删旧项目后会自动 skip
而非失败，等于悄悄丢掉「新项目逐位一致」的验证。基线改放 `tests/baseline/*.npz`，
旧项目真实输出被冻结，不依赖任何 checkout 即可复现（101 alpha × 2 seed / IC × 3 /
31 中间指标 × 3 / Bonferroni+Holm+BHY / 40 绩效指标 × 3 / hs300 趋势退出锚点）。
`HISTORY.md` 第一部分保留旧项目 360 行压缩出的硬规则（价格精度、未来函数、
涨跌停量纲、分组选择偏差、JSON NaN 等，仍生效）；规则原文与逐轮历史已删，
但可由 `git clone ../archives/legacy_quant_code.bundle` 完整恢复。

