# quant1 —— 面向对象重写的量化研究框架

**新建目录，不改动旧项目 `quant_code/`。** 两者共用同一个 DuckDB
（`<code_root>/quant/data/quant_data.duckdb`），新项目**不重新下载数据**。

| 指标 | 数值 |
|---|---|
| 迁移进度 | **88 / 109 个文件**（另 **3 个**有意删除），约 34,913 / 36,158 行（**96.6%**） |
| 代码规模 | 88 个文件 / 38,468 行（不含测试；测试 54 个文件 / 20,179 行） |
| 测试 | **2,005 passed** + 15 network（`pytest -m network` 单独跑） |
| 质量门 | ruff（`E,F,W,I,UP,B`）+ black，line-length 150，全绿 |

进度明细与逐文件状态见 **[`MIGRATION.md`](MIGRATION.md)**。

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
│   ├── library.py        33 个基础因子（表达式化）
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
│   ├── runner.py         注册表 + 回测流水线 + 参数网格
│   ├── manifest.py       运行清单（git / 参数 / 数据区间 / 指标 / 产物 / 容量 / 成本假设）
│   ├── multi.py          批量扫描（横向/纵向，按需并行）
│   └── examples.py       CLI 单次回测
├── scripts/
│   ├── screen.py         粗筛 IC / 补缺 / 清理 / 导出（4 脚本合并）
│   ├── value_filter.py   价值过滤 + 多因子对比实验
│   ├── etf.py            ETF 六类组合（回测/风险平价/仓位/聚类）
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

### 4.2 主目标：**A 股 20% + 纳指 + 杠杆 1.2**，双窗口三指标全胜

前十轮只在成本侧与因子侧做功，补不上那 11pp —— 不是选股不行，是**在解错
的那道题上做功**（硬规则本就把「A 股选股跑赢 A 股指数」与「组合层超越纳指」
分开写）。完整推导见 **[`docs/portfolio_target.md`](docs/portfolio_target.md)**。

**① 选股按相对收益重测**（`scripts/composite_vs_ashare.py`）：超额年化
2016-2025 **+4.28pp** / 2020-2025 **+12.17pp**，超额夏普 **+0.190** / **+0.596**。
**双窗口同号，选股有效**；输给纳指的是 **A 股 beta**（3.32%/1.73% vs
18.85%/19.06%），是市场选择问题。

**② 资产配置**（`scripts/portfolio_ndx.py`）：A 股 25% + 纳指 75%，夏普
0.738/0.731 vs 0.724/0.630、回撤 −24.6%/−24.2% vs −31.1% ——
**夏普与回撤双窗口都赢，年化都输**（稀释是结构性的）。

**③ 杠杆补年化**（`scripts/portfolio_leverage.py`，融资成本按
`(L−1)·rf/244` 逐日扣，rf=2% 是最乐观假设）：

| 窗口 | A 股 20% + 杠杆 1.2 | 纳指 | 结果 |
|---|---|---|---|
| 2016-2025 | 年化 **19.06%** / 夏普 **0.725** / 回撤 **−30.47%** | 18.40% / 0.724 / −31.10% | **三指标全胜** |
| 2020-2025 | 年化 **20.24%** / 夏普 **0.692** / 回撤 **−30.10%** | 18.20% / 0.630 / −31.10% | **三指标全胜** |

A 股 20%~35% × 杠杆 1.2~1.3 是**整片**达标区域。但**胜在边际**：2016-2025
夏普只高 **0.001**（`test_sharpe_margin_is_thin_early_window` 锁住，禁止写成
「稳健跑赢」）。三个约束：**容量**（513100 日均 2.48 亿，10 亿组合的纳指腿
= 当日 3 倍，建不了仓，有效规模千万级）；**有效区间**（513100 止于
2025-08-01，`ffill` 会把纳指腿冻结成零收益、让组合 75% 变现金，**年化静默
偏低 0.5pp 且不报错**）；**杠杆按比例放大回撤**是恒等式，「年化更高」单独不算证据。

另：**最高分位反而最差**（2020-2025 group_5 7.80% vs group_4 15.31%），
代表分位取 group_4；分组单调性真实存在（2016-2025 五组 −2.27% / 10.14% /
13.81% / 15.31% / 7.80%，中间三组单调）。

### 4.3 容量、价格口径与运行清单

细节见 **[`docs/capacity_and_pricing.md`](docs/capacity_and_pricing.md)**：

* **容量**：成交记录解析外推 `drag(C) ∝ C²`。601898/双均线/5 万上限约
  **576 万**；`base_capital` **必须**与成交同源，混用让结论差 **90 倍**。
* **价格口径**：成交用不复权 `open`、估值用复权 `hfq_close` 并以**买入日
  因子**折算。混用它会让 000001 上放大 154 倍（100 万 → 2280 万 nav）。
  8 只蓝筹 5 年：复权 803,221 vs 不复权 693,385（差 **15.8%**），后者与
  旧行为逐位一致。内部用「调整后股数」表示持仓，分批与部分成交自动正确。
* **运行清单**：v2 新增 `execution`（初始资金 + 成本假设）与 `capacity`；
  指纹对 1e-6 的净值变化也敏感。

### 5. 绩效口径：写死，不给选项

* 夏普**一律**扣无风险利率（旧项目有 rf=0 与 rf=2% 两个版本，同一策略
  出现过 0.931 / 0.838 两个夏普）
* 年化基数**统一 244**（`quant1/config.TRADING_DAYS_PER_YEAR`）。旧项目
  252/243/244 并存，同一份净值换个入口夏普就差 1.6%
* CAGR **必须**按实际天数年化（旧项目把序列每个点当一天，5 个点的净值
  序列算出夏普 3.98）
* 调仓点 `nav` 是**现金 + 持仓市值**，不是建仓后的残余现金（后者接近 0，
  看起来像净值归零）
* `safe_ratio` 按**相对量级**判退化，返回 `nan` 而不是把噪声除法结果当指标

### 6. 信号是「穿越事件」，不是「持仓状态」

策略层输出 `buy`/`sell` 布尔事件列，由 `events_to_position` 累积成
`signal`（0/1）。写成 `buy = (state == 1)` 会让整段上涨行情**每根 bar 都报
一次买入**（旧项目某策略 1420 个 buy 里只有 122 个是真交叉）。

累积规则是 `clamp(state + buy − sell, 0, 1)`，**不是** `cumsum 相减`——
后者在首根就有孤立卖点时从 −1 起步，55 次买入都推不回正数，实测
**整段零成交**。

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

## 迁移中发现并修复的 bug

旧项目也存在其中大部分。按严重度排列：

| # | 问题 | 后果 |
|---|---|---|
| 1 | `run_timing` 默认 `lag=1` 对经典策略是错的（应为 `lag=0`） | 每笔成交晚一天，年化 2.68% → 4.23% |
| 2 | 事件→状态用 `cumsum 相减` | 首根有孤立卖点时**整段零成交** |
| 3 | `size_order` 硬编码 `×0.98` 与 `cash_usage=0.98` 乘两次 | 实际只用 96% 现金 |
| 4 | `CostProfile.min_commission` 漏传（默认 0=免五） | 小资金回测偏乐观 1.96pp |
| 5 | `etf_data.hfq_close` 覆盖率 **0.0000**，旧 `corr_matrix` 只判「列存在」 | 相关性全 NaN → 聚类静默退化成空表 |
| 6 | MACD 策略输出的 `signal` 列与引擎信号列同名 | merge 后 `KeyError: 'signal'` |
| 7 | BOLL/MACD 指标没再 `shift(1)` | 当根价格参与自己的均值/标准差，判据自我强化 |
| 8 | `rank_average` 加 NaN 掩码 | 改变了秩的计算基数，60 组里 12 组不一致 |
| 9 | `ts_argmax` 是距今天数不是 1-based | 差整整一个窗口长度 |
| 10 | `decay_linear` 提前归一化权重 | 3.3e-16 → 0.04，影响 8 个 alpha |
| 11 | `signed_power` 溢出 inf | Alpha#84 指数 ±6800 → 308 个 inf → rank 分位 1.0188 > 1 |
| 12 | `_UnaryOp` 没有 `to_string` | 因子 describe 显示 `<_UnaryOp>` |
| 13 | `ALIASES` 按编号映射 | 因子库换掉后 `ROE` → `boll_down20` |
| 14 | `nav_normalized` 除以首日净值 | 应除以初始资金，否则抹掉首日真实信息 |
| 15 | `spread()` 用 `returns[max(returns)]` | 取键最大不是值最大，符号相反 |
| 16 | V8 主线程实例析构挂死 | 退出码 124；`atexit.register` 是必须的 |
| 17 | 新浪日期带 UTC 时区 | `Invalid comparison` |
| 18 | 股本 join+ffill 整列 NaN | 首日早于/晚于 K 线首日都补不全 |
| 19 | 「全空即分类标签」丢指标 | 600519 商誉 104 期全空 → 指标数 81→80 且不报错 |
| 20 | `price_limits` 把除权当脏数据 | 111 处里 107 处是正常送股 |
| 21 | `price_limits` 跨断层算单日涨跌 | 002898 停牌 2000+ 天 → −95.78% |
| 22 | `HAVING` 带位置参数 DuckDB 静默返回空集 | 增量判定永久失效 |
| 23 | `cash_usage` 被静默抵消 | 0.5 仓位实测买 98% |
| 24 | `FUNDAMENTAL_BOUNDS` 被当成「合法取值范围」而不是「选股风格门槛」 | 按宽区间重写后 `PB` 的 IC 从 +0.27 变 −0.09，**符号反了** |
| 25 | `classify_alpha` 的 `stddev` 规则排在 `adv+volume`/`vwap`/`ts_argmax` 之前 | 4 个 alpha 类别判错（`Alpha#1` 通道→波动等） |
| 26 | `classify_alpha` 只认 `indneutralize`，不认项目内的 `_ind(` 简写 | 22 个行业中性 alpha 被判成「量价」/「动量」 |
| 27 | alpha 与 builtin 的 `required` 是空元组 | 依赖体检把全部 119 个因子报成「依赖齐全」，实际缺列时一行算不出来 |
| 28 | `_score_frame` 在已排序结果上再 `sort_values` | 快速排序不稳定，打乱并列行序 → 净值差 1.19e-07 且随调仓累积 |
| 29 | `lot_sizes_for_budget` 用「扣掉已分配后的余额」分配 | 与旧项目的「每轮重新分整笔」不同：某只 3200 股变 3100 |
| 30 | `detect_splits` 只用「比值落在整数比上」判折算 | **123 只标的 259 处漏修**，22 只累计收益差 >20pp（`159300` 虚高 317.8pp） |
| 31 | `cagr` 用 `nav[-1] - 1.0` 而不是 `nav[-1]/nav[0]` | 起点非 1.0 时错得离谱：513100 收盘价序列 **61.75% vs 15.56%**（差 46.2pp） |
| 32 | `scatter_groupby_rolling` 位置层是 object 数组时直接索引 | `IndexError: arrays used as indices must be of integer type`，看不出是索引类型问题 |
| 33 | `disclosure_deadline` 对非标准报告期静默回退到「+4 个月」 | `2024-11-30 + 4 月` 得 `2025-03-30`，比真年报截止日早 31 天，**财报未披露就被当已披露** |
| 34 | 价格列漏了 `astype(float).round(3)` | 库里价格是 DuckDB **FLOAT**，`5.31` 读出来是 `5.309999942779541`。旧项目三个引擎都有这步 → 净值差 **3.72e-07**，补上后 maxdiff 恰好 **0.0** |
| 35 | `standardize_columns` 把 `open` 与 `hfq_open` **都**映射成 `open` | 宽表两列同名 → `ValueError: Cannot set a DataFrame with multiple columns`，报错指向指标赋值、根因在列名映射。修后 33 列指标 maxdiff **0.0** |
| 36 | `jsonable` 不认 `pd.NaT` | `NaT` 的 MRO 是 `NaTType → datetime.datetime`，绕过所有分支落到 `str(value)` → 前端显示字面量 `"NaT"`，无报错线索 |
| 37 | `fetch_delisted_codes` **根本没迁** | 退市股不在当日代码池但**历史上有行情**，缺了就是幸存者偏差 —— 不报错，只会让回测好看 |
| 38 | 退市名单空串码经 `zfill(6)` 变成 `"000000"` | 能通过「6 位数字」检查，变成一个假的退市股。改为先判非空且是数字再补零 |
| 39 | `period=0` 直接进 `rolling(0)` | pandas 静默返回全 NaN，`dropna` 清空整表 → 表现为「信号表空」，与「样本不足」现象一样。新增 `_require_period()` 覆盖 4 个策略 |
| 40 | 时序算子按 `(code,date)` 排序后按位置写回原索引 | `DataView` 是 **date-major**，滚动值会错配到别的股票/日期，**不报错但因子完全失真**。改为保留 `_pos` 还原原始行序，并加 date-major 回归测试 |
| 41 | `WalkForwardEngine.nav` 写的是建仓后的**残余现金** | 建仓后现金≈0，净值曲线看起来像归零。改为每次调仓日「现金 + 持仓收盘市值」 |
| 42 | 年化基数 252 / 243 / 244 三处并存 | 同一策略换个入口夏普差 1.6%，且无法归因。统一到 `config.TRADING_DAYS_PER_YEAR = 244`，加跨模块一致性测试 |
| 43 | `WalkForwardEngine` 用**不复权价成交、复权价估值** | 股数按真实报价买入，市值却按 `hfq_close` 计。实测 000001 复权因子 154 倍 → 100 万本金跑出 **2280 万 nav**；`daily_nav` 因首日归一化恰好掩盖。改为成交不复权 / 估值复权并以**买入日因子**折算，卖出兑现持有期收益 |
| 44 | `daily_nav` 在首次调仓日之前用**未来持仓**估值 | 首个区间从 `all_dates[0]` 起算，却已持有 6 个月后才买入的股票，是标准前视。改为 `before_first` 填 `initial_cash` 并去掉首日归一化，使 `nav`/`daily_nav` 调仓日逐点相等 |

## 为什么不迁移三个文件

MIGRATION.md 里标 `[-]`：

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
  已加回退 + 告警，但**根因未修**——需要接 `fund_etf_fund_info_em` 拉全量
  复权价（1691 只 × 100s 太慢，待做）。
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
python -m pytest                    # 2,005 passed（默认跳过 network）
python -m pytest -m network         # 跑需要真实网络的测试
python -m ruff check . && python -m black --check .
```

* Python 3.13，DuckDB，pandas 3.x
* 真实库：`stocks_data` 7,578,998 行 / 2392 只 / 8417 天（1990-12-19 ~ 2026-11-03）；
  `etf_data` 1,525,993 行 / 1691 只
* **Windows 下 `$tmp` 在 bash heredoc 里会展开成空** → 脚本用 `write` 工具落盘再跑

## 旧项目已删除

`<code_root>/quant/quant_code` 于 2026-11-09 删除（186 个 .py / 61,260 行 / 242 commits）。

**删除前做的四件事**：

| 事项 | 结果 |
|---|---|
| 搬迁数据资产 | `bench/`（8 个基准）→ 本项目 `bench/`；股票池 parquet → `pools/` |
| **冻结基线** | 旧实现在确定性数据上的真实输出 → `tests/baseline/`（1.4 MB），新测试靠它证明「逐位一致」 |
| 归档历史 | 完整 git bundle（242 commits / 11 MB）→ `archives/legacy_quant_code.bundle`，已验证可恢复 |
| 归档测试 | 75 个测试文件 / 1,272 个测试 → `docs/legacy_tests.tar.gz`（351 KB） + 基线生成器 `tests/baseline/_generate.py` |

**决定性验证**：`PYTHONPATH` 只含本项目时（旧项目不可导入），**1,760 passed**。

### 为什么「冻结基线」这一步不能省

原来有 6 处测试用 `importorskip("quant_code.*")` 调旧实现做逐位比对。删掉旧项目
后它们会**自动 skip** —— 不失败，但「与旧项目逐位一致」这个证明链就永久断了。
改成读 `tests/baseline/*.npz`（旧项目的实际输出）后：测试仍然**真跑**，任何人
checkout 都能复现。覆盖：101 alpha × 2 seed / IC 序列 × 3 / 31 列技术指标 × 3 /
Bonferroni+Holm+BHY / 40 个绩效指标 × 3 / hs300 趋势退出锚点。

### 还留了什么

* `docs/AGENT.md` —— 从旧项目 360 行规则里提炼的**硬规则与领域陷阱**
  （价格精度、未来函数、涨跌停量纲、分组选择偏差、JSON NaN……）。
* `docs/legacy/AGENT_quant_code.md` —— 旧规则原文。
