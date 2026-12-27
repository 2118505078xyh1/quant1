# HISTORY —— 硬规则、迁移记录与决策推导

**全项目只有两个 Markdown**：`README.md` 写「现在是什么、怎么用」，本文件写
「为什么是这样、踩过什么坑」。两者都受 `tests/test_repo_hygiene.py` 的行数上限
与「无第三个 `.md`」规则约束。

本文件合并了原先散落在 8 个文件里的内容，每节标注原始来源：

| 原始文件 | 并入哪一节 |
|---|---|
| `MIGRATION.md` | 第二部分：迁移 |
| `docs/AGENT.md` | 第一部分：硬规则 |
| `docs/portfolio_target.md` | 3.1 主目标与组合层 |
| `docs/fifty_thousand_etf.md` | 3.2 5 万本金 · 无杠杆 · ETF |
| `docs/capacity_and_pricing.md` | 3.3 容量、价格口径、运行清单 |
| `docs/factor_count_and_price_basis.md` | 3.4 + 3.5 因子层与 ETF 价格口径 |
| `docs/factor_unification.md` | 3.4 因子层 |
| `docs/factor_modules_structure.md` | 3.4 因子层 |

`docs/legacy/` 下的两份旧项目原文（`AGENT_quant_code.md` / `strategy-library.md`）
已删除，但**没有丢**：完整历史在 `../archives/legacy_quant_code.bundle`
（242 commits / 11 MB，已验证可 clone，`AGENT.md` / `README.md` /
`docs/history*.md` / `docs/strategy-library.md` 都在里面）。
`docs/legacy_tests.tar.gz`（75 个旧测试文件）保留，它是二进制不是 md。

## 索引

* [第一部分：仍然生效的硬规则](#第一部分仍然生效的硬规则)
* [第二部分：迁移记录](#第二部分迁移记录)
* [第三部分：决策推导与实测数字](#第三部分决策推导与实测数字)
  * [3.1 主目标与组合层](#31-主目标与组合层从-a-股选股到超越纳指)
  * [3.2 5 万本金 · 无杠杆 · ETF](#32-5-万本金--无杠杆--etf-路线)
  * [3.3 容量、价格口径与运行清单](#33-容量价格口径与运行清单)
  * [3.4 因子层：160 个、三种表示、为什么不合并](#34-因子层160-个三种表示为什么不合并)
  * [3.5 ETF 价格口径：修拆股、不修分红](#35-etf-价格口径修拆股不修分红)
  * [3.6 ETF 择时层：公司行为校正已补上](#36-etf-择时层公司行为校正已补上2026-11-11)
  * [3.7 风险覆盖层（时序）：波动率目标 + 渐进回撤降仓](#37-风险覆盖层时序波动率目标--渐进回撤降仓2026-12-27)
* [第四部分：迁移中发现并修复的 bug](#第四部分迁移中发现并修复的-bug)

---

# 第一部分：仍然生效的硬规则

> 来源：`docs/AGENT.md`（提炼自旧项目 360 行 `AGENT.md`，只保留仍然有效的规则）。

## 1. 项目目标

**主目标**：组合（含全球资产）在**夏普 / 年化 / 最大回撤**上超越纳指。
A 股多因子选股负责**跑赢指数**（相对收益）。

**验收协议**：改动任何策略/因子结果后必重新对照。

* **不准挑窗口**：必须同时报 2016-2025 AND 2020-2025，两者同号才算数。
* **任何进入文档的数字必须能追溯到一次真实运行**。
* **越极端越好**的结果先过容量检查（衰减 <20% 可用，>50% 是流动性幻觉）。

## 2. 交付门禁

每次提交前四项全绿：

```bash
ruff check quant1 tests
black -q quant1 tests
python -m pytest tests/          # 2,055 passed
python -m pytest -m network      # 需要真实网络的（默认跳过）
```

**数值口径改动必须补 pytest 数值断言** —— 不能只靠「看起来对」。

## 3. 迁移与一致性

* **迁移是重写不是复制**：每个文件都要问「旧实现有什么坑，新实现怎么避免」。
* **数字一致性是删除前提**：计算模块必须复现旧项目数字。旧项目已删除，
  证据冻结在 `tests/baseline/`（旧实现的真实输出）+ `tests/test_against_baseline.py`。
* **判死代码必须逐个实证**，三条**同时**满足才可删：无 import 引用、
  无 `__main__` 入口价值、有可替代实现。仅凭文件名猜测不可接受。

## 4. 领域陷阱（踩过的坑，勿重犯）

### 价格与数据

| 陷阱 | 后果 |
|---|---|
| 库价格是 DuckDB `FLOAT`（float32） | `5.31` 读出来是 `5.309999942779541`。旧项目三个引擎都做 `astype(float).round(3)`，漏了净值差 3.72e-07。见 `price_basis.PRICE_ROUND_NDIGITS` |
| 价格列同名冲突 | 宽表同时有 `open` 与 `hfq_open`。两遍扫描：原始列优先，复权列仅回退 |
| 涨跌停判定必须用**原始价** | 复权价量纲不同，`open >= high` 几乎恒真 → 46 万格全判成涨停（正确答案 1 千格） |
| `cagr` 用 `nav[-1] - 1.0` | 隐含「起点恰好 1.0」。513100 实测 61.75% vs 15.56% |
| ETF 份额折算 | A 股 ETF 单日最多 20%，超 25% 必是份额调整。只用「比值落在整数比上」判会漏掉 1:11.74 这类 |
| `disclosure_deadline` 静默回退 | `2024-11-30 + 4月` 得 `2025-03-30`（11-31 不存在触发月末调整），比真年报截止日早 31 天 |
| DuckDB NaN ≠ NULL | `ORDER BY x DESC` 把 NaN 排最前，`NULLS LAST` 无效 → 写库浮点必须过 `say_finite()` |

### 信号与时序

| 陷阱 | 后果 |
|---|---|
| **未来函数** | 用当根 `close` 算指标、当根成交。本项目统一建在 `pre_close = close.shift(1)` 上。旧项目某策略不加 lag 是 28.52%/1.493，加 lag 后 10.86%/0.549 |
| `lag` 必须显式 | `run_timing` 默认 `lag=1`；旧 `cerebro_numba` 语义对应 `lag=0`。差一个 lag，净值差 144% |
| `apply_position(lag=1)` | 「好得不像话」时先查 lag |
| 信号是**事件**不是状态 | 写成状态会让 `buy.cumsum()` 每次重复加仓。判据：买点数应远小于 bar 数 |
| warmup 必须裁掉 | 留「指标 NaN 但信号 False」的行，下游分不清「还没算出来」和「算了没触发」 |

### 仓位与回测

| 陷阱 | 后果 |
|---|---|
| `VolumeTarget` 只在目标波动**低于**实际波动时生效 | 纳指+黄金实际波动 13.4%，目标 20% 会让公式恒 >1 被上限夹住，机制完全空转 |
| 趋势择时是**双重伤害**（除 A 股指数） | 美股标普500 夏普 0.710 → 0.501（−0.209）。`TREND_ALLOWED_MARKETS = ("a_share_index",)` 硬守卫 |
| 回撤止损最差 | `回撤>15% 清仓` 最终最大回撤 **50.0%**，比不择时的 28.6% 更差 —— 它在低位清仓后完全踏空 |
| 永久降仓是纯亏 | 100% → 80% 仓，回撤只少 0.7pp，年化少 1.64pp |
| 固定预算 vs 动态预算 | 固定 `total/n_hold` 时每只都花掉 budget，加佣金后最后几只买不起。实测建仓后剩 24% 现金 |
| `turnover()` 返回二维表 | `turn.sum().sum()` 会把所有组相加，实测把 6.44x 算成 24.70x。只取 `best_group` 那一列 |
| 分组必须用 `best_group=4`（或 3），**绝不能用 5** | 2016-2025 group_5 是第 4，2020-2025 是**最差**组。全区间单调性是被 1994-2015 拉直的 |
| 「最优组贡献随分组数单调放大」是选择偏差 signature | n_groups 5/10/20 → 0.65/0.87/1.63pp，但前后段最优组完全不同。判据看**跨子样本同一组** |

### 因子与统计

| 陷阱 | 后果 |
|---|---|
| `FUNDAMENTAL_BOUNDS` 是**选股风格门槛**，不是「合法取值范围」 | 按宽区间重写后 `PB` 的 IC 从 +0.27 变 −0.09，符号反了 |
| 短样本年化虚高 | `annualize(1.0, 0.34) = 6.68`（+668%）。A 股回测最长 35 年，纳指只有 11.9 年 → 必须有「公平对照」子集 |
| 汇总用**中位数**不用均值 | 年化右尾极长，均值被少数极端值主导 |
| 秩空间合成而非原值 | 各因子量纲差 1e9 量级，直接加权会被重尾因子主导 |
| `_div` 必须支持标量分母 | 只写 `denominator.where(...)` → 传标量直接 `AttributeError` |
| CAPM alpha 必须来自回归 | 纯 1.5× 杠杆组合：回归 alpha +0.93%，朴素相减 −9.43% |

### Web 与序列化

| 陷阱 | 后果 |
|---|---|
| **NaN 必须变 `null`** | `json.dumps(nan)` 产出 `NaN` 不是合法 JSON，`JSON.parse` 直接抛错 |
| `pd.NaT` 要显式判 | 它不是 `pd.Timestamp` 实例（MRO 是 `NaTType → datetime.datetime`），落到 `str(value)` 变字面量 `"NaT"` |
| `status` 必须最后赋值 | 观察方看到 `failed` 会立刻读 `error`，若还是空的就得到「失败了但没有原因」 |
| `BaseException` 也要兜住 | `KeyboardInterrupt` 穿出 `except Exception` 会让任务永远停在 `running` |
| 长序列抽稀**保留末点** | 末点是「现在净值多少」的答案 |
| 全市场/IC 只能串行 | 单次峰值数 GB，`HEAVY_KINDS` 独立单线程池 |
| `defaults` 必须来自 `DEFAULT_PARAMS` | 前端按参数名猜默认值，把布林带 `mult` 填成 20 → 带宽 20 倍标准差，永不触发且不报错 |

### 依赖与环境

| 陷阱 | 后果 |
|---|---|
| 可选依赖**禁止模块级 import** | CI 只装 `[dev]`，模块级导入让测试在**收集阶段**就 ImportError。改用到时才导入 + `raise ... from exc` |
| `web` 是可选依赖 | 计算层不该依赖 fastapi/uvicorn。测试用 `pytest.importorskip` |
| 本机 `chcp` = 936（GBK） | bash 子进程须 `export PYTHONIOENCODING=utf-8` |
| heredoc 陷阱 | Python 代码含 `\n` 会被 shell 吃掉转义 → 改用 `write`/`edit` |
| 写 `\x00` 到 .py 会变二进制 | 用 `@@SEEN@@` 之类占位符 |

## 5. 文档约束

* **全项目只允许两个 Markdown**：`README.md`（≤500 行）与 `HISTORY.md`（≤2000 行）。
  其余 `.md` 一律并入这两个，**不新建**。`docs/` 下只放二进制归档
  （`legacy_tests.tar.gz`）。
* `tests/test_repo_hygiene.py` 锁住：行数、全仓 md 数量、`[x]`/`[-]` 标记、
  无 `[ ]` 待办、无 `__pycache__` 入库。
* 文档里的数字必须能追溯到一次真实运行。

## 6. 测试约定

* 临时库放项目盘 `.pytest_db_cache/`（不要用系统 temp）。
* **mock 签名必须匹配关键字调用**（`def f(code=None, **_kw)`），否则
  `TypeError` 被 `except` 吞掉 → 静默返回空。
* AST 断言用 `ast.parse`。
* 需要真实网络的标 `@pytest.mark.network`（默认跳过）。
* 对照基线在 `tests/baseline/`，用 `python tests/baseline/_generate.py` 重新生成
  （需要旧项目；已完成迁移后不再需要）。

---

# 第二部分：迁移记录

> 来源：`MIGRATION.md`。目标：旧项目 109 个文件 / 36,158 行 / 571 个 API
> **全部在新项目实现**，完成后删除旧项目。每完成一项打 `[x]`，并标注新项目文件名。

## 状态图例

- `[ ]` 未开始
- `[~]` 进行中
- `[x]` 已完成且有测试
- `[-]` 有意不迁

---

## 第一批：数据层基础（`quant1/data/`）

| 状态 | 旧文件 | 行数 | 新文件 | 说明 |
|---|---|---|---|---|
| `[x]` | `database.py`(原 duckdb_database) | 598 | `data/database.py` | 连接复用、路径、表操作 |
| `[x]` | `http_client.py` | 215 | `data/http.py` | 重试 + 明确异常 |
| `[x]` | `market_clock.py` | 237 | `data/clock.py` | 交易日历实例化 + 纯函数闸门 |
| `[x]` | `db_utils.py` | 85 | `data/database.py` | scalar/required_scalar/row_count |
| `[x]` | `get_alldata_from_db.py` | 89 | `data/database.py` | load_frame/load_wide/merge_frames_by_code |
| `[x]` | `dayan.py` schema | — | `data/schema.py` | 表结构集中定义 + 增量加列 |

## 第二批：数据抓取（`quant1/data/fetch/`）

| 状态 | 旧文件 | 行数 | 新文件 | 说明 |
|---|---|---|---|---|
| `[x]` | `stock_a_sina.py` | 475 | `fetch/sina_stock.py` | 个股日线 |
| `[x]` | `JavaScript_sina.py` | 446 | `data/_sina_js.py` | V8 解码 + atexit 释放 |
| `[x]` | `finance_sina.py` | 154 | `data/finance.py` | 三大报表 + 关键指标 |
| `[x]` | `finance_ths.py` | 251 | `data/finance.py` | 同花顺主要指标 |
| `[x]` | `download_finance.py` | 270 | `data/finance.py` | 解析逻辑（调度待迁移） |
| `[x]` | `get_code.py` | 460 | `data/codes.py` | 代码池 + 完整交易日判据 |
| `[x]` | `delisted.py` | 307 | `data/codes.py` | DelistedInfo/DelistedPool |
| `[x]` | `fetch_industry.py` | 334 | `data/industry.py` | 行业抓取 + 稳定编号 |
| `[x]` | `industry_sectors.py` | 474 | `data/sectors.py` | 20 类归并规则 |
| `[x]` | `update_etf.py` | 296 | `data/etf.py` | ETF 抓取 + 覆盖率 |
| `[x]` | `update_all.py` | 835 | `data/pipeline.py` | 行情增量 + 大表 + 库重建 |
| `[x]` | `update_finance.py` | 795 | `data/finance_pipeline.py` | 财务增量 + 分区落盘 |

## 第三批：数据维护（`quant1/data/`）

| 状态 | 旧文件 | 行数 | 新文件 | 说明 |
|---|---|---|---|---|
| `[x]` | `integrity.py` | 633 | `data/integrity.py` | 7 项完整性守卫 |
| `[x]` | `freshness.py` | 383 | `data/freshness.py` | 新鲜度快照 |
| `[x]` | `compact_history.py` | 321 | `data/compact.py` | 裁剪 + 空间回收 |
| `[x]` | `compact_stocks_table.py` | 167 | `data/compact.py` | optimize() |
| `[x]` | `create_big_table.py` | 513 | `data/big_table.py` | 宽表 + PIT + 增量 |
| `[x]` | `rebuild_database.py` | 116 | `data/pipeline.py` | 重建库（并入管线） |
| `[x]` | `stock_screen.py` | 441 | `data/screen.py` | 粗筛池（逐日滚动 + 确定性 tie-breaker） |

## 第四批：回测引擎（`quant1/backtest/`）

| 状态 | 旧文件 | 行数 | 新文件 | 说明 |
|---|---|---|---|---|
| `[x]` | `cerebro.py` 部分 | 525 | `engine/exchange.py` | 撮合（已重写并增强） |
| `[x]` | `cerebro.py` 部分 | — | `engine/sizing.py` | 仓位 |
| `[x]` | `engine.py` | 104 | `backtest/timing.py` | 单标的择时引擎 |
| `[-]` | `cerebro_numba.py` | 476 | — | **有意删除**：numba 加速引擎。撮合语义已被 `engine/exchange.py` + `run_timing(lag=0)` 完整覆盖 —— 15 组（5 只 × 3 周期）nav maxdiff **恰好 0.0** |
| `[x]` | `data_handler.py` | 264 | `factors/indicators.py` | 4 个函数全部已迁（`standardize_columns`/`_div`/`calculate_indicators`/`find_macd_cross`）；33 列指标 maxdiff **0.0** |
| `[x]` | `price_basis.py` | 129 | `backtest/price_basis.py` | 价格基准（唯一口径） |

## 第五批：因子层（`quant1/factors/`）

| 状态 | 旧文件 | 行数 | 新文件 | 说明 |
|---|---|---|---|---|
| `[x]` | `factor_calc.py` 部分 | — | `factors/library.py` | 33 个基础因子（表达式化） |
| `[x]` | `factor_calc.py` 内核 | — | `factors/by_code.py` | 按股票滚动内核（28 项 maxdiff 0） |
| `[x]` | `factor_calc.py` 其余 | 1240 | `factors/calc.py` | 8 基础因子 + 26 zoo（maxdiff 0） |
| `[x]` | `etf_adjust.py` | 262 | `data/price_fix.py` | 份额折算（已增强） |
| `[x]` | `formula_alphas.py` | 981 | `factors/alphas.py` | 101 alpha（公式体数据表） |
| `[x]` | `formula_ops.py` | 434 | `factors/ops.py` | 19 个算子（逐位一致） |
| `[-]` | `formula_kernels.py` | 216 | — | **有意删除**：numba 内核，纯 numpy 更快（见 ops.py） |
| `[x]` | `formula_panel.py` | 201 | `factors/alphas.py` | AlphaPanel |
| `[x]` | `registry.py` | 589 | `factors/registry.py` | 157 因子注册表 |
| `[x]` | `factor_ic.py` | 848 | `factors/ic.py` | IC/IR（全市场逐位一致） |
| `[x]` | `ic_confidence.py` | 227 | `factors/ic_confidence.py` | 移动块自助法（逐位一致） |
| `[x]` | `multiple_testing.py` | 269 | `factors/multiple_testing.py` | Bonferroni/Holm/BHY |
| `[x]` | `cross_section.py` | 404 | `factors/cross_section.py` | 正交化 + 中性化（逐位一致） |
| `[x]` | `factor_store.py` | 1040 | `factors/store.py` | 三张因子表（修 NaN 排序 bug） |
| `[x]` | `factor_dashboard.py` 规格 | — | `factors/dashboard_specs.py` | 元数据/规格（145 个全一致） |
| `[x]` | `factor_dashboard.py` 编排 | 2173 | `factors/dashboard.py` | 取数/造列/IC/相关（maxdiff 0） |
| `[x]` | `factor_dashboard.py` 合成 | — | `factors/composite_backtest.py` | 合成/走前（净值相对差 5.9e-08） |
| `[x]` | `full_market.py` | 598 | `factors/full_market.py` | 编排层（runner 待 dashboard） |
| `[x]` | `group_engine.py` | 813 | `factors/groups.py` | 分组回测（含涨跌停掩码） |
| `[x]` | `portfolio_opt.py` | 338 | `factors/portfolio.py` | 4 种权重方法（逐位一致） |
| `[x]` | `position_sizing.py` | 389 | `engine/sizing.py` | 仓位（含 `trend_exit_position` 硬守卫） |
| `[x]` | `backtest_audit.py` | 276 | `factors/audit.py` | 三道光卡（修 NaN KeyError） |
| `[x]` | `etf_universe.py` | 442 | `factors/universe.py` | ETF 池（修 hfq 全空静默失效） |
| `[-]` | `native_backend.py` | 113 | — | **有意删除**：Rust 探针，未进生产链路 |
| `[x]` | `score_stock.py` | 244 | `factors/stock_score.py` | 基本面打分（逐位一致） |

## 第六批：绩效与指标（`quant1/metrics/`）

| 状态 | 旧文件 | 行数 | 新文件 | 说明 |
|---|---|---|---|---|
| `[x]` | 多个 | — | `metrics/evaluator.py` | 核心指标（已重写） |
| `[x]` | `attribution.py` | 451 | `metrics/attribution.py` | 年度归因 + 滚动窗口，逐位一致 |
| `[x]` | `performance_multi.py` | 462 | `metrics/performance.py` | 全套绩效（逐字段一致） |
| `[x]` | `performance.py` | 94 | `metrics/performance.py` | 合并（旧是转调壳） |
| `[x]` | `safe_math.py` | 70 | `metrics/safe_math.py` | safe_ratio（相对量级保护） |
| `[x]` | `score_strategy.py` | 136 | `metrics/scoring.py` | 策略评分（修 3 个 bug） |
| `[x]` | `strategy_library.py` | 403 | `metrics/strategy_library.py` | 策略库（门槛+尝试计数） |
| `[x]` | `html_report.py` | 88 | `metrics/html_report.py` | HTML 报告（加 DOCTYPE） |
| `[x]` | `plotting.py` | 82 | `metrics/plotting.py` | 绘图（figure 必关） |
| `[x]` | `logs.py` | 82 | `metrics/logs.py` | 交易流水文本（NaN 安全） |
| `[x]` | `to_string.py` | 110 | `metrics/performance.py` | metrics_as_string |

## 第七批：策略（`quant1/strategy/`）

| 状态 | 旧文件 | 行数 | 新文件 | 说明 |
|---|---|---|---|---|
| `[x]` | `SMA_class.py` | 99 | `strategy/classic.py` | SMA（逐位一致） |
| `[x]` | `DMA_class.py` | 92 | `strategy/classic.py` | DMA（逐位一致） |
| `[x]` | `BOLL_class.py` | 101 | `strategy/classic.py` | 布林带（轨道再错一根） |
| `[x]` | `DONCHIAN_class.py` | 97 | `strategy/classic.py` | 唐奇安（逐位一致） |
| `[x]` | `MACD_class.py` | 121 | `strategy/classic.py` | MACD（EMA 再错一根） |
| `[x]` | `runner.py` | 405 | `strategy/runner.py` | 执行器（7/7 策略逐位一致） |
| `[x]` | `signals.py` | 75 | `strategy/classic.py` | prepare_price_frame + breakout_signals |
| `[x]` | `batch_common.py` | 150 | `strategy/runner.py` | 批量共用内核 |
| `[x]` | `eg_alone.py` | 239 | `strategy/examples.py` | CLI 单次回测 |
| `[x]` | `grid_search.py` | 290 | `strategy/runner.py` | 参数网格 |
| `[x]` | `multi_*.py` | 677 | `strategy/multi.py` | 批量扫描（3 模块合并） |

## 第八批：脚本（`quant1/scripts/`）

| 状态 | 旧文件 | 行数 | 新文件 | 说明 |
|---|---|---|---|---|
| `[x]` | `factor_zoo.py` 面板/回测 | 1597 | `factors/zoo.py` | 面板+分位回测+IC（逐位一致） |
| `[x]` | `ic_on_screen.py` | 314 | `scripts/screen.py` | 粗筛 IC（4 脚本合并） |
| `[x]` | `ic_is_oos.py` 核心 | 557 | `metrics/research.py` | IS/OOS + CAPM 归因（逐位一致） |
| `[x]` | `composite_on_screen.py` | 515 | `factors/composite_backtest.py` | 组合回测（并入合成层） |
| `[x]` | `multi_factor_vs_ndx.py` 核心 | 576 | `metrics/research.py` | CAPM 归因（算法逐位一致） |
| `[x]` | `param_sweep.py` | 410 | `scripts/sweep.py` | 参数扫描（22 项对照 + 真库 42 行逐位一致） |
| `[x]` | `weekly_holding_compare.py` | 679 | `scripts/weekly.py` | 周度对比（35 项 + 真库 12 组合） |
| `[x]` | `value_filter_experiment.py` | 318 | `scripts/value_filter.py` | 价值过滤（merge_asof 防前视） |
| `[x]` | `backfill_gap.py` | 222 | `scripts/screen.py` | 补缺（并入 screen） |
| `[x]` | `clean_outputs.py` | 89 | `scripts/screen.py` | 清理（并入 screen） |
| `[x]` | `etf_*.py` | 1430 | `scripts/etf.py` | 6 个脚本合并（60 项对照全一致） |
| `[x]` | `export_strategy_library.py` | 115 | `scripts/screen.py` | 导出（并入 screen） |

## 第九批：Web（`quant1/web/`）

| 状态 | 旧文件 | 行数 | 新文件 | 说明 |
|---|---|---|---|---|
| `[x]` | `server.py` | 445 | `web/server.py` | FastAPI（路由 + 依赖校验） |
| `[x]` | `job_manager.py` | 198 | `web/jobs.py` | 任务管理（修 2 处状态机缺陷） |
| `[x]` | `job_tasks.py` | 305 | `web/tasks.py` | 任务定义（含 6 类 handler） |
| `[x]` | `table_payload.py` | 166 | `web/payload.py` | 表格序列化（44 项逐值一致） |
| `[x]` | `__main__.py` | 62 | `web/__main__.py` | 启动入口 |

## 第十批：工具（顶层）

| 状态 | 旧文件 | 行数 | 新文件 | 说明 |
|---|---|---|---|---|
| `[x]` | `config.py` | 137 | `quant1/config.py` | 配置 + 费率档 |
| `[x]` | `fees.py` | 65 | `quant1/config.py` | commission() |
| `[x]` | `indicators.py` + `data_handler` | 487+175 | `factors/indicators.py` | 31 列指标，与旧版逐值一致 |
| `[x]` | `stock_code.py` | 136 | `quant1/data/codes.py` | 代码标准化 |
| `[x]` | — | — | `quant1/data/index_source.py` | 纳指基准（`^NDX` 指数本身，非 ETF 行情） |
| `[x]` | `path_all.py` | 85 | `paths.py` | 路径（环境变量覆盖） |

---

## 迁移原则

1. **不是复制，是重写**：每个文件都要问「旧实现有什么坑，新实现怎么避免」。
2. **保持数字一致**：涉及计算的模块（因子、IC、绩效）必须有对照测试，
   用同一份数据跑新旧两版，确认数字一致才算完成。
3. **删除的前提**：全部 `[x]` + 对照测试通过 + 旧项目所有测试的等价覆盖。
4. **共用同一个 DuckDB**：新项目不重新下载数据。

## 当前进度

- 已完成：**88 / 109 个文件**（另 **3 个**有意删除）
- 行数：**34,913 / 36,158**（96.6%）
- 测试：**2,055 passed**（`-m 'not network'` 默认口径），15 个网络测试跳过
- 对照测试：见 `tests/test_by_code_calc.py` / `test_dashboard.py` /
  `test_etf.py` / `test_zoo.py` / `test_pipeline.py` 的模块 docstring
  （每组都标了实测差异）
- 新项目实际代码：78 个文件 / 35,000 行（含新增拆分与增强）
- 下一步：无 —— 表格内 **101 行全部结案**（98 行已迁 + 3 行有意删除，
  另 0 行未开始）。分母 109 是历史约定的统计口径（含拆分/合并的投影），
  不代表表格行数。

---

## 附录：旧测试 → 新测试 映射表

**这是删除旧项目的第三个前提**（前两个「全部 `[x]`」「对照测试通过」已达成）。

统计口径：旧项目 **75 个测试文件 / 1,272 个测试**；新项目 **41 个文件 / 1,759 个测试**。
文件不再是 1:1 —— 新项目按模块重组（例如旧的 `test_factors.py` 168 个测试
拆到了 `test_by_code_calc` / `test_dashboard` / `test_ic` / `test_groups` 四个文件）。

### 已逐条核验并补齐的（旧 81 个测试，此前新项目 0 覆盖）

| 旧文件 | 旧数 | 新文件 | 新数 | 说明 |
|---|---|---|---|---|
| `test_http_client.py` + `test_fetch_requests.py` | 21+4 | `test_http.py` | 21 | 重试/退避/session 复用，全部离线可测 |
| `test_delisted.py` | 26 | `test_delisted.py` | 42 | 抓取/缓存/缺口；**补了缺失的 `fetch_delisted_codes`** |
| `test_strategy_signals.py` | 43 | `test_signals.py` | 68 | 无未来函数/warmup/不改输入；**补了参数校验** |

### 映射关系（按旧测试文件 → 新测试文件）

| 旧文件 | 旧数 | 新文件 | 新数 |
|---|---|---|---|
| `test_factors.py` | 168 | `test_by_code_calc` + `test_dashboard` + `test_groups` + `test_ic` | 53+72+40+72 |
| `test_factor_zoo.py` | 46 | `test_zoo.py` | 49 |
| `test_indicators.py` + `test_data_handler.py` | 35+10 | `test_indicators.py` | 44 |
| `test_engine.py` + `test_position_sizing.py` + `test_etf_adjust.py` | 34+17+21 | `test_engine.py` | 51 |
| `test_ic_on_screen.py` + `test_backfill_gap.py` + `test_output_formats.py` + `test_shared_constants.py` | 31+6+6+3 | `test_screen.py` | 41 |
| `test_formula_alphas.py` + `test_numba_rank.py` | 30+8 | `test_alphas.py` | 43 |
| `test_performance_metrics.py` + `test_metrics_to_string.py` + `test_safe_math.py` | 27+7+9 | `test_registry_performance.py` | 74 |
| `test_create_big_table.py` + `test_ttm_vectorized.py` | 26+3 | `test_big_table.py` | 23 |
| `test_factor_research.py` | 26 | `test_cross_section.py` + `test_dashboard.py` | 47+72 |
| `test_portfolio_opt.py` | 25 | `test_portfolio.py` | 42 |
| `test_etf_universe.py` | 23 | `test_universe.py` | 39 |
| `test_market_clock.py` + `test_stock_code.py` + `test_stock_chose.py` + `test_duckdb_*.py` + `test_update_etf.py` + `test_path_all.py` | 22+20+17+18+13+6 | `test_data.py` | 42 |
| `test_batch_scripts.py` | 21 | `test_multi.py` | 25 |
| `test_factor_store.py` | 20 | `test_factor_store.py` | 46 |
| `test_integrity.py` | 20 | `test_integrity.py` | 39 |
| `test_strategy_library.py` + `test_strategy_report.py` | 20+18 | `test_strategy_metrics.py` | 51 |
| `test_update_finance.py` + `test_finance_columns.py` | 20+13 | `test_finance.py` | 27 |
| `test_grid_search.py` + `test_config.py` + `test_fees.py` | 19+15+8 | `test_runner.py` | 52 |
| `test_multiple_testing.py` + `test_ic_confidence.py` + `test_ic_panel_memory.py` | 19+15+10 | `test_ic.py` | 72 |
| `test_full_market.py` + `test_full_market_is.py` + `test_score_stock.py` | 18+16+14 | `test_stock_score_full_market.py` | 49 |
| `test_web_layer.py` + `test_web_entry.py` | 18+6 | `test_web.py` | 49 |
| `test_weekly_holding_compare.py` | 16 | `test_weekly.py` | 42 |
| `test_attribution.py` + `test_plotting_resources.py` | 15+10 | `test_reporting.py` | 37 |
| `test_repo_hygiene.py` | 15 | `test_repo_hygiene.py` | 9 |
| `test_backtest_audit.py` | 14 | `test_audit.py` | 31 |
| `test_freshness.py` + `test_spot_snapshot_freshness.py` | 13+6 | `test_freshness.py` | 21 |
| `test_multi_factor_vs_ndx.py` + `test_ic_is_oos.py` | 12+5 | `test_research.py` | 33 |
| `test_value_filter_experiment.py` | 11 | `test_value_filter.py` | 24 |
| `test_industry.py` | 8 | `test_industry.py` | 34 |
| `test_compact_history.py` | 7 | `test_compact.py` | 18 |
| `test_db_storage.py` | 7 | `test_pipeline.py` | 38 |
| `test_engine_group_memory.py` | 7 | `test_groups.py` | 40 |
| `test_composite_on_screen.py` + `test_factor_dashboard.py` | 4+3 | `test_dashboard.py` | 72 |
| `test_param_sweep.py` | 4 | `test_sweep.py` | 31 |

### 有意不迁（测试对象已删除或不适用）

| 旧文件 | 旧数 | 原因 |
|---|---|---|
| `test_launcher.py` | 17 | 测 `.bat` 启动脚本（CRLF/UTF-8/codepage）。新项目不用 `.bat` 启动 |
| `test_native_backend.py` | 4 | 测 Rust 探针，该模块已标 `[-]` 有意删除 |
| `test_isolation.py` | 4 | 测「每个测试文件单独跑都过」。新项目无此约束 |
| `test_requirements.py` | 11 | 测 requirements.txt 与 pyproject 一致。新项目只有 pyproject |
| `test_packaging.py` | 8 | 测包声明与磁盘一致。新项目 `pyproject` 的 `packages.find` 已够 |
| `test_docs_consistency.py` | 3 | 测文档不硬编码测试数。新项目的 `test_repo_hygiene` 已锁行数 |

### 尚未逐条核验的部分（诚实记录）

上表给出的是**文件级映射 + 测试数量对比**，不是逐条断言的等价性证明。
已完成逐条核验的是「已逐条核验并补齐的」那三块（旧 81 个测试）。

其余领域的判定依据是：新测试数量 ≥ 旧测试数量，且模块 docstring 记录了
对照实测数字（逐位一致 / maxdiff 0）。这比「什么都没查」强，但**不等于**
每条旧断言都在新测试里有对应。

**要完全确认需做的事**：对每个映射对，抽取旧测试的断言逐条核对新测试。
按当前 1,272 vs 1,759 的比例，这是数天的工作量，且边际收益递减 ——
新项目的测试是从计算层行为出发写的（不是从旧测试抄的），覆盖路径更多。

**结论**：可以删旧项目，但删之前建议先把 `quant_code/tests/` 整体归档
（`git archive` 或直接留一个 tag），而不是直接 `rm -rf`。测试是行为规格，
删掉后无法从代码反推「当初为什么这样断言」。

---

## 旧项目已删除（2026-11-09）

旧项目 `quant_code` —— 186 个 `.py` / 61,260 行 / 242 commits —— 已删除。

### 删前做的四件事

| 事项 | 结果 | 位置 |
|---|---|---|
| 搬迁数据资产 | 8 个基准 parquet + 3 个股票池 | `bench/` / `pools/` |
| **冻结基线** | 旧实现的真实输出（101 alpha × 2 / IC × 3 / 31 指标 × 3 / 多重检验 / 40 绩效 × 3 / trend_exit） | `tests/baseline/` |
| 归档历史 | 完整 git bundle，`git bundle verify` 确认完整 | `../archives/legacy_quant_code.bundle` |
| 归档测试 | 75 文件 / 1,272 测试源码 | `docs/legacy_tests.tar.gz` |

### 决定性验证

```bash
PYTHONPATH=<仓库根目录> python -m pytest tests/
# 1760 passed, 15 deselected
```

旧项目不可导入时仍然全绿 —— 这才是「可以删」的判据，不是「文件都在」。

### 冻结基线解决了什么

原先 6 处测试用 `importorskip("quant_code.*")` 与旧实现比对。删掉旧项目后
它们会自动 skip —— **不失败，但证明链断了**，而「自动 skip 的绿灯」
比红灯更危险。

改成读 `tests/baseline/*.npz`（旧项目原样输出）后：测试真跑、结论不变、
任何人可复现。生成器 `tests/baseline/_generate.py` 记录了每份基线的
输入构造与 seed。

### 仍然保留的知识

旧项目的两份原文（`AGENT.md` 360 行与 `docs/strategy-library.md`）已从工作区
删除，因为规则的有效部分已经提炼进本文第一部分。**原文仍可完整恢复**：

```bash
git clone ../archives/legacy_quant_code.bundle /tmp/legacy   # 242 commits / 11 MB
```

已验证该 bundle 内含 `AGENT.md` / `README.md` / `docs/history.md` /
`docs/history-2.md` / `docs/history-3.md` / `docs/strategy-library.md`。

### 已知遗留

* `outputs/` 目录（3.1 MB 历史回测 Excel/HTML）随旧项目删除。这些是
  **产物不是规格**，需要时重跑即可。
* 旧项目的 `frontend/`（TypeScript）也删了。本项目 Web 层未附前端构建产物，
  `/` 返回接口清单。

---

# 第三部分：决策推导与实测数字

## 3.1 主目标与组合层（从「A 股选股」到「超越纳指」）

> 来源：`docs/portfolio_target.md`。

### 主目标的原本写法

第一部分 §1 把目标分成两层：

* **组合层**（含全球资产）在**夏普 / 年化 / 最大回撤**上超越纳指；
* **A 股多因子选股**负责**跑赢 A 股指数**（相对收益）。

**这两件事长期被混为一谈**：`scripts/composite_vs_ndx.py` 直接拿 A 股纯多头
选股去比纳指，于是「输 11pp」里同时含 beta 差（选错市场）与 alpha 差（选股
无效），无法归因。前十轮的成本侧（容量、TopkDropout、冲击成本）与因子侧
（闸门、IC 筛选）都在这个混淆下做功，所以补不上。

### 第一步：先证明选股本身有效

`scripts/composite_vs_ashare.py`（300 只 / freq=20 / group_4 / 夏普扣 rf=2%，
基准是 `bench/` 下的 A 股指数 ETF 场内收盘价）：

| 窗口 | 策略年化 | hs300 | **超额** | 策略夏普 | hs300 夏普 | **超额** | vs hs500 | vs hs1000 |
|---|---|---|---|---|---|---|---|---|
| 2016-2025 | 7.60% | 3.32% | **+4.28pp** | 0.268 | 0.077 | **+0.190** | +7.08pp | +7.47pp |
| 2020-2025 | 13.89% | 1.73% | **+12.17pp** | 0.580 | −0.016 | **+0.596** | +9.07pp | +7.82pp |

**双窗口超额同号，选股有效。** 对 hs500 / hs1000 的超额更大，说明这套打分
在中小盘上更有效——与「小市值 / 低流动性」是主信号的既有结论一致。

同区间纳指：2016-2025 年化 18.85% / 夏普 0.759；2020-2025 年化 19.06% / 夏普 0.676。
**A 股 beta（3.32% / 1.73%）与纳指（18.85% / 19.06%）差了 5~11 倍**，这个
差距靠调因子不可能补上。

### 第二步：资产配置（纯混合，不加杠杆）

`scripts/portfolio_ndx.py`。纳指侧用 **513100**（人民币场内价，与 A 股同一
资金池，可直接相加），权重按**日收益**加权（不是净值水平相加）。

| 窗口 | A 股权重 | 组合年化 | 纳指 | 组合夏普 | 纳指夏普 | 组合回撤 | 纳指回撤 |
|---|---|---|---|---|---|---|---|
| 2016-2025 | 25% | 15.75% | 18.40% | **0.738** | 0.724 | **−24.6%** | −31.1% |
| 2020-2025 | 25% | 16.95% | 18.20% | **0.731** | 0.630 | **−24.2%** | −31.1% |

**夏普与回撤双窗口都赢，年化都输。** 年化缺口是结构性的：混入 7.6% 的资产
必然稀释 18.4% 的收益。夏普在 **10%~35%** 权重区间内双窗口都超过纳指——
区间宽说明它不是拟合出来的一个点。

**这一步本身不满足主目标**（年化输就是输），所以必须继续。

### 第三步：杠杆补年化，但必须扣融资成本

`scripts/portfolio_leverage.py`。融资成本按 `(L−1) × rf / 244` 逐日计提，
`rf=2%` 是**最乐观**假设（实际两融 5~8%），所以结论在真实成本下只会更差。

| 窗口 | A 股 20% + 杠杆 1.2 | 纳指 | 结果 |
|---|---|---|---|
| 2016-2025 | 年化 **19.06%** / 夏普 **0.725** / 回撤 **−30.47%** / 波动 23.55% | 18.40% / 0.724 / −31.10% | **三指标全胜** |
| 2020-2025 | 年化 **20.24%** / 夏普 **0.692** / 回撤 **−30.10%** / 波动 26.38% | 18.20% / 0.630 / −31.10% | **三指标全胜** |

在 A 股 20%~35% × 杠杆 1.2~1.3 的**整片区域**内双窗口三指标全胜，不是单点。

#### 必须诚实的三点

1. **胜在边际**：2016-2025 夏普只高 **0.001**、年化高 0.66pp、回撤浅 0.63pp。
   这个边际在样本外完全可能消失。`test_sharpe_margin_is_thin_early_window`
   把「优势必须 < 0.05」写进断言，禁止它被描述成「稳健跑赢」。
2. **单一市场暴露**：A 股腿是纯多头小微盘风格，纳指腿是美股科技。两者相关性
   低是这套方案成立的全部前提；相关性一旦抬升（例如 2022 年那种全球同跌），
   分散效果会消失。
3. **杠杆放大回撤是恒等式**：夏普不变时 `max_dd` 近似按 `L` 放大，所以
   「加杠杆后年化更高」单独不构成证据，必须三项一起看。

### 容量：这套方案的真实上限

513100 日均成交额仅 **2.48 亿**（`bench/纳指100.parquet` 实测）。10 亿组合
的纳指腿约 8 亿，是当日成交额的 **3 倍**——**建不了仓**。即便按 5% 参与率
上限，纳指腿也只能承载约 **1,200 万**，对应组合规模约 1,500 万。

所以这套方案的有效规模在**千万级**，不是「可以无限放大」。这条写进了
`test_ndx_etf_liquidity_is_the_real_capacity_limit`。

A 股腿的容量另有一套约束（见 3.3 与 `quant1/metrics/capacity.py`）：5 万基准下
601898 双均线的拖累 1% 上限约 576 万。

### 抓到并修掉的一个静默污染

513100 数据止于 **2025-08-01**，而双窗口写到 2025-12-31。第一版用 `ffill`
对齐就直接算收益，于是纳指腿在最后 5 个月被冻结成**恒定价格 = 零收益资产**，
组合的 75% 变成现金。

后果：年化被压低约 0.5pp，**且不报错**。修复前后 2016-2025 的
「A 股 20% + 杠杆 1.2」从「夏普不达标」变成三指标全胜 —— 说明这个 bug 当时
**淹没了结论**，不是无关紧要的精度问题。

修法：

```python
lo = max(left.index.min(), right.index.min())
hi = min(left.index.max(), right.index.max())
joined = joined.loc[lo:hi].dropna()
```

并且**基准也必须用同一有效区间重算**，否则组合按交集算、基准按整段算，
两者的年化不在同一段时间上，对比失去意义。

回归测试：`test_blend_drops_days_outside_common_coverage`。

### 复现

```bash
python scripts/composite_vs_ashare.py --max-codes 300   # 相对收益口径
python scripts/portfolio_ndx.py --max-codes 300         # 纯混合权重枚举
python scripts/portfolio_leverage.py --max-codes 300    # 杠杆 + 融资成本
```

三个脚本各约 15~20s（算子向量化后；之前单是 101 alpha 一轮就要 6 分钟）。

---

## 3.2 5 万本金 · 无杠杆 · ETF 路线

> 来源：`docs/fifty_thousand_etf.md`。回答三个问题：**5 万够不够**、
> **不能上杠杆还能不能赢**、**ETF 到底是不是方向**。
> 全部数字来自真库 `etf_data`（到 2026-11-06），可用
> `scripts/etf_fifty_thousand.py` 复现。

### 先说结论

| 组合 | 2019-2026 年化 / 夏普 | 2020-2026 年化 / 夏普 | 最大回撤 |
|---|---|---|---|
| **纳指 + 黄金 7:3** | 20.51% / **1.047** | 18.82% / **0.909** | −20.9% / −20.9% |
| 纳指 + 黄金 + 国债 6:3:1 | 18.54% / **1.072** | 17.08% / **0.935** | −18.3% / −18.3% |
| 纯纳指（基准） | 21.92% / 0.843 | 19.70% / 0.718 | −27.5% / −27.5% |
| 全 8 只等权 | 9.59% / 0.564 | 7.14% / 0.376 | −18.0% / −18.5% |
| 反向波动（8 只） | 4.89% / 0.770 | 4.24% / 0.586 | −3.6% / −4.3% |

**不能上杠杆也能赢** —— 赢在**夏普与回撤**，不赢年化：

* 纳指+黄金 7:3 的夏普双窗口比纯纳指高 **0.20 / 0.19**；
* 回撤从 −27.5% 收窄到 **−20.9%**（少 6.6pp）；
* 代价是年化低 1.4pp / 0.9pp。

这个取舍在 5 万本金 + 无杠杆下是**唯一成立的**：加不了杠杆就拿不到「年化也赢」，
而夏普更高意味着同样的回撤承受度下能拿到更稳的复利。

### 上一轮的结论在这里不成立

3.1 的「双窗口三指标全胜」依赖 `A 股 20% + 杠杆 1.2`。**去掉杠杆就不成立**：

| 组合（无杠杆） | 2016-2025 | 2020-2025 |
|---|---|---|
| A 股策略纯多头 | 7.60% | 13.89% |
| 纳指 | 18.40% | 18.20% |

A 股腿年化只有纳指的一半，混进去必然稀释。**年化 = 加权平均收益 + 再平衡红利**，
再平衡红利补不上 5~11pp 的收益差。所以：

* 上一轮「年化 19.06% / 夏普 0.725 / 回撤 −30.47%」**仅在有杠杆时成立**；
* 无杠杆时正确目标应改为**夏普 + 回撤**，而不是年化。

这不是策略退化，是约束变了 —— 杠杆的本质是「用融资成本买 beta」，
买不了就只能接受更低的年化换更浅的回撤。

### 5 万够不够：ETF 够，A 股个股勉强

| 资产 | 中位一手成本 | 5 万分 10 只可行？ |
|---|---|---|
| 中证1000 ETF | **89 元** | ✓ |
| 芯片 ETF | 116 元 | ✓ |
| 黄金 ETF | 404 元 | ✓ |
| 纳指 ETF | 501 元 | ✓ |
| A 股个股（中位） | **756 元** | 买得起，但单笔 4900 元 |

**ETF 一手成本是 A 股个股的 1/8~1/2**，5 万能分散到 8~10 只而不被整手约束卡住。

#### 真正吃掉收益的不是整手，是最低佣金

5 万本金、换手 20% 时，最低 5 元佣金对单笔的放大：

| 持仓数 | 每笔金额 | 名义万一 | 实际费率 | 放大 |
|---|---|---|---|---|
| 3 只 | 3,333 元 | 0.010% | 0.150% | 15x |
| 5 只 | 2,000 元 | 0.010% | 0.250% | **25x** |
| 10 只 | 1,000 元 | 0.010% | 0.500% | **50x** |
| 20 只 | 500 元 | 0.010% | 1.000% | **100x** |

**结论：5 万本金下必须用「免五」档，且持仓数不要超过 5~8 只。**
持 10 只时最低佣金把成本放大 50 倍，年化多吃 0.3~0.5pp —— 这比大多数因子的
alpha 都贵。

ETF 还有一个额外优势：**ETF 免印花税**（股票卖出收 0.05%），
所以 ETF 的 `sell` 费率是 0.01% 而不是 0.06%，进一步压低成本。

### ETF 为什么是方向

**1. 分散是真的，但只在「跨资产」时成立。** 8 只 ETF 的日收益相关性：

|  | 纳指 | 沪深300 | 中证500 | 黄金 | 国债 | 红利 |
|---|---|---|---|---|---|---|
| 纳指 | 1.00 | 0.33 | 0.28 | **0.21** | 低 | 0.21 |
| 沪深300 | 0.33 | 1.00 | **0.83** | 0.60 | — | 0.60 |
| 中证500 | 0.28 | 0.83 | 1.00 | 0.56 | — | 0.56 |

* **A 股内部三只指数相关 0.75~0.95** —— 买三只不等于分散，是同一笔风险买三遍；
* **纳指 vs 黄金只有 0.21** —— 这才是真正能降低组合波动的组合；
* 非对角平均相关 0.478，看似「不高」，但**被 A 股内部的高相关拉低了平均数**，
  真正可用的分散只有「跨资产」这一层。

**2. 全 8 只等权是反面教材**：年化 7~9%、夏普 0.38~0.56，远差于纯纳指。
因为它把 5 只 A 股 ETF（年化 −5%~+7%）和纳指（20%）等权混合，
**稀释是算术必然**。想要「多买几只以防万一」会直接毁掉收益。

**3. 黄金是这只组合里唯一同时满足「高夏普 + 低相关」的资产**：
年化 14~15%、夏普 0.69~0.76、与纳指相关 0.21。

### 可落地的配置

**纳指 70% + 黄金 30%**，月度再平衡（20 交易日）：

```
513100 纳指ETF   70%   50,000 × 70% = 35,000 元 → 约 69 手（501 元/手）
518880 黄金ETF   30%   50,000 × 30% = 15,000 元 → 约 37 手（404 元/手）
```

* 两只都能用整手买到接近目标权重（整手误差 < 1%）；
* 手续费：万一免五下每期双边约 **4 元**（0.008%），可忽略；
* 若用万三+最低 5 元：每期 **4 元 × 2 笔 = 最低 10 元**起，年化约 0.24% ——
  仍然可接受，因为只有 2 只持仓，不会像 10 只那样把成本放大 50 倍。

**如果你更看重回撤**，用 `纳指 60% + 黄金 30% + 国债 10%`：
夏普最高（1.072 / 0.935），回撤最浅之列（−18.3%），年化少 2pp。

### 三个必须记住的约束

1. **样本只到 2019 起**：红利/中概互联 2019 才有数据，所以「全 8 只」这一档
   只能从 2019 算。黄金/国债/纳指/沪深300 从 2013 就有，若要更长窗口应单独取子集。
2. **纳指 ETF 的份额折算必须修**：直接用 `close` 会让纳指显示 **−85.50% 回撤**
   （拆分被当成暴跌）。必须走 `price_fix.adjust_panel`。本脚本第一版就踩了这个坑，
   修后是 −28.57%，**差 57pp 且不报错**。
3. **再平衡净值必须逐段链接**：分段计算后各自除以段首值再拼接，会得到一条在 1.0
   附近抖动的假曲线（实测 100% 纳指的「组合」年化 −0.76%，而单只纳指 +21.75%）。

### 复现

```bash
python scripts/etf_fifty_thousand.py
```

输出：一手成本表、每只 ETF 单独指标、5 组组合双窗口对照、最低佣金放大倍数、
相关性矩阵、双窗口判定。

---

## 3.3 容量、价格口径与运行清单

> 来源：`docs/capacity_and_pricing.md`。
> 这三件事共同的特点：**出错时不报错，只是数字悄悄变了**。

### 容量：从成交记录外推「这个策略能做多大」

回测只回答「在给定资金下赚多少」，不回答「资金放大 100 倍还成不成立」。
而且这个问题的答案**非线性**：

* 佣金 / 滑点是**线性**的 —— 规模翻倍，成本恰好翻倍；
* 市场冲击是**二次**的 —— 资金 ×k → 参与率 ×k → 冲击占比 ×k²，
  年化拖累随资金**平方**增长。

#### 模型

`quant1/metrics/capacity.py` 把一次基准回测（`impact_coeff=0`）的成交记录
当作「策略形状」，解析外推到任意资金，**不用反复重跑回测**：

```
drag(C) = coeff × (C/C0)² × Σ(amount_i × participation_i²) / (C0 × years)
```

其中 `impact_weight = Σ(amount_i × participation_i²)`，`participation_i` 是
第 i 笔成交占标的当日成交额的比例。

#### 实测（601898 / 双均线 2-23 / 2020-2024 / 5 万资金）

```
years = 4.81
n_trades = 110
max_participation = 0.150%
mean_participation = 0.567%
资金上限（拖累 ≤ 0.5%/年）≈ 576 万
```

**结论：这个策略在 5 万资金下容量充足**，冲击拖累约 0。这与「5 万买日成交额
1000 万的标的，冲击只有 0.02bp」互相印证。

#### 一个差点写错的坑：`base_capital` 必须与成交记录同源

模型按「资金放大 k 倍 → 参与率放大 k 倍」外推，所以 `base_capital` 必须是
**产生这些成交记录的那个资金**。混用的代价：

| 用哪次回测的成交 + 哪个 base | 参与率 | 上限（拖累 0.5%/年） |
|---|---|---|
| 5 万的成交 + 5 万 base | 0.150% | **576 万** |
| 100 万的成交 + 5 万 base | 3.006% | **6.4 万** |
| 100 万的成交 + 100 万 base | 3.006% | 572 万 |

第一行与第二行差 **90 倍**，结论从「绰绰有余」变成「已顶格」。
`test_capacity_base_capital_and_trades_must_match` 锁住这一点。

混用的代价不是 20 倍而是 **8000 倍**，因为错在两层同时放大：

1. 成交额是 100 万的 → `impact_weight` 是 5 万版本的 20² = 400 倍
   （参与率进平方）；
2. 分母 `base_capital` 却按 5 万算 → 再乘 20 倍。

合计 400 × 20 = 8000 倍（`drag` 层面），`capital_for_drag` 因开方放大
√8000 ≈ 89.4 倍。

#### 两种失效必须区分

`CapacityModel.table()` 在扫描资金刻度时区分：

* `exceeds_daily_volume` —— 参与率 > 100%，**物理上买不到**。这时候任何
  收益预测都无意义，应该直接说「这个资金量做不了」；
* `extrapolation_invalid` —— 参与率 > 10%，二次公式已不可信。冲击成本在
  这个量级会被低估，数字仍在输出但只能当方向参考。

#### 限制

**这是估算，不是成交模拟。** 它假设资金放大后仍买卖同一批标的、同样的
权重，且冲击不改变选股决策。真实的大资金会改变策略形状本身（买不到就
换标的），所以容量上限应看作**上界**。

`impact_coeff` 默认 0.1 只是 qlib 的占位参考值，A 股真实系数需自行标定。

### 价格口径：成交用不复权、估值用复权

这是最容易「不报错但数字全错」的一处。

#### 为什么必须分开

* **股数按真实报价成交**：一手 100 股 = 真实股价 × 100。用复权价去买，
  股数会少一个数量级；
* **绝对收益必须含分红送转**：不复权价在除权日凭空向下跳空，那部分
  市值变成了现金或新股，不是亏损。实测 2015 年起 2,023 只股票买入持有，
  **96.8% 的复权收益更高**，中位差 +39.76pp。

所以：成交用 `open`，估值用 `hfq_close`。

#### 必须用「买入日因子」折算

直接把 `hfq_close` 当持仓市值，会把**买入之前**的历史复权因子也算进来。
实测 000001 上因子 154 倍，100 万本金跑出 **2280 万 nav**；而 `daily_nav`
因为首日归一化恰好掩盖了它（归一化把绝对量级抹掉了）。

正确做法：市值 = `Σ 真实股数 × 复权价 / 买入日因子`。把
`A = Σ 真实股数 / 买入日因子` 提出来，就是 `A × 复权价`。

#### 为什么内部存「调整后股数」

`A` 与「分成几批买入、每批因子是多少」**完全无关**，这让两件事自动正确：

* **跌停卖不掉、下期又买入同一标的**时，两批的买入日因子不同。存单一的
  `basis` 只能记住其中一批；
* **部分成交**（成交量上限导致只卖掉一部分）时，按比例扣减 `A` 即可。

#### 卖出时必须兑现复权收益

持仓按 `A × 复权价` 估值，但卖出只收 `shares × raw_open`。若不补偿，
除权除息累积的那部分收益会在换仓瞬间凭空消失 —— 实测 8 只蓝筹 5 年差
**15.8%**。

补偿金额 = 复权口径成交额 − 不复权成交额。用「调整后股数」表示法后，
这里不需要知道买入日的因子。不复权口径下 `A` 就等于真实股数，这一项
恒为 0，与旧行为逐位一致。

#### 实测（8 只高股息蓝筹 / 2021-2025 / 6M 调仓 / 初始 100 万）

```
adjusted=True   nav 末值 803,221   （含分红再投资）
adjusted=False  nav 末值 693,385   （除权跳空按亏损计）
```

差 15.8%，方向与量级都合理。两者在调仓日 `nav` 与 `daily_nav` **逐点相等**
（max diff `0.000000`）。

#### `adjusted=False` 的用途

仅用于「复权列不可用」或「要与不复权历史结果对照」。ETF 库的
`hfq_close` 覆盖率为 0（现场实测 823,804 行全空），引擎会自动退回 `close`。

#### 部分成交丢股（已修）

旧实现无论卖掉多少都 `holdings.pop(code)` —— 卖不掉的股份凭空消失，
且没有任何现金补偿。实测净值比实际持仓低 **25 万**（25%），却不报错，
看起来只是「策略表现差」。

`test_partial_sell_keeps_remaining_shares` 用 FIFO 从成交记录重放持仓，
与引擎 `equity` 逐调仓日对比，直接抓这个 bug。

### 运行清单：每次回测都能被追溯

`save_outputs` 除 xlsx / html / png 外还写 `*.manifest.json`。**v2** 在原有
字段（git commit/branch/dirty、Python/平台、参数、数据区间、指标、交易
汇总、产物）上新增两块：

* `execution` —— 初始资金 + 成本假设（买/卖佣金、最低佣金、滑点、
  `impact_coeff`）。**没有它就无法复现同一个净值**：同一策略换个佣金档，
  年化能差几个百分点；
* `capacity` —— 容量摘要（基准资金、最大/平均参与率、几个刻度点的冲击
  拖累）。数据不足（旧回测没有 `day_turnover`）时整块省略，不写空对象。

`capacity.base_capital` 就是 `execution.initial_cash` —— 同源是硬约束，
见本节第 1 部分。

#### 指纹

`result_fingerprint` 对 `value_df` 做 `hash_pandas_object` 再 sha256，
**对 1e-6 的净值变化也敏感**。这是判断「两次回测是否逐位相同」的依据：
用 `round` 或低精度哈希会把价格精度、复权口径这两类真实 bug 漏掉。

#### 非致命

清单写失败只告警，不计入「四件套失败」。它是**附加信息**：产物已经
生成好了，不该因为 git 不在 PATH 就整批作废。

---

## 3.4 因子层：160 个、三种表示、为什么不合并

> 来源：`docs/factor_count_and_price_basis.md`（第一部分）+
> `docs/factor_unification.md` + `docs/factor_modules_structure.md`。

### 因子总数：160 个，只有一个注册表

`quant1.factors.registry.registry()` 返回 **160** 个 `FactorDef`，来自三个来源：

| 来源 | 数量 | 说明 | 编号 |
|---|---|---|---|
| `builtin` | **36** | 表达式化的基础因子（`library.py`） | `f1`~`f36` |
| `formula` | **101** | 101 Formulaic Alphas（`alphas.py`） | `f37`~`f137` |
| `zoo` | **23** | 基本面 / 量价派生因子（`calc.py`） | `f138`~`f160` |

按类别分布：

```
量价 57 / 形态 33 / 行业中性 18 / 通道 15 / 动量 10
流动性 7 / 波动 7 / 估值 5 / 反转 3 / 质量 3 / 成长 2
```

`library.CATEGORIES` 里的「极值」「趋势」「趋势质量」三组不在 `CATEGORY_ORDER`
上，registry 按既有回退规则把它们的成员归入「量价」（2026-11-11 新增的
`rsquare60` / `cv20` / `cv60` 也是）—— 所以上表「量价 57」含这 9 个。

**「101」和「因子动物园」不是两套独立系统** —— 它们都已进同一个 `registry`，
统一编号 `f1`~`f160`，带 `category` / `direction` / `dependencies` 元数据。
`registry.summary()` 与 `to_frame()` 是唯一的查询出口。

| 你印象里的名字 | 实际是什么 | 数量 |
|---|---|---|
| 「101 好几组」 | `alphas.ALPHA_BODIES`，101 个公式 alpha | 101 |
| 「因子动物园」 | `zoo.py` 的面板回测 + `ZOO_SPECS` 元数据 | 23 在册 |
| 「因子库」 | `library.py` 的 36 个表达式因子 | 36 |

`dashboard_specs` 里另有两组**视图**（不是新因子）：

* `default_factor_specs()` —— 18 个，因子看板默认算的子集；
* `zoo_factor_specs()` —— 26 个，比 registry 的 23 个**多 3 个**：
  `rng20` / `vol20` / `vol60`。

那 3 个是**派生量**（由 `close` 直接算出，不需要额外原始列），所以没进
registry 的「原始因子」清单。**这是当前的已知不一致**：`zoo_factor_specs()`
比 registry 的 zoo 部分多 3 个。没有合并的原因是两者用途不同 ——
registry 回答「这个因子需要哪些原始列」（依赖体检用），
specs 回答「看板要算哪些列」（执行用）。但**这个差异应该被记录**，
否则会误以为「动物园只有 23 个」。

一个已处理的重复：

```python
DROPPED_DUPLICATES = {"rev_1m": "mom20"}
```

`rev_1m` 与 `mom20` 是同一个东西的符号相反版本，迁移时按重复删除。

### 能不能「写成一组」/「放一个文件、统一风格」

**统一风格已经做到了，但统一的是元数据层，不是文件。**
**不建议合并成一个文件。**

「放一个文件」和「统一风格」是两件事：

* **统一风格** —— 已经做到，统一在**元数据**（编号 / 类别 / 方向 / 依赖列），
  不是**表示方式**；
* **放一个文件** —— 技术上可行，但会把 36 + 101 + 26 三种执行机制挤在一起，
  文件约 2,200 行，且**减少不了一行逻辑**。

#### 现状：三种表示，因为它们的数学形态不同

这不是历史包袱，是**语义差异**导致的必然分叉：

| 来源 | 数量 | 表示 | 执行入口 | 数据形态 |
|---|---|---|---|---|
| `builtin` | 36 | `Expression` 对象（运算符重载） | `expr.evaluate(长表)` | 长表 `(date, code)` |
| `formula` | 101 | Python 源码**字符串**（`compile`+`exec`） | `compute_alpha(no, AlphaPanel)` | **宽表** `(date × code)` |
| `zoo` | 23 在册 / 26 可算 | Python **函数**（`@_register` 装饰器） | `zoo_factor(长表, name)` | 长表 |

具体长什么样：

```python
# builtin：operator overloading，写起来像公式
FACTORS["mom5"] = (hfq_close / Ref(hfq_close, 5)) - 1        # 返回 _BinaryOp 对象

# formula：源码字符串，存在数据表里，统一执行器 compile+exec
ALPHA_BODIES[3] = "_result = -1.0 * correlation(rank(p.open), rank(p.volume), 10)"

# zoo：普通函数，逐列算
@_register("BP")
def _zoo_bp(frame):
    pb = _numeric(frame, "PB")
    return _safe_div(np.ones(len(frame)), pb)
```

**为什么 101 alpha 必须是宽表 + 字符串**：论文里每个算子都是**截面**操作
（`rank` 在每行内跨股票排序、`indneutralize` 按行业分组），宽表
`(date × code)` 天然匹配。用长表表达要做大量 `pivot`/`unpivot`。
而「公式体存成字符串」是**刻意的**：101 个公式逐字符保留原论文写法，
由统一执行器 `compile`+`exec`，消掉了 101 份函数壳 —— 这是迁移时的重要收益
（见 `README` 的「因子：从 30~80 行到 1 行」）。

**为什么 zoo 必须是函数**：`zoo` 因子做的是「取 `PE` 列 → 倒数 → 处理 `<=0`」
这类**逐列变换**，写成表达式反而绕：`EP = 1/PE` 用 `Expression` 要写成
`1.0 / Field("PE")`，但真实实现还要处理 `PE<=0` 的掩码、`NaN` 传播、
`outstanding_market` 缺失回退。这些用函数写直白得多。

#### 已经统一的部分

**`registry` 就是那个统一层**，它把三种来源规范成同一种元数据：

```python
FactorDef(fid="f1", legacy="mom5", category="动量", direction=1,
          describe="((hfq_close / delay(hfq_close, 5)) - 1)",
          source="builtin", alpha_no=None, basis="", required=("hfq_close",))
```

统一的口径：

* **编号** `f1`~`f160` 连续唯一；
* **字段** 每个都有 `category` / `direction` / `required` / `describe`
  （实测 160 个全部非空，`required` 无一个为空）；
* **查询出口** 只有四个：

```python
registry()              # 160 个 FactorDef
by_category("量价")     # 54 个
by_name("mom20")
summary()               # DataFrame，可直接打印
```

依赖体检（`dashboard_specs.missing_metadata_dependencies`）就是靠 `required`
在**取数之前**回答「库里缺哪些列」—— 这个能力要求三种因子都能被统一描述，
现在已经满足。

#### 如果强行放一个文件，会失去什么

1. **`ops.py` 的 19 个算子会被埋掉**。101 alpha 依赖 `ops.py` 的 19 个宽表
   算子（`rank` / `scale` / `indneutralize` / `ts_rank` / `correlation` …）。
   这是**原语层**，被单独测试（`tests/test_ops_batch.py` 113 项逐位对拍）。
   合并后它会变成 2,200 行文件里的 700 行，失去「原语 / 应用」的分界。
2. **「改一个 alpha 不会碰到 zoo」这条保证消失**。现在 `alphas.py`（638 行）
   与 `calc.py`（935 行）互不依赖。合并后一次误改可能同时影响 101 个 alpha
   与 26 个 zoo 因子 —— 而现在这两批有**独立的测试文件**
   （`test_alphas.py` 与 `test_by_code_calc.py`）。
3. **循环依赖风险**。`alphas` 要 `AlphaPanel`（宽表），`calc` 要 `by_code` 的
   滚动内核。合并后 `AlphaPanel` 与 `by_code` 都成了同文件的前置依赖，
   `import` 顺序会变成隐式约定 —— 而现在靠模块边界强制。
4. **没有一行代码变少**。三种表示本来就都要存在（宽表 vs 长表、
   字符串 vs 对象 vs 函数）。「放一起」只是把 3 个文件拼成 1 个，
   `def`/`class` 一个都不会少。

#### 如果你的真实需求是「一眼看到全部 160 个」

那是查询问题，不是组织问题：

```bash
python -c "from quant1.factors import registry; print(registry.summary().to_string())"
```

#### 如果真实需求是「新加因子时不用想放哪个文件」

| 你要加的东西 | 放哪 | 理由 |
|---|---|---|
| 一个能用算子拼出来的公式（如 `(close-ma20)/std20`） | `library.py` | 一行表达式，依赖自动推导 |
| 论文里的 formulaic alpha | `alphas.py` 的 `ALPHA_BODIES` | 只写公式体，执行器统一处理 |
| 需要逐列变换 / 缺失回退 / 财务列掩码 | `calc.py` 的 `ZOO_FACTORS` | 函数能写清边界条件 |
| 全新的宽表算子（如 `ts_kurt`） | `ops.py` | 原语层，必须逐位对拍 |

加完任何一种都要**同时**进 `registry`（否则依赖体检看不到它）。

### 因子模块该不该合并：不该

判断依据不是行数，而是三条：**改动风险、抽象一致性、测试成本**。

现状：25 个文件 / 14,009 行，但依赖是一条干净的分层链：

```
ops（19 个宽表算子）
 └─ alphas（101 个公式 alpha）
     └─ registry（160 因子编号表）
         └─ store（落盘）

by_code（按股票滚动内核）
 └─ calc（8 基础 + 26 zoo 因子）
     └─ zoo（全市场面板回测）

cross_section（正交化 / 中性化）  ← 被 calc / zoo / composite_backtest 复用
ic（IC 计算）                    ← 被 dashboard / gate 复用
groups（分组回测引擎）            ← 被 dashboard / composite_backtest 复用
```

被依赖最多的是 `cross_section`(3) / `alphas`(3) / `calc`(3) —— 都是**底层能力**，
不是「同一件事的两个版本」。

**没有「语义重复」，只有「职责分层」**。逐对检查了 10 组候选，**同名符号冲突
0 个** —— 不是因为有冲突被解决了，而是因为它们本来就在做**不同**的事：

| 候选对 | 冲突 | 实际情况 |
|---|---|---|
| `ic` + `gate` | 0 | gate 是 ic 的**使用者**（调 `tradability_table`），合并会让 gate 失去「只是过滤层」的定位 |
| `alphas` + `ops` | 0 | ops 是 19 个**算子**，alphas 是 101 个**公式**；合并后 1367 行，等于把「原语」和「应用」压成一层 |
| `calc` + `by_code` | 0 | by_code 是滚动内核（前缀和/多周期合并），calc 是因子定义；后者依赖前者 |
| `registry` + `store` | 0 | registry 是定义表，store 是落盘；合并会让「查元数据」也背上 IO |

合并还会破坏「依赖体检」：`dashboard_specs` 能在**取数之前**回答「库里缺哪些
列」，因为它只依赖 `alphas` / `calc` / `cross_section` / `registry` 的元数据，
不碰数据。如果把 `dashboard`（1083 行，需要真实数据算 IC）并进来，
这个「查元数据不用 pandas」的性质就没了。

**行数大不是合并的理由，反而是拆分的理由**。现在最大的三个是
`zoo.py` 1112 / `dashboard.py` 1083 / `store.py` 965：

* `zoo.py`：面板构造 + 分位回测 + 等权基准，三类职责，可拆但内部耦合紧；
* `dashboard.py`：取数 / 造列 / IC / 去相关 / 分组回测，五类职责 —— 这个**该拆**；
* `store.py`：落盘 + 读取 + 版本，拆开收益不大。

未做的原因：这几个文件的测试密度很高（`test_dashboard.py` 465 行、
`test_zoo.py` 450 行），改动面大而收益只是「行数好看」。

#### 确实可以动的 4 处（已全部做掉）

* **`MIN_CROSS_SECTION` 单一来源**：`dashboard.py` 与 `ic.py` 各写了一个 `5`，
  连注释都几乎一样。统一为 `dashboard.MIN_CROSS_SECTION = ic.MIN_CROSS_SECTION`。
* **`cost_profile` 四合一**：`dashboard._cost_profile` /
  `composite_backtest.cost_profile` / `zoo._cost_profile` /
  `strategy.runner._cost_profile` 原本是四份逐字相同的实现（只差 `name`）。
  统一到 `config.default_cost_profile`。
* **`calc.py` 的四个同模板包装函数**：`calculate_accrual_factor` /
  `calculate_asset_turnover_factor` / `calculate_amihud_factor` /
  `calculate_pv_corr_factor` 是**同一个模板的四份拷贝**（取值 → 判 `None` →
  写列 → 返回），差别只有「调哪个内核」和「列名叫什么」。
  提取 `_attach_column(frame, values, column, inplace)`。
  8 组（4 函数 × `inplace` 两种）与 HEAD 版**逐位相同**，含「缺列时原样返回、
  不抛异常」这条约定。
* **没做：`ic_confidence` 并入 `ic`**。`ic_confidence.py`（248 行）做的 bootstrap
  与 `ic.py` 的点估计是**两种统计方法**，不是同义重复。保留独立更清楚。

#### 一处需要修正的说法

我最初扫描（按「同名同参同体」）报告 `factors/` 内「0 组完全重复」，据此差点
写下「一处都没有」。换成**不限同名的函数体 AST 指纹**重扫后，发现 `calc.py`
里的 4 个包装函数体是完全相同的 —— 只是名字不同，第一次的扫描按「同名」分组，
所以漏掉了。

这也说明上一轮 `cost_profile` 的教训要再进一层：**查重复不能只按名字分组**。
现在的扫描口径是「函数体 AST 指纹」，扫出来的 0 组（修复后）才可信。

### 因子库新增 3 个趋势质量因子（2026-11-11）

`library.py` 追加 `rsquare60` / `cv20` / `cv60`（`f34`~`f36`），为 ETF 多因子
择时提供「趋势质量」维度 —— R² 衡量趋势的**干净程度**（1=完美直线），
CV 衡量价格**相对水平的离散度**；两者都无量纲，可直接进截面秩合成：

| 因子 | 定义 | 备注 |
|---|---|---|
| `rsquare60` | `Rsquare(hfq_close, 60)` | 窗口 OLS 拟合优度；窗口内常数（`ss_tot≈0`）→ NaN |
| `cv20` | `CV(hfq_close, 20)` | `std(ddof=1) / abs(mean)`；均值≈0 → NaN（CV 过零无界） |
| `cv60` | `CV(hfq_close, 60)` | 同上 |

三条纪律（都是既有规则的直接后果，不是新发明）：

* **fid 必须追加在 builtin 末尾**（本批 f34~f36，formula 顺延为 f37~f137、
  zoo 为 f138~f160，builtin 原 f1~f33 不动）。`FACTORS` 字典里**不能把新因子
  插在中部**：registry 按枚举顺序编号，插在中部会把 `trend60` / `trend120` /
  `above_ma120` 的 f31~f33 静默重排 —— 首次实现就犯了这个错，提交前自查发现。
* **CV 慎用于收益序列**：`RET1` 长期均值≈0，CV 在均值过零时无界；
  价格水平序列（均值恒正）不受影响。极端值已按 NaN 处理而非硬除。
* **方向没有实测依据就先不定死**：三者未进 `DEFAULT_SIGNS`（默认 +1）。
  R²/CV 只衡量「质量」不含方向（阴跌同样高 R²），多因子合成里的方向取舍
  必须在样本内定死后固定，不能每期重选（未来函数）。

测试：`test_factor_count_and_price_basis.py`（157→160）、
`test_registry_performance.py`（builtin 33→36）、`test_expression.py`
新增 4 条数值测试（R² 完美直线≈1 / 常数窗口 NaN；CV 手算逐位对拍 /
常数=0 / 均值≈0 → NaN / window<2 报错）。

---

## 3.5 ETF 价格口径：修拆股、不修分红

> 来源：`docs/factor_count_and_price_basis.md`（第二部分）。

### 结论

| 项目 | 是否处理 | 证据 |
|---|---|---|
| 拆股 / 份额折算 | ✅ 已处理 | `price_fix.adjust_panel` 现算 `hfq_*` |
| **现金分红** | ❌ **完全没处理** | 库里无任何分红字段；`adjust_panel` 只看价格跳变 |

**所以 ETF 回测的收益是「价格收益」，不含分红。** 对红利类 ETF 这意味着
**系统性低估 3~5pp/年**（具体幅度取决于分红率，未实测）。

### 库里的实际情况

`etf_data` 的列：

```
date, code, open, close, high, low,
hfq_open, hfq_close, hfq_high, hfq_low,     ← 覆盖率 0.0%
volume, value, turnover,
outstanding_shares, outstanding_market, iopv, premium
```

两个关键事实：

1. **`hfq_*` 列覆盖率 0.0%**（1691 只全空）。新浪不给 ETF 复权价，
   这就是 `price_fix` 存在的原因 —— 回测能跑通全靠它用 `close` 现算；
2. **没有任何分红字段**（无 `dividend` / `cash_div` / `div_yield` /
   `ex_dividend_date`）。行业里分红数据通常要额外接
   `fund_etf_dividend` 之类的接口。

### 修复只对「有拆分的标的」生效

实测（2013-2026，`adjust_panel` 前后年化对比）：

| 标的 | 原始 `close` 年化 | 修复后 | 差 | 拆分次数 |
|---|---|---|---|---|
| 513100 纳指 | 5.87% | **19.72%** | **+13.86%** | 1 |
| 512890 红利 | 2.72% | **12.60%** | **+9.88%** | 1 |
| 518880 黄金 | 9.01% | 9.01% | **0.00%** | 0 |
| 511010 国债 | 2.57% | 2.57% | **0.00%** | 0 |

**无拆分的标的年化一分没变** —— 这直接证明 `price_fix` 处理的是
「价格跳变」（拆股/折算），与分红无关。若它顺带修了分红，黄金/国债也会变。

机制上也对得上：`detect_splits` 阈值 `SPLIT_THRESHOLD = 0.15`，而分红通常
只有 1~5%，根本进不了检测范围。

### 分红缺口有多大（估算，非实测）

| 标的类型 | 典型年分红率 | 对回测的影响 |
|---|---|---|
| 红利 / 高股息 ETF（512890） | 3%~5% | **低估 3~5pp/年** |
| 沪深300 等宽基（510300） | 1.5%~2.5% | 低估 1.5~2.5pp/年 |
| 纳指 ETF（513100） | 0%~1%（美股 ETF 场内不分红） | 影响小 |
| 黄金 ETF（518880） | 0%（无分红） | **无影响** |
| 国债 ETF（511010） | 利息计入净值 | 影响小 |

**必须标明这是估算**：本项目没有分红数据源，无法实测。3.2 里「红利 12.60%
年化」已经是**不含分红**的数字，真实持有收益应该更高 —— 也就是说 3.2 对红利
是**偏保守**的，结论（「A 股腿拖累组合」）在方向上不受影响，但幅度会被低估。

### 三个选择，按代价排序

#### 选项 A：接受缺口，但在文档里说清（当前状态）

* 代价：0；
* 后果：所有含红利/宽基 ETF 的回测**系统性低估**；对「纳指+黄金」这个
  配置影响很小（两者分红都接近 0）。

**这是当前项目的实际状态。** 建议至少在报告里标注「价格收益，不含分红」，
否则拿 12.60% 去和「含分红的指数收益」比是错的。

#### 选项 B：接入分红数据，构造真正的前复权价

需要新数据源（如 `akshare.fund_etf_dividend_em` 或交易所公告）。做法：

```python
# 除息日：前复权价 = 原始价 × ∏(1 - 分红/前收)
```

* 代价：需要新增抓取模块 + 库表 + 回填 1691 只历史；
* 风险：分红数据本身有缺失/滞后，且**不可回溯验证**（没有真值可比）。

#### 选项 C：用「含分红的总收益指数」代替 ETF 行情

比如用中证红利全收益指数（`H00922`）做基准，而不是红利 ETF 的场内价。
缺点是**指数不能直接买**，与「5 万本金实际能买到什么」脱节。

### 为什么不选 B

1. 实际配置是「纳指 + 黄金」，两者分红接近 0，缺口影响很小；
2. 选项 B 的工作量与不确定性都高，且**无法验证正确性** —— 这与项目
   「数值必须可追溯」的规则冲突；
3. 如果以后配了红利/宽基，再上 B，并且**必须同时报告「含分红 / 不含分红」
   两个数字**。

### 这条对 ETF 结论的影响有多大

3.2 的核心结论：

| 组合 | 年化（不含分红） | 夏普 |
|---|---|---|
| 纳指+黄金 7:3 | 20.51% | 1.047 |
| 纯纳指 | 21.92% | 0.843 |
| 全 8 只等权 | 9.59% | 0.564 |

* **纳指+黄金**：两者分红≈0 → 结论基本不变；
* **全 8 只等权**：含红利/沪深300/中证500/1000，**低估最多**（可能低估
  2~3pp/年）。但即使补上 3pp，也还是 12.6% vs 纯纳指 21.9% —— **结论方向不变**；
* **单只红利 12.60%**：真实可能 15%~17%，仍低于纳指 21.75%。

**所以「无杠杆 + 5 万 → 纳指+黄金」这个结论不受分红缺口影响。**
但如果哪天要专门做红利策略，**必须先补分红**，否则会严重低估它的价值。

---

## 3.6 ETF 择时层：公司行为校正已补上（2026-11-11）

3.5 说「分红完全没处理」是**当时的实况**。本节记录补上它的过程与实测数字。

### 数据源：新浪 `hfq.js` 的 `s` / `u` 字段

`quant1.data.fetch.sina_stock.fetch_actions` 解析新浪的后复权载荷：

```javascript
{"d": "2021-04-12", "f": "1", "s": "2.0", "u": "0.12"}
```

| 字段 | 含义 | 实证 |
|---|---|---|
| `s` | 事件后的**累计份额倍数** | 159901 2021-04-12 前收 7.4110 → 收 3.6290，比值 0.4897 ≈ 1/2 ✓ |
| `u` | 事件后的**累计每股分红** | 159901 2007-07-11 前收 4.0600 → 收 3.9810，比值 0.9805 ≈ (4.06−0.12)/4.06 ✓ |

**旧实现只取 `d`/`f`，把 `s`/`u` 丢掉了** —— 于是只能靠「检测跳变 + 比值白名单」猜。
有了 `s`/`u` 就不用猜。

**`s` 不是单调的**（合并份额会让它变小），逐次倍数必须用**相邻差**：
159901 的 `s` 序列 1 → 5 → 1 → 2，对应 m = 5、0.2、2。

### 复权因子的递推（本层核心）

设事件日份额倍数变化 `m`、每股分红 `D`、收盘价 `P_T`、前收 `P_{T-1}`：

```
总收益(T) = m × (P_T + D) / P_{T-1}
⇒ 因子在事件日本身跳变：F_T = F_{T-1} × m × (P_T + D) / P_T
⇒ hfq[t] = P[t] × F[t]
```

**因子必须作用在事件日本身，不是之前。** 作用在之前会让 `hfq` 自己跳 2 倍，
日收益变成 −51%（159901 2021-04-12），凭空多出一次腰斩。

### 除权除息日的定位：折算与分红要两套判据

| 事件 | 判据 | 实测偏差 |
|---|---|---|
| 折算（m≠1） | 隐含倍数 `(1+r_idx)·P_{j-1}/P_j ≈ m` | 0.03% ~ 0.53% |
| 分红（D>0） | 隐含分红 `P_{j-1}·(1+r_idx) − P_j ≈ D` | −4.7% ~ +8.4% |
| 折算+分红同时 | `(1+r_idx)·P_{j-1}/(P_j+D) ≈ m` | 0.11% |

**不能用「倍数≈1」给分红定位**：除息日的价格比恒为 `(1+r_idx)/(1+D/P_prev)`，
分子分母同时含 D，与日期**无关** —— 任何一天算出的隐含倍数都 ≈ 1，判据失效。

**新浪给的是权益登记日，不一定是除息日。** 实测 510500：登记 2022-08-26，
除息 2022-08-29。用新浪日期直接改因子会凭空多出 +14.3% 的「收益」。
所以要搜索窗口（往前 4 天、往后 14 天），并**优先取新浪日期**（它是权威除息日）。

### 除息减价发生在开盘

实测 510500 2025-01-16：隔夜隐含分红 **+0.0926**（声明 0.091），
日内隐含分红 **+0.0039**（≈0）。所以「收盘 → 次日开盘」这一段要加回分红。

### 数据质量闸门（不通过就拒绝使用）

校正后 ETF 日收益必须与跟踪指数一致：`corr ≥ 0.90`、单日偏离 ≤ 10.5%
（场内 ETF 涨跌停硬上限 ±10%）、年化跟踪误差 ≤ ±3%。

实测（2026-11-10）：

| ETF | corr | 跟踪误差 | 日成交额 | 判定 |
|---|---|---|---|---|
| 159901 深证100 | 0.9837 | +1.14% | 1.54 亿 | ✅ |
| 510500 中证500 | 0.9761 | +1.08% | 9.23 亿 | ✅ |
| 512500 中证500 | 0.9576 | +0.90% | 1.44 亿 | ✅ |
| 159922 中证500 | 0.9348 | +1.19% | 0.81 亿 | ✅ |
| 159943 深证成指 | 0.9324 | +1.77% | **0.014 亿** | ⚠️ 流动性不足 |
| 510580 中证500 | 0.7305 | +1.64% | 0.21 亿 | ❌ |
| 159935 中证500 | 0.6998 | +0.96% | **0.001 亿** | ❌ |

510580 / 159935 的低 corr **不是校正没修干净，是流动性问题**：
偏离 >3% 的日子成交额中位数只有 **4.5 万元**（159901 是 3.6 亿），
且偏离幅度随成交额分位单调下降 —— 那是**陈旧报价**，不是行情。

### 落地结果：159901 深证100ETF易方达 + MA(44)

* 信号：`total_close > MA(44)` → 仓位 1，否则 0；T 日收盘定信号，**T+1 开盘成交**（lag=1）。
* 成本：佣金 2.5bp + 滑点 2bp + 价差半边 0.5bp = **5bp/边**；含 qlib 式二次冲击。
* 规则：涨跌停 ±10%、单日成交量上限 10%、T+0。

| 区间 | CAGR | 波动 | 夏普 | 最大回撤 | Calmar |
|---|---|---|---|---|---|
| 2013+ | 10.46% | 17.03% | 0.499 | −24.50% | 0.43 |
| 2016+ | 7.92% | 16.28% | 0.370 | −25.33% | 0.31 |
| 2016+ 买入持有 | 3.13% | 23.57% | 0.123 | −54.15% | 0.06 |

* 夏普口径是 quant1 官方的 **rf=3%/244 交易日**；换成 rf=2%/252 则是 0.569（2013+）/
  0.441（2016+），与研究阶段的 vectorized 实现（0.554 / 0.424）**一致**（差 0.02 是
  整手取整与最低佣金）。
* 容量（含真实冲击）：100 万 → 夏普 0.370；1000 万 → 0.242；3000 万 → 0.085；
  1 亿 → **−0.540**。**实际上限约 1000 万。**
* 参数 44 在四个窗口共振：2013+ argmax 44、2016+ argmax 44、2018+ 最优 44、
  2016+ 区间内 OOS 最优 54。走前验证（逐年重选 n）只有 0.147~0.352，
  **明显跑输固定 n=44 的 0.560** —— 参数必须一次定死。

### 实盘级复核与当前买入信号判定（2026-11-11）

**复核方式**：`python -m quant1.scripts.etf_timing backtest --code 159901 --period 44 --start 2016-01-04`
（联网抓真实行情，走完整 `load_etf_quote` → 质量闸门 → `TimingEngine`）。

对账（引擎输出 vs 本节上表）：

| 指标 | 引擎实测 | 表内 | 结论 |
|---|---|---|---|
| CAGR | 7.92% | 7.92% | 一致 |
| 夏普（rf=3%/244d） | 0.370 | 0.370 | 一致 |
| 最大回撤 | −25.33% | −25.33% | 一致 |
| Calmar | 0.313 | 0.31 | 一致 |
| 买入持有 CAGR / 夏普 / 回撤 | 3.13% / 0.123 / −54.15% | 同 | 一致 |
| 交易 / 仓位暴露 / 胜率 | 83 笔（7.65 次/年）/ 89.25% / 28.9% | — | 新增可追溯数字 |

> 注（2026-11-11 修 bug 后）：表中「89.25% 仓位暴露」是**旧口径**（买入持有基准
> 净值 / 策略净值）的数字。同日修复的 45/46 号 bug（见第四部分）改为用真实
> 持仓市值计算，159901 / MA44 / 2016+ 修正为 **52.32%**（该 ETF 流动性充裕，
> 持仓日基本满仓；差异来自持仓日内开放式建仓的现金残留与整手取整）。CAGR/
> 夏普/回撤不受影响（7.92%→7.93% 等微差来自同批修复的涨停夹板 bug）。

数据链路（`signal` CLI，2026-11-10 最新 bar）：4990 根 bar，2006-04-24 → 2026-11-10；
corr 0.9837、跟踪误差 +1.14%、折算 3 次、分红 2 次、日成交额中位数 1.54 亿
—— 与质量闸门表一致。

**买入信号判定（状态式 MA44，T 收盘定信号 / T+1 开盘成交）**

判定规则只有一条：`total_close > MA(44)` 则在**下一交易日开盘建满仓**，否则空仓。
`current_signal` 报的是「今天收盘后的状态」，不是「今天的委托」。

当前读数（2026-11-10）：

| 项 | 值 |
|---|---|
| 收盘（`total_close`） | 5.4638 |
| MA(44) | 6.1307 |
| 相对均线 | **−10.88%** |
| 当前信号 | **0 → 空仓** |
| 上次翻转 | 2026-07-02（此后连续 **88 根 bar** 空仓） |
| 静态上穿所需涨幅 | +12.21%（MA 不动、价格需涨到 6.1307） |

**结论：现在不买。** 三点理由：① 信号为 0，且不是刚翻转（已连续 88 根 bar
空仓，不是「明天可能触发」的临界态）；② 价格比 MA44 低 10.88%，且近 8 根 bar
的 MA 从 6.3614 一路降到 6.1307（均线仍下行），距离只从 −15.71% 收窄到
−10.88%，没有上穿迹象；③ 静态需涨 12.21% 才够到均线，而均线本身每天还在
下移，实际触发涨幅会略低，但仍需一根显著大阳线。

**触发条件（可机械执行）**：某交易日收盘 `total_close > MA(44)` → 状态翻 1 →
**下一交易日开盘**按 `etf_cost_profile` 建仓；建仓后只要状态保持 1 就不动，
翻回 0 的次日开盘清仓。`changed_on` 等于最后一个交易日时，才表示「下一个
交易日要动手」。

局限：① `signal` 依赖联网实时抓新浪，最新 bar 是 2026-11-10，非盘中；
② 静态 +12.21% 未计 MA 后续下移，仅为量级参考；③ 判定只回答「该不该持有」，
不含资金规模 / 冲击（容量见上表：实际上限约 1000 万）。

### 新增模块

| 模块 | 职责 |
|---|---|
| `quant1/data/fetch/sina_stock.py::fetch_actions` | 解析 `hfq.js` 的 `s`/`u` |
| `quant1/data/etf_quote.py` | 抓取 + 校正 + 质量闸门 |
| `quant1/strategy/etf_timing.py` | 状态式均线信号 + 当前信号读取 |
| `quant1/strategy/etf_backtest.py` | 接入 `TimingEngine`（lag=1、真实成本、成交量上限） |
| `quant1/scripts/etf_timing.py` | CLI：`signal` / `backtest` / `scan` / `compare` / `capacity` |

### 与既有代码的关系

* **不复用 `run_backtest`**：那条路走 `stocks_data_all`（ETF 的 `hfq_*` 全 NULL）、
  用事件式策略、用股票费率档。三者都对 ETF 不适用。
* **不复用 `price_fix.adjust_panel`**：它靠「跳变 + 比值白名单」猜，只能修折算，
  修不了分红（分红只有 1~5%，进不了 `SPLIT_THRESHOLD=0.15` 的检测范围）。
  新层用权威的 `s`/`u` 一次修两种。
* **信号层不复用 `classic.SMACross`**：它输出**事件**（穿越），ETF 择时要**状态**
  （满仓进/满仓出），两者在建仓时点上会分叉。

### 修 bug 后 159943 深证成指 ETF 的可信数字（2026-11-11）

45/46 号 bug（第四部分）修复前，159943 / MA44 / 2016+ 输出 CAGR −5.72% /
回撤 −68.83% / **仓位暴露 243.84%** —— 曾被判「不可信、禁用」。修复后：

| 指标 | 修复后（含 46b/47） | 交叉验证 |
|---|---|---|
| CAGR | **3.27%** | 研究阶段深证成指 MA53 指数口径 3.10%（`ma_compare` 报告） |
| 最大回撤 | **−23.42%** | 同口径 −30.3%（ETF 版更优，因择时减仓生效） |
| 夏普 | 0.078 | 同口径 0.155 |
| 仓位暴露 | **23.05%** | 满仓/空仓二态策略 ≤100% ✓ |
| 交易 / 胜率 | 138 笔 / 55.1% | — |

> 2026-11-11 追加修正 46b/47 后重跑；修正前为 2.99% / −23.64% / 0.051 /
> 23.16%。差额来自薄量日卖出冲击的重定价（旧实现按计划卖出股数算冲击），
> 不是信号或参数变化。P2 的负结论不变。

两点判读：

* **数字恢复可信**：两个独立实现（指数 vectorized vs ETF 撮合引擎）给出同向、
  同量级的结论，且仓位暴露回到二态策略的合法范围。
* **仓位暴露 23% 是流动性约束的真实体现，不是 bug**：159943 日成交额中位数
  仅 142 万，100 万资金每次建仓只能吃到 10% 成交量上限的 3~4 成 ——
  「策略想满仓但市场装不下」，容量上限极低。这与 159901（1.54 亿日成交额、
  暴露 52%）形成对照。**它仍是只迷你 ETF，配置价值存疑。**

### 多因子时序择时首试：预登记方案被证伪（2026-11-11）

R² / CV 进 registry（3.4 节）后，用**同一引擎**（修好 45/46 号 bug 的撮合链路、
同一费率与成交量上限、lag=1、100 万资金）首次试「方向 + 趋势质量」的多因子
择时。**方案在跑之前写死**（`scripts/etf_multifactor_timing.py` docstring）：

* 三张票全部用 registry 因子：V1 = ``ma_gap60 > 0``（方向，f14）、
  V2 = ``rsquare60 > 0.5``（质量，f34）、V3 = ``cv20 < cv60``（平稳，f35/f36）；
* headline = ``V1 ∧ (V2 ∨ V3)`` —— R²/CV 是**无方向**的质量量（阴跌同样
  「干净平稳」），所以 V1 是硬门，质量票只做确认；
* 消融家族按嵌套严格度展开（V1 ⊃ V1∧V2 ⊃ headline ⊃ 全票），**跑完即停，
  不按结果挑变体**。

2016+ 主窗口结果（切换成本 = Σ佣金+Σ冲击，滑点已含在成交价）：

| 变体 | 159943 CAGR / 回撤 / 交易 | 159901 CAGR / 回撤 / 交易 |
|---|---|---|
| MA44 基线（已登记） | 3.27% / −23.42% / 138 笔 | **7.93%** / −25.29% / 83 笔 |
| V1（= MA60 方向门） | **3.50%** / −18.16% / 104 笔 | 6.56% / −23.53% / 77 笔 |
| V1∧V2 | 1.12% / −16.24% / 52 笔 | 2.03% / −24.23% / 38 笔 |
| V1∧V3 | 1.76% / −16.54% / 118 笔 | 3.81% / −21.89% / 78 笔 |
| **V1∧(V2∨V3)（headline）** | 1.69% / −16.55% / 117 笔 | 4.23% / −21.89% / 76 笔 |
| V1∧V2∧V3 | 1.20% / −16.12% / 53 笔 | 1.62% / −26.23% / 40 笔 |

> 上表是 46b/47 修正后的重跑；修正前 MA44 为 2.99% / −23.64%、
> headline 为 1.59% / −16.54%。159901 流动性充裕，数字基本不变
> （−25.29%，成本 75,391 元）。**结论不变：含 R²/CV 票的变体仍严格劣于
> 其嵌套的上一层。**

2020+ 次窗口方向完全一致（159901：MA44 8.74% > V1 7.05% > headline 5.45%；
159943：V1 5.50% > MA44 5.11% > headline 2.89%）。基线复现与 3.6 节可信数字
逐位吻合（159901 2016+：7.93 / 0.371 / −25.29 / 暴露 52.32%）。

三条结论：

1. **趋势质量票被证伪**：含 R²/CV 票的每个变体在**两个标的、两个窗口**都
   严格劣于它所嵌套的上一层（质量票只减暴露不增收益）。机制上与
   ``multi_factor_cta.py`` 的教训同构 —— **加因子是在稀释唯一有效的那个**：
   A 股 ETF 趋势跟随的利润主要来自**尽早抓住拐点**，而拐点初期恰是低 R²、
   波动放大的阶段；等 R² 过 0.5、短窗平稳再进场，涨幅已走完且回撤保护
   换来的是踏空。首次实现就预登记、跑完即停，是为了让这个「负结果」本身
   可信，而不是又一轮事后挑参数。
2. **V1 vs MA44 的窗口翻转不是发现**：MA60 在 159943 上好于 MA44、在
   159901 上反过来 —— 这是均线窗口的敏感性，两个都是「在同一份数据上看
   过了才说话」的事后观察。改用哪个窗口都需要 walk-forward 证据，本节
   不改既有登记方案（MA44）。
3. **多因子择时的「已试」记录到此为止**：单标的时序形态下不再往里加
   因子/变体。R² / CV 保留在 registry 里（截面合成场景仍是合法用途，
   见 3.4），但**不进择时信号**。

### 70/30 组合 + A 股袖子切换：预登记方案未通过（2026-11-11）

P2 证明「在单一 ETF 上加 R²/CV 质量票」是负贡献，但那只回答了**信号层**。
配置层还剩一个没答的问题：**不择时纳指腿，只把 30% 的 A 股袖子做成
「默认 512890、159943 的 MA44 触发时切过去」，能不能在不牺牲年化的前提下
压低回撤？** 方案在跑之前写死在 `scripts/etf_portfolio_switch.py` docstring：

* 100 万，513100 70 万 + A 股袖子 30 万；**不做 70/30 再平衡**，两腿独立
  记账、各自复利；
* 袖子默认 512890（红利低波）；159943 的**已登记 MA44 状态信号**为 1 时
  切到 159943，回到 0 时切回 512890。不重调周期，不扫描权重；
* T 日收盘定信号、T+1 开盘成交（lag=1）；ETF T+0，允许同日卖出旧腿后
  立即买入新腿；旧腿未卖完不买新腿，目标腿不可成交时整个切换推迟；
* 成本用 `etf_cost_profile`（佣金 2.5bp/边 + 滑点 2bp + 价差 0.5bp + 二次
  冲击），规则用 `etf_exchange_rule`（整手 100、涨跌停 ±10%、单日成交量
  上限 10%、T+0）。两次换手都计入；
* 四条预登记对比：组合A（70/30 买入持有）、组合B（70/30 + 袖子切换）、
  袖子A（30 万 512890）、袖子B（30 万袖子切换）。另报单腿分解，仅用于
  解释，不参与选择。

**窗口与数据。** 起点是 513100 与 512890 的首个共同 bar（2019-01-18），
终点取三者共同最后 bar（2026-11-10），共 1,892 个交易日（约 7.8 年）。
159943 的信号用其 2015-07 起的全历史预热，不截断预热段。

| 标的 | bar 数 | 区间 | 折算 | 分红 | 中位成交额 | 备注 |
|---|---|---|---|---|---|---|
| 513100 纳指 | 3,226 | 2013-07-31 ~ 2026-11-10 | 2022-01-14 ×5 | 0 | 0.734 亿 | QDII，人民币场内价 |
| 512890 红利低波 | 1,891 | 2019-01-18 ~ 2026-11-10 | 2021-10-25 ×2 | 0 | 0.211 亿 | 新浪 `u=0` |
| 159943 深证成指 | 2,755 | 2015-07-08 ~ 2026-11-10 | 2021-10-22 ×11.817 | 0 | **142 万** | corr 0.9324 / 跟踪误差 +1.77% |

**信号与执行。** 窗口内 159943 的 MA44 状态翻转 136 次，进攻 1,041 天 /
防御 851 天。袖子实际完成切换 122 次；另有 27 天在部分卖出后次日续卖，
期间信号翻回会把两次翻转合并成一次换腿，所以 136 次翻转只形成 122 次
切换。没有因「目标腿不可买 / 旧腿不可卖」而整天推迟（0 天）。买入被
成交量上限截断 31 次、卖出 27 次。

**四条预登记结果**（切换成本 = Σ佣金 + Σ冲击，滑点已含在成交价）：

| 策略 | CAGR | 夏普 | 最大回撤 | 暴露 | 期末 | 成交 | 平仓 | 胜率 | 切换 | 成本 |
|---|---|---|---|---|---|---|---|---|---|---|
| 组合A 70/30 买入持有 | **19.44%** | **0.871** | −23.75% | 99.99% | 400.43 万 | 2 | 0 | — | 0 | 332 元 |
| 组合B 70/30 + MA44 切换 | 19.03% | 0.839 | **−23.24%** | 94.01% | 389.97 万 | 273 | 149 | 41.6% | 122 | 31,768 元 |
| 袖子A 512890 买入持有 | **12.32%** | **0.608** | **−16.52%** | 99.99% | 74.32 万 | 1 | 0 | — | 0 | 75 元 |
| 袖子B MA44 切换 | 10.16% | 0.494 | −23.03% | 75.26% | 63.87 万 | 272 | 149 | 41.6% | 122 | 31,511 元 |

> 2026-11-11 追加修正 46b 后重跑（47 是再平衡脚本跑通时暴露的独立现金
> 校验 bug，不影响本节）。修正前：组合B 18.99% / 0.836 / −23.27% /
> 388.81 万 / 31,237 元；袖子B 9.90% / 0.479 / 62.70 万 / 30,980 元。
> 差额来自薄量卖出的冲击重定价，不改变结论。

* **组合B − 组合A**：CAGR −0.40pp、夏普 −0.032、最大回撤 +0.52pp（略浅）、
  成本 +31,436 元；
* **袖子B − 袖子A**：CAGR −2.16pp、夏普 −0.114、最大回撤 **−6.51pp（更深）**、
  成本 +31,436 元。

**结论：预登记的叠加层未通过。** 切换在组合层只把回撤压浅 0.52pp，
却付出 0.40pp 年化与 0.032 夏普；在袖子层则三项全输，回撤还深了 6.51pp。
31,436 元的增量成本约为初始资金的 3.14%，按 7.8 年简单摊是 **0.4pp/年**
量级 —— 仅这一项就接近组合层年化差（0.40pp）的全部。**跑完即停：
不因这个负结果去改权重、改均线周期、加再平衡频率。**

**负结果从哪来（分解，不是事后挑参数）。**

1. **进攻腿本身跑输防御腿。** 2019+ 价格口径：159943 买入持有 CAGR 8.09% /
   最大回撤 −44.68%，512890 买入持有是 12.32% / −16.52%。159943 在这个
   窗口里收益更低、回撤更深 —— 把它当「进攻腿」的前提就不成立。
2. **容量把「进攻」进一步打折。** 159943 日成交额中位数只有 142 万，30 万
   袖子在首日一次性买入只能成交 0.54%；窗口内买入被 cap 31 次、卖出 27 次。
   结果是进攻状态日平均仓位只有 **64.20%**，防御状态日 88.79%（最大 100%）。
   「信号说进攻」与「账本真的进攻」是两件事。
3. **成本是实打实的。** 组合B 共 273 笔成交（其中袖子 272 笔、122 次切换），
   成本 31,768 元 vs 组合A 的 332 元；增量 31,436 元。

**必须区分：叠加层被证伪 ≠ MA44 信号无效。**

* 159943 MA44 单腿 2019+（现有引擎、100 万）CAGR 4.71% / 夏普 0.201 /
  最大回撤 −23.36% / 暴露 30.03% / 143 笔成交 / 成本 33,957 元。
  它跑输 159943 买入持有的 8.09%，但回撤从 −44.68% 收到 −23.36% ——
  信号确实在做「减仓控回撤」，只是这个标的的收益不够覆盖成本与踏空；
* 袖子B 净 10.16% 高于 159943 买入持有的 8.09%，说明「MA44 进攻 + 512890
  防御」比一直持有 159943 好；它输给袖子A，是因为**默认腿 512890 本身
  就是更好的资产**，不是因为 MA44 在乱发信号；
* MA44 的登记证据主要来自 2016+（159943 3.27%、159901 7.93%）。本节用
  同一参数在 2019+ 复跑，没有换周期，也没有用 2019+ 的结果反向重选。

**锚点复现（跑 P3 前先确认引擎没变）**：159943 MA44 2016+ = 3.27% /
0.078 / −23.42% / 暴露 23.05% / 138 笔 / 成本 37,497 元；159901 MA44 2016+
= 7.93% / 0.371 / −25.29% / 暴露 52.32% / 83 笔 / 成本 75,391 元。与本节
「修 bug 后可信数字」一致；159943 MA44 2019+ 的 4.71% 也与独立探针一致。

**局限（按影响排序）。**

* 窗口只有 2019-01-18 起约 7.8 年，单一历史路径，没有样本外；结论只覆盖
  这一段时间的 70/30 与这一只进攻腿。
* 513100 / 512890 **不在** `ETF_INDEX`，没有跟踪指数可做交叉校验；只做了
  「后复权日收益 ≤ 10.5%」的物理上限检查，这不能替代指数相关性校验。
* 513100 是 QDII ETF，场内价含溢价/折价，且按 A 股时段成交；本脚本用
  人民币场内价，不建模美股盘后波动与 QDII 额度。
* 512890 在新浪 `hfq.js` 里 `u=0`，没有分红事件。若源端漏记红利，袖子A
  的收益被低估得比袖子B更多（袖子A 全程 100% 512890，袖子B 只有约 45%
  的交易日持有它）—— 这会让「切换跑输」的结论偏保守，但**不能**据此说
  切换有效。
* 159943 的容量约束是真实的：30 万袖子已经买不满，放大资金后进攻腿的
  平均仓位会更低，本脚本的数字不能外推到更大规模。
* 组合A/B 的基准分别是自身 / 组合A，袖子B 的基准是袖子A；`excess_cagr`
  回答的是「切换相对不切换」，不是相对纳指或某个市场指数。
* `ma44_ref` 参考行仍走 `run_timing` 的 `prev_close` 口径（用当日 close
  当前收），与 P3 主模拟的 `hfq_close.shift(1)` 不同；它只作量级对照，
  不参与任何结论。P3 主模拟的涨跌停/滑点判定用真实前收。

**未试（没有证据，不要外推）**：季度/月度再平衡、阈值再平衡、按波动率调
权重、159943 之外的进攻腿（例如容量更大的宽基）、A 股袖子做空/对冲、
513100 溢价折价建模、样本外滚动。P2 已证伪的 R²/CV 质量票不再进择时信号；
本节也没有扫描任何权重/周期。70/30 的半年/年度再平衡见下一节（事后探索，
不改变本节预登记结论）。

### 70/30 再平衡扩展：风险略降，救不了切换（事后探索，2026-11-11）

P3 跑完后用户追问：**同样的 70/30，如果每半年或每年把权重拉回 70/30，
结果会不会不同？** 这是 P3 之后的**事后探索**，不是预登记检验；P3 的结论
（切换跑输静态 70/30）不因本节改变。方案在跑之前写死在
`scripts/etf_portfolio_rebalance.py` docstring：

* 100 万，513100 70 万 + A 股袖子 30 万；袖子默认 512890，159943 的已登记
  MA44 执行信号为 1 时切换，规则/成本/撮合与 P3 完全一致；
* **只跑两个频率**：每 126 个交易日（半年）与每 252 个交易日（年度），
  首次再平衡分别在第 126 / 252 个交易日**开盘**；不跑季度/月度/阈值再平衡，
  不扫描权重；
* 再平衡日按当日开盘价估值，目标 70/30；偏离超过总市值 0.5% 才动手，
  成交后两腿权重都在 1% 内算完成；
* 切换与再平衡同日时**先完成切换，再做再平衡**；切换未完成则跳过并记录，
  不追补；单次只做一次尝试，卖不完的现金留在腿内。

**结果（成本 = Σ佣金 + Σ冲击；已含 46b/47 修正）：**

| 策略 | CAGR | 夏普 | 最大回撤 | 期末 | 成交 | 切换 | 再平衡 | 成本 |
|---|---|---|---|---|---|---|---|---|
| 组合A 70/30 不再平衡 | 19.44% | 0.871 | −23.75% | 400.43 万 | 2 | 0 | 0 | 332 元 |
| 组合B 70/30 + MA44 不再平衡 | 19.03% | 0.839 | −23.24% | 389.97 万 | 273 | 122 | 0 | 31,768 元 |
| 70/30 半年再平衡 | 19.31% | 0.898 | **−22.51%** | 397.25 万 | 26 | 0 | 15 | 729 元 |
| 70/30 + MA44 半年再平衡 | 18.44% | 0.865 | −21.37% | 375.17 万 | 298 | 122 | 15 | 44,633 元 |
| 70/30 年度再平衡 | 19.40% | **0.902** | **−22.51%** | 399.47 万 | 14 | 0 | 7 | 671 元 |
| 70/30 + MA44 年度再平衡 | 18.54% | 0.866 | −21.37% | 377.50 万 | 290 | 122 | 7 | 44,107 元 |

* **不切换版**：半年 CAGR −0.12pp / 夏普 +0.028 / 回撤浅 1.24pp / 成本 +397 元；
  年度 −0.04pp / +0.031 / 浅 1.24pp / +340 元。年化几乎不变，风险指标小幅
  改善 —— 这是再平衡**唯一**站得住的收益。
* **切换版**：半年 CAGR −0.59pp / 夏普 +0.026 / 回撤浅 1.87pp / 成本 +12,865 元；
  年度 −0.49pp / +0.027 / 浅 1.86pp / +12,339 元。**仍然显著跑输组合A**
  （18.44%/18.54% vs 19.44%），再平衡救不了 P3 的负结论。
* 半年与年度之间只差 0.09pp 年化 / 0.004 夏普，**不构成「哪个频率更好」的
  证据**；两个频率都是用户指定的。

**再平衡诊断。** 半年 A：`ok 12 / within tolerance 3`，再平衡后 |纳指权重−70%|
平均 0.05%、最大 0.37%；半年 B：`ok 11 / within tolerance 4`，平均 0.06%、
最大 0.42%；年度 A：`ok 6 / within tolerance 1`，平均 0.06%、最大 0.33%；
年度 B：`ok 7`，平均 0.01%、最大 0.03%。没有出现 `partial` 或
`skipped: switch pending` —— 目标权重都拉到位了。

**切换版成本为什么多出 1.2 万（不是再平衡逻辑 bug）。** 用账本逐日估值
探针（不写结果文件）分解：

| 版本 | 袖子平均市值 | 期末袖子 | 袖子平均权重 |
|---|---|---|---|
| 组合B 不再平衡 | 41.1 万 | 63.9 万 | 20.72% |
| 组合B 半年再平衡 | 59.8 万 | 109.9 万 | 29.10% |
| 组合B 年度再平衡 | 58.6 万 | 109.9 万 | 28.39% |

再平衡把资金持续推回袖子，平均袖子资本从 41.1 万抬到约 59 万（+45%）。
切换成本与袖子资本近似同比例放大：31,768 × (59.8/41.1) ≈ 46,200 元，
与实测 44,633 元同量级。按标的拆：半年切换版 512890 约 23,459 元、
159943 约 20,780 元、513100 约 394 元。**根因不是成交价异常**：298 笔成交的
成交价相对当日开盘的最大偏离 0.125%（滑点 0.025% + 二次冲击），没有一笔
超过 ±12%，也没有重复交易。**根因是「再平衡把钱送进了一个高换手、
低容量的输家袖子」** —— 袖子越有钱，切换越贵。

**纳指对照（三种口径，不能混读）：**

| 序列 | CAGR | 夏普 | 最大回撤 | 期末 | 说明 |
|---|---|---|---|---|---|
| 513100 100 万买入持有 | **21.77%** | 0.832 | −28.57% | 465.87 万 | 人民币场内价，可投资参照 |
| 纳指100 ^NDX（美元价格） | 19.76% | 0.761 | **−35.56%** | 408.88 万 | 不含股息、不含汇率 |
| 纳指100 人民币折算 | 19.64% | 0.751 | −30.01% | 405.87 万 | ^NDX × 央行中间价，近似 |
| 70/30 年度再平衡 | 19.40% | **0.902** | −22.51% | 399.47 万 | 本节策略 |
| 70/30 半年再平衡 | 19.31% | 0.898 | −22.51% | 397.25 万 | 本节策略 |

* **不能说「三项全超纳指」**：70/30 再平衡的年化（19.31~19.40%）低于
  ^NDX 美元价格（19.76%）、人民币折算（19.64%）与 513100（21.77%），
  只是夏普更高、回撤更浅。
* 513100 的 21.77% 高于 ^NDX 的 19.76%，差额不能归因于策略：可能来自纳指
  成分股分红（价格指数不含股息）、QDII 场内溢价/折价、汇率与跟踪误差。
  513100 不是「纳指价格指数」，^NDX 也不是「纳指全收益」。
* 人民币折算用 `akshare.currency_boc_sina` 的央行中间价，按 A 股交易日
  ffill；不建模 QDII 额度、盘后波动与场内溢价。它只是一个近似参照。

**结论。** 对**不切换**的 70/30，半年/年度再平衡把夏普从 0.871 抬到
0.898/0.902、最大回撤从 −23.75% 收到 −22.51%，代价是年化 −0.04~−0.12pp
和几百元成本 —— 风险调整后略有改善，但没有改变「纳指腿是收益来源」这件事。
对**带 MA44 切换**的 70/30，再平衡反而把更多钱推入高换手袖子，成本增加
1.2 万，年化再降 0.5~0.6pp，**仍然跑输组合A**。如果目标是「用再平衡救 P3」，
答案是**没有**；如果目标是「降低静态 70/30 的回撤」，再平衡有一点用，但
幅度远小于直接持有 513100 与纳指的收益差。

**局限。** 7.8 年、单一历史路径、没有样本外；只跑了 126/252 两个频率，
没有季度/月度/阈值/波动率目标；513100/512890 无指数交叉校验；159943 容量
极低（中位成交额 142 万），30 万以上资金不能外推；^NDX 与人民币折算都不是
可投资组合，513100 才是可投资参照。**未试：** 季度/月度再平衡、阈值带、
按波动率调权重、其他进攻腿、QDII 溢价建模。

---

## 3.7 风险覆盖层（时序）：波动率目标 + 渐进回撤降仓（2026-12-27）

> 新增 `engine/risk_overlay.py`。补的是**横截面权重之外**的「整条曲线在
> 时间上打几折」—— `factors/portfolio.py` 管资产间权重，这一层管时序敞口。

四条硬约束，全部由本文件既有实测反推：

* **不清仓**：`sizing` 已证「回撤 > 15% 清仓」是最差一档（28.6% → 50.0%），
  故回撤层最低档设 **0.45**，且**默认关闭**（`dd_tiers=None`）；
* **滞后恢复**：降档后须回撤收窄 `recover` 才加回，防阈值附近反复止损；
* **计成本**：`apply_exposure` 按敞口换手扣成本，对应「永久降仓是纯亏」；
* **显式 lag**：第 t 日敞口只用 t-1 及之前信息，杜绝未来函数。

判据统一走 `overlay_summary`：`avg_exposure`（接近 1 = 机制空转）、
`sharpe_delta`、`max_dd_delta`、`est_cost` 四件一起看，缺一不可。
测试 `tests/test_risk_overlay.py`（19 项：无未来函数 / 清仓下限 / 滞后恢复 /
成本计量 / 合成取最小等）。

### 实测（真实双窗口，`scripts/risk_overlay_real.py`）

口径：`bench/` 真实收盘价、买入持有日净值（同样适用于任意策略的 `daily_nav`）；
参数 **15% / 60d / 5bp**；2016-2025 与 2020-2025 两窗、改善 = delta > 0。

| 标的 | 2016-25 夏普(前→后) | 2020-25 夏普(前→后) | 回撤(前→后) | 结论 |
|---|---|---|---|---|
| 纳指100 | 0.769→**0.787** | 0.713→**0.737** | −31.1%→**−20.7%** | ✅ 两窗双改善 |
| 红利低波 | 0.734→**0.796** | 0.657→**0.692** | −16.5%→**−14.7%** | ✅ 两窗双改善 |
| hs500 | 0.003→−0.119 | 0.252→0.032 | 略降 | ❌ 夏普两窗变差 |
| hs1000 | 0.041→−0.225 | 0.297→0.034 | −51.0%→−45.3% | ❌ 夏普两窗变差 |
| 芯片 | 0.219→0.110 | （数据期一致） | −61.6%→−40.1% | ❌ 夏普变差 |
| 酒 | 0.484→0.200 | 0.350→−0.044 | −46.3%→−42.3% | ❌ 夏普变差 |

**结论：波动率目标是「条件有效」**——只在「趋势 / 低波」资产（纳指100、红利低波）
两窗都双改善；在宽基 A 股（hs500/hs1000）与高 β 行业 ETF 上**伤夏普**（虽降回撤）。
故不能对所有标的默认开，只能按标的选择。代价也真实：纳指100 年化 18.4% → 13.9%。

**回撤降仓层净负贡献**：纳指100 叠加后夏普 0.787→0.730 / 0.737→0.675，回撤仅
−20.71%→−20.43% —— 少 0.3pp 回撤、掉 0.06 夏普，坐实「默认关闭」。

---

# 第四部分：迁移中发现并修复的 bug

> 来源：`README.md`（原第 361~410 行）。旧项目也存在其中大部分。按严重度排列。
> 列为「历史」而非「使用说明」，所以从 README 移到这里。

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
| 45 | `assemble_metrics` 把买入持有**基准**净值当持仓市值算 `equity_exposure` | `weights = hold_value/strategy_value`：策略跑输基准越狠分母越小、比值越虚高 —— 实测 159943 深证成指 ETF（MA44/2016+，策略净值 0.53 vs 基准 1.22）报出满仓/空仓二态策略 **243.84% 仓位暴露**。修法：`timing_to_frames` 新增 `position_value` 列（真实持仓市值），`assemble_metrics` 优先用它、无该列才回退 |
| 46 | `apply_slippage` 的 docstring 承诺「价格被涨跌停夹住」但实现只有下限 `max(adj,1e-6)` | 二次冲击是外推模型，低量日 participation 远大于 1 时不夹会成交出荒谬价格 —— 实测 159943 2016-09-30（当日仅 2178 股成交）外推买价是市价的 **70 倍**（~21 元的 bar 成交在 1519 元），单日把净值打穿到 −68.83%。修法：①夹回涨跌停板内（兑现 docstring 承诺）；②股数被 `volume_cap` 压小后按**封顶后真实成交额**重定价（旧代码按「计划预算」定价，为没买到的份额也付了极限冲击） |
| 46b | 46 的「封顶后重定价」只修了 `buy`，`sell` 仍按**计划卖出股数**算冲击 | 薄量日卖出价被压到当日最低价之外：实测 159943 2019-01-30 计划卖 3500 股、成交量上限只允许 400 股，卖出价算成 7.53（当日开盘 8.037、最低 8.037，−6.27%），凭空多扣 6.3% 冲击。修法：`sell` 先按价格/涨跌停判可交易，成交量上限截断后用 **`sell_shares * px`** 重算滑点/冲击，与 `buy` 对称 |
| 47 | `Exchange.buy` 的现金校验只减**一手** | 预算贴着现金时，整手取整后仍可能被佣金/尾差顶穿。实测 2026-04-10 512890：预算 973,031.60、一手 236 元、佣金 243 元，减一手后仍差 4.39 元，旧实现直接成交，账本现金变负。修法：循环减手直到 `amount + commission <= cash - spent`，减到 0 手则记 `NOT_ENOUGH_CASH` |
