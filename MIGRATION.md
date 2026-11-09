# 迁移进度清单（quant_code → quant1）

> 目标：旧项目 109 个文件 / 36,158 行 / 571 个 API **全部在新项目实现**，
> 完成后删除旧项目。
>
> 每完成一项打 `[x]`，并标注新项目文件名。

## 状态图例

- `[ ]` 未开始
- `[~]` 进行中
- `[x]` 已完成且有测试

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
| `[ ]` | `update_all.py` | 835 | `fetch/pipeline.py` | 全量更新调度 |
| `[ ]` | `update_finance.py` | 795 | `fetch/finance_pipeline.py` | 财务更新调度 |

## 第三批：数据维护（`quant1/data/`）

| 状态 | 旧文件 | 行数 | 新文件 | 说明 |
|---|---|---|---|---|
| `[x]` | `integrity.py` | 633 | `data/integrity.py` | 7 项完整性守卫 |
| `[x]` | `freshness.py` | 383 | `data/freshness.py` | 新鲜度快照 |
| `[x]` | `compact_history.py` | 321 | `data/compact.py` | 裁剪 + 空间回收 |
| `[x]` | `compact_stocks_table.py` | 167 | `data/compact.py` | optimize() |
| `[x]` | `create_big_table.py` | 513 | `data/big_table.py` | 宽表 + PIT + 增量 |
| `[ ]` | `rebuild_database.py` | 116 | `data/rebuild.py` | 重建库 |
| `[ ]` | `stock_screen.py` | 441 | `data/screen.py` | 粗筛池 |

## 第四批：回测引擎（`quant1/backtest/`）

| 状态 | 旧文件 | 行数 | 新文件 | 说明 |
|---|---|---|---|---|
| `[x]` | `cerebro.py` 部分 | 525 | `engine/exchange.py` | 撮合（已重写并增强） |
| `[x]` | `cerebro.py` 部分 | — | `engine/sizing.py` | 仓位 |
| `[x]` | `engine.py` | 104 | `backtest/timing.py` | 单标的择时引擎 |
| `[ ]` | `cerebro_numba.py` | 476 | `backtest/numba.py` | numba 加速 |
| `[ ]` | `data_handler.py` | 264 | `backtest/data_handler.py` | 数据适配 |
| `[x]` | `price_basis.py` | 129 | `backtest/price_basis.py` | 价格基准（唯一口径） |

## 第五批：因子层（`quant1/factors/`）

| 状态 | 旧文件 | 行数 | 新文件 | 说明 |
|---|---|---|---|---|
| `[x]` | `factor_calc.py` 部分 | — | `factors/library.py` | 33 个基础因子（表达式化） |
| `[x]` | `etf_adjust.py` | 262 | `data/price_fix.py` | 份额折算（已增强） |
| `[x]` | `formula_alphas.py` | 981 | `factors/alphas.py` | 101 alpha（公式体数据表） |
| `[x]` | `formula_ops.py` | 434 | `factors/ops.py` | 19 个算子（逐位一致） |
| `[-]` | `formula_kernels.py` | 216 | — | **有意删除**：numba 内核，纯 numpy 更快（见 ops.py） |
| `[x]` | `formula_panel.py` | 201 | `factors/alphas.py` | AlphaPanel |
| `[x]` | `registry.py` | 589 | `factors/registry.py` | 159 因子注册表 |
| `[x]` | `factor_ic.py` | 848 | `factors/ic.py` | IC/IR（全市场逐位一致） |
| `[x]` | `ic_confidence.py` | 227 | `factors/ic_confidence.py` | 移动块自助法（逐位一致） |
| `[x]` | `multiple_testing.py` | 269 | `factors/multiple_testing.py` | Bonferroni/Holm/BHY |
| `[x]` | `cross_section.py` | 404 | `factors/cross_section.py` | 正交化 + 中性化（逐位一致） |
| `[ ]` | `factor_store.py` | 1040 | `factors/store.py` | 因子存储 |
| `[ ]` | `factor_dashboard.py` | 2173 | `factors/dashboard.py` | 看板（拆分） |
| `[ ]` | `full_market.py` | 598 | `factors/full_market.py` | 全市场扫描 |
| `[x]` | `group_engine.py` | 813 | `factors/groups.py` | 分组回测（含涨跌停掩码） |
| `[x]` | `portfolio_opt.py` | 338 | `factors/portfolio.py` | 4 种权重方法（逐位一致） |
| `[ ]` | `position_sizing.py` | 389 | `engine/sizing.py` | 仓位（已迁移） |
| `[x]` | `backtest_audit.py` | 276 | `factors/audit.py` | 回测审计（修日期错配/NaN/`ok` 三态 / CAGR 逐位口径；maxdiff 0） |
| `[x]` | `etf_universe.py` | 442 | `factors/universe.py` | ETF 池（修 hfq 全空静默失效） |
| `[-]` | `native_backend.py` | 113 | — | **有意删除**：Rust 探针，未进生产链路 |
| `[ ]` | `score_stock.py` | 244 | `factors/scoring.py` | 打分 |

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
| `[ ]` | `factor_zoo.py` | 1597 | `scripts/zoo.py` | 因子动物园 |
| `[ ]` | `ic_on_screen.py` | 314 | `scripts/ic_screen.py` | 粗筛 IC |
| `[ ]` | `ic_is_oos.py` | 557 | `scripts/ic_is_oos.py` | IS/OOS |
| `[ ]` | `composite_on_screen.py` | 515 | `scripts/composite.py` | 组合回测 |
| `[ ]` | `multi_factor_vs_ndx.py` | 576 | `scripts/vs_benchmark.py` | 对基准 |
| `[ ]` | `param_sweep.py` | 410 | `scripts/sweep.py` | 参数扫描 |
| `[ ]` | `weekly_holding_compare.py` | 679 | `scripts/weekly.py` | 周度对比 |
| `[ ]` | `value_filter_experiment.py` | 318 | `scripts/value_filter.py` | 价值过滤 |
| `[ ]` | `backfill_gap.py` | 222 | `scripts/backfill.py` | 补缺 |
| `[ ]` | `clean_outputs.py` | 89 | `scripts/clean.py` | 清理 |
| `[ ]` | `etf_*.py` | 1430 | `scripts/etf.py` | ETF 系列（合并） |
| `[ ]` | `export_strategy_library.py` | 115 | `scripts/export.py` | 导出 |

## 第九批：Web（`quant1/web/`）

| 状态 | 旧文件 | 行数 | 新文件 | 说明 |
|---|---|---|---|---|
| `[ ]` | `server.py` | 445 | `web/server.py` | FastAPI |
| `[ ]` | `job_manager.py` | 198 | `web/jobs.py` | 任务管理 |
| `[ ]` | `job_tasks.py` | 305 | `web/tasks.py` | 任务定义 |
| `[ ]` | `table_payload.py` | 166 | `web/payload.py` | 表格序列化 |
| `[ ]` | `__main__.py` | 62 | `web/__main__.py` | 启动入口 |

## 第十批：工具（顶层）

| 状态 | 旧文件 | 行数 | 新文件 | 说明 |
|---|---|---|---|---|
| `[x]` | `config.py` | 137 | `quant1/config.py` | 配置 + 费率档 |
| `[x]` | `fees.py` | 65 | `quant1/config.py` | commission() |
| `[x]` | `indicators.py` + `data_handler` | 487+175 | `factors/indicators.py` | 31 列指标，与旧版逐值一致 |
| `[ ]` | `stock_code.py` | 136 | `quant1/data/codes.py` | 代码标准化 |
| `[ ]` | `path_all.py` | 85 | `quant1/paths.py` | 路径 |

---

## 迁移原则

1. **不是复制，是重写**：每个文件都要问「旧实现有什么坑，新实现怎么避免」。
2. **保持数字一致**：涉及计算的模块（因子、IC、绩效）必须有对照测试，
   用同一份数据跑新旧两版，确认数字一致才算完成。
3. **删除的前提**：全部 `[x]` + 对照测试通过 + 旧项目所有测试的等价覆盖。
4. **共用同一个 DuckDB**：新项目不重新下载数据。

## 当前进度

- 已完成：**58 / 109 个文件**（另 2 个有意删除）
- 已完成行数：约 18,738 / 34,657（**54.1%**）
- 新项目实际代码：59 个文件 / 20,800 行（含新增拆分与增强）
- 测试：**978 个通过 + 10 network 单独跑**（25 个测试文件 / 9,152 行）
- 本轮对照：`factors/audit.py` 新旧 `np.array_equal` 全 True，maxdiff **0.000e+00**（5 组流动性 / 3 组分段 CAGR / 24 组邻居 / 200 组常规 + 500 组极端 CAGR 来源）
- 下一批：`factor_store.py` 1040（因子存储）/ `factor_dashboard.py` 2173（拆分）/ `score_stock.py` 244
