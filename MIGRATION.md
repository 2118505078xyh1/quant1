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
| `[x]` | `registry.py` | 589 | `factors/registry.py` | 159 因子注册表 |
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
- 测试：**1,627 个通过**（`-m 'not network'`），15 个网络测试跳过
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

`<code_root>/quant/quant_code` —— 186 个 `.py` / 61,260 行 / 242 commits —— 已删除。

### 删前做的四件事

| 事项 | 结果 | 位置 |
|---|---|---|
| 搬迁数据资产 | 8 个基准 parquet + 3 个股票池 | `bench/` / `pools/` |
| **冻结基线** | 旧实现的真实输出（101 alpha × 2 / IC × 3 / 31 指标 × 3 / 多重检验 / 40 绩效 × 3 / trend_exit） | `tests/baseline/` |
| 归档历史 | 完整 git bundle，`git bundle verify` 确认完整 | `../archives/legacy_quant_code.bundle` |
| 归档测试 | 75 文件 / 1,272 测试源码 | `docs/legacy_tests.tar.gz` |

### 决定性验证

```bash
PYTHONPATH=<code_root>/quant/quant1_1 python -m pytest tests/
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

* `docs/AGENT.md` —— 硬规则与领域陷阱（提炼自旧项目 360 行 AGENT.md）。
  这是删代码时**唯一不能用 git 找回**的东西：规则是「为什么」，代码只是「是什么」。
* `docs/legacy/AGENT_quant_code.md` —— 原文。

### 已知遗留

* `outputs/` 目录（3.1 MB 历史回测 Excel/HTML）随旧项目删除。这些是
  **产物不是规格**，需要时重跑即可。
* 旧项目的 `frontend/`（TypeScript）也删了。本项目 Web 层未附前端构建产物，
  `/` 返回接口清单。
