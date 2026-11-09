# AGENT.md — 量化研究项目 (quant_code)

> 给 AI Agent / 维护者看的**唯一权威说明**，只写**当前仍生效的约束**。
> 改代码前先读本文件；新增文件后同步 §1.1 与 §3。
> 📜 逐轮修复历史（含踩坑与实测数字）见 [`docs/history.md`](docs/history.md) 附录 A/B/C —— 排查「这坑以前踩过没」才需要查。

## 仓库文档硬约束（**超上限必须压缩**）

| 文件 | 上限 | 读者 | 内容 |
|---|---|---|---|
| `README.md` | **≤ 500 行** | **人** | 数据库表名/列名 · 靠什么评估因子 · 靠什么评估策略 · 安装与跑法 |
| `AGENT.md`（本文件） | **≤ 360 行** | **AI** | 当前仍生效的硬约束（口径 / 时序 / 陷阱 / 工作准则） |
| `docs/history*.md` | **≤ 3 份，每份 ≤ 3000 行** | **AI** | 逐轮修复历史 + 研究实验全文（附录 A/B/C） |

- **全仓只允许这几类 `.md`**：`README.md` / `AGENT.md` / `docs/history*.md`（`history.md`、`history-2.md`、`history-3.md`），其余并入它们，不新建。
- **历史档案满了就开下一份**（最多 3 份）：单份 3000 行顶满时新建 `docs/history-N.md` 继续写，**不要删旧内容、也不要把段落压成不可读的一整行**；到 3 份还满才合并。
- **压缩规则**：证据、实验数字、长论证一律下沉到历史档案；本文件与 README 只留**结论与判据**。
- **为什么 `AGENT.md` 是 360 而不是 300**：原来的 300 行初衷是「别让约定被历史记录淹没」（当年本文件涨到 2116 行，其中 1503 行是历史）。那个目的**已经达到**——现在 300 行全是活约定、零历史记录。但活约束的数量随项目复杂度单调增长，而压缩只能删「已失效的内容」、删不掉「仍然有效的约束」。卡在正好 300 行时，每加一条新约束就得删一条仍有效的旧约束 —— 正是压缩规则想避免的事。留 60 行余量（约 4~6 轮新增约定）比每次都精确压到 300 更符合初衷。**历史档案的 3000 行上限不变**。
- 引用旧文档路径（`docs/audit-2026.md` 等）改指 `docs/history*.md` 附录。校验见 `tests/test_repo_hygiene.py` 的 `test_only_three_markdown_files`（份数 ≤3）+ `test_doc_line_limits`（行数）。

## 1. 项目定位

A 股量化研究工具箱。时间尺度：日/周/月/年频。**不是**生产级交易系统，无实盘下单接口。

### 1.0 项目目标与验收协议（**改动任何策略/因子结果后必重新对照**）

| | 目标 | 为什么这么拆 |
|---|---|---|
| **主目标** | 扣费 + 走前口径，**跑赢 A 股基准**（全分组均值 / hs300），并提高信息比率 | 这是选股真正负责的部分，可被因子研究直接影响 |
| **拉伸目标** | 绝对收益与夏普追平纳指 | 与主目标**不同赛道**：策略对纳指 **beta 0.11 / R² 0.02**，靠的是**资产配置**而非选股 |

**验收硬约束（违反则结论作废）**：

1. **不得挑窗口**：必须**同时**报告 **2016–2025** 与 **2020–2025**，**两段同号**才算达标。
2. **22 年窗口（2004–2025）的 +8.38pp 禁止作为达成证据** —— 那 8.38pp 全部来自 2015 单年 +115.60%，剔除后立刻变 **−11.92pp**。这与第 104 轮「不能从扫描里挑最高那个」是同一条原则的延伸。
3. **`alpha` 不得单独采信**：对低相关基准（R²<0.05）回归出的截距是**伪 alpha**（实测 vs 纳指 +12.55%/年、R²=0.018）。只认「vs 全分组均值」（现 **+0.42%/年、t=0.63、不显著**）。
4. 对标纳指统计上极难：B2 实测 25,214 次回测里同量级（≥10 年）**只有 0.27%** 跑赢。不要因为某次扫描好看就宣布达成。

### 1.1 目录结构（**扁平，无二级目录**）

```
data/       数据层 : 抓取 + 入库 + 交易日闸门 + 增量维护 + 选股 + HTTP 客户端
backtest/   回测层 : 撮合引擎(Python/numba) + 指标计算
strategy/   策略   : SMA/DMA/唐奇安/布林带/MACD + runner 执行器 + eg 端到端 + 批量回测
factors/    因子   : IC/ICIR/IR + 选股打分 + 看板计算层 + 截面预处理 + 全市场扫描
metrics/    评估+报告 : 绩效指标 + HTML/PNG/控制台输出 + 年度归因
web/        Web 层 : FastAPI 后端(job_manager/table_payload/job_tasks/server) + dist/(vite 产物)
frontend/   前端源码(产物输出到 web/dist/)   dsh-plugin/ DSH 面板插件(**可选**, 非运行依赖)
scripts/    运维 + 研究脚本(详见 §3 末段: 粗筛 IC / 组合回测 / 参数扫描 / 因子动物园)
tests/      回归测试   bench/ 基准指数 parquet(8 份)   docs/ **只放 history*.md**
run_ui.bat  Windows 双击启动器(CRLF)
```

> **约定：目录最多一层**，禁止二级包 —— `tests/test_packaging.py::test_no_nested_packages` 强制校验。
> **命名消歧**（扁平靠前缀）：`stock_a_*` 行情源 · `finance_*` 财务源 · `get_code` 代码池 · `chose_stock*` 选股 · `performance*` 绩效 · `SMA_*`/`DMA_*` 策略 · `multi_*` 批量回测 · `batch_*` 批量公共设施。
> **顶层松散文件**：`path_all.py`(唯一路径源) `config.py`(默认参数) `stock_code.py`(代码标准化) `indicators.py`(指标清单)。
> ⚠️ 同目录**改名**不影响 `Path(__file__).parent`；**跨目录移动**才需重算层数。

**核心链路**：抓取(`data/stock_a_*.py`) → parquet → DuckDB → `get_data_from_db()` → `{code: DataFrame}`
→ `Strategy.generate_signal()` 加 `buy`/`sell` 布尔列 → `backtest.engine`（Numba 可选 / `Cerebro` 回退）
→ 净值+交易表 → `metrics.calculate_performance_metrics_multi()` → 报告（控制台/HTML/PNG）。

## 2. 快速开始

```bash
pip install -e ".[all]"         # 装齐 fetch+web+speed+dev；纯回测用 pip install -e .
pytest                          # 全量回归（pytest-xdist 并行 + 逐文件隔离检查，约 37s）
QUANT_SKIP_ISOLATION=1 pytest   # 跳过隔离检查（约 17s，日常迭代用）
QUANT_RUN_SLOW=1 pytest         # 连慢用例一起跑（CI 用，约 40s）
python -m quant_code.web        # 独立启动 Web 界面（不需要 DSH，127.0.0.1:8000）
```

可选后端（numba / cupy）均「装了才启用」，缺了不阻断安装导入。本目录即仓库根（`.git` 在此），`pyproject.toml` 靠 `[tool.setuptools.package-dir]` 映射为 `quant_code` 包。

**依赖**：`pyproject.toml` 是唯一事实来源，`requirements.txt` 是其派生清单，两份由 `tests/test_requirements.py`
强制一致（还**扫描全仓每个第三方 import**）。**运行时依赖刻意压到 6 个**：`numpy` `pandas` `duckdb`
`pyarrow` `requests` `matplotlib`；抓取包拆到 `fetch` extra。可选组 `fetch` `web` `speed` `gpu` `dev` `all`（**不含 gpu**）。

数据目录由 `path_all.py` 推导，`QUANT_DATA_ROOT` 可覆盖（`project_data_path` = `<repo>/data/`，`stocks_data_*` / `stocks_database_path` 都在它下面）。
> 空串/纯空白**视为未设置**（否则 `Path("")` 变成工作目录，数据静默落错地方）；覆盖会展开 `~`，契约由 `tests/test_path_all.py` 断言。**禁止**写死 `D:/quant/...`。

## 3. 文件清单

> 下表仅列**活代码**。`legacy/` 与 `examples/` 已在第 101 轮删除，复原方法见 `docs/history.md` 附录 C 末段。

**根级 / `backtest/` / `metrics/`**

| 文件 | 职责 |
|---|---|
| `path_all.py` / `stock_code.py` / `config.py` / `indicators.py` | **唯一**路径来源（含 `file_size_mb`）/ **唯一**代码标准化 / 全局默认参数 / **唯一**指标清单（主副图 20 项 + 参数区间） |
| `backtest/cerebro.py` | 现行撮合引擎 + `calc_buy_size()`（**仓位计算唯一来源**）；`cerebro_numba` 是加速版（同口径）；`cerebro_pyd`/C++ 链路已删 |
| `backtest/engine.py` / `data_handler.py` | `run_engine()` 统一加速适配（优先 Numba，缺依赖回退）/ 按 `indicators.py` 清单算全部指标列（参数扁平化，兼容旧嵌套写法） |
| `metrics/performance_multi.py` / `performance.py` | ✅ **绩效权威实现** `calculate_performance_metrics_multi()` / 兼容薄壳（零调用） |
| `metrics/html_report.py` / `to_string.py` / `plotting.py` / `score_strategy.py` / `attribution.py` | HTML / 控制台 / 净值图 / 策略评分 / 年度归因+滚动窗口+公共 `cagr()`/`max_drawdown()`（**从同一条净值曲线切分**，不重跑回测） |

**`data/`（数据层）**

| 文件 | 职责 |
|---|---|
| `get_alldata_from_db.py` | ✅ 读库入口 `get_data_from_db()` |
| `duckdb_database.py` / `create_big_table.py` | 建表/入库/去重（`ingest_finance()` **按列名插入**）/ 生成宽表（**按列名** `INSERT ... BY NAME`，防列顺序漂移导致静默错列） |
| `update_all.py` | ✅ **一站式增量入口**，含 `rebuild_big_table()` / `resolve_as_of()` |
| `update_etf.py` / `factors/etf_adjust.py` / `factors/etf_universe.py` | ✅ **ETF 三件套**：① 抓取入库（`etf_data` 独立表，`upsert_etf` 幂等靠先按 code 删再插）；② **份额折算修复**（新浪不给 ETF 复权价，1691 只里 **234 只/410 次** >15% 折算跳变，不复权会让同指数 ETF 相关从 **0.99 掉到 0.025**，直接毁掉聚类；阈值 15%，**只修跳变不修分红**）；③ 标的池筛选+相关性聚类（规模用**成交额中位数**代理 —— 库内 `outstanding_market` 覆盖率 0%；**门槛越高代表越分散**，与「分类越细越好」相反） |
| `update_finance.py` | 财务抓取（同花顺）。**重试只在本层**：调 `get_deal_finance_a_ths(code, retries=0)`，否则 3×3=9 次请求 |
| `stock_a_sina.py` / `market_clock.py` | 行情抓取（新浪，**3 请求/只**；`py_mini_racer` 惰性导入）/ A 股交易日闸门（交易日 15:10 前默认禁止抓当天行情） |
| `http_client.py` | ✅ **全部 HTTP 的唯一出口**：线程本地 Session + 超时 + 状态码 + 有限重试（5xx/429 才重试，指数退避带抖动） |
| `finance_ths.py` / `finance_sina.py` | 同花顺源（`to_float()` 是**单位换算唯一权威**）/ 新浪源（**补 ROA**） |
| `get_code.py` | ✅ 代码池（**行情口径 + 财务口径合并**：`date` 取行情、`report_date` 取财报） |
| `delisted.py` | ✅ **退市股回补**：337 只 A 股（沪 154 + 深 183，**排除 B 股**）；**必须同时补财务**（缺财务会让大表静默丢行）；名单有进程内缓存 |
| `freshness.py` / `integrity.py` | ✅「库有多新」（落后天数/披露期/落后清单）/ ✅「库有多可信」（幸存者偏差·**比例判据** / 面板密度 / 断层 / 涨跌幅越界）。均为纯查询层；另有 `chose_stock1`(快照选股) 与 `download_finance`(旧财务链路) |
| `stock_screen.py` | ✅ **选股粗筛**（逐日滚动市值前 N + PE 区间）。`screened_long_frame()` 的排名**必须** `PARTITION BY date` —— 用最终名单回看历史会引入前视偏差（实测 2015 年混进 911 只尚未上市的股票） |
| `db_utils.py` | ✅ DuckDB 取值唯一处理点：`scalar()` 零行返 `None` / `required_scalar()` 零行断言。**聚合查询永远返回一行**（空表给 `(0,)`），所以「可能为 None」的说法对 `count(*)` 不成立 |
| `compact_history.py` | 历史裁剪（`--since` 含起点 / `--min-market-cap` 可选）。⚠️ **用市值删数据会拆掉幸存者偏差防线**：248 只退市股里 246 只无股本数据，按市值筛会删掉其中 99.2% |

> ⚠️ `finance_ths.get_deal_finance_a_ths` 的 **`target_cols` 直接决定下游大表哪些列有值**：
> 实测源端返回 25 列而只取 13 列，把 `扣非净利润` 等 12 列静默丢弃，导致 `Core_NP` 覆盖率 **0%**。
> 已补回，由 `test_finance_columns.py` 守护。

**`strategy/` `factors/` `web/`**

| 文件 | 职责 |
|---|---|
| `strategy/runner.py` / `eg_alone.py` | ✅ **回测执行器（CLI/Web 共用）** —— 两条入口数字必然一致的原因 / 端到端示例（DMA，`--bench hs300\|none`） |
| `strategy/SMA_class.py` / `DMA_class.py` / `BOLL_class.py` / `DONCHIAN_class.py` / `MACD_class.py` | 策略实现（用 `pre_close` 算指标 → bar `i` 开盘成交）；**只保留 v3 / 现行实现** |
| `strategy/signals.py` | 策略共用：行情列/复权价校验、唐奇安/布林带突破事件判定（**唯一实现**） |
| `strategy/multi_stocks_*.py` / `batch_common.py` | 批量回测 / **唯一** `setup_logging_for_process` / **唯一** `run_sma_period_grid`；`multi_stocks_dma` 走 `all_data=None` 按需查库（勿改回预加载：每组参数重传 ~62MB×股票数）；`multi_alone_sma` **故意不开进程池**（建池 0.94s > 计算 0.61s） |
| `factors/score_stock.py` | ✅ **选股打分权威**（9 因子 `FACTOR_WEIGHTS`；PE/PB 反向） |
| `factors/cross_section.py` | 截面预处理与风格剥离：`orthogonalize_factors(rank_space=)` `neutralize_factors(industry_col=, size_col=)`；`FactorSpec` 定义在这里 |
| `factors/factor_dashboard.py` | 因子看板纯计算层：去相关 / 正交化 / 中性化 / IC 筛选 / 多因子合成 / 滚动选择 / **走前复合** / 年度归因；**元数据注册表** `FACTOR_META`。`load_cross_section(max_codes>0)` 按代码 **md5** 抽样（勿改回 `ORDER BY code`，否则只覆盖 `000/001`）；`build_factor_dataframe(..., inplace=True)` 复用入参，默认仍不改入参；`factor_ic_table(..., end_date=)` 用**截断面板**算训练期 IC，不再复制整段长表 |
| `factors/factor_calc.py` / `factor_ic.py` | 因子**构造** / **IC 内核**，原同一个文件 `info_coefficient.py` 按职责拆开。`_ic_series(step=)` 支持**重叠窗口**；`_ICPanel` 用紧凑 `positions`+`int32` 行列，不再为截断行分配整表掩码；因子构造已全部改 `groupby().rolling()`。**`_PARALLEL_RANK_MIN_CELLS` 在 `factor_calc`、`_NUMBA_INNER_THREADS` 在 `factor_ic`** —— 改外层并行时必须分别改到正确的源模块，改错不报错、只让内层并行照旧开着（全市场 5.83s→10.70s） |
| `factors/group_engine.py` | 分组回测引擎 `EngineGroup(score_func=)` 是**自定义打分注入点**；`add_dataframe_period` 不复制整表（见 §10 引用陷阱）；`calc_information_ratio` |
| `factors/full_market.py` | ✅ 全市场多因子编排（加载→因子→IC→分组回测）+ `summary_frame`（10 列，含 `consistent` 一票否决）；**`train_end=None` 是走前，不是全样本** |
| `factors/multiple_testing.py` | ✅ **多重检验折算**（第一百一十八轮，Harvey-Liu-Zhu 2016）：`t_to_p` / `harvey_verdict`（门槛 **3.0 主 / 3.18 稳健**）/ `bonferroni` / `holm`（FWER）/ `bhy`（**BY 版**控制 FDR，因族内相关 0.34 需任意相关修正）/ `effective_trials` / `multiple_testing_report`。**ⓘ 算 t 值的两个坑**：① `IC_IR × sqrt(n)` 把 `step=1` 的重叠窗口当独立样本，虚高 **sqrt(freq)=4.5 倍**（不是 sqrt(5)）；② 不能复用落库的 `ci_*` 反推 SE（块长不足）。**必须重跑块自助法且块长=freq** —— 实测块自助 SE 是 iid 的 2.5~3.5 倍 |
| `factors/portfolio_opt.py` | ✅ **组合优化层**（第一百一十七轮）：`compute_weights(method=)` 支持 `equal` / `inv_vol` / `min_var`（后者走 `ledoit_wolf_shrink`，**必须收缩**，否则 N 大样本短时条件数 1e6 量级）+ `MAX_WEIGHT=0.10` 上限。**实测两种场景（A股内部 / A股×纳指）都是等权最优** —— 因子收益来源本身就是波动/流动性溢价，最小方差会把边际收益削掉；且等权在估计误差大时最稳健。**除非能证明协方差信息比收益信息更可靠，不要上优化** |
| `factors/backtest_audit.py` | ✅ **回测结果可信度审计**（第一百一十六轮）：`check_liquidity`（持仓成交额分位）/ `check_subperiod_split`（前后段最优是否同一）/ `check_param_neighbors`（相邻参数跌幅）/ `audit_backtest` + `format_audit`。**任何「好结果」落文档前先跑它**；注意它只验**结果特征**，验不了「用全样本挑参数」那类**流程违规**（后者靠 §9 第 12 条） |
| `web/job_manager.py` | 任务提交/执行/取消/历史；**池线程里的异常必须转成 `job.error`**（否则前端永远停在 running）；`full_market` / `factor_ic` 走独立**单线程**重任务池 |
| `web/job_tasks.py` | 每种任务调哪个既有函数。**不得在此重写任何算法**，否则 CLI/Web 数字会分叉 |
| `web/table_payload.py` / `web/server.py` | pandas → JSON（NaN/inf 必须变 `null`；长序列抽稀**保留末点**）/ FastAPI 路由 + 前端静态资源托管（`_WEB_DIST` 必须与 vite `outDir` 同一路径） |
| `frontend/` | 前端源码（`vite.config.ts` 的 `outDir` 指向 `web/dist/`、`src/` 7 页面 + `charts/{kline,indicators}.ts` + `components/IndicatorSettings.tsx` + `hooks/useJob.ts`）；`node_modules/` 不入库。**独立运行**由 FastAPI 直接托管，不依赖 DSH |
| `dsh-plugin/` | **可选** DSH 面板插件：`lib/backend.js`（解释器探测 + uvicorn 生命周期）/ `lib/index.js`（路由转发）/ `client.js`（面板 iframe）。只是 iframe 外壳，**不得成为前端启动/构建/测试的前置条件** |

> **Web 前端必须能独立运行**：`python -m quant_code.web` 直接托管 `web/dist`；`dsh-plugin/` 只是可选集成，不得成为启动、构建或测试的前置依赖。
> **计算层不得依赖任何 UI/Web 框架**（`update_finance.py` 只收 `progress`/`should_stop` 回调）；`{因子}_s` 存**已翻正**分位；`EngineGroup` 用 `np.array_split` → **group_0 = 得分最低组**。

**测试通用门**：模块级副作用、每个 def/class 必须有 docstring、三个 md 的数量与行数上限、已删死代码不得回潮；各文件要点见 `README.md` §「测试」。

## 4. 数据库 Schema

**完整列清单（4 张表逐列列出）见 `README.md` §「数据库」。** 本节只写**约束**。

| 表 | 列数 | 粒度 / 去重键 |
|---|---|---|
| `stocks_data` | 建表语句 **19** 列；**本机真实库 15 列** | `(code, date)` |
| `stocks_data_finance` | **25** 列 | `(report_date, report_code)` |
| `stocks_data_all` | **41** 列（宽表，**回测与因子唯一读的**） | `(code, date)` |
| `factor_report` | **22 列**（因子**回测**结果缓存） | `(factor, start, end, train_end, hold, n_hold)` |
| `factor_ic_report` / `factor_redundancy` | **21** 列（IC/ICIR + 置信区间）/ **8** 列（高相关因子对） | `(factor, start, end, freq, step, top_n, pe_min, pe_max)` / `(keep, drop, start, end, sample_dates, threshold)` |
| `etf_data` | **17 列**（ETF 行情 + 复权 + `iopv`/`premium`） | `(code, date)`；**独立表，不进宽表** |

- ⚠️ **`stocks_data` 的 19 vs 15 是真实分叉**：DDL 建 19 列（含 `pre_close`/`amplitude`/`pct_change`/`chg`），
  而行情 parquet 只有 15 列；本机库是**早年用 15 列建的**，`CREATE TABLE IF NOT EXISTS` 不改已有表 ⇒ **必须按列名 INSERT**，否则全新安装首次更新就报 `has 19 columns but 15 values were supplied`。
- `stocks_data_all` **无 `pre_close`/`pct_change`/`amplitude`/`chg`/行业列**。无行业列 ⇒
  `neutralize_factors(industry_col=)` **无数据源**；市值中性化可用 `outstanding_market`。
  > ⚠️ 但行业数据已**独立建表**：`industry_map` / `industry_dict`（`data/fetch_industry.py`），实测覆盖 **2121/2392 = 88.7%**。
  > alpha 的 `indneutralize` 走 `factors/factor_dashboard.py::_industry_series()` 读它；做通用截面行业中性化时照这条路径自备列，**不要再说「整个库没有行业数据」**。
  > 宽表本身不合并行业列是**故意的**：行业会变（重分类），合进日频宽表后就锁死了历史归属。
- **`turnover` 是小数**（`0.001742` = 0.1742%）。**含括号的列名必须加双引号**：`"净资产收益率(ROE)"`。
- **`publish_date` 是法定披露截止日**（Q1→4/30、H1→8/31、Q3→10/31、年报→次年 4/30），**不是实际披露日**。
  财务对齐**必须**用它：按 `report_date` 对齐 = 提前 4 个月知道业绩。
- `factor_report` 的 `train_end` 为 **`NULL` 表示样本内自洽（含前视）**；由 `factor_zoo` + `factor_store` 写入。
- **因子统一命名 `f1`..`f145`**（`factors/registry.py`），本地因子 / 101 alpha / **26** 个 zoo 因子**同一套编号，不拆身份/标签两列**（`f145`=`rng20`，第一百一十二轮新增，唯一用 `high`/`low` 路径的因子）。三张因子表的 `factor`/`keep`/`drop` 列里存的就是这个编号；写库时由 `factor_store._canonical_factor` → `registry.canonical` 归一，读路径**不再做任何名字转换**。旧名（`MV20`/`Alpha#69`/`vol20`）只保留在 `FactorDef.legacy` 里供查表，`migrate_factor_names()` 可把历史行一次性换算过来且不重算数字。**zoo 因子必须排在 alpha 之后**（`f19..f119` 与论文编号一一对应，插在中间会让 IC 历史行全部错位）；同义名进 `registry.ALIASES` 映射到既有编号，`rev_1m`（=`-ret20`）进 `DROPPED_DUPLICATES`，写库与迁移都是**删除**而不是改名。
- **IC 与回测分两张表**（`factor_ic_report` / `factor_report`）：前者每因子一行、字段是 IC/CI，后者是回测指标（`spread`/`top_excess`）。混用会让一半列恒空，且 `load_factor_reports` 按 `top_excess` 排序时 IC-only 行全沉底。
- `factor_ic_report` 的 **`ci_*` 列在输入不含 CI 时保留库内旧值**，不写 NULL —— 一次「只刷新 IC」的重跑不该抹掉已算好的区间。要清空用 `clear_ic_confidence()`。

## 5. 强制约定（写代码前必读）

### 5.1 列名与价格口径

- 行情列名统一**小写**；只有 Web 层（`web/server.py` 的 `/api/stock`）用大驼峰，边界由 `standardize_dataframe()` 转换。
- **因子计算与分组回测一律用 `hfq_close`**（原始 `close` 在除权日有假跳变）：因子层走
  `factors/factor_calc.py` 的 `_price()`；分组回测走 `EngineGroup(adjusted=True)`（**默认**）。
- **引擎默认也用后复权价**（`price_basis.DEFAULT_ADJUSTED = True`）。引擎**从不发放股息也不调整股数**，用不复权价会在除权日凭空产生向下跳空 —— 那不是亏损，而是「一部分市值变成了现金/股票」。`add_data(..., adjusted=None)` 沿用 `self.adjusted`；**缺 `hfq_*` 列时抛错，不静默退回**（静默退回会让净值低估 12%~23% 而报告看不出）；复现旧口径传 `adjusted=False` —— 与 `min_commission=0` 同一原则：**默认值必须正确，退回必须显式**。
- 原始 `open`/`close` 只用于**展示、涨跌幅和撮合引擎**。
- **涨跌停判定用原始价，分买卖方向**：涨停禁买（仍可卖）、跌停禁卖（仍可买）。判据是「**开盘价**已封板」（`open == high/low` 且涨跌幅达板块限制，复用 `integrity.py` 的 `LIMIT_*`），**不是** `high == low` —— 引擎按开盘价成交。一字板涨跌幅 0 视为停牌→双向锁；用复权价比 `high` 是**量纲错误**（实测把 90% 格子判成涨停）。

### 5.2 日期与代码

- 一律 `pd.to_datetime`；比较用 `pd.Timestamp`，不用裸字符串。股票代码 6 位字符串 `str.zfill(6)`，**不要用 int**（丢前导 0）。

### 5.3 信号时序（最易出错）

撮合**只允许使用「生成信号的那一根 K 线收盘时已经知道的信息」**。

| 情况 | 是否合法 | 成交价 |
|---|---|---|
| 信号只用 `pre_close`(=`close[i-1]`) 及其滚动均线 | ✅ | bar `i` 的 **Open** |
| 信号用了 bar `i` 的 `close` / 基于 `close[i]` 的均线 | ❌ 未来函数 | 必须 bar `i+1` 的 **Open** |

`pnl` 口径：**只有已平仓交易计入**（`action == "sell"`），期末浮动盈亏单列。

### 5.4 佣金与滑点（**收敛到 `config.py` 单一事实来源**）

| 常量 | 值 | 含义 |
|---|---|---|
| `DEFAULT_BUY_COMM` / `DEFAULT_SELL_COMM` | `0.0003` / `0.0008` | 买入 / 卖出总费率 |
| `DEFAULT_STAMP_TAX_RATE` | `0.0005` | 印花税（**仅卖出**） |
| `MIN_COMMISSION` | `5.0` | **单笔最低佣金（元）** |
| `DEFAULT_CASH_USAGE_RATIO` / `LOT_SIZE` | `0.98` / `100` | 单次买入动用现金比例 / A 股一手 |

- **禁止**业务代码里写裸数字费率。**最低佣金必须建模**：`comm = max(成交额 * 费率, MIN_COMMISSION)`。
- **四个引擎入口都要同步**：`Cerebro._execute_buy/_execute_sell`、`run_backtest`（state 版）、
  `run_backtest_records`（`run_compatible` 走的**真实批量路径**）、`run_engine` 回退分支。
  `run_backtest_records`（`run_compatible` 走的**真实批量路径**）、`run_engine` 回退分支；前两者是**两份独立实现**，改一份不影响另一份。
  判「现金不足」而**静默丢弃订单**（该类 bug 不报错，只是悄悄改变收益）。

### 5.5 路径与导入

- 所有路径来自 `path_all.py`。**禁止** `sys.path.append(...)` hack，一律绝对导入。
- **禁止**硬编码 `D:/quant/...` `C:/Users/...`。
- **目录最多一层，禁止二级包**；新增模块按职责归位（§1.1），用文件名前缀区分。
- ⚠️ 移动文件必查 `__file__` 层级。

### 5.6 日志

- 用 `logging` 不用 `print`（CLI 输出除外）。
- 异常必须 `logging.error(..., exc_info=True)`，**不要静默吞掉**。

## 6. 编码规范

1. **格式化**：`black`(line-length=150) + `isort`(profile=black) + `ruff`。
2. **Docstring**：Google 风格、中文；每个模块/class/**公开**函数都要有。**类型注解**：公开函数全标。
3. **命名**：模块/函数/变量 `snake_case`，class `PascalCase`，常量 `UPPER_CASE`。
   新增文件用 ASCII 名，**不要中文/数字开头，也不要含 `.` 或 `-`**。
4. **可变默认参数**禁止 `def f(params={})`，用 `None` + 函数内赋默认。
5. **异常**：不写裸 `except:`；⚠️ 禁止 `raise ("字符串")`（抛的是 `TypeError`）；禁止吞掉异常，用精确捕获。
6. **模块级副作用**：除常量与 logger 外，模块顶层不得执行 IO/建连/删目录；数据管道入口必须有 `__main__` 守卫。
7. **测试**：新增/修改 `metrics`、`backtest`、策略信号必须在 `tests/` 补 pytest；
   涉及数值口径改动**必须补数值断言**（不能只靠肉眼比对打印结果）。
8. **性能注释会过期**：代码里的「A 比 B 快 N 倍」都是**当时**的实测值，依赖库升级后可能反过来 ——
   优化前**必须重测**；声明了 `>=` 范围就不能写死单边实现；新写的性能数字必须标环境。
   **默认值是产品决策不是优化决策**：性能优化不得悄悄改掉默认值，只记录数据。
    优化前**必须重测**；声明了 `>=` 范围就不能写死单边实现；新写的性能数字必须标环境。**默认值是产品决策不是优化决策**：性能优化不得悄悄改掉默认值。
10. **「逐位相同」要看数据分布**：真实行情上逐位相同，量级跨度大的合成数据却有 1 ulp 差异 ——
    **这是数据特性不是实现保证**，断言要写实现能保证的性质（NaN 位置一致 + 相对误差上界）。
    - **灾难性抵消的式子不能碰**（方差/协方差用前缀和会偏）；**前缀和不能用于含 inf 的输入**。
    - **回退也是一种结论**：把「为什么没做」写进注释，比删掉痕迹有用。
11. **同一套口径要复用到每一个新函数**：`min_periods` 判「窗口内非缺失观测数」而非窗口行数。
    **注释不执行，测试才执行**；「真实数据跑通」≠ 正确（真实价格几乎无 NaN），得靠**故意埋 NaN** 的测试；合并循环要**逐项**验证（错的会被对的掩盖）。
12. **报任何「最优 X」之前，先问「X 是怎么选出来的」**。
    - **用全样本挑出来的最优参数都是前视**，不管挑的是分组数、组号、因子还是窗口。
      同一错误在第一百一十一/一百一十二/一百一十三轮连着犯了三次（`n_groups=20` 的
      `group_9`、`best_group=4`、走前选组），每次都是「换个层挑历史最优」。
    - **自查要针对自己刚做的那件事**，不是别人做过的那件事。把规则记成
      「分组数单调放大 = 选择偏差」不够，要抽成「全样本选参 = 前视」。
    - **判据是跨子样本同号**：同一组/同一因子在两个独立子样本里是否仍最优，
      而不是最优值更高。实测 `n_groups=20` 前段最优 g20、后段最优 g8；
      走前选组 2016/2017 连选 `group_5`（训练期 70%/53% 是 2015 泡沫余温）。
13. **任何进入 `AGENT.md` / `README.md` / `docs/history*.md` 的数字，必须能指向一次
    实际运行记录**（脚本路径 + 参数 + 输出）。做不到就**只写方向性判断，不写数字**。
    - 第一百一十四轮抓到一条**编造数字**：「`rng20` 单用 5.94%/夏普 0.640，优于合成
      的 4.79%/0.502」—— 三个数字全错，且「优于」的方向是反的（实测 5.79% vs 5.87%）。
    - **「没算就写」比「算错」危险得多**：算错有输入可复算；没算就写的结论格式上
      与真实结论完全一致，会被后续轮次当既定事实引用。
    - 派生要求：写「X 优于 Y」之前**必须同口径各跑一次 X 和 Y**，不能拿历史记忆拼。
14. **任何「越极端越好」的结果，必须先做容量检验再报**。
    - 判据：加一条 `当日成交额 >= 门槛` 的过滤看衰减 —— **<20% 可能是真信号，>50% 基本是流动性幻觉**。
    - 第一百一十五轮实测：`top1%`（24 只）37.37%/夏普 1.755 → 加「成交额≥1000万」后 **3.16%（衰减 91.5%）**；
      `top20%`（470 只）7.49% → 6.32%（衰减 15.6%）。**可落地边界是 top20%**。
    - **为什么必须单独查**：top1% 的 37% 在**所有统计检验上都完美**（单调、分年度正、市值与全市场持平 0.94x、回撤可控）。
      唯一能证伪它的是「能不能真买到」，而**回测引擎默认不检查流动性** —— 引擎按开盘价成交，假设冷门股有无限承接。
    - 组合换手率/全市场 < 0.3x 就是危险信号：说明在买**没人交易的票**。
15. **并行要看 GIL 是否释放，必须实测**，并加**按元素数**的规模门槛。三条实测教训：
    - 最优线程数**随实现变**：pandas `rank` 在 C 层释放 GIL（小面板 4 线程 3.1x）；numpy 逐行只部分释放、吃内存带宽（大面板 2 线程 1.6x，**4 线程比串行还慢**）。按实际分派到的实现给值（`_ic_factor_workers`），别写死。
    - **两层池叠起来是超订**：因子层 4 × 内层 2 = 8 线程，全市场 5.83s → 10.70s（串行是 7.67s）。上层开池时关掉下层并行，且要改**源模块**全局量 —— `from m import X` 拿到的是值拷贝。
    - numba 的 `set_num_threads` 是**线程本地**的：主线程设了，worker 仍是默认值（实测 24）。限制要在真正执行内核的线程里做。
13. **大表基准必须独立进程冷启动**（同进程反复分配因热缓存与内存碎片能差 5 倍）。
    - `inplace` 参数比「悄悄改入参」安全：公开函数默认保契约，批量路径显式传 `True` —— 与 `adjusted`、`min_commission` 同一模式。
    - **反向验证的「绿」要分类**：问「我把实现改坏了，它凭什么能发现？」。「新实现 vs 手工逐调用」是**假绿**；补独立推导的参考值后才真红。

## 7. 已知缺陷与修复记录

**逐轮完整历史（含根因、实测数字、踩坑）见 [`docs/history.md`](docs/history.md)。** 当前待办：

| 优先级 | 问题 |
|---|---|
| **P0★** | **多重检验审判已完成**（第一百一十八轮）：145 个因子用**块自助 t（块长=freq）**重算后，Bonferroni(m=176) 存活 **60/145**、BHY 存活 **77/145** —— 因子层是**健康的**。而策略层唯一站住的「vs A股等权 alpha +7.70%」t=**3.11**，过 Harvey 主门槛 3.0 但**未过稳健门槛 3.18**。**教训：IC 小 ≠ 不显著**（前者是经济显著性，后者是统计显著性），混淆二者会同时低估因子层、高估策略层 |
| **P0** | **选股能力天花板 ≈ +0.6~0.9pp/年，已是当前框架上限**（第一百一十一轮）：因子 IC 样本外完好（**160 条选中 137 条同号 = 85.6%**）、走前机制有效；瓶颈在「弱 IC → 分组收益」的转化（IC 0.05~0.11，排序正确率仅约 52%）。**改分组粒度是假路**：`n_groups` 5/10/20 的最优组贡献 0.65/0.87/1.63pp 看着单调放大，但前后段最优组完全不同（g20 → g8）、逐年胜率仅 6/10、20 组曲线有 5 个孤立峰 —— **是挑峰值不是信号**。**分组必须用 `best_group=4` 或 `3`，绝不能用 5**（2020-2025 的 group_5 是**最差**组，6.78% vs 均值 8.46%） |
| **P0″** | **持仓比例用 top20% + 成交额≥1000万**（第一百一十五轮实测）：合成打分后按 top 比例持仓，无容量约束时「越极端越好」完全单调（top1% 37.37%/夏普1.755 → top20% 7.49%/0.527），**但 top1% 加「当日成交额≥1000万」过滤后崩塌到 3.16%（衰减 91.5%）—— 是流动性幻觉**。可落地边界是 **top20%（约 470 只）+ 成交额≥1000万 = 6.32%/0.460**（衰减仅 15.6%），仍优于 5 分组 `group_4` 的 5.87%/0.391。**任何「越极端越好」的结果必须先做容量检验再报** |
| **P0′** | **倒 U 型因子与线性合成根本不匹配**（第一百一十四轮，**替换掉一条编造数字的旧结论**）：`rng20` 的 IC 很强（−0.0722 / ICIR −0.378 / 16-16 年同号），但**分组几乎不单调**：g1 5.07% / g3 **5.79%** / g4 4.47% / g5 **−1.27%** —— 中间分位最好。按 `|IC_IR|` 选出的因子方向由 IC 符号线性定向，**倒 U 型因子在线性合成里贡献 ≈ 0**，所以它 **0/32 年**被走前选择选中、加进池子 B−A = **+0.00pp**。⚠️ **但「合成后也该买中间分位」的推论已被第一百一十五轮推翻**：145 个因子里 71.7% 是倒 U 型，可合成后 `top`（7.55%）全面优于 center/bell/band（3.96~6.29%）—— 多维叠加把单因子倒 U 稀释掉了 |
| **P1** | **资产配置：夏普增益真实，但「超越纳指」不稳健**（第一百一十二轮，**已自查纠错**）：策略与纳指日收益相关仅 **0.14~0.15**，混合的夏普增益 **+0.30~+0.49** 在四种口径/两个窗口下全部成立。但「混合后绝对夏普超过纯纳指」只在 2020-2025 + 走前选组下成立（0.808 vs 0.775，仅 +0.033）。**⚠️ 初稿报的 0.897 是前视数字已作废** —— 那用了 `best_group=4`（全样本最优组），与「挑峰值」同一错误。走前选组自己的 CAGR 只有 2.98%（2016-2025），**还不如闭眼用默认 `group_5`**（4.93%）—— 选组与选因子同构失败。年化始终差纯纳指 2.70pp |
| P2 | **B1 正文其余表尚未逐行重写**：剔除 2015 后策略 4.93% vs 纳指 16.85%，纯 alpha vs 全分组均值仅 +0.42%/年（t=0.63）已不显著。README 速查表已按新口径改写 |
| **P2′** | 已验证**别再重做**：① `rng20` 与 `vol20` 秩相关 **0.903**，**线性正交化后** ICIR 仅 −0.272（<0.3 门槛）—— 作为线性因子它没有增量信息（但见 P0″：它有**非线性**结构）；② 另外 5 个 high/low/shares 类候选（rng_chg20/gap20/intrabar20/shares_chg/hl_corr20）原始 IC 全部未达门槛。**新因子必须先查相关再做全套 IC 检验**，中途做反过一次 |
| P3 | 换手**已排除**：`group_4` 年换手 **6.44x**，与 `freq=20` 设计口径 6.7x 一致（曾误报 23.7x，根因 `turn.sum().sum()` 把 5 个分组列相加；`freq=5` 周调的 23.7x 是真实值，别一起改） |
| P4 | `FullMarketPage.tsx` 的对比选择只经 headless 截图验证，未在真机逐项点击 |
| P5 | `cerebro.py` 的 `add_strategy` 可改用 `prev_*` 判穿越；**行业中性化数据源已就绪**（`industry_map` 覆盖 88.7%），不再是阻塞项 |

> 已修：按需查库消除冗余 pickle、去掉「单股票开 24 进程池」的净亏损、`--as-of`/`--allow-intraday` 与闸门摘要补齐、覆盖率门槛与 `mypy` 进 CI。
> **已排除的「伪优化」**（实测否决，勿重做）见 `docs/history.md`。

## 8. 维护操作备忘

**Rust/PyO3 最小闭环（已真编译验证）**：crate 在仓库外 `<code_root>/quant/rust_probe/`，`maturin build --release` 产出 `quant_native_probe-0.1.0-cp313-abi3-win_amd64.whl`，pip 安装后 `import quant_native` 得到真 PE 二进制（`MZ`、284KB）。Python 侧 `factors/native_backend.py` 延迟导入 + 静默降级；CI 不装扩展，`tests/test_native_backend.py` 的编译用例自动 skip。**该后端不进入生产因子链路**，目前只有 `row_mean_ignore_nan` 一个探针函数。

**本机环境**：解释器 `<user>\AppData\Local\Programs\Python\Python313\python.exe`（❌ `<conda_root>\envs\quant` 已不存在）。
已装：numpy pandas duckdb pyarrow matplotlib pytest ruff black isort numba akshare requests **fastapi 0.162 / uvicorn 0.54**（`pip install -e ".[web]"` 已完成）。
**系统版 Node 24 已装在 `D:\nodejs`**；pnpm 未全局安装，用 `corepack pnpm ...` 即可。前端构建**不再依赖 DSH 自带运行时**。**前端 `frontend/` 与可选插件 `dsh-plugin/` 都在本仓库内**（唯一仓库是 `quant_code/`，`git add` 即可留版本历史）；`frontend/node_modules/` 与 `web/dist/` 不进库。
未装（可选）：cupy / setuptools / backtrader；mypy 已装。**C++ 扩展链路已在第九十九轮删除**（不再需要 `g++`/`cl`）。
已装 Rust 1.99.1 + maturin 1.16.0（`%USERPROFILE%\.cargo\bin`，未改 PATH）；PyO3 0.30.1 的 `abi3-py313` + `rust-lld` 可直接链接，**无需 MSVC Build Tools**。
C 盘现有 ~44GB 空闲，>500MB 临时文件仍建议放 D 盘。中文输出可能 mojibake：设 `PYTHONIOENCODING=utf-8`。

```bash
black . && isort . && ruff check .                       # 格式化 + lint
pytest                                                    # 测试（并行 + 隔离检查，约 37s）
python -m quant_code.web                                 # 独立启动 Web 面板（不需要 DSH；--port 8000 --open）
python -m quant_code.strategy.eg_alone --bench hs300      # 端到端回测（含年度归因）
python -m quant_code.data.update_all --dry-run            # 一站式增量（预演）
python -m quant_code.data.update_all --as-of 2024-06-28   # 历史快照回填
python -m quant_code.data.update_finance --pool hs300     # 只更新财务
python -m quant_code.data.create_big_table --incremental  # 增量重建大表
```

## 8.1 有意保留的零调用 API（**不是死代码，勿删**）

审计时会看到这些符号「零引用」。它们**有意保留**——是公开兼容 API 或调试入口，
删掉会让外部脚本/将来的调用方无路可走。判定死代码的三条（§9 第 4 条）里
第 (c) 条「有可替代实现」对它们**不成立**。

| 符号 | 位置 | 为什么保留 |
|---|---|---|
| `stock_financial_report_sina` / `zh_sina_spot` | `data/finance_sina.py` | 新浪财务源公开入口（生产走同花顺，换源时唯一备选）/ 实时快照（手工排查用） |
| `build_panel` | `factors/formula_panel.py` | 直接查库建面板。生产用 `panel_from_dataframe`（已连好股票池），但脚本要独立取数时只有这一个入口 |
| `compute_all` / `iter_alphas` | `factors/formula_alphas.py` | 全量算 101 个公式因子。二者**不是重复**：前者留全部宽表（5.8 GB 峰值），后者逐个产出用完即释放 |

> 新增「零引用但有意保留」的符号时**必须加到本表**，否则下一轮审计会再被判成死代码。
## 9. Agent 工作准则

1. **文档同步**：改公共 API / 新增文件 / 修 bug 后，同步 `AGENT.md` §3 与 `README.md`；逐轮详细历史追加到
   `docs/history*.md`（**不要堆在 AGENT.md**）。**全仓只允许这几类 `.md` 且各有行数上限**（见文件顶部表），
   **超了先压缩再提交**；schema 变更要同时改 §4 与 `README.md` §「数据库」。
2. **交付门禁**：`ruff check .` + `black --check .` + `isort --check-only .` + `pytest` 四项全绿。
3. **数值口径改动必须补 pytest 数值断言**。
4. **判定死代码必须逐个实证**，三条**同时**满足才可删除：**（a）无 import 引用（b）无 `__main__` 入口价值（c）有可替代实现**。仅凭文件名猜测**不可接受**。
5. **目录最多一层，禁止二级包**；移动文件用 `git mv` 保留历史并检查 `__file__` 层级。
6. **目录重组类改动不能只跑 pytest**：额外做（a）全仓逐模块 import 普查；（b）至少一个**端到端真实回测**。
7. **不要**为「看起来干净」大范围重写未列入待办的文件；已确认无引用的**直接删除**（`legacy/` 已取消，需要时从 git 历史恢复）。
8. **C++ 扩展链路已删除**（第九十九轮）；若将来重新引入，报告结论时必须说明是否真编译验证过。

## 10. 领域陷阱备忘（踩过的坑，勿重犯）

| 领域 | 陷阱 |
|---|---|
| **ECharts** | 副图必须显式 `type:"category"` + `data:dates`，否则重演旧版「横坐标显示 4038/4050 索引数字」；十字光标联动用 `axisPointer.link`；4000+ 根 K 线须关动画 |
| **DuckDB** | 列名含括号必须加双引号；parquet **分区列必须从文件里 drop 掉** |
| **数据链路** | `skip_fresh` 过滤必须在 `limit` **之后**；判据**必须含列完整性**，否则「报告期新但列空」被永久跳过；写库幂等靠「先按 code 定向删除再插入」；长停顿切 **≤0.2 秒片段**并用**倒计时**（`sleep` 被 mock 会死循环） |
| **Web 层** | **任务池异常必须转 `job.error`**（否则前端永远停在 running）；**`should_stop` 协作式**，`update_all` 底层没有该参数 → 其取消无效；**NaN 必须变 `null`**；**长序列抽稀保留末点**；**`_WEB_DIST` 必须与 vite `outDir` 同路径**；**`consistent` 三态** `null`≠`false`；**全市场/IC 只能串行**（单次峰值数 GB，`HEAVY_KINDS` 独立单线程池） |
| **引擎引用** | `EngineGroup.add_dataframe_period` 在 `date` 已是 datetime 时**直接持有调用方 DataFrame**（不再整表 copy）。因此 `run()` 结束前调用方**不得原地改那张表**（改列/改行都会进到打分截面）；需要边跑边改就先自己 `.copy()` 再传。`_day_frame` 返回独立副本，打分函数改当日截面不会写回。 |
| **测试** | 临时库必须放**项目盘** `.pytest_db_cache/`；**mock 签名必须匹配关键字调用**（`def f(code=None, **_kw)`），否则 `TypeError` 被 `except` 吞掉 → 静默返回空；AST 断言用 `ast.parse` |
| **分组回测** | ① `EngineGroup.turnover()` 返回 `(交易日 × 分组数)` 二维表 —— **`turn.sum().sum()` 会把所有组相加**，实测把 6.44x 算成 24.70x。只取 `best_group` 那一列，并用「单次换手 × 年次数」交叉验算。② **分组必须用 `best_group=4`（或 3），绝不能用 5**：2016-2025 group_5 是第 4，2020-2025 是**最差**组（6.78% vs 均值 8.46%）。全区间 1994-2025 的单调性是被 1994-2015 拉直的，近十年不单调。③ **「最优组贡献随分组数单调放大」是选择偏差 signature**：n_groups 5/10/20 → 0.65/0.87/1.63pp，但前后段最优组完全不同、逐年胜率 6/10、曲线 5 个孤立峰。判据要看**跨子样本同一组**，不是数值更高 |
| **可选依赖** | `fetch` 组**禁止模块级 import**：CI 只装 `[dev]`，模块级导入会让测试**在收集阶段**就 ImportError。改为**用到时才导入** + `raise ... from exc` |
| **Shell / 编码** | 本机 `chcp` = 936（GBK），bash 子进程须 `export PYTHONIOENCODING=utf-8`；**heredoc 陷阱**：Python 代码含 `\n` 会被 shell 吃掉转义 → 改用 `write`/`edit`；`.bat` 必须 CRLF + UTF-8 无 BOM + `chcp 65001` 前纯 ASCII + 禁含中文的多行 `if` 块 |
