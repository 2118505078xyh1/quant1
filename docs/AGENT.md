# AGENT.md —— quant1 的硬规则

从旧项目 `quant_code/AGENT.md`（360 行）提炼。**只保留仍然有效的规则**，
旧项目的目录结构/文件清单/历史记录已随代码删除（原文归档在
`docs/legacy/AGENT_quant_code.md`）。

---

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
python -m pytest tests/          # 1,760 passed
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

* 仓库根只允许 `README.md`（≤500 行）与 `MIGRATION.md`（≤400 行）。
* `tests/test_repo_hygiene.py` 锁住：行数、`[x]`/`[-]` 标记、无 `[ ]` 待办、
  无 `__pycache__` 入库。
* 文档里的数字必须能追溯到一次真实运行。

## 6. 测试约定

* 临时库放项目盘 `.pytest_db_cache/`（不要用系统 temp）。
* **mock 签名必须匹配关键字调用**（`def f(code=None, **_kw)`），否则
  `TypeError` 被 `except` 吞掉 → 静默返回空。
* AST 断言用 `ast.parse`。
* 需要真实网络的标 `@pytest.mark.network`（默认跳过）。
* 对照基线在 `tests/baseline/`，用 `python tests/baseline/_generate.py` 重新生成
  （需要旧项目；已完成迁移后不再需要）。
