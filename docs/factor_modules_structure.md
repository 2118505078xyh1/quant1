# 因子模块该不该合并

结论先说：**不该合并。** 但确实有 3 处可以动，收益很小。

判断依据不是行数，而是三条：**改动风险、抽象一致性、测试成本**。

## 现状：25 个文件 / 14,009 行，但依赖是干净的

`quant1/factors/` 内部的 import 关系已经是一条分层链，不是一团乱麻：

```
ops（19 个宽表算子）
 └─ alphas（101 个公式 alpha）
     └─ registry（159 因子编号表）
         └─ store（落盘）

by_code（按股票滚动内核）
 └─ calc（8 基础 + 26 zoo 因子）
     └─ zoo（全市场面板回测）

cross_section（正交化 / 中性化）  ← 被 calc / zoo / composite_backtest 复用
ic（IC 计算）                    ← 被 dashboard / gate 复用
groups（分组回测引擎）            ← 被 dashboard / composite_backtest 复用
```

被依赖最多的是 `cross_section`(3) / `alphas`(3) / `calc`(3) —— 都是**底层能力**，
不是「同一件事的两个版本」。这和上一轮 `cost_profile` 的情况**性质不同**：
那个是同一个函数抄了 4 份（语义完全相同），这才该合并。

## 为什么不做

### 1. 没有「语义重复」，只有「职责分层」

合并的前提是「两处代码在做同一件事」。逐对检查了 10 组候选，**同名符号冲突 0 个** ——
不是因为有冲突被解决了，而是因为它们本来就在做**不同**的事：

| 候选对 | 冲突 | 实际情况 |
|---|---|---|
| `ic` + `gate` | 0 | gate 是 ic 的**使用者**（调 `tradability_table`），合并会让 gate 失去「只是过滤层」的定位 |
| `alphas` + `ops` | 0 | ops 是 19 个**算子**，alphas 是 101 个**公式**；合并后 1367 行，等于把「原语」和「应用」压成一层 |
| `calc` + `by_code` | 0 | by_code 是滚动内核（前缀和/多周期合并），calc 是因子定义；后者依赖前者 |
| `registry` + `store` | 0 | registry 是定义表，store 是落盘；合并会让「查元数据」也背上 IO |

### 2. 合并会破坏「依赖体检」这个能力

`dashboard_specs` 能在**取数之前**回答「库里缺哪些列」—— 因为它只依赖
`alphas` / `calc` / `cross_section` / `registry` 的元数据，不碰数据。

如果把 `dashboard`（1083 行，需要真实数据算 IC）并进来，
这个「查元数据不用 pandas」的性质就没了。项目里有一条测试专门锁这件事
（`test_repo_hygiene` 附近关于「可选依赖禁止模块级 import」的约束）。

### 3. 行数大不是合并的理由，反而拆分的理由

现在最大的三个是 `zoo.py` 1112 / `dashboard.py` 1083 / `store.py` 965。
按上一轮拆 `etf.py` 的经验，**该继续拆而不是合并**。但拆分的收益必须
大于风险：

* `zoo.py`：面板构造 + 分位回测 + 等权基准，三类职责，可拆但内部耦合紧；
* `dashboard.py`：取数 / 造列 / IC / 去相关 / 分组回测，五类职责 —— 这个**该拆**；
* `store.py`：落盘 + 读取 + 版本，拆开收益不大。

**没做**，因为这几个文件的测试密度很高（`test_dashboard.py` 465 行、
`test_zoo.py` 450 行），改动面大而收益只是「行数好看」。

## 确实可以动的 4 处（已全部做掉）

### 已做：`MIN_CROSS_SECTION` 单一来源

`dashboard.py` 与 `ic.py` 各写了一个 `5`，连注释都几乎一样。统一为
`dashboard.MIN_CROSS_SECTION = ic.MIN_CROSS_SECTION`。

### 已做：`cost_profile` 四合一

`dashboard._cost_profile` / `composite_backtest.cost_profile` / `zoo._cost_profile`
/ `strategy.runner._cost_profile` 原本是四份逐字相同的实现（只差 `name`）。
统一到 `config.default_cost_profile`。

### 已做：`calc.py` 的四个同模板包装函数

`calculate_accrual_factor` / `calculate_asset_turnover_factor` /
`calculate_amihud_factor` / `calculate_pv_corr_factor` 是**同一个模板的四份拷贝**
（取值 → 判 `None` → 写列 → 返回），差别只有「调哪个内核」和「列名叫什么」。
提取 `_attach_column(frame, values, column, inplace)`。

8 组（4 函数 × `inplace` 两种）与 HEAD 版**逐位相同**，含「缺列时原样返回、
不抛异常」这条约定。

### 没做：`ic_confidence` 并入 `ic`

`ic_confidence.py`（248 行）做的 bootstrap 与 `ic.py` 的点估计是**两种统计方法**，
不是同义重复。保留独立更清楚。

## 一处需要修正的说法

我最初扫描（按「同名同参同体」）报告 `factors/` 内「0 组完全重复」，据此差点
写下「一处都没有」。换成**不限同名的函数体 AST 指纹**重扫后，发现
`calc.py` 里的 4 个包装函数体是完全相同的 —— 只是名字不同，第一次的扫描
按「同名」分组，所以漏掉了。

这也说明上一轮 `cost_profile` 的教训要再进一层：**查重复不能只按名字分组**。
现在的扫描口径是「函数体 AST 指纹」，扫出来的 0 组（修复后）才可信。


## 如果你还想减文件数

按性价比排序（我建议只做第 1 项）：

1. **拆 `dashboard.py`（1083 行）** —— 把「取数 + 造列」和「IC 表 + 去相关」
   分开。这是唯一一处「五类职责压在一个文件」；
2. 拆 `zoo.py` 的面板构造与回测；
3. `multiple_testing` / `scoring` / `safe_math` 这类小工具可以并进
   `metrics/` 下的公共模块，但会让 import 路径变化，波及面大。

## 一句话回答

**能合并，但不该合并。** 因子文件之间是「分层依赖」不是「重复实现」——
上一轮 `cost_profile` 那种四份逐字相同的情况，这里**一处都没有**。
要减代码量，方向是拆 `dashboard.py`，不是合并。
