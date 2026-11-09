# 157 个因子能不能写进一个文件、统一风格

## 直接回答

**不建议。** 但它们**已经统一在一层抽象下了** —— 那一层是 `registry`，不是文件。

「放一个文件」和「统一风格」是两件事：

* **统一风格** —— 已经做到了，但统一的是**元数据**（编号 / 类别 / 方向 / 依赖列），
  不是**表示方式**；
* **放一个文件** —— 技术上可行，但会把 33 + 101 + 26 三种执行机制挤在一起，
  文件约 2,200 行，且**减少不了一行逻辑**。

## 现状：三种表示，因为它们的数学形态不同

这不是历史包袱，是**语义差异**导致的必然分叉：

| 来源 | 数量 | 表示 | 执行入口 | 数据形态 |
|---|---|---|---|---|
| `builtin` | 33 | `Expression` 对象（运算符重载） | `expr.evaluate(长表)` | 长表 `(date, code)` |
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

### 为什么 101 alpha 必须是宽表 + 字符串

论文里每个算子都是**截面**操作（`rank` 在每行内跨股票排序、`indneutralize` 按行业分组），
宽表 `(date × code)` 天然匹配。用长表表达要做大量 `pivot`/`unpivot`。

而「公式体存成字符串」是**刻意的**：101 个公式逐字符保留原论文写法，
由统一执行器 `compile`+`exec`，消掉了 101 份函数壳 —— 这是迁移时的重要收益
（见 `README` 的「因子：从 30~80 行到 1 行」）。

### 为什么 zoo 必须是函数

`zoo` 因子做的是「取 `PE` 列 → 倒数 → 处理 `<=0`」这类**逐列变换**，
写成表达式反而绕：`EP = 1/PE` 用 `Expression` 要写成 `1.0 / Field("PE")`，
但真实实现还要处理 `PE<=0` 的掩码、`NaN` 传播、`outstanding_market` 缺失回退。
这些用函数写直白得多。

## 已经统一的部分

**`registry` 就是那个统一层**，它把三种来源规范成同一种元数据：

```python
FactorDef(fid="f1", legacy="mom5", category="动量", direction=1,
          describe="((hfq_close / delay(hfq_close, 5)) - 1)",
          source="builtin", alpha_no=None, basis="", required=("hfq_close",))
```

统一的口径：

* **编号** `f1`~`f157` 连续唯一；
* **字段** 每个都有 `category` / `direction` / `required` / `describe`；
* **查询出口** 只有四个：

```python
registry()              # 157 个 FactorDef
by_category("量价")     # 54 个
by_name("mom20")
summary()               # DataFrame，可直接打印
```

依赖体检（`dashboard_specs.missing_metadata_dependencies`）就是靠 `required`
在**取数之前**回答「库里缺哪些列」—— 这个能力要求三种因子都能被统一描述，
现在已经满足。

## 如果强行放一个文件，会失去什么

### 1. `ops.py` 的 19 个算子会被埋掉

101 alpha 依赖 `ops.py` 的 19 个宽表算子（`rank` / `scale` / `indneutralize` /
`ts_rank` / `correlation` …）。这是**原语层**，被单独测试（`tests/test_ops_batch.py`
113 项逐位对拍）。合并后它会变成 2,200 行文件里的 700 行，失去「原语 / 应用」的分界。

### 2. 「改一个 alpha 不会碰到 zoo」这条保证消失

现在 `alphas.py`（638 行）与 `calc.py`（935 行）互不依赖。合并后
一次误改可能同时影响 101 个 alpha 与 26 个 zoo 因子 —— 而现在这两批
有**独立的测试文件**（`test_alphas.py` 与 `test_by_code_calc.py`）。

### 3. 循环依赖风险

`alphas` 要 `AlphaPanel`（宽表），`calc` 要 `by_code` 的滚动内核。
合并后 `AlphaPanel` 与 `by_code` 都成了同文件的前置依赖，
`import` 顺序会变成隐式约定 —— 而现在靠模块边界强制。

### 4. 没有一行代码变少

三种表示本来就都要存在（宽表 vs 长表、字符串 vs 对象 vs 函数）。
「放一起」只是把 3 个文件拼成 1 个，`def`/`class` 一个都不会少。

## 如果你的真实需求是「一眼看到全部 157 个」

那不需要合并文件，用现成的：

```bash
python -c "from quant1.factors import registry; print(registry.summary().to_string())"
```

或写个脚本导出成 CSV / Markdown。**这是查询问题，不是组织问题。**

## 如果你的真实需求是「新加因子时不用想放哪个文件」

这是真问题，值得一个决策表：

| 你要加的东西 | 放哪 | 理由 |
|---|---|---|
| 一个能用算子拼出来的公式（如 `(close-ma20)/std20`） | `library.py` | 一行表达式，依赖自动推导 |
| 论文里的 formulaic alpha | `alphas.py` 的 `ALPHA_BODIES` | 只写公式体，执行器统一处理 |
| 需要逐列变换 / 缺失回退 / 财务列掩码 | `calc.py` 的 `ZOO_FACTORS` | 函数能写清边界条件 |
| 全新的宽表算子（如 `ts_kurt`） | `ops.py` | 原语层，必须逐位对拍 |

加完任何一种都要**同时**进 `registry`（否则依赖体检看不到它）。

## 一句话总结

**「统一风格」已经完成，统一在 `registry` 的元数据上；「放一个文件」不该做，
因为那三种表示对应三种数学形态，合并只会让 2,200 行挤在一起而逻辑一行不少。**

要减代码量，方向是拆 `dashboard.py`（1,083 行，五类职责），不是合并因子文件 ——
见 [factor_modules_structure.md](factor_modules_structure.md)。
