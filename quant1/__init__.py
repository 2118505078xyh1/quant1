"""quant1 —— 面向对象的量化研究框架。

设计来源
--------
本框架的架构直接学习了四个成熟开源项目的**结构**（不是抄代码）：

* **qlib**（微软）: ``Expression`` 基类 + 运算符重载 —— 让因子能用 Python
  原生语法声明式地组合，而不是一个因子一个函数。
* **vnpy.alpha**: ``DataProxy`` 包装 + ``add_feature``/``set_label``/
  ``add_processor`` 的关注点分离 —— 数据、因子、标签、处理器各自独立。
* **rqalpha**: ``BaseSlippage`` 抽象基类 + 撮合七步 + ``volume_limit`` ——
  交易规则要建模，不能假设「想买多少就买多少」。
* 四者共同的: **可插拔**。引擎不 import 具体实现，只依赖抽象基类。

与旧项目的关键差别
------------------
==============  ==========================  ==============================
维度            旧项目 (quant_code)         新项目 (quant1)
==============  ==========================  ==============================
因子定义        命令式，一个 30~80 行        声明式表达式，一行一个
数据访问        裸 DataFrame 到处传          ``DataView`` 带时点截断
交易规则        只建模涨跌停                 独立 ``Exchange``：涨跌停/停牌/
                                            成交量上限/滑点/最小单位
仓位           硬编码满仓                   ``PositionSizer`` 可插拔
绩效评价        函数散落                     ``Evaluator`` 类
未来函数        靠人记住                    ``DataView.as_of()`` 强制
==============  ==========================  ==============================
"""

from quant1.core.data_view import DataView
from quant1.core.expression import (
    Abs,
    Constant,
    Corr,
    Delay,
    ElemMax,
    ElemMin,
    Expression,
    Field,
    Log,
    Max,
    Mean,
    Min,
    Rank,
    Ref,
    Sign,
    Std,
    Sum,
    Where,
    ZScore,
)
from quant1.core.types import (
    CostProfile,
    ExchangeRule,
    HoldResult,
    OrderSide,
    RejectReason,
    Trade,
)

__version__ = "0.1.0"

__all__ = [
    "Abs",
    "Constant",
    "Corr",
    "CostProfile",
    "DataView",
    "Delay",
    "ElemMax",
    "ElemMin",
    "ExchangeRule",
    "Expression",
    "Field",
    "HoldResult",
    "Log",
    "Max",
    "Mean",
    "Min",
    "OrderSide",
    "Rank",
    "Ref",
    "RejectReason",
    "Sign",
    "Std",
    "Sum",
    "Trade",
    "Where",
    "ZScore",
    "__version__",
]
