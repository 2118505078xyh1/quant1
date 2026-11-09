"""Web 层：把计算能力暴露成 HTTP 接口。

定位
----
本子包做的是「把已有的计算能力画进浏览器」。**计算逻辑一行未改** —— 全部来自
``factors`` / ``strategy`` / ``backtest`` / ``data``。

模块划分
--------
* :mod:`quant1.web.jobs` —— 任务提交/执行/取消/历史
* :mod:`quant1.web.tasks` —— 每种任务调哪个既有函数
* :mod:`quant1.web.payload` —— pandas → JSON 的序列化规则
* :mod:`quant1.web.server` —— FastAPI 路由

为什么要与计算层分开
--------------------
计算层要能被 CLI 与测试直接调用，**不该依赖任何 web 框架**。反过来，本子包也
不该出现任何回测/因子算法 —— 否则「界面显示 8%、脚本算出 12%」这类分歧会重新
出现。

依赖是可选的：``pip install -e ".[web]"``。
"""

import os

__all__ = ["WEB_HOST", "WEB_PORT"]

#: 默认监听地址。
#:
#: 绑 ``127.0.0.1`` 而不是 ``0.0.0.0``：这是本机单用户工具，暴露到局域网会把
#: 「无鉴权的回测接口」变成别人也能调的算力。
WEB_HOST = os.environ.get("QUANT_WEB_HOST", "127.0.0.1")
WEB_PORT = int(os.environ.get("QUANT_WEB_PORT", "8000"))
