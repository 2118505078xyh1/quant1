# quant1 —— 面向对象的 A 股 / ETF 量化研究框架

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

一个以 **DuckDB + pandas** 为底座、面向 **A 股 / ETF** 的量化研究框架。覆盖完整链路：
**数据抓取 → 财务/大表合并 → 因子表达式 → IC/ICIR → 分组回测 → 组合/择时策略 → 撮合与成本建模 → 绩效归因 → Web API**。

> ⚠️ 本项目仅用于量化研究与教学，**不构成任何投资建议**。历史回测不代表未来收益。

## 核心特性

- **数据层**：新浪日线（K 线 JS 解码）、复权因子、公司行为、财务三表与同花顺指标、东财行业分类、
  纳指基准、ETF 实时行情；统一写入 DuckDB，schema 单一权威 + 增量加列。
- **因子表达式引擎**：`Expression` + 运算符重载（`Mean` / `Std` / `Rank` / `Corr` / `TSRank` / `EMA` …），
  因子一行一个，依赖列与回看窗口自动推导。
- **因子库**：基础因子、31 列技术指标、8 基础 + 26 zoo 因子、**101 个 Formulaic Alpha**、
  按股票滚动内核（无 numba，纯 numpy 逐位一致）。
- **因子研究**：IC / ICIR / 分组回测、移动块自助置信区间、多重检验（Bonferroni / Holm / BHY）、
  截面正交化与行业/市值中性化、组合权重（Ledoit-Wolf / 最小方差 / 风险平价）。
- **策略与回测**：经典技术策略（SMA / DMA / BOLL / DONCHIAN / MACD）、ETF 择时（MA44 状态语义）、
  参数网格扫描、组合 walk-forward、风险覆盖层（波动率目标 + 渐进回撤降仓）。
- **真实的交易与成本建模**：涨跌停 / 停牌 / 成交量上限 / 滑点 / 二次冲击成本 / 整手 / 最低佣金 /
  拒绝原因枚举 / 小资金告警；**无未来函数**由 `DataView(as_of=...)` 强制。
- **绩效与归因**：CAGR / Sharpe / MaxDD / Calmar / 年化收益、年度与滚动归因、CAPM、容量外推、策略评分。
- **Web API**：FastAPI 任务服务（`/api/jobs` 异步任务、行情、新鲜度、因子 IC 报告）。
- **可复现**：运行清单（manifest）记录 git / 参数 / 数据区间 / 成本 / 容量假设与结果指纹。

## 安装

需要 **Python ≥ 3.10**。

```bash
git clone <repo-url> quant_codepy
cd quant_codepy
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e .

# 开发依赖（pytest / ruff / black）
pip install -e ".[dev]"
# Web 服务（FastAPI / uvicorn）
pip install -e ".[web]"
```

可选依赖（按需）：`requests`（HTTP 抓取）、`mini-racer`（解码新浪 K 线 JS）、`beautifulsoup4` /
`lxml`（同花顺 HTML）、`akshare`（纳指 / 行业分类备用数据源）。

## 数据准备

默认数据根目录为与本仓库同级的 `../data/`，也可用环境变量覆盖（`paths.py` 是唯一的路径来源）：

```bash
export QUANT1_DATA_DIR=/path/to/quant_data    # Linux / macOS
set QUANT1_DATA_DIR=<数据根目录>               # Windows cmd
$env:QUANT1_DATA_DIR = "<数据根目录>"          # PowerShell
```

数据库为 `<数据根目录>/quant_data.duckdb`（`stocks_data` / `etf_data` / `stocks_data_all` /
`stocks_data_finance` 等表）。表结构由 `quant1.data.schema` 统一创建与升级：

```python
from quant1.data import database as db
from quant1.data.schema import init_schema

con = db.connect()
init_schema(con)
```

行情 / 财务增量更新入口：

```bash
python -m quant1.data.pipeline --pool hs300            # 行情增量 + 财务 + 大表重建
python -m quant1.data.finance_pipeline --pool hs300    # 只更新财务
python -m quant1.data.industry                         # 行业分类
python -m quant1.data.compact --dry-run                # 裁剪前先看统计
```

## 快速开始

### 1. 声明式因子

```python
from quant1 import Mean, Std
from quant1.factors import library as lib
from quant1.factors.library import CLOSE

momentum = lib.get("mom20")                    # CLOSE / Delay(CLOSE, 20) - 1
boll_down = Mean(CLOSE, 20) - 2.0 * Std(CLOSE, 20)

print(momentum.dependencies, momentum.lookback)
```

### 2. 单标的策略回测

```python
from quant1.strategy import run_backtest, save_outputs

result = run_backtest(
    code="601898",
    strategy_name="双均线策略",
    params={"short_period": 2, "long_period": 23},
    start_date="2020-01-01",
    end_date="2024-12-31",
    bench=None,               # None/"none" = 标的自身买入持有
)
print(result.metrics["strategy_cagr"], result.metrics["strategy_sharpe"])
print(result.yearly)          # 年度归因
save_outputs(result, "outputs/")   # xlsx / html / png / manifest.json
```

CLI：`python -m quant1.strategy.examples --code 601898 --short 2 --long 23`

### 3. 组合 Walk-forward

```python
from quant1 import CostProfile, DataView, ExchangeRule
from quant1.data.price_fix import apply_to_view
from quant1.engine import TopN, WalkForwardEngine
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

### 4. ETF 择时（实盘级口径）

ETF 指数回测只是纸面数字，真实收益还要处理**份额折算**与**现金分红**：
`quant1.data.etf_quote.load_etf_quote` 用新浪权威的 `s` / `u` 字段校正公司行为，并与跟踪指数做
相关性 / 单日偏离 / 跟踪误差交叉校验（不通过直接抛异常）。

```python
from quant1.data.etf_quote import load_etf_quote
from quant1.strategy.etf_backtest import run_etf_timing
from quant1.strategy.etf_timing import current_signal

quotes, quality = load_etf_quote("159901")
res = run_etf_timing(quotes, period=44, code="159901")
sig = current_signal(quotes, period=44)
```

CLI：`python -m quant1.scripts.etf_timing signal|backtest|scan|compare|capacity`

### 5. 因子研究 / IC

```python
from quant1.factors.ic import ic_series
from quant1.factors.multiple_testing import bonferroni, holm, bhy

# frame: 含 date / code / hfq_close 与因子列的长表
ic = ic_series(frame, "mom20", freq=20, step=20)
```

### 6. Web 服务

```bash
python -m quant1.web                 # 默认 http://127.0.0.1:8000
python -m quant1.web --port 8080 --open
```

接口：`/api/meta`、`/api/health`、`/api/stock/{code}`、`/api/freshness`、`/api/factor-ic/report`、
`POST /api/jobs`、`/api/jobs/{id}`、`/api/jobs/{id}/cancel`、`/api/history`、
`/api/jobs/{id}/compare/{other}`。默认只绑定 `127.0.0.1`（本机单用户工具，**无鉴权**，不要直接暴露公网）。

## 目录结构

```
quant_codepy/
├── quant1/
│   ├── config.py           费率档 / 初始资金 / 印花税 / 最低佣金
│   ├── paths.py            唯一路径来源（QUANT1_DATA_DIR 可覆盖）
│   ├── core/               types / expression（表达式引擎）/ data_view（强制时点截断）
│   ├── data/               schema / database / http / codes / 抓取 / 财务 / 行业 / ETF /
│   │                       大表 / 完整性 / 新鲜度 / 压缩 / 管线 / 粗筛 / 纳指基准
│   ├── factors/            ops / library / indicators / alphas / calc / zoo / ic / icconf /
│   │                       cross_section / groups / portfolio / universe / registry /
│   │                       dashboard / composite_backtest / full_market / gate / etf_core …
│   ├── engine/             exchange（撮合）/ sizing（仓位）/ risk_overlay / walk_forward
│   ├── backtest/           timing（单标的择时）/ price_basis（价格口径唯一入口）
│   ├── strategy/           classic / etf_timing / etf_backtest / runner / manifest / multi / examples
│   ├── metrics/            performance / attribution / research / capacity / scoring /
│   │                       strategy_library / safe_math / logs / plotting / html_report
│   ├── scripts/            screen / value_filter / etf / etf_timing / sweep / weekly
│   └── web/                jobs / tasks / payload / server / __main__
├── tests/                  测试（pytest；含 tests/baseline/ 冻结基线）
├── docs/legacy_tests.tar.gz  旧项目测试归档（二进制）
├── bench/                  基准指数 parquet
├── pools/                  股票池 parquet
├── HISTORY.md              工程史：硬规则、迁移记录、决策推导与实测数字、修复的 bug
├── LICENSE                 GNU General Public License v3.0
└── pyproject.toml
```

> 只有 `README.md` 与 `HISTORY.md` 两份 Markdown：README 回答「是什么、怎么用」，HISTORY 回答「为什么、踩过什么」。

## 设计原则

1. **时点截断是类型约束，不是口头约定**：`DataView(df, as_of=...)` 在构造时校验，数据里混入更晚的
   行会直接报错；`build_universe_asof` 的 `as_of` 必须显式传入。
2. **拒绝必须有原因**：`RejectReason` 记录每一种未成交原因（涨跌停 / 停牌 / 资金不足 / 低于一手 /
   量限 / 上市不足等）；`HoldResult.n_affordable` 与 `small_capital_warning()` 主动提示小资金问题。
3. **交易规则要建模**：撮合层显式处理涨跌停、成交量上限、滑点、二次冲击成本、整手与最低佣金；
   默认 `impact_coeff=0` 保持与不含冲击的口径逐位一致。
4. **价格口径唯一入口**：`backtest.price_basis` 统一解析复权/不复权；ETF 份额折算修复走
   `data.price_fix` 与 `data.etf_quote`（公司行为来自新浪 `s`/`u` 字段，而非阈值猜测）。
5. **数字一致性**：核心计算模块均有对照测试（表达式引擎、101 个 alpha、IC、撮合、绩效、归因、
   分组回测等），能逐位一致的逐位一致，浮点求和类按 `1e-12` 相对容差。

## 测试与质量

```bash
export PYTHONIOENCODING=utf-8       # Windows 控制台建议
python -m pytest                    # 2,055 passed（默认跳过 network 标记）
python -m pytest -m network         # 需要真实网络的测试
python -m ruff check . && python -m black --check .
```

- 测试 54+ 个文件（含 101 alpha、因子库、撮合、ETF 择时、Web 等覆盖），另有 `tests/baseline/*.npz`
  冻结基线做对照。
- 默认配置 `pytest -q -m 'not network'`；真实库相关测试在数据不存在时自动跳过。

## 研究结论摘要（节选，详见 `HISTORY.md`）

- **1.0x 无杠杆下，全球资产组合的诚实结论**：夏普与回撤可以赢纳指，**年化收益赢不了**。
- **A 股选股有效**：超额年化 2016–2025 +4.28pp / 2020–2025 +12.17pp；输给纳指的是 A 股 beta，不是选股能力。
- **资产配置必须滚动前视**：事后挑资产会制造假夏普（8 只候选 154 个等权组合，事后最优比无选择高 0.42）。
- **ETF 低波动策略的效力主要来自黄金**：剔除黄金/商品后夏普从 0.922 崩到 0.242。
- **CTA 的价值在开关，不在排序**；把 CTA 做成因子会因与动量共线而失效。
- **容量**：冲击成本按平方律增长，容量结论对 `base_capital` 与成交口径高度敏感。

## 已知局限

- **ETF 复权价**：历史库 `etf_data.hfq_close` 覆盖率为 0；单标的择时改用 `load_etf_quote` 实时抓取 +
  公司行为校正，不依赖库内空列。
- **ETF 规模**：无真实市值数据源，规模门槛用 60 日成交额中位数代理。
- **组合权重**：`min_var` 的 `max_weight` 不是硬约束（无约束 QP 求解器）。
- **分组回测**：`GroupEngine` 内部用 float32 存储价格矩阵以省内存，个别结果与 float64 存在
  ~1e-8 相对差。
- **回测复权价默认 `True`**：引擎不建模股息，用不复权价会系统性低估长期收益。

## 旧项目已删除与归档

旧项目 `quant_code` 已于 2026-11-09 删除（186 个 `.py` / 61,260 行 / 242 commits）。删除前完成了四件事：

- **搬数据**：`bench/`（8 个基准 parquet）与股票池 parquet 已迁入本项目；
- **冻基线**：旧实现的确定性输出冻结进 `tests/baseline/`（1.4 MB，多个 `.npz`），新测试靠它证明逐位一致；
- **归档历史**：旧项目完整 git bundle（242 commits / 11 MB）→ `archives/legacy_quant_code.bundle`（仓库外，可 `git clone` 恢复）；
- **归档测试**：75 个旧测试文件 / 1,272 个测试 → `docs/legacy_tests.tar.gz`（未纳入 pytest 运行）。

**决定性验证**：`PYTHONPATH` 只含本项目时（旧项目不可导入），**1,760 passed**。

更详细的迁移记录、硬规则与决策推导见 [`HISTORY.md`](HISTORY.md)。

## 许可证

本项目以 **GNU General Public License v3.0（GPL-3.0）** 发布，详见 [`LICENSE`](LICENSE)。
你可以自由使用、修改、分发，但衍生作品必须以相同许可证开源。
