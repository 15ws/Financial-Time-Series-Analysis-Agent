<div align="center">

# FinTime Review Agent

**TaskWeaver × LangGraph 金融时序复盘 Agent**

把一句自然语言请求，变成一份可核验、可追溯的股票日线分析报告。

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TaskWeaver](https://img.shields.io/badge/TaskWeaver-0.0.12-2F6F9F)](https://github.com/microsoft/TaskWeaver)
[![LangGraph](https://img.shields.io/badge/LangGraph-StateGraph-1C3D5A)](https://github.com/langchain-ai/langgraph)
[![Tests](https://img.shields.io/badge/tests-25%20passed-brightgreen)](tests/)
[![Stage](https://img.shields.io/badge/stage-research%20MVP-orange)](#-适用范围与局限)

[效果预览](#-效果预览) · [快速开始](#-快速开始) · [在线触发-CodeInterpreter](#-在线触发-codeinterpreter) · [架构设计](#-架构设计) · [真实运行样例](docs/demo/report.md)

</div>

> [!NOTE]
> 这是一个面向**单标的、日线、复盘场景**的数据分析 Agent 原型，不是自动交易系统，也不构成投资建议。仓库内置 CSV 是合成的演示数据，不代表任何真实证券或策略业绩。

## 为什么做这个项目

金融数据分析的难点不只是“生成一段看起来很专业的文字”，而是让每个结论**有数可查、算错能停、出错可追溯**。如果让大模型从头算到尾，会同时遇到三类问题：模型可能算错数、幻觉无法定位、调用失败后只能整段重来。

本项目把职责拆开：

- **数值权威交给确定性 Python 工具。** Pandas 计算收益、均线、RSI、MACD、回撤、波动率与夏普比率；statsmodels 做 ADF 检验；scikit-learn Isolation Forest 识别异常。
- **LangGraph 管理状态、分支、校验和有界重试。** 指标值域错误与“异常数量不在合理区间”区别处理，避免用重试掩盖坏数据。
- **TaskWeaver 负责模型侧能力。** 通过 OpenAI-compatible 适配器接入不同供应商的模型，并在显式开启在线代码复核时生成、执行 Pandas 代码，返回真实的执行状态和输出。
- **LLM 只解释已验证证据。** 解读必须引用后端 `finding_id`，文本中出现的每个金融数字必须能在证据中找到；否则带反馈重试，达到上限则使用**明确标注来源**的模板回退。
- **报告与证据一起交付。** 输出 Markdown、结构化 JSON、三张图表、节点轨迹和捕获到的生成代码，数值、叙事与执行审计互不覆盖。

## ✨ 效果预览

以下是一次**真实在线运行**的结果：内置合成日线、最近 120 个观测、在线开启 `--verify-code`。

[![价格结构、均线与异常点](docs/assets/market_overview.png)](docs/demo/report.md)

<sub>收盘价、MA5/20/60、Isolation Forest 异常标记与成交量 · 点击图片查看完整样例报告</sub>

| 维度 | 那次运行的结果 |
| --- | --- |
| 数据 | 518 行合成日线；分析窗口 2025-02-02 至 2025-06-01，共 120 个观测 |
| 收益与风险 | 区间收益 -4.0564%；年化波动率 16.1501%；最大回撤 -13.2107%；夏普比率 -0.4701 |
| 趋势与动量 | MA5 116.277；MA20 118.429；RSI14 39.4546；MACD 柱值 -0.2616 |
| 平稳性 | 收盘价 ADF p=0.3766（不拒绝单位根原假设）；日收益 p<0.0001 |
| 异常识别 | 6 / 120 个观测被标记，占 5.00%；后端允许区间 1–9；`n_estimators=200, random_state=42` |
| 结果校验 | 15 / 15 项数值检查通过；解读 grounding 问题 0 项；解读首轮通过 |
| 在线代码执行 | `--verify-code` 的代码复核第 1 次尝试通过；原始附件状态 `['NONE', 'SUCCESS']`；规范化结论 **`SUCCESS`** |

<table>
<tr>
<td width="50%"><img src="docs/assets/momentum_risk.png" alt="RSI 与 MACD"></td>
<td width="50%"><img src="docs/assets/risk_path.png" alt="回撤路径与滚动波动率"></td>
</tr>
<tr>
<td align="center"><sub>RSI14 与 MACD 动能</sub></td>
<td align="center"><sub>回撤路径与年化滚动波动率</sub></td>
</tr>
</table>

**样例产物**：[完整 Markdown 报告](docs/demo/report.md) · [结构化 report.json](docs/demo/report.json) · [执行轨迹 trace.json](docs/demo/trace.json) · [TaskWeaver 生成的 Pandas 脚本](docs/demo/generated_analysis.py)

> 表中数值仅描述这份合成样本，不是策略收益承诺；一次在线 `SUCCESS` 也不代表每次模型调用或每种供应商都必然成功。公开样例的保密处理与背景见 [样例说明](docs/demo/README.md)。

## 🚀 快速开始

### 1. 环境与安装

推荐使用独立的 Python 虚拟环境。本项目在 **Windows + Python 3.13.9 + TaskWeaver 0.0.12（`local` 内核）** 下完成实测；TaskWeaver 的部分旧依赖在不同平台或 Python 版本下可能需要额外构建工具，如遇安装问题，建议优先尝试干净的 **Python 3.11** 环境。

```powershell
git clone <你的仓库地址> TaskWeaver-Fin-Agent
cd TaskWeaver-Fin-Agent
python -m venv .venv

# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# macOS / Linux: source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements-taskweaver.txt
```

`requirements-taskweaver.txt` 会安装核心依赖和 `taskweaver==0.0.12`。如果只想运行单元测试或先体验无 TaskWeaver 的降级路径，安装 `requirements.txt` 即可。

### 2. 先跑不需要密钥的离线演示

```powershell
python main.py --offline
```

离线模式**不调用远程大模型**：本地 loopback SSE 模型替身驱动真实的 TaskWeaver `Planner → CodeInterpreter → Planner` 流程，Pandas 复核代码由本地 mock 提供，并在 TaskWeaver 的代码执行路径中运行。它适合检查安装、图表和产物；不是模型能力评测。

如果当前环境没有安装 TaskWeaver，离线模式会退回确定性模板并在报告中明确标记 `local_template_fallback_no_taskweaver`，不会伪造代码执行轨迹。

### 3. 配置自己的在线模型

TaskWeaver 的 `llm.api_type=openai` 表示 **OpenAI-compatible 协议**，不是只能使用 OpenAI 官方模型。将 `.env.example` 复制为 `.env`，填入你自己供应商的兼容端点、模型名和**新密钥**：

```powershell
Copy-Item .env.example .env
```

```dotenv
LLM_API_KEY=your-new-key
LLM_API_BASE=https://your-provider.example/v1
LLM_MODEL=your-model
LLM_RESPONSE_FORMAT=text
LLM_TOP_P=0.9
LLM_MAX_TOKENS=8192
TASKWEAVER_KERNEL_MODE=local
```

| 配置 | 说明 |
| --- | --- |
| `LLM_API_KEY` | 你的供应商密钥；只放本机 `.env`，不要提交、截图或发到 issue |
| `LLM_API_BASE` / `LLM_MODEL` | 兼容 Chat Completions 的服务地址与模型名；本次真实在线样例使用 `deepseek-flash` |
| `LLM_RESPONSE_FORMAT` | 默认 `text`；只有供应商明确支持时才改为 `json_object` 等值 |
| `LLM_TOP_P` / `LLM_MAX_TOKENS` | 默认 `0.9` / `8192`；完整解读 JSON 需要足够的输出预算 |
| `TASKWEAVER_KERNEL_MODE` | `local`（默认，已验证）或 `container`（需 Docker，本项目未验证） |
| `TASKWEAVER_PROJECT_DIR` | 可选；TaskWeaver 运行目录，默认仓库内 `tw_project/` |

> [!WARNING]
> 不要复用曾经出现在压缩包、聊天记录或截图中的旧密钥；如怀疑泄露，请先在供应商控制台吊销并轮换。`.env`、`.deps/`、运行日志和 `outputs/` 已加入 `.gitignore`。

### 4. 运行在线分析

```powershell
# 在线证据化解读：Planner 可能直接回答，不保证执行代码
python main.py --query "复盘最近120个交易日，重点看均线趋势、RSI、风险、ADF、异常和成交量。"

# 显式触发在线 CodeInterpreter 代码复核
python main.py --verify-code --query "复盘最近120个交易日，重点看均线趋势、RSI、风险、ADF、异常和成交量。"
```

#### CLI 参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--query` | “复盘最近120个交易日，重点看均线趋势、RSI、风险、ADF、异常和成交量。” | 中文分析请求，最多 500 字符 |
| `--csv` | `data/raw/stock_daily.csv` | 输入日线 CSV；至少 60 个有效观测 |
| `--output-dir` | `outputs/` | 每次运行创建独立 `run_<时间>_<id>/` 目录 |
| `--offline` | 关闭 | 使用本地模型替身，不需要 API key / 网络 |
| `--verify-code` | 关闭 | 在线模式下增加独立的 TaskWeaver CodeInterpreter 复核回合 |

`plan_request` 是**规则解析器**而不是开放式 LLM 规划：它从中文请求提取“最近 N 个交易日 / 半年 / 一年”等窗口、六类关注维度以及可选的异常比例。超出范围或不足 60 个观测会直接报错。

## 🧪 在线触发 CodeInterpreter

**普通在线请求不保证执行代码。** 它的目标是让 TaskWeaver 解读已经校验的证据，实时 Planner 完全可能直接返回文字。只有当你的请求明确要求“用代码复核”，并且实际 trace 中出现真实 `SUCCESS`，才可以把这次运行描述为“在线生成并执行了分析代码”。

本项目把这条流程做成显式选项 `--verify-code`：

```powershell
python main.py --verify-code --query "复盘最近120个交易日，重点看均线趋势、风险、ADF和异常"
```

当 `validate_results` 通过后，LangGraph 进入独立的 `code_review` 节点：

1. 单独发起一轮 TaskWeaver 请求，给出本地 CSV、真实列名、复核窗口与计算口径，要求 Planner **第一步必须 `send_to=CodeInterpreter`**，看到真实执行结果后才能总结。
2. 适配器读取 TaskWeaver 会话的原始 `execution_status`、代码块、执行结果与附件路径，而不是相信模型的自然语言自述。
3. 只有规范化后的最后状态为 `SUCCESS`，并且**同一轮同时捕获到非空代码块和实际执行输出**，复核才通过。模型只说“执行成功”、没有代码或没有输出，都不算通过。
4. 未通过时把具体原因（例如本轮没有执行代码）反馈给下一次尝试，最多 **2 次尝试**；仍失败则返回退出码 `1`，写 `code_review_failure.json`，不生成报告，做到失败关闭。
5. 复核通过后进入独立的 `interpret` 回合生成 JSON 解读。两轮 trace 分开保存，解读回合不会覆盖 `provenance.taskweaver_trace` 中的代码证据。

那次真实在线样例的终端/报告证据：

```text
数据与校验：status=passed，15/15 项数值校验通过
在线代码复核：passed，尝试 1 次
TaskWeaver 原始附件状态：['NONE', 'SUCCESS']
规范化执行结论：SUCCESS
捕获代码块：2 个（含被 TaskWeaver 自身代码校验拒绝的初稿和最终成功稿）
后续证据化解读：taskweaver_live_model，首轮通过
```

对应字段在 [report.json](docs/demo/report.json) 的 `provenance.code_review`、`provenance.taskweaver_trace`、`provenance.taskweaver_interpretation_trace`，以及 [report.md 第 8.1 节](docs/demo/report.md)。`--offline` 已在一轮内驱动代码执行，不需要也不应再触发一次在线复核。

`SUCCESS` 证明的是**代码在本地内核中运行完成并且结果被回传**；它不证明金融结论正确，也不代表本地内核是强隔离沙盒。在线复核依赖供应商的兼容工具调用行为，换模型或换请求可能重试或失败关闭；本仓库只对该次样例做过在线验证。

## 🏗 架构设计

```mermaid
flowchart TD
    Q["自然语言请求 + 日线 CSV"] --> PLAN["plan_request<br/>抽取窗口、关注维度、异常比例"]
    PLAN --> LOAD["load_and_validate"]
    LOAD --> METRICS["calculate_metrics"]
    METRICS --> ANOM["detect_anomalies"]
    ANOM --> VALIDATE{"validate_results"}

    VALIDATE -- "仅异常数量失败且未达重试上限" --> ANOM
    VALIDATE -- "指标值域等不可重试错误 / 重试耗尽" --> FAIL["validation_failed<br/>不生成报告"]
    VALIDATE -- "通过，且在线开启 --verify-code" --> CODE["code_review"]
    VALIDATE -- "通过，普通在线 / 离线" --> INTERP["interpret"]

    CODE -- "真实 SUCCESS + 代码 + 输出" --> INTERP
    CODE -- "尝试上限仍失败" --> CFAIL["code_review_failed<br/>不生成报告"]

    INTERP -- "schema / grounding 失败且未达上限" --> INTERP
    INTERP -- "通过" --> CHARTS["generate_charts"]
    INTERP -- "达到上限" --> FALLBACK["fallback_interpretation<br/>模板回退并标记来源"]
    FALLBACK --> CHARTS
    CHARTS --> REPORT["write_report<br/>Markdown + JSON + trace + 代码"]
```

### 各层职责

| 层 | 位置 | 做什么 |
| --- | --- | --- |
| 请求规划 | `src/planning.py` | 确定性抽取 lookback、focus、`contamination`；校验至少 60 个观测 |
| 数据与数值 | `src/market_data.py`、`src/finance_metrics.py`、`src/anomaly_detector.py` | 清洗、指标、ADF、Isolation Forest；不调用 LLM |
| 证据与解读契约 | `src/findings.py`、`src/interpretation.py` | 生成趋势/动量/风险/平稳性/异常/量能六类证据，校验解读 JSON 与数字 grounding |
| 独立校验 | `src/validation.py` | 指标值域、ADF p 值、标签与异常数量；输出可重试标记 |
| 状态编排 | `src/agent/graph.py`、`src/agent/interpreter.py` | LangGraph 节点、条件分支、重试反馈、在线代码复核与解读提示 |
| 模型与执行边界 | `src/agent/taskweaver_adapter.py`、`src/mock_llm.py` | 驱动 TaskWeaver 会话、解析 trace、OpenAI-compatible 配置、离线模型替身 |
| 报告与可视化 | `src/charts.py`、`src/report.py`、`src/agent/runner.py` | 三张 PNG、Markdown、JSON、`trace.json`、捕获生成脚本 |

### 数值口径

- **行情输入**：必需 `date`、`close`，可选 `volume`；支持常见别名和日期排序去重。缺失收盘价、非正价格、非有限值会被拒绝，不会静默填补。列契约见 [data/schema.md](data/schema.md)。
- **趋势与动量**：MA5/10/20/60、Wilder RSI14、MACD 12/26/9；均线等指标在完整历史上预热，权威摘要取窗口末值。
- **风险**：区间收益、年化波动率（窗口日收益样本标准差 × √252）、最大回撤（窗口内相对历史峰值）、夏普比率（无风险利率按 0 近似，零波动时为空）；另给出 10 日滚动年化波动路径。
- **平稳性**：对窗口收盘价和日收益分别做 ADF，原假设为存在单位根，`p < 0.05` 才拒绝。`p` 不显著只表示证据不足，不等于证明非平稳。
- **异常识别**：在分析窗口拟合 `IsolationForest(n_estimators=200, random_state=42, contamination=默认0.05)`，特征为日收益、10 日滚动波动率和成交量变化；`contamination` 是参数而不是准确率。
- 更完整的字段定义与边界见 [data_dictionary.md](data_dictionary.md)。

### 校验、回退与失败语义

**确定性校验（15 项）**覆盖：窗口至少 60 行且与指标窗口一致；收盘价和 MA 为正的有限数；收益在 `[-100%, 100%]`；RSI 在 `[0, 100]`；年化波动率有限且非负；最大回撤在 `[-100%, 0]`；夏普比率有限或允许空值；价格/动量快照有限且内部一致；ADF 统计量有限、p 值在 `[0, 1]`；异常标签仅 0/1、标签和等于数量，并落在 `[1, max(2, ceil(n × contamination × 1.5))]`。

**解读 grounding** 要求 Pydantic schema 完整且没有多余字段，`observations[].finding_id` 必须来自后端证据，标题/摘要/观察/风险/方法说明里的整数与小数必须能在证据文本中按规范化数字找到（如 `12.340` 与 `12.34` 等价）。被截断的外层 JSON 会被当作格式错误拒绝；句首 `1)` 等列表标号不会误判为金融数字。

| 失败类型 | 处理方式 | 尝试上限 | 最终行为 |
| --- | --- | --- | --- |
| 指标值域、ADF 值域、标签等失败 | 不重试，记录具体检查项 | — | `validation_failed`，不生成报告 |
| **仅**异常数量不在合理区间 | 调整随机种子重新检测 | 初次 + 最多 2 次重跑 | 仍失败则 `validation_failed` |
| 解读 schema / grounding / 调用失败 | 带具体原因反馈给下一轮 | 最多 2 次尝试 | 回退到 `validated_template_fallback`，继续产出并标注来源 |
| 在线代码复核未取得可验证的 `SUCCESS` | 带失败原因提示重试 | 最多 2 次尝试 | `code_review_failed`，退出码 1，不生成报告 |

这些校验是可证伪的工程约束，不是“消灭幻觉”的承诺：grounding 只核对数字来源，不判断因果、语气或语义是否过度推断；异常数量范围是运营层 sanity check，不是统计置信区间或准确率。

## 📦 输出产物

每次运行写入 `outputs/run_<日期>_<时间>_<随机ID>/`：

```text
outputs/run_.../
├── report.md                 可读的中文复盘报告，引用同目录图表
├── report.json               结构化报告：证据、指标、ADF、异常、解读、校验、来源
├── trace.json                LangGraph 节点轨迹、重试、每次解读反馈、两轮 TaskWeaver trace
├── market_overview.png       收盘价、均线、异常点、成交量
├── momentum_risk.png         RSI14 与 MACD
├── risk_path.png             回撤与年化滚动波动率
└── generated_analysis.py     捕获到代码时存在；在线复核通过或离线真实执行时出现
```

失败关闭时还会出现 `validation_failure.json` 或 `code_review_failure.json`，其中保留失败原因、已完成节点和必要的原始 trace。`outputs/` 被 `.gitignore` 忽略；[docs/demo/](docs/demo/) 是唯一随仓库发布的脱敏归档样例。

## ✅ 测试与质量

```powershell
python -m pytest
```

当前仓库共 **25 个测试，全部通过**，覆盖：

- 请求解析、CSV 清洗与数据质量、金融指标/ADF 值域、异常阈值；
- grounding 正反例（列表序号不误报、正文幻觉数字仍被拒、截断 JSON 不偷取嵌套片段）；
- 异常重试成功/耗尽、解读重试/模板回退、TaskWeaver 不可用时的透明降级；
- 图表、JSON/Markdown 报告、核验适配器参数命名空间；
- 在线 `code_review` 成功、首轮未执行后带反馈重试成功、两次失败关闭、适配器异常关闭、离线不重复触发，以及两轮 trace 隔离。

其中图编排测试使用可控的注入假适配器验证控制流，**不是 25 个真实 LLM 集成测试**。真实 TaskWeaver 本地执行可运行 `python main.py --offline`；真实在线代码执行需要你自己的兼容模型和 `python main.py --verify-code`。`.github/workflows/tests.yml` 在 Python 3.11 上安装核心依赖并运行测试，不依赖 API key 或 TaskWeaver。

## 📂 项目结构

```text
TaskWeaver-Fin-Agent/
├── main.py                         命令行入口
├── data/
│   ├── raw/stock_daily.csv         518 行确定性合成日线
│   └── schema.md                   输入契约
├── data_dictionary.md              指标口径与术语
├── docs/
│   ├── assets/                     三张实测图表
│   └── demo/                       真实在线运行的脱敏报告、JSON、trace、生成脚本
├── src/
│   ├── planning.py                 规则式请求规划
│   ├── market_data.py              加载、清洗、质量告警
│   ├── finance_metrics.py          MA/RSI/MACD/风险指标/ADF
│   ├── anomaly_detector.py         Isolation Forest
│   ├── findings.py                 六类证据
│   ├── interpretation.py           解读 schema、grounding、模板回退
│   ├── validation.py               数值与异常校验
│   ├── charts.py                   三张图
│   ├── report.py                   Markdown / JSON 报告
│   ├── mock_llm.py                 离线 loopback SSE 模型替身
│   └── agent/
│       ├── taskweaver_adapter.py   TaskWeaver 适配器与 trace 提取
│       ├── interpreter.py          在线代码复核/解读提示与离线代答
│       ├── graph.py                LangGraph StateGraph 与路由
│       └── runner.py               运行与落盘
├── tests/                          单元测试与图编排测试
├── .env.example                    配置模板，不含真实密钥
├── .gitignore
├── requirements.txt                核心依赖
├── requirements-taskweaver.txt     核心依赖 + taskweaver==0.0.12
└── .github/workflows/tests.yml     CI
```

## ⚠️ 适用范围与局限

- **单一标的日线复盘**：当前不做多标的横截面对比、基准归因、因子模型、分钟级/高频或自动交易。
- **自然语言规划是有界的**：`plan_request` 用正则/关键词抽取窗口、维度和异常比例，不是通用开放式 Agent 规划。
- **合成数据与样本内统计**：内置数据是确定性合成的演示序列；ADF、回撤、夏普等仅是历史描述，不是预测或投资建议。
- **执行隔离取决于配置**：实测为 `local` 内核，在当前用户权限下运行生成代码，不等同于强隔离沙盒；`container` 模式未验证。不要在本机以高权限账号运行不受信任的在线生成代码。
- **在线稳定性未做大规模评测**：只对单次真实在线样例做过端到端验证；不同供应商对工具调用/参数/JSON 的兼容性可能不同，失败时按设计重试或回退/关闭。
- **未验证真实行情质量**：真实数据应先处理复权、停牌、交易日历、缺失与异常值口径；当前加载器不会自动过滤周末记录，而是保留并告警。

可能的后续方向：多标的与基准对比、LLM 结构化任务规划、真实行情数据适配、Docker 隔离与执行审计强化、多模型多请求的委派率/首轮通过率/数值一致率评测。

## 开发提示

- 代码使用 `from __future__ import annotations` 与 Python 3.10+ 类型语法；生产接入时请保留所有失败模式与来源标记，勿把模板回退写成真实模型解读。
- 想排查 `validated_template_fallback`：先看 `trace.json` 中 `interpretation_history` 的具体 `issues`，再看 `tw_project/logs/task_weaver.log`；不要只凭最终报告标题判断调用是否成功。
- 想排查在线未执行代码：查看 `provenance.code_review.attempts[].raw_execution_statuses / code_blocks` 和 `provenance.taskweaver_trace`。不要在 README、简历或面试中把普通在线解读描述成已验证的实时代码执行。
- 提交前请运行 `git status`，确认没有 `.env`、`.deps/`、`tw_project/workspace/`、真实日志或个人绝对路径进入版本库。

## English overview

**FinTime Review Agent** is a research MVP for natural-language review of a single stock's daily time series. LangGraph orchestrates deterministic analytics (Pandas, statsmodels ADF, scikit-learn IsolationForest), numerical/schema validation, bounded retries and fallback routing. TaskWeaver provides the LLM side through an OpenAI-compatible adapter and, when `--verify-code` is enabled online, a separately traced CodeInterpreter review that is accepted only with real `SUCCESS`, captured code and actual execution output. The included CSV is synthetic, the tested setup uses a local kernel, and the project is not investment advice or a production trading system.

---

<sub>如果这个项目对你有帮助，欢迎 Star、提 issue 或提交 PR。使用真实密钥、真实行情与生成代码前，请先阅读上面的适用范围与局限。</sub>
