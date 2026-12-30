# 真实在线运行样例

本目录保存了一次经 `--verify-code` 触发的在线运行副本，用于展示实际输出格式与执行证据。原始运行信息：

- 请求：`复盘最近120个交易日，重点看均线趋势、RSI、风险、ADF、异常和成交量。`
- 模型：经 OpenAI-compatible 端点调用的 `deepseek-flash`
- 结果：`status=passed`，`interpretation_mode=taskweaver_live_model`
- 执行：在线 `code_review` 第 1 次尝试通过；TaskWeaver 原始附件状态为 `['NONE', 'SUCCESS']`，规范化为 `execution_outcome=SUCCESS`；随后独立解读回合首轮通过

| 文件 | 内容 |
| --- | --- |
| [report.md](report.md) | 可读的 Markdown 复盘报告；第 8.1 节记录代码沙盒与在线复核证据 |
| [report.json](report.json) | 结构化报告：证据、指标、ADF、异常、解读、校验、来源与重试记录 |
| [trace.json](trace.json) | LangGraph 节点轨迹与两轮 TaskWeaver trace 的审计记录 |
| [generated_analysis.py](generated_analysis.py) | TaskWeaver 最终生成并经内核执行的 Pandas 复核脚本 |

**公开副本的改动**：原始文件由程序自动生成，其中生成的代码和复核摘要包含运行机器上的项目绝对路径。公开副本仅将这些绝对路径统一替换为仓库相对路径 `data/raw/stock_daily.csv`，并把 Markdown 里的图片链接指向 `docs/assets/`；其余文本、数值和状态保留。`trace.json` 同时保留了 TaskWeaver 代码校验拒绝的初稿和最终成功稿，因此可在同目录看到两段代码块与两次原始状态 `NONE`、`SUCCESS`。

**如何复现**：

1. 按仓库根目录 [README](../../README.md) 安装依赖并配置你自己的兼容模型。
2. 在仓库根目录执行 `python main.py --verify-code --query "复盘最近120个交易日，重点看均线趋势、RSI、风险、ADF、异常和成交量。"`。
3. 实际输出取决于模型、供应商实现和运行环境，不保证一次调用即得到与本样例相同的结果或状态。本目录不是实时运行页面。

**解读边界**：内置 CSV 为确定性合成的演示数据，不是真实证券行情；代码执行 `SUCCESS` 证明生成代码在本地内核运行完成并回传输出，不证明金融结论正确，也不代表本机 `local` 模式具有强安全隔离。模型生成的解读仅消费后端已校验的数值证据，不构成投资建议。

