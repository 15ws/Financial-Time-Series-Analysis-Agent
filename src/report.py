"""Build the structured report and its human-readable Markdown rendering."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .outputs import write_json, write_text


def build_structured_report(state: dict[str, Any]) -> dict[str, Any]:
    """Assemble a serialisable, auditable report from validated pipeline state."""

    report = {
        "schema_version": "1.0",
        "report_type": "financial_time_series_review",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": "passed",
        "request": {
            "query": state["query"],
            "spec": state["spec"],
        },
        "provenance": {
            "engine": "TaskWeaver + LangGraph",
            "interpretation_mode": state.get("interpretation_mode", "unknown"),
            "model": state.get("model_label", "not-applicable"),
            "numeric_authority": "本地确定性金融工具；LLM 只负责基于证据的解读",
            "taskweaver_trace": state.get("tw_trace", {}),
            "taskweaver_interpretation_trace": state.get("interpretation_trace", {}),
            "code_review": state.get("code_review", {}),
            "retry_counts": {
                "anomaly_retries": state.get("retry_count", 0),
                "interpretation_attempts": state.get("interpret_attempts", 0),
                "grounding_retries": state.get("grounding_retries", 0),
            },
            "interpretation_history": state.get("interpretation_history", []),
        },
        "data_quality": state["quality"],
        "evidence": state["findings"],
        "metrics": state["metrics"],
        "stationarity": state["stationarity"],
        "anomalies": state["anomalies"],
        "interpretation": state["interpretation"],
        "charts": state.get("chart_artifacts", []),
        "validation": {
            "numeric_checks": state.get("validation_checks", []),
            "interpretation_issues": state.get("interpretation_issues", []),
            "all_numeric_checks_passed": all(c["passed"] for c in state.get("validation_checks", [])),
            "interpretation_grounded": state.get("grounding_passed", False),
        },
        "limitations": [
            "历史统计与模型异常分数不构成未来预测、基本面结论或投资建议。",
            "ADF 不显著只表示不能拒绝单位根原假设；不显著不等于证明序列非平稳。",
            "默认样本为合成 CSV 时，仅用于技术演示，不代表真实上市公司。",
        ],
    }
    if report["provenance"]["code_review"]:
        report["limitations"].append(
            "在线 CodeInterpreter 的 SUCCESS 仅证明生成代码在本地内核中运行完成，不证明业务结论正确；"
            "数值权威仍是后端确定性工具，local 执行模式不等同于强隔离沙盒。"
        )
    return report


def _fmt(value: Any, suffix: str = "") -> str:
    if value is None:
        return "不适用"
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, (int, float)):
        return f"{value:,.6g}{suffix}"
    return f"{value}{suffix}"


def _cell(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def render_markdown(report: dict[str, Any]) -> str:
    m = report["metrics"]
    q = report["data_quality"]
    a = report["anomalies"]
    adf = report["stationarity"]
    interpretation = report["interpretation"]
    trace = report["provenance"]["taskweaver_trace"]
    issue_count = len(report["validation"]["interpretation_issues"])
    lines = [
        "# 金融时序分析复盘报告",
        "",
        f"> 生成时间（UTC）：{report['generated_at']}  ",
        f"> 原始问题：{report['request']['query']}",
        "",
        "## 1. 执行摘要",
        "",
        f"**{interpretation['headline']}**",
        "",
        interpretation["summary"],
        "",
        f"- 分析窗口：{m['window']['start']} 至 {m['window']['end']}（{m['window']['rows']} 个交易日）",
        f"- 区间收益：{_fmt(m['price']['period_return_pct'])}%；最大回撤：{_fmt(m['risk']['max_drawdown_pct'])}%；年化波动率：{_fmt(m['risk']['annualized_volatility_pct'])}%",
        f"- 孤立森林异常：{a['count']} 个；后端允许区间：{a['expected_range'][0]}–{a['expected_range'][1]} 个",
        f"- 数值校验：{len(report['validation']['numeric_checks'])} 项；解读 grounding 问题：{issue_count} 项",
        "",
        "## 2. 证据化解读",
        "",
    ]
    for item in interpretation["observations"]:
        lines.append(f"- **{item['finding_id']}**：{item['comment']}")
    lines.extend(["", "### 风险提示", ""])
    for risk in interpretation["risks"]:
        lines.append(f"- {risk}")
    lines.extend(
        [
            "",
            f"解读来源：`{report['provenance']['interpretation_mode']}`。{interpretation['methodology_note']}",
            "",
            "## 3. 指标快照（后端计算，不经过 LLM）",
            "",
            "| 模块 | 指标 | 数值 |",
            "| --- | --- | ---: |",
            f"| 价格 | 期初 / 期末收盘 | {_fmt(m['price']['start_close'])} / {_fmt(m['price']['last_close'])} |",
            f"| 价格 | 区间收益 | {_fmt(m['price']['period_return_pct'], '%')} |",
            f"| 价格 | 区间最高 / 最低收盘 | {_fmt(m['price']['period_high'])} / {_fmt(m['price']['period_low'])} |",
            f"| 趋势 | MA5 / MA10 / MA20 / MA60 | {_fmt(m['moving_averages']['ma5'])} / {_fmt(m['moving_averages']['ma10'])} / {_fmt(m['moving_averages']['ma20'])} / {_fmt(m['moving_averages']['ma60'])} |",
            f"| 趋势 | 排列判定 | {m['moving_averages']['trend_label']} |",
            f"| 动量 | RSI14（{m['momentum']['rsi_label']}） | {_fmt(m['momentum']['rsi14'])} |",
            f"| 动量 | MACD / Signal / Histogram | {_fmt(m['momentum']['macd'])} / {_fmt(m['momentum']['macd_signal'])} / {_fmt(m['momentum']['macd_histogram'])} |",
            f"| 风险 | 年化波动率 | {_fmt(m['risk']['annualized_volatility_pct'], '%')} |",
            f"| 风险 | 最大回撤 | {_fmt(m['risk']['max_drawdown_pct'], '%')} |",
            f"| 风险 | 夏普比率（无风险利率 {m['risk']['risk_free_rate']}） | {_fmt(m['risk']['sharpe_ratio'])} |",
            f"| 成交量 | 最新 / 窗口均值 | {_fmt(m['volume']['latest'])} / {_fmt(m['volume']['average'])} |",
            "",
            "口径：年化波动率 = 窗口日收益样本标准差 × √252；最大回撤基于窗口内收盘价的历史峰值；"
            "RSI14 使用 Wilder 平滑；均线采用简单移动平均。仅根据窗口内数据计算，窗口之前的指标预热使用可用历史。",
            "",
            "## 4. ADF 平稳性检验",
            "",
            "原假设 H0：序列存在单位根（非平稳）。显著性水平 α = "
            + str(adf["significance"])
            + "；仅当 p < α 时拒绝 H0。",
            "",
            "| 序列 | ADF 统计量 | p 值 | 滞后阶数 | 是否拒绝 H0 | 结论 |",
            "| --- | ---: | ---: | ---: | --- | --- |",
        ]
    )
    for label, key in (("收盘价", "close"), ("日收益率", "returns")):
        item = adf[key]
        lines.append(
            f"| {label} | {_fmt(item['statistic'])} | {_fmt(item['p_value'])} | {item['lags']} | "
            f"{'是' if item['is_stationary'] else '否'} | {_cell(item['conclusion'])} |"
        )
    lines.extend(
        [
            "",
            "## 5. 孤立森林异常识别",
            "",
            f"- 模型：`{a['model']}`；估计器：{a['estimator']}，{a['n_estimators']} 棵树，random_state={a['random_state']}。",
            f"- 训练窗口：最近 {a['window_rows']} 个观测；contamination={a['contamination']}；特征：{', '.join(a['features'])}。",
            f"- 识别异常：**{a['count']}** 个（{_fmt(a['rate_pct'], '%')}）；后端数量校验区间：{a['expected_range'][0]}–{a['expected_range'][1]}。",
            "- 说明：该检查验证标签数量是否合理、标签是否与窗口和预测结果一致；孤立森林分数不是基本面临界事件或未来收益预测。",
            "",
            "| 日期 | 收盘价 | 当日收益 | 成交量 | 异常分数 |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    if a["points"]:
        for point in a["points"]:
            lines.append(
                f"| {point['date']} | {_fmt(point['close'])} | {_fmt(point['daily_return_pct'], '%')} | "
                f"{_fmt(point['volume'])} | {_fmt(point['anomaly_score'])} |"
            )
    else:
        lines.append("| 无 | — | — | — | — |")
    lines.extend(["", "## 6. 可视化图表", ""])
    for chart in report["charts"]:
        lines.extend(
            [
                f"### {chart['title']}",
                "",
                f"![{chart['title']}](./{chart['path']})",
                "",
                chart["description"],
                "",
            ]
        )
    lines.extend(
        [
            "## 7. 数据质量与适用边界",
            "",
            f"- 来源：`{q['source_file']}`；原始 {q['raw_rows']} 行，清洗后 {q['clean_rows']} 行。",
            f"- 日期范围：{q['start']} 至 {q['end']}；删除重复日期 {q['duplicate_dates_removed']} 条；缺失收盘价 {q['missing_close']} 条。",
            f"- 原始日期已排序：{_fmt(q['was_sorted'])}；周末记录 {q['weekend_rows']} 条（保留并提示）；最大日历间隔 {q['max_calendar_gap_days']} 天。",
        ]
    )
    for warning in q["warnings"]:
        lines.append(f"- 警告：{warning}")
    if not q["warnings"]:
        lines.append("- 未发现重复日期、缺价或量能字段问题。")
    review = report["provenance"].get("code_review") or {}
    raw_statuses = ", ".join(trace.get("execution_statuses", [])) or "未捕获"
    outcome = trace.get("execution_outcome") or "NOT_CAPTURED"
    lines.extend(
        [
            "",
            "## 8. 校验、代码沙盒与重试审计",
            "",
            "### 8.1 TaskWeaver 代码解释器",
            "",
            f"- **执行结论：{outcome}**；TaskWeaver 原始附件状态：{raw_statuses}；会话轮次：`{trace.get('round_id') or '未捕获'}`。",
            f"- 捕获代码块：{len(trace.get('code_blocks', []))} 个；完整脚本见同目录 `generated_analysis.py`（如有）。",
        ]
    )
    if review:
        lines.append(
            "- 在线代码复核："
            + ("通过" if review.get("passed") else "未通过")
            + f"；尝试 {review.get('attempt_count', 0)} 次；执行结论 {review.get('execution_outcome', 'NOT_EXECUTED')}；"
            + "实际打印结果与逐次状态见 `report.json` 的 provenance.code_review。"
        )
    results = trace.get("execution_results", [])
    if results:
        # Keep the audit section readable; the complete trace is in the JSON.
        snippet = results[-1].strip().replace("```", "")
        lines.extend(["", "```text", snippet[:1800], "```"])
    if review.get("review_summary"):
        lines.extend(["", "模型复核回复：" + review["review_summary"][:1200]])
    lines.extend(
        [
            "",
            "### 8.2 确定性结果校验",
            "",
            "| 检查项 | 结果 | 说明 |",
            "| --- | --- | --- |",
        ]
    )
    for check in report["validation"]["numeric_checks"]:
        lines.append(
            f"| {check['name']} | {'PASS' if check['passed'] else 'FAIL'} | {_cell(check['message'])} |"
        )
    prov = report["provenance"]
    lines.extend(
        [
            "",
            "### 8.3 解读校验与重试",
            "",
            f"- 解读模式：`{prov['interpretation_mode']}`；模型：`{prov['model']}`。",
            f"- 异常结果重试次数：{prov['retry_counts']['anomaly_retries']}；解读尝试次数：{prov['retry_counts']['interpretation_attempts']}；grounding 回退次数：{prov['retry_counts']['grounding_retries']}。",
            "- 解读经 Pydantic 结构与语义校验：finding_id 必须来自后端证据；文本中每个数字都必须原样出现在证据中，不能自行计算、单位换算或四舍五入。",
            "",
            "## 9. 局限性与复现",
            "",
        ]
    )
    for limitation in report["limitations"]:
        lines.append(f"- {limitation}")
    lines.extend(
        [
            "",
            "本报告由 LangGraph 状态图自动生成。数值指标、异常检测、校验结果与叙事解读分别保存；"
            "完整字段、重试计数及 TaskWeaver 附件见同目录 `report.json`。",
            "",
        ]
    )
    return "\n".join(lines)


def write_report(report: dict[str, Any], output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "report.json"
    md_path = output_dir / "report.md"
    write_json(json_path, report)
    write_text(md_path, render_markdown(report))
    return json_path, md_path
