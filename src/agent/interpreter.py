"""TaskWeaver prompts and the deterministic offline responder."""

from __future__ import annotations

import json
from typing import Any

from src.findings import focus_label
from src.interpretation import build_local_interpretation


def build_interpretation_prompt(findings: list[dict[str, Any]], focus: list[str]) -> str:
    """Give the model evidence, not raw rows, and demand auditable prose."""

    payload = {
        "task": "基于后端证据做金融时序复盘解读；不要调用外部金融插件或编造价格。",
        "focus_labels": [focus_label([item]) for item in focus],
        "evidence": findings,
        "output_contract": {
            "headline": "一句中文标题",
            "summary": "三点以内中文总结；只能引用 evidence 中的数字",
            "observations": [{"finding_id": "evidence 中的 id", "comment": "对应解读"}],
            "risks": ["风险提示"],
            "methodology_note": "方法说明",
        },
    }
    return (
        "你是金融时序分析报告解读器。以下是已经由 Pandas、statsmodels 和 "
        "IsolationForest 计算并校验过的证据。请只做解释，不改写数值、不新增标的、"
        "不给出买卖建议。若你是 TaskWeaver Planner，必须优先遵守 Planner 的响应 JSON schema；"
        "不需要执行代码时直接 send_to=User，并把符合 output_contract 的 JSON 对象序列化到 response.message。"
        "最终解读必须是符合 output_contract 的单个 JSON 对象，所有数字必须原样来自 evidence，"
        "不得自行计算或换算。保持简洁：summary 用连贯短句而非编号列表，每条 comment 控制在一到两句，"
        "避免 plan_reasoning 冗长；确保 response.message 中是完整合法、括号闭合的 JSON。\n"
        + json.dumps(payload, ensure_ascii=False)
    )


def build_code_generation_prompt(
    csv_path: str, metrics: dict[str, Any], anomalies: dict[str, Any]
) -> str:
    """A mock-model prompt for code that is genuinely executed by TaskWeaver."""

    lookback = int(metrics["window"]["rows"])
    return (
        "请用 TaskWeaver 的 Python 代码解释器生成并执行 Pandas 分析代码。"
        "只读取本地 CSV，不使用网络和外部文件。数据路径："
        + csv_path
        + "；日期列为 date，收盘列为 close，成交量为 volume。"
        f"对最近 {lookback} 条记录计算 5/10/20 日移动平均（MA20 需要该窗口内足够观测），"
        "打印最后一条 MA5、MA20、日收益与窗口最高/最低收盘，用于独立复核后端指标。"
        f" 后端复核参考：MA5={metrics['moving_averages']['ma5']}, "
        f"MA20={metrics['moving_averages']['ma20']}。"
    )


def build_live_code_review_prompt(
    csv_path: str,
    metrics: dict[str, Any],
    *,
    columns: list[str] | None = None,
    repair_note: str | None = None,
) -> str:
    """Trigger a real TaskWeaver CodeInterpreter round in live mode.

    This is deliberately a separate request from the JSON interpretation.  An
    online Planner tends to answer a pure explanation request directly; here
    the only acceptable first action is delegation to CodeInterpreter.
    """

    lookback = int(metrics["window"]["rows"])
    actual_columns = json.dumps([str(column) for column in (columns or [])], ensure_ascii=False)
    price = metrics["price"]
    averages = metrics["moving_averages"]
    prompt = (
        "你是金融时序分析 Agent 的代码复核规划器。本轮唯一任务，是让 TaskWeaver 的 "
        "CodeInterpreter 在线生成并实际执行 Pandas 复核代码；不能只用文字回答，也不能假装已经执行。\n"
        "Planner 硬性要求：第一步必须 send_to=CodeInterpreter，把下面的数据路径和计算要求交给它；"
        "只有收到真实的 execution_status=SUCCESS 和打印结果后，才可 send_to=User。"
        "若未看到 SUCCESS 或实际输出，不得声称复核完成。\n"
        f"本地 CSV 路径：{csv_path}。CSV 的真实表头列名是 {actual_columns}；"
        "请只用实际存在的列，不要假设有 open、high、low 或 ticker 列。\n"
        "请让 CodeInterpreter 完成：\n"
        f"1. 仅读取上述本地 CSV，不联网、不修改源文件；用 pandas 读入并解析日期、转换收盘价为数值，"
        "按日期升序排序并按日期去重保留最后一条，然后取最后 "
        f"{lookback} 条作为复核窗口。\n"
        "2. 在复核窗口内计算并分别打印：最后一条 MA5 和 MA20（滚动均值）、最后一条日收益率"
        "（close.pct_change(fill_method=None) * 100，单位 %）、窗口最高收盘价、窗口最低收盘价、"
        "窗口记录数、最后日期、最后收盘价。\n"
        "3. 必须真实 print 这些带名称的结果，让执行输出可被审计；不要把下面参考值硬编码进代码或结果。\n"
        "后端参考值（仅供实际计算后核对）："
        f"MA5={averages['ma5']}，MA20={averages['ma20']}，"
        f"窗口最高收盘={price['period_high']}，窗口最低收盘={price['period_low']}，"
        f"最后收盘={price['last_close']}。\n"
        "收到真实执行结果后，才用简洁中文回报实际执行状态、窗口计算值及它们与后端参考是否一致；"
        "不要给出投资建议。"
    )
    if repair_note:
        prompt += (
            "\n\n【上一轮未通过】"
            + repair_note
            + "。本轮必须纠正：第一步仍须 send_to=CodeInterpreter，确认实际执行成功并打印出数值后才可 send_to=User；"
            "不得用文字替代代码执行。"
        )
    return prompt


def build_offline_planner_action(code_prompt: str) -> str:
    """A valid TaskWeaver planner message that hands coding to the interpreter."""

    response = {
        "response": {
            "init_plan": "读取请求并复核本地行情",
            "plan": "1. 让 CodeInterpreter 执行 Pandas 聚合；2. 汇总通过校验的模型解读。",
            "current_plan_step": "1. 请 CodeInterpreter 执行本地行情复核",
            "send_to": "CodeInterpreter",
            "message": code_prompt,
        }
    }
    return json.dumps(response, ensure_ascii=False)


def build_offline_code(csv_path: str, lookback: int) -> str:
    """Deterministic mock code; in live mode the configured model writes this."""

    path_literal = repr(csv_path)
    return "\n".join(
        [
            "import pandas as pd",
            "import numpy as np",
            "",
            f"df = pd.read_csv({path_literal}, parse_dates=['date'])",
            "df = df.sort_values('date').drop_duplicates('date', keep='last').reset_index(drop=True)",
            "df['close'] = pd.to_numeric(df['close'], errors='raise')",
            "df['volume'] = pd.to_numeric(df['volume'], errors='coerce')",
            "df['ma5'] = df['close'].rolling(5).mean()",
            "df['ma20'] = df['close'].rolling(20).mean()",
            "df['daily_return_pct'] = df['close'].pct_change(fill_method=None) * 100.0",
            f"window = df.tail({int(lookback)})",
            "last = window.iloc[-1]",
            "review = {",
            "    'rows': int(len(window)),",
            "    'last_date': str(last['date'].date()),",
            "    'last_close': float(last['close']),",
            "    'ma5': float(last['ma5']),",
            "    'ma20': float(last['ma20']),",
            "    'last_daily_return_pct': float(last['daily_return_pct']),",
            "    'window_high': float(window['close'].max()),",
            "    'window_low': float(window['close'].min()),",
            "}",
            "print('Pandas独立复核:', review)",
        ]
    )


def build_offline_code_response(code: str) -> str:
    return json.dumps(
        {
            "response": {
                "reply_type": "python",
                "reply_content": code,
                "message": "",
            }
        },
        ensure_ascii=False,
    )


def build_offline_planner_final(interpretation: dict[str, Any], feedback: list[str]) -> str:
    message = json.dumps(interpretation, ensure_ascii=False)
    response = {
        "response": {
            "init_plan": "消费已校验的证据",
            "plan": "1. 让 CodeInterpreter 执行 Pandas 聚合；2. 汇总通过校验的模型解读。",
            "current_plan_step": "2. 返回只引用证据的结构化复盘",
            "send_to": "User",
            "message": message,
        }
    }
    return json.dumps(response, ensure_ascii=True)


def offline_responses(
    prompt: str,
    feedback: list[str],
    *,
    csv_path: str,
    metrics: dict[str, Any],
    anomalies: dict[str, Any],
) -> list[str]:
    """Three OpenAI replies consumed by the real TaskWeaver session.

    One planner turn sends the coding task to CodeInterpreter; one code turn
    supplies the deterministic Pandas script; the final planner turn returns
    the structured interpretation.  A real configured model gets the same
    evidence prompt and writes its own replies.
    """

    try:
        envelope = json.loads(prompt.split("\n", 1)[1])
        findings = envelope["evidence"]
        focus = [f["id"] for f in findings if f["label"] in envelope.get("focus_labels", [])]
        focus = focus or [f["id"] for f in findings]
    except (IndexError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError("不是有效的解读证据信封") from exc

    interpretation = build_local_interpretation(findings, focus)
    if feedback:
        interpretation["methodology_note"] = (
            "离线模板；已依据后端结果校验反馈重建解读，不添加证据外数字。"
        )

    lookback = int(metrics["window"]["rows"])
    code_prompt = build_code_generation_prompt(csv_path, metrics, anomalies)
    return [
        build_offline_planner_action(code_prompt),
        build_offline_code_response(build_offline_code(csv_path, lookback)),
        build_offline_planner_final(interpretation, feedback),
    ]
