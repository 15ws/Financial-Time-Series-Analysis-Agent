"""CLI for the TaskWeaver + LangGraph financial time-series analyst."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.agent.runner import run_analysis
from src.config import PROJECT_ROOT, Settings


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="金融时序复盘 Agent：TaskWeaver 解读 + LangGraph 编排")
    parser.add_argument(
        "--query",
        default="复盘最近120个交易日，重点看均线趋势、RSI、风险、ADF、异常和成交量。",
        help="自然语言分析问题（可指定近 N 个交易日、异常比例和关注维度）",
    )
    parser.add_argument("--csv", default=str(PROJECT_ROOT / "data" / "raw" / "stock_daily.csv"), help="行情 CSV")
    parser.add_argument("--output-dir", default=str(PROJECT_ROOT / "outputs"), help="报告输出根目录")
    parser.add_argument("--offline", action="store_true", help="内置本地模拟模型，演示完整 TaskWeaver 流程（不调用外网）")
    parser.add_argument(
        "--verify-code",
        action="store_true",
        help="在线模式先用独立请求触发真实 TaskWeaver CodeInterpreter 代码复核；仅捕获 SUCCESS、代码与输出后继续",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if not args.offline:
        settings = Settings.from_env()
        if not settings.is_configured:
            print(
                "未配置模型：请复制 .env.example 为 .env 并填写 LLM_API_KEY / LLM_API_BASE / LLM_MODEL，"
                "或先用 python main.py --offline 运行本地演示。",
                file=sys.stderr,
            )
            return 2
    try:
        result = run_analysis(
            args.query,
            args.csv,
            args.output_dir,
            offline=args.offline,
            verify_code=args.verify_code,
        )
    except Exception as exc:
        print(f"分析失败：{type(exc).__name__}: {exc}", file=sys.stderr)
        print(f"错误与诊断已保存到 {args.output_dir} 下最新运行目录。", file=sys.stderr)
        return 1
    if result.get("status") != "passed":
        print("分析未通过：" + result.get("error", "未知校验错误"), file=sys.stderr)
        failure_name = (
            "code_review_failure.json"
            if result.get("status") == "code_review_failed"
            else "validation_failure.json"
        )
        print(f"诊断文件：{result.get('failure_path') or Path(result['output_dir']) / failure_name}", file=sys.stderr)
        return 1
    print("分析完成")
    print("报告：" + result["report_path"])
    print("结构化 JSON：" + result["report_json_path"])
    print("解读模式：" + result["interpretation_mode"])
    print(
        "重试审计："
        f"异常重试={result.get('retry_count', 0)}，"
        f"解读尝试={result.get('interpret_attempts', 0)}，"
        f"grounding 重试={result.get('grounding_retries', 0)}"
    )
    trace = result.get("tw_trace", {})
    print("CodeInterpreter 执行结论：" + str(trace.get("execution_outcome") or "NOT_EXECUTED"))
    print(
        "TaskWeaver 沙盒："
        + (
            f"原始执行状态={trace.get('execution_statuses', [])}，捕获代码块={len(trace.get('code_blocks', []))}"
            if trace.get("code_blocks")
            else "未捕获到执行代码"
        )
    )
    review = result.get("code_review") or {}
    if review:
        print(
            "在线代码复核："
            + ("通过" if review.get("passed") else "未通过")
            + f"，尝试={review.get('attempt_count', 0)} 次"
        )
    if result.get("generated_code_path"):
        print("CodeInterpreter 生成代码：" + result["generated_code_path"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
