"""Markdown report writer — weekly summary log with P&L tracking."""

from pathlib import Path
from datetime import datetime


def write_markdown_report(report: dict, pnl_record: dict | None = None, perf_summary: dict | None = None) -> str:
    """Write a markdown summary for the current week."""
    root = Path(__file__).resolve().parents[2]
    output_dir = root / "data-sources" / "weekly_summary"
    output_dir.mkdir(parents=True, exist_ok=True)

    btc = report.get("btc", {})
    xau = report.get("xauusd", {})
    week = report.get("week", "unknown")
    year = datetime.now().strftime("%Y")
    filename = output_dir / f"weekly_log_{year}.md"

    # Read existing content or create new
    if filename.exists():
        existing = filename.read_text(encoding="utf-8")
    else:
        existing = f"# {year} 年度周度汇总报告\n\n"

    lines = [f"\n## {week} ({report.get('analysis_date', '')})\n"]

    # Signal table
    lines.append("| 项目 | 内容 |")
    lines.append("|------|------|")
    lines.append(f"| BTC信号 | `{btc.get('signal')}` ({btc.get('confidence')}%) |")
    lines.append(f"| XAU信号 | `{xau.get('signal')}` ({xau.get('confidence')}%) |")
    lines.append(f"| BTC仓位 | {btc.get('position_pct')}% |")
    lines.append(f"| XAU仓位 | {xau.get('position_pct')}% |")
    lines.append(f"| BTC止损 | {btc.get('stop_loss', 'N/A')} |")
    lines.append(f"| XAU止损 | {xau.get('stop_loss', 'N/A')} |")
    lines.append(f"| 状态 | {report.get('last_week', {}).get('status', '首次报告')} |")

    # P&L info
    if pnl_record and pnl_record.get("btc_pnl") is not None:
        lines.append(f"| 上周盈亏 | BTC: {pnl_record.get('btc_pnl', 0):.2f}, XAU: {pnl_record.get('xau_pnl', 0):.2f} |")
        lines.append(f"| 累积盈亏 | {pnl_record.get('total_pnl', 0):.2f} |")

    # Performance summary
    if perf_summary and perf_summary.get("available"):
        lines.append(f"| 胜率 | {perf_summary.get('win_rate', 0):.0%} ({perf_summary.get('correct_count', 0)}/{perf_summary.get('total_count', 0)}) |")

    # Key variables
    if report.get("key_variables"):
        lines.append(f"\n### 本周关键变量")
        for v in report["key_variables"]:
            lines.append(f"- **{v['name']}**: {v['value']}")

    # Market overview
    if report.get("market_overview"):
        lines.append(f"\n### 市场概况")
        lines.append(report["market_overview"])

    # Core views
    lines.append(f"\n### BTC核心观点")
    lines.append(_extract_core_view(btc.get("reasoning", "")))
    lines.append(f"\n### XAU核心观点")
    lines.append(_extract_core_view(xau.get("reasoning", "")))

    # Last week reflection
    if pnl_record and pnl_record.get("reflection"):
        lines.append(f"\n### 上周反思")
        lines.append(pnl_record["reflection"])

    if pnl_record and pnl_record.get("btc_attribution"):
        lines.append(f"\n### 归因分析")
        lines.append(f"- BTC: {pnl_record['btc_attribution']}")
        lines.append(f"- XAU: {pnl_record['xau_attribution']}")

    # Notes
    if report.get("notes"):
        lines.append(f"\n### 备注")
        lines.append(report["notes"])

    lines.append("---")

    # Append to file
    content = existing + "\n".join(lines)
    filename.write_text(content, encoding="utf-8")
    print(f"Markdown report saved: {filename}")
    return str(filename)


def _extract_core_view(reasoning: str) -> str:
    """Extract the first meaningful paragraph from reasoning chain."""
    if not reasoning:
        return "无"

    # Try to get the LLM reasoning (most concise), or fallback to first 2 lines
    lines = reasoning.strip().split("\n")

    # If there's an LLM section, use it
    for i, line in enumerate(lines):
        if line.startswith("【LLM裁判】"):
            return line.replace("【LLM裁判】", "")

    # Otherwise take the first structured section (TA summary)
    core_lines = []
    for line in lines[:8]:
        if not line.startswith("  - "):  # skip detailed sub-strategy lines
            core_lines.append(line)
        if len(core_lines) >= 3:
            break

    return "。".join(core_lines[:3]) if core_lines else "无核心观点"
