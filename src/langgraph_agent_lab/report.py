"""Report generation helper."""

from __future__ import annotations

from datetime import date
from pathlib import Path

from .metrics import MetricsReport


def render_report(metrics: MetricsReport) -> str:
    """Render a complete lab report from metrics data.

    1. Metrics summary table (total scenarios, success rate, retries, interrupts)
    2. Per-scenario results table
    3. Architecture explanation (your graph design, state schema, reducers)
    4. Failure analysis (at least two failure modes you considered)
    5. Improvement plan

    Use reports/lab_report_template.md as your guide.

    Return: formatted markdown string
    """
    rows = "\n".join(
        "| {scenario_id} | {expected_route} | {actual_route} | {success} | {retry_count} | {interrupt_count} |".format(
            scenario_id=item.scenario_id,
            expected_route=item.expected_route,
            actual_route=item.actual_route or "",
            success="yes" if item.success else "no",
            retry_count=item.retry_count,
            interrupt_count=item.interrupt_count,
        )
        for item in metrics.scenario_metrics
    )

    return f"""# Day 08 Lab Report

## 1. Team / student

- Name: Tran Duc Luong
- Repo/commit: local lab submission
- Date: {date.today().isoformat()}

## 2. Architecture

The workflow is a LangGraph `StateGraph` with explicit node boundaries:
`intake -> classify -> route`, then one of the simple answer, tool lookup,
missing-information clarification, risky-action approval, or retry/dead-letter paths.
Every terminal branch goes through `finalize -> END`, which gives a consistent audit trail.

Core edges:
- `simple -> answer -> finalize`
- `tool -> tool -> evaluate -> answer/fallback retry`
- `missing_info -> clarify -> finalize`
- `risky -> risky_action -> approval -> tool -> evaluate -> answer`
- `error -> retry -> tool/dead_letter`

## 3. State schema

| Field | Reducer | Why |
|---|---|---|
| messages | append | lightweight execution trace |
| tool_results | append | preserves each tool attempt |
| errors | append | keeps retry and dead-letter evidence |
| events | append | grading and debugging audit log |
| route | overwrite | current classification route |
| risk_level | overwrite | current risk decision |
| evaluation_result | overwrite | retry gate result |
| pending_question | overwrite | latest clarification request |
| proposed_action | overwrite | latest risky action awaiting approval |
| approval | overwrite | latest HITL decision |
| attempt | overwrite | bounded retry counter |
| final_answer | overwrite | final user-facing response |

## 4. Metrics summary

| Metric | Value |
|---|---:|
| Total scenarios | {metrics.total_scenarios} |
| Success rate | {metrics.success_rate:.2%} |
| Average nodes visited | {metrics.avg_nodes_visited:.2f} |
| Total retries | {metrics.total_retries} |
| Total interrupts/approvals | {metrics.total_interrupts} |
| Resume success | {metrics.resume_success} |

## 5. Scenario results

| Scenario | Expected route | Actual route | Success | Retries | Interrupts |
|---|---|---|---:|---:|---:|
{rows}

## 6. Failure analysis

1. Retry or tool failure: tool errors are evaluated by `evaluate`; failed results route to
   `retry`, where the attempt counter is incremented. `route_after_retry` enforces the
   max-attempt bound and sends exhausted cases to `dead_letter`.
2. Risky action without approval: refund, delete, cancel, and email actions route to
   `risky_action` first. The graph cannot reach `tool` until `approval` records a decision.

## 7. Persistence / recovery evidence

The graph accepts a LangGraph checkpointer at compile time. The default lab config uses
`MemorySaver` for fast local tests. `build_checkpointer("sqlite")` also supports a SQLite
checkpointer with WAL mode and stable per-scenario `thread_id` values.

## 8. Extension work

Implemented SQLite checkpointer support as a persistence extension. The node event log also
acts as a compact execution trace for graph replay/debugging.

## 9. Improvement plan

With one more day, I would add a real approval UI around `interrupt()`, expose state history
for time-travel debugging, and replace the heuristic evaluation fallback with an LLM judge
that scores tool-result quality.
"""


def write_report(metrics: MetricsReport, output_path: str | Path) -> None:
    """Write the rendered report to a file."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_report(metrics), encoding="utf-8")
