# Day 08 Lab Report

## 1. Team / student

- Name: Tran Duc Luong
- Repo/commit: local lab submission
- Date: 2026-06-29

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
| Total scenarios | 7 |
| Success rate | 100.00% |
| Average nodes visited | 6.43 |
| Total retries | 4 |
| Total interrupts/approvals | 2 |
| Resume success | False |

## 5. Scenario results

| Scenario | Expected route | Actual route | Success | Retries | Interrupts |
|---|---|---|---:|---:|---:|
| S01_simple | simple | simple | yes | 0 | 0 |
| S02_tool | tool | tool | yes | 0 | 0 |
| S03_missing | missing_info | missing_info | yes | 0 | 0 |
| S04_risky | risky | risky | yes | 0 | 1 |
| S05_error | error | error | yes | 3 | 0 |
| S06_delete | risky | risky | yes | 0 | 1 |
| S07_dead_letter | error | error | yes | 1 | 0 |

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
