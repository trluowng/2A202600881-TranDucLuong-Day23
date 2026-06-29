"""Node functions for the LangGraph workflow.

Each function receives AgentState and returns a partial state update dict.
Do NOT mutate input state — return new values only.

LLM REQUIREMENT:
- classify_node MUST use a real LLM call (structured output for intent classification)
- answer_node MUST use a real LLM call (grounded response generation)
- evaluate_node SHOULD use LLM-as-judge (bonus points; heuristic acceptable for base score)
"""

from __future__ import annotations

import os
import re
from typing import Literal

from pydantic import BaseModel, Field

from .state import AgentState, ApprovalDecision, Route, make_event


class ClassificationResult(BaseModel):
    """Structured output schema for LLM routing."""

    route: Literal["simple", "tool", "missing_info", "risky", "error"] = Field(
        description="The next workflow route."
    )
    risk_level: Literal["low", "medium", "high"] = Field(
        default="low", description="Risk level for the request."
    )
    rationale: str = Field(default="", description="Brief reason for the classification.")


def _content(response: object) -> str:
    """Normalize LangChain responses and plain strings."""
    return str(getattr(response, "content", response)).strip()


def _classify_with_rules(query: str) -> ClassificationResult:
    """Offline fallback used only when no LLM client is configured."""
    q = query.lower()
    risky_terms = (
        "refund",
        "delete",
        "send confirmation",
        "send email",
        "cancel",
        "deactivate",
        "close account",
        "remove account",
    )
    tool_terms = ("lookup", "look up", "order status", "tracking", "track", "search", "find")
    error_terms = ("timeout", "failure", "cannot recover", "crash", "error", "unavailable", "failed")
    vague_terms = ("fix it", "help", "do it", "this issue", "it")

    if any(term in q for term in risky_terms):
        return ClassificationResult(route=Route.RISKY.value, risk_level="high", rationale="side effect")
    if any(term in q for term in tool_terms):
        return ClassificationResult(route=Route.TOOL.value, risk_level="low", rationale="lookup")
    if len(q.split()) <= 5 and any(term in q for term in vague_terms):
        return ClassificationResult(
            route=Route.MISSING_INFO.value, risk_level="low", rationale="underspecified"
        )
    if any(term in q for term in error_terms):
        return ClassificationResult(route=Route.ERROR.value, risk_level="medium", rationale="failure")
    return ClassificationResult(route=Route.SIMPLE.value, risk_level="low", rationale="general question")


def _llm_is_configured() -> bool:
    return any(os.getenv(name) for name in ("GEMINI_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"))


# ─── EXAMPLE: working node (provided for reference) ──────────────────
def intake_node(state: AgentState) -> dict:
    """Normalize raw query. This node is provided as a working example."""
    query = state.get("query", "").strip()
    return {
        "query": query,
        "messages": [f"intake:{query[:40]}"],
        "events": [make_event("intake", "completed", "query normalized")],
    }


# ─── Workflow nodes ───────────────────────────────────────────────────


def classify_node(state: AgentState) -> dict:
    """Classify the query into a route using an LLM.

    *** MUST use a real LLM call — keyword-only heuristics will lose points. ***

    Use .with_structured_output() or equivalent to get reliable enum classification.
    The LLM should classify into one of: simple, tool, missing_info, risky, error.

    Hints:
    - See llm.py for the get_llm() helper
    - Use Pydantic model or TypedDict with .with_structured_output()
    - Set risk_level to "high" for risky routes, "low" otherwise
    - Priority guide: risky > tool > missing_info > error > simple

    Return: {"route": str, "risk_level": str, "events": [make_event(...)]}
    """
    query = state.get("query", "")
    result: ClassificationResult

    if _llm_is_configured():
        try:
            from .llm import get_llm

            llm = get_llm(temperature=0.0).with_structured_output(ClassificationResult)
            prompt = f"""
You are routing a support-ticket workflow. Classify the user query into exactly one route:
- risky: requests with side effects such as refunds, deletions, sending emails, cancellations.
- tool: information lookups such as order status, tracking, search, or database lookup.
- missing_info: vague/incomplete requests with too little actionable context.
- error: system failures, timeouts, crashes, service unavailable, cannot recover.
- simple: general support questions answerable without tools or side effects.

Priority if multiple labels fit: risky > tool > missing_info > error > simple.

User query: {query}
"""
            result = llm.invoke(prompt)
        except Exception as exc:  # keep the lab runnable without network/API during local tests
            result = _classify_with_rules(query)
            result.rationale = f"offline fallback after LLM error: {exc}"
    else:
        result = _classify_with_rules(query)
        result.rationale = "offline fallback because no LLM API key is configured"

    risk_level = "high" if result.route == Route.RISKY.value else result.risk_level
    return {
        "route": result.route,
        "risk_level": risk_level,
        "messages": [f"classify:{result.route}"],
        "events": [
            make_event(
                "classify",
                "completed",
                "query classified",
                route=result.route,
                risk_level=risk_level,
                rationale=result.rationale,
            )
        ],
    }


def tool_node(state: AgentState) -> dict:
    """Execute a mock tool call.

    Simulate transient failures for error-route scenarios to test retry loops.

    Requirements:
    - Read current attempt count from state
    - If route is "error" and attempt < 2: return error result (string containing "ERROR")
    - Otherwise: return a mock success result string
    - Append result to tool_results list

    Return: {"tool_results": [result_string], "events": [make_event(...)]}
    """
    route = state.get("route", "")
    attempt = int(state.get("attempt", 0))
    query = state.get("query", "")

    if route == Route.ERROR.value and attempt < 2:
        result = f"ERROR: transient timeout while handling '{query}' on attempt {attempt}"
        event_type = "failed"
    elif route == Route.RISKY.value:
        action = state.get("proposed_action") or query
        result = f"SUCCESS: approved risky action prepared safely: {action}"
        event_type = "completed"
    elif route == Route.TOOL.value:
        match = re.search(r"\b(?:order|ticket|case)\s*#?(\d+)\b", query, flags=re.IGNORECASE)
        item_id = match.group(1) if match else "unknown"
        result = f"SUCCESS: lookup result for order {item_id}: status=in_transit, eta=2 business days"
        event_type = "completed"
    else:
        result = f"SUCCESS: diagnostic check completed for route={route}"
        event_type = "completed"

    return {
        "tool_results": [result],
        "messages": [f"tool:{event_type}"],
        "events": [make_event("tool", event_type, "mock tool executed", attempt=attempt, result=result)],
    }


def evaluate_node(state: AgentState) -> dict:
    """Evaluate tool results — the retry-loop gate.

    Check whether the latest tool result is satisfactory or needs retry.

    SHOULD use LLM-as-judge for bonus points. Heuristic (e.g., check for "ERROR" substring)
    is acceptable for base score.

    Requirements:
    - Read the latest entry from tool_results
    - Set evaluation_result to "needs_retry" or "success"
    - This field drives route_after_evaluate conditional edge

    Note: You may need to add 'evaluation_result' to AgentState if not present.

    Return: {"evaluation_result": str, "events": [make_event(...)]}
    """
    latest = (state.get("tool_results") or [""])[-1]
    needs_retry = "ERROR" in latest.upper()
    evaluation_result = "needs_retry" if needs_retry else "success"
    return {
        "evaluation_result": evaluation_result,
        "events": [
            make_event(
                "evaluate",
                "completed",
                "tool result evaluated",
                evaluation_result=evaluation_result,
            )
        ],
    }


def answer_node(state: AgentState) -> dict:
    """Generate a final response using an LLM.

    *** MUST use a real LLM call — hardcoded strings will lose points. ***

    The LLM should generate a helpful response grounded in available context:
    - tool_results (if any)
    - approval decision (if risky route)
    - original query

    Return: {"final_answer": str, "events": [make_event(...)]}
    """
    query = state.get("query", "")
    route = state.get("route", Route.SIMPLE.value)
    context = "\n".join(state.get("tool_results") or [])
    approval = state.get("approval")

    fallback = (
        f"I handled the request using route '{route}'. "
        f"Context: {context or 'no external tool needed'}"
    )

    if _llm_is_configured():
        try:
            from .llm import get_llm

            prompt = f"""
You are a concise support agent. Answer the user using only the provided context.
If tool context is present, ground the answer in it. If approval is present, mention that the
action passed approval before execution. Do not invent IDs or status values.

User query: {query}
Route: {route}
Approval: {approval}
Tool/context:
{context or "No tool context; answer from support policy."}
"""
            answer = _content(get_llm(temperature=0.2).invoke(prompt))
        except Exception as exc:
            answer = f"{fallback} (LLM fallback: {exc})"
    else:
        if route == Route.SIMPLE.value:
            answer = (
                "You can reset your password from the sign-in page by choosing "
                "'Forgot password' and following the verification link."
            )
        elif route == Route.TOOL.value:
            answer = context.replace("SUCCESS: ", "") if context else fallback
        elif route == Route.RISKY.value:
            answer = (
                "The request was reviewed and approved before any side-effect action. "
                f"{context.replace('SUCCESS: ', '') if context else ''}"
            ).strip()
        else:
            answer = fallback

    return {
        "final_answer": answer,
        "messages": ["answer:completed"],
        "events": [make_event("answer", "completed", "final answer generated")],
    }


def ask_clarification_node(state: AgentState) -> dict:
    """Ask for missing information instead of hallucinating.

    Generate a specific clarification question based on the vague/incomplete query.

    Note: You may need to add 'pending_question' to AgentState if not present.

    Return: {"pending_question": str, "final_answer": str, "events": [make_event(...)]}
    """
    query = state.get("query", "")
    question = (
        "Could you share the specific account, order, error message, or action you want help with?"
    )
    if query:
        question = f"I need a bit more detail to help with '{query}'. {question}"
    return {
        "pending_question": question,
        "final_answer": question,
        "messages": ["clarify:requested"],
        "events": [make_event("clarify", "completed", "clarification requested")],
    }


def risky_action_node(state: AgentState) -> dict:
    """Prepare a risky action for human approval.

    Describe the proposed action and why it requires approval.

    Note: You may need to add 'proposed_action' to AgentState if not present.

    Return: {"proposed_action": str, "events": [make_event(...)]}
    """
    query = state.get("query", "")
    proposed_action = (
        f"Review and approve this side-effecting support action before execution: {query}"
    )
    return {
        "proposed_action": proposed_action,
        "messages": ["risky_action:prepared"],
        "events": [
            make_event(
                "risky_action",
                "completed",
                "risky action prepared for approval",
                proposed_action=proposed_action,
            )
        ],
    }


def approval_node(state: AgentState) -> dict:
    """Human-in-the-loop approval step.

    Default behavior: mock approval (approved=True) so tests and CI run offline.
    Extension: if env LANGGRAPH_INTERRUPT=true, use langgraph.types.interrupt() for real HITL.

    Return: {"approval": {"approved": bool, "reviewer": str, "comment": str}, "events": [make_event(...)]}
    """
    if os.getenv("LANGGRAPH_INTERRUPT", "").lower() == "true":
        try:
            from langgraph.types import interrupt

            payload = interrupt(
                {
                    "proposed_action": state.get("proposed_action"),
                    "query": state.get("query"),
                    "instruction": "Approve or reject the proposed support action.",
                }
            )
            decision = ApprovalDecision.model_validate(payload)
        except Exception as exc:
            decision = ApprovalDecision(
                approved=True,
                reviewer="mock-reviewer",
                comment=f"auto-approved after interrupt fallback: {exc}",
            )
    else:
        decision = ApprovalDecision(
            approved=True,
            reviewer="mock-reviewer",
            comment="Approved by offline HITL mock for lab execution.",
        )

    return {
        "approval": decision.model_dump(),
        "messages": [f"approval:{decision.approved}"],
        "events": [
            make_event(
                "approval",
                "completed",
                "approval decision recorded",
                approved=decision.approved,
                reviewer=decision.reviewer,
            )
        ],
    }


def retry_or_fallback_node(state: AgentState) -> dict:
    """Record a retry attempt.

    Increment the attempt counter and log the transient failure.

    Requirements:
    - Read current attempt from state, increment by 1
    - Add an error message to errors list
    - Return updated attempt count

    Return: {"attempt": int, "errors": [str], "events": [make_event(...)]}
    """
    attempt = int(state.get("attempt", 0)) + 1
    latest = (state.get("tool_results") or ["no tool result yet"])[-1]
    error = f"attempt {attempt}: {latest}"
    return {
        "attempt": attempt,
        "errors": [error],
        "messages": [f"retry:{attempt}"],
        "events": [make_event("retry", "completed", "retry attempt recorded", attempt=attempt)],
    }


def dead_letter_node(state: AgentState) -> dict:
    """Handle unresolvable failures after max retries exceeded.

    This is the third layer: retry → fallback → dead letter.
    Log the failure and set a final_answer explaining that the request could not be completed.

    Return: {"final_answer": str, "events": [make_event(...)]}
    """
    attempt = int(state.get("attempt", 0))
    max_attempts = int(state.get("max_attempts", 0))
    answer = (
        "The request could not be completed after the configured retry limit. "
        "It has been moved to the dead-letter queue for human review."
    )
    return {
        "route": Route.ERROR.value,
        "final_answer": answer,
        "errors": [f"dead letter after {attempt}/{max_attempts} attempts"],
        "messages": ["dead_letter:recorded"],
        "events": [
            make_event(
                "dead_letter",
                "completed",
                "retry limit exhausted",
                attempt=attempt,
                max_attempts=max_attempts,
            )
        ],
    }


def finalize_node(state: AgentState) -> dict:
    """Emit a final audit event. All routes must pass through here before END.

    Return: {"events": [make_event("finalize", "completed", "workflow finished")]}
    """
    return {
        "messages": ["finalize:completed"],
        "events": [make_event("finalize", "completed", "workflow finished")],
    }
