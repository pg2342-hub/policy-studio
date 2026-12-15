"""Find where a failed conversation went wrong and which policy line was involved.

Claude (claude-opus-5-5) proposes a verdict, a turn and a policy line with a quote. Code then checks the
proposal before anything is shown:
  - the line id exists in the policy version the conversation ran with
  - the turn index exists in the transcript (and is an agent turn, for agent verdicts)
  - the quote appears verbatim in that line's text
Anything that fails a check is shown as "unattributed", with the reason. Nothing is guessed.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Literal, Optional

import anthropic
from pydantic import BaseModel, Field

from studio import ledger
from studio.policy import Line, numbered

MODEL = "claude-opus-5-5"
WRITE_TOOLS = {
    "airline": {"book_reservation", "cancel_reservation", "send_certificate", "update_reservation_baggages",
                "update_reservation_flights", "update_reservation_passengers"},
    "retail": {"cancel_pending_order", "exchange_delivered_order_items", "modify_pending_order_address",
               "modify_pending_order_items", "modify_pending_order_payment", "modify_user_address",
               "return_delivered_order_items"},
}

Verdict = Literal["policy_violation", "policy_gap", "agent_error", "simulator_off_script", "task_ambiguous"]
AGENT_VERDICTS = {"policy_violation", "policy_gap", "agent_error"}

SYSTEM = """You review failed customer-support conversations for a support team lead who owns the agent's policy.

You get: the policy, split into numbered lines; the transcript, with every message numbered; what the simulated customer was told to want; and what the automatic grader found wrong.

Decide which one of these explains the failure:
- policy_violation: the agent did something a policy line forbids, or skipped something a line requires.
- policy_gap: the agent followed the policy as written, but the policy is silent or unclear about this situation, and that is why it went wrong. Point at the line closest to the gap.
- agent_error: a mistake not about policy at all (wrong argument, typo in an id, arithmetic, wrong item).
- simulator_off_script: the simulated customer did not follow its instructions (made up a preference, changed its mind without reason, gave information it was not given), and the agent responded reasonably.
- task_ambiguous: the agent and customer both behaved reasonably, and the expected outcome depends on a reading the conversation does not settle.

Then give:
- turn: the index of the first message where things went wrong. For agent verdicts, an agent (assistant) message.
- line_id and quote: the policy line involved and an exact quote from it, copied character for character (a short span is fine). Use null for both if no line is involved (agent_error, simulator_off_script and task_ambiguous often have none). Never invent a line.
- explanation: two or three plain sentences for the team lead. Say what happened at that turn and why it matters. No jargon, no grader internals.

Be strict about simulator_off_script: use it only when the customer's message contradicts or goes beyond its instructions."""


class Proposal(BaseModel):
    verdict: Verdict
    turn: Optional[int] = Field(description="message index where it first went wrong")
    line_id: Optional[str] = Field(description="e.g. L42, or null")
    quote: Optional[str] = Field(description="exact text copied from that line, or null")
    explanation: str


@dataclass
class Attribution:
    verdict: str  # one of Verdict, or "unattributed"
    turn: Optional[int]
    line_id: Optional[str]
    quote: Optional[str]
    explanation: str
    checks: dict = field(default_factory=dict)  # name -> passed?
    proposal: dict = field(default_factory=dict)  # what the model said, kept for audit
    cost: float = 0.0
    model: str = MODEL

    def to_dict(self) -> dict:
        return asdict(self)


def render_transcript(messages: list[dict]) -> str:
    out = []
    for i, m in enumerate(messages):
        role = {"assistant": "AGENT", "user": "CUSTOMER", "tool": "TOOL RESULT"}.get(m["role"], m["role"].upper())
        parts = []
        if m.get("content"):
            parts.append(m["content"])
        for tc in m.get("tool_calls") or []:
            parts.append(f"<calls {tc['name']}({json.dumps(tc.get('arguments'), sort_keys=True)})>")
        out.append(f"[{i}] {role}: " + "\n".join(parts))
    return "\n\n".join(out)


def grader_findings(sim: dict, domain: str) -> str:
    ri = sim.get("reward_info") or {}
    lines = []
    if not (ri.get("db_check") or {}).get("db_match", True):
        writes = WRITE_TOOLS[domain]
        expected = [c["action"] for c in ri.get("action_checks") or [] if c["action"]["name"] in writes]
        made = [tc for m in sim["messages"] if m["role"] == "assistant" for tc in (m.get("tool_calls") or [])
                if tc["name"] in writes]
        lines.append("The final database state does not match the expected state.")
        lines.append("Expected changes: " + json.dumps([{"name": a["name"], "arguments": a.get("arguments")} for a in expected]))
        lines.append("Changes the agent made: " + json.dumps([{"name": t["name"], "arguments": t.get("arguments")} for t in made]))
    for c in ri.get("communicate_checks") or []:
        if not c.get("met", True):
            lines.append(f"Required information not communicated: {c.get('info')!r}")
    for c in ri.get("nl_assertions") or []:
        if not c.get("met", True):
            lines.append(f"Expected outcome not met: {c.get('nl_assertion')!r} (grader's note: {c.get('justification')})")
    return "\n".join(lines) or "The grader marked this conversation as failed."


def verify(p: Proposal, lines: list[Line], messages: list[dict]) -> Attribution:
    by_id = {l.id: l for l in lines}
    checks: dict[str, bool] = {}
    problems = []

    turn_ok = p.turn is not None and 0 <= p.turn < len(messages)
    if turn_ok and p.verdict in AGENT_VERDICTS:
        turn_ok = messages[p.turn]["role"] == "assistant"
    checks["turn_exists"] = turn_ok
    if not turn_ok:
        problems.append(f"turn {p.turn} is not a valid {'agent ' if p.verdict in AGENT_VERDICTS else ''}message")

    needs_line = p.verdict in ("policy_violation", "policy_gap")
    if p.line_id is not None or needs_line:
        line = by_id.get(p.line_id or "")
        checks["line_exists"] = line is not None
        checks["quote_matches"] = bool(line and p.quote and p.quote.strip() and p.quote in line.text)
        if line is None:
            problems.append(f"line {p.line_id} does not exist in this policy version")
        elif not checks["quote_matches"]:
            problems.append(f"quote does not appear verbatim in {p.line_id}")

    ok = all(checks.values())
    return Attribution(
        verdict=p.verdict if ok else "unattributed",
        turn=p.turn if checks.get("turn_exists") else None,
        line_id=p.line_id if ok else None,
        quote=p.quote if ok else None,
        explanation=p.explanation if ok else "Could not verify the proposed explanation: " + "; ".join(problems) + ".",
        checks=checks,
        proposal=p.model_dump(),
    )


def attribute(sim: dict, task: dict, domain: str, lines: list[Line], client: anthropic.Anthropic | None = None) -> Attribution:
    client = client or anthropic.Anthropic()
    scenario = (task.get("user_scenario") or {}).get("instructions") or {}
    user = (
        f"WHAT THE SIMULATED CUSTOMER WAS TOLD\n{json.dumps(scenario, indent=1)}\n\n"
        f"WHAT THE GRADER FOUND\n{grader_findings(sim, domain)}\n\n"
        f"TRANSCRIPT\n{render_transcript(sim['messages'])}"
    )
    resp = client.messages.parse(
        model=MODEL,
        max_tokens=16000,
        output_config={"effort": "high"},
        system=[
            {"type": "text", "text": SYSTEM},
            {"type": "text", "text": "POLICY\n" + numbered(lines), "cache_control": {"type": "ephemeral"}},
        ],
        messages=[{"role": "user", "content": user}],
        output_format=Proposal,
    )
    u = resp.usage
    cost = ((u.input_tokens or 0) * 4 + (u.output_tokens or 0) * 20
            + (u.cache_read_input_tokens or 0) * 0.4 + (u.cache_creation_input_tokens or 0) * 5) / 1e6
    ledger.record(MODEL, cost, kind="attribution", task_id=str(sim.get("task_id")))
    if resp.stop_reason == "refusal" or resp.parsed_output is None:
        return Attribution("unattributed", None, None, None, f"No proposal (stop reason: {resp.stop_reason}).", cost=cost)
    att = verify(resp.parsed_output, lines, sim["messages"])
    att.cost = round(cost, 5)
    return att
