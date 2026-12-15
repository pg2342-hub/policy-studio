"""Run tau2-bench with an all-Claude setup.

Agent:          claude-opus-5-5 (effort high), prompt caching on tools + policy (system) + running history
User simulator: claude-sonnet-5-5 (effort low), same caching
Judges:         claude-opus-5-5 for both the communicate judge and the NL-assertion judge

tau2 has no CLI flag for the NL-assertion judge model, so this wrapper sets it before the CLI runs.
It also routes that judge's reply through tau2's own extract_json_from_llm_response (the communicate
judge already does this), so a reply wrapped in a ```json fence parses instead of crashing.
Parsing only: the judge prompt and scoring are unchanged.

Usage: uv run --project vendor/tau2-bench python scripts/run_tau2.py --domain retail --task-ids 1 2 --save-to x
Any tau2 `run` flag passes through. Model flags below are set unless you pass your own.
"""
import json
import os
import sys
import threading
import time
from pathlib import Path

_LOCK = threading.Lock()

AGENT_LLM = "anthropic/claude-opus-5-5"
USER_LLM = "anthropic/claude-sonnet-5-5"
JUDGE_LLM = "anthropic/claude-opus-5-5"

CACHE = [{"location": "message", "role": "system"}, {"location": "message", "index": -1}]
AGENT_ARGS = {"output_config": {"effort": "high"}, "cache_control_injection_points": CACHE}
USER_ARGS = {"output_config": {"effort": "low"}, "cache_control_injection_points": CACHE}
JUDGE_ARGS: dict = {}


def patch_nl_judge() -> None:
    import tau2.evaluator.evaluator_nl_assertions as nl
    from tau2.utils.llm_utils import extract_json_from_llm_response

    nl.DEFAULT_LLM_NL_ASSERTIONS = JUDGE_LLM
    nl.DEFAULT_LLM_NL_ASSERTIONS_ARGS = JUDGE_ARGS

    original_generate = nl.generate

    def generate(*args, **kwargs):
        msg = original_generate(*args, **kwargs)
        if msg.content:
            msg.content = extract_json_from_llm_response(msg.content)
        return msg

    nl.generate = generate


PRICES = {  # $/MTok: input, output, cache read, 5-minute cache write
    "claude-opus-5-5": (4.0, 20.0, 0.40, 5.0),
    "claude-sonnet-5-5": (2.0, 10.0, 0.20, 2.5),
}
LEDGER = Path(__file__).resolve().parent.parent / "runs" / "spend.jsonl"


def ledger_callback(kwargs, response, start_time, end_time) -> None:
    """Append every model call (agent, user simulator, judges) to runs/spend.jsonl."""
    try:
        model = str(kwargs.get("model", "")).split("/")[-1]
        u = response.usage
        read = getattr(u, "cache_read_input_tokens", 0) or 0
        write = getattr(u, "cache_creation_input_tokens", 0) or 0
        plain = (u.prompt_tokens or 0) - read - write
        p = PRICES.get(model)
        cost = (plain * p[0] + (u.completion_tokens or 0) * p[1] + read * p[2] + write * p[3]) / 1e6 if p else None
        row = {"ts": time.time(), "run": os.environ.get("RUN_LABEL", ""), "model": model,
               "input": plain, "output": u.completion_tokens, "cache_read": read, "cache_write": write,
               "cost": cost, "latency": (end_time - start_time).total_seconds()}
        with _LOCK, open(LEDGER, "a") as f:
            f.write(json.dumps(row) + "\n")
        cap = os.environ.get("SPEND_CAP")
        if cap:
            total = sum((json.loads(l).get("cost") or 0) for l in LEDGER.read_text().splitlines() if l.strip())
            if total > float(cap):
                print(f"SPEND CAP ${cap} reached (ledger ${total:.2f}); stopping. Resume with --auto-resume.", file=sys.stderr)
                os._exit(3)
    except Exception as e:  # never break a run over bookkeeping
        print(f"ledger error: {e}", file=sys.stderr)


def patch_policy() -> None:
    """POLICY_FILE=path runs the agent with that policy text instead of the domain's policy.md.

    tau2 records the policy each simulation ran with, so the studio checks it after every run.
    """
    path = os.environ.get("POLICY_FILE")
    if not path:
        return
    import tau2.domains.airline.environment as airline_env
    import tau2.domains.retail.environment as retail_env

    airline_env.AIRLINE_POLICY_PATH = Path(path)
    retail_env.RETAIL_POLICY_PATH = Path(path)


def main() -> None:
    argv = sys.argv[1:]
    defaults = {
        "--agent-llm": AGENT_LLM,
        "--agent-llm-args": json.dumps(AGENT_ARGS),
        "--user-llm": USER_LLM,
        "--user-llm-args": json.dumps(USER_ARGS),
        "--communicate-judge": json.dumps({"model": JUDGE_LLM, "model_args": JUDGE_ARGS}),
    }
    extra = []
    for flag, value in defaults.items():
        if flag not in argv:
            extra += [flag, value]
    if "--benchmark" not in argv:
        extra += ["--benchmark", "none"]

    patch_nl_judge()
    patch_policy()
    from tau2.cli import main as tau2_main
    import litellm

    # tau2's llm_utils resets litellm.success_callback on import, so register after it loads.
    litellm.success_callback = [*litellm.success_callback, ledger_callback]

    sys.argv = ["tau2", "run", *argv, *extra]
    tau2_main()


if __name__ == "__main__":
    main()
