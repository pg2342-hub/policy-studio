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
import sys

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
    from tau2.cli import main as tau2_main

    sys.argv = ["tau2", "run", *argv, *extra]
    tau2_main()


if __name__ == "__main__":
    main()
