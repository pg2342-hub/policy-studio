import json

from studio.edits import classify
from studio.gate import decide


def row(task, ok, trial=0, label="x", split="dev"):
    ri = {"reward": 1.0 if ok else 0.0, "db_check": {"db_match": ok}}
    sim = {"messages": [{"role": "assistant", "generation_time_seconds": 1.0}], "reward_info": ri}
    return {"task_id": task, "reward": ri["reward"], "trial": trial, "label": label, "split": split,
            "domain": "retail", "sim": json.dumps(sim), "cost": 0.1}


def test_classify():
    base = [row("1", False), row("2", True), row("3", False), row("4", True)]
    cand = [row("1", True), row("2", False), row("3", False), row("4", True)]
    assert classify(base, cand) == {"fixed": ["1"], "newly_broken": ["2"], "still_failing": ["3"], "still_passing": ["4"]}


def test_flaky_base_fixed_only_if_all_trials_pass():
    base = [row("1", True, 0), row("1", False, 1), row("1", True, 2)]
    assert classify(base, [row("1", True, t) for t in range(3)])["fixed"] == ["1"]
    assert classify(base, [row("1", True, 0), row("1", False, 1), row("1", True, 2)])["still_failing"] == ["1"]


def test_gate_ships_fix_without_regression():
    base = [row("1", False), row("2", True)]
    cand = [row("1", True), row("2", True)]
    res = decide(base, cand)
    assert res["decision"] == "ship" and [f["id"] for f in res["fixed"]] == ["1"]


def test_gate_blocks_new_failure():
    base = [row("1", False), row("2", True)]
    cand = [row("1", True), row("2", False)]
    assert decide(base, cand)["decision"] == "block"


def test_gate_holds_without_a_fix():
    base = [row("1", True), row("2", True)]
    assert decide(base, [row("1", True), row("2", True)])["decision"] == "hold"


def test_gate_aligns_trial_counts():
    # base has 3 trials (one failed), candidate ran once and passed: compare 1 vs 1, not 2/3 vs 1/1
    base = [row("1", True, 0), row("1", False, 1), row("1", True, 2), row("2", False)]
    cand = [row("1", True, 0), row("2", True)]
    res = decide(base, cand)
    assert [f["id"] for f in res["fixed"]] == ["2"]
