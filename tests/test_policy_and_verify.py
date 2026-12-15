from pathlib import Path

import pytest

from studio.attribute import Proposal, verify
from studio.policy import diff, split_policy

DOMAINS = Path(__file__).resolve().parent.parent / "vendor/tau2-bench/data/tau2/domains"

SAMPLE = """# Store policy

You must confirm the order id first. Then ask for the reason.

## Returns
- Items can be returned within 30 days, e.g. unopened ones.
- Refunds go to the original payment method.

Exchanges are allowed once per order."""


@pytest.mark.parametrize("domain", ["airline", "retail"])
def test_every_line_is_an_exact_span(domain):
    text = (DOMAINS / domain / "policy.md").read_text()
    lines = split_policy(text)
    assert len(lines) > 50
    assert [l.id for l in lines] == [f"L{i}" for i in range(1, len(lines) + 1)]
    for l in lines:
        assert text[l.start:l.end] == l.text
        assert not l.text.startswith("#")


def test_sentences_bullets_sections():
    lines = split_policy(SAMPLE)
    assert [l.text for l in lines] == [
        "You must confirm the order id first.",
        "Then ask for the reason.",
        "- Items can be returned within 30 days, e.g. unopened ones.",
        "- Refunds go to the original payment method.",
        "Exchanges are allowed once per order.",
    ]
    assert lines[0].section == "Store policy"
    assert lines[2].section == "Returns"


def test_diff_finds_changed_line_and_section():
    old = split_policy(SAMPLE)
    new = split_policy(SAMPLE.replace("within 30 days", "within 14 days"))
    d = diff(old, new)
    assert d.changed_old_ids == {"L3"}
    assert [l.text for l in d.added] == ["- Items can be returned within 14 days, e.g. unopened ones."]
    assert d.touched_sections == {"Returns"}
    assert d.old_to_new["L4"] == "L4"


def test_diff_insert_marks_neighbour_section():
    old = split_policy(SAMPLE)
    new = split_policy(SAMPLE.replace("original payment method.", "original payment method.\n- Gift cards are final."))
    d = diff(old, new)
    assert not d.removed and [l.text for l in d.added] == ["- Gift cards are final."]
    assert "Returns" in d.touched_sections


MSGS = [{"role": "assistant", "content": "Hi"}, {"role": "user", "content": "Cancel it"},
        {"role": "assistant", "content": "Done"}]


def test_verified_attribution_passes_through():
    lines = split_policy(SAMPLE)
    a = verify(Proposal(verdict="policy_violation", turn=2, line_id="L1", quote="confirm the order id", explanation="x"), lines, MSGS)
    assert a.verdict == "policy_violation" and a.line_id == "L1" and all(a.checks.values())


@pytest.mark.parametrize("kw,reason", [
    (dict(line_id="L99", quote="confirm"), "does not exist"),
    (dict(line_id="L1", quote="confirm the order ID"), "verbatim"),  # case differs
    (dict(line_id="L1", quote="confirm", turn=1), "not a valid agent"),  # customer turn for agent verdict
    (dict(line_id="L1", quote="confirm", turn=7), "not a valid"),
    (dict(line_id=None, quote=None), "does not exist"),  # violation must cite a line
])
def test_unverifiable_becomes_unattributed(kw, reason):
    args = dict(verdict="policy_violation", turn=2, explanation="x") | kw
    a = verify(Proposal(**args), split_policy(SAMPLE), MSGS)
    assert a.verdict == "unattributed" and a.line_id is None and a.quote is None
    assert reason in a.explanation


def test_simulator_verdict_needs_no_line():
    a = verify(Proposal(verdict="simulator_off_script", turn=1, line_id=None, quote=None, explanation="x"), split_policy(SAMPLE), MSGS)
    assert a.verdict == "simulator_off_script"
