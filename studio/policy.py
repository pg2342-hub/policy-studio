"""Split a plain-English policy into numbered lines, and diff two versions.

The agent always receives the policy text exactly as written. Numbering exists only so the studio can
point at a rule: every line keeps its exact character span in the original, so any quote can be
checked against the source with a plain substring test.

Rules:
- Markdown headings are not lines; they become the `section` of the lines under them.
- Each bullet / list item is one line.
- A paragraph is split into sentences; each sentence is one line.
"""
from __future__ import annotations

import difflib
import re
from dataclasses import asdict, dataclass

HEADING = re.compile(r"^\s{0,3}(#{1,6})\s+(.*?)\s*#*\s*$")
BULLET = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
# Sentence end: . ! ? (optionally followed by a closing quote/paren/bold marker), then whitespace,
# then an uppercase letter, quote or bold marker. Conservative on purpose: "e.g. the" never splits.
SENTENCE_END = re.compile(r"(?<=[.!?])(?:[\"')\]]|\*\*)?\s+(?=[A-Z\"'*(])")
ABBREV = re.compile(r"\b(?:e\.g|i\.e|etc|vs|Mr|Mrs|Ms|Dr|No|U\.S|a\.m|p\.m)\.$", re.I)


@dataclass(frozen=True)
class Line:
    id: str  # "L1", "L2", ...
    section: str  # heading path, e.g. "Cancel flight"
    text: str  # exact substring of the policy
    start: int  # char offset in the policy
    end: int

    def to_dict(self) -> dict:
        return asdict(self)


def _sentences(text: str, base: int) -> list[tuple[str, int, int]]:
    out, cursor = [], 0
    for m in SENTENCE_END.finditer(text):
        piece = text[cursor:m.start()].rstrip()
        # keep the closing quote/bold that the lookbehind left in the separator
        sep = m.group(0)
        closing = sep[: len(sep) - len(sep.lstrip("\"')]*"))]
        piece_end = m.start() + len(closing)
        candidate = text[cursor:piece_end]
        if ABBREV.search(candidate.rstrip("\"')]*")):
            continue
        if candidate.strip():
            out.append((candidate.strip(), base + cursor + (len(candidate) - len(candidate.lstrip())), base + piece_end))
        cursor = m.end()
    tail = text[cursor:]
    if tail.strip():
        lead = len(tail) - len(tail.lstrip())
        out.append((tail.strip(), base + cursor + lead, base + cursor + len(tail.rstrip())))
    return out


def split_policy(policy: str) -> list[Line]:
    lines: list[Line] = []
    headings: list[tuple[int, str]] = []
    offset = 0
    paragraph: list[tuple[str, int]] = []  # (raw line, offset)

    def section() -> str:
        return " / ".join(h for _, h in headings[1:]) if len(headings) > 1 else (headings[0][1] if headings else "")

    def flush_paragraph() -> None:
        if not paragraph:
            return
        start = paragraph[0][1]
        end = paragraph[-1][1] + len(paragraph[-1][0])
        for text, s, e in _sentences(policy[start:end], start):
            lines.append(Line(f"L{len(lines) + 1}", section(), text, s, e))
        paragraph.clear()

    for raw in policy.splitlines(keepends=True):
        body = raw.rstrip("\r\n")
        h = HEADING.match(body)
        if h:
            flush_paragraph()
            level = len(h.group(1))
            headings[:] = [x for x in headings if x[0] < level] + [(level, h.group(2))]
        elif not body.strip():
            flush_paragraph()
        elif BULLET.match(body):
            flush_paragraph()
            lead = len(body) - len(body.lstrip())
            text = body.strip()
            lines.append(Line(f"L{len(lines) + 1}", section(), text, offset + lead, offset + lead + len(text)))
        else:
            paragraph.append((body, offset))
        offset += len(raw)
    flush_paragraph()

    for ln in lines:  # invariant the rest of the studio relies on
        assert policy[ln.start:ln.end] == ln.text, ln
    return lines


def numbered(lines: list[Line]) -> str:
    """Policy as the attribution model sees it: one numbered line per rule, grouped by section."""
    out, current = [], None
    for ln in lines:
        if ln.section != current:
            current = ln.section
            out.append(f"\n## {current}" if current else "")
        out.append(f"[{ln.id}] {ln.text}")
    return "\n".join(out).strip()


@dataclass
class PolicyDiff:
    removed: list[Line]  # old lines whose text is gone
    added: list[Line]  # new lines that did not exist
    touched_sections: set[str]  # sections (old or new) with any change
    old_to_new: dict[str, str]  # unchanged lines: old id -> new id

    @property
    def changed_old_ids(self) -> set[str]:
        return {ln.id for ln in self.removed}

    def to_dict(self) -> dict:
        return {
            "removed": [l.to_dict() for l in self.removed],
            "added": [l.to_dict() for l in self.added],
            "touched_sections": sorted(self.touched_sections),
            "old_to_new": self.old_to_new,
        }


def diff(old: list[Line], new: list[Line]) -> PolicyDiff:
    sm = difflib.SequenceMatcher(a=[l.text for l in old], b=[l.text for l in new], autojunk=False)
    removed, added, mapping, sections = [], [], {}, set()
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                mapping[old[i1 + k].id] = new[j1 + k].id
            continue
        removed += old[i1:i2]
        added += new[j1:j2]
        sections |= {l.section for l in old[i1:i2]} | {l.section for l in new[j1:j2]}
        if tag == "insert" and i1 > 0:  # an added line belongs with the line before it
            sections.add(old[i1 - 1].section)
    return PolicyDiff(removed, added, sections, mapping)
