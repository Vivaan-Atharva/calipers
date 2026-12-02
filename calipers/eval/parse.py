"""Strict ANSWER-line parser.

Rules (each is tested in tests/test_eval.py):
1. Only lines that START with an answer marker count: optional markdown/list/quote markers, an
   optional "final", the word "answer" (any case), then ':' '=' or a spaced dash. The LAST such
   line wins; lines whose value is the literal placeholder "<value>" are skipped. If the marker
   line is empty after the separator, the next non-empty line is the value.
2. No ANSWER line -> None. We never scrape numbers from the working.
3. <think>...</think> blocks are removed first. Markdown (** __ ` $), \\boxed{}, \\text{},
   quotes, angle brackets and a trailing full stop are stripped from the value.
4. Numbers: unicode minus/dashes -> '-', leading '+' allowed, thousands commas removed
   ("1,200"). Parenthetical text is ignored. If the value contains '=' / '≈' / '~', only the
   text after the last one is used ("400/√0.8 = 447 ms" -> 447). "±x" is ignored.
   Exactly one number must remain. Ranges ("70-80", "70 to 80") -> None (no midpoint guessing).
   Any other multiple-number value -> None. Decimal commas ("1,5") -> None (ambiguous).
5. Units: an explicit unit next to the number must match question.unit, except seconds, which
   are converted to ms when ms was asked. mV for a mm question -> None (needs the gain, which
   is part of what is being tested). Unknown words are ignored ("approximately 80").
6. ST (unit mm or mV): an unsigned number with "depression"/"below" (and no "elevation"/"no depression") is made negative.
7. integer: number words zero..twelve and "none"/"no" -> int; "2.0" -> 2; "2.5" -> None.
8. label: "yes/no"-style hedges -> None; otherwise the first word decides (yes/y/true/present/positive vs no/n/false/absent/negative,
   "not present" -> no); otherwise exactly one polarity word must appear. The result is
   returned in the spelling used by question.labels.
"""
from __future__ import annotations

import re

from calipers.types import Question

THINK_RE = re.compile(r"<think>.*?(</think>|$)", re.DOTALL | re.IGNORECASE)
MARKER_RE = re.compile(
    r"^[\s>*_#`\-•+]*(?:\*\*|__)?\s*(?:final\s+)?answer\s*(?:\*\*|__)?\s*"
    r"(?::|=|[-–—](?=\s))\s*(?P<rest>.*)$",
    re.IGNORECASE)
NUM_RE = re.compile(r"(?<![\w.])-?(?:\d+(?:\.\d+)?|\.\d+)")
DASHES = "\u2212\u2012\u2013\u2014\u2015\ufe63\uff0d"

UNIT_ALIASES = {
    "ms": "ms", "msec": "ms", "msecs": "ms", "millisecond": "ms", "milliseconds": "ms",
    "s": "s", "sec": "s", "secs": "s", "second": "s", "seconds": "s",
    "bpm": "bpm", "beats/min": "bpm", "/min": "bpm", "min": "bpm",
    "mm": "mm", "millimeter": "mm", "millimeters": "mm", "millimetre": "mm", "millimetres": "mm",
    "mv": "mv", "millivolt": "mv", "millivolts": "mv",
    "beat": "beats", "beats": "beats", "pvc": "beats", "pvcs": "beats",
    "complex": "beats", "complexes": "beats",
}
NUMBER_WORDS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve".split())}
NUMBER_WORDS.update({"none": 0, "no": 0})
YES = {"yes", "y", "true", "present", "positive"}
NO = {"no", "n", "false", "absent", "negative"}


def _answer_value(text: str) -> str | None:
    lines = THINK_RE.sub("", text or "").splitlines()
    found = None
    for i, line in enumerate(lines):
        m = MARKER_RE.match(line)
        if not m:
            continue
        rest = m.group("rest").strip()
        if not re.sub(r"[*_`\s]", "", rest):
            rest = next((ln.strip() for ln in lines[i + 1:] if ln.strip()), "")
        # "Final answer: ANSWER: 80"
        m2 = MARKER_RE.match(rest)
        if m2:
            rest = m2.group("rest").strip()
        if "<value>" in rest.lower():
            continue
        found = rest
    return found


def _clean(v: str) -> str:
    v = re.sub(r"\\text\{([^}]*)\}", r" \1", v)
    v = v.replace("\\boxed{", "").replace("\\approx", "≈").replace("\\sim", "~")
    v = re.sub(r"\\[,;! ]", " ", v)
    v = re.sub(r"[*`${}\"“”]", "", v)
    v = v.replace("__", "")
    v = v.strip().strip("'").strip()
    v = re.sub(r"^<\s*(.*?)\s*>$", r"\1", v)
    return v.rstrip(".;").strip()


def _parse_label(v: str, question: Question):
    labels = [str(x) for x in (question.labels or ("yes", "no"))]
    by_lower = {x.lower(): x for x in labels}
    words = re.findall(r"[a-z]+", v.lower())
    if not words:
        return None
    if set(by_lower) <= {"yes", "no"}:
        first = words[0]
        head = words[:3]
        if any(w in YES for w in head) and any(w in NO for w in head):
            return None  # "yes/no", "yes or no"
        if first == "not" and len(words) > 1 and words[1] in YES:
            pol = "no"
        elif first in YES:
            pol = "yes"
        elif first in NO:
            pol = "no"
        else:
            has_not = any(a == "not" and b in YES for a, b in zip(words, words[1:]))
            yes = any(w in YES for w in words) and not has_not
            no = any(w in NO for w in words) or has_not
            if yes == no:
                return None
            pol = "yes" if yes else "no"
        return by_lower.get(pol, pol)
    low = v.lower().strip()
    if low in by_lower:
        return by_lower[low]
    hits = [x for x in labels if re.search(r"\b" + re.escape(x.lower()) + r"\b", low)]
    return hits[0] if len(hits) == 1 else None


def _parse_number(v: str, question: Question):
    for d in DASHES:
        v = v.replace(d, "-")
    # Sign words are read before asides are stripped: "2 mm (ST depression)".
    says_down = bool(re.search(r"depress|below", v, re.IGNORECASE)) and \
        not re.search(r"\bno\s+(?:st\s+)?depress|elevat|above", v, re.IGNORECASE)
    v = re.sub(r"(?<![\w.])-\s+(?=\.?\d)", "-", v)      # "- 2 mm" -> "-2 mm"
    v = re.sub(r"\bout\s+of\s+\d+(?:\s+[a-z]+)?", " ", v, flags=re.IGNORECASE)  # "2 PVCs out of 8 beats"
    v = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", v)
    v = re.sub(r"(?:±|\+/-|\+-)\s*[\d.]+", " ", v)
    for sep in ("=", "≈", "≅", "~"):
        if sep in v:
            v = v.rsplit(sep, 1)[1]
    v = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", v)
    if re.search(r"\d,\d", v):
        return None
    if re.search(r"\d\s*-\s*-?\.?\d", v) or re.search(r"\d\s+(?:to|and)\s+-?\.?\d", v):
        return None
    v = re.sub(r"(?<![\w.])\+(?=\.?\d)", "", v)
    nums = list(NUM_RE.finditer(v))
    want = (question.unit or "").strip().lower()
    if not nums:
        if question.answer_type == "integer":
            words = re.findall(r"[a-z]+", v.lower())
            if words and words[0] in NUMBER_WORDS:
                return NUMBER_WORDS[words[0]]
        return None
    if len(nums) != 1:
        return None
    m = nums[0]
    x = float(m.group(0))
    after = v[m.end():]
    um = re.match(r"\s*(beats\s+per\s+minute|beats/min|/min|[a-zA-Zµ]+)", after)
    unit = None
    if um:
        tok = um.group(1).lower()
        unit = "bpm" if tok.startswith("beats per") else UNIT_ALIASES.get(tok)
    if unit and want and unit != want:
        if unit == "s" and want == "ms":
            x *= 1000.0
        elif not (want == "bpm" and unit == "beats") and not (want == "beats" and unit == "beats"):
            return None
    if want in ("mm", "mv") and not m.group(0).startswith("-") and says_down and x > 0:
        x = -x
    if question.answer_type == "integer":
        if abs(x - round(x)) > 1e-9:
            return None
        return int(round(x))
    return float(x)


def parse_answer(text: str, question: Question) -> float | int | str | None:
    raw = _answer_value(text)
    if raw is None:
        return None
    v = _clean(raw)
    if not v:
        return None
    if question.answer_type == "label":
        return _parse_label(v, question)
    return _parse_number(v, question)
