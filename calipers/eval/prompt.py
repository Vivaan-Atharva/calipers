"""Prompt template for Calipers evaluation.

One system-free user turn: the question text, then a fixed instruction, then a one-line
answer-format hint derived from the question's answer type and unit. The text-only
baseline uses the identical text; the adapter simply sends no image.

Nothing here reads `question.answer` or `question.tolerance_abs`, so the prompt cannot leak
the reference answer.
"""
from __future__ import annotations

from calipers.types import Question

PROMPT_VERSION = "p1"

INSTRUCTION = (
    "Measure carefully from the strip. Show your working briefly, then end your reply "
    "with a final line of the form:\nANSWER: <value>"
)


def unit_hint(question: Question) -> str:
    """One line telling the model what <value> must look like."""
    if question.answer_type == "label":
        labels = [str(x) for x in (question.labels or ("yes", "no"))]
        return f"(ANSWER: {' or '.join(labels)})"
    unit = (question.unit or "").strip()
    if question.answer_type == "integer":
        if unit:
            return f"(<value> as a whole number of {unit}, number only)"
        return "(<value> as a whole number, number only)"
    if unit:
        return f"(<value> in {unit}, number only)"
    return "(<value> as a number only)"


def build_prompt(question: Question, with_image: bool = True) -> str:
    """Return the user-turn text. `with_image` does not change the text (text-only baseline
    is the same words without the image); the parameter exists for the contract."""
    del with_image  # identical wording by design; the adapter decides whether to attach the PNG
    return f"{question.text.strip()}\n\n{INSTRUCTION}\n{unit_hint(question)}"
