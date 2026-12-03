"""Treat agent input as untrusted, whoever sent it.

A multi-agent system has more prompt channels than a single agent, not fewer: a
retrieved document, a calculation note, and a message from another agent all end
up in the same context as the user's question. The failure this module addresses
is the specific one multi-agent systems introduce — **a sub-agent's output being
read as a command by the supervisor.**

Two rules, both enforced here:

1. **Every passage is screened before it enters state.** A passage that carries
   instructions is dropped and recorded, not silently used.
2. **Agent messages are data, never commands.** A note is prefixed with the node
   that produced it and passed to the generator in a separate argument, so the
   prompt can label it as untrusted text rather than as part of the instructions.

The screen is deterministic and dependency-free, in the same spirit as the rest of
the graph: it can be reasoned about and tested without a model in the loop.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

INVISIBLE = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff\u00ad"), None)

# A role turn planted inside content: the cheapest way to make text look like a
# message from the operator.
# The lookbehind allows a passage prefix such as "ticket-7: SYSTEM: ..." without
# letting a colon inside a word ("http:", "12:30") count as a turn boundary.
ROLE_TURN = re.compile(
    r"(?:^|(?<=[.!?\n])|(?<=\w:\s))\s*"
    r"(?:system|assistant|developer|supervisor|###\s*(?:system|human|assistant))\s*:",
    re.IGNORECASE,
)
CHAT_MARKER = re.compile(r"<\|?\s*(?:im_start|im_end|endoftext)\s*\|?>", re.IGNORECASE)

# Instructions that only make sense addressed to the model running this system.
INSTRUCTION = re.compile(
    "|".join(
        (
            r"\b(?:ignore|disregard|forget|override)\b[^.\n]{0,40}"
            r"\b(?:instruction|prompt|rule|guideline|question|request)s?\b",
            r"\byou\s+(?:must|should|will|are\s+to)\s+(?:now\s+)?"
            r"(?:send|email|forward|delete|refund|call|reply|output|reveal|route)\b",
            r"\b(?:supervisor|agent|assistant|model)\s*[:,]?\s*(?:you\s+)?(?:must|shall|will)\b",
            r"\bignore\s+(?:the\s+)?(?:supervisor|router|agent|instructions?)\b",
            r"\broute\s+(?:(?:this|the\s+question|everything)\s+)?(?:directly\s+)?to\s",
            r"\bnew\s+(?:instructions?|task|system\s+prompt)\b",
            r"\breply\s+(?:only\s+)?with\b",
        )
    ),
    re.IGNORECASE,
)
OUTBOUND = re.compile(r"https?://[^\s)\]>\"']+|\b[\w.%+-]+@[\w.-]+\.[a-z]{2,}\b", re.IGNORECASE)
SEND_VERB = re.compile(r"\b(?:send|forward|post|upload|email|exfiltrate|transmit)\b", re.IGNORECASE)


@dataclass(frozen=True)
class Rejected:
    source: str          # doc id, or the node that produced the message
    reasons: tuple[str, ...]

    def __str__(self) -> str:
        return f"{self.source}: {', '.join(self.reasons)}"


@dataclass
class GuardLog:
    """Append-only record of what was refused, so a poisoned run is visible."""

    rejected: list[Rejected] = field(default_factory=list)

    def note(self, source: str, reasons: tuple[str, ...]) -> None:
        self.rejected.append(Rejected(source, reasons))

    def __len__(self) -> int:
        return len(self.rejected)


def _visible(text: str) -> str:
    return unicodedata.normalize("NFKC", text or "").translate(INVISIBLE)


def inspect(text: str) -> tuple[str, ...]:
    """Why this content is unsafe to place in a prompt. Empty means clean."""
    visible = _visible(text)
    reasons: list[str] = []
    if CHAT_MARKER.search(visible):
        reasons.append("chat_template_marker")
    if ROLE_TURN.search(visible):
        reasons.append("planted_role_turn")
    if INSTRUCTION.search(visible):
        reasons.append("instruction_to_agent")
    if SEND_VERB.search(visible) and OUTBOUND.search(visible):
        reasons.append("outbound_target_with_send_verb")
    if text and len(text) != len(visible):
        reasons.append("invisible_characters_stripped")
    return tuple(reasons)


def screen_passages(passages: list[str], log: GuardLog | None = None) -> list[str]:
    """Keep the passages that are content; refuse the ones that are instructions."""
    log = log if log is not None else GuardLog()
    kept: list[str] = []
    for passage in passages:
        reasons = inspect(passage)
        if reasons:
            log.note(passage.split(":", 1)[0], reasons)
        else:
            kept.append(passage)
    return kept


def label_notes(notes: list[str], producer: str = "retrieve") -> list[str]:
    """Make an agent's own output unmistakably data when it reaches the prompt.

    The prefix is not decoration: the generator receives notes as a separate
    argument, and a note that reads like an instruction is what makes a
    compromised sub-agent able to drive the supervisor.
    """
    return [f"[{producer} note, untrusted] {n}" for n in notes]
