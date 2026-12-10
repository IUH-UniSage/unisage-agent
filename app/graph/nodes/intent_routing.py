"""IntentRoutingNode - deterministic, no LLM.

Routes each classified task on its own, so one turn can take both the
CalculationNode and QueryTransformationNode branches.
"""

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

from app.schemas.intent import ClassifiedTask, IntentClassification, RoutingMode

EndRoute = Literal["SOCIAL_CHAT", "OFF_TOPIC"]

# If any of these is present, the message's other tasks are dropped.
ACADEMIC_INTENTS = frozenset({"academic_advisory", "academic_calculation"})

# An off_topic label is only trusted at this confidence or above; below it the turn is
# searched instead: a search that finds nothing says so, while a wrong refusal turns away
# a question the documents can answer (10/12/2026: the content of a paper the previous
# answer had just listed from the documents was refused).
OFF_TOPIC_MIN_CONFIDENCE = 0.9
# A run of this many words of the message found in a recent assistant answer means the
# user is asking about something the documents just produced, never off-topic.
_ECHO_MIN_WORDS = 5
_WORD = re.compile(r"\w+")


@dataclass(frozen=True)
class RoutePlan:
    """Where one turn goes: `end` (social chat / off-topic), or calculation
    and/or advisory tasks - possibly both."""

    end: EndRoute | None = None
    calculation_tasks: list[ClassifiedTask] = field(default_factory=list)
    advisory_tasks: list[tuple[ClassifiedTask, RoutingMode]] = field(default_factory=list)


def _words(text: str) -> list[str]:
    return _WORD.findall(unicodedata.normalize("NFC", text).lower())


def echoes_recent_answer(message: str, recent_answers: Sequence[str]) -> bool:
    """True when `_ECHO_MIN_WORDS` consecutive words of `message` appear in one of
    `recent_answers` - the user quotes something (a title, a name) the assistant
    just gave them."""

    words = _words(message)
    if len(words) < _ECHO_MIN_WORDS:
        return False
    answers = [" ".join(_words(answer)) for answer in recent_answers if answer]
    for start in range(len(words) - _ECHO_MIN_WORDS + 1):
        run = " ".join(words[start : start + _ECHO_MIN_WORDS])
        if any(f" {run} " in f" {answer} " for answer in answers):
            return True
    return False


def _trusted_off_topic(
    classification: IntentClassification, message: str, recent_answers: Sequence[str]
) -> bool:
    # No confidence reported: the label is taken as it is, as before this floor existed.
    confidence = classification.confidence
    if confidence is not None and confidence < OFF_TOPIC_MIN_CONFIDENCE:
        return False
    return not echoes_recent_answer(message, recent_answers)


def plan_route(
    classification: IntentClassification,
    *,
    message: str = "",
    recent_answers: Sequence[str] = (),
) -> RoutePlan:
    """Academic tasks win over social/off-topic ones; with no academic task,
    off_topic beats social_chat, and a lone greeting falls back to one
    advisory SINGLE task.

    off_topic is a refusal, so it is only taken when the classifier is sure
    (`OFF_TOPIC_MIN_CONFIDENCE`) and the message does not quote a recent answer
    (`recent_answers`: the assistant's latest messages); otherwise the off-topic
    task is searched as an advisory SINGLE task."""

    tasks = classification.tasks
    academic = [task for task in tasks if task.intent in ACADEMIC_INTENTS]

    if not academic:
        intents = {task.intent for task in tasks}
        if "off_topic" in intents:
            if _trusted_off_topic(classification, message, recent_answers):
                return RoutePlan(end="OFF_TOPIC")
            off_topic = next(task for task in tasks if task.intent == "off_topic")
            return RoutePlan(
                advisory_tasks=[
                    (
                        ClassifiedTask(
                            intent="academic_advisory", query=off_topic.query, routing_mode="SINGLE"
                        ),
                        "SINGLE",
                    )
                ]
            )
        if "social_chat" in intents:
            return RoutePlan(end="SOCIAL_CHAT")
        greeting = tasks[0]
        return RoutePlan(
            advisory_tasks=[
                (
                    ClassifiedTask(
                        intent="academic_advisory", query=greeting.query, routing_mode="SINGLE"
                    ),
                    "SINGLE",
                )
            ]
        )

    return RoutePlan(
        calculation_tasks=[task for task in academic if task.intent == "academic_calculation"],
        advisory_tasks=[
            (task, task.routing_mode or "SINGLE")
            for task in academic
            if task.intent == "academic_advisory"
        ],
    )
