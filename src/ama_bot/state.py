"""LangGraph State and the per-turn result for CLI / Gradio.

State is rebuilt each turn from dialogue + notes; nothing persists across
messages except what the caller keeps in the dialogue list.
"""

from typing import TypedDict

from ama_bot.protocols import validate_speaker


class Turn(TypedDict):
    speaker: str
    text: str


class Excerpt(TypedDict):
    path: str
    seq_id: int
    text: str


class ScoredExcerpt(TypedDict):
    path: str
    seq_id: int
    text: str
    score: float


class Draft(TypedDict):
    text: str
    score: float | None


class ChoiceRecord(TypedDict):
    node: str
    label: str
    probabilities: dict[str, float]


class SearchRecord(TypedDict):
    chunks: list[ScoredExcerpt]


class Trace(TypedDict):
    path: list[str]
    choices: list[ChoiceRecord]
    searches: list[SearchRecord]
    drafts: list[Draft]


class State(TypedDict):
    dialogue: list[Turn]
    notes: str
    question_vector: list[float] | None  # cached embed of the latest user question
    seen: list[list[str | int]]  # chunk keys already retrieved this turn
    excerpts: list[Excerpt]  # accumulated text fed into draft prompts
    drafts: list[Draft]  # one appended per draft step; score filled after Jev
    visit_count: int  # search + draft steps; compared to VISIT_CAP
    next_node: str  # conditional edge target set by the previous node
    outgoing: str  # assistant text when routing to reply
    terminal: str  # irrelevant | reply | exception when the turn ends
    trace: Trace  # path, choices, searches, drafts—for logging and eval


class TurnResult(TypedDict):
    text: str
    terminal: str
    trace: Trace
    latency_ms: float
    visit_count: int


def empty_trace() -> Trace:
    return {"path": [], "choices": [], "searches": [], "drafts": []}


def build_state(dialogue: list[Turn], notes: str) -> State:
    return {
        "dialogue": dialogue,
        "notes": notes,
        "question_vector": None,
        "seen": [],
        "excerpts": [],
        "drafts": [],
        "visit_count": 0,
        "next_node": "entry",
        "outgoing": "",
        "terminal": "",
        "trace": empty_trace(),
    }


def latest_user_text(dialogue: list[Turn]) -> str:
    if dialogue == []:
        raise ValueError("the dialogue is empty")
    speaker = dialogue[-1]["speaker"]
    validate_speaker(speaker)
    if speaker != "user":
        raise ValueError("the dialogue must end with a user message")
    text = dialogue[-1]["text"]
    if not isinstance(text, str) or text.strip() == "":
        raise ValueError("the user message is empty")
    return text


def visit_count(path: list[str]) -> int:
    """Steps that spend the per-turn budget (matches graph visit_count updates)."""
    return sum(1 for node in path if node in ("search", "draft"))
