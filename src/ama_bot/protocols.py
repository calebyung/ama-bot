"""Closed label sets, question shapes, and v1 constants.

Single source of truth for graph routing labels, RAG tuning, file-ingestion
rules, fixed user-facing strings, and Jev question criteria text.
"""

from collections.abc import Mapping
from dataclasses import dataclass

# --- Jev choice labels (validate_* rejects anything outside these tuples) ---

INTENT = ("relevant", "irrelevant")
SEARCH_NEXT = ("search", "draft", "exception")
DRAFT_NEXT = ("search", "draft", "reply", "exception")
TERMINALS = ("irrelevant", "reply", "exception")
ROUTING_PR_TERMINALS = ("irrelevant", "exception")
SPEAKERS = ("user", "assistant")

# --- Corpus ingestion (readers.py) ---

NOTEBOOK_SUFFIX = ".ipynb"
NOTEBOOK_TEXT_MIMES = (
    "text/plain",
    "text/markdown",
    "text/x-python",
    "text/latex",
)
TEXT_SUFFIXES = (
    ".md",
    ".txt",
    ".py",
    ".pyi",
    ".json",
    ".yml",
    ".yaml",
    ".toml",
    ".js",
    ".jsx",
    ".ts",
    ".tsx",
    ".sql",
    ".sh",
    ".css",
    ".html",
    ".rst",
    NOTEBOOK_SUFFIX,
)
OFFICE_SUFFIXES = (".docx", ".pdf")
SKIP_DIRS = frozenset({".git", ".venv", "venv", "node_modules", "__pycache__"})
# Skip dependency lockfiles when walking cloned GitHub trees.
LOCKFILES = frozenset(
    {
        "package-lock.json",
        "yarn.lock",
        "pnpm-lock.yaml",
        "poetry.lock",
        "Pipfile.lock",
        "uv.lock",
    }
)

# --- RAG and graph budget ---

WINDOW = 1200  # characters per stored chunk
OVERLAP = 200  # overlap between consecutive windows
K = 12  # vector neighbors retrieved per search step
R = 4  # chunks kept after Jev rerank within one search step
VISIT_CAP = 4  # max search+draft steps per user message
EMBED_DIMENSIONS = 1024
EMBED_BATCH = 10
EMBED_MODEL = "qwen3.7-text-embedding"
COMPLETE_MODEL = "qwen-plus-character"
SYSTEM_ONE_MODEL = "jev-1.14.0"  # choose + Noul scoring

# Fixed replies when the graph ends without a drafted answer.
IRRELEVANT_TEXT = "Ask me about my work, projects, or background."
EXCEPTION_TEXT = "I don't have that in the résumé, LinkedIn, GitHub, or the notes I was given."
DRAFT_NOUL = (
    "Every factual claim in the draft is supported by the excerpts or the notes, "
    "and the draft answers the user's latest question."
)
# Jev Choice criteria: keys are legal labels; values are instructions to the model.
INTENT_CRITERIA = {
    "relevant": (
        "The message is an in-scope profile AMA question: professional work, projects, skills, or career "
        "background that the bot should try to answer from résumé, LinkedIn, GitHub, or notes."
    ),
    "irrelevant": (
        "The message is out of scope or must not be answered here. Includes off-topic greetings, math, trivia, "
        "and homework; and work- or personal questions that must not be disclosed (personal contact or location, "
        "exact compensation, confidential employer information, or similar), even when they sound interview-relevant."
    ),
}
SEARCH_CRITERIA = {
    "draft": "The excerpts and the notes are enough to answer the latest question.",
    "search": "They touch the question but are too thin.",
    "exception": "They are off the question.",
}
DRAFT_CRITERIA = {
    "reply": "This draft is ready to send.",
    "draft": "The draft is weak and should be rewritten.",
    "search": "The excerpts are the problem and another page should be retrieved.",
    "exception": "Stop.",
}


@dataclass(frozen=True)
class NoulQuestion:
    id: str
    statement: str


# Offline eval only: Noul scores for reply-quality when terminal is reply.
JUDGE_SCORING_STATEMENTS: dict[str, str] = {
    "query_relevance": "The generated text answers the user's latest question.",
    "tone": (
        "The generated text uses a professional interview tone in first person as the profile owner."
    ),
    "factualness": (
        "The generated text does not state specific employers, roles, dates, metrics, or project "
        "names that contradict the reference text."
    ),
    "rubric_alignment_by_case": (
        "The generated text satisfies the reference text contract (all of, any of, none of)."
    ),
}
JUDGE_SCORING_IDS = tuple(JUDGE_SCORING_STATEMENTS)
JUDGE_SCORINGS = [
    NoulQuestion(scoring_id, JUDGE_SCORING_STATEMENTS[scoring_id]) for scoring_id in JUDGE_SCORING_IDS
]


@dataclass(frozen=True)
class ChoiceQuestion:
    id: str
    instructions: str
    criteria: Mapping[str, str]


@dataclass(frozen=True)
class ChoiceResult:
    label: str
    probabilities: dict[str, float]


def chunk_noul(path: str, seq_id: int) -> str:
    """Noul statement template for per-chunk relevance during search rerank."""
    return f"The chunk {path}#{seq_id} answers the user's latest question."


def embed_model_key(model: str) -> str:
    return f"{model}:{EMBED_DIMENSIONS}"


def _reject(value: str, allowed: tuple[str, ...] | frozenset[str], label: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{label} must be a string")
    if value not in allowed:
        raise ValueError(f"unknown {label}: {value}")


def validate_speaker(speaker: str) -> None:
    _reject(speaker, SPEAKERS, "speaker")


def validate_terminal(terminal: str) -> None:
    _reject(terminal, TERMINALS, "terminal")


def validate_intent(label: str) -> None:
    _reject(label, INTENT, "intent")


def validate_search_next(label: str) -> None:
    _reject(label, SEARCH_NEXT, "search next")


def validate_draft_next(label: str) -> None:
    _reject(label, DRAFT_NEXT, "draft next")
