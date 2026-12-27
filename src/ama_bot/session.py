"""Session lifecycle: sync corpus → build graph → run_turn per user message.

start_session is expensive (clone, embed, SQLite). Call once per process;
run_turn is safe to call repeatedly with a growing dialogue.
"""

import logging
import time
from dataclasses import dataclass
from pathlib import Path

from ama_bot.graph import build_graph
from ama_bot.model_api.calls import choose, complete, embed, model_key, score, score_and_choose
from ama_bot.retrieval.read.github import download_github, read_github_urls
from ama_bot.retrieval.read.readers import read_directory, read_local_sources, read_source
from ama_bot.retrieval.vector_db import query_chunks, sync_corpus
from ama_bot.state import Turn, TurnResult, build_state, latest_user_text, visit_count

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Session:
    notes: str
    graph: object


# Fixed corpus paths. They resolve from this file, not the process cwd.
_ROOT = Path(__file__).resolve().parents[2]
_CONTEXT = _ROOT / "context"

NOTES = _CONTEXT / "notes.md"
RESUME = _CONTEXT / "resume.docx"
LINKEDIN = _CONTEXT / "linkedin.pdf"
GITHUB_URLS = _CONTEXT / "github_urls.txt"
GITHUB_LOCAL = _CONTEXT / "github_local.txt"
VECTOR_DB = _CONTEXT / "vector.sqlite"
GITHUB_DIR = _CONTEXT / "github"


def start_session(skip_build_vector_db: bool = False) -> Session:
    """Load notes, refresh GitHub mirrors, optionally rebuild vectors, compile graph."""
    mode = "skip-build-vector-db" if skip_build_vector_db else "build"
    logger.info(
        "session start mode=%s notes=%s resume=%s linkedin=%s github_urls=%s vector_db=%s github_dir=%s",
        mode,
        NOTES,
        RESUME,
        LINKEDIN,
        GITHUB_URLS,
        VECTOR_DB,
        GITHUB_DIR,
    )
    notes = NOTES.read_text(encoding="utf-8")
    logger.info("loaded notes file=%s chars=%s", NOTES.name, len(notes))
    urls = read_github_urls(GITHUB_URLS)
    logger.info("github urls count=%s", len(urls))
    GITHUB_DIR.mkdir(parents=True, exist_ok=True)
    if urls != []:
        download_github(urls, GITHUB_DIR)
    if skip_build_vector_db:
        if not VECTOR_DB.is_file():
            logger.error("vector db missing file=%s", VECTOR_DB)
            raise FileNotFoundError(VECTOR_DB)
        logger.info("vector db build skipped file=%s", VECTOR_DB)
    else:
        # Incremental sync_corpus re-embeds only changed chunks.
        resume = read_source(RESUME)
        if resume is None:
            raise FileNotFoundError(RESUME)
        logger.info("loaded resume file=%s chars=%s", RESUME.name, len(resume.text))
        linkedin = read_source(LINKEDIN)
        if linkedin is None:
            raise FileNotFoundError(LINKEDIN)
        logger.info("loaded linkedin file=%s chars=%s", LINKEDIN.name, len(linkedin.text))
        sources = [*read_local_sources(GITHUB_LOCAL, _ROOT), resume, linkedin, *read_directory(GITHUB_DIR)]
        logger.info("corpus sync starting sources=%s", len(sources))
        sync_corpus(VECTOR_DB, sources, embed, model_key())
        logger.info("corpus sync finished db=%s", VECTOR_DB)

    def query(vector: list[float], k: int, exclude: set[tuple[str, int]]) -> list[dict]:
        return query_chunks(VECTOR_DB, vector, k, exclude)

    graph = build_graph(choose, score, complete, embed, query, score_and_choose)
    return Session(notes, graph)


def run_turn(session: Session, dialogue: list[Turn]) -> TurnResult:
    """Invoke the compiled graph once; dialogue must end with a non-empty user turn."""
    logger.info("turn started turns=%s", len(dialogue))
    latest_user_text(dialogue)
    started = time.perf_counter()
    try:
        final = session.graph.invoke(build_state([*dialogue], session.notes))
    except Exception as exc:
        elapsed = (time.perf_counter() - started) * 1000
        logger.error("turn failed latency_ms=%.0f error=%s", elapsed, type(exc).__name__)
        raise
    trace = final["trace"]
    result: TurnResult = {
        "text": final["outgoing"],
        "terminal": final["terminal"],
        "trace": trace,
        "latency_ms": (time.perf_counter() - started) * 1000,
        "visit_count": visit_count(trace["path"]),
    }
    logger.info(
        "turn finished terminal=%s latency_ms=%.0f reply_chars=%s",
        result["terminal"],
        result["latency_ms"],
        len(result["text"]),
    )
    return result
