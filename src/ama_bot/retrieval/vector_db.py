"""SQLite store for chunk text and L2-normalized embedding vectors.

sync_corpus is incremental: chunks whose (path, seq_id, text, model) match
the DB are left untouched; stale rows for removed files or dropped windows
are deleted.

query_chunks loads all vectors and runs in-memory cosine top-k (fine for this
corpus size). exclude skips chunk keys already seen this turn.
"""

import logging
import sqlite3
from collections.abc import Callable, Sequence
from pathlib import Path

logger = logging.getLogger(__name__)

import numpy as np

from ama_bot.retrieval.chunk import chunk_text
from ama_bot.retrieval.nearest import nearest, unit_vector
from ama_bot.retrieval.read.readers import SourceText
from ama_bot.protocols import EMBED_BATCH

_SCHEMA = """
CREATE TABLE IF NOT EXISTS chunks (
  path    TEXT NOT NULL,
  seq_id  INTEGER NOT NULL,
  text    TEXT NOT NULL,
  model   TEXT NOT NULL,
  vector  BLOB NOT NULL,
  PRIMARY KEY (path, seq_id)
)
"""


def sync_corpus(
    db_path: Path,
    sources: Sequence[SourceText],
    embed: Callable[[list[str]], list[list[float]]],
    model: str,
) -> None:
    planned = _plan_chunks(sources)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as connection:
        connection.execute(_SCHEMA)
        existing = {
            (path, seq_id): (text, stored_model)
            for path, seq_id, text, stored_model in connection.execute("SELECT path, seq_id, text, model FROM chunks")
        }
    # Re-embed when text changed or embed model key changed.
    pending = [
        chunk
        for chunk in planned
        if existing.get((chunk["path"], chunk["seq_id"])) != (chunk["text"], model)
    ]
    logger.info("corpus chunks pending=%s reused=%s", len(pending), len(planned) - len(pending))
    vectors = _embed_pending(pending, embed)
    kept = {(chunk["path"], chunk["seq_id"]) for chunk in planned}
    paths = {chunk["path"] for chunk in planned}
    try:
        with sqlite3.connect(db_path) as connection:
            connection.execute("BEGIN")
            for chunk, vector in zip(pending, vectors, strict=True):
                blob = unit_vector(vector).tobytes()
                connection.execute(
                    """
                    INSERT INTO chunks (path, seq_id, text, model, vector)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT (path, seq_id) DO UPDATE SET
                      text = excluded.text,
                      model = excluded.model,
                      vector = excluded.vector
                    """,
                    (chunk["path"], chunk["seq_id"], chunk["text"], model, blob),
                )
            # Drop chunks from files removed from the corpus or with fewer windows.
            for path, seq_id in existing:
                if path not in paths or (path, seq_id) not in kept:
                    connection.execute("DELETE FROM chunks WHERE path = ? AND seq_id = ?", (path, seq_id))
            connection.commit()
    except Exception as exc:
        logger.error("sqlite write failed db=%s error=%s", db_path, type(exc).__name__)
        raise
    logger.info("sqlite write finished db=%s", db_path)


def query_chunks(
    db_path: Path,
    query: Sequence[float],
    k: int,
    exclude: set[tuple[str, int]],
) -> list[dict]:
    with sqlite3.connect(db_path) as connection:
        connection.execute(_SCHEMA)
        rows = list(connection.execute("SELECT path, seq_id, text, vector FROM chunks ORDER BY path, seq_id"))
    if rows == []:
        return []
    matrix = np.vstack([np.frombuffer(blob, dtype=np.float32).copy() for _, _, _, blob in rows])
    skipped = {index for index, (path, seq_id, _, _) in enumerate(rows) if (path, seq_id) in exclude}
    chosen = nearest(matrix, unit_vector(query), k, skipped)
    return [{"path": rows[index][0], "seq_id": rows[index][1], "text": rows[index][2]} for index in chosen]


def _plan_chunks(sources: Sequence[SourceText]) -> list[dict]:
    planned: list[dict] = []
    for source in sources:
        for seq_id, text in enumerate(chunk_text(source.text), start=1):
            planned.append({"path": source.path, "seq_id": seq_id, "text": text})
    return planned


def _embed_pending(pending: list[dict], embed: Callable[[list[str]], list[list[float]]]) -> list[list[float]]:
    vectors: list[list[float]] = []
    for index, start in enumerate(range(0, len(pending), EMBED_BATCH)):
        batch = pending[start : start + EMBED_BATCH]
        logger.info("embed batch index=%s size=%s", index, len(batch))
        vectors.extend(embed([chunk["text"] for chunk in batch]))
    if len(vectors) != len(pending):
        raise ValueError("embed returned the wrong number of vectors")
    return vectors
