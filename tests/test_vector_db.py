import sqlite3

from ama_bot.retrieval.read.readers import SourceText
from ama_bot.retrieval.vector_db import query_chunks, sync_corpus


def _embed_factory():
    calls = []

    def embed(texts):
        calls.append(list(texts))
        vectors = []
        for text in texts:
            if "alpha" in text:
                vectors.append([1.0, 0.0])
            else:
                vectors.append([0.0, 1.0])
        return vectors

    return embed, calls


def test_sync_reuses_an_unchanged_vector_and_embeds_a_changed_one(tmp_path, monkeypatch):
    monkeypatch.setattr("ama_bot.retrieval.vector_db.EMBED_BATCH", 1)
    db_path = tmp_path / "vector.sqlite"
    embed, calls = _embed_factory()
    sources = [SourceText("a.txt", "alpha one"), SourceText("b.txt", "beta two")]
    sync_corpus(db_path, sources, embed, "text-embedding-v4:1024")
    assert calls == [["alpha one"], ["beta two"]]
    sync_corpus(db_path, sources, embed, "text-embedding-v4:1024")
    assert calls == [["alpha one"], ["beta two"]]
    sync_corpus(db_path, [SourceText("a.txt", "alpha changed"), SourceText("b.txt", "beta two")], embed, "text-embedding-v4:1024")
    assert calls[-1] == ["alpha changed"]
    nearest = query_chunks(db_path, [1.0, 0.0], 1, set())
    assert nearest == [{"path": "a.txt", "seq_id": 1, "text": "alpha changed"}]
    skipped = query_chunks(db_path, [1.0, 0.0], 2, {("a.txt", 1)})
    assert skipped == [{"path": "b.txt", "seq_id": 1, "text": "beta two"}]
    with sqlite3.connect(db_path) as connection:
        rows = list(connection.execute("SELECT path, seq_id FROM chunks ORDER BY path"))
    assert rows == [("a.txt", 1), ("b.txt", 1)]


def test_sync_drops_a_path_that_left_the_corpus(tmp_path):
    db_path = tmp_path / "vector.sqlite"
    embed, _calls = _embed_factory()
    sync_corpus(db_path, [SourceText("a.txt", "alpha"), SourceText("b.txt", "beta")], embed, "m:1024")
    sync_corpus(db_path, [SourceText("b.txt", "beta")], embed, "m:1024")
    assert query_chunks(db_path, [1.0, 0.0], 2, set()) == [{"path": "b.txt", "seq_id": 1, "text": "beta"}]
