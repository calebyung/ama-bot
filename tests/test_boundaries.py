from pathlib import Path


def test_graph_does_not_import_sdks_sqlite_or_readers():
    source = Path(__file__).parents[1].joinpath("src/ama_bot/graph.py").read_text()
    for name in ("openai", "typesafe", "sqlite3", "docx", "fitz", "pymupdf", "gradio"):
        assert name not in source
