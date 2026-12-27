import json
import subprocess
from pathlib import Path

import pymupdf
import pytest
from docx import Document

from ama_bot.retrieval.read.github import download_github, read_github_urls, read_local_paths, repo_name
from ama_bot.retrieval.read.readers import read_directory, read_local_sources, read_source


def test_read_source_text_docx_and_pdf(tmp_path):
    text_path = tmp_path / "notes.txt"
    text_path.write_text("plain notes\n", encoding="utf-8")
    assert read_source(text_path).text == "plain notes\n"

    docx_path = tmp_path / "resume.docx"
    document = Document()
    document.add_paragraph("Hello docx")
    document.add_paragraph("")
    table = document.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "Role"
    table.rows[0].cells[1].text = "Data"
    document.save(docx_path)
    docx = read_source(docx_path)
    assert docx.path == docx_path.as_posix()
    assert docx.text == "Hello docx\nRole\tData"

    pdf_path = tmp_path / "linkedin.pdf"
    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_text((72, 72), "Hello pdf")
    pdf.save(pdf_path)
    pdf.close()
    assert "Hello pdf" in read_source(pdf_path).text


def test_read_source_skips_a_bad_suffix_and_empty_text(tmp_path):
    bad = tmp_path / "picture.png"
    bad.write_bytes(b"not-text")
    assert read_source(bad) is None
    empty = tmp_path / "empty.txt"
    empty.write_text("  \n", encoding="utf-8")
    assert read_source(empty) is None
    broken = tmp_path / "broken.txt"
    broken.write_bytes(b"\xff")
    assert read_source(broken) is None


def test_read_directory_skips_locks_binaries_and_bad_utf8(tmp_path):
    root = tmp_path / "repos"
    project = root / "demo"
    kept = project / "src"
    kept.mkdir(parents=True)
    (kept / "app.py").write_text("print('ok')\n", encoding="utf-8")
    (kept / "empty.py").write_text("\n", encoding="utf-8")
    (project / "package-lock.json").write_text("{}\n", encoding="utf-8")
    (project / "logo.png").write_bytes(b"\x89PNG")
    (project / "bad.py").write_bytes(b"\xff\xfe")
    skipped = project / "node_modules" / "pkg"
    skipped.mkdir(parents=True)
    (skipped / "index.js").write_text("skip\n", encoding="utf-8")
    sources = read_directory(root)
    assert [source.path for source in sources] == ["demo/src/app.py"]
    assert sources[0].text == "print('ok')\n"


def test_read_directory_skips_csv_and_reads_notebook_text(tmp_path):
    root = tmp_path / "repos"
    project = root / "demo"
    project.mkdir(parents=True)
    (project / "app.py").write_text("print('ok')\n", encoding="utf-8")
    (project / "table.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    image = "PNGPAYLOAD_do_not_embed"
    widget = "WIDGETPAYLOAD_do_not_embed"
    html = "HTMLPAYLOAD_do_not_embed"
    notebook = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {},
        "cells": [
            {
                "cell_type": "code",
                "metadata": {},
                "source": ["print('kept-source')\n"],
                "outputs": [
                    {"output_type": "stream", "name": "stdout", "text": ["kept-stream\n"]},
                    {
                        "output_type": "display_data",
                        "metadata": {},
                        "data": {
                            "text/plain": "kept-plain\n",
                            "text/html": html,
                            "image/png": image,
                            "application/vnd.jupyter.widget-view+json": {"model_id": widget},
                        },
                    },
                ],
            }
        ],
    }
    (project / "notes.ipynb").write_text(json.dumps(notebook), encoding="utf-8")
    (project / "plot.ipynb").write_text(
        json.dumps(
            {
                "nbformat": 4,
                "nbformat_minor": 5,
                "metadata": {},
                "cells": [
                    {
                        "cell_type": "code",
                        "metadata": {},
                        "source": [],
                        "outputs": [
                            {
                                "output_type": "display_data",
                                "metadata": {},
                                "data": {"image/png": "PNGPAYLOAD_plot_only"},
                            }
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    sources = {source.path: source.text for source in read_directory(root)}
    assert "demo/table.csv" not in sources
    assert "demo/plot.ipynb" not in sources
    assert sources["demo/app.py"] == "print('ok')\n"
    text = sources["demo/notes.ipynb"]
    assert "print('kept-source')" in text
    assert "kept-stream" in text
    assert "kept-plain" in text
    assert image not in text
    assert widget not in text
    assert html not in text


def test_malformed_notebook_json_is_not_read_as_text(tmp_path):
    raw = "{not json"
    path = tmp_path / "bad.ipynb"
    path.write_text(raw, encoding="utf-8")
    assert read_source(path) is None
    root = tmp_path / "repos"
    project = root / "demo"
    project.mkdir(parents=True)
    (project / "bad.ipynb").write_text(raw, encoding="utf-8")
    (project / "app.py").write_text("print('ok')\n", encoding="utf-8")
    sources = read_directory(root)
    assert [source.path for source in sources] == ["demo/app.py"]
    assert raw not in sources[0].text


def test_read_source_rejects_an_empty_notebook(tmp_path):
    path = tmp_path / "empty.ipynb"
    path.write_text(
        json.dumps({"nbformat": 4, "nbformat_minor": 5, "metadata": {}, "cells": []}),
        encoding="utf-8",
    )
    assert read_source(path) is None


def test_read_github_urls_skips_blanks_and_rejects_a_bad_line(tmp_path):
    path = tmp_path / "github_urls.txt"
    path.write_text(
        "\nhttps://github.com/example/one\n\nhttps://github.com/example/two.git\n",
        encoding="utf-8",
    )
    assert read_github_urls(path) == [
        "https://github.com/example/one",
        "https://github.com/example/two.git",
    ]
    path.write_text("https://github.com/example/one\nnot-a-url\n", encoding="utf-8")
    assert read_github_urls(path) == ["https://github.com/example/one"]


def test_read_github_urls_empty_file_means_no_clones(tmp_path):
    path = tmp_path / "github_urls.txt"
    path.write_text(" \n\n", encoding="utf-8")
    assert read_github_urls(path) == []


def test_download_github_skips_an_existing_checkout(tmp_path, monkeypatch):
    calls = []

    def fake_run(args, **kwargs):
        calls.append(args)
        Path(args[-1]).mkdir()
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr("ama_bot.retrieval.read.github.subprocess.run", fake_run)
    url = "https://github.com/example/project.git"
    assert repo_name(url) == "project"
    download_github([url], tmp_path)
    download_github([url], tmp_path)
    assert len(calls) == 1
    assert calls[0][:4] == ["git", "clone", "--depth", "1"]


def test_download_github_raises_when_clone_fails(tmp_path, monkeypatch):
    def fake_run(args, **kwargs):
        return subprocess.CompletedProcess(args, 1, "", "no such repo")

    monkeypatch.setattr("ama_bot.retrieval.read.github.subprocess.run", fake_run)
    with pytest.raises(RuntimeError, match="no such repo"):
        download_github(["https://github.com/example/missing.git"], tmp_path)


def test_read_local_paths_resolves_files_and_directories(tmp_path):
    root = tmp_path / "root"
    src = root / "pkg"
    src.mkdir(parents=True)
    readme = root / "README.md"
    readme.write_text("hello", encoding="utf-8")
    listing = tmp_path / "github_local.txt"
    listing.write_text("pkg\nREADME.md\n", encoding="utf-8")
    assert read_local_paths(listing, root) == [("pkg", src.resolve()), ("README.md", readme.resolve())]


def test_read_local_paths_missing_file_means_no_entries(tmp_path):
    assert read_local_paths(tmp_path / "missing.txt", tmp_path) == []


def test_read_local_paths_skips_a_missing_listed_path(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    (root / "README.md").write_text("hi", encoding="utf-8")
    listing = tmp_path / "github_local.txt"
    listing.write_text("gone\nREADME.md\n", encoding="utf-8")
    assert read_local_paths(listing, root) == [("README.md", (root / "README.md").resolve())]


def test_read_directory_returns_nothing_when_root_is_missing(tmp_path):
    assert read_directory(tmp_path / "missing") == []


def test_read_local_sources_prefixes_directory_paths(tmp_path):
    root = tmp_path / "root"
    docs = root / "docs"
    docs.mkdir(parents=True)
    (docs / "a.md").write_text("doc", encoding="utf-8")
    (root / "README.md").write_text("top", encoding="utf-8")
    listing = tmp_path / "github_local.txt"
    listing.write_text("docs\nREADME.md\n", encoding="utf-8")
    paths = [s.path for s in read_local_sources(listing, root)]
    assert paths == ["docs/a.md", "README.md"]


def test_read_directory_honors_skip_dirnames(tmp_path):
    root = tmp_path / "tree"
    root.mkdir()
    (root / "keep.md").write_text("a", encoding="utf-8")
    skip_me = root / "skip"
    skip_me.mkdir()
    (skip_me / "drop.md").write_text("b", encoding="utf-8")
    paths = [s.path for s in read_directory(root, skip_dirnames=frozenset({"skip"}))]
    assert paths == ["keep.md"]


