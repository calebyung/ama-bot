"""Turn résumé, LinkedIn, local paths, and a GitHub tree into plain text.

read_directory skips SKIP_DIRS and LOCKFILES, ignores undecodable files, and
stores paths relative to the directory it walks. Notebooks flatten cell source
and text outputs, not images.
"""

import json
import os
from dataclasses import dataclass
from pathlib import Path

import pymupdf
from docx import Document
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph

from ama_bot.protocols import (
    LOCKFILES,
    NOTEBOOK_SUFFIX,
    OFFICE_SUFFIXES,
    SKIP_DIRS,
    TEXT_SUFFIXES,
)
from ama_bot.retrieval.read.github import read_local_paths
from ama_bot.retrieval.read.notebook import notebook_text

_READ_ERRORS = (
    KeyError,
    OSError,
    TypeError,
    UnicodeDecodeError,
    ValueError,
    json.JSONDecodeError,
)


@dataclass(frozen=True)
class SourceText:
    path: str
    text: str


def read_source(path: Path) -> SourceText | None:
    if not path.is_file():
        return None
    text = _optional_text(path)
    if text is None:
        return None
    return SourceText(path.as_posix(), text)


def read_directory(root: Path, *, skip_dirnames: frozenset[str] = frozenset()) -> list[SourceText]:
    if not root.is_dir():
        return []
    sources: list[SourceText] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [
            name for name in dirnames if name not in SKIP_DIRS and name not in skip_dirnames
        ]
        for name in filenames:
            suffix = Path(name).suffix.lower()
            if name in LOCKFILES or suffix not in TEXT_SUFFIXES:
                continue
            file_path = Path(dirpath) / name
            text = _optional_text(file_path)
            if text is None:
                continue
            relative = file_path.relative_to(root).as_posix()
            sources.append(SourceText(relative, text))
    return sources


def read_local_sources(listing: Path, repo_root: Path) -> list[SourceText]:
    sources: list[SourceText] = []
    for relative, resolved in read_local_paths(listing, repo_root):
        prefix = Path(relative).as_posix()
        if resolved.is_file():
            parsed = read_source(resolved)
            if parsed is not None:
                sources.append(SourceText(prefix, parsed.text))
            continue
        if not resolved.is_dir():
            continue
        for item in read_directory(resolved):
            sources.append(SourceText(f"{prefix}/{item.path}", item.text))
    return sources


def _optional_text(path: Path) -> str | None:
    try:
        text = _source_text(path)
    except _READ_ERRORS:
        return None
    if text.strip() == "":
        return None
    return text


def _source_text(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == NOTEBOOK_SUFFIX:
        return notebook_text(path.read_text(encoding="utf-8"))
    if suffix in TEXT_SUFFIXES:
        return path.read_text(encoding="utf-8")
    if suffix == ".docx":
        return _docx_text(path)
    if suffix == ".pdf":
        return _pdf_text(path)
    allowed = ", ".join((*TEXT_SUFFIXES, *OFFICE_SUFFIXES))
    raise ValueError(f"unsupported suffix {suffix}; expected one of {allowed}")


def _docx_text(path: Path) -> str:
    document = Document(path)
    lines: list[str] = []
    for child in document.element.body.iterchildren():
        if child.tag == qn("w:p"):
            text = Paragraph(child, document).text
            if text != "":
                lines.append(text)
        elif child.tag == qn("w:tbl"):
            table = Table(child, document)
            for row in table.rows:
                lines.append("\t".join(cell.text for cell in row.cells))
    return "\n".join(lines)


def _pdf_text(path: Path) -> str:
    document = pymupdf.open(path)
    try:
        pages = [page.get_text("text", sort=True).strip("\n") for page in document]
    finally:
        document.close()
    return "\n\n".join(pages)