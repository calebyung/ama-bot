"""Flatten Jupyter notebooks to embeddable plain text."""

import json

from ama_bot.protocols import NOTEBOOK_TEXT_MIMES

_DATA_OUTPUTS = frozenset({"display_data", "execute_result", "update_display_data"})


def notebook_text(raw: str) -> str:
    document = json.loads(raw)
    if not isinstance(document, dict):
        return ""
    cells = document.get("cells")
    if not isinstance(cells, list):
        return ""
    pieces: list[str] = []
    for cell in cells:
        if isinstance(cell, dict):
            pieces.extend(_cell_pieces(cell))
    return "\n".join(piece for piece in pieces if piece != "")


def _cell_pieces(cell: dict) -> list[str]:
    pieces: list[str] = []
    source = _lines(cell.get("source"))
    if source != "":
        pieces.append(source)
    outputs = cell.get("outputs")
    if not isinstance(outputs, list):
        return pieces
    for output in outputs:
        text = _output_text(output)
        if text != "":
            pieces.append(text)
    return pieces


def _output_text(output: object) -> str:
    if not isinstance(output, dict):
        return ""
    kind = output.get("output_type")
    if kind == "stream":
        return _lines(output.get("text"))
    if kind not in _DATA_OUTPUTS:
        return ""
    data = output.get("data")
    if not isinstance(data, dict):
        return ""
    chunks: list[str] = []
    for key, payload in data.items():
        if not isinstance(key, str):
            continue
        mime = key.split(";", 1)[0].strip().lower()
        if mime not in NOTEBOOK_TEXT_MIMES:
            continue
        text = _lines(payload)
        if text != "":
            chunks.append(text)
    return "\n".join(chunks)


def _lines(value: object) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "".join(line for line in value if isinstance(line, str))
    return ""