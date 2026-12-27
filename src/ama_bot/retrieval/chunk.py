"""Split one source text into overlapping verbatim character windows.

seq_id in the vector DB is 1-based index into the list returned here.
"""

from ama_bot.protocols import OVERLAP, WINDOW


def chunk_text(text: str, window: int = WINDOW, overlap: int = OVERLAP) -> list[str]:
    if not isinstance(text, str):
        raise TypeError("source text must be a string")
    if text.strip() == "":
        raise ValueError("source text is empty")
    if window < 1:
        raise ValueError("window must be at least 1")
    if overlap < 0 or overlap >= window:
        raise ValueError("overlap must be smaller than the window")
    if len(text) <= window:
        return [text]
    step = window - overlap
    slices: list[str] = []
    start = 0
    while start < len(text):
        slices.append(text[start : start + window])
        if start + window >= len(text):
            break
        start += step
    return slices
