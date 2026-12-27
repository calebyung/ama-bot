import pytest

from ama_bot.retrieval.chunk import chunk_text


def test_short_file_is_one_verbatim_chunk():
    text = "  short file  "
    assert chunk_text(text, window=1200, overlap=200) == [text]


def test_windows_are_verbatim_and_the_tail_is_partial():
    text = "abcdefghijklmnopqrstuvwxy"
    slices = chunk_text(text, window=10, overlap=2)
    assert slices == ["abcdefghij", "ijklmnopqr", "qrstuvwxy"]
    assert "".join(slices) != text
    assert text[16:] == slices[-1]


def test_empty_text_raises():
    with pytest.raises(ValueError):
        chunk_text("   ")
