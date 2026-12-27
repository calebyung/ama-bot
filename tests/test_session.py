import pytest

from ama_bot.session import start_session

_URL = "https://github.com/example/project"


def _point_at_tmp(tmp_path, monkeypatch, *, sqlite_exists: bool):
    notes = tmp_path / "notes.md"
    notes.write_text("local notes", encoding="utf-8")
    db = tmp_path / "vector.sqlite"
    if sqlite_exists:
        db.write_bytes(b"")
    urls = tmp_path / "github_urls.txt"
    urls.write_text(_URL + "\n", encoding="utf-8")
    github = tmp_path / "github"
    monkeypatch.setattr("ama_bot.session.NOTES", notes)
    monkeypatch.setattr("ama_bot.session.VECTOR_DB", db)
    monkeypatch.setattr("ama_bot.session.GITHUB_URLS", urls)
    monkeypatch.setattr("ama_bot.session.GITHUB_DIR", github)
    monkeypatch.setattr("ama_bot.session.GITHUB_LOCAL", tmp_path / "github_local.txt")
    monkeypatch.setattr("ama_bot.session.RESUME", tmp_path / "resume.docx")
    monkeypatch.setattr("ama_bot.session.LINKEDIN", tmp_path / "linkedin.pdf")
    return db, github


def _forbid(label):
    def called(*_args, **_kwargs):
        raise AssertionError(label)

    return called


def test_skip_build_vector_db_raises_when_sqlite_is_missing(tmp_path, monkeypatch):
    db, _github = _point_at_tmp(tmp_path, monkeypatch, sqlite_exists=False)
    monkeypatch.setattr("ama_bot.session.download_github", lambda *_args, **_kwargs: None)
    monkeypatch.setattr("ama_bot.session.embed", _forbid("embed"))
    monkeypatch.setattr("ama_bot.session.sync_corpus", _forbid("sync"))
    with pytest.raises(FileNotFoundError) as raised:
        start_session(skip_build_vector_db=True)
    assert str(db) in str(raised.value)


def test_skip_build_vector_db_still_downloads_github(tmp_path, monkeypatch):
    _db, github = _point_at_tmp(tmp_path, monkeypatch, sqlite_exists=True)
    downloaded = []

    def download(urls, destination):
        downloaded.append((list(urls), destination))

    monkeypatch.setattr("ama_bot.session.download_github", download)
    monkeypatch.setattr("ama_bot.session.embed", _forbid("embed"))
    monkeypatch.setattr("ama_bot.session.sync_corpus", _forbid("sync"))
    session = start_session(skip_build_vector_db=True)
    assert session.notes == "local notes"
    assert downloaded == [([_URL], github)]
