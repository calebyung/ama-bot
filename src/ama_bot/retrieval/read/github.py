"""Sync context/github/ from shallow clones and list local corpus roots.

``github_urls.txt`` lines are cloned when missing under ``context/github/``.
``github_local.txt`` lines are repo-relative files or directories to embed at
corpus build time (not copied). Existing clone directories are left alone.
"""

import logging
import subprocess
from pathlib import Path
from urllib.parse import urlsplit

logger = logging.getLogger(__name__)

_URL_SCHEMES = frozenset({"http", "https"})


def repo_name(url: str) -> str:
    if not isinstance(url, str) or url.strip() == "":
        raise ValueError("a GitHub url is empty")
    name = url.rstrip("/").split("/")[-1]
    if name.endswith(".git"):
        name = name[: -len(".git")]
    if name == "":
        raise ValueError(f"cannot name a repository from {url}")
    return name


def validate_github_url(url: str) -> None:
    parsed = urlsplit(url)
    parts = [part for part in parsed.path.split("/") if part != ""]
    one_token = len(url.split()) == 1
    has_host = parsed.scheme in _URL_SCHEMES and parsed.netloc != ""
    if not one_token or not has_host or len(parts) < 2:
        raise ValueError(f"not a usable GitHub url: {url}")
    repo_name(url)


def read_github_urls(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    urls: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if line == "" or line.startswith("#"):
            continue
        try:
            validate_github_url(line)
        except ValueError:
            logger.warning("github url skip line=%s", line)
            continue
        urls.append(line)
    return urls


def read_local_paths(path: Path, repo_root: Path) -> list[tuple[str, Path]]:
    if not path.is_file():
        return []
    root = repo_root.resolve()
    entries: list[tuple[str, Path]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line == "" or line.startswith("#"):
            continue
        resolved = (root / line).resolve()
        if not resolved.exists():
            logger.warning("local corpus skip missing path=%s", line)
            continue
        entries.append((line, resolved))
    return entries


def download_github(urls: list[str], github_dir: Path) -> None:
    github_dir.mkdir(parents=True, exist_ok=True)
    for url in urls:
        destination = github_dir / repo_name(url)
        if destination.is_dir():
            logger.info("github skip url=%s destination=%s", url, destination)
            continue
        if destination.exists():
            logger.error("github destination is not a directory path=%s", destination)
            raise FileExistsError(f"GitHub destination is not a directory: {destination}")
        logger.info("github clone url=%s destination=%s", url, destination)
        result = subprocess.run(
            ["git", "clone", "--depth", "1", url, str(destination)],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            detail = result.stderr.strip() or result.stdout.strip()
            logger.error("github clone failed url=%s destination=%s", url, destination)
            raise RuntimeError(f"git clone failed for {url}: {detail}")