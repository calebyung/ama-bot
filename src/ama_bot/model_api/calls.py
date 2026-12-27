"""External model I/O: OpenAI for complete/embed, TypeSafe Jev for choose and score.

choose, score, and score_and_choose go through _post with a JSON state dict the
graph constructs. complete and embed use OPENAI_* env vars; Jev uses
TYPESAFE_API_KEY. load_repo_env reads repo-root .env without overwriting set vars.
"""

import logging
import os
from pathlib import Path

from openai import OpenAI
from typesafe_sdk import Choice, Noul, TypeSafeClient

from ama_bot.protocols import (
    COMPLETE_MODEL,
    EMBED_BATCH,
    EMBED_DIMENSIONS,
    EMBED_MODEL,
    SYSTEM_ONE_MODEL,
    ChoiceQuestion,
    ChoiceResult,
    NoulQuestion,
    embed_model_key,
)

_ROOT = Path(__file__).resolve().parents[3]
logger = logging.getLogger(__name__)


def load_env_file(path: Path) -> None:
    if not path.is_file():
        return
    for line in path.read_text().splitlines():
        if line == "" or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


def load_repo_env() -> None:
    load_env_file(_ROOT / ".env")


def model_key() -> str:
    load_repo_env()
    return embed_model_key(os.environ.get("EMBED_MODEL", EMBED_MODEL))


def choose(state: dict, question: ChoiceQuestion) -> ChoiceResult:
    logger.info("call choose model=%s question=%s", SYSTEM_ONE_MODEL, question.id)
    try:
        _, chosen = _post(state, [], question)
    except Exception as exc:
        logger.error("call choose failed model=%s error=%s", SYSTEM_ONE_MODEL, type(exc).__name__)
        raise
    if chosen is None:
        logger.error("call choose failed model=%s error=ValueError", SYSTEM_ONE_MODEL)
        raise ValueError("choose returned no choice")
    logger.info("call choose returned label=%s", chosen.label)
    return chosen


def score(state: dict, questions: list[NoulQuestion]) -> list[float]:
    logger.info("call score model=%s questions=%s", SYSTEM_ONE_MODEL, len(questions))
    if questions == []:
        logger.info("call score returned count=0")
        return []
    try:
        probabilities, _ = _post(state, questions, None)
    except Exception as exc:
        logger.error("call score failed model=%s error=%s", SYSTEM_ONE_MODEL, type(exc).__name__)
        raise
    logger.info("call score returned count=%s", len(probabilities))
    return probabilities


def score_and_choose(state: dict, noul: NoulQuestion, question: ChoiceQuestion) -> tuple[float, ChoiceResult]:
    logger.info("call score_and_choose model=%s question=%s", SYSTEM_ONE_MODEL, question.id)
    try:
        probabilities, chosen = _post(state, [noul], question)
    except Exception as exc:
        logger.error("call score_and_choose failed model=%s error=%s", SYSTEM_ONE_MODEL, type(exc).__name__)
        raise
    if chosen is None:
        logger.error("call score_and_choose failed model=%s error=ValueError", SYSTEM_ONE_MODEL)
        raise ValueError("choose returned no choice")
    logger.info("call score_and_choose returned label=%s", chosen.label)
    return probabilities[0], chosen


def complete(prompt: str) -> str:
    load_repo_env()
    model = os.environ.get("COMPLETE_MODEL", COMPLETE_MODEL)
    logger.info("call complete model=%s prompt_chars=%s", model, len(prompt))
    try:
        client = OpenAI(api_key=_required("OPENAI_API_KEY"), base_url=_required("OPENAI_BASE_URL"))
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
        )
        text = response.choices[0].message.content
    except Exception as exc:
        logger.error("call complete failed model=%s error=%s", model, type(exc).__name__)
        raise
    if not isinstance(text, str) or text.strip() == "":
        logger.error("call complete failed model=%s error=ValueError", model)
        raise ValueError("complete returned empty text")
    logger.info("call complete returned chars=%s", len(text))
    return text


def embed(texts: list[str]) -> list[list[float]]:
    if texts == []:
        logger.info("call embed batch=0")
        return []
    load_repo_env()
    model = os.environ.get("EMBED_MODEL", EMBED_MODEL)
    logger.info("call embed model=%s batch=%s", model, len(texts))
    try:
        client = OpenAI(api_key=_required("OPENAI_API_KEY"), base_url=_required("OPENAI_BASE_URL"))
        vectors: list[list[float]] = []
        for start in range(0, len(texts), EMBED_BATCH):
            batch = texts[start : start + EMBED_BATCH]
            response = client.embeddings.create(model=model, input=batch, dimensions=EMBED_DIMENSIONS)
            ordered = sorted(response.data, key=lambda item: item.index)
            vectors.extend(list(item.embedding) for item in ordered)
    except Exception as exc:
        logger.error("call embed failed model=%s error=%s", model, type(exc).__name__)
        raise
    if len(vectors) != len(texts):
        logger.error("call embed failed model=%s error=ValueError", model)
        raise ValueError("embed returned the wrong number of vectors")
    logger.info("call embed returned vectors=%s", len(vectors))
    return vectors


def _post(
    state: dict,
    nouls: list[NoulQuestion],
    choice: ChoiceQuestion | None,
) -> tuple[list[float], ChoiceResult | None]:
    """One system_one call: parallel Noul probabilities and optional Choice."""
    load_repo_env()
    questions: dict = {}
    for noul in nouls:
        questions[noul.id] = Noul(instructions=noul.statement)
    if choice is not None:
        questions[choice.id] = Choice(instructions=choice.instructions, criteria=dict(choice.criteria))
    if questions == {}:
        raise ValueError("a Jev request needs a question")
    client = TypeSafeClient(api_key=_required("TYPESAFE_API_KEY"), model=SYSTEM_ONE_MODEL)
    response = client.system_one(state=state, questions=questions, model=SYSTEM_ONE_MODEL)
    probabilities = []
    for noul in nouls:
        answer = response.nouls[noul.id]
        probabilities.append(float(answer.noul))
    chosen = None
    if choice is not None:
        answer = response.choices[choice.id]
        if answer.choice not in choice.criteria:
            raise ValueError(f"unknown choice: {answer.choice}")
        chosen = ChoiceResult(answer.choice, {label: float(prob) for label, prob in answer.probabilities.items()})
    return probabilities, chosen


def _required(name: str) -> str:
    value = os.environ.get(name, "")
    if value == "":
        raise RuntimeError(f"missing {name}")
    return value
