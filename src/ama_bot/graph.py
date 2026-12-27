"""LangGraph AMA turn: retrieve, draft, and exit.

Flow each user message:
  entry → (irrelevant ends) or search ⇄ draft → reply or exception

The graph only updates State and sets next_node. Jev (choose/score) and
OpenAI (embed/complete) are injected so tests can swap them out.

visit_count counts search and draft steps. At VISIT_CAP, or when search
returns no new chunks, search goes to reply if a scored draft exists, else
exception. Draft at the cap scores the current text and always goes to reply.
"""

import logging
from collections.abc import Callable
from pathlib import Path

from langgraph.graph import END, START, StateGraph

from ama_bot.retrieval.reranker import reranker
from ama_bot.state import Draft, Excerpt, ScoredExcerpt, State, Trace
from ama_bot.protocols import (
    DRAFT_CRITERIA,
    DRAFT_NOUL,
    EXCEPTION_TEXT,
    INTENT_CRITERIA,
    IRRELEVANT_TEXT,
    SEARCH_CRITERIA,
    ChoiceQuestion,
    ChoiceResult,
    NoulQuestion,
    validate_draft_next,
    validate_intent,
    validate_search_next,
)
from ama_bot import protocols

Choose = Callable[[dict, ChoiceQuestion], ChoiceResult]
Score = Callable[[dict, list[NoulQuestion]], list[float]]
ScoreAndChoose = Callable[[dict, NoulQuestion, ChoiceQuestion], tuple[float, ChoiceResult]]
Complete = Callable[[str], str]
Embed = Callable[[list[str]], list[list[float]]]
Query = Callable[[list[float], int, set[tuple[str, int]]], list[Excerpt]]

logger = logging.getLogger(__name__)


def build_graph(
    choose: Choose,
    score: Score,
    complete: Complete,
    embed: Embed,
    query_chunks: Query,
    score_and_choose: ScoreAndChoose,
):
    """Wire nodes and conditional edges; return a compiled LangGraph runnable."""

    def entry(state: State) -> dict:
        """Classify the latest user message as in-scope or irrelevant."""
        logger.info("node entered node=entry")
        trace = _copy_trace(state["trace"])
        trace["path"] = [*trace["path"], "entry"]
        question = ChoiceQuestion(
            "intent",
            "Should the bot open the profile AMA pipeline and try to answer from public materials?",
            INTENT_CRITERIA,
        )
        decision = choose({"dialogue": state["dialogue"]}, question)
        logger.info("choice node=entry label=%s", decision.label)
        validate_intent(decision.label)
        trace["choices"] = [*trace["choices"], _choice_record("entry", decision)]
        if decision.label == "irrelevant":
            return {"trace": trace, "outgoing": IRRELEVANT_TEXT, "terminal": "irrelevant", "next_node": "end"}
        return {"trace": trace, "next_node": "search"}

    def search(state: State) -> dict:
        """Embed the question, pull K chunks, rerank to R, then choose next step."""
        logger.info("node entered node=search")
        trace = _copy_trace(state["trace"])
        trace["path"] = [*trace["path"], "search"]
        latest = state["dialogue"][-1]["text"]
        vector = state["question_vector"]
        # Reuse the embedding from the first search in this turn.
        if vector is None:
            vector = embed([latest])[0]
        seen = {(item[0], int(item[1])) for item in state["seen"]}
        chunks = query_chunks(vector, protocols.K, seen)
        visit_count = state["visit_count"] + 1
        seen_list = [list(item) for item in seen]
        for chunk in chunks:
            key = [chunk["path"], chunk["seq_id"]]
            if (chunk["path"], chunk["seq_id"]) not in seen:
                seen_list.append(key)
                seen.add((chunk["path"], chunk["seq_id"]))
        # No new chunks: skip Jev. Reply if a scored draft exists, else exception.
        if chunks == []:
            trace["searches"] = [*trace["searches"], {"chunks": []}]
            update = _finish_without_choice(state, trace, vector, seen_list, visit_count, state["excerpts"])
            logger.info("route node=search next=%s visit_count=%s", update["next_node"], visit_count)
            return update
        def score_pool(questions: list[NoulQuestion]) -> list[float]:
            payload = {
                "question": latest,
                "chunks": [
                    {"id": question.id, "path": chunk["path"], "seq_id": chunk["seq_id"], "text": chunk["text"]}
                    for question, chunk in zip(questions, chunks, strict=True)
                ],
            }
            return score(payload, questions)

        # One Jev score call for the full pool; keep top R by probability.
        ranked, probabilities = reranker(chunks, score_pool, protocols.R)
        trace["searches"] = [
            *trace["searches"],
            {"chunks": [_scored(chunk, probabilities[index]) for index, chunk in enumerate(chunks)]},
        ]
        excerpts = _accumulate(state["excerpts"], ranked)
        update = {
            "trace": trace,
            "question_vector": vector,
            "seen": seen_list,
            "excerpts": excerpts,
            "visit_count": visit_count,
        }
        if visit_count >= protocols.VISIT_CAP:
            routed = _cap_route(state["drafts"])
            logger.info("route node=search next=%s visit_count=%s", routed["next_node"], visit_count)
            return {**update, **routed}
        decision = choose(_search_state(state, excerpts), _search_question())
        logger.info("choice node=search label=%s visit_count=%s", decision.label, visit_count)
        validate_search_next(decision.label)
        trace["choices"] = [*trace["choices"], _choice_record("search", decision)]
        update["trace"] = trace
        update["next_node"] = decision.label
        return update

    def draft(state: State) -> dict:
        """Complete a reply draft, score quality, and choose rewrite / search / send."""
        logger.info("node entered node=draft")
        trace = _copy_trace(state["trace"])
        trace["path"] = [*trace["path"], "draft"]
        text = complete(_draft_prompt(state))
        drafts: list[Draft] = [*state["drafts"], {"text": text, "score": None}]
        visit_count = state["visit_count"] + 1
        noul = NoulQuestion("draft", DRAFT_NOUL)
        draft_state = _draft_state(state, text)
        # At cap, score only—no routing choice—then send the best scored draft.
        if visit_count >= protocols.VISIT_CAP:
            probability = score(draft_state, [noul])[0]
            drafts[-1]["score"] = probability
            trace["drafts"] = [*drafts]
            logger.info("route node=draft next=reply visit_count=%s", visit_count)
            return {
                "trace": trace,
                "drafts": drafts,
                "visit_count": visit_count,
                "outgoing": _winning_text(drafts),
                "next_node": "reply",
            }
        probability, decision = score_and_choose(draft_state, noul, _draft_question())
        logger.info("choice node=draft label=%s visit_count=%s", decision.label, visit_count)
        validate_draft_next(decision.label)
        drafts[-1]["score"] = probability
        trace["drafts"] = [*drafts]
        trace["choices"] = [*trace["choices"], _choice_record("draft", decision)]
        update = {"trace": trace, "drafts": drafts, "visit_count": visit_count}
        if decision.label == "reply":
            return {**update, "outgoing": text, "next_node": "reply"}
        return {**update, "next_node": decision.label}

    def reply(state: State) -> dict:
        """Terminal success: copy outgoing text and mark terminal=reply."""
        logger.info("node entered node=reply")
        trace = _copy_trace(state["trace"])
        trace["path"] = [*trace["path"], "reply"]
        return {"trace": trace, "terminal": "reply", "outgoing": state["outgoing"], "next_node": "end"}

    def exception(state: State) -> dict:
        """Terminal failure: fixed sentence when the graph cannot answer."""
        logger.info("node entered node=exception")
        trace = _copy_trace(state["trace"])
        trace["path"] = [*trace["path"], "exception"]
        return {"trace": trace, "terminal": "exception", "outgoing": EXCEPTION_TEXT, "next_node": "end"}

    graph = StateGraph(State)
    graph.add_node("entry", entry)
    graph.add_node("search", search)
    graph.add_node("draft", draft)
    graph.add_node("reply", reply)
    graph.add_node("exception", exception)
    graph.add_edge(START, "entry")
    # next_node on State is the routing key; "end" maps to LangGraph END.
    routes = {"search": "search", "draft": "draft", "reply": "reply", "exception": "exception", "end": END}
    for name in ("entry", "search", "draft"):
        graph.add_conditional_edges(name, lambda state: state["next_node"], routes)
    graph.add_edge("reply", END)
    graph.add_edge("exception", END)
    return graph.compile()


def _finish_without_choice(
    state: State,
    trace: Trace,
    vector: list[float],
    seen_list: list[list[str | int]],
    visit_count: int,
    excerpts: list[Excerpt],
) -> dict:
    update = {
        "trace": trace,
        "question_vector": vector,
        "seen": seen_list,
        "excerpts": excerpts,
        "visit_count": visit_count,
    }
    return {**update, **_cap_route(state["drafts"])}


def _cap_route(drafts: list[Draft]) -> dict:
    """Reply with the best scored draft when one exists; otherwise exception."""
    if any(draft["score"] is not None for draft in drafts):
        return {"outgoing": _winning_text(drafts), "next_node": "reply"}
    return {"next_node": "exception"}


def _winning_text(drafts: list[Draft]) -> str:
    """Highest draft score wins; ties break toward the later draft."""
    scored = [(index, draft) for index, draft in enumerate(drafts) if draft["score"] is not None]
    if scored == []:
        raise ValueError("no scored draft")
    _, draft = max(scored, key=lambda item: (item[1]["score"], item[0]))
    return draft["text"]


def _accumulate(excerpts: list[Excerpt], ranked: list[tuple[Excerpt, float]]) -> list[Excerpt]:
    """Append newly ranked chunks; dedupe by (path, seq_id)."""
    kept = {(excerpt["path"], excerpt["seq_id"]) for excerpt in excerpts}
    accumulated = [*excerpts]
    for excerpt, _score in ranked:
        key = (excerpt["path"], excerpt["seq_id"])
        if key in kept:
            continue
        kept.add(key)
        accumulated.append({"path": excerpt["path"], "seq_id": excerpt["seq_id"], "text": excerpt["text"]})
    return accumulated


def _scored(chunk: Excerpt, score: float) -> ScoredExcerpt:
    return {"path": chunk["path"], "seq_id": chunk["seq_id"], "text": chunk["text"], "score": score}


def _search_question() -> ChoiceQuestion:
    return ChoiceQuestion("search-next", "What should happen next?", SEARCH_CRITERIA)


def _draft_question() -> ChoiceQuestion:
    return ChoiceQuestion("draft-next", "What should happen next?", DRAFT_CRITERIA)


def _search_state(state: State, excerpts: list[Excerpt]) -> dict:
    return {"dialogue": state["dialogue"], "excerpts": excerpts, "notes": state["notes"]}


def _draft_state(state: State, text: str) -> dict:
    return {
        "dialogue": state["dialogue"],
        "excerpts": state["excerpts"],
        "notes": state["notes"],
        "draft": text,
    }


def _read_agents_instructions() -> str:
    path = Path(__file__).parent / "agents_instructions.md"
    if not path.is_file():
        raise ValueError(f"missing agents instructions: {path}")
    raw = path.read_text(encoding="utf-8")
    text = raw.removesuffix("\n")
    if text.strip() == "":
        raise ValueError("agents instructions are empty")
    return text


def _draft_prompt(state: State) -> str:
    """Assemble the completion prompt: system instructions plus turn context."""
    instructions = _read_agents_instructions()
    excerpts = "\n\n".join(f"[{excerpt['path']}]\n{excerpt['text']}" for excerpt in state["excerpts"])
    dialogue = "\n".join(f"{turn['speaker']}: {turn['text']}" for turn in state["dialogue"])
    earlier = "\n\n".join(f"{index}. {draft['text']}" for index, draft in enumerate(state["drafts"], start=1))
    if earlier == "":
        earlier = "(none)"
    return (
        f"{instructions}\n\n"
        f"Notes:\n{state['notes']}\n\n"
        f"Excerpts:\n{excerpts}\n\n"
        f"Dialogue:\n{dialogue}\n\n"
        f"Earlier drafts this turn:\n{earlier}"
    )


def _choice_record(node: str, decision: ChoiceResult) -> dict:
    return {"node": node, "label": decision.label, "probabilities": decision.probabilities}


def _copy_trace(trace: Trace) -> Trace:
    return {
        "path": [*trace["path"]],
        "choices": [*trace["choices"]],
        "searches": [*trace["searches"]],
        "drafts": [*trace["drafts"]],
    }
