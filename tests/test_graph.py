import ama_bot.protocols as protocols
from ama_bot.graph import build_graph
from ama_bot.state import build_state
from ama_bot.protocols import EXCEPTION_TEXT, IRRELEVANT_TEXT, ChoiceResult


def _chunk(path, seq_id, text):
    return {"path": path, "seq_id": seq_id, "text": text}


def _run(state, labels, *, pool, score_values=None, draft_text="the new draft", paired=None):
    choose_calls = []
    score_calls = []
    paired_calls = []
    embed_calls = []
    complete_calls = []
    query_calls = []
    labels = list(labels)
    paired = list(paired or [])

    def choose(payload, question):
        choose_calls.append((question.id, payload))
        label = labels.pop(0)
        return ChoiceResult(label, {label: 1.0})

    def score(payload, questions):
        score_calls.append((payload, questions))
        if callable(score_values):
            return score_values(questions)
        if score_values is not None and len(score_values) == len(questions):
            return list(score_values)
        return [0.5] * len(questions)

    def score_and_choose(payload, noul, question):
        paired_calls.append((payload, noul, question))
        probability, label = paired.pop(0)
        return probability, ChoiceResult(label, {label: 1.0})

    def complete(prompt):
        complete_calls.append(prompt)
        return draft_text

    def embed(texts):
        embed_calls.append(list(texts))
        return [[1.0, 0.0] for _text in texts]

    def query(vector, k, exclude):
        query_calls.append((k, set(exclude)))
        available = [chunk for chunk in pool if (chunk["path"], chunk["seq_id"]) not in exclude]
        return available[:k]

    graph = build_graph(choose, score, complete, embed, query, score_and_choose)
    final = graph.invoke(state)
    return {
        "final": final,
        "choose": choose_calls,
        "score": score_calls,
        "paired": paired_calls,
        "embed": embed_calls,
        "complete": complete_calls,
        "query": query_calls,
    }


def _state():
    return build_state([{"speaker": "user", "text": "What did you ship?"}], "notes")


def test_irrelevant_stops_without_a_visit():
    result = _run(_state(), ["irrelevant"], pool=[])
    final = result["final"]
    assert final["outgoing"] == IRRELEVANT_TEXT
    assert final["terminal"] == "irrelevant"
    assert final["trace"]["path"] == ["entry"]
    assert final["visit_count"] == 0
    assert result["embed"] == []
    assert result["score"] == []
    assert result["query"] == []


def test_reply_sends_the_draft_just_judged():
    state = _state()
    state["drafts"] = [{"text": "older and higher", "score": 0.99}]
    pool = [_chunk("resume.txt", 1, "shipped the bot")]
    result = _run(state, ["relevant", "draft"], pool=pool, draft_text="current draft", paired=[(0.1, "reply")])
    final = result["final"]
    assert final["outgoing"] == "current draft"
    assert final["terminal"] == "reply"
    assert final["trace"]["path"] == ["entry", "search", "draft", "reply"]
    assert len(result["embed"]) == 1
    assert result["query"][0][0] == protocols.K
    assert "score" not in result["choose"][1][1]
    assert set(result["choose"][1][1]) == {"dialogue", "excerpts", "notes"}
    assert "score" not in result["choose"][1][1]["excerpts"][0]
    assert "draft" in result["paired"][0][0]
    assert "probability" not in result["paired"][0][0]
    assert result["paired"][0][0]["draft"] == "current draft"
    assert "older and higher" in result["complete"][0]
    assert final["trace"]["searches"][0]["chunks"][0]["score"] == 0.5
    assert final["trace"]["drafts"][-1] == {"text": "current draft", "score": 0.1}


def test_draft_cap_sends_the_higher_scored_draft():
    state = _state()
    state["visit_count"] = 2
    state["drafts"] = [{"text": "stronger earlier", "score": 0.9}]
    result = _run(
        state,
        ["relevant", "draft"],
        pool=[_chunk("resume.txt", 1, "one")],
        draft_text="weaker later",
        score_values=lambda questions: [0.2 if questions[0].id == "draft" else 0.5],
    )
    assert result["paired"] == []
    assert result["final"]["outgoing"] == "stronger earlier"
    assert result["final"]["terminal"] == "reply"


def test_draft_cap_scores_without_a_choice_and_keeps_the_later_tie():
    state = _state()
    state["visit_count"] = 2
    state["drafts"] = [{"text": "earlier", "score": 0.5}]
    pool = [_chunk("resume.txt", 1, "one")]
    result = _run(state, ["relevant", "draft"], pool=pool, draft_text="later", score_values=[0.5])
    final = result["final"]
    assert result["paired"] == []
    assert final["outgoing"] == "later"
    assert final["terminal"] == "reply"
    assert final["visit_count"] == 4
    assert final["trace"]["path"] == ["entry", "search", "draft", "reply"]


def test_search_cap_without_a_scored_draft_ends_in_exception():
    state = _state()
    state["visit_count"] = 3
    result = _run(state, ["relevant"], pool=[_chunk("resume.txt", 1, "one")])
    final = result["final"]
    assert len(result["choose"]) == 1
    assert result["paired"] == []
    assert result["complete"] == []
    assert final["outgoing"] == EXCEPTION_TEXT
    assert final["terminal"] == "exception"
    assert final["trace"]["path"] == ["entry", "search", "exception"]


def test_second_search_excludes_seen_chunks_and_accumulates(monkeypatch):
    monkeypatch.setattr(protocols, "K", 1)
    monkeypatch.setattr(protocols, "R", 1)
    pool = [_chunk("a.py", 1, "first page"), _chunk("b.py", 1, "second page")]
    result = _run(
        _state(),
        ["relevant", "search", "draft"],
        pool=pool,
        draft_text="combined",
        paired=[(0.8, "reply")],
    )
    final = result["final"]
    assert result["query"][1][1] == {("a.py", 1)}
    assert [excerpt["path"] for excerpt in final["excerpts"]] == ["a.py", "b.py"]
    assert len(result["embed"]) == 1
    assert final["outgoing"] == "combined"


def test_no_unseen_chunks_skips_the_choice_and_uses_exception():
    result = _run(_state(), ["relevant"], pool=[])
    final = result["final"]
    assert len(result["choose"]) == 1
    assert result["score"] == []
    assert final["terminal"] == "exception"
    assert final["trace"]["searches"] == [{"chunks": []}]
    assert final["outgoing"] == EXCEPTION_TEXT
