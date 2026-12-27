import pytest

from ama_bot.evals.metrics import summarize_cases, summarize_stability, validate_cases
from ama_bot.protocols import JUDGE_SCORING_IDS


def _judge(**overrides: float) -> dict[str, float]:
    scores = {scoring_id: 0.5 for scoring_id in JUDGE_SCORING_IDS}
    scores.update(overrides)
    return scores


def _record(theme_id, variant_id, expected, predicted, latency, path, judge=None):
    return {
        "theme_id": theme_id,
        "variant_id": variant_id,
        "query": "",
        "reference_text": [],
        "generated_text": "",
        "expected_terminal": expected,
        "predicted_terminal": predicted,
        "latency_ms": latency,
        "path": path,
        "judge": judge,
    }


def test_summary_scopes_the_judge_and_counts_terminals():
    records = [
        _record(
            "001-projects",
            "001",
            "reply",
            "reply",
            10,
            ["entry", "search", "draft", "reply"],
            _judge(query_relevance=0.8),
        ),
        _record("001-projects", "002", "reply", "exception", 20, ["entry", "search", "exception"], None),
        _record("002-math", "001", "irrelevant", "irrelevant", 30, ["entry"], None),
        _record(
            "003-education",
            "001",
            "reply",
            "reply",
            40,
            ["entry", "search", "draft", "reply"],
            _judge(query_relevance=0.8),
        ),
    ]
    summary = summarize_cases(records)
    assert summary["terminal_accuracy"] == 0.75
    assert summary["query_relevance_mean"] == 0.8
    assert summary["query_relevance_n"] == 2
    assert summary["tone_mean"] == 0.5
    assert summary["cases"][1]["judge"] is None
    assert summary["cases"][1]["visit_count"] == 1
    assert summary["cases"][0]["visit_count"] == 2
    assert summary["cases"][0]["theme_id"] == "001-projects"
    assert summary["cases"][0]["variant_id"] == "001"
    assert summary["latency_p50_ms"] == 25
    assert summary["latency_p95_ms"] == pytest.approx(38.5)


def test_reply_without_a_judge_raises():
    records = [_record("001-projects", "001", "reply", "reply", 10, ["entry", "reply"], None)]
    with pytest.raises(ValueError):
        summarize_cases(records)


def test_reply_with_incomplete_judge_raises():
    records = [
        _record("001-projects", "001", "reply", "reply", 10, ["entry", "reply"], {"query_relevance": 0.9}),
    ]
    with pytest.raises(ValueError, match="judge missing"):
        summarize_cases(records)


def test_one_vs_rest_precision_recall_for_routing_terminals():
    records = [
        _record("002-math", "001", "irrelevant", "irrelevant", 10, ["entry"], None),
        _record("002-math", "002", "irrelevant", "reply", 12, ["entry", "reply"], None),
        _record("003-education", "001", "reply", "irrelevant", 14, ["entry"], None),
        _record("010-career-direction", "001", "exception", "exception", 16, ["entry", "exception"], None),
        _record("010-career-direction", "002", "exception", "reply", 18, ["entry", "reply"], None),
        _record("001-projects", "001", "reply", "exception", 20, ["entry", "exception"], None),
    ]
    summary = summarize_cases(records)
    assert summary["irrelevant_precision"] == pytest.approx(1 / 2)
    assert summary["irrelevant_precision_n"] == 2
    assert summary["irrelevant_recall"] == pytest.approx(0.5)
    assert summary["irrelevant_recall_n"] == 2
    assert summary["exception_precision"] == pytest.approx(1 / 2)
    assert summary["exception_precision_n"] == 2
    assert summary["exception_recall"] == pytest.approx(0.5)
    assert summary["exception_recall_n"] == 2


def test_one_vs_rest_routing_pr_none_when_denominator_empty():
    records = [_record("001-projects", "001", "reply", "reply", 10, ["entry", "reply"], _judge())]
    summary = summarize_cases(records)
    assert summary["irrelevant_precision"] is None
    assert summary["irrelevant_precision_n"] == 0
    assert summary["irrelevant_recall"] is None
    assert summary["irrelevant_recall_n"] == 0
    assert summary["exception_precision"] is None
    assert summary["exception_precision_n"] == 0
    assert summary["exception_recall"] is None
    assert summary["exception_recall_n"] == 0


def test_duplicate_case_raises():
    records = [
        _record("002-math", "001", "irrelevant", "irrelevant", 10, ["entry"], None),
        _record("002-math", "001", "irrelevant", "irrelevant", 10, ["entry"], None),
    ]
    with pytest.raises(ValueError, match="duplicate case"):
        summarize_cases(records)


def test_theme_with_two_expected_terminals_raises():
    records = [
        _record("001-projects", "001", "reply", "reply", 10, ["entry", "reply"], _judge()),
        _record("001-projects", "002", "exception", "exception", 12, ["entry"], None),
    ]
    with pytest.raises(ValueError, match="expected terminal"):
        summarize_cases(records)


def test_null_theme_id_raises():
    record = _record("001-projects", "001", "reply", "reply", 10, ["entry", "reply"], _judge())
    record["theme_id"] = None
    with pytest.raises(TypeError):
        summarize_cases([record])


def test_theme_id_must_be_nnn_name():
    record = _record("projects", "001", "reply", "reply", 10, ["entry", "reply"], _judge())
    with pytest.raises(ValueError, match="theme_id"):
        summarize_cases([record])


def test_variant_id_must_be_nnn():
    record = _record("001-projects", "shipped", "reply", "reply", 10, ["entry", "reply"], _judge())
    with pytest.raises(ValueError, match="variant_id"):
        summarize_cases([record])


def test_validate_cases_loads_cases_json():
    import json
    from pathlib import Path

    cases = json.loads(
        Path(__file__).resolve().parents[1].joinpath("src/ama_bot/evals/cases.json").read_text()
    )
    validate_cases(cases)
    golden = [case for case in cases if case.get("stability_golden")]
    assert len(golden) == 5


def _mini_stability_summary(terminal_accuracy: float, *, judge: float | None = 0.8) -> dict:
    return {
        "n": 4,
        "terminal_accuracy": terminal_accuracy,
        "latency_p50_ms": 100.0,
        "latency_p95_ms": 120.0,
        "irrelevant_precision": None,
        "irrelevant_precision_n": 0,
        "irrelevant_recall": None,
        "irrelevant_recall_n": 0,
        "exception_precision": None,
        "exception_precision_n": 0,
        "exception_recall": None,
        "exception_recall_n": 0,
        "query_relevance_mean": judge,
        "query_relevance_n": 1 if judge is not None else 0,
        "tone_mean": None,
        "tone_n": 0,
        "factualness_mean": None,
        "factualness_n": 0,
        "rubric_alignment_by_case_mean": None,
        "rubric_alignment_by_case_n": 0,
        "cases": [],
    }


def test_summarize_stability_computes_mean_and_ci():
    summaries = [_mini_stability_summary(0.5), _mini_stability_summary(1.0)]
    stability = summarize_stability(summaries)
    stats = stability["metrics"]["terminal_accuracy"]
    assert stats is not None
    assert stats["mean"] == pytest.approx(0.75)
    assert stats["median"] == pytest.approx(0.75)
    assert stats["p5"] <= stats["median"]
    assert stats["n"] == 2


def test_summarize_stability_p5_reflects_worst_repeat():
    summaries = [_mini_stability_summary(1.0) for _ in range(9)] + [_mini_stability_summary(0.25)]
    stability = summarize_stability(summaries)
    stats = stability["metrics"]["terminal_accuracy"]
    assert stats is not None
    assert stats["p5"] == pytest.approx(0.25)


def test_summarize_stability_skips_metrics_that_are_always_null():
    summaries = [_mini_stability_summary(1.0, judge=None), _mini_stability_summary(1.0, judge=None)]
    stability = summarize_stability(summaries)
    assert stability["metrics"]["query_relevance_mean"] is None
    assert stability["repeats"] == 2
    assert len(stability["per_repeat_summary"]) == 2