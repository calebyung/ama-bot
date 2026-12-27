import json
from pathlib import Path

import pytest

from ama_bot.evals.report import (
    build_eval_artifact,
    build_eval_report_md,
    extract_summary,
    write_eval_report_from_json,
    write_eval_run,
)
from ama_bot.protocols import JUDGE_SCORING_IDS
from tests.test_evaluate import _judge, _record

_EXAMPLE_JSON = Path(__file__).resolve().parents[1] / "src/ama_bot/evals/results/example.json"
_EXAMPLE_MD = _EXAMPLE_JSON.with_suffix(".md")


def test_build_eval_report_flags_mismatch_and_low_judge():
    records = [
        _record("001-projects", "001", "reply", "exception", 100, ["entry", "exception"], None),
        _record(
            "002-math",
            "001",
            "reply",
            "reply",
            200,
            ["entry", "reply"],
            _judge(query_relevance=0.3, tone=0.9),
        ),
    ]
    artifact = build_eval_artifact(records, run_id="test-run", cases_file=Path("cases.json"))
    assert "cases" not in artifact["aggregation_bias"]
    md = build_eval_report_md(artifact)
    assert "001-projects/001" in md
    assert "| `reply` | `exception` |" in md
    assert "Review first" not in md
    assert "Bias - N cases x 1 run" in md
    assert "| Terminal accuracy, `{0, 1}` | match rate, `[0, 1]` |" in md
    assert "| Routing - `irrelevant`, `{0, 1}` | precision, `[0, 1]` |" in md
    assert "| Judge - Relevance, `[0, 1]` | mean, `[0, 1]` |" in md
    assert "| Latency, `(0, ∞) ms` | p50, `(0, ∞) ms` |" in md


def test_write_eval_run_and_regenerate_md(tmp_path: Path):
    records = [
        _record("003-education", "001", "irrelevant", "irrelevant", 50, ["entry"], None),
    ]
    artifact = build_eval_artifact(records, run_id="20260101-120000", cases_file=Path("cases.json"))
    json_path, md_path = write_eval_run(artifact, tmp_path)
    assert json_path.exists()
    assert md_path.exists()
    summary = extract_summary(json.loads(json_path.read_text()))
    assert summary["n"] == 1
    md_path.unlink()
    regenerated = write_eval_report_from_json(json_path)
    assert regenerated.read_text().startswith("# Eval report")


def test_tracked_example_report_matches_json():
    artifact = json.loads(_EXAMPLE_JSON.read_text(encoding="utf-8"))
    assert build_eval_report_md(artifact) == _EXAMPLE_MD.read_text(encoding="utf-8")


def test_stability_section_renders():
    from ama_bot.evals.metrics import summarize_stability

    summaries = [
        {
            "n": 4,
            "terminal_accuracy": value,
            "latency_p50_ms": 1000.0,
            "latency_p95_ms": 1100.0,
            "irrelevant_precision": None,
            "irrelevant_precision_n": 0,
            "irrelevant_recall": 1.0 if value == 1.0 else 0.0,
            "irrelevant_recall_n": 1,
            "exception_precision": None,
            "exception_precision_n": 0,
            "exception_recall": None,
            "exception_recall_n": 0,
            "query_relevance_mean": 0.8,
            "query_relevance_n": 2,
            "tone_mean": 0.8,
            "tone_n": 2,
            "factualness_mean": 0.8,
            "factualness_n": 2,
            "rubric_alignment_by_case_mean": 0.8,
            "rubric_alignment_by_case_n": 2,
            "cases": [],
        }
        for value in [1.0, 0.75, 1.0, 0.75, 1.0, 0.75, 1.0, 0.75, 1.0, 0.75]
    ]
    from ama_bot.evals.metrics import strip_summary_cases

    artifact = {
        "run_id": "stability-test",
        "aggregation_bias": strip_summary_cases(summaries[0]),
        "aggregation_variance": summarize_stability(summaries),
        "eval_by_case": [],
    }
    md = build_eval_report_md(artifact)
    assert "## Variance - Several cases x N runs" in md
    assert "| 5th percentile | 50th percentile | Mean | Stdev | Samples |" in md


def test_extract_summary_accepts_bare_summary():
    with pytest.raises(ValueError, match="not a recognized"):
        extract_summary({"foo": 1})
    bare_valid = {
        "n": 1,
        "terminal_accuracy": 1.0,
        "latency_p50_ms": 1.0,
        "latency_p95_ms": 1.0,
        "cases": [],
    }
    for scoring_id in JUDGE_SCORING_IDS:
        bare_valid[f"{scoring_id}_mean"] = None
        bare_valid[f"{scoring_id}_n"] = 0
    assert extract_summary(bare_valid)["n"] == 1