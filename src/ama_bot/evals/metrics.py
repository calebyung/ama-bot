"""Pure metrics for a frozen set of interview cases.

No network: summarizes routing accuracy, latency, judge Noul scores, and
stability across repeated golden runs.
"""

import math
import re
import statistics

from ama_bot.state import visit_count
from ama_bot.protocols import JUDGE_SCORING_IDS, ROUTING_PR_TERMINALS, validate_terminal

_THEME_ID = re.compile(r"\d{3}-[a-z0-9]+(?:-[a-z0-9]+)*\Z")
_VARIANT_ID = re.compile(r"\d{3}\Z")


def case_label(theme_id: str, variant_id: str) -> str:
    return f"{theme_id}/{variant_id}"


def format_reference_text(value: str | list[str]) -> str:
    if isinstance(value, list):
        return "\n".join(value)
    if not isinstance(value, str):
        raise TypeError("reference_text must be a string or list of strings")
    return value


def validate_cases(records: list[dict]) -> None:
    seen: set[tuple[str, str]] = set()
    expected_by_theme: dict[str, str] = {}
    for record in records:
        theme_id = record["theme_id"]
        variant_id = record["variant_id"]
        _validate_theme_id(theme_id)
        _validate_variant_id(variant_id)
        pair = (theme_id, variant_id)
        if pair in seen:
            raise ValueError(f"duplicate case: {case_label(theme_id, variant_id)}")
        seen.add(pair)
        expected = record["expected_terminal"]
        if theme_id in expected_by_theme and expected_by_theme[theme_id] != expected:
            raise ValueError(f"{theme_id} has more than one expected terminal")
        expected_by_theme[theme_id] = expected


def summarize_cases(records: list[dict]) -> dict:
    if records == []:
        raise ValueError("the eval set is empty")
    validate_cases(records)
    for record in records:
        validate_terminal(record["expected_terminal"])
        validate_terminal(record["predicted_terminal"])
        both_reply = record["expected_terminal"] == "reply" and record["predicted_terminal"] == "reply"
        if both_reply:
            _validate_judge(record["judge"], record["theme_id"], record["variant_id"])
    judged_by_id: dict[str, list[float]] = {scoring_id: [] for scoring_id in JUDGE_SCORING_IDS}
    correct = 0
    cases = []
    for record in records:
        matched = record["predicted_terminal"] == record["expected_terminal"]
        correct += int(matched)
        both_reply = record["expected_terminal"] == "reply" and record["predicted_terminal"] == "reply"
        judge = record["judge"]
        if both_reply:
            for scoring_id in JUDGE_SCORING_IDS:
                judged_by_id[scoring_id].append(float(judge[scoring_id]))
        cases.append(
            {
                "theme_id": record["theme_id"],
                "variant_id": record["variant_id"],
                "expected_terminal": record["expected_terminal"],
                "predicted_terminal": record["predicted_terminal"],
                "path": record["path"],
                "visit_count": visit_count(record["path"]),
                "judge": None
                if not both_reply
                else {scoring_id: float(judge[scoring_id]) for scoring_id in JUDGE_SCORING_IDS},
            }
        )
    latencies = [float(record["latency_ms"]) for record in records]
    summary = {
        "n": len(records),
        "terminal_accuracy": correct / len(records),
        "latency_p50_ms": _percentile(latencies, 0.5),
        "latency_p95_ms": _percentile(latencies, 0.95),
        "cases": cases,
    }
    for terminal in ROUTING_PR_TERMINALS:
        summary.update(_one_vs_rest_pr(records, terminal))
    for scoring_id in JUDGE_SCORING_IDS:
        values = judged_by_id[scoring_id]
        summary[f"{scoring_id}_mean"] = None if values == [] else sum(values) / len(values)
        summary[f"{scoring_id}_n"] = len(values)
    return summary


_STABILITY_RATE_KEYS = frozenset(
    {
        "terminal_accuracy",
        "irrelevant_precision",
        "irrelevant_recall",
        "exception_precision",
        "exception_recall",
    }
    | {f"{scoring_id}_mean" for scoring_id in JUDGE_SCORING_IDS}
)


def strip_summary_cases(summary: dict) -> dict:
    return {key: value for key, value in summary.items() if key != "cases"}


def summarize_stability(summaries: list[dict]) -> dict:
    if summaries == []:
        raise ValueError("stability needs at least one repeat")
    metrics: dict[str, dict[str, float | int] | None] = {}
    for key in _stability_summary_stat_keys(summaries[0]):
        values = [float(summary[key]) for summary in summaries if summary.get(key) is not None]
        metrics[key] = None if values == [] else _stability_distribution_stats(values, key in _STABILITY_RATE_KEYS)
    return {
        "repeats": len(summaries),
        "n_cases": summaries[0]["n"],
        "per_repeat_summary": [strip_summary_cases(summary) for summary in summaries],
        "metrics": metrics,
    }


def _one_vs_rest_pr(records: list[dict], label: str) -> dict[str, float | int | None]:
    validate_terminal(label)
    tp = 0
    predicted = 0
    expected = 0
    for record in records:
        actual = record["expected_terminal"]
        predicted_terminal = record["predicted_terminal"]
        if actual == label and predicted_terminal == label:
            tp += 1
        if predicted_terminal == label:
            predicted += 1
        if actual == label:
            expected += 1
    precision = None if predicted == 0 else tp / predicted
    recall = None if expected == 0 else tp / expected
    return {
        f"{label}_precision": precision,
        f"{label}_precision_n": predicted,
        f"{label}_recall": recall,
        f"{label}_recall_n": expected,
    }


def _validate_judge(value: object, theme_id: str, variant_id: str) -> None:
    label = case_label(theme_id, variant_id)
    if value is None:
        raise ValueError(f"{label} is a reply with no judge score")
    if not isinstance(value, dict):
        raise TypeError(f"{label} judge must be a dict")
    for scoring_id in JUDGE_SCORING_IDS:
        if scoring_id not in value:
            raise ValueError(f"{label} judge missing {scoring_id!r}")
        float(value[scoring_id])


def _validate_theme_id(value: object) -> None:
    if not isinstance(value, str):
        raise TypeError("theme_id must be a string")
    if _THEME_ID.fullmatch(value) is None:
        raise ValueError(f"theme_id must be nnn-name: {value!r}")


def _validate_variant_id(value: object) -> None:
    if not isinstance(value, str):
        raise TypeError("variant_id must be a string")
    if _VARIANT_ID.fullmatch(value) is None:
        raise ValueError(f"variant_id must be nnn: {value!r}")


def _stability_summary_stat_keys(summary: dict) -> list[str]:
    keys: list[str] = []
    for key, value in summary.items():
        if key in {"n", "cases"} or key.endswith("_n"):
            continue
        if isinstance(value, (int, float)) or value is None:
            keys.append(key)
    return keys


def _stability_distribution_stats(values: list[float], _clip_unit_interval: bool) -> dict[str, float | int]:
    mean = statistics.mean(values)
    median = statistics.median(values)
    stdev = 0.0 if len(values) == 1 else statistics.stdev(values)
    p5 = _stability_p5(values)
    return {
        "n": len(values),
        "mean": mean,
        "median": median,
        "stdev": stdev,
        "p5": p5,
    }


def _stability_p5(values: list[float]) -> float:
    ordered = sorted(values)
    rank = max(1, math.ceil(0.05 * len(ordered)))
    return ordered[rank - 1]


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * fraction
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    weight = rank - low
    return ordered[low] * (1 - weight) + ordered[high] * weight