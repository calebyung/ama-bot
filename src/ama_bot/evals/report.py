"""Persist eval JSON under evals/results/ and render a human-readable markdown report."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from ama_bot.evals.metrics import case_label, summarize_cases
from ama_bot.protocols import JUDGE_SCORING_IDS, ROUTING_PR_TERMINALS

_RESULTS = Path(__file__).with_name("results")
_JUDGE_SHORT = {
    "query_relevance": "Relevance",
    "tone": "Tone",
    "factualness": "Factualness",
    "rubric_alignment_by_case": "Rubric",
}
_BINARY_SCALE = "`{0, 1}`"
_TERMINAL_METRIC = f"Terminal accuracy, {_BINARY_SCALE}"
_TERMINAL_AGG = "match rate, `[0, 1]`"
_PR_AGG = "precision, `[0, 1]`"
_RECALL_AGG = "recall, `[0, 1]`"
_LATENCY_MS_SCALE = "`(0, ∞) ms`"
_LATENCY_METRIC = f"Latency, {_LATENCY_MS_SCALE}"
_LATENCY_P50_AGG = f"p50, {_LATENCY_MS_SCALE}"
_LATENCY_P95_AGG = f"p95, {_LATENCY_MS_SCALE}"
_JUDGE_SCALE = ", `[0, 1]`"
_JUDGE_MEAN_AGG = "mean, `[0, 1]`"


def build_eval_artifact(
    eval_by_case: list[dict],
    *,
    run_id: str,
    cases_file: Path,
    aggregation_variance: dict | None = None,
) -> dict:
    full = summarize_cases(eval_by_case)
    summary = {key: value for key, value in full.items() if key != "cases"}
    artifact: dict = {
        "run_id": run_id,
        "written_at": datetime.now(timezone.utc).isoformat(),
        "cases_file": str(cases_file),
        "aggregation_bias": summary,
    }
    if aggregation_variance is not None:
        artifact["aggregation_variance"] = aggregation_variance
    artifact["eval_by_case"] = eval_by_case
    return artifact


def _stored_bias_summary(artifact: dict) -> dict | None:
    block = artifact.get("aggregation_bias")
    if isinstance(block, dict):
        if "summary" in block and isinstance(block["summary"], dict):
            return block["summary"]
        if "n" in block:
            return block
    if "summary" in artifact and isinstance(artifact["summary"], dict):
        return artifact["summary"]
    return None


def extract_eval_by_case(artifact: dict) -> list[dict]:
    if "eval_by_case" in artifact:
        rows = artifact["eval_by_case"]
        if not isinstance(rows, list):
            raise TypeError("eval_by_case must be a list")
        return rows
    block = artifact.get("aggregation_bias")
    if isinstance(block, dict) and "eval_by_case" in block:
        rows = block["eval_by_case"]
        if rows is None:
            return []
        if not isinstance(rows, list):
            raise TypeError("eval_by_case must be a list")
        return rows
    legacy = artifact.get("records")
    if isinstance(legacy, list):
        return legacy
    return []


def extract_aggregation_variance(artifact: dict) -> dict | None:
    block = artifact.get("aggregation_variance")
    if isinstance(block, dict):
        return block
    legacy = artifact.get("stability")
    if isinstance(legacy, dict):
        return legacy
    return None


def extract_summary(artifact: dict) -> dict:
    """Run-level aggregates from an artifact or a bare summary dict."""
    eval_by_case = extract_eval_by_case(artifact)
    if eval_by_case != []:
        return summarize_cases(eval_by_case)
    stored = _stored_bias_summary(artifact)
    if stored is not None:
        if "cases" in stored:
            return stored
        return {**stored, "cases": []}
    if ("eval_by_case" in artifact or "records" in artifact) and "summary" not in artifact:
        raise ValueError("the eval set is empty")
    if "n" in artifact and "cases" in artifact:
        return artifact
    raise ValueError("not a recognized eval artifact or summary")


def build_eval_report_md(artifact: dict) -> str:
    summary = extract_summary(artifact)
    run_id = artifact.get("run_id", "unknown")
    written_at = artifact.get("written_at")
    cases_file = artifact.get("cases_file")
    lines: list[str] = [
        f"# Eval report `{run_id}`",
        "",
        _meta_block(written_at, cases_file),
        "",
        "## Bias - N cases x 1 run",
        "",
        _aggregated_metrics_table(summary),
        "",
    ]
    eval_by_case = extract_eval_by_case(artifact)
    aggregation_variance = extract_aggregation_variance(artifact)
    if isinstance(aggregation_variance, dict):
        lines.extend(
            [
                "",
                "## Variance - Several cases x N runs",
                "",
                _aggregation_variance_table(aggregation_variance),
                "",
            ]
        )
    lines.extend(["", "## Case level evals", "", _cases_table(summary, eval_by_case), ""])
    return "\n".join(lines)


def write_eval_run(artifact: dict, results_dir: Path | None = None) -> tuple[Path, Path]:
    directory = _RESULTS if results_dir is None else results_dir
    directory.mkdir(parents=True, exist_ok=True)
    run_id = artifact["run_id"]
    json_path = directory / f"{run_id}.json"
    md_path = directory / f"{run_id}.md"
    json_path.write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(build_eval_report_md(artifact), encoding="utf-8")
    return json_path, md_path


def write_eval_report_from_json(json_path: Path, md_path: Path | None = None) -> Path:
    artifact = json.loads(json_path.read_text(encoding="utf-8"))
    destination = json_path.with_suffix(".md") if md_path is None else md_path
    destination.write_text(build_eval_report_md(artifact), encoding="utf-8")
    return destination


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Render a saved eval JSON file as markdown (same stem under results/).",
    )
    parser.add_argument(
        "json_path",
        type=Path,
        help="Path to a run JSON (e.g. src/ama_bot/evals/results/20251122-171530.json)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Markdown path (default: same name with .md next to the JSON)",
    )
    args = parser.parse_args(argv)
    out = write_eval_report_from_json(args.json_path, args.output)
    print(out)


def _meta_block(written_at: object, cases_file: object) -> str:
    parts: list[str] = []
    if isinstance(written_at, str) and written_at.strip() != "":
        parts.append(f"**Recorded:** {written_at}")
    if isinstance(cases_file, str) and cases_file.strip() != "":
        parts.append(f"**Cases file:** `{cases_file}`")
    return "\n".join(parts) if parts != [] else "_Metadata not stored on this artifact._"


def _aggregated_metrics_table(summary: dict) -> str:
    rows = [
        "| Case level metric | Aggregation | Value | Samples |",
        "| --- | --- | ---: | ---: |",
    ]
    for metric, aggregation, key in _metric_specs():
        value = _aggregated_value(summary, key)
        rows.append(f"| {metric} | {aggregation} | {value} | {_sample_count(summary, key)} |")
    return "\n".join(rows)


def _aggregation_variance_table(aggregation_variance: dict) -> str:
    metrics = aggregation_variance.get("metrics")
    if not isinstance(metrics, dict):
        raise TypeError("aggregation_variance.metrics must be a dict")
    rows = [
        "| Case level metric | Aggregation | 5th percentile | 50th percentile | Mean | Stdev | Samples |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for metric, aggregation, key in _metric_specs():
        stats = metrics.get(key)
        if stats is None:
            rows.append(f"| {metric} | {aggregation} | — | — | — | — | 0 |")
            continue
        formatter = _stability_value_formatter(key)
        rows.append(
            "| "
            + " | ".join(
                [
                    metric,
                    aggregation,
                    formatter(stats["p5"]),
                    formatter(stats["median"]),
                    formatter(stats["mean"]),
                    formatter(stats["stdev"]),
                    str(int(stats["n"])),
                ]
            )
            + " |"
        )
    return "\n".join(rows)


def _metric_specs() -> list[tuple[str, str, str]]:
    specs: list[tuple[str, str, str]] = [
        (_TERMINAL_METRIC, _TERMINAL_AGG, "terminal_accuracy"),
    ]
    for terminal in ROUTING_PR_TERMINALS:
        metric = f"Routing - `{terminal}`, {_BINARY_SCALE}"
        specs.append((metric, _PR_AGG, f"{terminal}_precision"))
        specs.append((metric, _RECALL_AGG, f"{terminal}_recall"))
    specs.append((_LATENCY_METRIC, _LATENCY_P50_AGG, "latency_p50_ms"))
    specs.append((_LATENCY_METRIC, _LATENCY_P95_AGG, "latency_p95_ms"))
    for scoring_id in JUDGE_SCORING_IDS:
        label = _JUDGE_SHORT[scoring_id]
        metric = f"Judge - {label}{_JUDGE_SCALE}"
        specs.append((metric, _JUDGE_MEAN_AGG, f"{scoring_id}_mean"))
    return specs


def _aggregated_value(summary: dict, key: str) -> str:
    if key.startswith("latency_"):
        return _ms(summary[key])
    if key == "terminal_accuracy" or key.endswith("_precision") or key.endswith("_recall"):
        return _rate_cell(summary.get(key))
    return _mean_cell(summary.get(key))


def _sample_count(summary: dict, key: str) -> int:
    if key == "terminal_accuracy" or key.startswith("latency_"):
        return int(summary["n"])
    if key.endswith("_precision") or key.endswith("_recall"):
        return int(summary[f"{key}_n"])
    if key.endswith("_mean"):
        return int(summary[f"{key[:-5]}_n"])
    return 0


def _stability_value_formatter(key: str):
    if key.startswith("latency_"):
        return lambda value: f"{float(value):.0f}"
    if key == "terminal_accuracy" or key.endswith("_precision") or key.endswith("_recall"):
        return lambda value: _pct(float(value))
    return _mean_cell


def _cases_table(summary: dict, eval_by_case: list[dict]) -> str:
    header = (
        "| Case | Expected | Predicted | Visits | Latency (ms) | "
        + " | ".join(_JUDGE_SHORT[sid] for sid in JUDGE_SCORING_IDS)
        + " |"
    )
    sep = (
        "| --- | --- | --- | ---: | ---: | " + " | ".join("---:" for _ in JUDGE_SCORING_IDS) + " |"
    )
    rows = [header, sep]
    latency_by_label: dict[str, float] = {}
    for row in eval_by_case:
        if not isinstance(row, dict):
            continue
        label = case_label(row["theme_id"], row["variant_id"])
        latency_by_label[label] = float(row["latency_ms"])
    for case in summary["cases"]:
        label = case_label(case["theme_id"], case["variant_id"])
        judge = case.get("judge")
        judge_cells = [
            _judge_cell(judge[sid]) if isinstance(judge, dict) else "—" for sid in JUDGE_SCORING_IDS
        ]
        latency_ms = latency_by_label.get(label)
        latency_cell = "—" if latency_ms is None else f"{latency_ms:.0f}"
        rows.append(
            "| "
            + " | ".join(
                [
                    label,
                    f"`{case['expected_terminal']}`",
                    f"`{case['predicted_terminal']}`",
                    str(case["visit_count"]),
                    latency_cell,
                    *judge_cells,
                ]
            )
            + " |"
        )
    return "\n".join(rows)


def _pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def _ms(value: float) -> str:
    return f"{value:.0f} ms"


def _mean_cell(value: object) -> str:
    if value is None:
        return "—"
    return f"{float(value):.3f}"


def _rate_cell(value: object) -> str:
    if value is None:
        return "—"
    return _pct(float(value))


def _judge_cell(value: float) -> str:
    return f"{float(value):.2f}"


if __name__ == "__main__":
    main()