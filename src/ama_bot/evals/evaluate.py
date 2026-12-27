"""Paid eval entry. Pytest does not run this module.

Runs frozen cases through the real graph, then Jev-judges a reply when both
the expected and predicted terminals are reply. Stability repeats only
stability_golden cases.
"""

import argparse
import json
import logging
from datetime import datetime
from pathlib import Path

from ama_bot.evals.metrics import (
    case_label,
    format_reference_text,
    summarize_cases,
    summarize_stability,
    validate_cases,
)
from ama_bot.evals.report import build_eval_artifact, write_eval_run
from ama_bot.log import configure_logging
from ama_bot.model_api.calls import score
from ama_bot.session import run_turn, start_session
from ama_bot.state import latest_user_text
from ama_bot.protocols import JUDGE_SCORING_IDS, JUDGE_SCORINGS, validate_terminal

_CASES = Path(__file__).with_name("cases.json")
logger = logging.getLogger(__name__)


def build_eval_by_case(session, cases: list[dict]) -> list[dict]:
    eval_by_case: list[dict] = []
    for case in cases:
        label = case_label(case["theme_id"], case["variant_id"])
        logger.info("eval case started case=%s", label)
        try:
            result = run_turn(session, case["dialogue"])
        except Exception as exc:
            logger.error("eval case failed case=%s error=%s", label, type(exc).__name__)
            raise
        # Quality scores apply only when both expected and actual end in reply.
        judge = None
        if case["expected_terminal"] == "reply" and result["terminal"] == "reply":
            probabilities = score(
                {
                    "reference_text": format_reference_text(case["reference_text"]),
                    "generated_text": result["text"],
                    "question": latest_user_text(case["dialogue"]),
                },
                JUDGE_SCORINGS,
            )
            judge = {scoring_id: probabilities[index] for index, scoring_id in enumerate(JUDGE_SCORING_IDS)}
        eval_by_case.append(
            {
                "theme_id": case["theme_id"],
                "variant_id": case["variant_id"],
                "query": latest_user_text(case["dialogue"]),
                "reference_text": case["reference_text"],
                "generated_text": result["text"],
                "expected_terminal": case["expected_terminal"],
                "predicted_terminal": result["terminal"],
                "latency_ms": result["latency_ms"],
                "path": result["trace"]["path"],
                "judge": judge,
            }
        )
        logger.info("eval case finished case=%s terminal=%s", label, result["terminal"])
    return eval_by_case


def _stability_cases(cases: list[dict]) -> list[dict]:
    golden = [case for case in cases if case.get("stability_golden")]
    if golden == []:
        raise ValueError("no stability_golden cases in the cases file")
    return golden


def main(argv: list[str] | None = None) -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description="Run the frozen AMA eval. This spends API credits.")
    parser.add_argument("--cases", default=str(_CASES))
    parser.add_argument(
        "--skip-build-vector-db",
        action="store_true",
        help="Use the existing vector db and do not embed",
    )
    parser.add_argument(
        "--stability-repeats",
        type=int,
        default=10,
        metavar="N",
        help="Repeat stability_golden cases N times after coverage (0 to skip).",
    )
    args = parser.parse_args(argv)
    cases = json.loads(Path(args.cases).read_text())
    validate_cases(cases)
    for case in cases:
        validate_terminal(case["expected_terminal"])
        if case["expected_terminal"] == "reply" and format_reference_text(case["reference_text"]).strip() == "":
            raise ValueError(f"{case_label(case['theme_id'], case['variant_id'])} needs reference text")
    logger.info("eval started cases=%s", len(cases))
    session = start_session(skip_build_vector_db=args.skip_build_vector_db)
    eval_by_case = build_eval_by_case(session, cases)
    stability = None
    if args.stability_repeats > 0:
        golden = _stability_cases(cases)
        logger.info("stability started repeats=%s golden_cases=%s", args.stability_repeats, len(golden))
        repeat_summaries = []
        for repeat in range(1, args.stability_repeats + 1):
            logger.info("stability repeat=%s", repeat)
            repeat_summaries.append(summarize_cases(build_eval_by_case(session, golden)))
        stability = summarize_stability(repeat_summaries)
    cases_path = Path(args.cases)
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    artifact = build_eval_artifact(
        eval_by_case,
        run_id=run_id,
        cases_file=cases_path,
        aggregation_variance=stability,
    )
    json_path, md_path = write_eval_run(artifact)
    logger.info("eval saved json=%s md=%s", json_path, md_path)
    print(json.dumps(summarize_cases(eval_by_case), indent=2))


if __name__ == "__main__":
    main()