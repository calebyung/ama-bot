"""Terminal transcript. This module is the process entry."""

import argparse
import json
import logging

from ama_bot.log import configure_logging
from ama_bot.session import run_turn, start_session

logger = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description="Ask the AMA bot about the candidate.")
    interface = parser.add_mutually_exclusive_group()
    interface.add_argument("--cli", action="store_true", help="Terminal chat (default when neither flag is set)")
    interface.add_argument("--gradio", action="store_true", help="Open the localhost Gradio chat")
    parser.add_argument(
        "--skip-build-vector-db",
        action="store_true",
        help="Use the existing vector db and do not embed",
    )
    args = parser.parse_args(argv)
    session = start_session(skip_build_vector_db=args.skip_build_vector_db)
    if args.gradio:
        logger.info("gradio launch")
        from ama_bot.frontend.gradio_app import build_demo

        build_demo(session).launch()
        return
    logger.info("cli ready")
    dialogue: list[dict] = []
    while True:
        try:
            message = input("you: ")
        except EOFError:
            return
        if message.strip() == "":
            continue
        logger.info("user turn received chars=%s", len(message))
        dialogue.append({"speaker": "user", "text": message})
        result = run_turn(session, dialogue)
        logger.info("reply terminal=%s chars=%s", result["terminal"], len(result["text"]))
        print(result["text"])
        print(json.dumps(result["trace"], indent=2))
        dialogue.append({"speaker": "assistant", "text": result["text"]})
