"""Localhost Gradio chat. The trace sits in a collapsed accordion."""

import json
import logging

import gradio as gr

from ama_bot.session import Session, run_turn

logger = logging.getLogger(__name__)


def build_demo(session: Session):
    """Gradio handler keeps ama_bot Turn-shaped state in gr.State alongside the chat UI."""

    def respond(message: str, dialogue: list[dict] | None):
        history = list(dialogue or [])
        if not isinstance(message, str) or message.strip() == "":
            messages = [{"role": turn["speaker"], "content": turn["text"]} for turn in history]
            return messages, history, ""
        logger.info("user turn received chars=%s", len(message))
        history.append({"speaker": "user", "text": message})
        result = run_turn(session, history)
        logger.info("reply terminal=%s chars=%s", result["terminal"], len(result["text"]))
        history.append({"speaker": "assistant", "text": result["text"]})
        messages = [{"role": turn["speaker"], "content": turn["text"]} for turn in history]
        shown = {"terminal": result["terminal"], "visit_count": result["visit_count"], "trace": result["trace"]}
        return messages, history, json.dumps(shown, indent=2)

    with gr.Blocks(title="AMA bot") as demo:
        chatbot = gr.Chatbot()
        box = gr.Textbox(label="Message")
        state = gr.State([])
        with gr.Accordion("Trace", open=False):
            trace = gr.Code(language="json")
        box.submit(respond, [box, state], [chatbot, state, trace]).then(lambda: "", outputs=box)
    return demo
