"""Gradio entrypoint for free Hugging Face Spaces deployment."""

import gradio as gr

from model_service import QwenTutorService

DEFAULT_SYSTEM_PROMPT = "You are a helpful AI engineering and Python tutor."
service = QwenTutorService()


def _extract_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            elif isinstance(item, str):
                parts.append(item)
        return "".join(parts)
    return str(content) if content is not None else ""


def respond(message: str, history):
    messages = [{"role": "system", "content": DEFAULT_SYSTEM_PROMPT}]
    for item in history or []:
        if isinstance(item, dict):
            role = item.get("role")
            text = _extract_text(item.get("content", "")).strip()
            if role in {"user", "assistant"} and text:
                messages.append({"role": role, "content": text})
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            user_text, bot_text = _extract_text(item[0]).strip(), _extract_text(item[1]).strip()
            if user_text:
                messages.append({"role": "user", "content": user_text})
            if bot_text:
                messages.append({"role": "assistant", "content": bot_text})

    messages.append({"role": "user", "content": _extract_text(message).strip()})

    acc = ""
    for event in service.stream_generate(messages, max_new_tokens=160, do_sample=False):
        if event["type"] == "token":
            acc += event["text"]
            yield acc
        elif event["type"] == "done" and event["text"]:
            yield event["text"]


demo = gr.ChatInterface(
    fn=respond,
    title="Qwen2.5-0.5B Chat",
    description="Local fine-tuned AI engineering & Python tutor.",
    examples=[
        "What is the difference between a list and a tuple?",
        "What is the KV cache in Transformer inference?",
        "What is the difference between a bi-encoder and a cross-encoder?",
        "What is the difference between WSGI and ASGI in Python?",
    ],
)

if __name__ == "__main__":
    demo.launch()
