"""Bobo - chat interface."""
import base64
import datetime
import json
import os
import re
import tempfile
import traceback
from typing import Dict, List, Optional, Tuple

import gradio as gr
from langchain_core.messages import HumanMessage

from agent import build_graph, is_public_demo, message_text

APP_TITLE = "Bobo"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
AVATAR = os.path.join(BASE_DIR, "assets", "bobo.svg")

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp"}
TEXT_EXTS = {".txt", ".md", ".py", ".js", ".html", ".css", ".json", ".xml"}
UPLOAD_TYPES = sorted(IMAGE_EXTS | TEXT_EXTS | {".csv", ".xlsx", ".xls", ".pdf", ".doc", ".docx"})

EXAMPLES = [
    {"text": "What are the 3 most populous cities in Turkey?", "display_text": "🌍  Most populous cities in Turkey"},
    {"text": "Find recent arXiv papers on LLM agents and summarize them", "display_text": "📚  Recent arXiv papers on LLM agents"},
    {"text": "Use Python to compute the sum of all primes below 1000", "display_text": "🐍  Sum of primes below 1000"}
    if not is_public_demo() else
    {"text": "Summarize the Wikipedia article on large language models", "display_text": "📖  What are large language models?"},
    {"text": "Who won the most recent Nobel Prize in Physics, and for what?", "display_text": "🏆  Latest Nobel Prize in Physics"},
]

TOOL_ICONS = {
    "web_search": "🔎", "wiki_search": "📖", "arxiv_search": "📚",
    "execute_code_multilang": "🐍", "download_file_from_url": "⬇️",
    "extract_text_from_image": "🔤", "analyze_csv_file": "📊", "analyze_excel_file": "📊",
}

THEME = gr.themes.Soft(
    primary_hue="violet",
    secondary_hue="indigo",
    neutral_hue="slate",
    radius_size="lg",
    font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "monospace"],
)

CSS = """
.gradio-container { max-width: 900px !important; width: 100% !important; margin: 0 auto !important; }
footer { display: none !important; }
#header { display: flex; align-items: center; gap: 14px; padding: 18px 4px 6px; }
#header img { width: 46px; height: 46px; border-radius: 14px; box-shadow: 0 6px 18px rgba(99,102,241,.35); }
#header h1 { font-size: 1.55rem; font-weight: 700; margin: 0; line-height: 1.1; }
#header p { margin: 2px 0 0; font-size: .9rem; opacity: .65; }
#header .badge { margin-left: auto; font-size: .75rem; padding: 4px 10px; border-radius: 999px;
  background: rgba(139,92,246,.12); color: var(--color-accent); border: 1px solid rgba(139,92,246,.3);
  white-space: nowrap; }
#chat { border-radius: 18px !important; }
#input textarea { font-size: 15px !important; }
#toolbar { justify-content: flex-end; gap: 8px; }
#toolbar button { flex: 0 0 auto !important; min-width: 0 !important; }
"""

Message = Dict

SUBTITLE = (
    "Searches the web · reads your files · works with images"
    if is_public_demo()
    else "Searches the web · runs code · reads your files"
)


# ---------- helpers ----------

def describe_files(paths: List[str]) -> str:
    """Turn uploaded files into context the agent can use."""
    parts = []
    for path in paths or []:
        if not path or not os.path.exists(path):
            continue
        name = os.path.basename(path)
        ext = os.path.splitext(name)[1].lower()
        try:
            if ext in IMAGE_EXTS:
                with open(path, "rb") as f:
                    data = base64.b64encode(f.read()).decode("utf-8")
                parts.append(f"[UPLOADED IMAGE: {name}] - File path: {path} - Base64 data: {data}")
            elif ext in TEXT_EXTS:
                with open(path, "r", encoding="utf-8") as f:
                    parts.append(f"[UPLOADED TEXT FILE: {name}]\nContent:\n{f.read()}")
            elif ext == ".csv":
                parts.append(f"[UPLOADED CSV FILE: {name}] - File path: {path}")
            elif ext in {".xlsx", ".xls"}:
                parts.append(f"[UPLOADED EXCEL FILE: {name}] - File path: {path}")
            else:
                parts.append(f"[UPLOADED FILE: {name}] - File path: {path}")
        except Exception as e:
            parts.append(f"[ERROR READING FILE: {name}] - {e}")
    return "\n\n".join(parts)


def split_answer(text: str) -> Tuple[str, str]:
    """Split model output into (reasoning, answer) around 'FINAL ANSWER:'."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    match = re.search(r"FINAL ANSWER:\s*", text, flags=re.IGNORECASE)
    if not match:
        return "", text
    return text[: match.start()].strip(), text[match.end():].strip().strip("*").strip()


def short(value, limit: int = 600) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    text = text.replace("\\n", "\n")
    return text if len(text) <= limit else text[:limit].rstrip() + " …"


def content_text(content) -> str:
    """Plain text of a chat message's content (str, file dict, or list of parts)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(content_text(part) for part in content)
    if isinstance(content, dict):
        if content.get("type") == "text" or "text" in content:
            return str(content.get("text", ""))
        file = content.get("file") or content
        path = file.get("path") if isinstance(file, dict) else None
        if path:
            return f"📎 {os.path.basename(str(path))}"
    return str(content)


def model_label() -> str:
    provider = os.environ.get("LLM_PROVIDER", "gemini")
    model = os.environ.get("LLM_MODEL") or "default"
    return f"{provider} · {model.split('/')[-1]}"


# ---------- app ----------

def build_ui() -> gr.Blocks:
    graph = build_graph()

    def add_user_message(message: dict, history: List[Message]):
        text = (message or {}).get("text", "").strip()
        files = (message or {}).get("files", []) or []
        if not text and not files:
            return gr.update(), history, None
        for f in files:
            history = history + [{"role": "user", "content": {"path": f}}]
        if text:
            history = history + [{"role": "user", "content": text}]
        pending = {"text": text, "files": files}
        return gr.update(value=None, interactive=False), history, pending

    def use_example(evt: gr.SelectData, history: List[Message]):
        text = evt.value["text"]
        return history + [{"role": "user", "content": text}], {"text": text, "files": []}

    def respond(history: List[Message], pending: Optional[dict]):
        if not pending:
            yield history
            return
        prompt = "\n\n".join(p for p in (pending["text"], describe_files(pending["files"])) if p)
        steps: Dict[str, int] = {}  # tool_call_id -> index in history
        try:
            for update in graph.stream(
                {"messages": [HumanMessage(content=prompt)]}, stream_mode="updates"
            ):
                for node, data in update.items():
                    msg = data["messages"][-1]
                    if node == "assistant" and getattr(msg, "tool_calls", None):
                        for call in msg.tool_calls:
                            icon = TOOL_ICONS.get(call["name"], "🛠️")
                            args = ", ".join(f"{k}={short(v, 80)}" for k, v in call["args"].items())
                            history = history + [{
                                "role": "assistant",
                                "content": f"`{call['name']}({args})`",
                                "metadata": {"title": f"{icon} {call['name']}", "status": "pending"},
                            }]
                            steps[call["id"]] = len(history) - 1
                        yield history
                    elif node == "tools":
                        for tool_msg in data["messages"]:
                            idx = steps.get(getattr(tool_msg, "tool_call_id", None))
                            if idx is None:
                                continue
                            step = dict(history[idx])
                            step["content"] = f"{step['content']}\n\n{short(message_text(tool_msg))}"
                            step["metadata"] = {**step["metadata"], "status": "done"}
                            history = history[:idx] + [step] + history[idx + 1:]
                        yield history
                    elif node == "assistant":
                        reasoning, answer = split_answer(message_text(msg))
                        if reasoning:
                            history = history + [{
                                "role": "assistant",
                                "content": reasoning,
                                "metadata": {"title": "💭 Reasoning", "status": "done"},
                            }]
                        history = history + [{"role": "assistant", "content": answer or "_(no answer)_"}]
                        yield history
        except Exception as e:
            traceback.print_exc()
            history = history + [{"role": "assistant", "content": f"⚠️ **Error:** {e}"}]
            yield history

    def export_chat(history: List[Message]):
        if not history:
            return gr.update(value=None)
        now = datetime.datetime.now()
        lines = [f"# {APP_TITLE} - Conversation", f"_{now:%Y-%m-%d %H:%M}_", ""]
        for msg in history:
            content = content_text(msg["content"])
            title = (msg.get("metadata") or {}).get("title")
            who = "You" if msg["role"] == "user" else (title or "Bobo")
            lines += [f"**{who}:** {content}", ""]
        f = tempfile.NamedTemporaryFile(
            "w", suffix=f"_bobo_{now:%Y%m%d_%H%M%S}.md", delete=False, encoding="utf-8"
        )
        f.write("\n".join(lines))
        f.close()
        return gr.update(value=f.name)

    with gr.Blocks(title=APP_TITLE, fill_height=True) as demo:
        with open(AVATAR, "r", encoding="utf-8") as svg:
            logo = "data:image/svg+xml;base64," + base64.b64encode(svg.read().encode()).decode()
        gr.HTML(
            f"""<div id="header">
                <img src="{logo}" alt="Bobo"/>
                <div><h1>{APP_TITLE}</h1>
                <p>{SUBTITLE}</p></div>
                <span class="badge">{model_label()}</span>
            </div>"""
        )
        chat = gr.Chatbot(
            elem_id="chat",
            show_label=False,
            scale=1,
            min_height=420,
            avatar_images=(None, AVATAR),
            placeholder="<h3 style='margin-bottom:4px'>Hi, I'm Bobo 👋</h3>Ask me anything, or attach a file.",
            examples=EXAMPLES,
            buttons=["copy"],
            layout="bubble",
        )
        box = gr.MultimodalTextbox(
            elem_id="input",
            show_label=False,
            placeholder="Message Bobo…  (attach files with 📎)",
            file_count="multiple",
            file_types=UPLOAD_TYPES,
            sources=["upload"],
            submit_btn=True,
            autofocus=True,
            max_lines=8,
        )
        with gr.Row(elem_id="toolbar"):
            new_chat = gr.Button("🗒️ New chat", size="sm", variant="secondary")
            download = gr.DownloadButton("⬇️ Export chat", size="sm", variant="secondary")

        pending = gr.State(None)

        box.submit(
            add_user_message, [box, chat], [box, chat, pending], queue=False
        ).then(respond, [chat, pending], chat).then(
            lambda: gr.update(interactive=True), None, box
        ).then(export_chat, chat, download)

        chat.example_select(use_example, chat, [chat, pending], queue=False).then(
            respond, [chat, pending], chat
        ).then(export_chat, chat, download)

        new_chat.click(lambda: ([], None, gr.update(value=None)), None, [chat, pending, download], queue=False)

    return demo


if __name__ == "__main__":
    build_ui().launch(
        server_name="0.0.0.0",
        # Render and similar hosts tell the app which port to use
        server_port=int(os.environ["PORT"]) if os.environ.get("PORT") else None,
        show_error=True,
        inbrowser=not os.environ.get("PORT"),
        theme=THEME,
        css=CSS,
        allowed_paths=[os.path.join(BASE_DIR, "assets")],
    )
