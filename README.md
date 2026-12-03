---
title: Bobo
emoji: 🤖
colorFrom: indigo
colorTo: blue
sdk: gradio
sdk_version: 6.33.0
app_file: app.py
pinned: false
hf_oauth: true
hf_oauth_expiration_minutes: 480
---

# 🤖 Bobo

**[▶ Live demo](https://bobo-gz3g.onrender.com)** (free instance: the first load after a quiet period can take about a minute)

![Bobo answering questions with web search and a math tool](assets/screenshot.png)

A tool-using AI assistant. Bobo reads your question, searches the web when needed, runs code, inspects files and images, and returns a short, precise answer.

Built on LangGraph. The LLM provider and model are chosen in `.env`: local models via Ollama, Google Gemini, Groq, or any OpenAI-compatible API.

## What it can do

| Category | Tools |
|---|---|
| Search | Web (Tavily), Wikipedia, arXiv |
| Code | Run Python, Bash, SQL, C, Java |
| Files | CSV / Excel summaries, file download, OCR |
| Images | Analysis, rotate/crop/filter, drawing, combining |
| Math | Basic arithmetic, power, modulus, square root |

## How it works

```
Question ─► retriever ─► assistant ⇄ tools ─► Answer
```

1. **retriever** – finds the most similar example in the Supabase vector store and adds it to the context.
2. **assistant** – the LLM reads the question and the example, then answers or calls a tool.
3. **tools** – the requested tool runs and its result goes back to the LLM. When the LLM stops calling tools, the answer is ready.

## Setup

Python 3.11 is recommended.

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install sentence-transformers   # embeddings for the Supabase retriever
```

The OCR tool also needs [Tesseract](https://github.com/tesseract-ocr/tesseract) installed.

### Environment variables

```bash
cp .env.example .env
```

| Variable | Description |
|---|---|
| `LLM_PROVIDER` | `ollama`, `gemini`, `groq` or `openai` (any OpenAI-compatible API, e.g. OpenRouter) |
| `LLM_MODEL` | Model name; leave empty for the provider default |
| `LLM_FALLBACK_MODELS` | Models tried in order when the main one fails; `provider:model` for another provider |
| `LLM_TIMEOUT` / `LLM_MAX_RETRIES` | Per-request timeout (seconds) and retries before moving to a fallback |
| `OLLAMA_*` | Ollama server URL, context size, reasoning mode |
| `GOOGLE_API_KEY` | [AI Studio](https://aistudio.google.com/apikey) key (Gemini) |
| `TAVILY_API_KEY` | [Tavily](https://app.tavily.com) key (web search) |
| `SUPABASE_URL` / `SUPABASE_SERVICE_ROLE_KEY` | Supabase project URL and secret key |
| `USE_RETRIEVER` | `false` skips the Supabase example retriever (no embedding model or database needed) |
| `EMBEDDING_BACKEND` | `local` (sentence-transformers, needs PyTorch) or `api` (Hugging Face Inference API, needs `HF_TOKEN` with paid credits); auto-detected if empty |
| `PUBLIC_DEMO` | `true` for public deployments: disables code execution and restricts file access |

### LLM notes

- **Ollama** – free and unlimited, runs on your machine: install [Ollama](https://ollama.com) and `ollama pull <model>`. The agent sends long prompts (tool definitions + search results), so it needs a model that fits fully in GPU memory with a large context; small GPUs will be slow.
- **Gemini** – the free tier is limited per model per day; list several models in `LLM_FALLBACK_MODELS` to spread the quota.

### Supabase

1. Create a Supabase project and run [`supabase_setup.sql`](supabase_setup.sql) in the **SQL Editor**.
2. Load the example question store (embeddings are precomputed):

```bash
python load_supabase.py
```

## Running

```bash
python app.py              # chat UI → http://localhost:7860
python evaluation_app.py   # benchmark evaluation UI
```

## Deploying to Render (free)

The repo includes a `Dockerfile` and a `render.yaml` Blueprint.

1. On [render.com](https://render.com), choose **New → Blueprint** and select this repository.
2. Fill in the secret values it asks for: `GROQ_API_KEY` and `TAVILY_API_KEY`.
3. Deploy. Every push to `main` redeploys automatically.

The container runs in **public demo mode** (`PUBLIC_DEMO=true`):

- the code-execution tool is disabled, because it runs inside the app process and could read the API keys;
- tools may only read uploaded or downloaded files;
- the Supabase retriever is off (`USE_RETRIEVER=false`): it only adds benchmark examples, and skipping it means no embedding model, no PyTorch and no database key on the server, so the app fits in the free 512 MB instance.

Free instances sleep after 15 minutes without traffic; the first request after that takes about a minute.

## Project structure

```
├── app.py                 # Chat UI (Gradio)
├── Dockerfile             # Container for Render
├── render.yaml            # Render Blueprint
├── evaluation_app.py      # Benchmark evaluation UI
├── agent.py               # Tools, LLM selection, LangGraph graph
├── code_interpreter.py    # Multi-language code runner
├── image_processing.py    # Image helpers
├── system_prompt.txt      # System prompt
├── supabase_setup.sql     # Table + search function
├── load_supabase.py       # Loads data into Supabase
├── supabase_docs.csv      # Example questions + embeddings
└── metadata.jsonl         # Benchmark question data
```

## License

[MIT](LICENSE)
