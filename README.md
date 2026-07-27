# Context Heatmap

**A tool that shows *why* a RAG system answered the way it did** — not just
the answer, but which files, pages, paragraphs, slides, or spreadsheet rows
actually produced it, and which ones were silently ignored.

![Python](https://img.shields.io/badge/python-3.11+-blue)
![FastAPI](https://img.shields.io/badge/backend-FastAPI-009688)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
![Offline](https://img.shields.io/badge/inference-fully%20offline-orange)

> Most RAG demos are chatbots. This is a developer tool: point it at your
> documents, ask a question, and it visualizes the retrieval step itself —
> a relevance heatmap across every source, and a highlight over the exact
> paragraph that won.

---

## The problem this solves

Everyone builds RAG. Almost nobody can answer, when it gives a wrong or
weird answer: *which chunk confused the model? which chunk should have been
retrieved but wasn't? was the answer even grounded in the source at all?*

Context Heatmap makes retrieval visible instead of a black box.

## What it does

- Upload one or more files — **PDF, Word (.docx), PowerPoint (.pptx),
  Excel/CSV (.xlsx/.xls/.csv), or plain text/markdown** — mix and match,
  they all join one searchable workspace.
- Ask a question. It's answered by your own local LLM, grounded only in
  retrieved context.
- A sidebar ranks every page/paragraph/slide/row by relevance (🔥 hot,
  ❄ ignored) — across *all* uploaded files, not just one document.
- Click any result: PDFs get a pixel-accurate highlight box drawn over the
  exact paragraph; other formats show the winning snippet directly.

Runs **fully offline** against local GGUF models via `llama.cpp` — no data
leaves the machine it's running on.

## Architecture

```mermaid
flowchart LR
    subgraph Browser
        UI[index.html — PDF.js viewer + heatmap sidebar]
    end

    subgraph Backend [FastAPI backend]
        API[main.py]
        RAG[rag_engine.py — chunk store + retrieval]
        EX[extractors.py — pdf/docx/pptx/xlsx/txt]
    end

    subgraph Local Models [your own llama-server instances]
        EMB[Embedding model :8081]
        CHAT[Chat model :8080]
    end

    UI <--> API
    API --> EX
    EX --> RAG
    RAG <--> EMB
    RAG <--> CHAT
```

Each upload gets chunked by format (PDF → paragraph blocks with bounding
boxes, DOCX → paragraphs + table rows, PPTX → one chunk per slide, Excel/CSV
→ one chunk per row, text → paragraphs), embedded once, and cached in
memory. A question is embedded the same way and compared via cosine
similarity against every chunk across every file.

## Quickstart (local)

You need two things running: an **embedding model** and a **chat model**,
both served via `llama-server` (from [llama.cpp](https://github.com/ggml-org/llama.cpp)).

```bash
# 1. Get an embedding model (your chat models aren't built for this)
#    e.g. bge-base-en-v1.5-q8_0.gguf from
#    https://huggingface.co/CompendiumLabs/bge-base-en-v1.5-gguf

# 2. Start both servers (see start_llama_servers.bat for a Windows example)
llama-server -m chat-model.gguf -c 4096 --port 8080
llama-server -m bge-base-en-v1.5-q8_0.gguf --embeddings -c 512 --port 8081

# 3. Install deps and run the backend
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env   # edit if your model ports/paths differ
cd backend
uvicorn main:app --reload --port 5000
```

Open `http://127.0.0.1:5000`, upload some files, ask a question.

## Running with Docker

```bash
cp .env.example .env   # set CHAT_URL / EMBED_URL to wherever your models run
docker compose up --build
```

If your `llama-server` instances run on the host machine (not in Docker),
use `host.docker.internal` instead of `127.0.0.1` in `.env` — see the
comments in `docker-compose.yml`.

## Deploying it publicly

This app doesn't bundle an LLM — it's a thin client over whatever
OpenAI-compatible `/v1/chat/completions` and `/v1/embeddings` endpoints you
point `CHAT_URL` / `EMBED_URL` at. That means a public deploy has two moving
parts to decide on:

1. **Where the app itself runs** — any host that can run a Docker container
   or a Python process works (Render, Railway, Fly.io, a VPS, etc.). Use the
   included `Dockerfile`.
2. **Where the models run** — options, roughly cheapest/most-offline to
   easiest/most-managed:
   - Keep running `llama-server` on your own machine and tunnel it (e.g.
     `ngrok`, `cloudflared`) — free, but only live while your PC is on.
   - Rent a small cloud VM and run `llama-server` there instead.
   - Swap `CHAT_URL`/`EMBED_URL` for a hosted OpenAI-compatible API
     (OpenAI, Together, Groq, etc.) — costs per request, but no server to
     babysit. No code changes needed, just env vars.

### Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `CHAT_URL` | `http://127.0.0.1:8080` | OpenAI-compatible chat endpoint |
| `EMBED_URL` | `http://127.0.0.1:8081` | OpenAI-compatible embeddings endpoint |
| `APP_PASSWORD` | *(blank = open)* | If set, gates the whole site behind HTTP Basic Auth (browser's native login prompt, no app code needed) |
| `ALLOWED_ORIGINS` | `*` | Comma-separated allowed CORS origins for a public deploy |

**Important limitation for a public/multi-user deploy:** uploaded files and
their embeddings currently live in the backend process's memory (see
`rag_engine.py`), keyed by a `workspace_id`. This is fine for a single-user
demo or a personal tool, but it means: only run **one** `uvicorn` worker
(already set in the `Dockerfile`), and a restart clears all workspaces. For
real multi-user production use, `rag_engine.py`'s in-memory store would need
to move to Redis/Postgres + a vector index (e.g. FAISS/pgvector) — the
retrieval logic itself wouldn't need to change, just where it's persisted.

## Project structure

```
context-heatmap-rag/
├── backend/
│   ├── main.py          FastAPI app: upload/ask endpoints, optional auth gate, serves frontend
│   ├── rag_engine.py     workspace model: multi-file chunk store, embedding cache, retrieval
│   ├── extractors.py     one extractor per format: pdf/docx/pptx/xlsx/csv/txt
│   └── llm_client.py     HTTP calls to the two llama-server instances
├── frontend/
│   └── index.html        file list + PDF.js viewer + snippet cards + heatmap sidebar
├── Dockerfile
├── docker-compose.yml
├── .env.example
├── requirements.txt
└── start_llama_servers.bat
```

## Tuning notes

- **Chunk granularity**: one chunk per natural unit (PDF text block, DOCX
  paragraph, Excel row, PPTX slide). Adjust `MIN_CHUNK_CHARS` in
  `extractors.py` if chunks feel too fine or too coarse.
- **Top-k context**: `rag_engine.ask(..., top_k=6)` — raise for broader
  context, lower for tighter/faster answers.
- **Relevance thresholds**: the 🔥/❄ cutoffs live in `index.html`'s
  `tierColor` (0.65 / 0.45 cosine similarity) — tune once you see real
  scores from your embedding model, since cosine similarity scales
  differently across models.
- **Scanned PDFs**: this relies on a text layer; scanned image-only PDFs
  need OCR (e.g. Tesseract) as a preprocessing step first.

## License

MIT — see [LICENSE](LICENSE).
