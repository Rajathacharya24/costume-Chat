# costume-Chat

A domain-expert AI chatbot for costumes and fashion. It answers questions,
gives styling advice, and can ground its answers in your own knowledge base
via retrieval-augmented generation (RAG).

Built with **Python**, **FastAPI**, **LangChain**, **Chroma** and a lightweight
HTML/JS chat UI.

## Features

- Expert persona with on-domain guardrails
- Streaming responses (Server-Sent Events)
- Per-session conversation memory
- Optional RAG over your own documents
- Minimal web UI and a clean, documented API

## Project layout

```
costume-Chat/
├── app/
│   ├── main.py        # FastAPI app, routes, static UI
│   ├── config.py      # Settings loaded from environment
│   ├── schemas.py     # Request/response models
│   ├── memory.py      # In-memory session history
│   ├── chain.py       # LangChain LLM + retriever + persona prompt
│   └── ingest.py      # Load/chunk/embed docs into Chroma
├── data/              # Put .txt/.md knowledge files here
├── static/
│   └── index.html     # Chat UI
├── .env.example
├── requirements.txt
├── Dockerfile
├── PLAN.md            # Detailed build roadmap
└── README.md
```

## Quickstart

```bash
# 1. Create a virtualenv
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure secrets
cp .env.example .env
# then edit .env and set OPENAI_API_KEY

# 4. (Optional) Build the knowledge base
mkdir -p data
# add your .txt/.md files to data/
python -m app.ingest

# 5. Run the server
uvicorn app.main:app --reload
```

Open <http://localhost:8000> to chat. Interactive API docs are at
<http://localhost:8000/docs>.

## API

| Method | Path          | Description                          |
|--------|---------------|--------------------------------------|
| GET    | `/`           | Chat UI                              |
| GET    | `/health`     | Health check + RAG status            |
| POST   | `/chat`       | One-shot JSON reply                  |
| POST   | `/chat/stream`| Streaming reply (SSE)                |
| POST   | `/reset`      | Clear a session's history            |

### Example

```bash
curl -N -X POST http://localhost:8000/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"message": "What should I wear to a 1920s themed party?", "session_id": "demo"}'
```

## Configuration

All settings live in `app/config.py` and are read from the environment
(see `.env.example`):

| Variable          | Default                    | Purpose                       |
|-------------------|----------------------------|-------------------------------|
| `OPENAI_API_KEY`  | —                          | LLM + embeddings API key      |
| `MODEL`           | `gpt-4o-mini`              | Chat model                    |
| `TEMPERATURE`     | `0.7`                      | Sampling temperature          |
| `PERSIST_DIR`     | `./chroma_db`              | Chroma storage directory      |
| `COLLECTION`      | `costume_knowledge`        | Chroma collection name        |
| `DATA_DIR`        | `./data`                   | Source documents for ingest   |
| `API_KEY`         | —                          | Enables API-key auth when set |
| `RATE_LIMIT_PER_MINUTE` | `60`                 | Per-client request limit      |

### Authentication

If `API_KEY` is set, protected routes (`/chat`, `/chat/stream`, `/reset`,
`/metrics`) require an `X-API-Key` header (or `Authorization: Bearer …`).
The web UI detects this via `/health` and shows a login form; the key is
kept in `sessionStorage` and cleared on logout or when the server rejects it.
Leave `API_KEY` unset to run the UI without a login.

## Roadmap

- [x] M1 — Project skeleton, streaming chat, memory
- [x] M2 — RAG ingestion + retrieval
- [ ] M3 — Domain guardrails + answer citations
- [ ] M4 — Evaluation set, Docker deploy, rate limiting

See [PLAN.md](PLAN.md) for the full plan.
