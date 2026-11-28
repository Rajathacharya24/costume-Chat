# Build Plan — costume-Chat

A step-by-step roadmap for a domain-expert AI chatbot (costumes & fashion).

## Goal

A FastAPI + LangChain service that answers costume/fashion questions in an
expert voice, remembers the conversation, and can ground answers in a custom
knowledge base using RAG.

## Architecture

```
Browser UI
   │  POST /chat/stream (SSE)
   ▼
FastAPI (app/main.py)
   │
   ▼
ChatbotService (app/chain.py)
   ├─ Session history   (app/memory.py)
   ├─ Retriever         (Chroma + OpenAI embeddings)
   ├─ Prompt            (expert persona + retrieved context)
   └─ LLM               (streamed tokens)
```

## Phases

### M1 — Skeleton & streaming chat ✅
- [x] FastAPI app with `/health`, `/chat`, `/chat/stream`, `/reset`
- [x] Settings via environment variables
- [x] LangChain chat model wired up with a persona prompt
- [x] In-memory session memory
- [x] Minimal HTML/JS chat UI

### M2 — Knowledge base (RAG) ✅
- [x] `app/ingest.py` loads `.txt`/`.md` from `data/`
- [x] Chunk with `RecursiveCharacterTextSplitter`
- [x] Embed into Chroma (persisted to disk)
- [x] Retriever injects top-k context into the prompt

### M3 — Quality & guardrails
- [ ] Refuse off-domain requests (configurable scope)
- [ ] Cite source documents in answers
- [ ] Prompt tuning against a test set of 20–30 Q&A pairs
- [ ] Cap history length / token budget

### M4 — Ship it
- [ ] Docker image + compose
- [ ] Deploy to Fly.io / Render / Railway
- [ ] API-key auth and rate limiting
- [ ] Logging, metrics, and error handling
- [ ] Automated tests (pytest + httpx)

## Data ingestion

1. Drop source files into `data/` (`.txt`, `.md`).
2. Run `python -m app.ingest`.
3. Documents are chunked, embedded, and stored in `./chroma_db`.
4. At query time the retriever fetches the most relevant chunks.

> To support PDFs, add `pypdf` and load with `PyPDFLoader`.

## Evaluation

- Curate 20–30 representative questions with expected answers.
- Track: relevance, correctness, tone, and refusal behavior.
- Re-run after any prompt or model change.

## Open decisions

- Which documents form the costume knowledge base?
- Do we need per-user auth, or is anonymous sessions enough?
- Hosted LLM (OpenAI/Anthropic) vs. local model (Ollama)?
