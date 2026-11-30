"""The chatbot service: persona prompt, RAG retrieval, memory and streaming."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Literal

from .config import Settings, get_settings
from .memory import SessionMemory

logger = logging.getLogger(__name__)

EventType = Literal["sources", "token", "done", "error"]


@dataclass
class StreamEvent:
    type: EventType
    text: str = ""
    sources: list[str] = field(default_factory=list)
    reply: str = ""
    error: str = ""


@dataclass
class ChatResult:
    reply: str
    sources: list[str] = field(default_factory=list)


REFUSAL_MESSAGE = (
    "I'm a costume and fashion expert, so I can only help with topics like "
    "costume history, styling, fabrics, accessories and cosplay design. "
    "Ask me something in that area and I'd be glad to help!"
)


class ChatbotService:
    """Coordinates the LLM, retriever and session memory.

    Heavy LangChain objects are created lazily so importing the app (and
    running health checks or tests) never requires network access or an
    API key.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        memory: SessionMemory | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.memory = memory or SessionMemory(self.settings.history_limit)
        self._llm = None
        self._retriever = None
        self._retriever_loaded = False
        self._blocked_pattern = self._compile_blocked_pattern()

    def _compile_blocked_pattern(self) -> re.Pattern[str] | None:
        topics = [topic for topic in self.settings.blocked_topic_list if topic]
        if not topics:
            return None
        alternatives = "|".join(re.escape(topic) for topic in topics)
        return re.compile(rf"(?<!\w)(?:{alternatives})(?!\w)", re.IGNORECASE)

    # ------------------------------------------------------------------
    # Lazy providers
    # ------------------------------------------------------------------
    def _ensure_llm(self):
        if self._llm is None:
            if not self.settings.openai_api_key:
                raise RuntimeError(
                    "OPENAI_API_KEY is not set. Copy .env.example to .env and "
                    "add your key."
                )
            from langchain_openai import ChatOpenAI

            self._llm = ChatOpenAI(
                model=self.settings.model,
                temperature=self.settings.temperature,
                api_key=self.settings.openai_api_key,
                timeout=self.settings.request_timeout,
            )
        return self._llm

    def _ensure_retriever(self):
        if self._retriever_loaded:
            return self._retriever

        self._retriever_loaded = True
        persist_dir = Path(self.settings.persist_dir)
        if not persist_dir.exists() or not any(persist_dir.iterdir()):
            logger.info("No vector store at %s; RAG disabled.", persist_dir)
            return None

        try:
            from langchain_chroma import Chroma
            from langchain_openai import OpenAIEmbeddings

            embeddings = OpenAIEmbeddings(
                api_key=self.settings.openai_api_key,
                timeout=self.settings.request_timeout,
            )
            vectorstore = Chroma(
                collection_name=self.settings.collection,
                persist_directory=str(persist_dir),
                embedding_function=embeddings,
            )
            self._retriever = vectorstore.as_retriever(
                search_kwargs={"k": self.settings.retrieval_k}
            )
        except Exception:  # pragma: no cover - depends on local setup
            logger.exception("Could not initialise the retriever; RAG disabled.")
            self._retriever = None
        return self._retriever

    def rag_ready(self) -> bool:
        persist_dir = Path(self.settings.persist_dir)
        return persist_dir.exists() and any(persist_dir.iterdir())

    # ------------------------------------------------------------------
    # Guardrails
    # ------------------------------------------------------------------
    def _off_topic_refusal(self, message: str) -> str | None:
        if not self.settings.enforce_domain or self._blocked_pattern is None:
            return None
        if self._blocked_pattern.search(message):
            return REFUSAL_MESSAGE
        return None

    def _ensure_citations(self, reply: str, sources: list[str]) -> str:
        if not self.settings.cite_sources or not sources:
            return reply
        cited = any(f"[{source}]" in reply for source in sources)
        if cited:
            return reply
        citations = ", ".join(f"[{source}]" for source in sources)
        return f"{reply.rstrip()}\n\nSources: {citations}"

    # ------------------------------------------------------------------
    # Retrieval + prompt
    # ------------------------------------------------------------------
    def _retrieve(self, query: str):
        retriever = self._ensure_retriever()
        if retriever is None:
            return []
        try:
            return retriever.invoke(query)
        except Exception:  # pragma: no cover - depends on local setup
            logger.exception("Retrieval failed; answering without context.")
            return []

    def _format_context(self, documents) -> tuple[str, list[str]]:
        if not documents:
            return "", []

        blocks: list[str] = []
        sources: list[str] = []
        budget = self.settings.max_context_chars
        used = 0
        for document in documents:
            source = Path(str(document.metadata.get("source", "unknown"))).name
            text = (document.page_content or "").strip()
            if not text:
                continue
            block = f"[{source}]\n{text}"
            if used + len(block) > budget:
                remaining = budget - used
                if remaining <= 0:
                    break
                block = block[:remaining]
            blocks.append(block)
            used += len(block)
            if source not in sources:
                sources.append(source)
        return "\n\n---\n\n".join(blocks), sources

    def _system_prompt(self, context: str, sources: list[str]) -> str:
        s = self.settings
        lines = [
            f"You are a warm, knowledgeable {s.app_name} assistant and a true "
            "domain expert in costumes and fashion.",
            f"Your scope is: {s.domain_scope}.",
            "Answer in a helpful, expert voice. Be specific and practical, and "
            "prefer concrete fabrics, silhouettes, eras and styling tips.",
            "If a request is clearly outside your scope, politely refuse in one "
            "or two sentences and invite a costume/fashion question instead.",
        ]
        if s.blocked_topics:
            lines.append(
                "Never help with these unrelated topics: "
                f"{s.blocked_topics}."
            )
        if context:
            lines.extend(
                [
                    "",
                    "Use the following knowledge-base excerpts when relevant.",
                    "When you rely on an excerpt, cite its filename in square "
                    "brackets, e.g. [costume-history.md]. Never invent sources.",
                    "",
                    "<<<CONTEXT",
                    context,
                    "CONTEXT>>>",
                ]
            )
        elif sources:
            lines.append(f"Available sources: {', '.join(sources)}.")
        return "\n".join(lines)

    def _history_within_budget(self, session_id: str) -> list[dict[str, str]]:
        history = self.memory.history(session_id)
        budget = self.settings.max_history_chars
        if not budget:
            return history
        trimmed: list[dict[str, str]] = []
        used = 0
        for entry in reversed(history):
            size = len(entry.get("content", ""))
            if trimmed and used + size > budget:
                break
            trimmed.append(entry)
            used += size
        trimmed.reverse()
        return trimmed

    def _build_messages(self, message: str, session_id: str, context: str, sources: list[str]):
        from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

        messages = [SystemMessage(content=self._system_prompt(context, sources))]
        for entry in self._history_within_budget(session_id):
            role = entry.get("role")
            content = entry.get("content", "")
            if role == "user":
                messages.append(HumanMessage(content=content))
            elif role == "assistant":
                messages.append(AIMessage(content=content))
        messages.append(HumanMessage(content=message))
        return messages

    @staticmethod
    def _chunk_text(chunk) -> str:
        content = getattr(chunk, "content", "")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict) and item.get("type") == "text":
                    parts.append(str(item.get("text", "")))
            return "".join(parts)
        return str(content or "")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def answer(self, message: str, session_id: str = "default") -> ChatResult:
        refusal = self._off_topic_refusal(message)
        if refusal:
            self.memory.add(session_id, "user", message)
            self.memory.add(session_id, "assistant", refusal)
            return ChatResult(reply=refusal, sources=[])

        documents = self._retrieve(message)
        context, sources = self._format_context(documents)
        messages = self._build_messages(message, session_id, context, sources)

        llm = self._ensure_llm()
        response = llm.invoke(messages)
        reply = self._chunk_text(response).strip() or "I'm sorry, I couldn't generate a reply."
        reply = self._ensure_citations(reply, sources)

        self.memory.add(session_id, "user", message)
        self.memory.add(session_id, "assistant", reply)
        return ChatResult(reply=reply, sources=sources)

    def stream(self, message: str, session_id: str = "default") -> Iterator[StreamEvent]:
        refusal = self._off_topic_refusal(message)
        if refusal:
            self.memory.add(session_id, "user", message)
            self.memory.add(session_id, "assistant", refusal)
            yield StreamEvent(type="sources", sources=[])
            yield StreamEvent(type="token", text=refusal)
            yield StreamEvent(type="done", reply=refusal)
            return

        try:
            documents = self._retrieve(message)
            context, sources = self._format_context(documents)
            messages = self._build_messages(message, session_id, context, sources)
            llm = self._ensure_llm()
        except Exception as exc:  # pragma: no cover - depends on local setup
            logger.exception("Chat setup failed.")
            yield StreamEvent(type="error", error=str(exc))
            return

        yield StreamEvent(type="sources", sources=sources)

        parts: list[str] = []
        try:
            for chunk in llm.stream(messages):
                text = self._chunk_text(chunk)
                if not text:
                    continue
                parts.append(text)
                yield StreamEvent(type="token", text=text)
        except Exception as exc:  # pragma: no cover - depends on local setup
            logger.exception("Streaming failed.")
            yield StreamEvent(type="error", error=str(exc))
            return

        reply = "".join(parts).strip()
        if not reply:
            reply = "I'm sorry, I couldn't generate a reply."
        reply = self._ensure_citations(reply, sources)
        self.memory.add(session_id, "user", message)
        self.memory.add(session_id, "assistant", reply)
        yield StreamEvent(type="done", reply=reply, sources=sources)
