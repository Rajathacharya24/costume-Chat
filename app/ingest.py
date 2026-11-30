"""Load, chunk and embed knowledge-base documents into Chroma.

Usage:
    python -m app.ingest [--reset] [--data-dir data] [--persist-dir chroma_db]
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from .config import Settings, get_settings

logger = logging.getLogger(__name__)

SUPPORTED_SUFFIXES = {".txt", ".md", ".markdown"}
PDF_SUFFIXES = {".pdf"}


def _load_pdf(path: Path):
    from langchain_core.documents import Document

    try:
        from pypdf import PdfReader
    except ImportError:
        logger.warning("Skipping %s: install pypdf to index PDFs.", path)
        return []

    documents = []
    reader = PdfReader(str(path))
    for page_number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if not text:
            continue
        documents.append(
            Document(
                page_content=text,
                metadata={
                    "source": str(path),
                    "title": path.stem,
                    "page": page_number,
                },
            )
        )
    return documents


def load_documents(data_dir: str | Path):
    """Read every supported file under ``data_dir`` into LangChain Documents."""

    from langchain_core.documents import Document

    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(f"Data directory not found: {root}")

    documents = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix in PDF_SUFFIXES:
            documents.extend(_load_pdf(path))
            continue
        if suffix not in SUPPORTED_SUFFIXES:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore").strip()
        if not text:
            continue
        documents.append(
            Document(page_content=text, metadata={"source": str(path), "title": path.stem})
        )
    return documents


def ingest(settings: Settings | None = None, reset: bool = False) -> int:
    """Chunk, embed and persist all documents. Returns the chunk count."""

    settings = settings or get_settings()
    if not settings.openai_api_key:
        raise RuntimeError("OPENAI_API_KEY is not set; cannot create embeddings.")

    from langchain_chroma import Chroma
    from langchain_openai import OpenAIEmbeddings
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    documents = load_documents(settings.data_dir)
    if not documents:
        logger.warning(
            "No .txt/.md files found in %s. Add documents and run again.",
            settings.data_dir,
        )
        return 0

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        add_start_index=True,
    )
    chunks = splitter.split_documents(documents)

    embeddings = OpenAIEmbeddings(
        api_key=settings.openai_api_key,
        timeout=settings.request_timeout,
    )

    if reset:
        try:
            existing = Chroma(
                collection_name=settings.collection,
                persist_directory=settings.persist_dir,
                embedding_function=embeddings,
            )
            existing.delete_collection()
            logger.info("Deleted existing collection '%s'.", settings.collection)
        except Exception:  # pragma: no cover - collection may not exist
            logger.debug("No existing collection to delete.", exc_info=True)

    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=settings.collection,
        persist_directory=settings.persist_dir,
    )
    logger.info(
        "Indexed %d chunks from %d files into %s/%s.",
        len(chunks),
        len(documents),
        settings.persist_dir,
        settings.collection,
    )
    return len(chunks)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the costume-Chat knowledge base.")
    parser.add_argument("--data-dir", default=None, help="Directory with .txt/.md files.")
    parser.add_argument("--persist-dir", default=None, help="Chroma storage directory.")
    parser.add_argument("--collection", default=None, help="Chroma collection name.")
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Delete the existing collection before indexing.",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    settings = get_settings()
    updates = {}
    if args.data_dir:
        updates["data_dir"] = args.data_dir
    if args.persist_dir:
        updates["persist_dir"] = args.persist_dir
    if args.collection:
        updates["collection"] = args.collection
    if updates:
        settings = settings.model_copy(update=updates)

    count = ingest(settings, reset=args.reset)
    print(f"Done. {count} chunk(s) indexed.")


if __name__ == "__main__":
    main()
