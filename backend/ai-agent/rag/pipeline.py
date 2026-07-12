"""
GlobeX AI — RAG Pipeline (Real ChromaDB)
==========================================
Provides retrieval-augmented generation using ChromaDB for semantic
search over the trade knowledge base.

Falls back gracefully if ChromaDB is unavailable — agents continue
without RAG context rather than crashing.
"""
from __future__ import annotations

import hashlib
from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings

from rag.knowledge_base import TRADE_DOCUMENTS
from utils.config import get_settings
from utils.logger import get_logger

log = get_logger(__name__)
settings = get_settings()

COLLECTION_NAME = "globex_trade_knowledge"


class RAGPipeline:
    """
    ChromaDB-backed RAG pipeline.
    Embeds and retrieves trade knowledge documents for grounding agent
    responses.
    """

    def __init__(self) -> None:
        self._client: chromadb.ClientAPI | None = None
        self._collection: Any = None
        self._ready = False

    async def initialise(self) -> None:
        """Set up ChromaDB client and seed the collection if empty."""
        try:
            chroma_dir = getattr(settings, "chroma_persist_dir", "./chroma_data")
            self._client = chromadb.Client(ChromaSettings(
                anonymized_telemetry=False,
            ))

            self._collection = self._client.get_or_create_collection(
                name=COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"},
            )

            # Seed documents if collection is empty
            if self._collection.count() == 0:
                await self._seed_documents()

            self._ready = True
            log.info(
                "RAG pipeline initialised",
                collection=COLLECTION_NAME,
                documents=self._collection.count(),
            )
        except Exception as exc:
            log.error("RAG initialisation failed — running without RAG", error=str(exc)[:200])
            self._ready = False

    async def _seed_documents(self) -> None:
        """Load trade knowledge documents into ChromaDB."""
        if not self._collection:
            return

        ids = []
        documents = []
        metadatas = []

        for doc in TRADE_DOCUMENTS:
            doc_id = doc.get("id", hashlib.md5(doc["content"].encode()).hexdigest())
            ids.append(doc_id)
            documents.append(doc["content"].strip())
            metadatas.append({
                "title": doc.get("title", "Trade Knowledge"),
                "category": doc.get("category", "general"),
            })

        if ids:
            self._collection.add(
                ids=ids,
                documents=documents,
                metadatas=metadatas,
            )
            log.info("RAG seeded with trade documents", count=len(ids))

    async def retrieve(
        self,
        query: str,
        k: int | None = None,
        category_filter: str | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve relevant documents for a query."""
        if not self._ready or not self._collection:
            log.warning("RAG not ready — returning empty results")
            return []

        n_results = k or 3
        where_filter = None
        if category_filter:
            where_filter = {"category": category_filter}

        try:
            results = self._collection.query(
                query_texts=[query],
                n_results=n_results,
                where=where_filter,
            )

            chunks = []
            if results and results.get("documents"):
                docs = results["documents"][0]
                metas = results["metadatas"][0] if results.get("metadatas") else [{}] * len(docs)
                distances = results["distances"][0] if results.get("distances") else [0.0] * len(docs)

                for doc, meta, dist in zip(docs, metas, distances):
                    chunks.append({
                        "content": doc,
                        "metadata": meta,
                        "distance": dist,
                    })

            return chunks
        except Exception as exc:
            log.error("RAG retrieval failed", error=str(exc)[:200], query=query[:80])
            return []

    async def format_context(self, query: str, category_filter: str | None = None) -> str:
        """Return formatted context string for prompt injection."""
        chunks = await self.retrieve(query, category_filter=category_filter)
        if not chunks:
            return ""

        sections = []
        for c in chunks:
            title = c["metadata"].get("title", "Trade Knowledge")
            sections.append(f"### {title}\n{c['content']}")
        return "\n\n---\n\n".join(sections)

    async def add_document(self, doc: dict) -> None:
        """Add a single document to the knowledge base."""
        if not self._ready or not self._collection:
            log.warning("RAG not ready — cannot add document")
            return

        doc_id = doc.get("id", hashlib.md5(doc["content"].encode()).hexdigest())
        try:
            self._collection.add(
                ids=[doc_id],
                documents=[doc["content"].strip()],
                metadatas=[{
                    "title": doc.get("title", "Trade Knowledge"),
                    "category": doc.get("category", "general"),
                }],
            )
        except Exception as exc:
            log.error("Failed to add RAG document", error=str(exc)[:200])

    @property
    def document_count(self) -> int:
        if not self._ready or not self._collection:
            return 0
        try:
            return self._collection.count()
        except Exception:
            return 0


rag_pipeline = RAGPipeline()
