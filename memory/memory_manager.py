"""
Long-term memory management using ChromaDB (or in-memory fallback).
Gives the agent the ability to remember and recall past experiences.
"""

import json
import hashlib
import datetime
from typing import Optional
from config.settings import settings


class MemoryManager:
    """
    Hybrid memory system:
    - Short-term: In-memory list of recent observations (last N turns)
    - Long-term: Vector store (ChromaDB) for semantic retrieval across sessions
    """

    def __init__(self):
        self.short_term: list[dict] = []
        self.max_short_term = 20
        self._collection = None
        self._embeddings = None
        self._backend = settings.MEMORY_BACKEND
        self._init_long_term()

    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------

    def _init_long_term(self):
        """Initialize the long-term vector store."""
        if self._backend == "chroma":
            try:
                import chromadb
                from langchain_openai import OpenAIEmbeddings

                client = chromadb.PersistentClient(path=settings.CHROMA_PERSIST_DIR)
                self._chroma_client = client
                self._collection = client.get_or_create_collection(
                    name="agent_memory",
                    metadata={"hnsw:space": "cosine"},
                )
                self._embeddings = OpenAIEmbeddings(
                    model=settings.EMBEDDING_MODEL,
                    openai_api_key=settings.OPENAI_API_KEY,
                )
                print("[Memory] ChromaDB long-term memory initialized.")
                return
            except Exception as e:
                print(f"[Memory] ChromaDB init failed ({e}), falling back to in-memory.")

        # Fallback: simple in-memory list
        self._backend = "in_memory"
        self._long_term: list[dict] = []
        print("[Memory] Using in-memory long-term memory (not persisted).")

    # ------------------------------------------------------------------
    # Store
    # ------------------------------------------------------------------

    def add_to_short_term(self, role: str, content: str):
        """Add an entry to short-term (recent context) memory."""
        self.short_term.append({
            "role": role,
            "content": content,
            "timestamp": datetime.datetime.utcnow().isoformat(),
        })
        # Trim to max size
        if len(self.short_term) > self.max_short_term:
            self.short_term = self.short_term[-self.max_short_term:]

    def store(self, content: str, metadata: Optional[dict] = None):
        """
        Persist an important memory to long-term storage.

        Args:
            content: The text to remember.
            metadata: Optional extra fields (e.g., goal, step, type).
        """
        meta = metadata or {}
        meta["timestamp"] = datetime.datetime.utcnow().isoformat()
        doc_id = hashlib.md5((content + meta["timestamp"]).encode()).hexdigest()

        if self._backend == "chroma" and self._collection and self._embeddings:
            try:
                embedding = self._embeddings.embed_query(content)
                self._collection.add(
                    ids=[doc_id],
                    embeddings=[embedding],
                    documents=[content],
                    metadatas=[meta],
                )
                return
            except Exception as e:
                print(f"[Memory] Store failed: {e}")

        # In-memory fallback
        self._long_term.append({"id": doc_id, "content": content, "meta": meta})

    # ------------------------------------------------------------------
    # Retrieve
    # ------------------------------------------------------------------

    def retrieve(self, query: str, n: int = None) -> list[str]:
        """
        Retrieve the most semantically relevant memories for a query.

        Args:
            query: The search query.
            n: Number of results (defaults to settings.MAX_MEMORY_RESULTS).

        Returns:
            List of relevant memory strings.
        """
        n = n or settings.MAX_MEMORY_RESULTS

        if self._backend == "chroma" and self._collection and self._embeddings:
            try:
                embedding = self._embeddings.embed_query(query)
                results = self._collection.query(
                    query_embeddings=[embedding],
                    n_results=min(n, self._collection.count() or 1),
                )
                docs = results.get("documents", [[]])[0]
                return docs
            except Exception as e:
                print(f"[Memory] Retrieval failed: {e}")

        # In-memory fallback: naive keyword match
        matches = []
        query_lower = query.lower()
        for entry in self._long_term:
            if any(word in entry["content"].lower() for word in query_lower.split()):
                matches.append(entry["content"])
        return matches[:n]

    # ------------------------------------------------------------------
    # Short-term helpers
    # ------------------------------------------------------------------

    def get_recent_context(self, n: int = 10) -> str:
        """Return the last N short-term entries as a formatted string."""
        recent = self.short_term[-n:]
        lines = []
        for entry in recent:
            lines.append(f"[{entry['role'].upper()}] {entry['content'][:300]}")
        return "\n".join(lines) if lines else "(no recent context)"

    def clear_short_term(self):
        self.short_term.clear()

    def summary_stats(self) -> dict:
        lt_count = (
            self._collection.count()
            if self._backend == "chroma" and self._collection
            else len(getattr(self, "_long_term", []))
        )
        return {
            "short_term_entries": len(self.short_term),
            "long_term_entries": lt_count,
            "backend": self._backend,
        }
