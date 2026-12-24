"""ChromaDB + Sentence Transformers vector store synced with SQLite."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from src.config import (
    CHROMA_COLLECTION_NAME,
    CHROMA_DIR,
    EMBEDDING_MODEL_NAME,
    RAG_TOP_K,
)
from src.validators import format_inr

if TYPE_CHECKING:
    from src.db import ExpenseDB


def build_expense_document(expense: dict[str, Any]) -> str:
    """Build searchable natural-language text for an expense record."""
    parts = [
        f"Category: {expense.get('category', '')}",
        f"Date: {expense.get('expense_date', '')}",
        f"Amount: {format_inr(expense.get('amount', 0))}",
    ]
    if expense.get("tag"):
        parts.append(f"Tag: {expense['tag']}")
    if expense.get("note"):
        parts.append(f"Note: {expense['note']}")
    if expense.get("receipt_text"):
        receipt_snippet = " ".join(str(expense["receipt_text"]).split())[:1000]
        parts.append(f"Receipt: {receipt_snippet}")
    return " | ".join(parts)


def build_expense_metadata(expense: dict[str, Any]) -> dict[str, Any]:
    """Build ChromaDB filterable metadata for an expense record."""
    exp_date = str(expense.get("expense_date", ""))
    return {
        "expense_id": int(expense["id"]),
        "category": str(expense.get("category", "")),
        "expense_date": exp_date,
        "month": exp_date[:7] if len(exp_date) >= 7 else "",
        "tag": str(expense.get("tag", "")),
        "amount": float(expense.get("amount", 0.0)),
    }


class ExpenseVectorStore:
    """Persistent ChromaDB store using local Sentence Transformer embeddings.

    Dependencies (`chromadb` and `sentence-transformers`) are imported lazily
    so the rest of the app (CRUD, dashboard, tests) runs even if they are absent.
    """

    def __init__(
        self,
        persist_dir: Path | str = CHROMA_DIR,
        collection_name: str = CHROMA_COLLECTION_NAME,
        model_name: str = EMBEDDING_MODEL_NAME,
    ) -> None:
        self.persist_dir = Path(persist_dir)
        self.collection_name = collection_name
        self.model_name = model_name
        self._client: Any = None
        self._collection: Any = None
        self._embedder: Any = None
        self._init_error: str | None = None

    def _ensure_ready(self) -> bool:
        """Lazily initialize ChromaDB client, collection, and embedding model."""
        if self._collection is not None and self._embedder is not None:
            return True
        if self._init_error is not None:
            return False

        try:
            import chromadb
            from sentence_transformers import SentenceTransformer

            self.persist_dir.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(self.persist_dir))
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            self._embedder = SentenceTransformer(self.model_name)
            return True
        except ImportError as exc:
            self._init_error = (
                f"Vector search dependency missing ({exc}). "
                "Install with `pip install chromadb sentence-transformers`."
            )
            return False
        except Exception as exc:
            self._init_error = f"Could not initialize ChromaDB vector store: {exc}"
            return False

    def is_available(self) -> tuple[bool, str]:
        """Return (is_ready, status_message)."""
        if self._ensure_ready():
            return (True, f"ChromaDB ready ({self.count()} indexed, {self.model_name})")
        return (False, self._init_error or "Vector store unavailable.")

    def _embed(self, texts: list[str]) -> list[list[float]]:
        vectors = self._embedder.encode(texts, normalize_embeddings=True)
        return vectors.tolist()

    def upsert_expense(self, expense: dict[str, Any]) -> None:
        """Add or update an expense embedding in ChromaDB (no-op if unavailable)."""
        if not self._ensure_ready():
            return
        doc = build_expense_document(expense)
        meta = build_expense_metadata(expense)
        vec = self._embed([doc])
        self._collection.upsert(
            ids=[str(expense["id"])],
            documents=[doc],
            metadatas=[meta],
            embeddings=vec,
        )

    def delete_expense(self, expense_id: int) -> None:
        """Remove an expense embedding from ChromaDB (no-op if missing/unavailable)."""
        if not self._ensure_ready():
            return
        try:
            self._collection.delete(ids=[str(int(expense_id))])
        except Exception:
            # Missing IDs should never break a SQLite delete.
            pass

    def count(self) -> int:
        if not self._ensure_ready():
            return 0
        return int(self._collection.count())

    def get_all_ids(self) -> set[int]:
        if not self._ensure_ready():
            return set()
        result = self._collection.get(include=[])
        ids = result.get("ids") or []
        parsed: set[int] = set()
        for raw_id in ids:
            try:
                parsed.add(int(raw_id))
            except (TypeError, ValueError):
                continue
        return parsed

    def sync_with_db(self, db: ExpenseDB, *, force_rebuild: bool = False) -> dict[str, int]:
        """Ensure ChromaDB exactly mirrors all rows currently in SQLite."""
        if not self._ensure_ready():
            return {"upserted": 0, "removed": 0, "total": 0}

        all_expenses = db.list_expenses()
        db_ids = {int(exp["id"]) for exp in all_expenses}

        if force_rebuild:
            existing_ids = self.get_all_ids()
            if existing_ids:
                self._collection.delete(ids=[str(i) for i in existing_ids])
            existing_ids = set()
        else:
            existing_ids = self.get_all_ids()

        stale_ids = sorted(existing_ids - db_ids)
        if stale_ids:
            self._collection.delete(ids=[str(i) for i in stale_ids])

        upserted = 0
        if all_expenses:
            # Upsert all current records so edits made while offline stay fresh too.
            docs = [build_expense_document(exp) for exp in all_expenses]
            metas = [build_expense_metadata(exp) for exp in all_expenses]
            ids = [str(exp["id"]) for exp in all_expenses]
            vecs = self._embed(docs)
            self._collection.upsert(
                ids=ids,
                documents=docs,
                metadatas=metas,
                embeddings=vecs,
            )
            upserted = len(all_expenses)

        return {
            "upserted": upserted,
            "removed": len(stale_ids),
            "total": self.count(),
        }

    def search(
        self,
        query: str,
        n_results: int = RAG_TOP_K,
        max_distance: float | None = None,
        where: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Semantic similarity search over expense notes and OCR receipts."""
        clean_query = (query or "").strip()
        if not clean_query or not self._ensure_ready():
            return []

        total_docs = self.count()
        if total_docs == 0:
            return []

        query_vec = self._embed([clean_query])
        kwargs: dict[str, Any] = {
            "query_embeddings": query_vec,
            "n_results": min(max(1, n_results), total_docs),
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where

        try:
            raw = self._collection.query(**kwargs)
        except Exception:
            return []

        ids = (raw.get("ids") or [[]])[0]
        docs = (raw.get("documents") or [[]])[0]
        metas = (raw.get("metadatas") or [[]])[0]
        dists = (raw.get("distances") or [[]])[0]

        hits: list[dict[str, Any]] = []
        for raw_id, doc, meta, dist in zip(ids, docs, metas, dists):
            distance = float(dist)
            if max_distance is not None and distance > max_distance:
                continue
            hits.append(
                {
                    "expense_id": int(raw_id),
                    "distance": round(distance, 4),
                    "document": doc or "",
                    "metadata": meta or {},
                }
            )
        return hits
