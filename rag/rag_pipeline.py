"""Public policy ingestion and hybrid retrieval API."""

from __future__ import annotations

from collections import OrderedDict
from os import PathLike
from pathlib import Path
from typing import BinaryIO, Literal

from config.constants import CLINICAL_SYNONYM_GROUPS
from config.settings import Settings, get_settings

from .embeddings import Embeddings, SentenceTransformerEmbeddings
from .hosted import SessionStore
from .hybrid import BM25, fuse
from .ingest import build_policy_document
from .models import Chunk, PolicyDocument, PolicyLensError
from .vector_store import ChromaVectorStore


def claim_retrieval_query(bill_fields: dict) -> str:
    """One query builder shared by live claims and gold-extraction retrieval tests.

    Avoid polluting semantic search with invoice amounts, dates and hospital names.
    Synonyms are added by RAGPipeline.retrieve, not by evaluation gold labels.
    """
    procedure = bill_fields.get("procedure_or_diagnosis", {}).get("value")
    if not isinstance(procedure, str) or not procedure.strip():
        raise PolicyLensError("A procedure or diagnosis is required for claim retrieval.")
    return procedure.strip() + ". Relevant policy terms, conditions, limits and waiting periods."


def expand_clinical_query(query: str) -> str:
    """Append matching clinical synonyms while preserving the original query."""

    lowered = query.casefold()
    related: list[str] = []
    for group in CLINICAL_SYNONYM_GROUPS:
        if any(term.casefold() in lowered for term in group):
            related.extend(term for term in group if term.casefold() not in lowered)
    if not related:
        return query
    unique = list(dict.fromkeys(related))
    return f"{query}\nRelated clinical terms: {', '.join(unique)}"


class RAGPipeline:
    """Persistent local RAG pipeline. It does not create or require an LLM."""

    def __init__(
        self,
        persist_directory: str | Path | None = None,
        *,
        embeddings: Embeddings | None = None,
        settings: Settings | None = None,
        vector_store: ChromaVectorStore | SessionStore | None = None,
    ) -> None:
        self._indexes: OrderedDict[str, BM25] = OrderedDict()
        self.settings = settings or get_settings()
        self.embeddings = embeddings or SentenceTransformerEmbeddings(self.settings.embedding_model)
        directory = Path(persist_directory) if persist_directory is not None else self.settings.data_dir / "chroma"
        self.vector_store = vector_store or ChromaVectorStore(directory, self.embeddings)

    def ingest(
        self,
        source: bytes | bytearray | PathLike[str] | str | BinaryIO,
        filename: str | None = None,
    ) -> PolicyDocument:
        policy = build_policy_document(
            source, filename, settings=self.settings,
            budget_factory=getattr(self.embeddings, "token_budget", None),
        )
        self.vector_store.index(policy)
        self._indexes.pop(policy.policy_id, None)
        return policy

    def retrieve(
        self, policy_id: str, query: str, k: int | None = None, *,
        mode: Literal["dense", "bm25", "hybrid"] = "hybrid",
    ) -> list[Chunk]:
        if mode not in ("dense", "bm25", "hybrid"):
            raise ValueError("Unknown retrieval mode")
        k = self.settings.retrieval_k if k is None else k
        if k <= 0:
            return []
        if not query.strip():
            raise PolicyLensError("Retrieval query cannot be empty")
        expanded = expand_clinical_query(query)
        depth = 2 * k if mode == "hybrid" else k
        if mode != "bm25":
            dense = self.vector_store.retrieve(policy_id, expanded, depth)
            if any(c.policy_id != policy_id for c in dense):
                raise PolicyLensError("Unexpected policy in semantic results")
            if mode == "dense":
                return dense

        # Rebuild from the persisted manifest after restart. Cache only this
        # pipeline's two most recent policies, enough for side-by-side review.
        index = self._indexes.get(policy_id)
        if index is None:
            index = BM25(policy_id, self.get_policy(policy_id).chunks)
            self._indexes[policy_id] = index
            if len(self._indexes) > 2:
                self._indexes.popitem(last=False)
        self._indexes.move_to_end(policy_id)
        lexical = index.search(expanded, depth)
        return lexical if mode == "bm25" else fuse(dense, lexical, k)

    def retain_policies(self, ids: set[str]) -> None:
        if isinstance(self.vector_store, SessionStore):
            self.vector_store.retain(ids)
            for key in set(self._indexes) - ids:
                del self._indexes[key]

    def get_policy(self, policy_id: str) -> PolicyDocument:
        return self.vector_store.get_policy(policy_id)
