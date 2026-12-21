from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings
from chromadb.errors import NotFoundError

from ..acl import filter_authorized_chunks, user_can_access
from ..clients import EmbeddingClient
from ..ingest import load_corpus
from ..schemas import AclDecision, DocumentChunk, UserIdentity
from .hybrid import hybrid_rank, lexical_coverage, tokenize
from .version_filter import select_effective_docs


@dataclass(frozen=True)
class RetrievalSignals:
    auth_max_cosine: float = 0.0
    auth_max_coverage: float = 0.0
def _embedding_text(chunk: DocumentChunk, use_title_enrichment: bool) -> str:
    if not use_title_enrichment:
        return chunk.text
    doc = chunk.meta
    return (
        f"文档：{doc.title}（{doc.doc_id}，{doc.version}）\n"
        f"章节：{chunk.section}\n{chunk.text}"
    )


def _metadata(chunk: DocumentChunk) -> dict:
    doc = chunk.meta
    return {
        "doc_id": doc.doc_id,
        "title": doc.title,
        "version": doc.version,
        "doc_status": doc.doc_status,
        "policy_id": doc.policy_id,
        "effective_date_int": int(doc.effective_date.strftime("%Y%m%d")),
        "effective_to_int": int(doc.effective_to.strftime("%Y%m%d"))
        if doc.effective_to
        else 99991231,
        "acl_tenant": doc.acl_tenant,
        "visibility": doc.visibility,
        "section": chunk.section,
        "location": chunk.location,
    }


class VectorStore:
    def __init__(
        self,
        embedder: EmbeddingClient,
        embedding_model_name: str,
        db_dir: Path = Path("chroma_db"),
        use_title_enrichment: bool = False,
    ):
        self.use_title_enrichment = use_title_enrichment
        self.embedder = embedder
        self.model_name = embedding_model_name
        self.client = chromadb.PersistentClient(
            path=str(db_dir), settings=ChromaSettings(anonymized_telemetry=False)
        )

    def index_corpus(self, corpus_dir: Path, force_rebuild: bool = False) -> bool:
        """Load current ACLs and chunks. Return True only on a persistent cache hit."""
        digest = sha256(self.model_name.encode())
        for path in sorted(corpus_dir.glob("*.md")):
            if path.is_file() and not path.is_symlink():
                digest.update(sha256(path.read_bytes()).digest())
        docs, chunks = load_corpus(corpus_dir)
        if not chunks:
            raise ValueError("语料目录中没有切片")
        # 旧索引只含原文，旧指纹仅在关闭增强时有效。
        legacy = digest.hexdigest()
        digest.update(f"use_title_enrichment={self.use_title_enrichment}".encode())
        fingerprint = digest.hexdigest()
        valid = {fingerprint} if self.use_title_enrichment else {fingerprint, legacy}
        self.docs = docs
        self.chunks = {c.chunk_id: c for c in chunks}
        # The lexical index always uses verbatim body text, independent of vector enrichment.
        self.lexical_index = {c.chunk_id: Counter(tokenize(c.text)) for c in chunks}
        name = "cxsim_corpus_titled" if self.use_title_enrichment else "cxsim_corpus"
        try:
            existing = self.client.get_collection(name, embedding_function=None)
        except NotFoundError:
            existing = None
        if (
            not force_rebuild
            and existing is not None
            and (existing.metadata or {}).get("fingerprint") in valid
            and existing.count() == len(chunks)
        ):
            self.collection = existing
            return True

        texts = [_embedding_text(c, self.use_title_enrichment) for c in chunks]
        vectors = self.embedder.embed_texts(texts)
        if existing is not None:
            self.client.delete_collection(name)
        self.collection = self.client.create_collection(
            name,
            embedding_function=None,
            metadata={
                "hnsw:space": "cosine",
                "fingerprint": fingerprint,
                "embedding_model_name": self.model_name,
            },
        )
        self.collection.add(
            ids=list(self.chunks),
            embeddings=vectors,
            documents=[c.text for c in chunks],
            metadatas=[_metadata(c) for c in chunks],
        )
        return False

    def embed_question(self, question: str) -> list[list[float]]:
        return self.embedder.embed_texts([question])

    def search_with_signals(
        self,
        question: str,
        user: UserIdentity,
        top_k: int = 5,
        acl_prefilter: bool = True,
        use_version_filter: bool = False,
        use_bm25: bool = False,
        version_context: str | None = None,
    ) -> tuple[
        list[tuple[DocumentChunk, float]],
        list[AclDecision],
        RetrievalSignals,
        list[list[float]] | None,
    ]:
        allowed, decisions = filter_authorized_chunks(self.chunks.values(), user)
        ids = {c.meta.doc_id for c in allowed}
        if use_version_filter:
            candidate_docs = [doc for doc in self.docs if doc.doc_id in ids]
            ids = {
                doc.doc_id
                for doc in select_effective_docs(
                    candidate_docs, version_context or question
                )
            }
        eligible = [c for c in allowed if c.meta.doc_id in ids]
        if not eligible:
            return [], decisions, RetrievalSignals(), None
        q_vec = self.embed_question(question)
        filters = {"where": {"doc_id": {"$in": sorted(ids)}}}
        result = self.collection.query(
            query_embeddings=q_vec,
            n_results=len(eligible) if use_bm25 else min(top_k, len(eligible)),
            include=["distances"],
            **filters,
        )
        distances = result["distances"][0]
        auth_max_cosine = max((max(0.0, 1.0 - d) for d in distances), default=0.0)
        auth_lex_pool = {c.chunk_id: self.lexical_index[c.chunk_id] for c in eligible}
        signals = RetrievalSignals(
            auth_max_cosine=auth_max_cosine,
            auth_max_coverage=lexical_coverage(question, auth_lex_pool),
        )
        if use_bm25:
            ranked = hybrid_rank(question, result["ids"][0], self.lexical_index)
            hits = [(self.chunks[key], score) for key, score in ranked[:top_k]]
        else:
            hits = [
                (self.chunks[key], max(0.0, 1.0 - distance))
                for key, distance in zip(
                    result["ids"][0], distances, strict=True
                )
            ]
        return hits, decisions, signals, q_vec

    def fetch_chunks_by_doc_ids(
        self,
        doc_ids: Sequence[str],
        question: str,
        user: UserIdentity,
        q_vec: list[list[float]] | None = None,
        *,
        use_version_filter: bool = False,
        use_bm25: bool = False,
        exclude_chunk_ids: set[str] | None = None,
        max_chunks: int = 4,
        version_context: str | None = None,
    ) -> tuple[list[tuple[DocumentChunk, float]], list[str]]:
        ordered_doc_ids = list(dict.fromkeys(doc_ids))
        if not ordered_doc_ids or max_chunks <= 0:
            return [], []
        target_set = set(ordered_doc_ids)
        target_chunks = [
            chunk for chunk in self.chunks.values() if chunk.meta.doc_id in target_set
        ]
        authorized = [
            chunk for chunk in target_chunks if user_can_access(user, chunk.meta)
        ]
        skipped_doc_ids = [
            doc_id for doc_id in ordered_doc_ids
            if not any(chunk.meta.doc_id == doc_id for chunk in authorized)
        ]
        valid_doc_ids = {chunk.meta.doc_id for chunk in authorized}
        if use_version_filter and valid_doc_ids:
            candidate_docs = [
                doc for doc in self.docs if doc.doc_id in valid_doc_ids
            ]
            effective_ids = {
                doc.doc_id
                for doc in select_effective_docs(
                    candidate_docs, version_context or question
                )
            }
            skipped_doc_ids.extend(
                doc_id for doc_id in ordered_doc_ids
                if doc_id in valid_doc_ids and doc_id not in effective_ids
            )
            valid_doc_ids &= effective_ids
        skipped_doc_ids = list(dict.fromkeys(skipped_doc_ids))
        excluded = exclude_chunk_ids or set()
        eligible = [
            chunk for chunk in authorized
            if chunk.meta.doc_id in valid_doc_ids and chunk.chunk_id not in excluded
        ]
        if not eligible:
            return [], skipped_doc_ids
        if q_vec is None:
            q_vec = self.embed_question(question)
        total = sum(chunk.meta.doc_id in valid_doc_ids for chunk in self.chunks.values())
        result = self.collection.query(
            query_embeddings=q_vec,
            n_results=total,
            include=["distances"],
            where={"doc_id": {"$in": sorted(valid_doc_ids)}},
        )
        eligible_ids = {chunk.chunk_id for chunk in eligible}
        if use_bm25:
            ranked = hybrid_rank(question, result["ids"][0], self.lexical_index)
            ordered = [(key, score) for key, score in ranked if key in eligible_ids]
            added_hits = [(self.chunks[key], score) for key, score in ordered[:max_chunks]]
        else:
            ordered = sorted(
                zip(result["ids"][0], result["distances"][0], strict=True),
                key=lambda item: item[1],
            )
            added_hits = [
                (self.chunks[key], max(0.0, 1.0 - distance))
                for key, distance in ordered
                if key in eligible_ids
            ][:max_chunks]
        added_hits = [
            (chunk, score) for chunk, score in added_hits
            if chunk.chunk_id not in excluded and user_can_access(user, chunk.meta)
        ]
        return added_hits, skipped_doc_ids

    def search_subquery(
        self,
        sub_query: str,
        *,
        version_context: str,
        user: UserIdentity,
        top_k: int = 3,
        use_version_filter: bool = False,
        use_bm25: bool = False,
        exclude_chunk_ids: set[str] | None = None,
    ) -> list[tuple[DocumentChunk, float]]:
        if not sub_query.strip() or top_k <= 0:
            return []
        allowed, _ = filter_authorized_chunks(self.chunks.values(), user)
        valid_doc_ids = {chunk.meta.doc_id for chunk in allowed}
        if use_version_filter:
            candidate_docs = [doc for doc in self.docs if doc.doc_id in valid_doc_ids]
            valid_doc_ids = {
                doc.doc_id
                for doc in select_effective_docs(
                    candidate_docs, f"{version_context}\n{sub_query}"
                )
            }
        excluded = exclude_chunk_ids or set()
        eligible = [
            chunk
            for chunk in allowed
            if chunk.meta.doc_id in valid_doc_ids and chunk.chunk_id not in excluded
        ]
        if not eligible:
            return []
        total_valid = sum(chunk.meta.doc_id in valid_doc_ids for chunk in allowed)
        result = self.collection.query(
            query_embeddings=self.embed_question(sub_query),
            n_results=total_valid,
            include=["distances"],
            where={"doc_id": {"$in": sorted(valid_doc_ids)}},
        )
        eligible_ids = {chunk.chunk_id for chunk in eligible}
        if use_bm25:
            ordered = hybrid_rank(sub_query, result["ids"][0], self.lexical_index)
            hits = [(self.chunks[key], score) for key, score in ordered if key in eligible_ids]
        else:
            hits = [
                (self.chunks[key], max(0.0, 1.0 - distance))
                for key, distance in zip(
                    result["ids"][0], result["distances"][0], strict=True
                )
                if key in eligible_ids
            ]
        return [
            (chunk, score)
            for chunk, score in hits[:top_k]
            if chunk.chunk_id not in excluded and user_can_access(user, chunk.meta)
        ]

    def revalidate_chunks_by_ids(
        self,
        chunk_ids: Sequence[str],
        user: UserIdentity,
        *,
        version_context: str = "",
        use_version_filter: bool = False,
        exclude_chunk_ids: set[str] | None = None,
        max_chunks: int | None = None,
    ) -> tuple[list[tuple[DocumentChunk, float]], list[str]]:
        """按当前用户权限与业务日期实时复核上一轮切片 ID。"""
        ordered_ids = list(dict.fromkeys(chunk_ids))
        excluded = exclude_chunk_ids or set()
        if not ordered_ids or (max_chunks is not None and max_chunks <= 0):
            return [], []
        authorized: list[DocumentChunk] = []
        dropped_ids: list[str] = []
        for cid in ordered_ids:
            if cid in excluded:
                continue
            chunk = self.chunks.get(cid)
            if chunk is None or not user_can_access(user, chunk.meta):
                dropped_ids.append(cid)
                continue
            authorized.append(chunk)
        valid_doc_ids = {chunk.meta.doc_id for chunk in authorized}
        if use_version_filter and valid_doc_ids:
            candidate_docs = [doc for doc in self.docs if doc.doc_id in valid_doc_ids]
            effective_ids = {
                doc.doc_id for doc in select_effective_docs(candidate_docs, version_context)
            }
            kept: list[DocumentChunk] = []
            for chunk in authorized:
                if chunk.meta.doc_id in effective_ids:
                    kept.append(chunk)
                else:
                    dropped_ids.append(chunk.chunk_id)
            authorized = kept
        if max_chunks is not None:
            authorized = authorized[:max_chunks]
        reused = [
            (chunk, 0.0)
            for chunk in authorized
            if chunk.chunk_id not in excluded and user_can_access(user, chunk.meta)
        ]
        return reused, dropped_ids

    def probe_denied(
        self,
        question: str,
        q_vec: list[list[float]] | None,
        user: UserIdentity,
        use_version_filter: bool = False,
        version_context: str | None = None,
    ) -> dict[str, float]:
        denied = [
            c
            for c in self.chunks.values()
            if c.meta.acl_tenant == user.tenant_id
            and not user_can_access(user, c.meta)
        ]
        if use_version_filter:
            docs = select_effective_docs(
                list({c.meta for c in denied}), version_context or question
            )
            effective_ids = {doc.doc_id for doc in docs}
            denied = [c for c in denied if c.meta.doc_id in effective_ids]
        if not denied:
            return {"denied_max_cosine": 0.0, "denied_max_coverage": 0.0}
        if q_vec is None:
            q_vec = self.embed_question(question)
        result = self.collection.query(
            query_embeddings=q_vec,
            n_results=1,
            include=["distances"],
            where={
                "doc_id": {"$in": sorted({c.meta.doc_id for c in denied})}
            },
        )
        distances = result["distances"][0]
        denied_lex_pool = {c.chunk_id: self.lexical_index[c.chunk_id] for c in denied}
        return {
            "denied_max_cosine": max(
                (max(0.0, 1.0 - d) for d in distances), default=0.0
            ),
            "denied_max_coverage": lexical_coverage(question, denied_lex_pool),
        }
    def rank_all(
        self,
        question: str,
        user: UserIdentity,
        acl_prefilter: bool = True,
        use_version_filter: bool = False,
        use_bm25: bool = False,
    ) -> list[tuple[DocumentChunk, float]]:
        # search 会将上限收窄至实际候选数。
        hits, _ = self.search(
            question,
            user,
            top_k=len(self.chunks),
            acl_prefilter=acl_prefilter,
            use_version_filter=use_version_filter,
            use_bm25=use_bm25,
        )
        return hits

    def search(
        self,
        question: str,
        user: UserIdentity,
        top_k: int = 5,
        acl_prefilter: bool = True,
        use_version_filter: bool = False,
        use_bm25: bool = False,
    ) -> tuple[list[tuple[DocumentChunk, float]], list[AclDecision]]:
        allowed, decisions = filter_authorized_chunks(self.chunks.values(), user)
        filters = {}
        candidate_chunk_count = len(self.chunks)
        if acl_prefilter or use_version_filter or use_bm25:
            ids = {c.meta.doc_id for c in allowed}
            if use_version_filter:
                candidate_docs = [doc for doc in self.docs if doc.doc_id in ids]
                ids = {
                    doc.doc_id
                    for doc in select_effective_docs(candidate_docs, question)
                }
            candidate_chunk_count = sum(c.meta.doc_id in ids for c in allowed)
            filters["where"] = {"doc_id": {"$in": sorted(ids)}}
        effective_k = min(top_k, candidate_chunk_count)
        if effective_k <= 0:
            return [], decisions
        result = self.collection.query(
            query_embeddings=self.embed_question(question),
            # Fuse both full rankings before applying the final context limit.
            n_results=candidate_chunk_count if use_bm25 else effective_k,
            include=["distances"],
            **filters,
        )
        if use_bm25:
            ranked = hybrid_rank(question, result["ids"][0], self.lexical_index)
            return [
                (self.chunks[key], score) for key, score in ranked[:effective_k]
            ], decisions
        hits = [
            (self.chunks[key], max(0.0, 1.0 - distance))
            for key, distance in zip(
                result["ids"][0], result["distances"][0], strict=True
            )
        ]
        return hits, decisions
