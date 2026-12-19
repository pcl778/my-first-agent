from hashlib import sha256
from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings
from chromadb.errors import NotFoundError

from ..acl import filter_authorized_chunks
from ..clients import EmbeddingClient
from ..ingest import load_corpus
from ..schemas import AclDecision, DocumentChunk, UserIdentity
from .version_filter import select_effective_docs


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
    ):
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
        fingerprint = digest.hexdigest()
        self.docs = docs
        self.chunks = {c.chunk_id: c for c in chunks}
        name = "cxsim_corpus"
        try:
            existing = self.client.get_collection(name, embedding_function=None)
        except NotFoundError:
            existing = None
        if (
            not force_rebuild
            and existing is not None
            and (existing.metadata or {}).get("fingerprint") == fingerprint
            and existing.count() == len(chunks)
        ):
            self.collection = existing
            return True

        texts = [c.text for c in chunks]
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
            documents=texts,
            metadatas=[_metadata(c) for c in chunks],
        )
        return False

    def search(
        self,
        question: str,
        user: UserIdentity,
        top_k: int = 5,
        acl_prefilter: bool = True,
        use_version_filter: bool = False,
    ) -> tuple[list[tuple[DocumentChunk, float]], list[AclDecision]]:
        allowed, decisions = filter_authorized_chunks(self.chunks.values(), user)
        filters = {}
        candidate_chunk_count = len(self.chunks)
        if acl_prefilter or use_version_filter:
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
            query_embeddings=self.embedder.embed_texts([question]),
            n_results=effective_k,
            include=["distances"],
            **filters,
        )
        hits = [
            (self.chunks[key], max(0.0, 1.0 - distance))
            for key, distance in zip(
                result["ids"][0], result["distances"][0], strict=True
            )
        ]
        return hits, decisions
