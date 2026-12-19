from datetime import date
from pathlib import Path
from unittest.mock import patch

import pytest

from cxsim_agent.ingest import load_corpus
from cxsim_agent.retrieval.vector_store import VectorStore
from cxsim_agent.retrieval.version_filter import select_effective_docs
from cxsim_agent.schemas import UserIdentity

CORPUS = Path("data/corpus")
DOCS, CHUNKS = load_corpus(CORPUS)
STAFF = UserIdentity(user_id="staff", tenant_id="cxsim", groups=["staff"])


def selected(question):
    return {doc.doc_id for doc in select_effective_docs(DOCS, question)}


@pytest.mark.parametrize("question", ["住宿补贴", "现行制度", "2026年套刻标准"])
def test_current(question):
    assert len(DOCS) == 16
    assert selected(question) == {d.doc_id for d in DOCS} - {"DOC-ADM-02", "DOC-FAB-01"}


@pytest.mark.parametrize(
    "question,policy,versions",
    [
        ("2026-02-28", "FAB", {"01"}),
        ("2026-03-01", "FAB", {"02"}),
        ("2026年2月28日", "FAB", {"01"}),
        ("2026年3月", "FAB", {"02"}),
        ("2025年11月", "ADM", {"02"}),
        ("2025年", "ADM", {"02"}),
        ("2026-02-28 与 2026-03-01", "FAB", {"01", "02"}),
        ("2025-12-31 和 2026-01-01", "ADM", {"02", "03"}),
        ("2025年11月和现行", "ADM", {"02", "03"}),
        ("2025年和现在", "ADM", {"02", "03"}),
        ("对照2026年2月", "FAB", {"01", "02"}),
        ("2026年修订前", "FAB", {"01", "02"}),
    ],
)
def test_dates(question, policy, versions):
    prefix = f"DOC-{policy}-"
    pair = {"01", "02"} if policy == "FAB" else {"02", "03"}
    assert selected(question) & {prefix + v for v in pair} == {
        prefix + v for v in versions
    }


@pytest.mark.parametrize(
    "question", ["旧版对比", "跨年", "Rev 2.0", "v1", "历史原标准"]
)
def test_undated_history(question):
    assert select_effective_docs(DOCS, question) == DOCS


def test_mid_month_overlap():
    doc = DOCS[0].model_copy(update={"effective_date": date(2025, 2, 15)})
    assert select_effective_docs([doc], "2025年2月") == [doc]
    assert select_effective_docs([doc], "2025年2月14日") == []


class FakeEmbedder:
    def embed_texts(self, texts):
        return [[1.0, float(i)] for i, _ in enumerate(texts)]


def test_acl_before_version_and_chroma_limit(tmp_path):
    store = VectorStore(FakeEmbedder(), "fake", tmp_path / "db")
    store.index_corpus(CORPUS)
    public = {d.doc_id for d in DOCS if d.visibility == "tenant_public"}
    current = public - {"DOC-ADM-02"}
    expected = {c.chunk_id for c in CHUNKS if c.meta.doc_id in current}
    with (
        patch(
            "cxsim_agent.retrieval.vector_store.select_effective_docs",
            wraps=select_effective_docs,
        ) as select,
        patch.object(store.collection, "query", wraps=store.collection.query) as query,
    ):
        hits, decisions = store.search(
            "套刻", STAFF, top_k=100, use_version_filter=True
        )
        assert {d.doc_id for d in select.call_args.args[0]} == public
        assert {d.doc_id for d in decisions if d.allowed} == public
        assert query.call_args.kwargs["where"] == {"doc_id": {"$in": sorted(current)}}
        assert query.call_args.kwargs["n_results"] == len(expected) < 100
        assert {c.chunk_id for c, _ in hits} == expected
        assert all(
            not c.meta.doc_id.startswith(("DOC-FAB-", "DOC-SEC-")) for c, _ in hits
        )
        with patch.object(store.embedder, "embed_texts") as embed:
            assert store.search("2024年", STAFF, use_version_filter=True) == (
                [],
                decisions,
            )
            embed.assert_not_called()
            query.assert_called_once()
