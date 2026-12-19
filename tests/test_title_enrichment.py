from pathlib import Path
from unittest.mock import patch

from cxsim_agent.ingest import load_corpus
from cxsim_agent.retrieval.vector_store import VectorStore
from cxsim_agent.retrieval.version_filter import select_effective_docs
from cxsim_agent.schemas import UserIdentity

CORPUS = Path("data/corpus")
DOCS, CHUNKS = load_corpus(CORPUS)
STAFF = UserIdentity(user_id="staff", tenant_id="cxsim", groups=["staff"])


class FakeEmbedder:
    def __init__(self):
        self.calls = []

    def embed_texts(self, texts):
        self.calls.append(list(texts))
        # 单个问题向量为 [1, 0]，语料余弦相似度按输入顺序严格递减。
        return [[1.0, i / 20] for i in range(len(texts))]


def test_title_text_and_independent_caches(tmp_path):
    embedder = FakeEmbedder()
    plain = VectorStore(embedder, "fake", tmp_path)
    titled = VectorStore(embedder, "fake", tmp_path, use_title_enrichment=True)
    assert not plain.index_corpus(CORPUS)
    assert not titled.index_corpus(CORPUS)
    assert plain.collection.name == "cxsim_corpus"
    assert titled.collection.name == "cxsim_corpus_titled"
    assert (
        plain.collection.metadata["fingerprint"]
        != titled.collection.metadata["fingerprint"]
    )
    assert embedder.calls[0] == [c.text for c in CHUNKS]
    for c, text in zip(CHUNKS, embedder.calls[1], strict=True):
        assert text == (
            f"文档：{c.meta.title}（{c.meta.doc_id}，{c.meta.version}）\n"
            f"章节：{c.section}\n{c.text}"
        )
        assert titled.chunks[c.chunk_id].text == c.text
    for enabled in (False, True):
        reopened = VectorStore(embedder, "fake", tmp_path, use_title_enrichment=enabled)
        assert reopened.index_corpus(CORPUS)
        assert reopened.collection.get(ids=[CHUNKS[0].chunk_id])["documents"] == [
            CHUNKS[0].text
        ]
    assert len(embedder.calls) == 2


def test_rank_all_after_acl_and_version(tmp_path):
    store = VectorStore(FakeEmbedder(), "fake", tmp_path, use_title_enrichment=True)
    store.index_corpus(CORPUS)
    public = {doc.doc_id for doc in DOCS if doc.visibility == "tenant_public"}
    current = public - {"DOC-ADM-02"}
    expected = [c.chunk_id for c in CHUNKS if c.meta.doc_id in current]
    with patch(
        "cxsim_agent.retrieval.vector_store.select_effective_docs",
        wraps=select_effective_docs,
    ) as select:
        hits = store.rank_all(
            "现行制度", STAFF, acl_prefilter=False, use_version_filter=True
        )
        assert {d.doc_id for d in select.call_args.args[0]} == public
    top, _ = store.search("现行制度", STAFF, use_version_filter=True)
    assert len(top) == 5 and top == hits[:5]
    assert len(expected) > 6
    assert [c.chunk_id for c, _ in hits] == expected
    assert store.rank_all("2024年", STAFF, use_version_filter=True) == []
