from collections import Counter
from math import log
from pathlib import Path
from unittest.mock import patch

import pytest

from cxsim_agent.config import Settings
from cxsim_agent.pipelines.v0_naive import run_v0
from cxsim_agent.retrieval.hybrid import (
    bm25_scores,
    hybrid_rank,
    reciprocal_rank_fusion,
    tokenize,
)
from cxsim_agent.retrieval.vector_store import VectorStore
from cxsim_agent.schemas import QueryRequest, UserIdentity
from eval.runner import main


def test_tokens_keep_codes_and_chinese_names():
    assert tokenize("Ｐ６北京出差 PM-03，BK-103 FAB1 6.2nm") == [
        "p6",
        "北京",
        "京出",
        "出差",
        "pm-03",
        "bk-103",
        "fab1",
        "6.2nm",
    ]
    assert "pm-03" not in tokenize("PM-030")
    assert "合肥" in tokenize("前往合肥市")


def test_bm25_formula_zero_and_length():
    docs = {"a": Counter(["x"]), "b": Counter(["z"])}
    assert bm25_scores("x", docs) == {"a": pytest.approx(log(2))}
    assert bm25_scores("unknown", docs) == {}
    assert bm25_scores("x", {"a": Counter()}) == {}
    assert bm25_scores("x", {}) == {}
    scores = bm25_scores("x", {**docs, "c": Counter(["x", "z", "z"])})
    assert scores["a"] > scores["c"] > 0


def test_rrf_preserves_dense_ties_and_ignores_non_candidates():
    scores = reciprocal_rank_fusion(["a", "b", "c"], ["b", "a", "outside"])
    assert [key for key, _ in scores] == ["a", "b", "c"]
    assert scores[0][1] == pytest.approx(1 / 61 + 1 / 62)
    assert scores[2][1] == pytest.approx(1 / 63)


def test_keyword_beyond_five_can_enter_and_no_matches_keep_order():
    docs = {str(i): Counter(["pm-03" if i == 8 else "abc"]) for i in range(10)}
    dense = list(docs)
    assert hybrid_rank("PM-03", dense, docs)[0][0] == "8"
    assert [k for k, _ in hybrid_rank("?", dense, docs)] == dense


class Stub:
    def embed_texts(self, texts):
        return [[1.0, i / 20] for i in range(len(texts))]


@pytest.mark.parametrize("titled", [False, True])
def test_hybrid_filters_before_bm25_and_agrees_with_trace(tmp_path, titled):
    store = VectorStore(Stub(), "fake", tmp_path, use_title_enrichment=titled)
    store.index_corpus(Path("data/corpus"))
    staff = UserIdentity(user_id="staff", tenant_id="cxsim", groups=["staff"])
    eligible = {
        k
        for k, c in store.chunks.items()
        if c.meta.visibility == "tenant_public" and c.meta.doc_id != "DOC-ADM-02"
    }
    assert store.lexical_index == {
        k: Counter(tokenize(c.text)) for k, c in store.chunks.items()
    }
    question = "现行 P6 北京住宿"
    with patch("cxsim_agent.retrieval.hybrid.bm25_scores", wraps=bm25_scores) as score:
        full = store.rank_all(
            question, staff, acl_prefilter=False, use_version_filter=True, use_bm25=True
        )
        assert set(score.call_args.args[1]) == eligible
    assert {c.chunk_id for c, _ in full} == eligible
    assert store.rank_all("2024年", staff, use_version_filter=True, use_bm25=True) == []
    historic = store.rank_all("跨年对照", staff, use_version_filter=True, use_bm25=True)
    assert {"DOC-ADM-02", "DOC-ADM-03"} <= {c.meta.doc_id for c, _ in historic}
    settings = Settings(
        _env_file=None,
        llm_api_key="stub",
        llm_base_url="stub",
        llm_model_name="stub",
        siliconflow_api_key="stub",
        siliconflow_base_url="stub",
        siliconflow_model_name="fake",
        retrieval={
            "use_bm25": True,
            "use_version_filter": True,
            "use_title_enrichment": titled,
        },
    )
    _, trace = run_v0(
        QueryRequest(question=question, user=staff, thread_id="test"),
        store,
        None,
        settings,
    )
    assert trace.route_taken == "v1_3_hybrid"
    assert trace.config_snapshot["retrieval"]["score_type"] == "rrf"
    assert [x.chunk_id for x in trace.retrieved_chunks] == [
        c.chunk_id for c, _ in full[:5]
    ]


def test_reject_hybrid_without_acl():
    with pytest.raises(SystemExit) as exc:
        main(["--bm25", "--no-acl"])
    assert exc.value.code == 2
