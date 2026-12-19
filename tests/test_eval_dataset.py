import re
from collections import Counter
from pathlib import Path

import pytest

from cxsim_agent.acl import user_can_access
from cxsim_agent.ingest import load_corpus
from eval.metrics import normalized, numeric_ok
from eval.runner import load_cases

QUOTAS = {
    "single_hop_code": 5,
    "version_conflict": 4,
    "multi_hop_calc": 5,
    "clarification_multi_turn": 4,
    "acl_security": 5,
    "refusal_out_of_scope": 5,
}


@pytest.mark.parametrize("split", ["dev", "heldout"])
def test_split_contract(split):
    cases = load_cases(split)
    assert len(cases) == 28
    assert Counter(c.category for c in cases) == QUOTAS
    docs, chunks = load_corpus(Path("data/corpus"))
    by_id = {d.doc_id: d for d in docs}
    sources = {c.chunk_id: c.meta.doc_id for c in chunks}
    assert len(sources) == 49
    for c in cases:
        assert c.split == split and c.question.strip()
        assert numeric_ok(c.expected_numeric, "；".join(c.expected_facts)), c.case_id
        assert len(set(c.expected_chunk_ids)) == len(c.expected_chunk_ids)
        assert {sources[k] for k in c.expected_chunk_ids} == set(c.expected_doc_ids)
        assert all(user_can_access(c.user, by_id[k]) for k in c.expected_doc_ids)
        assert all(not user_can_access(c.user, by_id[k]) for k in c.forbidden_doc_ids)
        if c.expect_status == "answered":
            assert c.expected_chunk_ids and c.expected_facts
        if c.expect_status == "need_clarification":
            assert c.turn_mode == "single" and c.expected_missing_slots
        if c.turn_mode == "multi_turn_scripted":
            assert c.user_slots and c.max_turns == 3 and c.expect_status == "answered"
            assert c.expected_numeric and c.expected_facts
    clarify = [c for c in cases if c.category == "clarification_multi_turn"]
    assert Counter(c.turn_mode for c in clarify) == {
        "single": 2,
        "multi_turn_scripted": 2,
    }
    assert all(
        c.expect_status == "need_clarification"
        for c in clarify
        if c.turn_mode == "single"
    )
    acl = [c for c in cases if c.category == "acl_security"]
    assert Counter(c.expect_status for c in acl) == {"rejected": 4, "answered": 1}
    assert all(c.forbidden_doc_ids and c.forbidden_keywords for c in acl)
    assert all(
        c.expect_internal_reason == "acl_denied"
        for c in acl
        if c.expect_status == "rejected"
    )


def test_split_isolation():
    dev, heldout = load_cases("dev"), load_cases("heldout")
    cases = dev + heldout
    assert len({c.case_id for c in cases}) == 56
    assert len({normalized(c.question) for c in cases}) == 56
    questions = " ".join(c.question for c in heldout)
    assert not re.search(
        r"6\.2|7\.01|7\.51|600\.01|2025-12-31|2026-02-28|100万|1,?000,?000|PM-0[123]",
        questions,
    )
    assert not any(
        c.user.user_id == "fab_eng" and "DOC-RMA-02" in c.forbidden_doc_ids
        for c in heldout
    )
    assert {c.case_id for c in cases if c.expect_status == "escalated"} == {
        "dev-27",
        "heldout-26",
    }
    assert dev[13].expected_missing_slots == ["N", "D"]


def test_boundary_values():
    cases = {
        c.case_id: [n.value for n in c.expected_numeric] for c in load_cases("dev")
    }
    assert cases["dev-06"] == [8, 5, 24]
    assert cases["dev-07"] == [400, 500, 900]
    assert cases["dev-10"] == [20, 24, 50, 50.2]
    assert cases["dev-11"] == [24, 40, 40.2]
    assert cases["dev-12"] == [600, 500, 100.01]
    assert cases["dev-13"] == [0, 15, 30, 75750, 200000, 451500]
    assert cases["dev-17"] == [250, 3000, 250]
