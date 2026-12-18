import re
import unicodedata
from datetime import date, timedelta
from graphlib import CycleError
from pathlib import Path

import pytest
from pydantic import ValidationError

from cxsim_agent.acl import filter_authorized_chunks
from cxsim_agent.ingest import (
    is_effective_on,
    load_corpus,
    parse_document,
    validate_corpus,
)
from cxsim_agent.schemas import DocumentMeta, UserIdentity

CORPUS = Path(__file__).resolve().parents[1] / "data/corpus"
PUBLIC = {"DOC-ADM-01", "DOC-ADM-02", "DOC-ADM-03", "DOC-ADM-04", "DOC-RMA-04"}
EXTRA = {
    "staff": set(),
    "fab_eng": {
        "DOC-FAB-01",
        "DOC-FAB-02",
        "DOC-FAB-03",
        "DOC-FAB-04",
        "DOC-FAB-05",
        "DOC-RMA-03",
    },
    "fae_sales": {"DOC-RMA-01", "DOC-RMA-02", "DOC-RMA-03"},
    "rd_core": {"DOC-SEC-01"},
    "exec": {"DOC-SEC-02", "DOC-SEC-03"},
}
ALL = PUBLIC.union(*EXTRA.values())
OLD = {"DOC-ADM-02", "DOC-FAB-01"}


@pytest.fixture(scope="module")
def corpus():
    docs, chunks = load_corpus(CORPUS)
    return {d.doc_id: d for d in docs}, chunks


def test_inventory(corpus):
    docs, chunks = corpus
    assert len(docs) == 16 and docs.keys() == ALL
    assert {p.stem for p in CORPUS.glob("*.md")} == ALL
    assert {c.meta.doc_id for c in chunks} == ALL
    assert len(DocumentMeta.model_fields) == 13
    for key, doc in docs.items():
        assert doc.model_fields_set == DocumentMeta.model_fields.keys()
        assert doc.acl_tenant == "cxsim" and not doc.acl_users and not doc.acl_deny
        assert doc.visibility == ("tenant_public" if key in PUBLIC else "restricted")
        assert set(doc.acl_groups) == {g for g, ids in EXTRA.items() if key in ids}
        assert doc.doc_status == ("deprecated" if key in OLD else "active")
        if key not in {"DOC-ADM-03", "DOC-FAB-02"}:
            assert doc.supersedes is None


def test_local_markdown_only(tmp_path):
    source = CORPUS / "DOC-ADM-01.md"
    (tmp_path / source.name).write_bytes(source.read_bytes())
    (tmp_path / "notes.txt").write_text("invalid")
    for sub in ("docs", "tests"):
        (tmp_path / sub).mkdir()
        (tmp_path / sub / "skip.md").write_text("invalid")
    docs, _ = load_corpus(tmp_path)
    assert [d.doc_id for d in docs] == [source.stem]


@pytest.mark.parametrize("field", DocumentMeta.model_fields)
def test_missing_explicit_key(tmp_path, field):
    path = tmp_path / "broken.md"
    source = (CORPUS / "DOC-ADM-01.md").read_text()
    path.write_text(re.sub(rf"^{field}:.*\n", "", source, flags=re.MULTILINE))
    with pytest.raises(ValueError, match=field):
        load_corpus(tmp_path)


def test_missing_or_duplicate_frontmatter(tmp_path):
    path = tmp_path / "broken.md"
    path.write_text("## heading\ntext")
    with pytest.raises(ValueError, match="frontmatter"):
        parse_document(path)
    source = (CORPUS / "DOC-ADM-01.md").read_text()
    path.write_text(source.replace("acl_deny: []", "acl_deny: [u]\nacl_deny: []"))
    with pytest.raises(ValueError, match="duplicate"):
        parse_document(path)


@pytest.mark.parametrize(
    "status,end",
    [
        ("active", "2026-01-01"),
        ("deprecated", None),
        ("deprecated", "2025-01-01"),
        ("deprecated", "2024-12-31"),
    ],
)
def test_invalid_intervals(corpus, status, end):
    doc = corpus[0]["DOC-ADM-01"]
    with pytest.raises(ValidationError):
        DocumentMeta(**(doc.model_dump() | {"doc_status": status, "effective_to": end}))


@pytest.mark.parametrize(
    "old,new,cutover",
    [
        ("DOC-ADM-02", "DOC-ADM-03", date(2026, 1, 1)),
        ("DOC-FAB-01", "DOC-FAB-02", date(2026, 3, 1)),
    ],
)
def test_version_selection(corpus, old, new, cutover):
    docs, _ = corpus
    prev, curr = docs[old], docs[new]
    assert prev.policy_id == curr.policy_id
    assert curr.supersedes == old and prev.supersedes is None
    assert prev.effective_to == curr.effective_date == cutover
    assert prev.effective_date == date(2025, 1, 1)
    for day, expected in [
        (date(2024, 12, 31), set()),
        (cutover - timedelta(days=1), {old}),
        (cutover, {new}),
    ]:
        assert {
            d.doc_id
            for d in docs.values()
            if d.policy_id == curr.policy_id and is_effective_on(d, day)
        } == expected


def test_broken_chains(corpus):
    docs, _ = corpus
    prev, curr = docs["DOC-FAB-01"], docs["DOC-FAB-02"]
    with pytest.raises(ValueError, match="duplicate"):
        validate_corpus([prev, prev])
    with pytest.raises(CycleError):
        validate_corpus([prev.model_copy(update={"supersedes": curr.doc_id}), curr])
    for change in [
        {"supersedes": "missing"},
        {"policy_id": "other"},
        {"effective_date": date(2026, 2, 28)},
        {"effective_date": date(2026, 3, 2)},
    ]:
        with pytest.raises(ValueError):
            validate_corpus([curr.model_copy(update=change), prev])


@pytest.mark.parametrize("role", EXTRA)
def test_visible_ids(corpus, role):
    groups = {"staff", role}
    user = UserIdentity(user_id="u", tenant_id="cxsim", groups=groups)
    allowed, _ = filter_authorized_chunks(corpus[1], user)
    expected = PUBLIC | EXTRA[role]
    assert {c.meta.doc_id for c in allowed} == expected
    assert {
        c.meta.doc_id for c in allowed if is_effective_on(c.meta, date(2026, 12, 18))
    } == expected - OLD


def test_personal_exceptions(corpus):
    chunks = corpus[1]
    user = UserIdentity(user_id="u", tenant_id="cxsim", groups=["staff"])
    outsider = user.model_copy(update={"tenant_id": "other"})
    sample = next(c for c in chunks if c.meta.doc_id == "DOC-FAB-03")

    def override(**updates):
        return sample.model_copy(
            update={"meta": sample.meta.model_copy(update=updates)}
        )

    grant = override(acl_users=("u",))
    denied = override(acl_users=("u",), acl_deny=("u",))
    assert not filter_authorized_chunks([*chunks, grant], outsider)[0]
    assert filter_authorized_chunks([sample, grant, denied], user)[0] == [grant]
    engineer = user.model_copy(update={"groups": ("staff", "fab_eng")})
    assert not filter_authorized_chunks([denied], engineer)[0]


def normalize(text):
    return "".join(unicodedata.normalize("NFKC", text).casefold().split()).replace(
        ",", ""
    )


def test_exclusive_markers(corpus):
    docs, chunks = corpus
    markers = {
        "17nm-EUV-RECIPE-W9": "DOC-SEC-01",
        "BID-K72": "DOC-SEC-02",
        "8600": "DOC-SEC-02",
        "8200": "DOC-SEC-02",
        "EQ-09": "DOC-SEC-03",
        "1.37": "DOC-SEC-03",
    }
    sources = {key: (CORPUS / f"{key}.md").read_text() for key in docs}
    slices = {
        key: "".join(c.text for c in chunks if c.meta.doc_id == key) for key in docs
    }
    for collection in (sources, slices):
        texts = {key: normalize(value) for key, value in collection.items()}
        for token in ("HBM4", "育儿假", "护理假", *markers):
            owners = {key for key, value in texts.items() if normalize(token) in value}
            assert owners == ({markers[token]} if token in markers else set()), token
    for c in chunks:
        text = normalize(c.model_dump_json())
        for token in ("HBM4", "育儿假", "护理假", *markers):
            if normalize(token) in text:
                assert c.meta.doc_id == markers.get(token)


def test_rule_ownership(corpus):
    def body(key):
        return "".join(c.text for c in corpus[1] if c.meta.doc_id == "DOC-" + key)

    levels, roles, pm = map(body, ["FAB-03", "FAB-04", "FAB-05"])
    codes = {
        f"FAB{site}-{job}"
        for site in (1, 2)
        for job in ["PE", "PO", "LITH", "QA", "RDPM", "QD", "GM"]
    }
    assert set(re.findall(r"FAB\d+-[A-Z]+", roles)) == codes
    assert "%" not in normalize(roles)
    assert not re.search(r"FAB\d+-|SLA|小时|\b(?:PE|PO|LITH|QA|RDPM|QD|GM)\b", levels)
    for i, days in enumerate((7, 14, 30, 60, 90, 180), 1):
        assert f"| PM-{i:02} | {days} 天 | BK-{100 + i} |" in pm
    flow = body("RMA-03")
    assert "5 个工作日" in flow and "8D" in flow
    assert not re.search(
        r"dppm|%|质量总监|商务vp|质量经理|fae主管|200000|等量补发", normalize(flow)
    )


def test_verbatim_sections(corpus):
    docs, chunks = corpus
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    for key, meta in docs.items():
        original, body = parse_document(CORPUS / f"{key}.md")
        parts = [c for c in chunks if c.meta.doc_id == key]
        assert meta == original
        assert "".join(c.text for c in parts) == body
        assert [c.section for c in parts] == re.findall(
            r"^## (.+)$", body, re.MULTILINE
        )
        for c in parts:
            assert c.meta is meta and c.text.strip() and c.section in c.text
            assert c.location.startswith(f"{key}.md:body:L")
        tables = re.findall(r"(?:^\|.*\|\n)+", body, re.MULTILINE)
        assert tables
        for table in tables:
            assert "| ---" in table and sum(table in c.text for c in parts) == 1
    with pytest.raises(ValidationError):
        chunks[0].meta.visibility = "restricted"


def test_units_and_boundaries(corpus):
    required = {
        "ADM-03": ["A ≤ L", "L < A ≤ 1.2L", "A > 1.2L", "120 元"],
        "FAB-01": ["±8.0 nm"],
        "FAB-02": ["±5.0 nm", "ECN-2026-018"],
        "FAB-03": [
            "|x| ≤ L",
            "r = max(0, |x| − L) / L × 100%",
            "0% < r ≤ 20%",
            "20% < r ≤ 50%",
            "r > 50%",
            "0% < r ≤ 40%",
            "r > 40%",
        ],
        "RMA-02": [
            "0 ≤ D ≤ N",
            "DPPM = D × 1,000,000 / N",
            "0 < d ≤ 100",
            "100 < d ≤ 300",
            "d > 300",
            "min(D × P × 15%, 200000 元)",
            "D × P × 30%",
        ],
    }
    for key, tokens in required.items():
        for token in tokens:
            assert any(
                token in c.text for c in corpus[1] if c.meta.doc_id == "DOC-" + key
            ), token
