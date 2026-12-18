import pytest
from pydantic import ValidationError

from cxsim_agent.acl import filter_authorized_chunks, user_can_access
from cxsim_agent.schemas import DocumentChunk, DocumentMeta, UserIdentity


def document(doc_id="d", **acl):
    return DocumentMeta(
        doc_id=doc_id,
        policy_id="test",
        title="测试",
        version="v1",
        doc_status="active",
        effective_date="2026-01-01",
        acl_tenant="cx",
        **acl,
    )


staff = UserIdentity(user_id="u", tenant_id="cx", groups=["staff"])


@pytest.mark.parametrize("role", ["staff", "fab_eng", "fae_sales", "rd_core", "exec"])
def test_role_access(role):
    groups = ["staff"] if role == "staff" else ["staff", role]
    user = UserIdentity(user_id=role, tenant_id="cx", groups=groups)
    assert user_can_access(user, document(visibility="tenant_public"))
    for group in ["fab_eng", "fae_sales", "rd_core", "exec"]:
        assert user_can_access(user, document(acl_groups=[group])) == (role == group)
    shared = document(acl_groups=["fab_eng", "fae_sales"])
    assert user_can_access(user, shared) == (role in {"fab_eng", "fae_sales"})


def test_tenant_isolation():
    outsider = UserIdentity(user_id="u", tenant_id="other", groups=["staff"])
    doc = document(acl_users=["u"], acl_groups=["staff"], visibility="tenant_public")
    assert not user_can_access(outsider, doc)


def test_deny_overrides_all_grants():
    doc = document(
        acl_deny=["u"],
        acl_users=["u"],
        acl_groups=["staff"],
        visibility="tenant_public",
    )
    assert not user_can_access(staff, doc)


def test_personal_allowlist():
    assert user_can_access(staff, document(acl_users=["u"]))
    assert not user_can_access(staff, document(acl_users=["other"]))


def test_fail_closed():
    assert not user_can_access(staff, document())
    assert not user_can_access(staff, document(acl_groups=[]))
    with pytest.raises(ValidationError):
        document(visibility="public")
    with pytest.raises(ValidationError):
        document(acl_dney=["u"], visibility="tenant_public")


def test_filter_preserves_order_and_audits_denials():
    docs = [
        document("a", acl_users=["u"]),
        document("b"),
        document("c", visibility="tenant_public"),
    ]
    chunks = [
        DocumentChunk(
            chunk_id=f"{doc.doc_id}-1",
            meta=doc,
            text="正文",
            section="一",
            location="L1",
        )
        for doc in docs
    ]
    allowed, decisions = filter_authorized_chunks(chunks, staff)
    assert allowed == [chunks[0], chunks[2]]
    assert [(d.chunk_id, d.doc_id, d.allowed) for d in decisions] == [
        ("a-1", "a", True),
        ("b-1", "b", False),
        ("c-1", "c", True),
    ]
