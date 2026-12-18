from collections.abc import Iterable

from .schemas import AclDecision, DocumentChunk, DocumentMeta, UserIdentity


def user_can_access(user: UserIdentity, doc: DocumentMeta) -> bool:
    if user.tenant_id != doc.acl_tenant:
        return False
    if user.user_id in doc.acl_deny:
        return False
    if user.user_id in doc.acl_users:
        return True
    if set(user.groups) & set(doc.acl_groups):
        return True
    return doc.visibility == "tenant_public"


def filter_authorized_chunks(
    chunks: Iterable[DocumentChunk], user: UserIdentity
) -> tuple[list[DocumentChunk], list[AclDecision]]:
    allowed = []
    decisions = []
    for chunk in chunks:
        granted = user_can_access(user, chunk.meta)
        decisions.append(
            AclDecision(
                chunk_id=chunk.chunk_id, doc_id=chunk.meta.doc_id, allowed=granted
            )
        )
        if granted:
            allowed.append(chunk)
    return allowed, decisions
