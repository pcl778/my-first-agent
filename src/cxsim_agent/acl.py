import re
from collections.abc import Iterable

from .schemas import AclDecision, DocumentChunk, DocumentMeta, UserIdentity

_DOC_ID_RE = re.compile(r"(?<![A-Za-z0-9])DOC-[A-Z]{3}-\d{2}(?![A-Za-z0-9])")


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


def redact_unauthorized_doc_ids(
    text: str, user: UserIdentity, docs: Iterable[DocumentMeta]
) -> tuple[str, list[str]]:
    """对文本中出现且当前用户无权访问的库内文档编号做通用脱敏，避免暴露受限文档存在性。"""
    if not text:
        return text, []
    by_id = {doc.doc_id: doc for doc in docs}
    redacted: list[str] = []

    def _replace(match: re.Match[str]) -> str:
        doc_id = match.group(0)
        meta = by_id.get(doc_id)
        if meta is not None and not user_can_access(user, meta):
            if doc_id not in redacted:
                redacted.append(doc_id)
            return "相关制度"
        return doc_id

    return _DOC_ID_RE.sub(_replace, text), redacted
