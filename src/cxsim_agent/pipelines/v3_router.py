from collections.abc import Sequence
from dataclasses import dataclass
from re import IGNORECASE, findall, search
from typing import Literal

from ..acl import user_can_access
from ..schemas import DocumentChunk, DocumentMeta, UserIdentity


@dataclass(frozen=True)
class RouteDecision:
    route: Literal["v1", "v2"]
    reasons: tuple[str, ...]
    mount_calculator: bool
    mount_clarification: bool
    mount_multi_step: bool


def needs_calculator(question: str) -> bool:
    """纯正信号单调判定：不含负向短路，叠加任意算术特征只增不减。"""
    q = question.casefold()
    arithmetic = (
        "算术", "核算", "赔付", "折让", "比例", "超标", "封顶", "报销", "自理",
        "津贴", "合计", "dppm", "单价", "逐晚", "逐条", "逐个", "分别能报",
        "各档折让", "金额", "赔偿", "费用", "应付", "总价", "计算",
    )
    if any(token in q for token in arithmetic):
        return True
    if search(r"(?:\d+(?:\.\d+)?\s*(?:元|万元|万件|件|片|晚|%))", q):
        return True
    if search(r"\(\s*[+-]?\d+(?:\.\d+)?\s*[,，]\s*[+-]?\d+(?:\.\d+)?\s*\)", q):
        return True
    return bool(search(r"[+-]?\d+\.\d+", q) or search(r"[（(][+-]?\d", q))


def _version_signal(question: str, hits: Sequence[tuple[DocumentChunk, float]]) -> bool:
    by_policy: dict[str, set[str]] = {}
    for chunk, _ in hits:
        by_policy.setdefault(chunk.meta.policy_id, set()).add(chunk.meta.doc_id)
    if any(len(ids) >= 2 for ids in by_policy.values()):
        return True
    years = findall(r"(?:19|20)\d{2}", question)
    dates = findall(r"\d{4}[-/]\d{1,2}[-/]\d{1,2}", question)
    words = ("跨年", "对比", "对照", "旧版", "原标准", "修订前", "变更前", "变更通知", "哪版", "现行制度与旧行程")
    return len(set(years)) >= 2 or len(dates) >= 2 or any(word in question for word in words)


def _cross_reference_signal(
    hits: Sequence[tuple[DocumentChunk, float]], user: UserIdentity, docs: Sequence[DocumentMeta], scan_top_n: int
) -> bool:
    seen = {chunk.meta.doc_id for chunk, _ in hits}
    refs = {ref for chunk, _ in hits[:scan_top_n] for ref in findall(r"DOC-[A-Z]{3}-\d{2}", chunk.text)}
    return any(meta.doc_id in refs and meta.doc_id not in seen and user_can_access(user, meta) for meta in docs)


def _conditional_signal(question: str) -> bool:
    q = question
    patterns = (
        r"P[1-9].*(?:出差|驻厂|住宿|上限)",
        r"(?:量产片|工程片|Major|Minor|Critical).*(?:岗位码|签批|处置|等级)",
        r"(?:套刻偏差|读数).*(?:等级|处置)",
        r"(?:在保|FA|RMA).*(?:折让|补发|签批)",
        r"(?:顺带|另外).+",
        r"直接按.*定",
        r"按其他.*定",
    )
    return any(search(pattern, q, flags=IGNORECASE) for pattern in patterns)


def decide_route(
    question: str,
    hits: Sequence[tuple[DocumentChunk, float]],
    *,
    user: UserIdentity,
    docs: Sequence[DocumentMeta],
    awaiting_clarification: bool = False,
    scan_top_n: int = 3,
) -> RouteDecision:
    calc = needs_calculator(question)
    if awaiting_clarification:
        return RouteDecision("v2", ("pending_clarification",), calc, True, True)
    reasons: list[str] = []
    if calc:
        reasons.append("numeric_calculation")
    if _version_signal(question, hits):
        reasons.append("version_comparison")
    if _cross_reference_signal(hits, user, docs, scan_top_n):
        reasons.append("cross_doc_reference")
    if _conditional_signal(question):
        reasons.append("conditional_or_slot_risk")
    if not reasons:
        return RouteDecision("v1", ("simple_single_hop",), False, False, False)
    return RouteDecision("v2", tuple(reasons), calc, True, True)


def run_v3(request, store, llm, settings, checkpointer=None):
    from .v2_graph import run_v2
    return run_v2(request, store, llm, settings, checkpointer=checkpointer, adaptive_router=True)
