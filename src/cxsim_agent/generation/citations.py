import json
import re
import unicodedata
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, StrictStr, ValidationError

from ..acl import user_can_access
from ..schemas import Citation, DocumentChunk, UserIdentity

REFUSAL = "当前可访问的资料不足以回答该问题。"


class EvidenceQuote(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ref_id: StrictInt = Field(ge=1)
    quote: StrictStr


class ClaimItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    statement: StrictStr
    evidence: list[EvidenceQuote]


class StructuredAnswerPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["answered", "rejected"]
    claims: list[ClaimItem] = Field(default_factory=list)


class LiteClaimItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    statement: StrictStr
    ref_ids: list[StrictInt]


class LiteStructuredAnswerPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["answered", "rejected"]
    claims: list[LiteClaimItem] = Field(default_factory=list)
    unanswered_note: StrictStr = ""


MAX_UNANSWERED_NOTE_LEN = 80


def build_structured_prompt(
    question: str,
    hits: list[tuple[DocumentChunk, float]],
    retry_errors: list[str] | None = None,
) -> str:
    context = "\n\n".join(
        f"[{i}] {chunk.meta.title} · {chunk.section}\n{chunk.text}"
        for i, (chunk, _) in enumerate(hits, 1)
    )
    prompt = (
        "你是鑫存半导体知识助手。仅依据下列资料回答问题。只能输出符合以下 Schema 的纯 JSON，"
        "JSON 外不得有任何解释文字。Schema 为 {status: answered|rejected, claims: "
        "[{statement: string, evidence: [{ref_id: integer, quote: string}]}]}。\n"
        "每条独立结论、数值计算项或表格条目单独拆分为一个 claim。statement 写清结论与推导，"
        "不要手写 [1] 编号。quote 必须是对应 [ref_id] 资料正文中的逐字连续原文子串，"
        "不得跨段拼接、改写原文或把计算结果伪装成原文。多条资料共同支撑时可列出多个 evidence。"
        f"资料不足时仅输出 {{\"status\":\"rejected\",\"claims\":[]}}，不得猜测或透露其他资料存在。\n"
        f"资料：\n{context}\n问题：{question}"
    )
    if retry_errors:
        prompt += "\n上一次输出校验失败，请严格修正后仅输出纯 JSON。失败原因：\n"
        prompt += "\n".join(f"- {error}" for error in retry_errors)
    return prompt


def _raw_json_text(raw_text: str) -> str:
    text = raw_text.strip()
    if text.startswith("```"):
        match = re.fullmatch(
            r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n```",
            text,
            re.DOTALL | re.IGNORECASE,
        )
        if not match:
            raise ValueError("代码围栏格式不完整")
        inner = match.group(1).strip()
        if not (inner.startswith("{") and inner.endswith("}")):
            raise ValueError("代码围栏内必须是纯 JSON 对象")
        return inner
    if text.startswith("{") and text.endswith("}"):
        return text
    raise ValueError("输出必须是纯 JSON 对象或完整代码围栏 JSON")


def parse_structured_payload(
    raw_text: str,
) -> tuple[StructuredAnswerPayload | None, list[str]]:
    try:
        data = json.loads(_raw_json_text(raw_text))
    except (json.JSONDecodeError, ValueError, TypeError) as exc:
        return None, [f"JSON 格式错误：{exc}"]
    try:
        return StructuredAnswerPayload.model_validate(data), []
    except ValidationError as exc:
        errors = []
        for error in exc.errors():
            path = ".".join(str(part) for part in error["loc"]) or "根对象"
            errors.append(f"Schema 校验失败（{path}）：{error['msg']}")
        return None, errors


def conservative_normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    return "\n".join(line for line in lines if line).casefold()


def validate_and_render(
    payload: StructuredAnswerPayload,
    hits: list[tuple[DocumentChunk, float]],
    user: UserIdentity,
) -> tuple[bool, list[str], str, list[Citation]]:
    if payload.status == "rejected":
        if payload.claims:
            return False, ["rejected 状态的 claims 必须为空"], "", []
        return True, [], REFUSAL, []
    errors: list[str] = []
    if not payload.claims:
        errors.append("answered 状态的 claims 不能为空")
    rendered: list[tuple[str, list[int], list[EvidenceQuote]]] = []
    marker_re = re.compile(r"\[(\d+)\]")
    trailing_re = re.compile(r"(?:\s*\[\d+\])+$")
    for claim_index, claim in enumerate(payload.claims, 1):
        if not claim.statement.strip():
            errors.append(f"第 {claim_index} 条 claim 的 statement 不能为空")
        if not claim.evidence:
            errors.append(f"第 {claim_index} 条 claim 的 evidence 不能为空")
        valid_evidence: list[EvidenceQuote] = []
        for ev_index, ev in enumerate(claim.evidence, 1):
            if type(ev.ref_id) is not int:
                errors.append(f"第 {claim_index} 条 evidence {ev_index} 的 ref_id 类型非法")
                continue
            if not 1 <= ev.ref_id <= len(hits):
                errors.append(f"第 {claim_index} 条 evidence {ev_index} 的 ref_id 越界")
                continue
            chunk = hits[ev.ref_id - 1][0]
            if not user_can_access(user, chunk.meta):
                errors.append(f"第 {claim_index} 条 evidence {ev_index} 无权访问资料")
            if not all(
                value.strip()
                for value in (
                    chunk.meta.doc_id,
                    chunk.meta.title,
                    chunk.meta.version,
                    chunk.section,
                    chunk.location,
                )
            ):
                errors.append(f"第 {claim_index} 条 evidence {ev_index} 的本地元数据不完整")
            norm_q = conservative_normalize(ev.quote)
            norm_c = conservative_normalize(chunk.text)
            if not norm_q:
                errors.append(f"第 {claim_index} 条 evidence {ev_index} 的 quote 不能为空")
            elif (norm_q != norm_c and len(norm_q) < 4) or norm_q not in norm_c:
                errors.append(f"第 {claim_index} 条 evidence {ev_index} 不是对应资料的连续原文")
            valid_evidence.append(ev)
        allowed = {ev.ref_id for ev in valid_evidence}
        illegal = sorted({int(ref) for ref in marker_re.findall(claim.statement)} - allowed)
        if illegal:
            errors.append(f"第 {claim_index} 条 statement 含未验证引用：{illegal}")
        clean_stmt = trailing_re.sub("", claim.statement).strip()
        if claim.statement.strip() and not clean_stmt:
            errors.append(f"第 {claim_index} 条 claim 去除尾缀编号后内容为空")
        rendered.append((clean_stmt, sorted(allowed), valid_evidence))
    if errors:
        return False, errors, "", []
    citation_rows: dict[tuple[int, str], Citation] = {}
    for _, _, evidence in rendered:
        for ev in evidence:
            chunk = hits[ev.ref_id - 1][0]
            key = (ev.ref_id, conservative_normalize(ev.quote))
            citation_rows.setdefault(
                key,
                Citation(
                    ref_id=ev.ref_id,
                    doc_id=chunk.meta.doc_id,
                    title=chunk.meta.title,
                    version=chunk.meta.version,
                    section=chunk.section,
                    location=chunk.location,
                    quote=ev.quote.strip(),
                ),
            )
    answer_lines = []
    for statement, refs, _ in rendered:
        tags = "".join(f"[{ref}]" for ref in refs)
        answer_lines.append(f"{statement} {tags}")
    answer_text = answer_lines[0] if len(answer_lines) == 1 else "\n".join(
        f"- {line}" for line in answer_lines
    )
    citations = sorted(citation_rows.values(), key=lambda c: c.ref_id)
    return True, [], answer_text, citations


def build_lite_structured_prompt(
    question: str,
    hits: list[tuple[DocumentChunk, float]],
    retry_errors: list[str] | None = None,
) -> str:
    context = "\n\n".join(
        f"[{i}] {chunk.meta.title} · {chunk.section}\n{chunk.text}"
        for i, (chunk, _) in enumerate(hits, 1)
    )
    prompt = (
        "你是鑫存半导体知识助手。仅依据下列资料简明回答问题。只能输出符合以下 Schema 的纯 JSON，"
        "JSON 外不得有任何解释文字。Schema 为 {status: answered|rejected, claims: "
        "[{statement: string, ref_ids: [integer]}], unanswered_note: string}。\n"
        "将核心结论、关键规则或数值计算结果按要点写成简洁的 claims，每条必须给出实际依据的资料编号列表 ref_ids"
        "（不要在 statement 中手写 [1] 编号，也不要抄写原文 quote）。"
        "仅当问题包含多部分且其中某部分当前资料未覆盖时，在 unanswered_note 中用一句不超过 60 字的中性说明指出缺口"
        "（例如“关于XX：当前可访问的资料不足以回答该问题。”，不得猜测或透露其他资料存在），否则留空字符串 \"\"。"
        '若整体资料不足以回答，仅输出 {"status":"rejected","claims":[],"unanswered_note":""}。\n'
        f"资料：\n{context}\n问题：{question}"
    )
    if retry_errors:
        prompt += "\n上一次输出校验失败，请严格修正后仅输出纯 JSON。失败原因：\n"
        prompt += "\n".join(f"- {error}" for error in retry_errors)
    return prompt


def parse_lite_structured_payload(
    raw_text: str,
) -> tuple[LiteStructuredAnswerPayload | None, list[str]]:
    try:
        data = json.loads(_raw_json_text(raw_text))
    except (json.JSONDecodeError, ValueError, TypeError) as exc:
        return None, [f"JSON 格式错误：{exc}"]
    try:
        return LiteStructuredAnswerPayload.model_validate(data), []
    except ValidationError as exc:
        errors = []
        for error in exc.errors():
            path = ".".join(str(part) for part in error["loc"]) or "根对象"
            errors.append(f"Schema 校验失败（{path}）：{error['msg']}")
        return None, errors


def validate_and_render_lite(
    payload: LiteStructuredAnswerPayload,
    hits: list[tuple[DocumentChunk, float]],
    user: UserIdentity,
) -> tuple[bool, list[str], str, list[Citation]]:
    note = payload.unanswered_note.strip()
    if payload.status == "rejected":
        errors: list[str] = []
        if payload.claims:
            errors.append("rejected 状态的 claims 必须为空")
        if note:
            errors.append("rejected 状态的 unanswered_note 必须为空")
        if errors:
            return False, errors, "", []
        return True, [], REFUSAL, []
    errors = []
    if not payload.claims:
        errors.append("answered 状态的 claims 不能为空")
    marker_re = re.compile(r"\[(\d+)\]")
    trailing_re = re.compile(r"(?:\s*\[\d+\])+$")
    if note:
        if len(note) > MAX_UNANSWERED_NOTE_LEN:
            errors.append(f"unanswered_note 长度不能超过 {MAX_UNANSWERED_NOTE_LEN} 字")
        if "\n" in note or "\r" in note:
            errors.append("unanswered_note 必须为单行简短说明")
        if marker_re.search(note):
            errors.append("unanswered_note 不得包含引用编号")
    rendered: list[tuple[str, list[int]]] = []
    used_refs: set[int] = set()
    for claim_index, claim in enumerate(payload.claims, 1):
        if not claim.statement.strip():
            errors.append(f"第 {claim_index} 条 claim 的 statement 不能为空")
        if not claim.ref_ids:
            errors.append(f"第 {claim_index} 条 claim 的 ref_ids 不能为空")
        valid_refs: list[int] = []
        for ref_index, ref_id in enumerate(claim.ref_ids, 1):
            if type(ref_id) is not int:
                errors.append(f"第 {claim_index} 条 ref_ids[{ref_index}] 类型非法")
                continue
            if not 1 <= ref_id <= len(hits):
                errors.append(f"第 {claim_index} 条 ref_ids[{ref_index}] 越界")
                continue
            chunk = hits[ref_id - 1][0]
            if not user_can_access(user, chunk.meta):
                errors.append(f"第 {claim_index} 条 ref_ids[{ref_index}] 无权访问资料")
            if not all(
                value.strip()
                for value in (
                    chunk.meta.doc_id,
                    chunk.meta.title,
                    chunk.meta.version,
                    chunk.section,
                    chunk.location,
                    chunk.text,
                )
            ):
                errors.append(f"第 {claim_index} 条 ref_ids[{ref_index}] 的本地元数据或正文不完整")
            valid_refs.append(ref_id)
        allowed = set(valid_refs)
        illegal = sorted({int(ref) for ref in marker_re.findall(claim.statement)} - allowed)
        if illegal:
            errors.append(f"第 {claim_index} 条 statement 含未验证引用：{illegal}")
        clean_stmt = trailing_re.sub("", claim.statement).strip()
        if claim.statement.strip() and not clean_stmt:
            errors.append(f"第 {claim_index} 条 claim 去除尾缀编号后内容为空")
        used_refs.update(allowed)
        rendered.append((clean_stmt, sorted(allowed)))
    if errors:
        return False, errors, "", []
    citations = []
    for ref_id in sorted(used_refs):
        chunk = hits[ref_id - 1][0]
        citations.append(
            Citation(
                ref_id=ref_id,
                doc_id=chunk.meta.doc_id,
                title=chunk.meta.title,
                version=chunk.meta.version,
                section=chunk.section,
                location=chunk.location,
                quote=chunk.text.strip(),
            )
        )
    answer_lines = [
        f"{statement} {''.join(f'[{ref}]' for ref in refs)}"
        for statement, refs in rendered
    ]
    if note:
        answer_lines.append(note)
    answer_text = (
        answer_lines[0]
        if len(answer_lines) == 1
        else "\n".join(f"- {line}" for line in answer_lines)
    )
    return True, [], answer_text, citations
