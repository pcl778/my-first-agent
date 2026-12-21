import re
from collections.abc import Sequence
from typing import Any

_UNTRIGGERED_CLARIFY_RE = re.compile(
    r"(?:请(?:您)?(?:先)?(?:补充|提供|更正|核对(?:并(?:补充|更正))?)|"
    r"(?:尚需|还需|仍需)(?:您)?(?:补充|提供|核对|更正))"
)


def looks_like_untriggered_clarification(text: str) -> bool:
    """检测纯文本草稿是否正在要求用户补充/核对/更正参数却未调用追问工具。"""
    return bool(text and _UNTRIGGERED_CLARIFY_RE.search(text))


class ClarificationError(ValueError):
    """追问或转人工控制工具参数不符合协议。"""


STANDARD_SLOTS = {
    "wafer_type": "晶圆片型（量产片或工程片）",
    "fab": "所属厂区（FAB1 或 FAB2）",
    "unit_price": "产品含税单价 P",
    "station_days": "经确认的驻厂天数",
    "N": "同批出货总数 N",
    "D": "FA 确认不良数量 D",
    "city": "出差或驻厂城市",
    "level": "员工职级",
    "date": "相关业务日期（检测日、住宿当晚日期或 RMA 申请日）",
    "manager_approved": "部门经理是否已批准超额部分",
    "warranty_status": "是否在质保期内",
    "fa_confirmed": "FA 是否已确认企业责任及不良数量",
}


def _normalize_slot(slot: Any) -> str:
    if not isinstance(slot, str):
        return ""
    value = slot.strip()
    if value.casefold() == "n":
        return "N"
    if value.casefold() == "d":
        return "D"
    return value.casefold()


def validate_clarification_args(
    arguments: dict[str, Any], *, asked_slots: Sequence[str] = ()
) -> tuple[list[str], str]:
    if not isinstance(arguments, dict):
        raise ClarificationError("追问参数必须是对象")
    raw_slots = arguments.get("missing_slots")
    if not isinstance(raw_slots, list) or not 1 <= len(raw_slots) <= 5:
        raise ClarificationError("missing_slots 必须是长度 1 到 5 的非空列表")
    slots: list[str] = []
    for raw_slot in raw_slots:
        normalized = _normalize_slot(raw_slot)
        if normalized not in STANDARD_SLOTS:
            available = ", ".join(STANDARD_SLOTS)
            raise ClarificationError(f"非法槽位名，可用标准槽位：{available}")
        if normalized not in slots:
            slots.append(normalized)
    asked = {_normalize_slot(slot) for slot in asked_slots}
    if any(slot in asked for slot in slots):
        raise ClarificationError("禁止重复追问已询问过的槽位")
    message = arguments.get("message")
    if not isinstance(message, str) or not message.strip():
        raise ClarificationError("message 必须是非空字符串")
    return slots, message.strip()


def validate_escalation_args(arguments: dict[str, Any]) -> tuple[str, str]:
    if not isinstance(arguments, dict):
        raise ClarificationError("转人工参数必须是对象")
    reason = arguments.get("reason")
    message = arguments.get("message")
    if not isinstance(reason, str) or not reason.strip():
        raise ClarificationError("reason 必须是非空字符串")
    if not isinstance(message, str) or not message.strip():
        raise ClarificationError("message 必须是非空字符串")
    return reason.strip(), message.strip()


_CLARIFICATION_DESCRIPTION = (
    "仅当已授权制度明确缺少必要参数无法唯一确定结论，或用户输入参数违反制度合法性条件（须核对输入）时调用。"
    "message 先给出已可确定的部分结论并附 [n] 编号，再说明需补充或核对的参数。"
    "若制度要求输入非法时不出金额，回复中绝不要写任何具体金额数字（含单价）。"
    "只问上限/比例/规则定义、条件已齐全、或属于资料未收录/无权访问时严禁调用。"
)

CLARIFY_TOOLS = [{
    "type": "function",
    "function": {
        "name": "request_clarification",
        "description": _CLARIFICATION_DESCRIPTION,
        "parameters": {
            "type": "object",
            "properties": {
                "missing_slots": {
                    "type": "array", "minItems": 1, "maxItems": 5,
                    "items": {"type": "string", "enum": list(STANDARD_SLOTS)},
                },
                "message": {"type": "string"},
            },
            "required": ["missing_slots", "message"],
            "additionalProperties": False,
        },
    },
}]

_ESCALATION_DESCRIPTION = (
    "仅当已授权制度原文明确规定“转人工核定 / 转人工处理”（如城市或职级未列入字典、超保案件）时调用。"
    "message 中需引用制度原文 [n] 并说明不能自动归类或默认定档。"
    "严禁用于知识库未收录的新主题/假别/实时状态或无权查看的机密资料，这类情况必须直接回复标准拒答文本，不要调用本工具。"
)

ESCALATE_TOOLS = [{
    "type": "function",
    "function": {
        "name": "escalate_to_human",
        "description": _ESCALATION_DESCRIPTION,
        "parameters": {
            "type": "object",
            "properties": {
                "reason": {"type": "string"},
                "message": {"type": "string"},
            },
            "required": ["reason", "message"],
            "additionalProperties": False,
        },
    },
}]

__all__ = [
    "CLARIFY_TOOLS",
    "ESCALATE_TOOLS",
    "STANDARD_SLOTS",
    "ClarificationError",
    "looks_like_untriggered_clarification",
    "validate_clarification_args",
    "validate_escalation_args",
]
