"""AST 白名单 Decimal 计算器。"""

import ast
import decimal
import math
from collections.abc import Sequence
from decimal import Decimal
from typing import Any

MAX_EXPR_LEN = 256
MAX_AST_NODES = 64
MAX_AST_DEPTH = 16
MAX_MAGNITUDE = Decimal("1e18")
MAX_ITEMS_PER_CALL = 10
_ALLOWED_BINOPS = (ast.Add, ast.Sub, ast.Mult, ast.Div)
_ALLOWED_FUNCTIONS = {"abs", "min", "max"}


class CalculatorError(ValueError):
    """输入或计算结果不符合计算器安全边界。"""


def _fail(message: str) -> None:
    raise CalculatorError(message)


def _check_decimal(value: Decimal) -> Decimal:
    if not value.is_finite() or abs(value) > MAX_MAGNITUDE:
        _fail("数值超出安全范围")
    return value


def _validate_tree(tree: ast.AST) -> None:
    nodes = list(ast.walk(tree))
    if len(nodes) > MAX_AST_NODES:
        _fail("表达式 AST 节点数超限")
    depths: list[tuple[ast.AST, int]] = [(tree, 1)]
    max_depth = 0
    while depths:
        node, depth = depths.pop()
        max_depth = max(max_depth, depth)
        depths.extend((child, depth + 1) for child in ast.iter_child_nodes(node))
    if max_depth > MAX_AST_DEPTH:
        _fail("表达式 AST 深度超限")


def _evaluate(node: ast.AST) -> Decimal:
    if isinstance(node, ast.Constant):
        if type(node.value) not in (int, float):
            _fail("只允许整数或有限浮点常量")
        if isinstance(node.value, float) and not math.isfinite(node.value):
            _fail("浮点常量必须有限")
        return _check_decimal(Decimal(str(node.value)))
    if isinstance(node, ast.UnaryOp):
        if not isinstance(node.op, (ast.UAdd, ast.USub)):
            _fail("不支持的单目运算")
        value = _evaluate(node.operand)
        return _check_decimal(value if isinstance(node.op, ast.UAdd) else -value)
    if isinstance(node, ast.BinOp):
        if not isinstance(node.op, _ALLOWED_BINOPS):
            _fail("只支持 +、-、*、/")
        left = _evaluate(node.left)
        right = _evaluate(node.right)
        if isinstance(node.op, ast.Add):
            result = left + right
        elif isinstance(node.op, ast.Sub):
            result = left - right
        elif isinstance(node.op, ast.Mult):
            result = left * right
        else:
            if right == 0:
                _fail("除数不能为零")
            result = left / right
        return _check_decimal(result)
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _ALLOWED_FUNCTIONS:
            _fail("只允许调用 abs、min、max")
        if node.keywords or any(isinstance(arg, ast.Starred) for arg in node.args):
            _fail("不支持关键字参数或展开参数")
        count = len(node.args)
        if node.func.id == "abs" and count != 1:
            _fail("abs 必须接收 1 个参数")
        if node.func.id in {"min", "max"} and not 2 <= count <= 10:
            _fail("min/max 必须接收 2 到 10 个参数")
        values = [_evaluate(arg) for arg in node.args]
        if node.func.id == "abs":
            return _check_decimal(abs(values[0]))
        result = min(values) if node.func.id == "min" else max(values)
        return _check_decimal(result)
    _fail("表达式包含不允许的 AST 节点")


def evaluate_decimal_expression(expression: str) -> tuple[Decimal, bool]:
    if not isinstance(expression, str) or not expression.strip():
        _fail("表达式不能为空")
    if len(expression) > MAX_EXPR_LEN:
        _fail("表达式长度超限")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise CalculatorError("表达式语法错误") from exc
    _validate_tree(tree)
    with decimal.localcontext() as ctx:
        ctx.prec = 28
        ctx.Emax = 100
        ctx.Emin = -100
        ctx.rounding = decimal.ROUND_HALF_UP
        ctx.flags[decimal.Inexact] = False
        ctx.flags[decimal.Rounded] = False
        try:
            value = _check_decimal(_evaluate(tree.body))
        except (decimal.DecimalException, OverflowError) as exc:
            raise CalculatorError("十进制计算失败") from exc
        return value, bool(ctx.flags[decimal.Inexact])


def _format_decimal(value: Decimal) -> str:
    if value == 0:
        return "0"
    return format(value.normalize(), "f")


def round_decimal_half_up(value: Decimal, digits: int) -> str:
    if type(digits) is not int or not 0 <= digits <= 6:
        _fail("round_digits 必须是 0 到 6 的整数")
    quantum = Decimal("1") if digits == 0 else Decimal(f"1e-{digits}")  # noqa: FURB157
    try:
        rounded = value.quantize(quantum, rounding=decimal.ROUND_HALF_UP)
    except decimal.DecimalException as exc:
        raise CalculatorError("舍入失败") from exc
    if rounded == 0:
        return "0" if digits == 0 else f"0.{0:0{digits}d}"
    return format(rounded, f".{digits}f")


def evaluate_batch(items: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    if not isinstance(items, list) or not items or len(items) > MAX_ITEMS_PER_CALL:
        _fail("items 必须是 1 到 10 项的列表")
    results = []
    for item in items:
        if not isinstance(item, dict):
            _fail("每条计算项必须是对象")
        label = item.get("label")
        expression = item.get("expression")
        digits = item.get("round_digits")
        if not isinstance(label, str) or not label.strip() or len(label) > 80:
            _fail("label 必须是非空且不超过 80 字符的字符串")
        if not isinstance(expression, str) or not expression.strip():
            _fail("expression 必须是非空字符串")
        if digits is not None and (type(digits) is not int or not 0 <= digits <= 6):
            _fail("round_digits 必须是 null 或 0 到 6 的整数")
        value, inexact = evaluate_decimal_expression(expression)
        results.append({
            "label": label,
            "expression": expression,
            "value": _format_decimal(value),
            "inexact": inexact,
            "rounded": round_decimal_half_up(value, digits) if digits is not None else None,
            "precision": 28,
            "rounding": "ROUND_HALF_UP",
        })
    return results
