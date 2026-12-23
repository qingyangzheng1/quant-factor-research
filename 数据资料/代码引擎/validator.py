"""表达式静态校验：字段白名单 + 当前算子库白名单。"""

from __future__ import annotations

try:
    from .ops import has_operator
    from .parser import ASTNode, FieldRef, FuncCall, NumberLit, parse_expression
except ImportError:
    from ops import has_operator
    from parser import ASTNode, FieldRef, FuncCall, NumberLit, parse_expression


class ExpressionValidationError(ValueError):
    pass


def _walk(node: ASTNode):
    yield node
    if isinstance(node, FuncCall):
        for arg in node.args:
            yield from _walk(arg)


def validate_expression(
    expression: str,
    available_fields: list[str] | None = None,
) -> ASTNode:
    ast = parse_expression(expression)
    for current in _walk(ast):
        if isinstance(current, FuncCall) and not has_operator(current.name):
            raise ExpressionValidationError(f"Unknown operator: {current.name}")
        if (
            available_fields is not None
            and isinstance(current, FieldRef)
            and current.name not in set(available_fields)
        ):
            allowed = ", ".join(sorted(available_fields))
            raise ExpressionValidationError(
                f'Unknown field: "{current.name}"; allowed fields: [{allowed}]'
            )
        if isinstance(current, NumberLit):
            continue
    return ast
