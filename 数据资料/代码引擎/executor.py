"""AST → 分阶段 Polars 求值。算子走 ops（默认 operators_demo）。"""

from __future__ import annotations

from dataclasses import dataclass, field

import polars as pl

try:
    from .ops import date_col, get_operator, symbol_col
    from .parser import ASTNode, FieldRef, FuncCall, NumberLit, parse_expression
except ImportError:
    from ops import date_col, get_operator, symbol_col
    from parser import ASTNode, FieldRef, FuncCall, NumberLit, parse_expression


@dataclass
class _ExecutionContext:
    frame: pl.LazyFrame
    temp_columns: list[str] = field(default_factory=list)
    counter: int = 0

    def next_temp_name(self) -> str:
        self.counter += 1
        return f"__expr_{self.counter:04d}"


def _number_value(node: NumberLit) -> int | float:
    return int(node.value) if node.value == int(node.value) else node.value


def _to_expr(value: pl.Expr | int | float) -> pl.Expr:
    if isinstance(value, pl.Expr):
        return value
    return pl.lit(value)


def _nullify_non_finite(expr: pl.Expr) -> pl.Expr:
    return (
        pl.when(expr.is_null() | expr.is_finite())
        .then(expr)
        .otherwise(pl.lit(None, dtype=pl.Float64))
    )


def _finalize_factor_expr(expr: pl.Expr, *, filter_finite: bool) -> pl.Expr:
    if filter_finite:
        return expr
    return _nullify_non_finite(expr)


def _materialize(ctx: _ExecutionContext, expr: pl.Expr) -> pl.Expr:
    temp_name = ctx.next_temp_name()
    ctx.frame = ctx.frame.with_columns(expr.alias(temp_name))
    ctx.temp_columns.append(temp_name)
    return pl.col(temp_name)


def _compile_ast_in_stages(
    node: ASTNode,
    ctx: _ExecutionContext,
) -> pl.Expr | int | float:
    if isinstance(node, NumberLit):
        return _number_value(node)
    if isinstance(node, FieldRef):
        return pl.col(node.name)
    if isinstance(node, FuncCall):
        op = get_operator(node.name)
        evaluated_args = [_compile_ast_in_stages(arg, ctx) for arg in node.args]
        return _materialize(ctx, _to_expr(op(*evaluated_args)))
    raise TypeError(f"Unknown AST node type: {type(node)}")


def compute_factors_from_asts(
    df: pl.LazyFrame,
    factor_asts: dict[str, ASTNode],
    *,
    filter_finite: bool = False,
    output_columns: list[str] | None = None,
    sub_batch_size: int = 20,
) -> pl.LazyFrame:
    """基于已解析 AST 批量计算因子。嵌套时序/截面会分阶段落中间列。"""
    source_cols = list(df.collect_schema().names())
    names = set(source_cols)
    sym, dt = symbol_col(), date_col()
    if sym in names and dt in names:
        df = df.sort([sym, dt])
    elif sym not in names or dt not in names:
        missing = [c for c in (sym, dt) if c not in names]
        raise ValueError(
            f"missing grouping columns {missing}; have {source_cols}. "
            f"Call configure(symbol_col=..., date_col=...) or rename the panel."
        )

    ctx = _ExecutionContext(frame=df)
    factor_names = list(factor_asts)
    completed_factors: list[str] = []

    for idx, (factor_col, ast) in enumerate(factor_asts.items(), start=1):
        final_value = _compile_ast_in_stages(ast, ctx)
        factor_expr = _finalize_factor_expr(
            _to_expr(final_value),
            filter_finite=filter_finite,
        ).alias(factor_col)
        ctx.frame = ctx.frame.with_columns(factor_expr)
        completed_factors.append(factor_col)

        is_sub_batch_boundary = idx % sub_batch_size == 0
        is_last_factor = idx == len(factor_asts)
        if is_sub_batch_boundary and not is_last_factor:
            keep_cols = source_cols + completed_factors
            materialized = ctx.frame.select(keep_cols).collect()
            ctx.frame = materialized.lazy()
            ctx.temp_columns.clear()

    result = ctx.frame
    if filter_finite and factor_names:
        finite_mask = pl.all_horizontal([pl.col(name).is_finite() for name in factor_names])
        result = result.filter(finite_mask)
    if output_columns is not None:
        result = result.select(output_columns)
    elif ctx.temp_columns:
        result = result.drop(ctx.temp_columns)
    return result


def compute_factor(
    df: pl.LazyFrame,
    expression: str,
    factor_col: str = "factor",
    *,
    filter_finite: bool = False,
) -> pl.LazyFrame:
    ast = parse_expression(expression)
    return compute_factors_from_asts(
        df,
        {factor_col: ast},
        filter_finite=filter_finite,
    )
