"""独立因子公式解析 / 计算（默认算子来自 operators_demo.py）。"""

try:
    from .compute import (
        DEFAULT_OUTPUT_DIR,
        compute_formula,
        compute_formulas,
        load_factor_formulas,
        normalize_factor_formulas,
        run,
        save_factors,
    )
    from .executor import compute_factor, compute_factors_from_asts
    from .ops import (
        OPERATORS_PATH,
        configure,
        get_operator,
        has_operator,
        list_operators,
        resolve_name,
    )
    from .parser import ASTNode, FieldRef, FuncCall, NumberLit, parse_expression
    from .validator import ExpressionValidationError, validate_expression
except ImportError:
    from compute import (
        DEFAULT_OUTPUT_DIR,
        compute_formula,
        compute_formulas,
        load_factor_formulas,
        normalize_factor_formulas,
        run,
        save_factors,
    )
    from executor import compute_factor, compute_factors_from_asts
    from ops import (
        OPERATORS_PATH,
        configure,
        get_operator,
        has_operator,
        list_operators,
        resolve_name,
    )
    from parser import ASTNode, FieldRef, FuncCall, NumberLit, parse_expression
    from validator import ExpressionValidationError, validate_expression

__all__ = [
    "ASTNode",
    "DEFAULT_OUTPUT_DIR",
    "ExpressionValidationError",
    "FieldRef",
    "FuncCall",
    "NumberLit",
    "OPERATORS_PATH",
    "compute_factor",
    "compute_formula",
    "compute_formulas",
    "compute_factors_from_asts",
    "configure",
    "get_operator",
    "has_operator",
    "list_operators",
    "load_factor_formulas",
    "normalize_factor_formulas",
    "parse_expression",
    "resolve_name",
    "run",
    "save_factors",
    "validate_expression",
]
