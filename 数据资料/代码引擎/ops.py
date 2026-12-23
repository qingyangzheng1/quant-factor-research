"""项目内算子库：公开 Demo（operators_demo.py）。"""

from __future__ import annotations

from pathlib import Path
from types import ModuleType

try:
    from . import operators_demo as _operators
except ImportError:
    import operators_demo as _operators

OPERATORS_PATH = Path(__file__).parent / "operators_demo.py"


def load_operators(path: Path | None = None) -> ModuleType:
    if path is not None and Path(path) != OPERATORS_PATH:
        raise ValueError(f"operators are bundled at {OPERATORS_PATH}, not {path}")
    return _operators


def configure(*, symbol_col: str | None = None, date_col: str | None = None) -> None:
    _operators.configure(symbol_col=symbol_col, date_col=date_col)


def symbol_col() -> str:
    return str(_operators.symbol_col())


def date_col() -> str:
    return str(_operators.date_col())


def get_operator(name: str):
    return _operators.get_operator(name)


def has_operator(name: str) -> bool:
    return bool(_operators.has_operator(name))


def list_operators(*, include_aliases: bool = False) -> list[str]:
    return list(_operators.list_operators(include_aliases=include_aliases))


def resolve_name(name: str) -> str:
    return str(_operators.resolve_name(name))
