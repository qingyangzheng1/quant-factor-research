# -*- coding: utf-8 -*-
"""公开 Demo 算子：仅保证规则样例可跑，非正式全量算子库。

样例：
    SafeDiv(Sub(close, Delay(open, 1)), TS_Mean(high, 20))

只包含 Delay / TS_Mean / Sub / SafeDiv。全量库由主办方另行提供。
"""
from __future__ import annotations

from typing import Callable

import polars as pl

_SYMBOL_COL = "stock_code"
_DATE_COL = "trade_date"

_REGISTRY: dict[str, Callable] = {}
_DOCS: dict[str, str] = {}
_ALIASES: dict[str, str] = {}


def configure(*, symbol_col: str | None = None, date_col: str | None = None) -> None:
    global _SYMBOL_COL, _DATE_COL
    if symbol_col is not None:
        _SYMBOL_COL = symbol_col
    if date_col is not None:
        _DATE_COL = date_col


def symbol_col() -> str:
    return _SYMBOL_COL


def date_col() -> str:
    return _DATE_COL


def register(name: str, doc: str = "") -> Callable[[Callable], Callable]:
    def decorator(fn: Callable) -> Callable:
        if name in _REGISTRY:
            raise ValueError(f"Duplicate operator registration: {name}")
        _REGISTRY[name] = fn
        _DOCS[name] = (doc or (fn.__doc__ or "")).strip().splitlines()[0] if (doc or fn.__doc__) else ""
        return fn

    return decorator


def resolve_name(name: str) -> str:
    return _ALIASES.get(name, name)


def get_operator(name: str) -> Callable:
    key = resolve_name(name)
    if key not in _REGISTRY:
        raise KeyError(f"Unknown operator: {name} (resolved={key})")
    return _REGISTRY[key]


def has_operator(name: str) -> bool:
    return resolve_name(name) in _REGISTRY


def list_operators(*, include_aliases: bool = False) -> list[str]:
    names = sorted(_REGISTRY)
    if include_aliases:
        names = sorted(set(names) | set(_ALIASES))
    return names


def operator_docs() -> dict[str, str]:
    return {k: _DOCS.get(k, "") for k in list_operators()}


def _to_float(col: pl.Expr) -> pl.Expr:
    return col.cast(pl.Float64)


def _over_symbol(expr: pl.Expr) -> pl.Expr:
    return expr.over(_SYMBOL_COL)


@register("Delay", "延迟 shift(period)")
def Delay(col: pl.Expr, period: int) -> pl.Expr:
    return _over_symbol(col.shift(period))


@register("TS_Mean", "滚动均值")
def TS_Mean(col: pl.Expr, window: int) -> pl.Expr:
    return _over_symbol(_to_float(col).rolling_mean(window, min_samples=1))


@register("Sub", "x-y")
def Sub(x: pl.Expr, y: pl.Expr) -> pl.Expr:
    return x - y


@register("SafeDiv", "安全除：|y|<1e-10 或 null → 0")
def SafeDiv(x: pl.Expr, y: pl.Expr) -> pl.Expr:
    x, y = _to_float(x), _to_float(y)
    raw = x / y
    out = pl.when(y.is_null() | (y.abs() < 1e-10)).then(pl.lit(0.0)).otherwise(raw)
    return pl.when(out.is_null() | ~out.is_finite()).then(pl.lit(0.0)).otherwise(out)
