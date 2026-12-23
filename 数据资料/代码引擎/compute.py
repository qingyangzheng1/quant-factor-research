"""公式字符串 → 因子表。解析 + 校验 + ops 计算。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import polars as pl

try:
    from .executor import compute_factors_from_asts
    from .ops import configure
    from .validator import validate_expression
except ImportError:
    from executor import compute_factors_from_asts
    from ops import configure
    from validator import validate_expression

DEFAULT_OUTPUT_DIR = Path("output")
KEY_COLUMNS = ["stock_code", "trade_date"]


def compute_formulas(
    df: pl.DataFrame | pl.LazyFrame,
    formulas: dict[str, str],
    *,
    symbol_col: str = "stock_code",
    date_col: str = "trade_date",
    filter_finite: bool = False,
    keep_source: bool = False,
) -> pl.DataFrame:
    """解析并计算一批公式，返回含键列 + 因子列的 DataFrame。"""
    if not formulas:
        raise ValueError("formulas is empty")
    configure(symbol_col=symbol_col, date_col=date_col)
    lf = df.lazy() if isinstance(df, pl.DataFrame) else df
    cols = list(lf.collect_schema().names())
    asts = {name: validate_expression(expr, cols) for name, expr in formulas.items()}
    keep = [symbol_col, date_col] if {symbol_col, date_col}.issubset(set(cols)) else []
    output_columns = (cols if keep_source else keep) + list(formulas)
    # 去重且保序
    seen: set[str] = set()
    output_columns = [c for c in output_columns if not (c in seen or seen.add(c))]
    return compute_factors_from_asts(
        lf,
        asts,
        filter_finite=filter_finite,
        output_columns=output_columns or None,
    ).collect()


def compute_formula(
    df: pl.DataFrame | pl.LazyFrame,
    expression: str,
    factor_col: str = "factor",
    **kwargs,
) -> pl.DataFrame:
    return compute_formulas(df, {factor_col: expression}, **kwargs)


def save_factors(
    df: pl.DataFrame,
    path: str | Path | None = None,
    *,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    name: str = "factors.parquet",
) -> Path:
    out = Path(path) if path is not None else Path(output_dir) / name
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix.lower() == ".csv":
        df.write_csv(out)
    else:
        df.write_parquet(out)
    return out


def _as_formula_item(code: str, item: Any) -> dict[str, str]:
    code = str(code).strip()
    if not code:
        raise ValueError("empty factor_code")
    if isinstance(item, str):
        formula = item.strip()
        owner = model = ""
    elif isinstance(item, dict):
        formula = str(item.get("formula") or item.get("expression") or "").strip()
        owner = str(item.get("factor_owner") or item.get("owner") or "").strip()
        model = str(item.get("model") or "").strip()
        code = str(item.get("factor_code") or item.get("factor_name") or code).strip()
    else:
        raise ValueError(f"factor entry for {code!r} must be a formula string or object")
    if not formula:
        raise ValueError(f"factor {code!r} has empty formula")
    return {
        "factor_code": code,
        "factor_owner": owner,
        "formula": formula,
        "model": model,
    }


def normalize_factor_formulas(raw: Any) -> dict[str, dict[str, str]]:
    """把 ToEric / 挖掘 JSON 统一成 {factor_code: {factor_code, factor_owner, formula, model}}."""
    if raw is None:
        return {}
    if isinstance(raw, str) or isinstance(raw, Path):
        text = Path(raw).read_text(encoding="utf-8") if Path(str(raw)).exists() else str(raw)
        raw = json.loads(text)
    result: dict[str, dict[str, str]] = {}
    if isinstance(raw, dict):
        for code, item in raw.items():
            rec = _as_formula_item(code, item)
            result[rec["factor_code"]] = rec
        return result
    if isinstance(raw, list):
        for item in raw:
            if not isinstance(item, dict):
                raise ValueError("factor-formulas list items must be objects")
            rec = _as_formula_item(item.get("factor_code") or item.get("factor_name") or "", item)
            result[rec["factor_code"]] = rec
        return result
    raise ValueError("factor-formulas must be a JSON object or list")


def load_factor_formulas(path: str | Path) -> dict[str, dict[str, str]]:
    src = Path(path)
    if not src.exists():
        raise FileNotFoundError(f"factor-formulas file not found: {src}")
    return normalize_factor_formulas(json.loads(src.read_text(encoding="utf-8")))


def build_factor_metadata(factor_formulas: dict[str, dict[str, str]]) -> pl.DataFrame:
    rows = [
        {
            "factor_code": code,
            "factor_owner": str(item.get("factor_owner") or ""),
            "formula": str(item.get("formula") or ""),
            "model": str(item.get("model") or ""),
        }
        for code, item in factor_formulas.items()
    ]
    if not rows:
        return pl.DataFrame(
            schema={
                "factor_code": pl.Utf8,
                "factor_owner": pl.Utf8,
                "formula": pl.Utf8,
                "model": pl.Utf8,
            }
        )
    return pl.DataFrame(rows)


def run(
    factor_formulas: Any = None,
    *,
    data: str | Path | pl.DataFrame | pl.LazyFrame | None = None,
    factor_list: list[str] | None = None,
    symbol_col: str = "stock_code",
    date_col: str = "trade_date",
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    save_output: bool = True,
    keep_source: bool = False,
    filter_finite: bool = False,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """ToEric 风格入口：传入公式字典/JSON，计算因子并可选落盘。

    factor_formulas 支持：
      - {code: {formula, factor_owner, model}}   ToEric --factor-formulas
      - {code: "TS_Mean(S_DQ_CLOSE, 5)"}
      - [{factor_code, formula, ...}]            all_good_factors.json
      - JSON 文件路径
    返回 (factor_values, factor_metadata)。
    """
    meta_map = normalize_factor_formulas(factor_formulas)
    if factor_list:
        keep = {str(name).strip() for name in factor_list if str(name).strip()}
        missing = [name for name in keep if name not in meta_map]
        if missing:
            raise KeyError(f"unknown factors: {missing}")
        meta_map = {k: v for k, v in meta_map.items() if k in keep}
    if not meta_map:
        raise ValueError("factor_formulas is empty; pass formulas or --factor-formulas")

    if data is None:
        raise ValueError("data is required (parquet/csv path or DataFrame)")
    if isinstance(data, (str, Path)):
        src = Path(data)
        if not src.exists():
            raise FileNotFoundError(f"data file not found: {src}")
        df = pl.read_csv(src) if src.suffix.lower() == ".csv" else pl.read_parquet(src)
    elif isinstance(data, pl.LazyFrame):
        df = data.collect()
    else:
        df = data

    formulas = {code: item["formula"] for code, item in meta_map.items()}
    values_df = compute_formulas(
        df,
        formulas,
        symbol_col=symbol_col,
        date_col=date_col,
        filter_finite=filter_finite,
        keep_source=keep_source,
    )
    metadata_df = build_factor_metadata(meta_map)
    if save_output:
        out = Path(output_dir)
        save_factors(values_df, out / "factor_values.parquet")
        save_factors(metadata_df, out / "factor_metadata.parquet")
    return values_df, metadata_df
