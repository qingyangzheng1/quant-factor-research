"""因子公式计算入口。

示例：
  python main.py --demo --factor-formulas formulas.json
  python main.py --demo --formula "f_close_gap=SafeDiv(Sub(close, Delay(open, 1)), TS_Mean(high, 20))"
  python main.py --factor-formulas formulas.json --data panel.parquet
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import polars as pl

_ROOT = Path(__file__).parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from compute import DEFAULT_OUTPUT_DIR, load_factor_formulas, normalize_factor_formulas, run


def _toy_panel() -> pl.DataFrame:
    rows = []
    for i, code in enumerate(["000001", "000002", "000003"]):
        close = 10.0 + i
        for d in range(1, 25):
            close *= 1.0 + 0.01 * ((d + i) % 5 - 2)
            high = close * 1.01
            open_ = close * 0.995
            rows.append(
                {
                    "stock_code": code,
                    "trade_date": d,
                    "close": close,
                    "high": high,
                    "open": open_,
                }
            )
    return pl.DataFrame(rows)


def _parse_cli_formulas(items: list[str]) -> dict[str, str]:
    formulas: dict[str, str] = {}
    for idx, item in enumerate(items, start=1):
        raw = item.strip()
        if not raw:
            continue
        if "=" in raw and not raw.startswith("="):
            name, expr = raw.split("=", 1)
            name, expr = name.strip(), expr.strip()
            if name and expr:
                formulas[name] = expr
                continue
        formulas[f"factor_{idx}"] = raw
    return formulas


def _merge_formulas(*parts: dict | None) -> dict[str, dict[str, str]]:
    merged: dict[str, dict[str, str]] = {}
    for part in parts:
        if not part:
            continue
        merged.update(normalize_factor_formulas(part))
    return merged


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compute factor values from formulas (ToEric-style).",
    )
    parser.add_argument(
        "--factor-formulas",
        default=None,
        help=(
            "公式 JSON：{factor_code: {formula, factor_owner, model}}；"
            "也支持 {code: formula}。"
        ),
    )
    parser.add_argument(
        "--factors",
        default=None,
        help="只计算这些因子（逗号分隔），须出现在 --factor-formulas 里",
    )
    parser.add_argument(
        "--formula",
        action="append",
        default=[],
        help='额外公式，可重复。例如 "f_close_gap=SafeDiv(Sub(close, Delay(open, 1)), TS_Mean(high, 20))"',
    )
    parser.add_argument("--data", type=Path, help="行情 parquet/csv，需含分组列")
    parser.add_argument("--demo", action="store_true", help="无 --data 时用内置小样本")
    parser.add_argument("--symbol-col", default="stock_code")
    parser.add_argument("--date-col", default="trade_date")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--keep-source", action="store_true")
    parser.add_argument("--no-save", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> tuple[pl.DataFrame, pl.DataFrame]:
    args = _build_parser().parse_args(argv)
    file_formulas = load_factor_formulas(args.factor_formulas) if args.factor_formulas else {}
    cli_formulas = _parse_cli_formulas(args.formula)
    factor_formulas = _merge_formulas(file_formulas, cli_formulas)
    if not factor_formulas:
        raise SystemExit("pass --factor-formulas JSON and/or --formula ...")

    factor_list = None
    if args.factors:
        factor_list = [x.strip() for x in args.factors.split(",") if x.strip()]

    if args.data is not None:
        data: pl.DataFrame | Path = args.data
    elif args.demo:
        data = _toy_panel()
    else:
        raise SystemExit("pass --data panel.parquet or --demo")

    values_df, metadata_df = run(
        factor_formulas,
        data=data,
        factor_list=factor_list,
        symbol_col=args.symbol_col,
        date_col=args.date_col,
        output_dir=args.output_dir,
        save_output=not args.no_save,
        keep_source=args.keep_source,
    )
    print(f"Computed {metadata_df.height} factors, rows={values_df.height}, cols={values_df.width}")
    if not args.no_save:
        out_dir = Path(args.output_dir)
        print(f"factor_values   : {out_dir / 'factor_values.parquet'}")
        print(f"factor_metadata : {out_dir / 'factor_metadata.parquet'}")
    return values_df, metadata_df


if __name__ == "__main__":
    main()
