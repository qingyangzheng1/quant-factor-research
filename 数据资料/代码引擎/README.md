# Formula engine

A small Polars-based expression engine for A-share factor formulas.

- `parser.py` / `validator.py` / `executor.py` / `compute.py` / `main.py`: formula parsing, operator registry, execution and CLI;
- `ops.py` / `operators_demo.py`: minimal public demo operators (`Delay`, `TS_Mean`, `Sub`, `SafeDiv`);
- `panel.parquet` + `formulas.json`: a 72-row toy panel for the demo;
- Additional operators used by the research code live in `挖掘库/因子分析/扩展算子.py` and are registered at runtime.

The original demo operator interface was provided as a public competition demo. `operators_demo.py` keeps that interface for compatibility; the original demo copyright belongs to its author. The extended operators and the research code in this repository are released under MIT (see root `LICENSE`).

Run the demo:

```bash
python main.py --demo --factor-formulas formulas.json --no-save
```
