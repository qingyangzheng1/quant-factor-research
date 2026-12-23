"""时序因子评分器（v4，2026-12-23：自建 100 分评分卡）。

自建评分（不依赖任何外部平台公式）
--------------------------------
    Score_TS = 50×min(|IC|/0.06, 1) + 50×min(|IR|/1.10, 1)
    满分线 0.06 / 1.10 取自全库 2,437 条历史因子的 P90（TS IC P90=0.0614、IR P90=1.0702）
    等级：>=80 A / 60-80 B / 40-60 C / <40 D

口径
----
    IC：每只股票内部「因子值 vs 次日收益」的时序 Spearman 相关，再对股票取均值
    IR：上述 per-stock IC 的均值 ÷ 标准差
    硬门槛：有效股票 >=200 只、单股至少 30 个观测、|IC| >= 0.010

用法
----
    python score_ts.py --expr "..."
"""
import argparse

CARD_IC_W, CARD_IC_FULL = 50.0, 0.06
CARD_IR_W, CARD_IR_FULL = 50.0, 1.10
GRADE_CUTS = ((80.0, "A"), (60.0, "B"), (40.0, "C"), (0.0, "D"))


def _grade(total: float) -> str:
    for cut, name in GRADE_CUTS:
        if total >= cut:
            return name
    return "D"

WARMUP_START = "2020-01-02"
MIN_STOCKS = 200     # 有效股票数下限（与扫描器一致）
MIN_BARS = 30        # 单只股票最少观测数


def compute_metrics(expr: str, fcol: str = "f", warmup: bool = True) -> dict:
    """从表达式算时序 IC / IR，并给出自建 100 分制评分。"""
    import sys
    import numpy as np
    import polars as pl

    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import 数据与引擎 as C  # noqa: E402

    load_start = WARMUP_START if warmup else C.START
    df = C.build_factor_frame(load_start, C.END, C.START, fcol, expr, [1])
    sub = (df.select("stock_code", "trade_date",
                     pl.col(fcol).cast(pl.Float64).alias("f"), "fwd_1")
             .drop_nulls().drop_nans())
    if sub.height == 0:
        return {"error": "因子值全为空", "score": None, "diagnostic_only": True}
    per = (sub.group_by("stock_code")
              .agg(pl.len().alias("n"),
                   pl.corr("f", "fwd_1", method="spearman").alias("ic"))
              .filter((pl.col("n") >= MIN_BARS) & pl.col("ic").is_not_null()
                      & pl.col("ic").is_finite()))
    ic = per["ic"].to_numpy().astype("float64")
    if ic.size < MIN_STOCKS:
        return {"error": "有效股票 %d < %d" % (ic.size, MIN_STOCKS),
                "score": None, "diagnostic_only": True}
    mu, sd = float(ic.mean()), float(ic.std(ddof=1))
    if sd <= 0:
        return {"error": "IC 标准差为 0", "score": None}
    ir = mu / sd
    if abs(mu) < 0.010:
        return {"ic": round(abs(mu), 5), "ic_signed": round(mu, 5),
                "ir": round(abs(ir), 4), "ir_signed": round(ir, 4),
                "t": round(abs(ir) * (ic.size ** 0.5), 2),
                "n_stock": int(ic.size), "avg_bars": round(float(per["n"].mean()), 1),
                "score": None, "grade": None,
                "reason": f"闸门 |IC|={abs(mu):.4f}<0.010"}
    parts = {
        "ic": round(CARD_IC_W * min(abs(mu) / CARD_IC_FULL, 1.0), 2),
        "ir": round(CARD_IR_W * min(abs(ir) / CARD_IR_FULL, 1.0), 2),
    }
    total = round(sum(parts.values()), 2)
    return {
        "ic": round(abs(mu), 5), "ic_signed": round(mu, 5),
        "ir": round(abs(ir), 4), "ir_signed": round(ir, 4),
        "t": round(abs(ir) * (ic.size ** 0.5), 2),
        "n_stock": int(ic.size), "avg_bars": round(float(per["n"].mean()), 1),
        "score": total, "grade": _grade(total), "parts": parts, "reason": "ok",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--expr", required=True)
    args = ap.parse_args()
    m = compute_metrics(args.expr)
    print(f"表达式  {args.expr}")
    if "error" in m:
        print(f"拒绝    {m['error']}")
        return
    print(f"IC {m['ic_signed']:+.5f}  IR {m['ir_signed']:+.3f}  "
          f"t {m['t']:.2f}  股票 {m['n_stock']}  均观测 {m['avg_bars']:.0f}")
    if m.get("score") is None:
        print(f"不计分：{m.get('reason', '')}")
    else:
        print(f"评分 {m['score']:.1f} / 100（{m['grade']} 级）"
              f"  IC {m['parts'].get('ic', 0):.1f} + IR {m['parts'].get('ir', 0):.1f}")


if __name__ == "__main__":
    main()
