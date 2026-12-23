"""截面因子本地体检器（v4，2026-12-23：自建 100 分评分卡）。

本文件做三件事：
    1. compute_metrics()：本地可复现的截面体检（毛利、成本、净年化、IC、t、夏普、回撤、换手）
    2. score_card()：自建 100 分制评分卡（不依赖任何外部平台的评分公式）
           Score_CS = 40×min(|IC|/0.05, 1) + 40×min(|IR|/0.35, 1) + 20×min(|t|/12, 1)
           满分线 0.05 / 0.35 / 12 取自全库 2,437 条历史因子的 P90
           等级：>=80 A / 60-80 B / 40-60 C / <40 D
    3. predict_score()：统一输出。默认 score = 100 分卡得分（GP 排序与入库标准）；
       SCORE_CS_MODE=net 可回退到旧的"净年化(%)"口径。
       硬闸门（先于评分）：
       - |IC| >= 0.010
       - |t|  >= 2.0
       每日 >=100 只、有效 >=250 天、非退化（并列率 <=60% 且唯一值 >=3）
       不过闸门的因子 score=None（GP 里视为不可评）

口径说明
--------
    毛利   = 每日五分组多空均值 x 252        （无成本，不需要换手）
    月换手 = 前 20% 持仓的日集合差 x 21
    年成本 = 月换手 x 12 x 2 x 0.205%
    净年化 = 毛利 - 年成本

    COST_PCT 0.205%：内部成本假设（含印花税与滑点），按历史提交成本标定

预热（2026-11-14 修）
--------------------
此前 compute_metrics 用 C.START(2022-01-01) 作为载入起点，没有预热，
任何带窗口的因子评价期开头都会丢样本。现改为从 2020-01-02 载入。
复现旧数用 --no-warmup。

覆盖门槛
--------
每日 >= 100 只、有效 >= 250 天，否则拒绝评分。
（反例：Alpha100 平滑版每日仅 1~20 只，五分组退化成两只股票相减，
算出的 844% 年化完全无意义。）

用法
----
    python score_cs.py --expr "Neg(TS_Std(S_DQ_AMOUNT, 6))"
    python score_cs.py --expr "..." --json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import polars as pl

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import 数据与引擎 as C  # noqa: E402

# 成本口径（2026-11-13 标定，仍沿用）
# COST_PCT：双边单次成本。按历史提交成本标定约 0.049/月换手%，
#   即 0.205%（万 20.5，含印花税与滑点），是原假设 0.1322% 的 1.55 倍。
COST_PCT = 0.2050

# 覆盖门槛：低于此标准的因子不可评。5 分组要求每日每只股票足够多，
# 否则「多空」退化成两只股票相减（Alpha100 平滑版就是如此，算出 844% 年化）。
MIN_STOCKS_PER_DAY = 100
MIN_VALID_DAYS = 250
# 净年化上限：超过即视为数值异常，评分公式在该区间已失效
MAX_NET = 150.0

# 硬闸门（2026-12-11 新增）：低换手 + 零 IC 的因子是风格暴露，不是 alpha。
# 夜间 0616 批次实测：换手仅 4%、年化 10.6%，但 IC -0.001~-0.004，
# 本地旧公式却给了 11~13 分。
MIN_ABS_IC = 0.010
MIN_ABS_T = 2.0

# ===== 自建 100 分评分卡（2026-12-23）=====
# 满分线取全库 2,437 条历史因子的 P90（体检全库_20261218.csv）：
#   CS: |IC| P90=0.0468、|IR| P90=0.3275、|t| P90=10.9561
#   TS: |IC| P90=0.0614、|IR| P90=1.0702
CARD_IC_W, CARD_IC_FULL = 40.0, 0.05
CARD_IR_W, CARD_IR_FULL = 40.0, 0.35
CARD_T_W,  CARD_T_FULL  = 20.0, 12.0
GRADE_CUTS = ((80.0, "A"), (60.0, "B"), (40.0, "C"), (0.0, "D"))

# 默认用 100 分卡排序；SCORE_CS_MODE=net 可回退到旧净年化口径。
SCORE_MODE = os.environ.get("SCORE_CS_MODE", "card").strip().lower()

# 载入起点：数据从 2020-01-02 开始，必须把这段读进来做滚动窗口的预热，
# 否则带窗口的因子在评价期开头 W 个交易日全是 null 被丢掉，
# 500 日窗口的因子实际只评到 2024 年起（样本少一半）。
WARMUP_START = "2020-01-02"


def _grade(total: float) -> str:
    for cut, name in GRADE_CUTS:
        if total >= cut:
            return name
    return "D"


def month_turnover(clean: pl.DataFrame, fcol: str, top_pct: float = 0.2) -> float:
    """前 top_pct 持仓的日变化率，月化。"""
    d = (clean.select("stock_code", "trade_date", fcol)
              .with_columns(pl.col(fcol).rank("ordinal", descending=True)
                            .over("trade_date").alias("_r")))
    d = d.with_columns(pl.len().over("trade_date").alias("_n"))
    d = d.filter(pl.col("_r") <= pl.col("_n") * top_pct)

    held = (d.group_by("trade_date")
              .agg(pl.col("stock_code").alias("s"))
              .sort("trade_date"))
    sets = [set(x) for x in held["s"].to_list()]
    turns = [len(sets[i] - sets[i - 1]) / len(sets[i])
             for i in range(1, len(sets)) if sets[i]]
    return float(np.mean(turns)) * 100 * 21 if turns else float("nan")


def compute_metrics(expr: str, fcol: str = "f", warmup: bool = True) -> dict:
    """warmup=True（默认）从 2020-01-02 载入，保留完整预热；
    warmup=False 复现 2026-11-14 之前的旧行为（无预热，长窗因子样本被截断）。
    """
    load_start = WARMUP_START if warmup else C.START
    df = C.build_factor_frame(load_start, C.END, C.START, fcol, expr, [1])
    clean = df.filter(pl.col(fcol).is_not_null() & pl.col(fcol).is_finite())

    # 覆盖检查：剔除股票数过少的交易日，防止五分组退化成单只股票相减
    per_day = clean.group_by("trade_date").agg(pl.len().alias("_n"))
    good_days = per_day.filter(pl.col("_n") >= MIN_STOCKS_PER_DAY)["trade_date"]
    if len(good_days) < MIN_VALID_DAYS:
        return {"error": (f"覆盖不足：有效 {len(good_days)} 天"
                          f"（要求 ≥{MIN_VALID_DAYS} 天，且每日 ≥{MIN_STOCKS_PER_DAY} 只）")}
    clean = clean.filter(pl.col("trade_date").is_in(good_days))

    g = (clean.select("trade_date", fcol, "fwd_1").drop_nulls().drop_nans()
              .group_by("trade_date")
              .agg(pl.corr(fcol, "fwd_1", method="spearman").alias("ic")))
    ics = g["ic"].drop_nulls().drop_nans().to_numpy()
    ic_mean = float(ics.mean()) if len(ics) else float("nan")
    ic_std = float(ics.std(ddof=1)) if len(ics) > 1 else float("nan")
    icir = ic_mean / ic_std if ic_std and ic_std > 0 else float("nan")
    ic_pos = float((ics > 0).mean() * 100) if len(ics) else float("nan")
    t_stat = ic_mean / ic_std * np.sqrt(len(ics)) if ic_std and ic_std > 0 else float("nan")

    d2 = (clean.select("trade_date", fcol, "fwd_1").drop_nulls().drop_nans()
               .with_columns(pl.col(fcol).rank("ordinal").over("trade_date").alias("_rk")))
    d2 = d2.with_columns(pl.len().over("trade_date").alias("_n"))
    d2 = d2.with_columns(((pl.col("_rk") - 1) * 5 // pl.col("_n") + 1).clip(1, 5).alias("_g"))
    daily = (d2.group_by(["trade_date", "_g"])
               .agg(pl.col("fwd_1").mean().alias("ret"))
               .sort(["trade_date", "_g"]))
    piv = daily.pivot(values="ret", index="trade_date", on="_g")

    gross_ann = sharpe = mdd = float("nan")
    q_returns = {}
    if "5" in piv.columns and "1" in piv.columns:
        ls = (piv["5"] - piv["1"]).drop_nulls().to_numpy()
        gross_ann = float(ls.mean() * C.TRADING_DAYS_PER_YEAR) * 100
        if ls.std(ddof=1) > 0:
            sharpe = float(ls.mean() / ls.std(ddof=1) * np.sqrt(C.TRADING_DAYS_PER_YEAR))
        nav = np.cumprod(1 + ls)
        mdd = float(((nav / np.maximum.accumulate(nav)) - 1).min()) * 100
    for q in range(1, 6):
        if str(q) in piv.columns:
            s = piv[str(q)].drop_nulls().to_numpy()
            q_returns[q] = round(float(s.mean() * C.TRADING_DAYS_PER_YEAR) * 100, 2)

    turn_month = month_turnover(clean, fcol)
    # 双边 turnover 口径 = 日均双边换手率 = 月换手 / 21 个交易日 x 2（买卖两边）
    turn_pf = turn_month / 21 * 2 if turn_month == turn_month else float("nan")

    # 退化判据必须「秩不变」：原来的 (q75-q25)/|q50| 测的是量纲，不是退化。
    # 实证：Neg(Log(NegotiableMV)) 与 CS_Rank(Neg(Log(NegotiableMV))) 毛利/换手完全相同，
    # 前者 IQR 0.06 被判退化，后者 1.05 得 19.98 分——同一个因子两种命运。
    # 改为逐日「并列值占比」的中位数：只有真的几乎无区分度才会高。
    g_tie = (clean.group_by("trade_date")
                  .agg([pl.len().alias("n"),
                        pl.col(fcol).n_unique().alias("nu")])
                  .with_columns(((1.0 - pl.col("nu") / pl.col("n"))).alias("tie")))
    tie_med = float(g_tie["tie"].median() or 0.0)
    vals = clean.select(fcol).to_series().drop_nulls()
    if vals.len() > 100:
        q25 = float(vals.quantile(0.25) or 0.0)
        q50 = float(vals.quantile(0.5) or 0.0)
        q75 = float(vals.quantile(0.75) or 0.0)
        iqr = (q75 - q25) / abs(q50) if q50 else 0.0
    else:
        iqr = 0.0
    # 保留 iqr 供报告查看，但退化判定改看并列率（秩不变）
    degenerate = tie_med > 0.60 or vals.n_unique() < 3

    return {
        "ic": round(ic_mean, 4), "ic_std": round(ic_std, 4), "icir": round(icir, 4),
        "ic_pos_pct": round(ic_pos, 1), "t_stat": round(t_stat, 2),
        "gross_ann": round(gross_ann, 2), "sharpe": round(sharpe, 2),
        "mdd": round(mdd, 1), "turn_month": round(turn_month, 1),
        "turn_pf": round(turn_pf, 1),
        "iqr": round(iqr, 2), "tie_ratio": round(tie_med, 3),
        "degenerate": degenerate,
        "q_returns": q_returns, "n_days": len(ics),
    }


def score_card(m: dict) -> dict:
    """自建 100 分评分卡（CS）。硬门槛不通过时 score=None。

    Score_CS = 40×min(|IC|/0.05, 1) + 40×min(|IR|/0.35, 1) + 20×min(|t|/12, 1)
    """
    if "error" in m:
        return {"score": None, "grade": None, "parts": {}, "reason": m["error"], "gate": []}
    if m.get("degenerate"):
        return {"score": None, "grade": None, "parts": {}, "reason": "分布退化", "gate": []}
    gate = []
    if abs(m["ic"]) < MIN_ABS_IC:
        gate.append(f"|IC|={abs(m['ic']):.4f}<{MIN_ABS_IC}")
    if abs(m["t_stat"]) < MIN_ABS_T:
        gate.append(f"|t|={abs(m['t_stat']):.2f}<{MIN_ABS_T}")
    if gate:
        return {"score": None, "grade": None, "parts": {},
                "reason": "闸门 " + "; ".join(gate), "gate": gate}
    ic = abs(float(m["ic"]))
    ir = abs(float(m["icir"])) if m.get("icir") == m.get("icir") else 0.0
    t = abs(float(m["t_stat"]))
    parts = {
        "ic": round(CARD_IC_W * min(ic / CARD_IC_FULL, 1.0), 2),
        "ir": round(CARD_IR_W * min(ir / CARD_IR_FULL, 1.0), 2),
        "t":  round(CARD_T_W * min(t / CARD_T_FULL, 1.0), 2),
    }
    total = round(sum(parts.values()), 2)
    return {"score": total, "grade": _grade(total), "parts": parts, "reason": "ok", "gate": []}


def predict_score(m: dict) -> dict:
    """统一评分出口。

    默认 `score` = 100 分评分卡得分（GP 与入库排序标准）；
    `net` 始终保留净年化（%）供组合层参考；`net_score` 是旧的净年化排序分。
    """
    if "error" in m:
        return {"net": None, "score": None, "net_score": None, "cost": None,
                "card_score": None, "card_grade": None, "card_parts": {},
                "reason": m["error"], "gate": []}
    gross, turn = m.get("gross_ann"), m.get("turn_month")
    if gross is None or turn is None or not (gross == gross) or not (turn == turn):
        card = score_card(m)
        return {"net": None, "score": card.get("score"), "net_score": None, "cost": None,
                "card_score": card.get("score"), "card_grade": card.get("grade"),
                "card_parts": card.get("parts", {}), "reason": "指标缺失", "gate": card.get("gate", [])}
    cost = turn / 100 * 12 * 2 * COST_PCT
    net = gross - cost
    card = score_card(m)
    card_score = card.get("score")
    if net > MAX_NET:
        return {"net": round(net, 2), "score": None, "net_score": None, "cost": round(cost, 2),
                "card_score": None, "card_grade": None, "card_parts": {},
                "reason": f"净年化 {net:.0f}% 超出可评范围", "gate": card.get("gate", [])}
    score = card_score if SCORE_MODE == "card" else round(net, 2)
    return {"net": round(net, 2), "score": score, "net_score": round(net, 2),
            "cost": round(cost, 2), "card_score": card_score,
            "card_grade": card.get("grade"), "card_parts": card.get("parts", {}),
            "reason": card.get("reason", "ok"), "gate": card.get("gate", [])}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--expr", required=True)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--no-warmup", action="store_true",
                    help="复现旧行为：不载入 2020 起的预热数据")
    args = ap.parse_args()

    m = compute_metrics(args.expr, warmup=not args.no_warmup)
    s = predict_score(m)
    out = {**m, **s, "expr": args.expr}

    if args.json:
        print(json.dumps(out, ensure_ascii=False, indent=1))
        return

    print(f"表达式  {args.expr}")
    if "error" in m:
        print(f"拒绝    {m['error']}")
        return
    print(f"毛利    {m['gross_ann']:+.2f}%      月换手 {m['turn_month']:.0f}%"
          f"（双边口径 {m['turn_pf']:.0f}%）")
    print(f"成本    {(s['cost'] or 0):.2f}%        = 月换手 x 12 x 2 x {COST_PCT}%")
    if s["score"] is None:
        print(f"结论    {s['reason']}，不计分")
    else:
        print(f"评分    {s['score']:.1f} / 100（{s['card_grade']} 级）"
              f"  IC {s['card_parts'].get('ic', 0):.1f} + IR {s['card_parts'].get('ir', 0):.1f}"
              f" + t {s['card_parts'].get('t', 0):.1f}")
        print(f"净年化  {s['net']:+.2f}%      <- 仅供组合层参考")
    print(f"\n[诊断，不进分] IC {m['ic']:+.4f}  ICIR {m['icir']:+.3f}  t {m['t_stat']:+.2f}  "
          f"夏普 {m['sharpe']:+.2f}  回撤 {m['mdd']:.1f}%  IQR {m['iqr']:.2f}"
          f"{'  (退化)' if m['degenerate'] else ''}")
    print(f"分组    第1组 {m['q_returns'].get(1, 0):+.1f}%  …  第5组 {m['q_returns'].get(5, 0):+.1f}%")


if __name__ == "__main__":
    main()


