"""骨架扫描：人给经济逻辑，只枚举窗口与外壳。

两个候选集
  base      —— 8 大类骨架：估值 / 质量 / 现金流 / 横截面排名组合 / 估值历史分位
  variants  —— 针对当前最优「PSTTM 历史分位」做降换手变体

与 GP 的区别：每个候选都来自有逻辑的骨架，评分用平台口径，无子样本偏差。

用法
    python seed_sweep.py                    # 默认 base
    python seed_sweep.py --set variants     # 降换手变体
    python seed_sweep.py --dry              # 只列候选
"""
import argparse
import json
import sys
import time
from pathlib import Path

CODE = Path(__file__).resolve().parent
for _p in (CODE, CODE.parent / "因子分析"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from 截面评分 import compute_metrics, predict_score  # noqa: E402

SET_LABEL = {"base": "基础骨架", "variants": "降换手变体"}


def build_base() -> list:
    """8 大类经济逻辑骨架。"""
    c = []

    def add(e, f):
        c.append((e, f))

    # 1. 估值单字段（经验方向已取正）
    for f in ["PB", "PE", "PS", "PCF", "PSTTM", "PCFTTM", "PEG"]:
        add(f"Neg({f})", "低估值")
    add("DividendRatioTTM", "高股息")

    # 2. 质量单字段
    for f in ["ROE", "ROA", "WROE", "ROECut", "GrossIncomeRatio",
              "CurrentRatio", "QuickRatio"]:
        add(f, "质量")

    # 3. 估值 + 时间平滑（降换手）
    for w in (5, 20, 60):
        add(f"TS_Mean(Neg(PB), {w})", "低估值平滑")
        add(f"TS_Mean(Neg(PSTTM), {w})", "低估值平滑")
    for w in (10, 20, 60):
        add(f"DecayLinear(Neg(PB), {w})", "低估值衰减")
        add(f"DecayLinear(DividendRatioTTM, {w})", "高股息衰减")

    # 4. 估值 + 风险调整
    for w in (20, 60):
        add(f"SafeDiv(Neg(PB), TS_Std(S_DQ_CLOSE_ADJ, {w}))", "估值÷波动")
        add(f"SafeDiv(Neg(PSTTM), TS_Std(S_DQ_CLOSE_ADJ, {w}))", "估值÷波动")

    # 5. 现金流与利润的相互验证
    add("SafeDiv(NetOperateCashFlow_ttm, TotalAssets)", "现金流/资产")
    add("SafeDiv(NetProfit_ttm, TotalAssets)", "净利/资产")
    add("SafeDiv(NetOperateCashFlow_ttm, OperatingRevenue_ttm)", "现金流/营收")
    add("SafeDiv(NetOperateCashFlow_ttm, NetProfit_ttm)", "现金流对利润验证")
    add("SafeDiv(NetProfitCut_ttm, NetProfit_ttm)", "扣非占比")

    # 6. 横截面排名组合（量纲已统一）
    add("Add(CS_Rank(Neg(PB)), CS_Rank(ROE))", "估值+质量")
    add("Mul(CS_Rank(Neg(PB)), CS_Rank(ROE))", "估值×质量")
    add("Add(CS_Rank(Neg(PB)), CS_Rank(DividendRatioTTM))", "低估值+高股息")
    add("Add(CS_Rank(Neg(PSTTM)), CS_Rank(WROE))", "低估值+高ROE")
    for w in (20, 60):
        add(f"Sub(CS_Rank(Neg(PB)), CS_Rank(TS_Std(S_DQ_CLOSE_ADJ, {w})))", "估值-波动")

    # 7. 相对自身历史的估值位置
    for w in (60, 120):
        add(f"Neg(TS_Rank(PB, {w}))", "PB历史低位")
        add(f"Neg(TS_Rank(PSTTM, {w}))", "PSTTM历史低位")
        add(f"TS_Rank(ROE, {w})", "ROE历史改善")
    return c


def build_variants() -> list:
    """对 Neg(TS_Rank(PSTTM,120)) 做降换手变体。

    基线：12.76 分，IC +0.0384，t +9.10，毛利 +27.52%，换手 415%，净 +14.35%
    成本 = 4.15 x 12 x 2 x 0.1322 = 13.17 个点，降换手是最高杠杆。
    """
    c = []

    def add(e, f):
        c.append((e, f))

    # 基线对照
    add("Neg(TS_Rank(PSTTM, 120))", "基线")

    # A. 时序平滑
    for w in (3, 5, 10, 20, 60):
        add(f"TS_Mean(Neg(TS_Rank(PSTTM, 120)), {w})", "平滑")
    # B. 线性衰减（近端权重大，理论上 IC 保留更好）
    for w in (10, 20, 60):
        add(f"DecayLinear(Neg(TS_Rank(PSTTM, 120)), {w})", "衰减")
    # C. 指数平滑
    for w in (10, 20, 60):
        add(f"EMA(Neg(TS_Rank(PSTTM, 120)), {w})", "EMA")

    # D. 拉长分位窗口（半年 / 一年，天然低换手）
    for w in (250, 500):
        add(f"Neg(TS_Rank(PSTTM, {w}))", "长窗口")
        add(f"TS_Mean(Neg(TS_Rank(PSTTM, {w})), 20)", "长窗口+平滑")
        add(f"DecayLinear(Neg(TS_Rank(PSTTM, {w})), 20)", "长窗口+衰减")

    # E. 同机制换字段
    for f in ["PB", "PS", "PCF"]:
        add(f"Neg(TS_Rank({f}, 250))", "同机制换字段")
        add(f"TS_Mean(Neg(TS_Rank({f}, 250)), 20)", "同机制换字段+平滑")

    # F. 与估值水平组合（两者都是排名，量纲一致）
    add("Add(CS_Rank(Neg(TS_Rank(PSTTM, 120))), CS_Rank(Neg(PB)))", "分位+水平")
    add("Add(CS_Rank(Neg(TS_Rank(PSTTM, 250))), CS_Rank(Neg(PB)))", "分位+水平")
    add("Add(CS_Rank(Neg(TS_Rank(PSTTM, 250))), CS_Rank(DividendRatioTTM))", "分位+股息")
    return c


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="base", choices=["base", "variants"])
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    CAND = build_base() if args.set == "base" else build_variants()
    label = SET_LABEL[args.set]

    print(f"候选集 {label}：{len(CAND)} 条")
    if args.dry:
        for e, fam in CAND:
            print(f"  {fam:16s} {e}")
        return

    rows, t0 = [], time.time()
    for i, (e, fam) in enumerate(CAND, 1):
        try:
            m = compute_metrics(e)
            s = predict_score(m)
        except Exception as ex:
            print(f"{i:3d}/{len(CAND)} {fam:14s} ERR {type(ex).__name__}: {str(ex)[:46]}  {e[:46]}")
            continue
        if s["score"] is None:
            print(f"{i:3d}/{len(CAND)} {fam:14s} --  {s['reason']:>6s}  {e[:56]}")
            continue
        rows.append({"expr": e, "family": fam, "score": s["score"], "net": s["net"],
                     "gross": m["gross_ann"], "turn": m["turn_month"], "ic": m["ic"],
                     "icir": m["icir"], "t": m["t_stat"], "sharpe": m["sharpe"],
                     "mdd": m["mdd"], "iqr": m["iqr"], "q": m["q_returns"]})
        print(f"{i:3d}/{len(CAND)} {s['score']:6.2f}  IC {m['ic']:+.4f}  "
              f"毛利 {m['gross_ann']:+7.2f}%  换手 {m['turn_month']:4.0f}%  "
              f"净 {s['net']:+7.2f}%  {e[:50]}", flush=True)

    rows.sort(key=lambda r: -r["score"])
    print(f"\n耗时 {time.time()-t0:.0f} 秒，有效 {len(rows)} 条\n")
    print("=" * 122)
    print(f"{'#':>3s}{'分数':>7s}{'IC':>9s}{'t值':>7s}{'毛利':>9s}{'换手':>7s}{'净':>9s}"
          f"{'夏普':>7s}{'回撤':>8s}  类别 / 表达式")
    print("=" * 122)
    for i, r in enumerate(rows[:25], 1):
        print(f"{i:3d}{r['score']:7.2f}{r['ic']:+9.4f}{r['t']:+7.2f}{r['gross']:+9.2f}"
              f"{r['turn']:7.0f}{r['net']:+9.2f}{r['sharpe']:+7.2f}{r['mdd']:+8.1f}"
              f"  {r['family']:14s}{r['expr'][:42]}")

    fams = sorted({f for _e, f in CAND})
    out = args.out or str(WORK / "结果" / (f"骨架扫描—{label}—{len(CAND)}条骨架"
                                              f"—{time.strftime('%Y%m%d')}.json"))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "method": "skeleton_sweep",
        "set": args.set,
        "note": "人给经济逻辑骨架，只枚举窗口与外壳；评分用平台口径，无子样本偏差",
        "n_skeletons": len(CAND),
        "families": fams,
        "skeletons": [{"expr": e, "family": f} for e, f in CAND],
        "results": rows,
    }
    json.dump(payload, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
