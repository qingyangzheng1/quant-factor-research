# -*- coding: utf-8 -*-
"""因子库清理 v2（2026-12-12 重写，按最新评分）。

修复的 bug
----------
1. **阈值口径错**：旧版 CS_KEEP=6.0 / TS_KEEP=7.8 是「净年化 %」，
   与 12-11 切换后的 v3 预测分（eval.score）量纲不同，导致 TS 被清 69%。
   现改为**分位数动态阈值**，每类保留前 KEEP_PCT。
2. **最高分误清**：旧版族内相关淘汰会把最高分也清掉（23.57 被清）。
   现加 P90 保护：全局前 10% 永不因族内相关被清。
3. **分数口径混用**：今晚新因子 eval.score 是净年化、存量是 v3 分。
   已由 _统一分数.py 全库统一为 v3 分，本脚本只读 eval.score。

判据
----
1. 分位阈值：低于本类 (1-KEEP_PCT) 分位的移入淘汰因子；
2. 重复公式：保留高分；
3. 族内相关（--fam 才启用，默认关闭，因为每只因子要重建面板，很慢）：
   同族按分数降序，前 3 名与 P90 以上免检，其余 |r| > 0.72 淘汰；
4. 无分条目不移动。

用法
----
    python 清理_v2.py                      # 干跑
    python 清理_v2.py --apply
    python 清理_v2.py --pct 0.60 --apply   # 每类保留 60%
    python 清理_v2.py --fam                # 额外做族内相关淘汰（慢）
"""
import argparse
import json
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path

CODE = Path(__file__).resolve().parent
WORK = CODE.parent
ROOT = WORK.parent
FACTOR_LIB = ROOT / "因子库"
TRASH = FACTOR_LIB / "淘汰因子"
for _p in (CODE, WORK / "因子分析"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

KEEP_PCT = 0.65
# 按自建 100 分评分卡：低于 40 分（D 级）移入淘汰因子。
FIXED_THR = {"cs": 40.0, "ts": 40.0}
FAMILY_FREE = 3
P90_PROTECT = 0.90
FAM_CORR = 0.72

FAMILY = {
    "杠杆": {"DebtToAssetValue1", "CurrentRatio", "QuickRatio",
             "TotalLiability", "LongtermLoan", "ShortTermLoan"},
    "尾部": {"r_kurt_30min", "r_skew_30min", "tail_mom_d5_30min",
             "tail_reversal_30min", "wick_asym_30min", "max_dd_30min",
             "range_cv_30min", "max_run_up_30min"},
    "波动": {"rv_z20_30min", "variance_ratio4_20d_30min", "vol_of_rv_20_30min",
             "rv_persistence_20_60min", "parkinson_rv_60min",
             "parkinson_rv_ratio_60min", "rvud_60min",
             "rv_ratio_30min_60min", "rv_time_dispersion_30min",
             "vol_kurt_30min"},
    "流动性": {"amihud_5d_30min", "roll_spread_20d_30min", "zero_volume_share_30min",
               "relvol_seasonal20_30min", "vol_open_share_30min",
               "vwap_cross_rate_5d_30min", "high_low_time_diff_30min",
               "clv_vw_30min", "rv_close_share_30min"},
    "估值": {"PB", "PS", "PE", "PSTTM", "PCF", "PCFTTM", "PEG", "DividendRatioTTM"},
    "资金流": {"bigin_num", "midin_num", "smallin_num", "superin_num",
               "bigin_amt", "midin_amt", "smallin_amt", "superin_amt"},
    "质量": {"ROE", "ROA", "GrossIncomeRatio", "CurrentRatio", "QuickRatio", "WROE", "ROECut"},
    "规模": {"TotalASMV", "NegotiableMV", "TotalShares", "FloatShare"},
    "价格": {"S_DQ_CLOSE_ADJ", "S_DQ_OPEN_ADJ", "S_DQ_HIGH_ADJ", "S_DQ_LOW_ADJ",
             "S_DQ_AMOUNT", "S_DQ_VOLUME", "S_DQ_TURNOVER_RATE", "S_DQ_RETURN_ADJ"},
}
_OPS = {"ADD", "SUB", "MUL", "SAFEDIV", "NEG", "ABS", "LOG", "SIGN", "MAX", "MIN",
        "TS_MEAN", "TS_STD", "TS_MAX", "TS_MIN", "TS_SUM", "TS_PRODUCT", "TS_RANK",
        "TS_SKEW", "TS_EMA", "TS_DELTA", "TS_DELAY", "TS_ARGMAX", "TS_ARGMIN", "TS_CORR",
        "EMA", "DELAY", "DELTA", "DECAYLINEAR", "CUMSUM", "PRODUCT", "IF", "LT"}


def norm(e):
    return re.sub(r"\s+", "", e or "")


def family_of(formula):
    toks = {t for t in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", formula or "")
            if t.upper() not in _OPS}
    if not toks:
        return "未知"
    for k, v in FAMILY.items():
        if toks <= v:
            return k
    return "混合"


def score_of(m):
    ev = m.get("eval") or {}
    v = ev.get("score")
    if not isinstance(v, (int, float)):
        v = m.get("pred_score")
    return float(v) if isinstance(v, (int, float)) else None


def quantile(sorted_vals, q):
    if not sorted_vals:
        return None
    k = (len(sorted_vals) - 1) * q
    lo = int(k)
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (k - lo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--pct", type=float, default=KEEP_PCT)
    ap.add_argument("--pct-explicit", action="store_true", help="用 --pct 分位数，而不是固定阈值")
    ap.add_argument("--fam", action="store_true", help="额外做族内相关淘汰（很慢）")
    a = ap.parse_args()

    info = {}
    for sub, kind in (("截面因子", "cs"), ("时序因子", "ts")):
        entries = []
        for p in sorted((FACTOR_LIB / sub).glob("*/meta.json")):
            try:
                m = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            entries.append({"dir": p.parent, "m": m, "s": score_of(m), "sub": sub})
        info[kind] = entries

    moves, no_metric = [], []
    for kind, entries in info.items():
        if not entries:
            print("\n[%s] n=0，跳过" % kind.upper())
            continue
        scored = sorted(e["s"] for e in entries if e["s"] is not None)
        if not scored:
            print("\n[%s] n=%d 无有效分，跳过" % (kind.upper(), len(entries)))
            continue
        thr = None if a.pct_explicit else FIXED_THR.get(kind)
        if thr is None:
            thr = quantile(scored, 1 - a.pct)
        p90 = quantile(scored, P90_PROTECT)
        print(f"\n[{kind.upper()}] n={len(entries)} 有分={len(scored)} "
              f"保留线={thr:.2f}（前 {a.pct*100:.0f}%） P90={p90:.2f}")

        for e in entries:
            if e["s"] is None:
                no_metric.append((e["sub"], e["dir"].name))
            elif e["s"] < thr:
                moves.append((e["sub"], e["dir"], f"低分 {e['s']:.2f} < {thr:.2f}"))

        # 重复公式
        groups = defaultdict(list)
        for e in entries:
            k = norm(e["m"].get("formula"))
            if k:
                groups[k].append(e)
        moved = {mv[1] for mv in moves}
        for k, lst in groups.items():
            if len(lst) < 2:
                continue
            lst.sort(key=lambda x: -(x["s"] if x["s"] is not None else -999))
            for e in lst[1:]:
                if e["dir"] not in moved:
                    moves.append((e["sub"], e["dir"], "重复公式"))
                    moved.add(e["dir"])

    # 族内相关（可选）
    if a.fam:
        import 遗传规划挖掘 as G
        for kind, entries in info.items():
            scored = sorted(e["s"] for e in entries if e["s"] is not None)
            p90 = quantile(scored, P90_PROTECT)
            by_fam = defaultdict(list)
            for e in entries:
                m = e["m"]
                if m.get("source") != "gp" or m.get("theory_source") or m.get("model"):
                    continue
                by_fam[(e["sub"], family_of(m.get("formula")))].append(e)
            moved = {mv[1] for mv in moves}
            for (sub, fam), lst in by_fam.items():
                lst.sort(key=lambda x: -(x["s"] if x["s"] is not None else -999))
                kept = []
                for e in lst:
                    if e["dir"] in moved:
                        continue
                    s = e["s"] if e["s"] is not None else -999
                    if len(kept) < FAMILY_FREE or (p90 is not None and s >= p90):
                        try:
                            e["_mat"] = G._sample_matrix(e["m"].get("formula") or "")
                        except BaseException:
                            e["_mat"] = None
                        kept.append(e)
                        continue
                    try:
                        m = G._sample_matrix(e["m"].get("formula") or "")
                    except BaseException:
                        m = None
                    hit = None
                    if m is not None:
                        for k in kept:
                            if k.get("_mat") is None:
                                continue
                            try:
                                r = abs(G._pair_corr(m, k["_mat"]) if sub == "截面因子"
                                        else G._pair_corr_ts(m, k["_mat"]))
                            except BaseException:
                                continue
                            if r > FAM_CORR:
                                hit = (k["dir"].name, r)
                                break
                    if hit:
                        moves.append((sub, e["dir"], f"族内高相关·{fam}（与 {hit[0][:18]} r={hit[1]:.2f}）"))
                        moved.add(e["dir"])
                    else:
                        e["_mat"] = m
                        kept.append(e)

    by_reason = defaultdict(int)
    for _, _, why in moves:
        by_reason[why.split()[0].split("·")[0].split("（")[0]] += 1
    print(f"\n待移入淘汰因子 {len(moves)} 个，无分不移动 {len(no_metric)} 个")
    for k, v in sorted(by_reason.items(), key=lambda x: -x[1]):
        print(f"  {k}: {v}")
    print("前 20 个：")
    for sub, d, why in moves[:20]:
        print(f"  [{sub}] {d.name[:44]}  ← {why}")

    if not a.apply:
        print("\n（未加 --apply，未移动任何文件）")
        return

    done = 0
    for sub, d, why in moves:
        tsub = "截面" if sub == "截面因子" else "时序"
        tag = why.split()[0].split("·")[0].split("（")[0] or "其他"
        dst = TRASH / tsub / (d.name + "_" + tag)
        n = 1
        while dst.exists():
            n += 1
            dst = TRASH / tsub / (d.name + f"_{tag}{n}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(d), str(dst))
        done += 1
    print(f"\n已移动 {done} 个到 {TRASH}")


if __name__ == "__main__":
    main()
