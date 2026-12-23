# -*- coding: utf-8 -*-
"""把 GP 批次产出中达标的因子写入因子库，并做跨批次去重。

用法：
    python 入库.py                 # 只扫描，打印会入库什么
    python 入库.py --apply         # 真正写入
    python 入库.py --batch 20261116-1810-GP多样性对照 --apply
"""
import argparse
import hashlib
import json
import re
import subprocess
import time
from pathlib import Path

import sys

import pandas as pd

CODE = Path(__file__).resolve().parent
WORK = CODE.parent
ROOT = WORK.parent
for _p in (CODE, WORK / "因子分析"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import 遗传规划挖掘 as G  # noqa: E402  复用单字段/价格族拦截

FACTOR_LIB = ROOT / "因子库"
TRASH = FACTOR_LIB / "淘汰因子"
RES = WORK / "结果"

PRICE_FIELDS = {"S_DQ_CLOSE_ADJ", "S_DQ_OPEN_ADJ", "S_DQ_HIGH_ADJ", "S_DQ_LOW_ADJ",
                "S_DQ_CLOSE", "S_DQ_OPEN", "S_DQ_HIGH", "S_DQ_LOW", "S_DQ_PRECLOSE_ADJ",
                "S_DQ_VWAP_ADJ", "S_DQ_TWAP_ADJ", "S_DQ_VWAP", "S_DQ_TWAP",
                "S_DQ_AMOUNT", "S_DQ_VOLUME", "S_DQ_TURNOVER_RATE", "S_DQ_RETURN_ADJ"}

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
}
FAMILY_CAP = 6          # 同一批次内，同一字段族最多入库几条
FAMILY_FREE = 3         # 同族前 N 条免检，第 N+1 条起必须过相关性闸门
CORR_CAP = 0.72         # 同族内与既有因子 |r| 超过此值就不收（防"入库即冗余"）
CORR_CACHE = Path.home() / ".cache" / "jf_corr"
LIB_PEERS = 8           # 跨批次比对时，库内每族取分数最高的 N 只做代表
MIN_COVER = 1200        # 日均有效股票数下限。全市场约 3000-4000，
                        # 215 只那种「残骸截面」会被这道门直接挡掉

CS_KEEP = 6.0      # 截面净年化门槛（%）：GP keeper。旧 4.60+51.6x 公式已于 2026-12-11 删除
TS_KEEP = 9.0      # 【已废弃 2026-12-11】TS 旧 IR-only 分已废除、TS 模式停用，此值不再使用

LABEL = {
    "flow": "资金流", "value_quality": "估值质量", "quality": "质量盈利",
    "all": "全字段", "price": "价量", "value": "估值", "no_vol_turn": "无量价量",
}


def norm(e):
    return re.sub(r"\s+", "", e or "")


def load_library():
    """返回 {归一化公式: (子目录, 名字)}，以及已有名字集合。"""
    lib, names = {}, set()
    for sub in ("时序因子", "截面因子"):
        for p in (FACTOR_LIB / sub).glob("*/meta.json"):
            try:
                m = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            f = norm(m.get("formula"))
            if f:
                _e = m.get("eval") or {}
                _sc = _e.get("score")
                if not isinstance(_sc, (int, float)):
                    _sc = m.get("pred_score") or 0.0
                lib[f] = (sub, m.get("name", p.parent.name), float(_sc))
            names.add(m.get("name") or p.parent.name)
    return lib, names


_REF = None


def ts_gate(formula, fields):
    """复用 GP 里的两道拦截：单字段马甲、与收盘价时序相关过高。返回 (通过?, 原因)。"""
    G._ACTIVE_FIELDS.update(fields)
    if G.ts_score_expr(formula) < -900:
        return False, "单字段马甲"
    global _REF
    try:
        if _REF is None:
            _REF = _corr_mat("S_DQ_CLOSE_ADJ")
        m = _corr_mat(formula)
        if m is not None and _REF is not None:
            c = abs(G._pair_corr_ts(m, _REF))
            if c > 0.70:
                return False, f"价格族 r={c:.2f}"
    except BaseException:
        pass
    return True, ""


_ALLF = set().union(*FAMILY.values())


def leaves(f):
    """公式里的字段叶子：标识符减去被调用的算子名。"""
    called = set(re.findall(r"([A-Za-z_][A-Za-z0-9_]*)\s*\(", f))
    idents = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", f))
    return idents - called


def fam_of(formula):
    """按公式实际用到的字段判定所属族。"""
    u = {x for x in _ALLF if x in formula}
    return next((k for k, v in FAMILY.items() if u and u <= v), "混合")


_CORR_MEM = {}


def _corr_mat(formula):
    """采样面板，磁盘缓存：同一公式只算一次，跨进程复用。算不出返回 None。"""
    if formula in _CORR_MEM:
        return _CORR_MEM[formula]
    CORR_CACHE.mkdir(parents=True, exist_ok=True)
    fp = CORR_CACHE / (hashlib.md5(formula.encode("utf-8")).hexdigest()[:16] + ".parquet")
    m = None
    if fp.exists():
        try:
            m = pd.read_parquet(fp)
        except BaseException:
            m = None
    if m is None:
        try:
            m = G._sample_matrix(formula)
        except BaseException:
            m = None
        if m is not None:
            try:
                m.to_parquet(fp)
            except BaseException:
                pass
    _CORR_MEM[formula] = m
    return m


def fam_gate(formula, peers):
    """同族第 FAMILY_FREE 条起：与任一既有因子 |r|>CORR_CAP 即不收。"""
    m = _corr_mat(formula)
    if m is None:
        return True, ""
    for pf in peers:
        pm = _corr_mat(pf)
        if pm is None:
            continue
        try:
            r = abs(G._pair_corr(m, pm))
        except BaseException:
            continue
        if r > CORR_CAP:
            return False, "撞同族 r=%.2f <- %s" % (r, pf[:30])
    return True, ""


def coverage_ok(formula):
    """日均有效股票数闸门。采样面板取 60 天，用每日非空数的中位数判定。"""
    m = _corr_mat(formula)
    if m is None:
        return False, "采样面板为空"
    per_day = m.notna().sum(axis=1)
    med = float(per_day.median())
    if med < MIN_COVER:
        return False, "日均仅 %.0f 只（<%d）" % (med, MIN_COVER)
    return True, ""


def raw_gate(formula, mode):
    """实质马甲：与公式里用到的某个裸字段几乎完全一致就拒收。

    cs 用截面相关（同一天跨股票排序是否一致），ts 用时序相关（同一只股票
    跨时间走势是否一致）。阈值 0.95 是「几乎没有增量信息」的经验线。
    """
    m = _corr_mat(formula)
    if m is None:
        return True, ""
    fn = G._pair_corr if mode == "cs" else G._pair_corr_ts
    for f in leaves(formula):
        if f in PRICE_FIELDS:
            continue
        m2 = _corr_mat(f)
        if m2 is None:
            continue
        try:
            r = abs(fn(m, m2))
        except BaseException:
            continue
        if r > 0.95:
            return False, f"实质=裸字段 {f} r={r:.3f}"
    return True, ""


def _split_args(s):
    parts, depth, start = [], 0, 0
    for i, ch in enumerate(s):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif ch == "," and depth == 0:
            parts.append(s[start:i])
            start = i + 1
    parts.append(s[start:])
    return [x.strip() for x in parts]


def _calls(expr):
    """粗略提取所有 func(args) 调用，并递归进参数。"""
    out = []
    for m in re.finditer(r"([A-Za-z_][A-Za-z0-9_]*)\s*\(", expr):
        name = m.group(1)
        i = m.end() - 1
        depth = 0
        for j in range(i, len(expr)):
            if expr[j] == "(":
                depth += 1
            elif expr[j] == ")":
                depth -= 1
                if depth == 0:
                    out.append((name, expr[i + 1:j]))
                    break
    res = []
    for name, args in out:
        res.append((name, args))
        res.extend(_calls(args))
    return res


def tautology_gate(formula):
    """拒收 SafeDiv(x,x)、Sub(x,x)、Mul(x,0) 这类恒等式/马甲。"""
    norm = lambda s: re.sub(r"\s+", "", s or "")
    for name, args in _calls(formula):
        parts = _split_args(args)
        if name in ("SafeDiv", "Div", "Sub") and len(parts) == 2:
            if norm(parts[0]) == norm(parts[1]):
                return False, "恒等 %s(x,x)" % name
        if name in ("Mul", "Add") and any(norm(p) in ("0", "0.0", "-0") for p in parts):
            return False, "恒等 %s(...,0)" % name
        if name == "Log" and len(parts) == 1 and norm(parts[0]) in ("1", "1.0"):
            return False, "恒等 Log(1)"
        if name == "Neg" and len(parts) == 1 and norm(parts[0]) in ("0", "0.0"):
            return False, "恒等 Neg(0)"
    return True, ""


def numeric_gate(formula):
    """拒收数值几乎无区分度的退化因子。"""
    m = _corr_mat(formula)
    if m is None:
        return True, ""
    vals = m.to_numpy().ravel()
    vals = vals[pd.notna(vals)]
    if len(vals) < 100:
        return False, "有效值太少 %d" % len(vals)
    uniq = len(pd.unique(vals)) / float(len(vals))
    if uniq < 0.005:
        return False, "退化 uniq=%.4f" % uniq
    return True, ""


def parse_batch(p):
    """从结果 json 里取出 (mode, fields, [(分数, 表达式)])。"""
    d = json.loads(p.read_text(encoding="utf-8"))
    mode = d.get("mode") or ("ts" if "—ts—" in p.name else "cs")
    fields = list(d.get("fields") or [])
    rows = []
    for r in d.get("results") or []:
        f = (r.get("platform") or "").strip()
        s = r.get("score")
        if f and isinstance(s, (int, float)):
            rows.append((float(s), f))
    return mode, fields, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", default="", help="只处理某个批次目录，空=全部")
    ap.add_argument("--from", dest="since", default="20261116-1200",
                    help="只处理该时刻之后的批次（批次名形如 20261116-1810-主题）")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--no-report", action="store_true", help="入库后不生成 report.md 体检报告")
    a = ap.parse_args()

    lib, names = load_library()
    print(f"库内已有 {len(lib)} 条唯一公式，{len(names)} 个名字")

    pat = f"{a.batch}/数据/*.json" if a.batch else "*/数据/*.json"
    files = sorted(RES.glob(pat))
    files = [f for f in files
             if f.parent.parent.name >= a.since and "对照" not in f.parent.parent.name]
    if not files:
        print("没找到符合条件的结果文件")
        return
    print("处理批次: " + ", ".join(sorted({f.parent.parent.name for f in files})))

    plan, seen, fam_used = [], set(), {}
    # 库内每族的代表因子（按分数取前 LIB_PEERS 只），用于跨批次撞车检查
    lib_fams, _rank = {}, {}
    for _fn, _v in lib.items():
        _rank.setdefault(fam_of(_fn), []).append((_v[2] if len(_v) > 2 else 0.0, _fn))
    for _fm, _v in _rank.items():
        _v.sort(key=lambda t: -t[0])
        lib_fams[_fm] = [f for _, f in _v[:LIB_PEERS]]
    for p in files:
        try:
            mode, fields, rows = parse_batch(p)
        except Exception as e:
            print(f"跳过 {p.parent.parent.name}: {e}")
            continue
        thr = CS_KEEP if mode == "cs" else TS_KEEP
        batch = p.parent.parent.name
        label = LABEL.get(fields[0] if fields else "", "GP")
        idx = 0
        for score, formula in sorted(rows, key=lambda x: -abs(x[0])):
            if abs(score) < thr:
                continue
            if len(formula) > 200:      # 连乘/深嵌套怪物，实测全部过拟合，不入库
                continue
            used = {f for f in (fields or []) if f in formula}
            if used and used <= PRICE_FIELDS:
                print(f"    拦截 [价格族] {formula[:56]}")
                continue
            _fam = fam_of(formula)
            k = norm(formula)
            if k in lib or k in seen:
                continue
            if (batch, _fam) not in fam_used:
                # 配额按「本批次累计」算：此前已入库的同批同族因子必须先计入，
                # 否则每跑一次入库就凭空多出 FAMILY_CAP 个名额
                _st = batch[:13] if len(batch) >= 13 else batch
                fam_used[(batch, _fam)] = [
                    fn for fn, v in lib.items()
                    if _st in (v[1] or "") and fam_of(fn) == _fam]
            _lst = fam_used[(batch, _fam)]
            if len(_lst) >= FAMILY_CAP:
                print(f"    限流 [{_fam}] {formula[:52]}（本批该族已满 {FAMILY_CAP} 条）")
                continue
            ok, why = tautology_gate(formula)
            if not ok:
                print(f"    拦截 [恒等] {formula[:52]} ← {why}")
                continue
            ok, why = numeric_gate(formula)
            if not ok:
                print(f"    拦截 [退化] {formula[:52]} ← {why}")
                continue
            ok, why = coverage_ok(formula)
            if not ok:
                print(f"    拦截 [覆盖] {formula[:52]} ← {why}")
                continue
            ok, why = raw_gate(formula, mode)
            if not ok:
                print(f"    拦截 [{mode}] {formula[:52]} ← {why}")
                continue
            if mode == "ts":
                ok, why = ts_gate(formula, fields)
                if not ok:
                    print(f"    拦截 [ts] {formula[:52]} ← {why}")
                    continue
            # 族内已过 FREE 条：改用相关性判重，不再一刀切拒收
            if len(_lst) >= FAMILY_FREE:
                ok, why = fam_gate(formula, _lst + lib_fams.get(_fam, [])[:8])
                if not ok:
                    print(f"    拦截 [{_fam}] {formula[:52]} ← {why}")
                    continue
            _lst.append(formula)
            seen.add(k)
            stamp = batch[:13] if len(batch) >= 13 else batch
            pre = f"{'截面' if mode == 'cs' else '时序'}—GP{label}—{stamp}"
            idx += 1
            while f"{pre}-{idx:02d}" in names:   # 编号被前几轮占掉就顺延
                idx += 1
            name = f"{pre}-{idx:02d}"
            names.add(name)
            plan.append((mode, name, formula, score, batch))

    print(f"\n待入库 {len(plan)} 条：")
    for mode, name, formula, score, batch in plan[:20]:
        print(f"  [{mode}] {score:7.2f}  {name}  {formula[:66]}")
    if len(plan) > 20:
        print(f"  ... 另有 {len(plan) - 20} 条")

    if not a.apply:
        print("\n（未加 --apply，未写入任何文件）")
        return

    now = time.strftime("%Y-%m-%d %H:%M")
    for mode, name, formula, score, batch in plan:
        sub = "截面因子" if mode == "cs" else "时序因子"
        d = FACTOR_LIB / sub / name
        d.mkdir(parents=True, exist_ok=True)
        meta = {
            "name": name, "type": mode, "source": "gp", "seed": None,
            "pred_score": round(score, 2), "formula": formula,
            "formula_text": f"GP 自动生成，长度 {len(formula)}，来源批次 {batch}。",
            "theory_source": "", "model": "",
            "explain": f"由符号回归自动产出，{mode.upper()} 口径实测 {score:.2f}。"
                       f"经济逻辑尚未人工复核，提交前必须补「为什么该有溢价 / 什么环境下失效」。",
            "holding": 1, "groups": 5, "warmup_days": 400,
            "updated": now, "factor_owner": "量化队",
            "eval": {"score": round(score, 4)},
        }
        # score 与 IR/IC 是两个量纲，必须分字段存；早年把 score 塞进 eval.ir，
        # 导致清理/筛库拿 12.25 去和 0.45 比，TS 因子永远不会被淘汰。
        try:
            import 截面评分 as _CS
            import 时序评分 as _TS
            if mode == "ts":
                _r = _TS.compute_metrics(formula)
                meta["eval"].update({"ir": _r.get("ir"), "ic": _r.get("ic"),
                                     "n_stock": _r.get("n_stock")})
                # 双口径标记：时序因子同时算一遍截面分，供明日选择时优先挑「两边都强」的
                try:
                    _mm = _CS.compute_metrics(formula)
                    _q2 = _CS.predict_score(_mm)
                    meta["eval"]["cs_score_side"] = _q2.get("score")
                    meta["eval"]["cs_grade_side"] = _q2.get("card_grade")
                    meta["eval"]["dual"] = bool(
                        isinstance(_q2.get("score"), (int, float)) and _q2["score"] >= 60.0)
                except BaseException:
                    pass
            else:
                _m = _CS.compute_metrics(formula)
                _q = _CS.predict_score(_m)
                meta["eval"].update({"ir": _m.get("icir"), "ic": _m.get("ic"),
                                     "cs_net": _q.get("net"), "cs_gross": _m.get("gross_ann"),
                                     "cs_turn": _m.get("turn_month")})
        except BaseException:
            pass
        (d / "meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        if not a.no_report:
            script = WORK / "因子分析" / ("截面因子体检.py" if mode == "cs" else "时序因子体检.py")
            r = subprocess.run([sys.executable, str(script), "--name", name],
                               cwd=str(script.parent), text=True,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            if r.returncode != 0:
                print(f"  [报告失败] {name} rc={r.returncode}: {(r.stdout or '')[-300:]}")
            else:
                print(f"  [报告] {name} 已生成 report.md")
    print(f"\n已写入 {len(plan)} 个因子到因子库")


if __name__ == "__main__":
    main()
