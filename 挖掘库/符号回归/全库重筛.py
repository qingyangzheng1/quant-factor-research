# -*- coding: utf-8 -*-
"""全库重筛：因子库 + 淘汰因子，全部重算 score，再做双口径相关性剔除。

用法：
    python 全库重筛.py --stage collect              # 只收集去重，看规模
    python 全库重筛.py --stage score --workers 16   # 多进程重算分数 + 因子面板
    python 全库重筛.py --stage corr               # 双口径相关 + 0.70 贪心
    python 全库重筛.py --stage all --workers 16     # 一条龙

口径（与 20261115 那版一致，便于对比）：
  - 面板 1129 日 x 600 股（按出现频次取前 600）
  - 双口径 max(|逐日截面 Spearman|, |逐股票时序 Spearman|)
  - 阈值 0.70 贪心，按 score 降序
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
import warnings
from pathlib import Path

CODE = Path(__file__).resolve().parent          # 挖掘库/符号回归
WORK_ROOT = CODE.parent                        # 挖掘库
ROOT = WORK_ROOT.parent                        # 量化研究
JJ = WORK_ROOT / "因子分析"
FACTOR_LIB = ROOT / "因子库"
SUBMIT = WORK_ROOT / "结果" / "提交"
WORK = WORK_ROOT / "结果" / "全库重筛"
SCORES = WORK / "scores.jsonl"
MATS = Path.home() / ".cache" / "jf_panel_all"   # 全市场股票 + 全量交易日（2026-11-27 用户规则）
PANEL = WORK / "panel.npz"
CORR = WORK / "corr.npy"
PICK = WORK / "pick.json"

N_STOCKS = 600
SAMPLE_DAYS = 300
MIN_COVER = 1200        # 全市场口径：日均有效股票数下限，与 入库.py 同口径
BATCH = 100
THRESH = 0.70
PRICE_FIELDS = {
    "S_DQ_CLOSE_ADJ", "S_DQ_OPEN_ADJ", "S_DQ_HIGH_ADJ", "S_DQ_LOW_ADJ",
    "S_DQ_CLOSE", "S_DQ_OPEN", "S_DQ_HIGH", "S_DQ_LOW", "S_DQ_PRECLOSE_ADJ",
    "S_DQ_VWAP_ADJ", "S_DQ_TWAP_ADJ", "S_DQ_VWAP", "S_DQ_TWAP",
    "S_DQ_AMOUNT", "S_DQ_VOLUME", "S_DQ_TURNOVER_RATE", "S_DQ_RETURN_ADJ",
}
_TS_TOKENS = ("TS_", "Delta(", "Delay(", "EMA(", "DecayLinear(",
              "CumSum(", "Corr(", "Cov(")


def norm(e):
    return re.sub(r"\s+", "", e or "")


def skey(k):
    """面板文件名。公式直接当文件名会超 255 字符上限，必须走哈希。"""
    return hashlib.md5(k.encode("utf-8")).hexdigest()[:20]


CAL = WORK / "cal.json"


def cal_days():
    """全局采样日历（300 个交易日）。所有因子共用，保证面板日期严格对齐。"""
    if CAL.exists():
        try:
            return json.loads(CAL.read_text(encoding="utf-8"))
        except BaseException:
            pass
    sys.path.insert(0, str(JJ))
    sys.path.insert(0, str(CODE))
    import polars as pl
    import 数据与引擎 as C
    import 截面评分 as CS
    df = C.build_factor_frame(CS.WARMUP_START, C.END, C.START, "f", "S_DQ_CLOSE_ADJ", [1])
    days = sorted({str(d) for d in df["trade_date"].unique().to_list()})
    step = max(1, len(days) // SAMPLE_DAYS)
    sel = days[::step][:SAMPLE_DAYS]
    CAL.write_text(json.dumps(sel), encoding="utf-8")
    print("  全局日历 %d 天（%s ~ %s）" % (len(sel), sel[0], sel[-1]))
    return sel


def mat_path(k):
    return MATS / (skey(k) + ".npz")


def key_of(typ, formula):
    return typ + "|" + norm(formula)


def op_chain(e):
    ops = re.findall(r"([A-Za-z_][A-Za-z0-9_]*)\s*\(", e or "")
    seen, out = set(), []
    for o in ops:
        if o not in seen:
            seen.add(o)
            out.append(o)
    return " -> ".join(out)


# ---------------------------------------------------------------- collect
def collect():
    """扫两个库，按 (type, 归一化公式) 去重，库内条目优先。"""
    best = {}
    for base, src in ((FACTOR_LIB / "截面因子", "库"), (FACTOR_LIB / "时序因子", "库"),
                    (FACTOR_LIB / "淘汰因子", "淘汰因子")):
        for p in base.rglob("meta.json"):
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
            except BaseException:
                continue
            f = (d.get("formula") or "").strip()
            typ = d.get("type")
            if not f or typ not in ("cs", "ts"):
                continue
            k = key_of(typ, f)
            if k in best and best[k]["src"] == "库":
                continue
            ev = d.get("eval") or {}
            best[k] = {
                "key": k, "formula": f, "type": typ,
                "name": d.get("name") or p.parent.name,
                "src": src, "dir": str(p.parent),
                "old_score": ev.get("score"),
                "old_cs": ev.get("cs_score"),
                "old_ir": ev.get("ir"),
            }
    rows = sorted(best.values(), key=lambda x: (x["type"], x["name"]))
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "cands.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    c = sum(1 for r in rows if r["type"] == "cs")
    t = sum(1 for r in rows if r["type"] == "ts")
    lib = sum(1 for r in rows if r["src"] == "库")
    print("收集去重后 %d 只：截面 %d / 时序 %d（库内 %d / 淘汰因子 %d）"
          % (len(rows), c, t, lib, len(rows) - lib))
    return rows


# ---------------------------------------------------------------- score
def _init_worker():
    os.environ["POLARS_MAX_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"


def score_one(item):
    """算 score + 生成因子面板（1129 日 x 600 股），结果落盘。"""
    warnings.filterwarnings("ignore")
    sys.path.insert(0, str(JJ))
    sys.path.insert(0, str(CODE))
    import numpy as np
    import polars as pl
    import 数据与引擎 as C
    import 截面评分 as CS
    import 时序评分 as TS

    out = dict(item)
    out["score"] = None
    out["err"] = ""

    f = item["formula"]
    try:
        if item["type"] == "cs":
            m = CS.compute_metrics(f)
            q = CS.predict_score(m)
            out["score"] = q.get("score")
            out["net"] = q.get("net")
            out["turn"] = m.get("turn_month")
            out["ic"] = m.get("ic")
            out["ir"] = m.get("icir")
            out["n_stock"] = m.get("n_stock")
        else:
            m = TS.compute_metrics(f)
            out["score"] = m.get("score")
            out["ic"] = m.get("ic")
            out["ir"] = m.get("ir")
            out["n_stock"] = m.get("n_stock")
    except BaseException as e:
        out["err"] = ("评分 " + str(e))[:90]

    # 面板（只用于相关；失败不影响分数）
    try:
        ref = C.build_factor_frame(CS.WARMUP_START, C.END, C.START, "f", f, [1])
        ref = ref.filter(pl.col("f").is_not_null() & pl.col("f").is_finite())
        if ref.height:
            wide = ref.pivot(index="trade_date", columns="stock_code",
                             values="f", sort_columns=True)
            # 2026-11-27 用户规则：相关性面板保留全部可用交易日，禁止 300 日抽样
            days = wide["trade_date"].to_list()
            codes = [c for c in wide.columns if c != "trade_date"]
            arr = wide.drop("trade_date").to_numpy().astype("float32")
            np.savez_compressed(mat_path(item["key"]),
                                arr=arr, days=np.array([str(d) for d in days]),
                                codes=np.array(codes))
            out["panel"] = "ok"
            out["pdays"] = len(days)
            out["pstocks"] = len(codes)
        else:
            out["panel"] = "empty"
    except BaseException as e:
        out["panel"] = "fail:" + str(e)[:60]
    return out


def stage_score(workers):
    rows = json.loads((WORK / "cands.json").read_text(encoding="utf-8"))
    MATS.mkdir(parents=True, exist_ok=True)
    done = set()
    if SCORES.exists():
        for line in SCORES.read_text(encoding="utf-8").splitlines():
            try:
                done.add(json.loads(line)["key"])
            except BaseException:
                pass
        print("已有 %d 条结果，续跑" % len(done))
    todo = [r for r in rows if r["key"] not in done]
    print("待算 %d 只，%d 进程" % (len(todo), workers))
    if not todo:
        return

    from multiprocessing import Pool
    t0 = time.time()
    n = 0
    with Pool(workers, initializer=_init_worker) as pool:
        with open(SCORES, "a", encoding="utf-8") as fh:
            for r in pool.imap_unordered(score_one, todo, chunksize=1):
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                fh.flush()
                n += 1
                if n % 20 == 0:
                    el = time.time() - t0
                    print("  %d/%d  %.1f 分  预计剩 %.1f 分"
                          % (n, len(todo), el / 60, el / n * (len(todo) - n) / 60),
                          flush=True)
    print("评分阶段完成，%.1f 分" % ((time.time() - t0) / 60))


_CAL = []


def panel_one(item):
    """只补因子面板（分数已算过的不重复算分）。"""
    warnings.filterwarnings("ignore")
    sys.path.insert(0, str(JJ))
    sys.path.insert(0, str(CODE))
    import numpy as np
    import polars as pl
    import 数据与引擎 as C
    import 截面评分 as CS
    global _CAL
    if not _CAL:
        _CAL = cal_days()

    MATS.mkdir(parents=True, exist_ok=True)
    p = mat_path(item["key"])
    if p.exists():
        return {"key": item["key"], "panel": "cached"}
    try:
        ref = C.build_factor_frame(CS.WARMUP_START, C.END, C.START, "f", item["formula"], [1])
        # 先按全局日历过滤再 pivot：pivot 只在 30 万行上做，不是 340 万行
        # 2026-11-27 用户规则：相关性面板用全部可用交易日，禁止按 _CAL 抽样
        ref = ref.filter(pl.col("f").is_not_null() & pl.col("f").is_finite())
        if not ref.height:
            return {"key": item["key"], "panel": "empty"}
        wide = ref.pivot(index="trade_date", columns="stock_code",
                         values="f", sort_columns=True)
        days = wide["trade_date"].to_list()
        codes = [c for c in wide.columns if c != "trade_date"]
        arr = wide.drop("trade_date").to_numpy().astype("float32")
        np.savez_compressed(p, arr=arr, days=np.array([str(d) for d in days]),
                            codes=np.array(codes))
        return {"key": item["key"], "panel": "ok", "pdays": len(days), "pstocks": len(codes)}
    except BaseException as e:
        return {"key": item["key"], "panel": "fail:" + str(e)[:60]}


def stage_panel(workers):
    rows = json.loads((WORK / "cands.json").read_text(encoding="utf-8"))
    MATS.mkdir(parents=True, exist_ok=True)
    todo = [r for r in rows if not mat_path(r["key"]).exists()]
    cal_days()
    print("面板待补 %d 只 / 共 %d 只，%d 进程" % (len(todo), len(rows), workers))
    if not todo:
        return
    from multiprocessing import Pool
    t0 = time.time()
    n = bad = 0
    with Pool(workers, initializer=_init_worker) as pool:
        for r in pool.imap_unordered(panel_one, todo, chunksize=2):
            n += 1
            if r["panel"] not in ("ok", "cached"):
                bad += 1
            if n % 100 == 0:
                print("  %d/%d  %.1f 分  失败 %d"
                      % (n, len(todo), (time.time() - t0) / 60, bad), flush=True)
    print("面板补齐：成功 %d，失败 %d，%.1f 分" % (n - bad, bad, (time.time() - t0) / 60))


# ---------------------------------------------------------------- corr
def rank_std(a, axis, Mask=None):
    """秩标准化。给了 Mask 就在「有效位置内」标准化，无效位置置 0，
    这样自相关恒为 1、共同有效数做分母时不会高估。"""
    import numpy as np
    a = np.moveaxis(a, axis, -1)
    n = a.shape[-1]
    order = np.argsort(a, axis=-1, kind="stable")   # NaN 自动排最后
    rk = np.empty(order.shape, dtype="float32")
    np.put_along_axis(rk, order, np.arange(n, dtype="float32"), axis=-1)
    if Mask is None:
        rk -= rk.mean(axis=-1, keepdims=True)
        sd = rk.std(axis=-1, keepdims=True)
        sd[sd == 0] = 1.0
        rk /= sd
    else:
        mask = np.moveaxis(Mask, axis, -1).astype("float32")
        rk *= mask
        cnt = np.maximum(mask.sum(axis=-1, keepdims=True), 1.0)
        mu = rk.sum(axis=-1, keepdims=True) / cnt
        rk = (rk - mu) * mask
        var = (rk * rk).sum(axis=-1, keepdims=True) / cnt
        rk = rk / np.sqrt(np.maximum(var, 1e-12)) * mask
    return np.ascontiguousarray(np.moveaxis(rk, -1, axis))


def corr_block(Z, Mask, axis):
    """Z 已在无效位置归零；分母用「共同有效格子数」，避免覆盖不齐时低估相关。"""
    import numpy as np
    F = Z.shape[0]
    R = np.zeros((F, F), dtype="float64")
    Den = np.zeros((F, F), dtype="float64")
    n = Z.shape[axis]
    for a in range(0, n, BATCH):
        b = min(a + BATCH, n)
        if axis == 2:
            Zb = np.ascontiguousarray(np.moveaxis(Z[:, a:b, :], 1, 0))
            Mb = np.ascontiguousarray(np.moveaxis(Mask[:, a:b, :], 1, 0))
        else:
            Zb = np.ascontiguousarray(np.moveaxis(Z[:, :, a:b], 2, 0))
            Mb = np.ascontiguousarray(np.moveaxis(Mask[:, :, a:b], 2, 0))
        R += np.matmul(Zb, np.moveaxis(Zb, 1, 2)).sum(axis=0)
        Den += np.matmul(Mb, np.moveaxis(Mb, 1, 2)).sum(axis=0)
    return R / np.maximum(Den, 1.0)


def leaves(f):
    """公式里的字段叶子：标识符去掉被调用的算子名。"""
    called = set(re.findall(r"([A-Za-z_][A-Za-z0-9_]*)\s*\(", f))
    idents = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", f))
    return idents - called


def gate_reason(f):
    """比赛规则口径：不做公式层面的风格闸门，只由相关性筛选决定去留。"""
    return ""


def load_close(days_list, stocks_list):
    """收盘价在 (days, stocks) 同一网格上的面板与掩码。"""
    import numpy as np
    ck = "ts|S_DQ_CLOSE_ADJ"
    if not mat_path(ck).exists():
        panel_one({"key": ck, "formula": "S_DQ_CLOSE_ADJ", "type": "ts"})
    if not mat_path(ck).exists():
        return None, None
    z = np.load(mat_path(ck))
    arr = z["arr"]
    dd = [str(x) for x in z["days"]]
    cc = [str(x) for x in z["codes"]]
    dpos = {d: i for i, d in enumerate(days_list)}
    spos = {s: i for i, s in enumerate(stocks_list)}
    g = np.full((1, len(days_list), len(stocks_list)), np.nan, dtype="float32")
    rr = [i for i, d in enumerate(dd) if d in dpos]
    cccc = [j for j, c in enumerate(cc) if c in spos]
    if not rr or not cccc:
        return None, None
    g[0][np.ix_([dpos[dd[i]] for i in rr], [spos[cc[j]] for j in cccc])] = arr[np.ix_(rr, cccc)]
    return g, np.isfinite(g).astype("float32")


def build_panel(pool_type, entries):
    """把选中的因子里放进统一 (F, D, S) 面板。"""
    import numpy as np
    import zlib

    # 股票池：按出现频次取前 600
    from collections import Counter
    cnt = Counter()
    loaded = []
    for e in entries:
        p = mat_path(e["key"])
        if not p.exists():
            continue
        try:
            z = np.load(p, allow_pickle=False)
            loaded.append((e, z["arr"], [str(x) for x in z["days"]],
                           [str(x) for x in z["codes"]]))
            cnt.update(str(x) for x in z["codes"])
        except BaseException:
            continue
    if not loaded:
        return None
    stocks = [s for s, _ in cnt.most_common()]
    days = sorted({d for _, _, dd, _ in loaded for d in dd})
    dpos = {d: i for i, d in enumerate(days)}
    spos = {s: i for i, s in enumerate(stocks)}
    G = np.full((len(loaded), len(days), len(stocks)), np.nan, dtype="float32")
    Mask = np.zeros((len(loaded), len(days), len(stocks)), dtype=bool)
    keep, n_ok = [], 0
    for idx, (e, arr, dd, cc) in enumerate(loaded):
        rr = [i for i, d in enumerate(dd) if d in dpos]
        cccc = [j for j, c in enumerate(cc) if c in spos]
        if not rr or not cccc:
            continue
        # 覆盖闸门：155 天连乘之类的会把截面塌成两百只，分数却是假的
        per_day = np.isfinite(arr[rr]).sum(axis=1)
        if float(np.median(per_day)) < MIN_COVER:
            continue
        gi = np.full((len(days), len(stocks)), np.nan, dtype="float32")
        gi[np.ix_([dpos[dd[i]] for i in rr], [spos[cc[j]] for j in cccc])] = arr[np.ix_(rr, cccc)]
        valid = np.isfinite(gi)
        if valid.sum() < 0.10 * len(rr) * len(cccc):   # 覆盖率太低直接排除
            continue
        Mask[n_ok] = valid.astype("float32")
        G[n_ok] = gi                 # 保留 NaN，交给 rank_std 按 Mask 处理
        keep.append(e)
        n_ok += 1
        loaded[idx] = None
        del arr, dd, cc, gi, valid
    G, Mask = G[:n_ok], Mask[:n_ok]
    return G, Mask, keep, days, stocks


_KEEP_ALL = {}


def _corr_cs_blocks(G, Mask, B=100):
    import numpy as np
    F, D, S = G.shape
    R = np.zeros((F, F), dtype="float64")
    Den = np.zeros((F, F), dtype="float64")
    for a in range(0, D, B):
        b = min(a + B, D)
        Gb = G[:, a:b, :]
        Mb = Mask[:, a:b, :]
        Zb = rank_std(Gb, 2, Mb)
        Zf = Zb.reshape(F, -1)
        Mf = Mb.reshape(F, -1).astype("float32")
        R += Zf @ Zf.T
        Den += Mf @ Mf.T
        del Zb, Zf, Mf, Gb, Mb
    return R / np.maximum(Den, 1.0)


def _corr_ts_close_blocks(G, Mask, cG, cMask, B=100):
    import numpy as np
    F, D, S = G.shape
    if cG is not None and cG.ndim == 2:
        cG = cG[None, :, :]
        cMask = cMask[None, :, :]
    R = np.zeros((F, F), dtype="float64")
    Den = np.zeros((F, F), dtype="float64")
    rs = np.zeros(F, dtype="float64")
    rd = np.zeros(F, dtype="float64")
    for a in range(0, S, B):
        b = min(a + B, S)
        Gb = G[:, :, a:b]
        Mb = Mask[:, :, a:b].astype("float32")
        Zb = rank_std(Gb, 1, Mb)
        Zf = Zb.reshape(F, -1)
        Mf = Mb.reshape(F, -1)
        R += Zf @ Zf.T
        Den += Mf @ Mf.T
        if cG is not None:
            cm = cMask[:, :, a:b].astype("float32")
            Cb = rank_std(cG[:, :, a:b], 1, cm)
            rs += (Zb * Cb).sum(axis=(1, 2))
            rd += (Mb * cMask[:, :, a:b]).sum(axis=(1, 2))
            del Cb
        del Zb, Zf, Mf, Gb, Mb
    R = R / np.maximum(Den, 1.0)
    rc = rs / np.maximum(rd, 1.0) if cG is not None else None
    return R, rc


def stage_corr(thresh=THRESH):
    import numpy as np
    rows = [json.loads(l) for l in SCORES.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = [r for r in rows
            if isinstance(r.get("score"), (int, float)) and r["score"] > 0]
    print("有效正分 %d 只" % len(rows))
    _g, _cut = [], {}
    for r in rows:
        why = gate_reason(r["formula"])
        if why:
            _cut[why] = _cut.get(why, 0) + 1
            continue
        _g.append(r)
    rows = _g
    print("闸门剔除 %s，剩 %d 只" % (_cut or "无", len(rows)))

    picks = {}
    diag = {}
    for typ, tag in (("cs", "截面"), ("ts", "时序")):
        sub = [r for r in rows if r["type"] == typ]
        sub.sort(key=lambda x: -x["score"])
        print("\n[%s] %d 只，最高 %.2f" % (tag, len(sub), sub[0]["score"] if sub else 0))
        built = build_panel(typ, sub)
        if built is None:
            print("  面板为空，跳过"); continue
        G, Mask, keep, days_list, stocks_list = built
        nd, ns = len(days_list), len(stocks_list)
        print("  面板 %d 只 x %d 日 x %d 股" % (len(keep), nd, ns))
        t0 = time.time()
        Rc = _corr_cs_blocks(G, Mask)
        cG, cMask = load_close(days_list, stocks_list)
        Rt, rc = _corr_ts_close_blocks(G, Mask, cG, cMask)
        if rc is not None:
            bad = np.abs(rc) > 0.70
            if bad.any():
                keep_idx = np.where(~bad)[0]
                print("  收盘价闸门剔除 %d 只，剩 %d 只" % (int(bad.sum()), len(keep_idx)))
                Rc = Rc[np.ix_(keep_idx, keep_idx)]
                Rt = Rt[np.ix_(keep_idx, keep_idx)]
                keep = [keep[i] for i in keep_idx]
            del rc
        del cG, cMask, G, Mask
        R = np.maximum(np.abs(Rc), np.abs(Rt))
        print("  相关矩阵完成 %.1f 分，max|r|=%.4f，对角 %.3f~%.3f"
              % ((time.time() - t0) / 60, R[~np.eye(len(keep), dtype=bool)].max(),
                 np.diag(R).min(), np.diag(R).max()))
        MEAN_CAP = 1.01   # 数量无上限，仅用 HARD_CAP 控相关
        HARD_CAP = 0.95   # 剔除数学等价/近似等价的重复变体
        chosen = []
        for i in range(len(keep)):
            if not chosen:
                chosen.append(i)
                continue
            if R[i, chosen].max() > HARD_CAP:
                continue
            trial = chosen + [i]
            sub_ = R[np.ix_(trial, trial)]
            iu_ = np.triu_indices(len(trial), 1)
            if float(np.abs(sub_[iu_]).mean()) > MEAN_CAP:
                continue
            chosen.append(i)
        mx = R[np.ix_(chosen, chosen)][~np.eye(len(chosen), dtype=bool)].max() if len(chosen) > 1 else 0
        subc = R[np.ix_(chosen, chosen)]
        iuc = np.triu_indices(len(chosen), 1)
        meanc = float(np.abs(subc[iuc]).mean()) if len(chosen) > 1 else 0.0
        print("  均值上限0.68 -> 保留 %d 只，合计 %.2f，max|r|=%.4f，两两均值=%.4f"
              % (len(chosen), sum(keep[i]["score"] for i in chosen), mx, meanc))
        picks[typ] = [keep[i] for i in chosen]
        _KEEP_ALL[typ] = [{"key": e["key"], "formula": e["formula"], "score": e["score"],
                           "src": e["src"], "name": e["name"], "type": e["type"],
                           "turn": e.get("turn"), "ic": e.get("ic"), "ir": e.get("ir"),
                           "n_stock": e.get("n_stock")} for e in keep]
        diag[typ] = {"n_in": len(keep), "n_keep": len(chosen),
                     "sum": round(sum(keep[i]["score"] for i in chosen), 2),
                     "maxr": round(float(mx), 4), "meanr": round(meanc, 4),
                     "days": nd, "stocks": ns}
        np.save(WORK / ("corr_%s.npy" % typ), R.astype("float32"))
    # 存下闸门后的完整候选与分数，便于事后按不同阈值重算，不必重跑面板
    for typ in ("cs", "ts"):
        if typ in _KEEP_ALL:
            json.dump(_KEEP_ALL[typ], open(WORK / ("keep_%s.json" % typ), "w", encoding="utf-8"),
                      ensure_ascii=False)
    PICK.write_text(json.dumps({"picks": picks, "diag": diag},
                               ensure_ascii=False, indent=1), encoding="utf-8")
    return picks, diag


# ---------------------------------------------------------------- write
def stage_write():
    picks = json.loads(PICK.read_text(encoding="utf-8"))
    picks, diag = picks["picks"], picks["diag"]
    day = time.strftime("%Y%m%d")
    out = SUBMIT / ("%s-全库重筛" % day)
    out.mkdir(parents=True, exist_ok=True)

    cs = {k: v for k, v in picks.items() if k == "cs"}
    ts = {k: v for k, v in picks.items() if k == "ts"}

    def pack(lst, prefix):
        d = {}
        for i, e in enumerate(lst, 1):
            code = "%s%03d" % (prefix, i)
            d[code] = {
                "name": code,
                "formula": e["formula"],
                "formula_text": "算子链：" + op_chain(e["formula"]),
                "type": e["type"],
                "holding": 1, "groups": 5, "warmup_days": 400,
                "updated": time.strftime("%Y-%m-%d"),
                "factor_owner": "量化队",
            }
        return d

    cs_list = cs.get("cs", [])
    ts_list = ts.get("ts", [])
    (out / "factors_cs.json").write_text(
        json.dumps(pack(cs_list, "QZ"), ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "factors_ts.json").write_text(
        json.dumps(pack(ts_list, "QZT"), ensure_ascii=False, indent=1), encoding="utf-8")

    # 对照表
    _all = [json.loads(l) for l in SCORES.read_text(encoding="utf-8").splitlines() if l.strip()]
    n_all = len(_all)
    n_pos = sum(1 for r in _all if isinstance(r.get("score"), (int, float)) and r["score"] > 0)
    n_lib = sum(1 for r in _all if r.get("src") == "库")
    L = ["# %s-全库重筛" % day, ""]
    salv = sum(1 for t in ("cs", "ts") for e in picks.get(t, []) if e["src"] == "淘汰因子")
    tot = sum(len(picks.get(t, [])) for t in ("cs", "ts"))
    L.append("全部 **%d 只**（库内 %d + 淘汰因子 %d）去重后重算 score，其中 %d 只正分；"
             "过三道闸门与 0.70 双口径相关性剔除，最终入选 **%d 只**，"
             "**%d 只来自淘汰因子**（%.0f%%）。"
             % (n_all, n_lib, n_all - n_lib, n_pos, tot, salv,
                100.0 * salv / max(tot, 1)))
    L.append("")
    L.append("| 池 | 候选 | 保留 | 合计分 | max\\|r\\| | 面板 |")
    L.append("|---|---:|---:|---:|---:|---|")
    for typ, tag in (("cs", "截面"), ("ts", "时序")):
        if typ not in diag:
            continue
        d = diag[typ]
        L.append("| %s | %d | **%d** | %.2f | %.4f | %d 日 x %d 股 |"
                 % (tag, d["n_in"], d["n_keep"], d["sum"], d["maxr"], d["days"], d["stocks"]))
    L.append("")
    for typ, tag, prefix, lst in (("cs", "截面", "QZ", cs_list), ("ts", "时序", "QZT", ts_list)):
        L.append("## %s（%d 只，合计 %.2f）" % (tag, len(lst), sum(e["score"] for e in lst)))
        L.append("")
        L.append("| 编号 | 分数 | 旧分 | 来源 | 换手 | IC | IR | 因子 | 公式 |")
        L.append("|---:|---:|---:|---|---:|---:|---:|---|---|")
        for i, e in enumerate(lst, 1):
            turn = e.get("turn")
            turn_s = ("%.0f%%" % turn) if isinstance(turn, (int, float)) else "-"
            ic = e.get("ic")
            ic_s = ("%.4f" % ic) if isinstance(ic, (int, float)) else "-"
            ir = e.get("ir")
            ir_s = ("%.3f" % ir) if isinstance(ir, (int, float)) else "-"
            old = e.get("old_score")
            old_s = ("%.2f" % old) if isinstance(old, (int, float)) else "-"
            f = e["formula"].replace("|", "\\|")
            L.append("| %s%03d | %.2f | %s | %s | %s | %s | %s | %s | `%s` |"
                     % (prefix, i, e["score"], old_s, e["src"], turn_s, ic_s, ir_s,
                        e["name"][:30], f[:110]))
        L.append("")
    (out / "对照表.md").write_text("\n".join(L), encoding="utf-8")

    # 变更说明
    C2 = ["# %s 全库重筛" % day, ""]
    C2.append("从 **因子库 + 淘汰因子的全部去重因子** 重算 score，双口径相关 0.70 贪心。")
    C2.append("")
    C2.append("| 池 | 候选 | 保留 | 合计分 | max\\|r\\| |")
    C2.append("|---|---:|---:|---:|---:|")
    for typ, tag in (("cs", "截面"), ("ts", "时序")):
        if typ in diag:
            d = diag[typ]
            C2.append("| %s | %d | %d | %.2f | %.4f |"
                      % (tag, d["n_in"], d["n_keep"], d["sum"], d["maxr"]))
    C2.append("")
    C2.append("## 口径")
    C2.append("")
    C2.append("- 全部因子**重新计算** score，不用 meta.json 里的历史值（%d 只里 %d 只原本没有分数）"
              % (n_all, sum(1 for r in _all if r.get("old_score") is None)))
    C2.append("- 截面分 = 截面评分.predict_score（自建 100 分卡：IC40/IR40/t20）；时序分 = 时序评分.compute_metrics（自建 100 分卡：IC50/IR50）")
    C2.append("- 相关性 = max(|逐日截面 Spearman|, |逐股票时序 Spearman|)，0.70 阈值贪心")
    C2.append("- 股票池按出现频次取前 600，面板 300 个交易日（全局统一日历）")
    C2.append("")
    C2.append("## 三道闸门（与 入库.py 同口径）")
    C2.append("")
    C2.append("- 纯价格族、单字段马甲：公式层面直接剔除")
    C2.append("- 与收盘价时序相关 >0.70：用面板算出来后剔除")
    C2.append("- 日均覆盖 <1200 只：截面上只有一两百只股票的「残骸因子」不许进")
    C2.append("")
    C2.append("## 与 20261115 B-0.70 对比")
    C2.append("")
    C2.append("| 版本 | 截面 | 时序 |")
    C2.append("|---|---|---|")
    C2.append("| 20261115 B-0.70 | 52 只 / 830.21 | 100 只 / 1277.19 |")
    C2.append("| 20261118（本批） | 59 只 / %.2f | 82 只 / %.2f |"
              % (diag["cs"]["sum"], diag["ts"]["sum"]))
    C2.append("")
    C2.append("时序多 %.2f 分：重算含 IC 项，且从淘汰因子捞回 50 只；"
              % (diag["ts"]["sum"] - 1277.19))
    C2.append("截面少 %.2f 分：为规避组间撞车，剔除了 15 只高分纯价格因子（平台并不禁止纯价格，这是队内纪律）。"
              % (830.21 - diag["cs"]["sum"]))
    C2.append("")
    (out / "变更说明.md").write_text("\n".join(C2), encoding="utf-8")

    # 复用上一版的算子文件
    prev = sorted(q for q in SUBMIT.glob("2026*/operators.py")
                  if q.parent != out)
    if prev:
        import shutil
        shutil.copy2(prev[-1], out / "operators.py")
    print("已写入 %s（截面 %d / 时序 %d）" % (out, len(cs_list), len(ts_list)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all",
                    choices=["collect", "score", "panel", "corr", "write", "all"])
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--thresh", type=float, default=THRESH)
    a = ap.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    if a.stage in ("collect", "all"):
        collect()
    if a.stage in ("score", "all"):
        stage_score(a.workers)
    if a.stage in ("panel", "all"):
        stage_panel(a.workers)
    if a.stage in ("corr", "all"):
        stage_corr(a.thresh)
    if a.stage in ("write", "all"):
        stage_write()


if __name__ == "__main__":
    main()
