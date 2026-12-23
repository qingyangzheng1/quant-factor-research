"""A 股版符号回归：以 gpquant 的表达式树与算子为内核，改造成截面因子挖掘。

与原版的区别
------------
| | gpquant 原版 | 本文件 |
|---|---|---|
| 数据结构 | 单序列 (n_days, n_features) | 面板：每只股票一条序列，循环 execute 后拼回 (n_days, n_stocks) |
| 适应度 | 单标的夏普 | 截面 Rank IC + 五分组多空 + 自建 100 分评分卡 |
| 输出 | 前缀表达式 | 同时给前缀式和平台算子写法 |

为什么按股票循环：gpquant 的 `__rolling` 是 `sliding_window_view` 沿样本维滑动，
把 (n_days, n_stocks) 直接当输入会让「时间轴」变成「股票轴」，语义就错了。
"""
from __future__ import annotations

import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

CODE = Path(__file__).resolve().parent          # 挖掘库/符号回归
WORK = CODE.parent                              # 挖掘库
ROOT = WORK.parent                              # 量化研究
for _p in (CODE, WORK / "因子分析"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import 数据与引擎 as C  # noqa: E402
from 截面评分 import compute_metrics, predict_score, WARMUP_START  # noqa: E402

from gpquant.Function import function_map  # noqa: E402
from gpquant.Fitness import Fitness, fitness_map  # noqa: E402
from gpquant.SyntaxTree import SyntaxTree  # noqa: E402

COST_PCT = 0.2050


# ============================================================
# 1. 数据层：polars 长表 -> 按股票的宽表字典
# ============================================================

def load_panel(fields: list[str], n_stocks: int = 600, seed: int = 0) -> tuple[dict, pd.DataFrame]:
    """返回 ({stock: DataFrame(n_days, n_fields)}, fwd_returns DataFrame(n_days, n_stocks))。

    只取流动性最好的 n_stocks 只，避免计算量爆炸。
    """
    # S_DQ_AMOUNT 只用于选流动性股票，不作为可挖字段（不在 fields 里就不进表达式）
    need = set(fields) | {"S_DQ_CLOSE", "S_DQ_CLOSE_ADJ", "S_DQ_NEG_MARKET_VALUE", "S_DQ_AMOUNT"}
    panel = C.load_panel(C.START, C.END, None, need, quiet=True)

    # 按平均成交额挑流动性最好的股票（避免选到几乎不交易的）
    df = panel.select(["stock_code", "trade_date"] + sorted(need))
    liq = (df.group_by("stock_code").agg(pl.col("S_DQ_AMOUNT").mean().alias("v"))
             .sort(["v", "stock_code"], descending=[True, False]).head(n_stocks))
    keep = set(liq["stock_code"].to_list())

    df = df.filter(pl.col("stock_code").is_in(keep))
    pdf = df.to_pandas()
    pdf["trade_date"] = pd.to_datetime(pdf["trade_date"])
    pdf = pdf.sort_values(["stock_code", "trade_date"])

    # 未来一日收益（T+1 收盘买入，T+2 收盘计量）
    pdf["fwd_1"] = pdf.groupby("stock_code")["S_DQ_CLOSE_ADJ"].pct_change().shift(-1)

    by_stock = {}
    for stock, g in pdf.groupby("stock_code"):
        g = g.set_index("trade_date")
        by_stock[stock] = g[fields].astype(float)

    fwd = pdf.pivot(index="trade_date", columns="stock_code", values="fwd_1")
    return by_stock, fwd


# ============================================================
# 2. 面板执行：对一个表达式，逐股票执行后拼回面板
# ============================================================

def execute_panel(tree: SyntaxTree, by_stock: dict) -> pd.DataFrame:
    """逐股票执行后拼面板。各股票停牌天数不同，长度不一，用带索引的 Series 让 pandas 对齐。"""
    cols = {}
    for stock, Xs in by_stock.items():
        try:
            v = tree.execute(Xs)
        except Exception:
            continue
        if v is None or len(v) != len(Xs):
            continue
        cols[stock] = pd.Series(np.asarray(v, dtype=float), index=Xs.index)
    if not cols:
        return pd.DataFrame()
    return pd.DataFrame(cols)


# ============================================================
# 3. 截面适应度
# ============================================================

_TP_ARG = re.compile(r"TS_Product\(([^()]*(?:\([^()]*\)[^()]*)*)\)")


def _tp_overflow(expr: str, cap: int = 60) -> bool:
    """TS_Product 窗口 >cap 时必然溢出，返回 True。"""
    for body in _TP_ARG.findall(expr):
        parts = [x.strip() for x in body.split(",")]
        if len(parts) < 2:
            continue
        try:
            if int(float(parts[-1])) > cap:
                return True
        except (TypeError, ValueError):
            continue
    return False


def cs_score_expr(expr: str) -> float:
    """全市场快速评分（GP 用），唯一实现是 score_cs。

    2026-12-23 起：适应度 = 自建 100 分评分卡
        Score_CS = 40×min(|IC|/0.05,1) + 40×min(|IR|/0.35,1) + 20×min(|t|/12,1)
    硬闸门 |IC| >= 0.01、|t| >= 2，每日>=100只、有效>=250天、非退化。
    """
    if not expr or len(expr) > 4000:
        return -999.0
    if expr.count("TS_Product") > 2:
        return -999.0
    if _tp_overflow(expr):   # 长窗口连乘必溢出，截面会塌成残骸再刷假分
        return -999.0
    if _ACTIVE_FIELDS:
        _used = {f for f in _ACTIVE_FIELDS if f in expr}
        if _used and all(f in _PRICE_FIELDS for f in _used):
            return -999.0
    try:
        q = predict_score(compute_metrics(expr))
        sc = q.get("score")
        return -999.0 if sc is None else float(sc)
    except BaseException as e:
        if isinstance(e, (KeyboardInterrupt, SystemExit)):
            raise
        return -999.0


_ACTIVE_FIELDS: set = set()   # 由 main() 注入，供「单字段裸值」判定使用

# 纯价格字段：单独由它们构成的因子就是价格水平，交接文档判定已饱和。
# 0612 那轮（cs/price）跑两小时全是这类，入库时被全数拒绝，等于白跑。
_PRICE_FIELDS = {"S_DQ_CLOSE_ADJ", "S_DQ_OPEN_ADJ", "S_DQ_HIGH_ADJ", "S_DQ_LOW_ADJ",
                 "S_DQ_CLOSE", "S_DQ_OPEN", "S_DQ_HIGH", "S_DQ_LOW", "S_DQ_PRECLOSE_ADJ",
                 "S_DQ_VWAP_ADJ", "S_DQ_TWAP_ADJ", "S_DQ_VWAP", "S_DQ_TWAP",
                 "S_DQ_AMOUNT", "S_DQ_VOLUME", "S_DQ_TURNOVER_RATE", "S_DQ_RETURN_ADJ"}

# 会改变「同一只股票跨时间排序」的算子。单字段表达式若不含其中任何一个，
# 就只是该字段的单调变换，时序口径下等价于裸值。
# 注意：平台式里 Delta / Delay / EMA 不带 TS_ 前缀，必须单独列出。
_TS_TOKENS = ("TS_", "Delta(", "Delay(", "EMA(", "DecayLinear(",
              "CumSum(", "Corr(", "Cov(")


def ts_score_expr(expr: str) -> float:
    """TS 模式暂未启用（2026-12-11 停，尚未重开）。

    score_ts.py 现已改为自建 100 分卡：
        Score_TS = 50×min(|IC|/0.06,1) + 50×min(|IR|/1.10,1)
    但 TS 的 per-stock IC 计算成本高，重开前需先做一轮小规模试跑验证；
    当前仅保留接口占位，返回 -999 表示不可评。
    """
    return -999.0


def _skel(expr: str) -> str:
    """结构骨架：抹掉所有数字参数，用于快速去重（不算相关性）。"""
    return re.sub(r"\d+", "N", expr)


def _sample_matrix(expr: str, max_days: int = 60, min_stocks: int = 100):
    """构建因子采样面板 (date x stock) 的 DataFrame，用于相关性计算。"""
    df = C.build_factor_frame(WARMUP_START, C.END, C.START, "f", expr, [1])
    clean = df.filter(pl.col("f").is_not_null() & pl.col("f").is_finite())
    if clean.height == 0:
        return None
    dates = clean["trade_date"].unique().sort().to_list()
    if len(dates) > max_days:
        step = max(1, len(dates) // max_days)
        dates = dates[::step][:max_days]
    sub = clean.filter(pl.col("trade_date").is_in(dates))
    wide = sub.pivot(index="trade_date", columns="stock_code", values="f").sort("trade_date")
    codes = [c for c in wide.columns if c != "trade_date"]
    if not codes:
        return None
    mat = wide.drop("trade_date").cast(pl.Float64).to_numpy().astype(float)
    if mat.shape[0] < 10 or mat.shape[1] < min_stocks:
        return None
    return pd.DataFrame(mat, index=list(wide["trade_date"].to_list()), columns=codes)


def _pair_corr(A, B) -> float:
    """按日算截面 Spearman 再取均值；股票与日期先取交集，避免列错位。"""
    if A is None or B is None:
        return 0.0
    cols = A.columns.intersection(B.columns)
    if len(cols) < 100:
        return 0.0
    xa = A[cols].to_numpy(dtype=float)
    xb = B[cols].to_numpy(dtype=float)
    ib = {d: i for i, d in enumerate(B.index)}
    rs = []
    for i, d in enumerate(A.index):
        j = ib.get(d)
        if j is None:
            continue
        x, y = xa[i], xb[j]
        m = np.isfinite(x) & np.isfinite(y)
        if m.sum() < 100:
            continue
        rx = pd.Series(x[m]).rank().to_numpy()
        ry = pd.Series(y[m]).rank().to_numpy()
        c = np.corrcoef(rx, ry)[0, 1]
        if np.isfinite(c):
            rs.append(float(c))
    return float(np.mean(rs)) if rs else 0.0


def _pair_corr_ts(A, B) -> float:
    """时序口径配对相关：同一只股票跨时间算 Spearman，再对股票取均值。

    与 _pair_corr 的区别：那个是截面口径（同一天跨股票），这个是时序口径。
    判断「一个因子是不是价格水平的马甲」必须用这个口径——PB 与收盘价在截面上
    相关只有 0.32，但在时序上接近 1。
    """
    if A is None or B is None:
        return 0.0
    cols = A.columns.intersection(B.columns)
    if len(cols) < 100:
        return 0.0
    ia = {d: i for i, d in enumerate(A.index)}
    common = [d for d in B.index if d in ia]
    if len(common) < 10:
        return 0.0
    ra = A.loc[common, cols].to_numpy(dtype=float)
    rb = B.loc[common, cols].to_numpy(dtype=float)
    rs = []
    for j in range(ra.shape[1]):
        x, y = ra[:, j], rb[:, j]
        m = np.isfinite(x) & np.isfinite(y)
        if m.sum() < 10:
            continue
        rx = pd.Series(x[m]).rank().to_numpy()
        ry = pd.Series(y[m]).rank().to_numpy()
        c = np.corrcoef(rx, ry)[0, 1]
        if np.isfinite(c):
            rs.append(float(c))
    return float(np.mean(rs)) if rs else 0.0


def dedup_by_corr(rows, thresh: float = 0.70, keep: int = 8, verbose: bool = True):
    """rows: [(score, raw, plat)] 已按分数降序。返回相关性 < thresh 的最优子集。"""
    if len(rows) <= 1:
        return rows
    mats, valid = [], []
    for sc, raw, plat in rows:
        try:
            m = _sample_matrix(plat)
        except BaseException:
            m = None
        if m is not None:
            mats.append(m)
            valid.append((sc, raw, plat))
    if len(valid) <= 1:
        return valid or rows
    selected = [0]
    for i in range(1, len(valid)):
        if all(_pair_corr(mats[i], mats[j]) <= thresh for j in selected):
            selected.append(i)
        if len(selected) >= keep:
            break
    out = [valid[i] for i in selected]
    if verbose:
        print(f"  相关性去重: 候选 {len(rows)} → 可用 {len(valid)} → 独立 {len(out)}", flush=True)
    return out


_LIB_MATS = []


def _load_lib_formulas():
    """读主库全部因子公式，用于相关性惩罚。"""
    import glob as _g
    out = []
    for sub in ['时序因子', '截面因子']:
        for m in _g.glob(str(ROOT / "因子库" / sub / "*" / "meta.json")):
            try:
                d = json.load(open(m, encoding='utf-8'))
                if d.get('formula'):
                    out.append(d['formula'])
            except Exception:
                pass
    return out


def _mat_one(f):
    try:
        return _sample_matrix(f)
    except BaseException:
        return None


def load_lib_mats(workers=8):
    """并行加载库内矩阵到 _LIB_MATS。"""
    global _LIB_MATS
    forms = _load_lib_formulas()
    print(f"  加载库内 {len(forms)} 只矩阵（用于相关性惩罚）...", flush=True)
    if not forms:
        return 0
    from multiprocessing import Pool
    with Pool(workers) as pool:
        mats = pool.map(_mat_one, forms, chunksize=4)
    _LIB_MATS = [m for m in mats if m is not None]
    print(f"  载入 {len(_LIB_MATS)} 个矩阵", flush=True)
    return len(_LIB_MATS)


def _max_corr_with_lib(mat):
    if not _LIB_MATS:
        return 0.0
    best = 0.0
    for lm in _LIB_MATS:
        try:
            c = abs(_pair_corr(mat, lm))
        except BaseException:
            continue
        if c > best:
            best = c
    return best


def cs_score_expr_pen(expr, lam=0.5):
    sc = cs_score_expr(expr)
    if sc is None or sc <= 0 or not _LIB_MATS:
        return sc
    mat = _sample_matrix(expr)
    if mat is None:
        return sc
    mc = _max_corr_with_lib(mat)
    return sc * (1.0 - lam * mc)


def ts_score_expr_pen(expr, lam=0.5):
    sc = ts_score_expr(expr)
    if sc is None or sc <= 0 or not _LIB_MATS:
        return sc
    mat = _sample_matrix(expr)
    if mat is None:
        return sc
    mc = _max_corr_with_lib(mat)
    return sc * (1.0 - lam * mc)


def register_fitness() -> None:
    """gpquant 要求 metric 已注册；实际评分由 cs_score_expr 完成，这里只占位。"""
    fitness_map["cs_score"] = Fitness(lambda fwd, factor: 0.0, greater_is_better=True)


def make_tree(tid: int, funcs: list, fields: list, depth=(2, 4),
              ts_range=(2, 250), parsimony=0.01) -> SyntaxTree:
    return SyntaxTree(
        id=tid, init_depth=depth, init_method="half and half",
        function_set=[function_map[f] for f in funcs],
        variable_set=fields, const_range=(-1, 1), ts_const_range=ts_range,
        build_preference=[0.75, 0.75], metric=fitness_map["cs_score"],
        transformer=None, parsimony_coefficient=parsimony,
    )


# gpquant 函数名 -> 平台算子名。只保留 operators.list_operators() 里真实存在的 51 个中的交集。
PLATFORM_MAP = {
    "add": "Add", "sub": "Sub", "mul": "Mul", "div": "SafeDiv",
    "neg": "Neg", "abs": "Abs", "log": "Log", "sign": "Sign",
    "max": "Max", "min": "Min",
    "ts mean": "TS_Mean", "ts std": "TS_Std", "ts max": "TS_Max", "ts min": "TS_Min",
    "ts sum": "TS_Sum", "ts rank": "TS_Rank", "ts product": "TS_Product",
    "ts skew": "TS_Skew", "ts argmax": "TS_ArgMax", "ts argmin": "TS_ArgMin",
    "ts delay": "Delay", "ts delta": "Delta", "ts ema": "EMA", "ts corr": "TS_Corr",
}

# 平台不支持的 gpquant 算子，绝不能出现在搜索空间里
UNSUPPORTED = {
    "ts median", "ts kurt", "ts autocorr", "ts zscore", "ts linear slope",
    "ts linear intercept", "ts regression beta", "ts mean return", "ts pct change",
    "ts midpoint", "ts maxmin", "ts argmaxmin", "ts dema", "ts kama",
    "ts inverse cv", "ts cov", "ts AROONOSC", "ts ATR", "ts ADX", "ts CCI",
    "ts MFI", "ts NATR", "ts WR", "inv", "square", "sqrt", "cube", "cbrt",
    "sin", "cos", "tan", "sig", "mean", "clear by cond",
    "if cond then else", "if then else",
}


def expr_to_platform(s: str) -> str:
    """gpquant 前缀式 -> 平台算子式。下划线与空格两种写法都处理。"""
    m = PLATFORM_MAP
    # 先把下划线版统一成空格版，再按长度倒序替换，避免 "max" 抢了 "ts max"
    for k in sorted(m, key=len, reverse=True):
        for variant in (k, k.replace(" ", "_")):
            s = s.replace(variant + "(", m[k] + "(")
    return simplify(s)


def invalid_ops(expr: str) -> list:
    """返回表达式里残留的非法算子名（小写开头的函数调用）。"""
    import re
    bad = {x for x in re.findall(r"(?<![A-Za-z0-9_])([a-z][a-z_]*)\(", expr)}
    return sorted(bad)


TS_OPS = ("TS_Mean", "TS_Std", "TS_Max", "TS_Min", "TS_Sum", "TS_Product",
          "TS_Rank", "TS_Skew", "TS_ArgMax", "TS_ArgMin", "TS_Corr",
          "Delay", "Delta", "EMA")


def ts_on_constant(expr: str) -> bool:
    """时序算子的第一个参数是常数 -> 结果必为常数，属于无效结构。"""
    import re
    pat = r"\b(?:" + "|".join(TS_OPS) + r")\(\s*-?\d"
    return bool(re.search(pat, expr))


def _isnum(x: str) -> bool:
    try:
        float(x)
        return True
    except ValueError:
        return False


def _split_call(s: str, start: int):
    """从 start 处的函数名解析一次调用，返回 (name, args, 右括号位置)。"""
    i = s.index("(", start)
    name = s[start:i]
    depth, args, cur = 1, [], i + 1
    j = i + 1
    while j < len(s) and depth > 0:
        c = s[j]
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                args.append(s[cur:j])
                return name, args, j
        elif c == "," and depth == 1:
            args.append(s[cur:j])
            cur = j + 1
        j += 1
    return name, args, j


def _fmt_num(v: float) -> str:
    return str(int(v)) if v == int(v) else str(v)


def simplify(s: str) -> str:
    """递归化简：常量折叠、Mul/Add/SafeDiv 恒等消除、Neg(Neg(x)) -> x。"""
    s = s.strip()
    if "(" not in s:
        return s
    try:
        name, args, end = _split_call(s, 0)
    except ValueError:
        return s
    if end != len(s) - 1:
        return s
    args = [simplify(a) for a in args]

    if name == "Mul" and len(args) == 2:
        if args[1] == "1":
            return args[0]
        if args[0] == "1":
            return args[1]
        if args[1] == "-1":
            return simplify(f"Neg({args[0]})")
        if args[0] == "-1":
            return simplify(f"Neg({args[1]})")
        if args[0] == "0" or args[1] == "0":
            return "0"
    if name in ("Add", "Sub") and len(args) == 2 and args[1] == "0":
        return args[0]
    if name == "SafeDiv" and len(args) == 2 and args[1] == "1":
        return args[0]
    if name == "Neg":
        if len(args) == 1 and args[0].startswith("Neg("):
            try:
                _, inner, _end = _split_call(args[0], 0)
                if len(inner) == 1:
                    return inner[0]
            except ValueError:
                pass
        if len(args) == 1 and _isnum(args[0]):
            return _fmt_num(-float(args[0]))
    if name in ("Max", "Min") and len(args) == 2 and all(_isnum(a) for a in args):
        a, b = float(args[0]), float(args[1])
        return _fmt_num(max(a, b) if name == "Max" else min(a, b))
    return f"{name}({', '.join(args)})"


# ============================================================
# 4. 适应度共享与相关性分族
# ============================================================

SHARE_SOFT = 0.70        # 超过此相关视为同族
SHARE_HARD = 0.95        # 超过此相关视为复制品（不是变体）
SHARE_PEN_MAX = 8.0      # 变体区间最多扣这么多，允许局部改良
SHARE_PEN_COPY = 25.0    # 复制品区间额外扣分，r=1.0 时总扣分 33
CLEAR_KEEP = 2           # 相关性清理：每个同族最多保留几个（--clear-keep 可覆写）
IMPROVE_MIN = 0.5        # 提升不足 0.5 分不算改进（原 1e-6 等于没阈值）
MAX_RESTART = 3
CORR_SAMPLE_DAYS = 60    # 算相关只取 60 个交易日，够用且快
CLUSTER_THRESH = 0.70


def _std_rank(factor: pd.DataFrame, days, cols) -> np.ndarray:
    """按日截面排名并标准化，非有限值记 0。返回 (n_days, n_stocks)。"""
    sub = factor.reindex(index=days, columns=cols).to_numpy(dtype=float)
    out = np.zeros_like(sub, dtype=float)
    for i in range(sub.shape[0]):
        row = sub[i]
        m = np.isfinite(row)
        if m.sum() < 20:
            continue
        r = pd.Series(row[m]).rank().to_numpy(dtype=float)
        sd = r.std(ddof=0)
        if sd > 0:
            out[i, m] = (r - r.mean()) / sd
    return out


def corr_matrix(mats: list, days) -> np.ndarray:
    """一批因子面板之间的近似截面相关矩阵。"""
    cols = mats[0].columns
    for m in mats[1:]:
        cols = cols.intersection(m.columns)
    Z = np.stack([_std_rank(m, days, cols) for m in mats])
    # 缺失值在 Z 里是 0，直接除以 (天数×股票数) 会系统性低估相关。
    # 正确做法：分母用"两只因子共同有效的格子数"（掩码内积），分子用 Z 的内积。
    M = np.stack([np.isfinite(m.reindex(index=days, columns=cols).to_numpy(dtype=float))
                  for m in mats]).astype(np.float32)
    M[np.all(Z == 0, axis=2)] = 0.0          # 与 Z 保持一致：整行为 0 的天不计入
    num = np.einsum("ids,jds->ij", Z, Z)
    den = np.einsum("ids,jds->ij", M, M)
    C = num / np.maximum(den, 1.0)
    return np.clip(C, -1.0, 1.0)


def share_adjust(scores, mats, days, verbose: bool = False, C=None, pos_of=None) -> np.ndarray:
    """适应度共享：与分数更高的个体同族时降分，逼种群分散探索。

    分段扣分（与平台 0.70 组内扣分线对齐，但不一刀切）：
        0.70 < r <= 0.95   线性 0 → 8 分，允许对好因子做局部改良
        r > 0.95           8 → 33 分，复制品直接压到负分
    一个 24 分、与冠军相关 0.85 的变体只扣 4.8 分，仍有竞争力；
    一个 24 分、与冠军相关 1.00 的复制品扣 33 分，直接出局。
    """
    adj = np.asarray(scores, dtype=float).copy()
    n = len(adj)
    if n < 4:
        return adj
    if C is None or pos_of is None:
        valid = [i for i, m in enumerate(mats) if m is not None]
        if len(valid) < 4:
            return adj
        pos_of = {orig: k for k, orig in enumerate(valid)}
        C = corr_matrix([mats[i] for i in valid], days)
        np.fill_diagonal(C, 0.0)
    if len(pos_of) < 4:
        return adj
    order = [i for i in np.argsort(-adj) if i in pos_of]

    n_pen, worst = 0, 0.0
    for k, i in enumerate(order):
        if k == 0:
            continue
        prev = order[:k]
        rmax = max(abs(float(C[pos_of[i], pos_of[j]])) for j in prev)
        if rmax <= SHARE_SOFT:
            continue
        if rmax <= SHARE_HARD:
            pen = SHARE_PEN_MAX * (rmax - SHARE_SOFT) / (SHARE_HARD - SHARE_SOFT)
        else:
            pen = SHARE_PEN_MAX + SHARE_PEN_COPY * (rmax - SHARE_HARD) / (1.0 - SHARE_HARD)
        adj[i] -= pen
        n_pen += 1
        worst = max(worst, pen)

    if verbose and n_pen:
        dup = int(np.sum(np.abs(np.asarray(scores) - adj - (SHARE_PEN_MAX + SHARE_PEN_COPY)) < 0.01))
        print(f"  [共享] {n_pen}/{n} 个被降分，最大降幅 {worst:.1f}，其中扣满 33 分的复制品 {dup} 个", flush=True)
        top = np.argsort(-np.asarray(adj))[:4]
        print("     adj 前4: " + " ".join(f"{adj[i]:.1f}" for i in top)
              + " | 原始分前4: " + " ".join(f"{np.asarray(scores)[i]:.1f}" for i in top), flush=True)
    return adj


def cluster_by_corr(rows: list, days, thresh: float = CLUSTER_THRESH) -> list:
    """按相关性分族，每族只留分数最高的代表。rows: [(score, raw, plat, mat)]"""
    if not rows:
        return []
    C = corr_matrix([r[3] for r in rows], days)
    np.fill_diagonal(C, 1.0)
    order = sorted(range(len(rows)), key=lambda i: -rows[i][0])
    taken, reps = set(), []
    for i in order:
        if i in taken:
            continue
        reps.append(rows[i])
        for j in range(len(rows)):
            if j not in taken and abs(C[i, j]) > thresh:
                taken.add(j)
    return reps


def run_gp(funcs, fields, pop=60, gens=20, tourn=3,
           p_cx=0.6, p_mut=0.3, seed=0, verbose=True, share_start=None,
           clear_from=2, clear_every=2,
           score_fn=None, quota_every=5):
    """主循环。评分口径由 score_fn 注入（cs 或 ts）。

    每 quota_every 代做一次结构配额：同一骨架的个体数不超过 pop//族数，
    超额的替换成随机新个体，强制种群分散到多个方向。
    """
    evaluate = score_fn or cs_score_expr
    random.seed(seed)
    np.random.seed(seed)

    trees = [make_tree(i, funcs, fields) for i in range(pop)]
    scores = [evaluate(expr_to_platform(str(t))) for t in trees]
    best = max(zip(scores, trees), key=lambda x: x[0])
    no_improve = restarts = 0

    for gen in range(gens):
        sk = {}
        for t in trees:
            k = _skel(expr_to_platform(str(t)))
            sk[k] = sk.get(k, 0) + 1
        if verbose:
            srt = sorted(scores)
            print(f"[gen {gen+1}/{gens}] 最优 {max(scores):7.2f}  中位 {srt[len(srt)//2]:7.2f}  "
                  f"过闸 {sum(1 for x in scores if x > 0):3d}/{pop}  骨架 {len(sk):3d}", flush=True)

        if max(scores) > best[0] + IMPROVE_MIN:
            best = max(zip(scores, trees), key=lambda x: x[0])
            no_improve = 0
        else:
            no_improve += 1

        if no_improve >= 3:
            if restarts >= MAX_RESTART:
                if verbose:
                    print(f"  已重启 {restarts} 次仍无改进，提前终止", flush=True)
                break
            k = max(2, pop * 3 // 10)
            for wi in sorted(range(pop), key=lambda i: scores[i])[:k]:
                trees[wi] = make_tree(random.randint(0, 10 ** 6), funcs, fields)
                scores[wi] = evaluate(expr_to_platform(str(trees[wi])))
            no_improve = 0
            restarts += 1
            if verbose:
                print(f"  [重启 {restarts}/{MAX_RESTART}] 换掉 {k} 个最差个体", flush=True)
            continue

        # ---- 结构配额：同一骨架不许超过 limit 个 ----
        if quota_every and (gen + 1) % quota_every == 0 and len(sk) >= 3:
            limit = max(2, pop // max(3, len(sk)))
            groups = {}
            for i, t in enumerate(trees):
                groups.setdefault(_skel(expr_to_platform(str(t))), []).append(i)
            replaced = 0
            for _, idxs in groups.items():
                if len(idxs) <= limit:
                    continue
                idxs.sort(key=lambda i: -scores[i])
                for wi in idxs[limit:]:
                    trees[wi] = make_tree(random.randint(0, 10 ** 6), funcs, fields)
                    scores[wi] = evaluate(expr_to_platform(str(trees[wi])))
                    replaced += 1
            if verbose and replaced:
                print(f"  [配额] {len(groups)} 个骨架 / 每个上限 {limit}，替换 {replaced} 个超额个体",
                      flush=True)

        # ---- 相关性维护：种群只有 1 个高分 + 一堆等价物时，光靠扣分没用，
        #      必须把等价物换成新基因。所以这里做两件事：
        #      1) 适应度共享（有梯度时起作用）
        #      2) 相关性清理（同族超过 CLEAR_KEEP 个就换成全新随机个体）
        adj = scores
        do_share = gen >= share_start
        do_clear = clear_from and gen >= clear_from and (gen % max(1, clear_every) == 0)
        if do_share or do_clear:
            cache_m, mats = {}, []
            for t in trees:
                e = expr_to_platform(str(t))
                if e not in cache_m:
                    try:
                        cache_m[e] = _sample_matrix(e)
                    except BaseException:
                        cache_m[e] = None
                mats.append(cache_m[e])
            good = [m for m in mats if m is not None]
            days = good[0].index if good else None
            valid_idx = [i for i, m in enumerate(mats) if m is not None]
            C, pos_of = None, None
            if len(valid_idx) >= 4:
                pos_of = {o: k for k, o in enumerate(valid_idx)}
                C = corr_matrix([mats[i] for i in valid_idx], days)
                np.fill_diagonal(C, 0.0)

            if do_share and C is not None:
                adj = share_adjust(scores, mats, days, verbose=verbose, C=C, pos_of=pos_of)

            if do_clear and C is not None:
                reps, cnt, n_new = [], {}, 0
                new_scores = []
                for i in np.argsort(-np.asarray(scores)):
                    i = int(i)
                    if i not in pos_of:
                        continue
                    if not reps:
                        reps.append(i); cnt[i] = 1; continue
                    rmax, best_j = max((abs(float(C[pos_of[i], pos_of[j]])), j) for j in reps)
                    if rmax > SHARE_HARD:
                        cnt[best_j] += 1
                        if cnt[best_j] > CLEAR_KEEP:
                            trees[i] = make_tree(random.randint(0, 10 ** 6), funcs, fields)
                            scores[i] = evaluate(expr_to_platform(str(trees[i])))
                            adj[i] = scores[i]
                            n_new += 1
                            new_scores.append(scores[i])
                            continue
                    else:
                        reps.append(i); cnt[i] = 1
                if verbose and n_new:
                    ok = sum(1 for x in new_scores if x > 0)
                    print(f"  [清理] 替换 {n_new} 个同族复制品（每族保留 {CLEAR_KEEP}），"
                          f"新个体过闸 {ok}/{n_new}，最高 {max(new_scores):.2f}", flush=True)

        offspring = []
        for _ in range(pop):
            contenders = random.sample(range(pop), min(tourn, pop))
            pi = max(contenders, key=lambda i: adj[i])
            parent = trees[pi]
            r = random.random()
            try:
                if r < p_cx:
                    child = parent.crossover(trees[random.choice(contenders)])
                elif r < p_cx + p_mut * 0.4:
                    child = parent.subtree_mutate()
                elif r < p_cx + p_mut * 0.7:
                    child = parent.hoist_mutate()
                elif r < p_cx + p_mut:
                    child = parent.point_mutate()
                else:
                    child = parent.reproduce()
            except Exception:
                child = parent.reproduce()
            offspring.append(child)

        elite_idx, seen = [], set()
        for i in sorted(range(pop), key=lambda i: -adj[i]):
            key = str(trees[i])
            if key in seen:
                continue
            seen.add(key)
            elite_idx.append(i)
            if len(elite_idx) >= max(1, pop // 10):
                break
        for j, ei in enumerate(elite_idx):
            offspring[j] = trees[ei].reproduce()

        trees = offspring
        scores = [evaluate(expr_to_platform(str(t))) for t in trees]

    rows = sorted(zip(scores, trees), key=lambda x: -x[0])[:60]
    out = [(sc, str(t), expr_to_platform(str(t))) for sc, t in rows]
    if not out or best[0] > out[0][0]:
        out.insert(0, (best[0], str(best[1]), expr_to_platform(str(best[1]))))
    return out


if __name__ == "__main__":
    import argparse
    import json
    import re as _re
    import time as _t

    ap = argparse.ArgumentParser()
    ap.add_argument("--share-from", type=int, default=0, help="从第几代启用适应度共享，0=自动(半数)")
    ap.add_argument("--clear-from", type=int, default=2, help="从第几代启用相关性清理，0=关闭")
    ap.add_argument("--clear-every", type=int, default=0, help="每隔几代清理一次，0=自动")
    ap.add_argument("--clear-keep", type=int, default=2, help="每个同族最多保留几个，1=最激进")
    ap.add_argument("--pop", type=int, default=60)
    ap.add_argument("--gens", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--rounds", type=int, default=1, help="连续跑几轮，每轮换种子")
    ap.add_argument("--mode", default="cs", choices=["cs", "ts"],
                    help="cs=截面（唯一可用）；ts 已停用（2026-12-11，旧 IR-only 评分废除）")
    ap.add_argument("--keeper", type=float, default=6.0, help="输出门槛，低于此分不写入结果")
    ap.add_argument("--corr-penalty", type=float, default=0.0,
                    help="与库内最大相关的惩罚系数（0=关闭，建议 0.3~1.0）")
    ap.add_argument("--keep-out", type=int, default=8,
                    help="相关性去重后最多输出多少只候选（默认8，提产能可调大）")
    ap.add_argument("--price-gate", type=float, default=0.70,
                    help="ts 价格族屏蔽阈值：与收盘价时序 |r| 超过此值剔除；0=关闭")
    ap.add_argument("--fields", default="value_quality",
                    help="price/all/no_vol_turn/value/quality/flow/value_quality 或逗号分隔字段")
    args = ap.parse_args()

    FIELD_SETS = {
        "price": ["S_DQ_CLOSE_ADJ", "S_DQ_OPEN_ADJ", "S_DQ_HIGH_ADJ", "S_DQ_LOW_ADJ",
                  "S_DQ_TURNOVER_RATE"],
        "all": ["S_DQ_CLOSE_ADJ", "S_DQ_OPEN_ADJ", "S_DQ_HIGH_ADJ", "S_DQ_LOW_ADJ",
                "S_DQ_VOLUME", "S_DQ_TURNOVER_RATE"],
        "no_vol_turn": ["S_DQ_CLOSE_ADJ", "S_DQ_OPEN_ADJ", "S_DQ_HIGH_ADJ", "S_DQ_LOW_ADJ"],
        "value": ["PB", "PE", "PS", "PCF", "PSTTM", "PCFTTM", "DividendRatioTTM", "PEG"],
        "quality": ["ROE", "ROA", "GrossIncomeRatio", "CurrentRatio",
                    "QuickRatio", "WROE", "ROECut"],
        "flow": ["bigin_num", "midin_num", "smallin_num", "superin_num",
                 "bigin_amt", "midin_amt", "smallin_amt", "superin_amt"],
        "flow2": ["bigin_num", "midin_num", "smallin_num", "superin_num",
                  "bigin_amt", "superin_amt"],
        "hf": ["r_kurt_30min", "r_skew_30min", "ret_last_bar_30min", "tail_mom_d5_30min", "absret_volume_corr_5d_30min", "bns_jump_freq_5d_30min",
               "impact_asym_5d_30min", "ret_ac1_5d_30min", "roll_spread_20d_30min", "rv_close_share_30min",
               "rv_time_dispersion_30min", "sign_flip_rate_5d_30min", "tail_reversal_30min", "trend_r2_30min",
               "variance_ratio4_20d_30min", "vwap_cross_rate_5d_30min", "zero_volume_share_30min", "amihud_5d_30min",
               "clv_vw_30min", "high_low_time_diff_30min", "max_dd_30min", "range_cv_30min",
               "relvol_seasonal20_30min", "rv_z20_30min", "vol_kurt_30min", "vol_of_rv_20_30min",
               "vol_open_d5_30min", "vol_open_share_30min", "vol_pattern_corr20_30min", "wick_asym_30min",
               "parkinson_rv_60min", "parkinson_rv_ratio_60min", "rv_persistence_20_60min", "rvud_60min",
               "rv_ratio_30min_60min", "abn_volume_cv20_60min", "continuous_ret_share_5d_60min", "gain_loss_time_diff_60min",
               "mean_rel_range_60min", "ret_volume_corr_5d_60min"],
        "hf_liq": [
            "amihud_5d_30min", "roll_spread_20d_30min", "zero_volume_share_30min",
            "relvol_seasonal20_30min", "vol_open_share_30min", "vwap_cross_rate_5d_30min",
            "high_low_time_diff_30min", "clv_vw_30min"],
        "hf_liq2": [
            "amihud_5d_30min", "roll_spread_20d_30min",
            "relvol_seasonal20_30min", "vol_open_share_30min", "vwap_cross_rate_5d_30min",
            "high_low_time_diff_30min"],
        "hf_vol": [
            "rv_z20_30min", "variance_ratio4_20d_30min", "vol_of_rv_20_30min",
            "rv_persistence_20_60min", "parkinson_rv_60min", "parkinson_rv_ratio_60min",
            "rvud_60min", "rv_ratio_30min_60min", "rv_time_dispersion_30min"],
        "hf_tail": [
            "r_kurt_30min", "r_skew_30min", "tail_mom_d5_30min",
            "tail_reversal_30min", "wick_asym_30min", "max_dd_30min",
            "range_cv_30min", "max_run_up_30min"],
        "hf_mix": [
            "amihud_5d_30min", "roll_spread_20d_30min", "variance_ratio4_20d_30min",
            "tail_reversal_30min", "sign_flip_rate_5d_30min", "bigin_amt",
            "midin_amt", "superin_num", "PB",
            "PS", "DividendRatioTTM", "ROE",
            "S_DQ_TURNOVER_RATE"],
        "hf_mix2": [
            "amihud_5d_30min", "roll_spread_20d_30min", "variance_ratio4_20d_30min",
            "tail_reversal_30min", "sign_flip_rate_5d_30min",
            "midin_amt", "PB",
            "PS", "DividendRatioTTM", "ROE",
            "S_DQ_TURNOVER_RATE"],
        "hf_cross_liq_tail": [
            "amihud_5d_30min", "roll_spread_20d_30min",
            "vwap_cross_rate_5d_30min", "high_low_time_diff_30min",
            "r_kurt_30min", "r_skew_30min", "max_dd_30min", "range_cv_30min"],
        "hf_cross_vol_flow": [
            "rv_z20_30min", "variance_ratio4_20d_30min",
            "parkinson_rv_60min", "vol_of_rv_20_30min",
            "bigin_amt", "midin_num", "superin_amt", "bigin_num"],
        "hf_cross_tail_flow": [
            "max_dd_30min", "max_run_up_30min",
            "wick_asym_30min", "tail_reversal_30min",
            "bigin_amt", "midin_num", "superin_amt", "midin_amt"],
        "hf_cross_liq_vol": [
            "amihud_5d_30min", "roll_spread_20d_30min",
            "vwap_cross_rate_5d_30min", "high_low_time_diff_30min",
            "rv_z20_30min", "variance_ratio4_20d_30min",
            "parkinson_rv_60min", "vol_of_rv_20_30min"],
        "full": [
            "S_DQ_OPEN", "S_DQ_HIGH", "S_DQ_LOW", "S_DQ_CLOSE", "S_DQ_PRECLOSE", "S_DQ_OPEN_ADJ",
            "S_DQ_HIGH_ADJ", "S_DQ_LOW_ADJ", "S_DQ_CLOSE_ADJ", "S_DQ_PRECLOSE_ADJ", "S_DQ_VOLUME",
            "S_DQ_VOLUME_ADJ", "S_DQ_AMOUNT", "S_DQ_VWAP", "S_DQ_VWAP_ADJ", "S_DQ_TWAP",
            "S_DQ_TWAP_ADJ", "S_DQ_RETURN", "S_DQ_RETURN_ADJ", "S_DQ_TURNOVER_RATE",
            "S_DQ_NEG_MARKET_VALUE", "FloatShare", "superin_amt", "superin_vol", "superin_num",
            "bigin_amt", "bigin_vol", "bigin_num", "midin_amt", "midin_vol", "midin_num",
            "smallin_amt", "smallin_vol", "smallin_num", "superout_amt", "superout_vol",
            "superout_num", "bigout_amt", "bigout_vol", "bigout_num", "midout_amt", "midout_vol",
            "midout_num", "smallout_amt", "smallout_vol", "smallout_num", "mainin_amt",
            "mainin_vol", "mainout_amt", "mainout_vol", "mainnetin_amt", "mainnetin_vol", "PB",
            "PE", "PS", "PCF", "TotalASMV", "NegotiableMV", "ForwardPEHR", "PEG", "PSTTM", "PCFTTM",
            "DividendRatioTTM", "TotalMVToRANDD", "DebtToAssetValue1", "AccountReceivable",
            "AccountsPayable", "BillAccReceivable", "CapitalReserveFund", "CashEquivalents",
            "DeferredTaxAssets", "FixedAssets", "GoodWill", "IntangibleAssets", "Inventories",
            "LongtermEquityInvest", "LongtermLoan", "MinorityInterests", "NotAccountsPayable",
            "RetainedProfit", "SEWithoutMI", "ShortTermLoan", "SurplusReserveFund", "TotalAssets",
            "TotalCurrentAssets", "TotalCurrentLiability", "TotalLiability",
            "TotalNonCurrentAssets", "TotalNonCurrentLiability", "TotalShareholderEquity",
            "DividendInterestPayment", "DividendInterestPayment_q", "DividendInterestPayment_ttm",
            "FixIntanOtherAssetAcquiCash", "FixIntanOtherAssetAcquiCash_q",
            "FixIntanOtherAssetAcquiCash_ttm", "NetFinanceCashFlow", "NetFinanceCashFlow_q",
            "NetFinanceCashFlow_ttm", "NetInvestCashFlow", "NetInvestCashFlow_q",
            "NetInvestCashFlow_ttm", "NetOperateCashFlow", "NetOperateCashFlow_q",
            "NetOperateCashFlow_ttm", "SubtotalOperateCashInflow", "SubtotalOperateCashInflow_q",
            "SubtotalOperateCashInflow_ttm", "SubtotalOperateCashOutflow",
            "SubtotalOperateCashOutflow_q", "SubtotalOperateCashOutflow_ttm", "BasicEPS",
            "CurrentRatio", "GrossIncomeRatio", "OperatingProfitMargin", "QuickRatio", "ROA", "ROE",
            "FinancialExpense", "FinancialExpense_q", "FinancialExpense_ttm", "IncomeTaxCost",
            "IncomeTaxCost_q", "IncomeTaxCost_ttm", "InvestIncome", "InvestIncome_q",
            "InvestIncome_ttm", "MinorityProfit", "MinorityProfit_q", "MinorityProfit_ttm",
            "NPParentCompanyOwners", "NPParentCompanyOwners_q", "NPParentCompanyOwners_ttm",
            "NetProfit", "NetProfit_q", "NetProfit_ttm", "NonoperatingExpense",
            "NonoperatingExpense_q", "NonoperatingExpense_ttm", "NonoperatingIncome",
            "NonoperatingIncome_q", "NonoperatingIncome_ttm", "OperatingCost", "OperatingCost_q",
            "OperatingCost_ttm", "OperatingExpense", "OperatingExpense_q", "OperatingExpense_ttm",
            "OperatingProfit", "OperatingProfit_q", "OperatingProfit_ttm", "OperatingRevenue",
            "OperatingRevenue_q", "OperatingRevenue_ttm", "OperatingTaxSurcharges",
            "OperatingTaxSurcharges_q", "OperatingTaxSurcharges_ttm", "RAndD", "RAndD_q",
            "RAndD_ttm", "TotalAdminExpense", "TotalAdminExpense_q", "TotalAdminExpense_ttm",
            "TotalOperatingCost", "TotalOperatingCost_q", "TotalOperatingCost_ttm",
            "TotalOperatingRevenue", "TotalOperatingRevenue_q", "TotalOperatingRevenue_ttm",
            "TotalProfit", "TotalProfit_q", "TotalProfit_ttm", "DilutedEPS", "EPS",
            "EndPeriodCashEquivalent", "NAPS", "NetProfitCut", "NetProfitCut_q", "NetProfitCut_ttm",
            "NonRecurringProfitLoss", "NonRecurringProfitLoss_q", "NonRecurringProfitLoss_ttm",
            "ROECut", "TotalShares", "WROE", "WROECut", "r_kurt_30min", "r_skew_30min",
            "ret_last_bar_30min", "tail_mom_d5_30min", "absret_volume_corr_5d_30min",
            "bns_jump_freq_5d_30min", "impact_asym_5d_30min", "ret_ac1_5d_30min",
            "roll_spread_20d_30min", "rv_close_share_30min", "rv_time_dispersion_30min",
            "sign_flip_rate_5d_30min", "tail_reversal_30min", "trend_r2_30min",
            "variance_ratio4_20d_30min", "vwap_cross_rate_5d_30min", "zero_volume_share_30min",
            "amihud_5d_30min", "clv_vw_30min", "high_low_time_diff_30min", "max_dd_30min",
            "max_run_up_30min", "range_cv_30min", "relvol_seasonal20_30min", "rv_drawdown_20_30min",
            "rv_peak_time_30min", "rv_z20_30min", "vol_close_share_30min", "vol_kurt_30min",
            "vol_of_rv_20_30min", "vol_open_d5_30min", "vol_open_share_30min",
            "vol_pattern_corr20_30min", "wick_asym_30min", "r_kurt_60min", "r_skew_60min",
            "ret_last_bar_60min", "tail_mom_d5_60min", "absret_volume_corr_5d_60min",
            "bns_jump_freq_5d_60min", "impact_asym_5d_60min", "ret_ac1_5d_60min",
            "roll_spread_20d_60min", "rv_close_share_60min", "rv_time_dispersion_60min",
            "sign_flip_rate_5d_60min", "tail_reversal_60min", "trend_r2_60min",
            "variance_ratio4_20d_60min", "vwap_cross_rate_5d_60min", "zero_volume_share_60min",
            "abn_vol_time_center20_60min", "abn_volume_cv20_60min", "continuous_ret_share_5d_60min",
            "gain_loss_time_diff_60min", "mean_rel_range_60min", "parkinson_rv_60min",
            "parkinson_rv_ratio_60min", "ret_volume_corr_5d_60min", "rv_persistence_20_60min",
            "rvud_60min", "vol_close_share_60min", "rv_ratio_30min_60min"],
        "flow_liq": ["superin_amt", "bigin_amt", "midin_amt", "smallin_amt", "superout_amt", "bigout_amt", "midout_amt", "mainnetin_amt", "bigin_num", "midin_num", "superin_vol", "bigout_num", "midout_num", "superout_vol", "mainout_vol", "mainnetin_vol", "amihud_5d_30min", "S_DQ_AMOUNT", "S_DQ_TURNOVER_RATE", "rv_close_share_30min", "roll_spread_20d_60min", "zero_volume_share_30min", "vol_close_share_60min", "abn_volume_cv20_60min", "S_DQ_HIGH", "S_DQ_LOW", "S_DQ_CLOSE", "S_DQ_VWAP", "S_DQ_TWAP", "S_DQ_RETURN", "TotalASMV", "NegotiableMV", "PS", "PB"],
        "flow_struct": ["superin_amt", "bigin_amt", "midin_amt", "smallin_amt", "superout_amt", "bigout_amt", "midout_amt", "smallout_amt", "mainnetin_amt", "mainin_amt", "mainout_amt", "bigin_num", "midin_num", "bigin_vol", "midin_vol", "superin_vol", "superout_vol", "S_DQ_AMOUNT", "TotalASMV", "NegotiableMV", "S_DQ_VOLUME"],
        "cash_detail": [
            "SubtotalOperateCashInflow", "SubtotalOperateCashOutflow",
            "SubtotalOperateCashInflow_q", "SubtotalOperateCashOutflow_q",
            "SubtotalOperateCashInflow_ttm", "SubtotalOperateCashOutflow_ttm",
            "NetFinanceCashFlow", "NetFinanceCashFlow_q",
            "NetInvestCashFlow", "NetInvestCashFlow_q", "NetInvestCashFlow_ttm",
            "FixIntanOtherAssetAcquiCash", "FixIntanOtherAssetAcquiCash_q",
            "TotalAdminExpense", "TotalAdminExpense_q", "TotalAdminExpense_ttm",
            "FinancialExpense", "FinancialExpense_q", "FinancialExpense_ttm",
            "OperatingExpense", "OperatingExpense_q", "OperatingExpense_ttm",
            "OperatingCost", "OperatingCost_q", "OperatingCost_ttm",
            "TotalOperatingCost", "TotalOperatingCost_q", "TotalOperatingCost_ttm",
            "OperatingTaxSurcharges", "OperatingTaxSurcharges_q",
            "InvestIncome", "InvestIncome_q", "InvestIncome_ttm",
            "NonoperatingIncome", "NonoperatingExpense",
            "NonoperatingIncome_ttm", "NonoperatingExpense_ttm",
            "TotalProfit", "TotalProfit_q", "NPParentCompanyOwners",
            "NPParentCompanyOwners_q", "SurplusReserveFund",
            "TotalNonCurrentAssets", "TotalNonCurrentLiability",
            "TotalCurrentAssets", "LongtermLoan", "ShortTermLoan",
            "CashEquivalents", "DeferredTaxAssets", "MinorityInterests"],
        "hf_cold": [
            "tail_reversal_60min", "r_kurt_60min", "r_skew_60min",
            "trend_r2_60min", "rv_close_share_60min", "rvud_60min",
            "ret_ac1_5d_60min", "ret_volume_corr_5d_60min",
            "impact_asym_5d_60min", "vwap_cross_rate_5d_60min",
            "abn_volume_cv20_60min", "abn_vol_time_center20_60min",
            "mean_rel_range_60min", "gain_loss_time_diff_60min",
            "continuous_ret_share_5d_60min", "zero_volume_share_60min",
            "bns_jump_freq_5d_60min", "sign_flip_rate_5d_60min",
            "rv_time_dispersion_60min", "rv_persistence_20_60min",
            "roll_spread_20d_60min", "variance_ratio4_20d_60min",
            "parkinson_rv_ratio_60min", "tail_mom_d5_30min",
            "vol_kurt_30min", "vol_pattern_corr20_30min",
            "ret_last_bar_30min", "rv_drawdown_20_30min", "r_kurt_30min",
            "vol_open_d5_30min", "absret_volume_corr_5d_30min"],
        "cold_mix2": [
            "S_DQ_HIGH", "S_DQ_LOW", "S_DQ_CLOSE", "S_DQ_RETURN", "S_DQ_TWAP",
            "superin_amt", "bigin_num", "midin_num", "smallin_num",
            "mainout_amt", "mainnetin_amt", "mainnetin_vol", "mainout_vol",
            "TotalShareholderEquity", "NAPS", "BasicEPS", "DilutedEPS",
            "TotalNonCurrentAssets", "TotalCurrentAssets", "TotalProfit",
            "NPParentCompanyOwners", "MinorityProfit", "RetainedProfit",
            "CapitalReserveFund", "SurplusReserveFund",
            "AccountReceivable", "Inventories", "GoodWill", "IntangibleAssets",
            "FixedAssets", "DeferredTaxAssets",
            "PCF", "PCFTTM", "PEG", "ForwardPEHR"],
        "cold_cross": [
            "S_DQ_OPEN", "S_DQ_VWAP", "S_DQ_TWAP", "S_DQ_RETURN",
            "superin_vol", "bigin_vol", "midin_vol", "smallin_vol",
            "superout_vol", "midout_vol", "smallout_vol",
            "midout_num", "smallout_num", "mainnetin_vol", "mainout_vol",
            "AccountReceivable", "Inventories", "GoodWill", "IntangibleAssets",
            "FixedAssets", "LongtermEquityInvest", "CapitalReserveFund",
            "RetainedProfit", "SEWithoutMI", "ShortTermLoan", "LongtermLoan",
            "CashEquivalents", "DeferredTaxAssets",
            "PCF", "PCFTTM", "PEG", "ForwardPEHR"],
        "fin_growth": [
            "OperatingRevenue_q", "OperatingRevenue_ttm",
            "NetProfit_q", "NetProfit_ttm", "NetProfitCut_q", "NetProfitCut_ttm",
            "RAndD_q", "RAndD_ttm", "TotalOperatingRevenue_ttm",
            "ROE", "ROECut", "GrossIncomeRatio", "OperatingProfitMargin",
            "PB", "PS", "PSTTM", "TotalASMV", "DebtToAssetValue1"],
        "flow_main": [
            "mainnetin_amt", "mainnetin_vol", "mainin_amt", "mainin_vol",
            "mainout_amt", "mainout_vol", "bigout_amt", "bigout_vol", "bigout_num",
            "smallout_vol", "midout_vol", "bigin_amt"],
        "cs_cross": [
            "PB", "PS", "PSTTM", "PCFTTM", "DividendRatioTTM",
            "ROE", "ROECut", "GrossIncomeRatio", "OperatingProfitMargin",
            "RAndD_ttm", "NetOperateCashFlow_ttm", "GoodWill",
            "TotalASMV", "NegotiableMV", "DebtToAssetValue1",
            "mainnetin_amt", "bigin_amt", "smallin_amt",
            "S_DQ_TURNOVER_RATE", "amihud_5d_30min"],
        "size_liq": ["NegotiableMV", "TotalASMV", "TotalShares", "FloatShare",
                     "S_DQ_AMOUNT", "S_DQ_VOLUME", "S_DQ_TURNOVER_RATE"],
        "value_quality": ["PB", "PE", "PS", "ROE", "ROA", "GrossIncomeRatio",
                          "WROE", "ROECut", "DividendRatioTTM"],
    }
    FIELDS = FIELD_SETS.get(args.fields) or [x.strip() for x in args.fields.split(",") if x.strip()]
    FUNCS = ["add", "sub", "mul", "div", "neg", "abs", "log", "sign", "max", "min",
             "ts mean", "ts std", "ts max", "ts min", "ts sum", "ts product",
             "ts rank", "ts skew", "ts ema", "ts delta", "ts delay",
             "ts argmax", "ts argmin", "ts corr"]
    assert not (set(FUNCS) & UNSUPPORTED), f"FUNCS 含不支持的算子: {set(FUNCS) & UNSUPPORTED}"

    print(f"评分口径: score_cs 全市场（5026 只）| 自建 100 分卡（IC40/IR40/t20）+ IC/t 硬闸门", flush=True)
    print(f"字段集 {args.fields}: {FIELDS}", flush=True)
    print(f"窗口 2~250, parsimony 0.01, pop {args.pop} x gens {args.gens}", flush=True)
    share_start = args.share_from if args.share_from else max(2, args.gens // 2)
    clear_every = args.clear_every if args.clear_every else (2 if args.pop <= 30 else 3)
    globals()["CLEAR_KEEP"] = max(1, int(args.clear_keep))
    if args.clear_from:
        print(f"相关性清理: 第 {args.clear_from} 代起每 {clear_every} 代一次，每族保留 {args.clear_keep}",
              flush=True)
    print(f"适应度共享: 第 {share_start}/{args.gens} 代起启用（前段自由探索）", flush=True)
    _ACTIVE_FIELDS.clear()
    _ACTIVE_FIELDS.update(FIELDS)
    if args.mode == "ts":
        raise SystemExit(
            "TS 模式暂未启用：score_ts 自建 100 分卡已就绪，但需先小规模试跑验证。"
            "当前请用 --mode cs。")
    SCORE_FN = cs_score_expr if args.mode == "cs" else ts_score_expr
    print(f"模式 {args.mode.upper()}，评分函数 {SCORE_FN.__name__}", flush=True)
    register_fitness()

    results = []
    for _r in range(max(1, args.rounds)):
        if args.rounds > 1:
            print(f"\n{'=' * 96}\n第 {_r + 1}/{args.rounds} 轮  seed={args.seed + _r}\n{'=' * 96}",
                  flush=True)
        results.extend(run_gp(FUNCS, FIELDS, pop=args.pop, gens=args.gens, seed=args.seed + _r,
                              score_fn=SCORE_FN, share_start=share_start,
                              clear_from=args.clear_from, clear_every=clear_every))

    bad = [r for r in results if invalid_ops(r[2]) or ts_on_constant(r[2])]
    if bad:
        print(f"\n[警告] 剔除 {len(bad)} 条非法表达式", flush=True)
        results = [r for r in results if not invalid_ops(r[2]) and not ts_on_constant(r[2])]

    seen, uniq = set(), []
    for r in results:
        if r[2] in seen:
            continue
        seen.add(r[2])
        uniq.append(r)
    results = [r for r in uniq if r[0] > -900]
    passed = [r for r in results if r[0] >= args.keeper]
    print(f"过门槛 {args.keeper} 分: {len(passed)} / {len(results)} 条", flush=True)
    results = passed if passed else results
    if len(results) > 1:
        results = dedup_by_corr(results, thresh=0.70, keep=args.keep_out)

    # 时序模式：与收盘价时序同源（|r|>0.70）的一律剔除。
    # 依据：PB 裸值与收盘价得分 33.25 / 32.97，实质是价格水平族，
    # 实测时序相关：PB 0.829 / PS 0.734 / PB+sign 0.829 / Delta(PB,115) 0.395，
    # 阈值 0.70 两侧间隔一倍以上，不误伤带算子的真时序结构。
    if args.mode == "ts" and results and args.price_gate > 0:
        ref = _sample_matrix("S_DQ_CLOSE_ADJ")
        if ref is not None:
            kept, dropped = [], []
            for r in results:
                m = _sample_matrix(r[2])
                c = abs(_pair_corr_ts(m, ref)) if m is not None else 0.0
                if c > args.price_gate:
                    dropped.append((c, r))
                else:
                    kept.append(r)
            for c, r in dropped:
                print(f"  [价格族屏蔽] |r|={c:.3f}  {r[2][:64]}", flush=True)
            if dropped:
                print(f"  价格族屏蔽: {len(results)} → {len(kept)} 条", flush=True)
            results = kept

    if not results:
        print("\n本次没有有效候选")
        raise SystemExit(0)

    sk_seen, fam = set(), []
    for r in results:
        k = _re.sub(r"\d+", "N", r[2])
        if k in sk_seen:
            continue
        sk_seen.add(k)
        fam.append(r)

    print(f"\n有效 {len(results)} 条，结构去重后 {len(fam)} 个")
    print("=" * 96)
    print(f"{'#':>3s}{'分数':>9s}{'长度':>6s}  平台表达式")
    print("=" * 96)
    for i, (sc, raw, plat) in enumerate(fam[:12], 1):
        print(f"{i:3d}{sc:9.2f}{len(plat):6d}  {plat[:80]}")

    print(f"\n{'=' * 96}\nTop 3 完整表达式\n{'=' * 96}")
    for i, (sc, raw, plat) in enumerate(fam[:3], 1):
        print(f"\n[{i}] {sc:.2f} 分  长度 {len(plat)}")
        print(f"    平台: {plat}")

    if args.out:
        out = str(args.out)
        Path(out).parent.mkdir(parents=True, exist_ok=True)
    else:
        _od = WORK / "结果" / "运行中" / "数据"
        _od.mkdir(parents=True, exist_ok=True)
        out = str(_od / f"GP—{args.mode}—{args.fields}—{_t.strftime('%Y%m%d-%H%M')}.json")
    json.dump({"method": "genetic_programming", "mode": args.mode,
               "scorer": "score_cs" if args.mode == "cs" else "score_ts",
               "universe": "all_market_5026", "fields": FIELDS, "funcs": FUNCS,
               "args": vars(args), "n_expr": len(results), "n_families": len(fam),
               "results": [{"score": round(sc, 2), "len": len(pl), "raw": r, "platform": pl}
                           for sc, r, pl in fam]},
              open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n-> {out}")
