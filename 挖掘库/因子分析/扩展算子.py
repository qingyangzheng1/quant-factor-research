# -*- coding: utf-8 -*-
"""扩展算子：厂商 demo 只给 4 个（Delay/TS_Mean/Sub/SafeDiv），这里补齐主流技术指标所需的算子。

实现方式：往官方 `operators_demo` 的 `_REGISTRY` 里注入（monkey-patch），**不改动官方文件**。
官方 `ops.get_operator` / `ops.has_operator` 读的是同一个 dict，
所以 validator（语法校验）与 executor（执行）会一起认这些新算子。

⚠️ 用途说明：这些算子只在**本地研究**生效。提交到九方平台时，须确认平台全量算子库
是否提供同名算子；未提供的，需改写为平台支持的写法。
"""
from __future__ import annotations

import numpy as np
import polars as pl

SYMBOL_COL = "stock_code"
DATE_COL = "trade_date"
_REGISTERED = False


def _f(x) -> pl.Expr:
    """统一成 Float64 表达式；标量（数字字面量）转成 pl.lit。

    官方 Sub/SafeDiv 直接调 x.cast()，遇到 `SafeDiv(100, X)` 这种标量参数会抛
    AttributeError —— 这就是「引擎不认数字字面量」的真实原因。扩展层重写这几个
    算子以支持标量。
    """
    if isinstance(x, pl.Expr):
        return x.cast(pl.Float64)
    return pl.lit(float(x))


def _over_sym(e: pl.Expr) -> pl.Expr:
    return e.over(SYMBOL_COL)


# ---------------------------------------------------------------- 序列算子
def TS_Std(col: pl.Expr, window: int) -> pl.Expr:
    """滚动标准差（样本，ddof=1）。解锁 BOLL 上下轨、历史波动率。"""
    return _over_sym(_f(col).rolling_std(window, min_samples=1))


def TS_Min(col: pl.Expr, window: int) -> pl.Expr:
    """滚动最小值。解锁 KDJ、Williams %R、CCI。"""
    return _over_sym(_f(col).rolling_min(window, min_samples=1))


def TS_Max(col: pl.Expr, window: int) -> pl.Expr:
    """滚动最大值。解锁 KDJ、Williams %R、CCI。"""
    return _over_sym(_f(col).rolling_max(window, min_samples=1))


def TS_Sum(col: pl.Expr, window: int) -> pl.Expr:
    """滚动求和。"""
    return _over_sym(_f(col).rolling_sum(window, min_samples=1))


def TS_Median(col: pl.Expr, window: int) -> pl.Expr:
    """滚动中位数（对异常值更稳）。"""
    return _over_sym(_f(col).rolling_median(window, min_samples=1))


def EMA(col: pl.Expr, span: int) -> pl.Expr:
    """指数移动平均。解锁 MACD、TRIX、DMA（指数版）。

    注意：ewm 是递归定义，在分组窗口里性能较差，大数据量慎用。
    """
    return _over_sym(_f(col).ewm_mean(span=span, min_samples=1))


def CumSum(col: pl.Expr) -> pl.Expr:
    """组内累积求和。解锁 OBV。"""
    return _over_sym(_f(col).cum_sum())


# ---------------------------------------------------------------- 逐元素算子
def Abs(x: pl.Expr) -> pl.Expr:
    return _f(x).abs()


def Sqrt(x: pl.Expr) -> pl.Expr:
    return _f(x).sqrt()


def Pow(x: pl.Expr, n: float) -> pl.Expr:
    return _f(x).pow(n)


def Log(x: pl.Expr) -> pl.Expr:
    return _f(x).log()


def Sign(x: pl.Expr) -> pl.Expr:
    return _f(x).sign()


def Max(x: pl.Expr, y: pl.Expr) -> pl.Expr:
    """逐元素取大（二元）。注意与 TS_Max 的区别：这个不带窗口。"""
    return pl.max_horizontal(_f(x), _f(y))


def Min(x: pl.Expr, y: pl.Expr) -> pl.Expr:
    return pl.min_horizontal(_f(x), _f(y))


# ---------------------------------------------------------------- 四则运算
def Add(x: pl.Expr, y: pl.Expr) -> pl.Expr:
    return _f(x) + _f(y)


def Mul(x: pl.Expr, y: pl.Expr) -> pl.Expr:
    return _f(x) * _f(y)


def Div(x: pl.Expr, y: pl.Expr) -> pl.Expr:
    """严格除法（与 SafeDiv 不同：分母为 0 时返回 null，不洗成 0）。

    用于中间步骤——把除零显式暴露成 null，便于下游 drop_nulls，
    避免 SafeDiv 的 0 值混进真实取值。
    """
    y = _f(y)
    raw = _f(x) / y
    return pl.when(y.abs() < 1e-10).then(None).otherwise(raw)


def Neg(x: pl.Expr) -> pl.Expr:
    return -_f(x)


# ---------------------------------------------------------------- 复刻聚宽/Alpha101 所需
def TS_Rank(x: pl.Expr, window: int) -> pl.Expr:
    """滚动分位排名（0~1，1 = 窗口内最大）。聚宽 Ts_Rank / Alpha101 rank。"""
    r = _over_sym(_f(x).rolling_rank(window_size=window, min_samples=2))
    return (r - 1.0) / float(max(window - 1, 1))


def TS_Quantile(x: pl.Expr, window: int, q: float) -> pl.Expr:
    """滚动分位数。q=0.5 即滚动中位数。"""
    return _over_sym(_f(x).rolling_quantile(q, interpolation="linear",
                                             window_size=window, min_samples=1))


def TS_Skew(x: pl.Expr, window: int) -> pl.Expr:
    """滚动偏度。"""
    return _over_sym(_f(x).rolling_skew(window_size=window, min_samples=3))


def Corr(x: pl.Expr, y: pl.Expr, window: int) -> pl.Expr:
    """滚动皮尔逊相关（聚宽 Ts_Corr / Alpha101 correlation）。"""
    a, b = _f(x), _f(y)
    n = int(window)
    return pl.rolling_corr(a, b, window_size=n,
                           min_samples=max(2, min(3, n))).over(SYMBOL_COL)


def Cov(x: pl.Expr, y: pl.Expr, window: int) -> pl.Expr:
    """滚动协方差。"""
    a, b = _f(x), _f(y)
    return pl.rolling_cov(a, b, window_size=window, min_samples=3).over(SYMBOL_COL)


def Delta(x: pl.Expr, window: int) -> pl.Expr:
    """差分：x − 前 window 期值（Alpha101 delta）。"""
    e = _f(x)
    return e - e.shift(window).over(SYMBOL_COL)


def DecayLinear(x: pl.Expr, window: int) -> pl.Expr:
    """线性衰减加权均值（越近权重越大）。Alpha101 decay_linear。

    不用 polars 的 `rolling_mean(weights=)`：它在窗口含 null 时会 panic。
    改用 shift 加权求和，null 视为缺失自动跳过。
    """
    n = int(window)
    e = _f(x)
    denom = n * (n + 1) / 2.0
    terms = [(n - k) * e.shift(k) for k in range(n)]
    return _over_sym(pl.sum_horizontal(terms) / denom)


def SignedPow(x: pl.Expr, a) -> pl.Expr:
    """带符号幂：sign(x)·|x|^a（a 可为常数或表达式）。"""
    e = _f(x)
    p = a if isinstance(a, pl.Expr) else pl.lit(float(a))
    return e.sign() * e.abs().pow(p)


def Exp(x: pl.Expr) -> pl.Expr:
    return _f(x).exp()


def Greater(x: pl.Expr, y: pl.Expr) -> pl.Expr:
    """x > y 记 1，否则 0（布尔型因子）。"""
    return (_f(x) > _f(y)).cast(pl.Float64)


def Less(x: pl.Expr, y: pl.Expr) -> pl.Expr:
    return (_f(x) < _f(y)).cast(pl.Float64)


# ---------------------------------------------------------------- 截面算子
def Rank(x: pl.Expr) -> pl.Expr:
    """当日全市场排名（0~1 分位）。这是真正的截面算子。

    与所有逐股票算子不同：它按 trade_date 分组而非 stock_code，
    因此计算「当天该因子在全市场的相对位置」。
    ⚠️ 使用前提：输入数据必须已按 (stock_code, trade_date) 排好序且覆盖全市场。
    """
    return _f(x).rank(method="average").over(DATE_COL)


def ZScore(x: pl.Expr) -> pl.Expr:
    """当日截面标准化：(x − 当日均值) / 当日标准差。"""
    e = _f(x)
    m = e.mean().over(DATE_COL)
    s = e.std().over(DATE_COL)
    return pl.when(s.abs() < 1e-10).then(None).otherwise((e - m) / s)


def Scale(x: pl.Expr, a: float = 1.0) -> pl.Expr:
    """当日截面缩放：x / Σ|x| × a。Alpha101 scale。"""
    e = _f(x)
    s = e.abs().sum().over(DATE_COL)
    return pl.when((s.is_null()) | (s.abs() < 1e-10)).then(None).otherwise(e / s * float(a))


def XS_Mean(x: pl.Expr) -> pl.Expr:
    """当日截面均值。"""
    return _f(x).mean().over(DATE_COL)


def XS_Std(x: pl.Expr) -> pl.Expr:
    """当日截面标准差。"""
    return _f(x).std().over(DATE_COL)


def XS_Sum(x: pl.Expr) -> pl.Expr:
    """当日截面求和。"""
    return _f(x).sum().over(DATE_COL)


# ---------------------------------------------------------------- 新算子（队员提交版）
# 来源：本队补充的算子定义
# 语义与队员实现完全一致（逐股票滚动、只用当前及历史行）。
def _sliding_windows(series: pl.Series, window: int):
    """返回 (输出数组, 窗口矩阵)。窗口矩阵形状 (有效窗口数, window)。"""
    v = series.cast(pl.Float64).to_numpy()
    out = np.full(len(v), np.nan, dtype=np.float64)
    n = int(window)
    if len(v) < n:
        return out, np.empty((0, n), dtype=np.float64)
    return out, np.lib.stride_tricks.sliding_window_view(v, n)


def _perm_entropy_series(series: pl.Series, window: int) -> pl.Series:
    """滚动 3 阶排列熵：窗口内相邻三期排序模式（6 种）的分布熵，归一化到 [0,1]。"""
    out, w = _sliding_windows(series, window)
    if w.size == 0:
        return pl.Series(series.name, out, dtype=pl.Float64)
    valid = np.isfinite(w).all(axis=1)
    vw = w[valid]
    pats = np.argsort(np.lib.stride_tricks.sliding_window_view(vw, 3, axis=1),
                      axis=2, kind="stable")
    codes = pats[:, :, 0] * 9 + pats[:, :, 1] * 3 + pats[:, :, 2]
    canon = np.asarray([5, 7, 11, 15, 19, 21])
    counts = np.stack([np.sum(codes == c, axis=1) for c in canon],
                      axis=1).astype(np.float64)
    p = counts / counts.sum(axis=1, keepdims=True)
    ent = -np.sum(np.where(p > 0, p * np.log(np.maximum(p, 1e-12)), 0.0), axis=1)
    ent /= np.log(6.0)
    out[np.flatnonzero(valid) + int(window) - 1] = ent
    return pl.Series(series.name, out, dtype=pl.Float64)


def _theil_sen_series(series: pl.Series, window: int) -> pl.Series:
    """滚动 Theil-Sen 斜率：窗口内所有两两点对斜率的中位数。"""
    out, w = _sliding_windows(series, window)
    if w.size == 0:
        return pl.Series(series.name, out, dtype=pl.Float64)
    valid = np.isfinite(w).all(axis=1)
    left, right = np.triu_indices(int(window), k=1)
    slopes = (w[:, right] - w[:, left]) / (right - left)
    vals = np.median(slopes, axis=1)
    out[np.flatnonzero(valid) + int(window) - 1] = vals[valid]
    return pl.Series(series.name, out, dtype=pl.Float64)


def TS_PermutationEntropy(x: pl.Expr, window: int) -> pl.Expr:
    """滚动排列熵（逐股票）。低=路径有序易预测，高=排序模式分散噪声大。"""
    n = int(window)
    return _over_sym(_f(x).map_batches(
        lambda s: _perm_entropy_series(s, n), return_dtype=pl.Float64))


def TS_TheilSenSlope(x: pl.Expr, window: int) -> pl.Expr:
    """滚动 Theil-Sen 稳健斜率（逐股票）。中位数斜率，不被单点跳空主导。"""
    n = int(window)
    return _over_sym(_f(x).map_batches(
        lambda s: _theil_sen_series(s, n), return_dtype=pl.Float64))


# ---------------- 第二批（组合因子补充算子） ----------------
def _rolling_hill_tail_series(series: pl.Series, window: int) -> pl.Series:
    """滚动 Hill 尾部指数：取绝对值最大的 10%，用平均对数距离估计。"""
    out, w = _sliding_windows(series, window)
    if w.size == 0:
        return pl.Series(series.name, out, dtype=pl.Float64)
    valid = np.isfinite(w).all(axis=1)
    mags = np.sort(np.abs(w), axis=1)
    tail_count = max(3, int(np.ceil(0.10 * int(window))))
    tail = mags[:, -tail_count:]
    thr = tail[:, :1]
    mean_log = np.mean(np.log(tail / np.maximum(thr, 1e-12) + 1e-12), axis=1)
    vals = 1.0 / (mean_log + 1e-12)
    vals[thr[:, 0] < 1e-12] = 0.0
    out[np.flatnonzero(valid) + int(window) - 1] = vals[valid]
    return pl.Series(series.name, out, dtype=pl.Float64)


def _rolling_cusum_peak_series(series: pl.Series, window: int) -> pl.Series:
    """滚动 CUSUM 峰值：窗口内标准化后累计偏离的最大绝对值 ÷ √window。"""
    out, w = _sliding_windows(series, window)
    if w.size == 0:
        return pl.Series(series.name, out, dtype=pl.Float64)
    valid = np.isfinite(w).all(axis=1)
    centered = w - w.mean(axis=1, keepdims=True)
    scale = centered.std(axis=1, keepdims=True)
    z = centered / np.maximum(scale, 1e-12)
    cum = np.cumsum(z, axis=1)
    vals = np.max(np.abs(cum), axis=1) / np.sqrt(int(window))
    vals[scale[:, 0] < 1e-12] = 0.0
    out[np.flatnonzero(valid) + int(window) - 1] = vals[valid]
    return pl.Series(series.name, out, dtype=pl.Float64)


def _rolling_wavelet_detail_series(series: pl.Series, window: int) -> pl.Series:
    """一层 Haar 小波：细节能量占总能量的比例。"""
    out, w = _sliding_windows(series, window)
    if w.size == 0:
        return pl.Series(series.name, out, dtype=pl.Float64)
    valid = np.isfinite(w).all(axis=1)
    usable = w[:, -2 * (int(window) // 2):]
    paired = usable.reshape(len(usable), -1, 2)
    detail = (paired[:, :, 0] - paired[:, :, 1]) / np.sqrt(2.0)
    total = np.sum((usable - usable.mean(axis=1, keepdims=True)) ** 2, axis=1)
    d_energy = np.sum(detail ** 2, axis=1)
    vals = np.zeros(len(w), dtype=np.float64)
    nz = total >= 1e-12
    vals[nz] = d_energy[nz] / total[nz]
    out[np.flatnonzero(valid) + int(window) - 1] = vals[valid]
    return pl.Series(series.name, out, dtype=pl.Float64)


def TS_BowleySkew(x: pl.Expr, window: int) -> pl.Expr:
    """滚动 Bowley 偏度（10/50/90 分位）：(Q90+Q10−2·Q50)/(Q90−Q10)。"""
    n = int(window)
    e = _f(x)
    lo = e.rolling_quantile(0.10, window_size=n, interpolation="linear", min_samples=n)
    md = e.rolling_quantile(0.50, window_size=n, interpolation="linear", min_samples=n)
    hi = e.rolling_quantile(0.90, window_size=n, interpolation="linear", min_samples=n)
    den = hi - lo
    return _over_sym(pl.when(den.abs() < 1e-12).then(0.0)
                     .otherwise((hi + lo - 2.0 * md) / den))


def TS_HillTailIndex(x: pl.Expr, window: int) -> pl.Expr:
    """滚动 Hill 尾部指数（逐股票）；高=尾部薄，低=极端事件集中。"""
    n = int(window)
    return _over_sym(_f(x).map_batches(
        lambda s: _rolling_hill_tail_series(s, n), return_dtype=pl.Float64))


def TS_CUSUMPeak(x: pl.Expr, window: int) -> pl.Expr:
    """滚动 CUSUM 偏离峰值（逐股票）；高=偏离持续累积。"""
    n = int(window)
    return _over_sym(_f(x).map_batches(
        lambda s: _rolling_cusum_peak_series(s, n), return_dtype=pl.Float64))


def TS_WaveletDetailEnergyRatio(x: pl.Expr, window: int) -> pl.Expr:
    """滚动 Haar 小波细节能量占比（逐股票）；高=高频冲击主导。"""
    n = int(window)
    return _over_sym(_f(x).map_batches(
        lambda s: _rolling_wavelet_detail_series(s, n), return_dtype=pl.Float64))


def SignedLogChange(x: pl.Expr, period: int) -> pl.Expr:
    """保号对数变化：sign(x)·log1p(|x|) 的 period 期差分。"""
    e = _f(x)
    sl = e.sign() * e.abs().log1p()
    prev = (e.shift(int(period)).sign() * e.shift(int(period)).abs().log1p()).over(SYMBOL_COL)
    return sl - prev


def GT(x: pl.Expr, y: pl.Expr) -> pl.Expr:
    """x > y 记 1，否则 0（与 Greater 同义，九方平台命名）。"""
    return (_f(x) > _f(y)).cast(pl.Float64)


def IF(cond: pl.Expr, when_true: pl.Expr, when_false: pl.Expr) -> pl.Expr:
    """三支条件：cond 非 0 取 when_true，否则取 when_false。"""
    return pl.when(_f(cond) != 0.0).then(_f(when_true)).otherwise(_f(when_false))


# ---------------------------------------------------------------- 注册
def SafeDiv(x, y) -> pl.Expr:
    """安全除（支持标量参数）：分母 0/null/非有限 → 0。语义与官方一致。"""
    x, y = _f(x), _f(y)
    raw = x / y
    out = pl.when(y.is_null() | (y.abs() < 1e-10)).then(pl.lit(0.0)).otherwise(raw)
    return pl.when(out.is_null() | ~out.is_finite()).then(pl.lit(0.0)).otherwise(out)


def Sub(x, y) -> pl.Expr:
    """减法（支持标量参数）。"""
    return _f(x) - _f(y)


# ---------------------------------------------------------------- Alpha101 补齐
INDUSTRY_COL = "SW_INDUSTRY"


def CS_Rank(x) -> pl.Expr:
    """截面分位排名 0~1（Alpha101 的 rank）。与 Rank（1~N）区别：量纲归一。"""
    e = _f(x)
    r = e.rank(method="average").over(DATE_COL)
    n = e.count().over(DATE_COL)
    return pl.when(n <= 1).then(pl.lit(0.5)).otherwise((r - 1.0) / (n - 1.0))


def GE(x, y) -> pl.Expr:
    """x >= y → 1.0，否则 0.0。"""
    return (_f(x) >= _f(y)).cast(pl.Float64)


def LE(x, y) -> pl.Expr:
    """x <= y → 1.0，否则 0.0。"""
    return (_f(x) <= _f(y)).cast(pl.Float64)


def EQ(x, y) -> pl.Expr:
    """x == y → 1.0，否则 0.0。"""
    return (_f(x) == _f(y)).cast(pl.Float64)


def NE(x, y) -> pl.Expr:
    """x != y → 1.0，否则 0.0。"""
    return (_f(x) != _f(y)).cast(pl.Float64)


def AND(x, y) -> pl.Expr:
    """逻辑与（非零视为真）。"""
    return ((_f(x) > 0) & (_f(y) > 0)).cast(pl.Float64)


def OR(x, y) -> pl.Expr:
    """逻辑或（非零视为真）。"""
    return ((_f(x) > 0) | (_f(y) > 0)).cast(pl.Float64)


def _rolling_np(col, window, fn) -> pl.Expr:
    n = int(window)
    return _over_sym(_f(col).map_batches(
        lambda s: fn(s.to_numpy(), n), return_dtype=pl.Float64))


def _prod_win(a, n):
    a = np.asarray(a, dtype=float)
    out = np.full(a.shape, np.nan)
    if a.size >= n:
        w = np.lib.stride_tricks.sliding_window_view(a, n)
        with np.errstate(invalid="ignore"):
            out[n - 1:] = w.prod(axis=1)
    return out


def _argmax_win(a, n):
    a = np.asarray(a, dtype=float)
    out = np.full(a.shape, np.nan)
    if a.size >= n:
        w = np.lib.stride_tricks.sliding_window_view(a, n)
        x = np.where(np.isnan(w), -np.inf, w)
        idx = x.argmax(axis=1).astype(float) + 1.0
        idx[np.isnan(w).all(axis=1)] = np.nan
        out[n - 1:] = idx
    return out


def _argmin_win(a, n):
    a = np.asarray(a, dtype=float)
    out = np.full(a.shape, np.nan)
    if a.size >= n:
        w = np.lib.stride_tricks.sliding_window_view(a, n)
        x = np.where(np.isnan(w), np.inf, w)
        idx = x.argmin(axis=1).astype(float) + 1.0
        idx[np.isnan(w).all(axis=1)] = np.nan
        out[n - 1:] = idx
    return out


def TS_Product(x, window) -> pl.Expr:
    """滚动连乘（Alpha101 的 product）。"""
    return _rolling_np(x, window, _prod_win)


def TS_ArgMax(x, window) -> pl.Expr:
    """滚动窗口内最大值的位置（从窗口最左端起算 1~d）。"""
    return _rolling_np(x, window, _argmax_win)


def TS_ArgMin(x, window) -> pl.Expr:
    """滚动窗口内最小值的位置（从窗口最左端起算 1~d）。"""
    return _rolling_np(x, window, _argmin_win)


def Adv(window) -> pl.Expr:
    """Alpha101 的 adv{d}：d 日平均成交额。"""
    n = int(window)
    return _over_sym(pl.col("S_DQ_AMOUNT").cast(pl.Float64).rolling_mean(n, min_samples=1))


def IndNeutralize(x) -> pl.Expr:
    """行业中性化：减去当日同行业均值（申万一级）。"""
    e = _f(x)
    return e - e.mean().over([DATE_COL, INDUSTRY_COL])


# 这些名字官方已注册，需要覆盖（官方版不支持标量参数）
_OVERRIDE = {"SafeDiv", "Sub"}

_OPS = {
    "SafeDiv": SafeDiv, "Sub": Sub,
    "TS_Std": TS_Std, "TS_Min": TS_Min, "TS_Max": TS_Max, "TS_Sum": TS_Sum,
    "TS_Median": TS_Median, "EMA": EMA, "CumSum": CumSum,
    "Abs": Abs, "Sqrt": Sqrt, "Pow": Pow, "Log": Log, "Sign": Sign,
    "Max": Max, "Min": Min,
    "Add": Add, "Mul": Mul, "Div": Div, "Neg": Neg,
    "Rank": Rank, "ZScore": ZScore,
    # ── 复刻聚宽 / Alpha101 补齐 ──
    "TS_Rank": TS_Rank, "TS_Quantile": TS_Quantile, "TS_Skew": TS_Skew,
    "Corr": Corr, "Cov": Cov, "Delta": Delta, "DecayLinear": DecayLinear,
    "SignedPow": SignedPow, "Exp": Exp, "Greater": Greater, "Less": Less,
    "Scale": Scale, "XS_Mean": XS_Mean, "XS_Std": XS_Std, "XS_Sum": XS_Sum,
    # ── Alpha101 补齐（rank 分位 / 布尔 / 滚动连乘与位置 / 行业中性）──
    "CS_Rank": CS_Rank, "GE": GE, "LE": LE, "EQ": EQ, "NE": NE,
    "AND": AND, "OR": OR,
    "TS_Product": TS_Product, "TS_ArgMax": TS_ArgMax, "TS_ArgMin": TS_ArgMin,
    "Adv": Adv, "IndNeutralize": IndNeutralize,
    # ── 平台全量算子库别名（九方平台 operator 命名，本地研究等价实现）──
    # LT(x, y) = x < y → 1，否则 0（逐元素布尔，等价于 Less）
    "LT": Less,
    # TS_Corr(x, y, w) = 滚动皮尔逊相关（等价于 Corr）
    "TS_Corr": Corr,
    # ── 本队补充的新算子 ──
    "TS_PermutationEntropy": TS_PermutationEntropy,
    "TS_TheilSenSlope": TS_TheilSenSlope,
    "TS_BowleySkew": TS_BowleySkew,
    "TS_HillTailIndex": TS_HillTailIndex,
    "TS_CUSUMPeak": TS_CUSUMPeak,
    "TS_WaveletDetailEnergyRatio": TS_WaveletDetailEnergyRatio,
    "SignedLogChange": SignedLogChange,
    "GT": GT,
    "IF": IF,
}


def register_all(verbose: bool = False) -> list[str]:
    """把所有扩展算子注入官方注册表（幂等）。返回本次新增的名称。"""
    global _REGISTERED
    if _REGISTERED:
        return []
    # 保证官方引擎目录在 sys.path 里——否则换一台机器（或没先跑过 run_engine 时）
    # `import operators_demo` 会直接 ModuleNotFoundError。
    import sys
    from pathlib import Path
    engine = Path(__file__).resolve().parent.parent.parent / "数据资料" / "代码引擎"
    if engine.is_dir() and str(engine) not in sys.path:
        sys.path.insert(0, str(engine))
    import operators_demo as od

    reg = od._REGISTRY
    docs = od._DOCS
    added = []
    for name, fn in _OPS.items():
        if name in reg and name not in _OVERRIDE:
            continue
        reg[name] = fn
        docs[name] = (fn.__doc__ or "").strip().splitlines()[0] if fn.__doc__ else ""
        added.append(name)
    _REGISTERED = True
    if verbose:
        print(f"扩展算子已注入 {len(added)} 个: {', '.join(added)}")
    return added


def list_all() -> list[str]:
    """列出注入后引擎可用的全部算子。"""
    import operators_demo as od
    register_all()
    return sorted(od._REGISTRY)
