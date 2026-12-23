#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""因子分析底层库 common.py
================================

两部分职责：
1. **数据层**（原 `factor_eval.py` 的加载 / 引擎 / 过滤 / IC / 中性化能力，原样并入）
2. **上下文层**：`prepare()` 把「因子公式」一次性变成所有测试模块都能吃的 Context

各 `test_*.py` 只负责自己的那项指标，不再各自重复取数。

口径固定为九方规则：全市场 + 市值≥25亿 + 股价≥5 + 剔停牌，
区间 2022-01-01~2026-08-31。`mv_filter=False` 仅供 A/B 比对。

用法（在 截面因子/ 或 时序因子/ 的脚本里）
------------------------------------------
    import sys; sys.path.insert(0, "../因子分析")
    from common import prepare, rank_ic, ic_stats
    ctx = prepare(name="ret20_adj", expression="...", factor_type="cs")
"""
from __future__ import annotations

import datetime as dt
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import polars as pl

# ================================================================
# 路径
# ================================================================
BASE = Path(__file__).resolve().parent          # 因子分析/
ROOT = BASE.parent.parent                       # 量化研究/
DATA_DIR = ROOT / "数据资料" / "原始数据"
ENGINE_DIR = ROOT / "数据资料" / "代码引擎"

MARKET_DAILY = DATA_DIR / "market_daily_a_share.parquet"
MONEYFLOW = DATA_DIR / "market_moneyflow_a_share.parquet"
VALUATION = DATA_DIR / "valuation_daily_a_share.parquet"
FUNDAMENTAL = DATA_DIR / "fundamental_daily_a_share.parquet"
INDUSTRY = DATA_DIR / "industry_membership_a_share.parquet"
HF2LF = DATA_DIR / "hf2lf_daily" / "hf2lf_daily_a_share.parquet"

# 五张数据表。注意**连接键不统一**（官方原始命名），load_panel 会自动归一：
#   name, path, 日期列, 股票列, 是否必需
DATA_TABLES = [
    ("market_daily", MARKET_DAILY, "trade_date", "stock_code", True),
    ("moneyflow", MONEYFLOW, "trade_date", "stockcode", False),   # 无下划线
    ("valuation", VALUATION, "TradingDay", "stock_code", False),   # 日期列名不同
    ("fundamental", FUNDAMENTAL, "trade_date", "stock_code", False),
    ("hf2lf_daily", HF2LF, "trade_date", "stock_code", False),   # 30/60 分钟高频衍生 63 特征
]

# 过滤与收益标签必需的行情列：无论公式是否引用都要读进来
BASE_COLS = ["S_DQ_CLOSE", "S_DQ_VOLUME", "S_DQ_NEG_MARKET_VALUE", "S_DQ_CLOSE_ADJ"]

_KEY_ALIASES = {"stock_code", "stockcode", "trade_date", "TradingDay", "market"}

_SCHEMA_CACHE: dict[str, list[str]] = {}

# 结果目录：与因子放在同一个工作区文件夹下
FACTOR_ROOT = ROOT / "因子库"
FACTOR_DIRS = {"cs": FACTOR_ROOT / "截面因子", "ts": FACTOR_ROOT / "时序因子"}

TRADING_DAYS_PER_YEAR = 252

# 九方规则默认口径
START = "2022-01-01"
END = "2026-08-31"
# 🔴 持有期 = 1：规则 1.3「Rank IC ＝ T 日因子截面排名与 T+1 收益截面排名的 Spearman 相关」
# 同时决定两件事（见 rebalance_days：days[::holding]）：
#   ① 收益窗口 = 1 个交易日（次日收益）  ② 观测间隔 = 1 个交易日（每天一个截面）
# 两者必须相等，否则窗口重叠会让 t 值虚高。
HOLDING = 1
GROUPS = 5
# 预计算收益窗口（供 IC 衰减曲线与买入信号衰减使用；主持有期由 HOLDING 决定）
HORIZONS = (1, 2, 3, 5, 10, 20)
DEFAULT_WARMUP = 60      # 向前多加载的自然日

# 因子计算需要的原始列（None = 读全部，保证表达式能引用任何字段）
NEEDED_COLS = None


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ================================================================
# 数据层（由原 factor_eval.py 并入，计算逻辑未改动）
# ================================================================
# ================================================================
# 因子理论来源：拆成 5 个字段
# ================================================================
# `--theory` 仍按 ①~⑤ 五段解析；只有 source / model / formula 写进 meta.json，
# direction 与 caveat 属于结论，留给 report（第 1 节方向判定、第 7 节成本）。
THEORY_KEYS = ("source", "model", "formula", "direction", "caveat")
_THEORY_MARKS = ("①", "②", "③", "④", "⑤")

# meta.json 的必填字段（prepare() 写盘的 schema；direction/caveat 属报告结论，不入库）
META_FIELDS = ("formula", "formula_text", "theory_source", "model", "explain")


def split_theory(text: str) -> dict:
    """把「①理论…②模型…③公式…④方向…⑤注意…」拆成五个字段。

    没有 ①②③④⑤ 标记时，整段放进 source（其余为空），保证 schema 不变。
    """
    out = {k: "" for k in THEORY_KEYS}
    text = (text or "").strip()
    if not text:
        return out
    pos = [(text.find(mk), k) for mk, k in zip(_THEORY_MARKS, THEORY_KEYS)]
    pos = [(i, k) for i, k in pos if i >= 0]
    if not pos:
        out["source"] = text
        return out
    pos.sort()
    for n, (i, k) in enumerate(pos):
        end = pos[n + 1][0] if n + 1 < len(pos) else len(text)
        seg = text[i:end]
        seg = re.sub(r"^[①②③④⑤]\s*[^：:]{0,12}[：:]\s*", "", seg)
        out[k] = seg.strip()
    return out


def theory_of(meta: dict) -> dict:
    """从 meta 读取理论五要素（兼容旧 schema：theory_* 键名 / 单字段 theory）。"""
    tp = {k: meta.get(f"theory_{k}", "") or "" for k in THEORY_KEYS}
    # 新 schema：formula_text / theory_source / explain
    tp["formula"] = tp["formula"] or str(meta.get("formula_text") or "")
    tp["source"] = tp["source"] or str(meta.get("theory_source") or "")
    tp["model"] = tp["model"] or str(meta.get("explain") or "")
    if not any(tp.values()) and meta.get("theory"):
        tp = split_theory(meta["theory"])
    return tp


# ---------------------------------------------------------------- 因子代码
# meta.json 不再存 code；提交 formulas.json 时以因子名作为 key。


# ================================================================
# 绘图环境
# ================================================================
def setup_matplotlib() -> None:
    """统一 matplotlib：中文字体 + 负号正常显示。

    因子名是中文（如「资金流类—机构散户背离」），图标题里会带上它；
    matplotlib 默认字体 DejaVu Sans 没有中文字形，会渲染成方框。
    这里把常用中文字体排到前面，并关闭 unicode 负号（中文字体缺少 U+2212）。
    由 prepare() 自动调用，任何入口跑分析都能生效。
    """
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["font.sans-serif"] = [
        "Microsoft YaHei", "SimHei", "SimSun",
        "Noto Sans CJK SC", "PingFang SC", "DejaVu Sans",
    ]
    matplotlib.rcParams["axes.unicode_minus"] = False


# ================================================================
# 数据层：四表合并
# ================================================================
def table_schema(name: str) -> list[str]:
    """某张表的列名（带缓存）。"""
    if name not in _SCHEMA_CACHE:
        path = next(p for n, p, *_ in DATA_TABLES if n == name)
        _SCHEMA_CACHE[name] = list(pl.read_parquet_schema(path))
    return _SCHEMA_CACHE[name]


def all_fields() -> set[str]:
    """四张表加起来的全部可用字段名。"""
    return {c for n, *_ in DATA_TABLES for c in table_schema(n)}


def available_fields() -> dict[str, list[str]]:
    """按表分组的可写字段（去掉键列与 market 标签），供设计因子时查名。"""
    return {n: [c for c in table_schema(n) if c not in _KEY_ALIASES]
            for n, *_ in DATA_TABLES}


def find_meta(name: str,
              factor_type: str | None = None) -> tuple[dict | None, Path | None]:
    """按因子名查找已存在的 meta.json（递归，兼容嵌套目录）。

    打分排序：类型匹配 +4、目录名 == 因子名 +2、有 report.md +1。
    类型优先是为了让 cs 与 ts 的同名因子（如都叫「动量类—20日反转」）各取各的。
    """
    cands: list[tuple[int, dict, Path]] = []
    for d in FACTOR_DIRS.values():
        if not d.is_dir():
            continue
        for meta in d.rglob("meta.json"):
            if "charts" in meta.parts:
                continue
            try:
                m = json.loads(meta.read_text(encoding="utf-8"))
            except Exception:
                continue
            if m.get("name") != name:
                continue
            score = 0
            if factor_type and m.get("type") == factor_type:
                score += 4
            if meta.parent.name == name:
                score += 2
            if (meta.parent / "report.md").is_file():
                score += 1
            cands.append((score, m, meta.parent))
    if not cands:
        return None, None
    cands.sort(key=lambda t: -t[0])
    return cands[0][1], cands[0][2]


def extract_fields(expression: str) -> set[str]:
    """从公式里抽出字段名。

    规则：**后面不跟 "(" 的标识符就是字段**，跟 "(" 的是算子/函数。
    所以 `SafeDiv(Sub(S_DQ_CLOSE, Delay(S_DQ_CLOSE, 20)), X)` 抽出
    {S_DQ_CLOSE, X}，`Delay/Sub/SafeDiv` 不会被当成字段。
    """
    return {m.group(1) for m in re.finditer(r"([A-Za-z_]\w*)\s*(\()?", expression)
            if not m.group(2)}


def load_panel(start: str | None, end: str | None,
               expression: str | None = None,
               extra_fields: set[str] | None = None,
               quiet: bool = False) -> pl.DataFrame:
    """按需加载并合并四张表，键统一为 (stock_code, trade_date)。

    **只读取公式引用到的列**——四张表合计 195 列，全量合并会吃掉好几 GB；
    按需裁剪后，一个只用量价字段的因子仍只读 24 列。

    无论公式是否引用，`BASE_COLS`（收盘价/成交量/流通市值/后复权收盘）
    永远会读，因为股票池过滤和未来收益标签要用。
    """
    fields = set(BASE_COLS)
    if expression:
        fields |= extract_fields(expression)
    if extra_fields:
        fields |= set(extra_fields)

    known = all_fields()
    unknown = sorted(f for f in fields if f not in known)
    if unknown:
        hint = "\n".join(f"  {n}: {', '.join(v[:12])} ..."
                         for n, v in available_fields().items())
        raise ValueError(
            f"公式引用了数据里不存在的字段: {unknown}\n"
            f"可写字段（按表）:\n{hint}")

    base: pl.DataFrame | None = None
    used: list[str] = []
    for name, path, dcol, ccol, required in DATA_TABLES:
        schema = set(table_schema(name))
        cols = [f for f in fields if f in schema and f not in (ccol, dcol)]
        if not required and not cols:
            continue                      # 这张表一个字段都没用到 → 跳过
        lf = pl.scan_parquet(path).select([ccol, dcol] + sorted(cols))
        if start:
            lf = lf.filter(pl.col(dcol) >= pl.lit(start).str.to_date())
        if end:
            lf = lf.filter(pl.col(dcol) <= pl.lit(end).str.to_date())
        df = lf.collect()
        ren = {}
        if ccol != "stock_code":
            ren[ccol] = "stock_code"
        if dcol != "trade_date":
            ren[dcol] = "trade_date"
        if ren:
            df = df.rename(ren)
        used.append(f"{name}({df.width}列)")
        if base is None:
            base = df
        else:
            base = base.join(df, on=["stock_code", "trade_date"], how="left")
            del df

    if base is None or base.height == 0:
        raise RuntimeError("数据为空，请检查日期区间")

    # 左连接不保证行序，而 Delay/TS_Mean 依赖组内时间先后 → 必须重排
    base = base.sort(["stock_code", "trade_date"])
    if not quiet:
        log(f"面板: {', '.join(used)} → {base.height:,} 行 x {base.width} 列")
    return base


def load_market_daily(start: str | None, end: str | None) -> pl.DataFrame:
    """只读日行情（兼容旧调用：相关性工具等只想看行情的场景）。"""
    lf = pl.scan_parquet(MARKET_DAILY)
    if NEEDED_COLS:
        lf = lf.select(NEEDED_COLS)
    if start:
        lf = lf.filter(pl.col("trade_date") >= pl.lit(start).str.to_date())
    if end:
        lf = lf.filter(pl.col("trade_date") <= pl.lit(end).str.to_date())
    df = lf.collect()
    log(f"日行情读入: {df.height:,} 行 x {df.width} 列")
    return df.sort(["stock_code", "trade_date"])


def run_engine(df: pl.DataFrame, name: str, expression: str,
               keep_source: bool = True) -> pl.DataFrame:
    """调官方引擎计算因子值（只读引擎代码，sys.path 引入）。

    keep_source=False 时只返回键列 + 因子列，峰值内存减半（面板很大时用）。

    计算前会注入扩展算子（extended_ops），使 TS_Std / TS_Min / TS_Max / Abs /
    Sqrt / EMA / Rank 等可用于表达式——官方 demo 只带 4 个算子，扩展层不修改
    官方文件，仅向其注册表追加。详见 扩展算子.py。
    """
    import sys
    if str(ENGINE_DIR) not in sys.path:
        sys.path.insert(0, str(ENGINE_DIR))
    import 扩展算子 as extended_ops
    extended_ops.register_all()
    from compute import compute_formulas  # 官方引擎入口

    out = compute_formulas(df, {name: expression}, keep_source=keep_source)
    n_null = out[name].null_count()
    log(f"官方引擎算出因子值: {out.height:,} 行, null {n_null:,}")
    if out.height == 0 or n_null == out.height:
        raise RuntimeError("因子值全为 null，请检查表达式字段名是否与数据列名一致")
    return out


def add_forward_returns(df: pl.DataFrame, horizons: list[int]) -> pl.DataFrame:
    """未来 N 日收益标签（后复权口径）。仅用于评估，不进入因子。"""
    exprs = []
    for h in horizons:
        exprs.append(
            (pl.col("S_DQ_CLOSE_ADJ").shift(-h).over("stock_code")
             / pl.col("S_DQ_CLOSE_ADJ") - 1).alias(f"fwd_{h}")
        )
    return df.with_columns(exprs)


def attach_industry(df: pl.DataFrame) -> pl.DataFrame:
    """给面板补一列 `SW_INDUSTRY`（申万一级，按生效日 asof 匹配）。

    只给 `IndNeutralize` 这类需要行业分组的因子用；其他因子照旧不加载行业表。
    """
    ind = (
        pl.scan_parquet(INDUSTRY)
        .select("stock_code", "FirstIndustryName", "InfoPublDate", "CancelDate")
        .sort(["stock_code", "InfoPublDate"])
        .collect()
    )
    out = df.sort(["stock_code", "trade_date"]).join_asof(
        ind, left_on="trade_date", right_on="InfoPublDate", by="stock_code")
    out = out.filter(
        pl.col("CancelDate").is_null() | (pl.col("trade_date") < pl.col("CancelDate")))
    return (out.drop(["InfoPublDate", "CancelDate"])
               .rename({"FirstIndustryName": "SW_INDUSTRY"})
               .sort(["stock_code", "trade_date"]))


def build_factor_frame(load_start: str, end: str, start: str,
                       name: str, expression: str, horizons: list[int],
                       mv_filter: bool = True) -> pl.DataFrame:
    """从四表面板算出因子，并附带过滤与收益标签所需的行情列。

    内存技巧：因子用 `keep_source=False` 算（只出键+因子），
    再把 4 个基础行情列 join 回来，避免把整个面板复制一份。
    """
    keys = ["stock_code", "trade_date"]
    # Adv(d) 内部读 S_DQ_AMOUNT，但公式里不出现该字段名，需显式补进加载列
    extra = {"S_DQ_AMOUNT"} if "Adv(" in expression else None
    panel = load_panel(load_start, end, expression, extra_fields=extra)
    if "IndNeutralize" in expression:
        panel = attach_industry(panel)
    slim = panel.select(keys + [c for c in BASE_COLS if c in panel.columns])
    values = run_engine(panel, name, expression, keep_source=False)
    del panel
    values = values.join(slim, on=keys, how="left")
    del slim

    values = add_forward_returns(values, horizons)
    values = values.filter(pl.col("trade_date") >= pl.lit(start).str.to_date())
    return filter_pool(values, name, True, mv_enable=mv_filter)


def filter_pool(df: pl.DataFrame, fcol: str, enable: bool = True,
                mv_enable: bool = True) -> pl.DataFrame:
    """股票池过滤（九方规则口径）。

    enable=False    → 全部关闭（最宽松，仅供 A/B 对照）
    mv_enable=False → 仅关闭「市值≥25亿」，保留股价 / 停牌 / 因子有效性
    """
    if not enable:
        log("股票池过滤: 关闭")
        return df
    cond = (
        (pl.col("S_DQ_CLOSE") >= 5)
        & (pl.col("S_DQ_VOLUME") > 0)
        & pl.col(fcol).is_not_null()
        & pl.col(fcol).is_finite()
    )
    if mv_enable:
        cond = (pl.col("S_DQ_NEG_MARKET_VALUE") >= 25e8) & cond
    pool = df.filter(cond)
    tag = ("市值≥25亿 / 股价≥5 / 剔停牌 / 因子非空" if mv_enable
           else "股价≥5 / 剔停牌 / 因子非空（已关市值）")
    log(f"股票池过滤: {df.height:,} → {pool.height:,} 行 ({tag})")
    return pool


def rebalance_days(days: list, holding: int) -> list:
    """每 holding 个交易日取一个调仓日。"""
    return list(days[::holding])


# ================================================================
# 通用统计工具（供多个测试项共用，不属于任何单一测试）
# ================================================================
def p_value(t: float, n: int) -> float:
    """双侧 t 检验 p 值。"""
    from scipy import stats
    if n <= 1 or not (t == t):
        return float("nan")
    return float(2.0 * (1.0 - stats.t.cdf(abs(t), df=n - 1)))


# ================================================================
# 行业匹配（测试项的准备步骤）
# ================================================================
def load_industry_asof(pool_days_stocks: pl.DataFrame) -> pl.DataFrame:
    """按生效日期 asof join 行业（InfoPublDate <= 交易日 < CancelDate）。"""
    ind = (
        pl.scan_parquet(INDUSTRY)
        .select("stock_code", "FirstIndustryName", "InfoPublDate", "CancelDate")
        .sort(["stock_code", "InfoPublDate"])
        .collect()
    )
    left = pool_days_stocks.sort(["stock_code", "trade_date"])
    joined = left.join_asof(ind, left_on="trade_date", right_on="InfoPublDate",
                            by="stock_code")
    return joined.filter(
        pl.col("FirstIndustryName").is_not_null()
        & (pl.col("CancelDate").is_null()
           | (pl.col("trade_date") < pl.col("CancelDate")))
    )


# ================================================================
# 上下文层
# ================================================================
@dataclass
class Context:
    """一次因子分析的全部共享上下文。"""
    name: str
    expression: str
    factor_type: str                 # "cs" / "ts"
    start: str
    end: str
    holding: int
    groups: int
    pool: pl.DataFrame               # 过滤后的因子值 + 各期未来收益
    days: list                       # 调仓日列表
    fcol: str                        # 因子列名
    hcol: str                        # 主持有期收益列名
    horizons: tuple                  # 全部预计算 horizon
    outdir: Path
    charts: Path
    params: dict = field(default_factory=dict)

    @property
    def n_stocks(self) -> int:
        return self.pool["stock_code"].n_unique()

    @property
    def n_days(self) -> int:
        return len(self.days)

    def fwd(self, h: int) -> str:
        return f"fwd_{h}"

    def rebalanced(self) -> pl.DataFrame:
        """只保留调仓日的数据（大多数截面测试的输入）。"""
        return self.pool.filter(pl.col("trade_date").is_in(self.days))


# ------------------------------------------------------------------ 图表文件名
# 图文件名统一用中文，并与图内标题、report.md 里的引用三处保持一致。
# 新增图表时在这里登记一次，test_*.py 与 runner.py 都不用再写死文件名。
CHART_FILES = {
    "ic_series":          "IC时序.png",
    "ic_hist":            "IC分布.png",
    "group_mean_ret":     "分组平均收益.png",
    "group_cumret":       "分组累计净值.png",
    "industry_ic":        "分行业IC.png",
    "turnover":           "分组换手率.png",
    "ic_decay":           "IC衰减.png",
    "signal_decay":       "买入信号衰减.png",
    "signal_marginal":    "信号增量.png",
    "neutralize_compare": "中性化对比.png",
    "ts_ic_hist":         "时序IC分布.png",
}


def chart_path(ctx: "Context", key: str) -> Path:
    """按逻辑名取图表保存路径：`charts/中文名.png`。"""
    return ctx.charts / CHART_FILES[key]


def prepare(name: str,
            expression: str,
            factor_type: str = "cs",
            start: str = START,
            end: str = END,
            holding: int = HOLDING,
            groups: int = GROUPS,
            warmup_days: int = DEFAULT_WARMUP,
            mv_filter: bool = True,
            horizons: tuple = HORIZONS,
            outdir: str | Path | None = None,
            theory: str = "",
            quiet: bool = False) -> Context:
    """加载数据 → 算因子 → 算未来收益 → 过滤股票池 → 生成调仓日。

    结果目录默认 `截面因子/<因子名>/` 或 `时序因子/<因子名>/`（重跑覆盖）。
    `outdir` 可显式指定（相对路径按该类型工作区解析），用于放进自建分组目录。
    `theory` 为因子的理论来源，写入 meta.json；留空则沿用该目录里已有的值。
    """
    global log
    setup_matplotlib()
    if quiet:
        log = lambda m: None       # noqa: E731

    hs = tuple(sorted(set(list(horizons) + [holding])))
    load_start = (dt.date.fromisoformat(start)
                  - dt.timedelta(days=warmup_days)).isoformat()

    log(f"加载 {load_start} ~ {end}（warm-up {warmup_days} 天，评估从 {start} 起）")
    pool = build_factor_frame(load_start, end, start, name, expression,
                              list(hs), mv_filter=mv_filter)

    days = rebalance_days(sorted(pool["trade_date"].unique().to_list()), holding)

    # 结果与因子同目录：截面因子/<名>/ 或 时序因子/<名>/
    workdir = FACTOR_DIRS.get(factor_type, FACTOR_ROOT)
    out_path = Path(outdir) if outdir else (workdir / name)
    if not out_path.is_absolute():
        out_path = workdir / out_path
    charts = out_path / "charts"
    charts.mkdir(parents=True, exist_ok=True)

    ctx = Context(
        name=name, expression=expression, factor_type=factor_type,
        start=start, end=end, holding=holding, groups=groups,
        pool=pool, days=days, fcol=name, hcol=f"fwd_{holding}",
        horizons=hs, outdir=out_path, charts=charts,
        params={"start": start, "end": end, "holding": holding,
                "groups": groups, "mv_filter": mv_filter,
                "warmup_days": warmup_days},
    )
    # 写 meta.json：供组内相关性检查、因子总览等跨因子工具读取
    # theory（理论来源）留空时沿用该目录里已有的值，避免复跑把注释清掉
    old_meta: dict = {}
    if (out_path / "meta.json").is_file():
        try:
            old_meta = json.loads((out_path / "meta.json").read_text(encoding="utf-8"))
        except Exception:
            old_meta = {}
    tp = (split_theory(theory) if theory.strip()
          else theory_of(old_meta))
    # model = 一句话经济模型（提交用），复跑时沿用已存的
    model = str(old_meta.get("model") or "").strip()
    if not model:
        first = (tp["model"] or "").split("。")[0].strip()
        model = (first + "。") if first else ""
    new_meta = {
        "name": name,
        "formula": expression,
        "formula_text": tp["formula"],
        "theory_source": tp["source"],
        "model": model,
        "explain": tp["model"],
        "type": factor_type,
        "holding": holding, "groups": groups, "warmup_days": warmup_days,
        "updated": time.strftime("%Y-%m-%d %H:%M"),
    }
    # 保留本模块不认识的旧字段（source_code / factor_owner 等来源标注），
    # 否则复跑一次就把队员给的原始编号清空了。
    for k, v in old_meta.items():
        if k not in new_meta:
            new_meta[k] = v

    # 按规范顺序重新排列：新增字段插到正确位置，而不是一律追加到末尾
    META_ORDER = ("name", "type", "source", "seed", "pred_score", "formula",
                  "formula_text", "theory_source", "model", "explain",
                  "holding", "groups", "warmup_days", "updated")
    ordered = {k: new_meta[k] for k in META_ORDER if k in new_meta}
    for k, v in new_meta.items():
        if k not in ordered:
            ordered[k] = v
    (out_path / "meta.json").write_text(
        json.dumps(ordered, ensure_ascii=False, indent=2), encoding="utf-8")

    log(f"股票 {ctx.n_stocks:,} 只 | 调仓日 {ctx.n_days} 个 | 输出 {out_path}")
    return ctx


# ================================================================
# 通用工具
# ================================================================
def by_group(ranks: pl.DataFrame, n_groups: int) -> pl.DataFrame:
    """把 (trade_date, 因子值) 按每日分位切成 1..n_groups 组。"""
    return ranks.with_columns([
        pl.col("_f").rank("ordinal").over("trade_date").alias("_rk"),
        pl.len().over("trade_date").alias("_cnt"),
    ]).with_columns(
        (((pl.col("_rk") - 1) * n_groups) // pl.col("_cnt") + 1)
        .clip(1, n_groups).alias("grp")
    )


def quantile_labels(n_groups: int) -> list[str]:
    return [f"Q{i}" for i in range(1, n_groups + 1)]


def fmt(v, nd: int = 4, pct: bool = False) -> str:
    if v is None or (isinstance(v, float) and v != v):
        return "—"
    return f"{v * 100:.2f}%" if pct else f"{v:.{nd}f}"
