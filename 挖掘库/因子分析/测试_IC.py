#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""测试项 1：IC 三件套（信息维度）
=====================================

测什么
------
因子的排序预测能力：每个调仓日，因子值排名与未来收益排名的 Spearman 相关。

输出
----
· IC Mean / IC Std / ICIR / t 值 / p 值 / IC>0 胜率 / 截面期数
· charts/IC时序.png   IC 时序 + MA20
· charts/IC分布.png     IC 分布直方图（看是否接近正态）

判断标准（日频 RankIC 经验值）
------------------------------
|IC| > 0.02 有筛选价值，0.03~0.05 已可用；ICIR > 0.5 不错、> 1.0 优秀
（>1.0 反而要先怀疑数据泄漏）；|t| > 2 显著；胜率 > 70% 稳定。
"""
from __future__ import annotations

import numpy as np
import polars as pl

from 数据与引擎 import Context, chart_path, log, p_value


# ---------------------------------------------------------------- IC 计算（本测试项的核心逻辑）
def rank_ic(pool: pl.DataFrame, fcol: str, hcol: str, days: list) -> pl.DataFrame:
    """调仓日截面 Spearman 相关（RankIC）。
    其它测试项（IC 衰减、中性化对照）复用本函数，避免重复实现。"""
    sub = (
        pool.filter(pl.col("trade_date").is_in(days))
        .select("trade_date", fcol, hcol)
        .drop_nulls()
        .drop_nans()
    )
    return (
        sub.group_by("trade_date")
        .agg(pl.corr(fcol, hcol, method="spearman").alias("ic"))
        .sort("trade_date")
        .drop_nulls()
        .drop_nans()   # 因子值退化的截面（SafeDiv 把 null 洗成 0 后全同）会算出 NaN
    )


def ic_stats(ic: pl.DataFrame) -> dict:
    """IC 序列 → 三件套 + 分布统计。"""
    v = ic["ic"].to_numpy()
    n = len(v)
    mean, std = float(np.mean(v)), float(np.std(v, ddof=1))
    icir = mean / std if std > 0 else float("nan")
    t = icir * np.sqrt(n) if std > 0 else float("nan")
    return {
        "periods": n,
        "ic_mean": mean,
        "ic_std": std,
        "icir": icir,
        "t_stat": t,
        "win_rate": float(np.mean(v > 0)),
    }


def run(ctx: Context) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ic = rank_ic(ctx.pool, ctx.fcol, ctx.hcol, ctx.days)
    s = ic_stats(ic)
    s["p_value"] = p_value(s["t_stat"], s["periods"])

    # ---- 图 1：IC 时序 + MA20 ----
    v = ic["ic"].to_numpy().astype("float64")
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.plot(range(len(v)), v, color="#85B7EB", lw=1, label="daily RankIC")
    if len(v) >= 20:
        ma = np.convolve(v, np.ones(20) / 20, mode="valid")
        ax.plot(range(19, len(v)), ma, color="#1D9E75", lw=2, label="MA20")
    ax.axhline(0, color="#888780", lw=0.5)
    ax.set_title(f"{ctx.name}｜IC 时序（持有 {ctx.holding} 日）")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(chart_path(ctx, "ic_series"), dpi=110)
    plt.close(fig)

    # ---- 图 2：IC 分布 ----
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.hist(v, bins=40, color="#B5D4F4", edgecolor="#378ADD", lw=0.5)
    ax.axvline(float(np.mean(v)), color="#D85A30", lw=1.5,
               label=f"mean={np.mean(v):.4f}")
    ax.set_title(f"{ctx.name}｜IC 分布")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(chart_path(ctx, "ic_hist"), dpi=110)
    plt.close(fig)

    log(f"IC={s['ic_mean']:+.4f} ICIR={s['icir']:+.3f} t={s['t_stat']:+.2f} "
        f"p={s['p_value']:.2e} 胜率={s['win_rate'] * 100:.1f}% 期数={s['periods']}")
    return {"ok": True, "series": ic, "stats": s}


def to_markdown(ctx: Context, res: dict) -> str:
    s = res["stats"]
    L = ["## 1. IC 三件套（信息维度）\n",
         "| 指标 | 数值 | 参考阈值 |",
         "|---|---|---|",
         f"| IC Mean | **{s['ic_mean']:.4f}** | \\|IC\\|>0.02 有价值，0.03~0.05 可用 |",
         f"| IC Std | {s['ic_std']:.4f} | 越小越稳 |",
         f"| ICIR | **{s['icir']:.3f}** | >0.5 不错，>1.0 优秀（>1 先查泄漏） |",
         f"| t 值 | **{s['t_stat']:.2f}** | \\|t\\|>2 显著；大量测试下门槛 3.0 |",
         f"| p 值 | {s['p_value']:.2e} | <0.05 可靠，<0.01 严格 |",
         f"| IC>0 胜率 | {s['win_rate'] * 100:.1f}% | >70% 稳定；**负向因子请看 IC<0 的占比** |",
         f"| 截面期数 | {s['periods']} | 越多越可信 |",
         ""]
    if s["ic_mean"] < 0:
        L.append(f"**方向判定：负向 —— 须取负后使用**"
                 f"（IC<0 占比 {(1 - s['win_rate']) * 100:.1f}%，"
                 f"这个占比越高说明负向信号越稳定）\n")
    else:
        L.append(f"**方向判定：正向 —— 可直接使用**"
                 f"（IC>0 占比 {s['win_rate'] * 100:.1f}%）\n")
    return "\n".join(L)
