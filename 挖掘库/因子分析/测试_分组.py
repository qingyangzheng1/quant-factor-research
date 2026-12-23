#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""测试项 2：分组回测（收益维度）
=====================================

测什么
------
每个调仓日按因子值等数量分 N 组，看各组未来收益是否随因子值单调变化。

输出
----
· 各组平均每期收益、单调性判定
· 多空组合（Q_N − Q_1）：年化（算术/几何）、夏普、最大回撤、胜率
· charts/分组累计净值.png   各组累计净值
· charts/分组平均收益.png 各组平均每期收益柱状图

判断标准
--------
严格单调最佳；只有两端分得开（Q1 与 Q5 差距大、中间乱序）= "断档"，
说明因子只在极端值有效，属于弱因子。
"""
from __future__ import annotations

import numpy as np
import polars as pl

from 数据与引擎 import Context, by_group, chart_path, log


def run(ctx: Context) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = ctx.groups
    base = (ctx.rebalanced()
            .select("trade_date", ctx.fcol, ctx.hcol)
            .drop_nulls().drop_nans()
            .rename({ctx.fcol: "_f"}))
    g = by_group(base, n)

    gm = (g.group_by(["trade_date", "grp"])
            .agg(pl.col(ctx.hcol).mean().alias("r"))
            .sort("trade_date"))
    wide = gm.pivot(values="r", index="trade_date", on="grp").sort("trade_date")
    cols = [str(i) for i in range(1, n + 1)]
    cols = [c for c in cols if c in wide.columns]
    if len(cols) < 2:
        log("分组数据不足，跳过")
        return {"ok": False}

    arr = {c: wide[c].to_numpy().astype("float64") for c in cols}
    means = {c: float(np.nanmean(arr[c])) for c in cols}

    # ---- 单调性 ----
    seq = [means[c] for c in cols]
    tol = 1e-6
    inc = all(seq[i] <= seq[i + 1] + tol for i in range(len(seq) - 1))
    dec = all(seq[i] >= seq[i + 1] - tol for i in range(len(seq) - 1))
    monotonic = "单调递增" if inc else ("单调递减" if dec else "非单调")

    # ---- 多空 ----
    hi, lo = cols[-1], cols[0]
    ls = arr[hi] - arr[lo]
    ann = float(np.nanmean(ls) * (252.0 / ctx.holding))
    nav = np.cumprod(1.0 + ls)
    geo = float(nav[-1] ** (252.0 / ctx.holding / max(len(ls), 1)) - 1.0) if len(ls) else float("nan")
    sharpe = (float(np.nanmean(ls) / np.nanstd(ls) * np.sqrt(252.0 / ctx.holding))
              if np.nanstd(ls) > 0 else float("nan"))
    peak = np.maximum.accumulate(nav)
    mdd = float(np.min(nav / peak - 1.0)) if len(nav) else float("nan")
    win = float(np.mean(ls > 0)) if len(ls) else float("nan")

    # ---- 图 1：累计净值 ----
    fig, ax = plt.subplots(figsize=(10, 4))
    palette = ["#993C1D", "#D85A30", "#B4B2A9", "#5DCAA5", "#1D9E75",
               "#185FA5", "#7F77DD", "#EF9F27", "#A32D2D", "#0F6E56"]
    for i, c in enumerate(cols):
        ax.plot(np.cumprod(1 + arr[c]), lw=1.4,
                color=palette[i % len(palette)], label=f"Q{c}")
    ax.set_title(f"{ctx.name}｜分组累计净值（持有 {ctx.holding} 日）")
    ax.legend(ncol=min(len(cols), 5), fontsize=8)
    fig.tight_layout()
    fig.savefig(chart_path(ctx, "group_cumret"), dpi=110)
    plt.close(fig)

    # ---- 图 2：各组平均收益 ----
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    ax.bar([f"Q{c}" for c in cols], [means[c] * 100 for c in cols],
           color="#85B7EB", edgecolor="#378ADD", lw=0.5)
    ax.axhline(0, color="#888780", lw=0.5)
    ax.set_ylabel("mean period return (%)")
    ax.set_title(f"{ctx.name}｜分组平均收益")
    fig.tight_layout()
    fig.savefig(chart_path(ctx, "group_mean_ret"), dpi=110)
    plt.close(fig)

    log(f"单调性={monotonic} 多空年化={ann * 100:+.2f}% 夏普={sharpe:.2f} 回撤={mdd * 100:.1f}%")
    return {"ok": True, "cols": cols, "means": means, "monotonic": monotonic,
            "ls_ann": ann, "ls_geo": geo, "sharpe": sharpe, "mdd": mdd,
            "ls_win": win, "periods": len(ls), "wide": wide}


def to_markdown(ctx: Context, res: dict) -> str:
    if not res.get("ok"):
        return "## 2. 分组回测\n\n数据不足，跳过。\n"
    L = ["## 2. 分组回测（收益维度）\n",
         "| 组 | 平均每期收益 |", "|---|---|"]
    for c in res["cols"]:
        L.append(f"| Q{c} | {res['means'][c] * 100:.3f}% |")
    L += ["",
          f"- 单调性：**{res['monotonic']}**",
          f"- 多空年化（算术）：**{res['ls_ann'] * 100:.2f}%**｜几何：{res['ls_geo'] * 100:.2f}%",
          f"- 多空夏普：{res['sharpe']:.2f}｜最大回撤：{res['mdd'] * 100:.2f}%"
          f"｜胜率：{res['ls_win'] * 100:.1f}%",
          f"- 调仓期数：{res['periods']}",
          ""]
    if res["monotonic"] == "非单调":
        L.append("> ⚠️ 非单调：因子只在部分档位有效（常见为两端有效、中间乱序），"
                 "属「断档」形态，实盘稳定性弱于严格单调因子。\n")
    return "\n".join(L)
