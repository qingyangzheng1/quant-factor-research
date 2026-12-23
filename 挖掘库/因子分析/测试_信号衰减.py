#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""测试项 6：买入信号衰减分析（标准版：累计路径 + 每期增量 + 半衰期）
====================================================================

测什么
------
信号日按因子值买入最好的一组（或最差的一组），**一次买入不再调仓**，
看这笔钱随时间怎么长出来。回答三件事：

1. 累计路径 CAR(h)：到第 h 天总共赚了多少（回答"能赚多少"）
2. 每期增量 r_h：第 h 个区间**每天**还赚多少（回答"衰减没有"）
3. 归一化与半衰期：增量掉到首期 50% 或转号的位置（回答"能持多久"）

为什么必须看增量
----------------
累计曲线几乎必然单调上升（每期只要均值为正），**看累计永远看不出衰减**。
真正的"衰减"是增量：`r_h = (CAR(h) − CAR(h_prev)) / (h − h_prev)`。

和 IC 衰减的区别
----------------
· IC 衰减：排序**预测能力**随 horizon 变化（相关系数，无量纲）
· 本模块：**实际收益**随持有天数变化（百分比，有量纲）

输出
----
· 累计收益表 + 每期增量表（含 t 值、归一化系数、半衰期判定）
· charts/买入信号衰减.png   累计路径
· charts/信号增量.png       每期日均增量（真正的衰减曲线）

t 值口径
--------
对每个信号日的 CAR 差值做单样本 t 检验：t = mean / (std/√n)。
h>1 时收益窗口重叠，有效样本少于 n，**t 会偏大**（与 IC 衰减同一问题），
读的时候按 √h 打折看。
"""
from __future__ import annotations

import numpy as np
import polars as pl

from 数据与引擎 import Context, by_group, chart_path, log


def _tstat(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    if len(x) < 3 or np.std(x, ddof=1) == 0:
        return float("nan")
    return float(np.mean(x) / (np.std(x, ddof=1) / np.sqrt(len(x))))


def run(ctx: Context) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = ctx.groups
    base = (ctx.rebalanced()
            .select("stock_code", "trade_date", ctx.fcol)
            .drop_nulls().drop_nans()
            .rename({ctx.fcol: "_f"}))
    g = by_group(base, n).select("trade_date", "grp", "stock_code")

    # ---- 逐 horizon 取「每期组收益」的按日序列，并按 trade_date 对齐 ----
    per_h: dict[int, pl.DataFrame] = {}
    for h in ctx.horizons:
        col = ctx.fwd(h)
        if col not in ctx.pool.columns:
            continue
        m = (ctx.pool.select("trade_date", "stock_code", col)
                   .drop_nulls().drop_nans())
        j = g.join(m, on=["trade_date", "stock_code"], how="inner")
        if j.height == 0:
            continue
        agg = j.group_by(["trade_date", "grp"]).agg(pl.col(col).mean().alias("r"))
        wide = agg.pivot(values="r", index="trade_date", on="grp").sort("trade_date")
        keep = [c for c in ("1", str(n)) if c in wide.columns]
        if len(keep) < 2:
            continue
        per_h[h] = wide.select(
            "trade_date",
            pl.col("1").alias(f"lo{h}"),
            pl.col(str(n)).alias(f"hi{h}"),
        )

    if len(per_h) < 2:
        log("买入信号衰减样本不足，跳过")
        return {"ok": False}

    hs = sorted(per_h)

    # ---- 方向：多空差决定「最好的一组」是 Qn 还是 Q1 ----
    ref_h = ctx.holding if ctx.holding in per_h else hs[0]
    spread0 = (per_h[ref_h][f"hi{ref_h}"].mean() - per_h[ref_h][f"lo{ref_h}"].mean())
    top_is_better = bool(spread0 > 0)
    bc, wc = ("hi", "lo") if top_is_better else ("lo", "hi")

    # 累计路径：各 horizon 用各自的**全样本**日期，避免被最长窗口裁掉样本尾部
    car_b = {h: float(per_h[h][f"{bc}{h}"].mean()) for h in hs}
    car_w = {h: float(per_h[h][f"{wc}{h}"].mean()) for h in hs}

    # ---- 增量：相邻两个 horizon 取日期交集后逐日差分，再折成日均 ----
    margins = []
    prev_h = 0
    for h in hs:
        span = h - prev_h
        if prev_h == 0:
            sb = per_h[h][f"{bc}{h}"].to_numpy().astype("float64") / span
            sw = per_h[h][f"{wc}{h}"].to_numpy().astype("float64") / span
        else:
            j = (per_h[h].join(per_h[prev_h], on="trade_date", how="inner")
                 .sort("trade_date"))
            sb = (j[f"{bc}{h}"] - j[f"{bc}{prev_h}"]).to_numpy().astype("float64") / span
            sw = (j[f"{wc}{h}"] - j[f"{wc}{prev_h}"]).to_numpy().astype("float64") / span
        margins.append({
            "horizon": h, "prev": prev_h, "span": span,
            "label": f"{h}日" if span == 1 else f"{prev_h + 1}~{h}日",
            "mb": float(np.mean(sb)), "tb": _tstat(sb),
            "mw": float(np.mean(sw)), "tw": _tstat(sw),
            "car_b": car_b[h], "car_w": car_w[h],
        })
        prev_h = h

    m0b = margins[0]["mb"] or float("nan")
    m0w = margins[0]["mw"] or float("nan")
    for r in margins:
        # 除以首期的绝对值：正负号保留，方向一眼可见（−2.0 = 反向且强度翻倍）
        r["nb"] = r["mb"] / abs(m0b) if m0b else float("nan")
        r["nw"] = r["mw"] / abs(m0w) if m0w else float("nan")

    def halflife(key: str, base_m: float):
        """增量绝对值掉到首期一半、或与首期异号的第一个 horizon。"""
        if not base_m or not np.isfinite(base_m):
            return None
        for r in margins[1:]:
            m = r[key]
            if abs(m) < 0.5 * abs(base_m) or np.sign(m) != np.sign(base_m):
                return r["horizon"]
        return None

    hl_b = halflife("mb", m0b)
    hl_w = halflife("mw", m0w)

    peak_idx = int(np.nanargmax(np.abs([margins_r["car_b"] for margins_r in margins])))
    peak_h = margins[peak_idx]["horizon"]

    # ---- 图 1：累计路径 ----
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(hs, [m["car_b"] * 100 for m in margins], marker="o", color="#1D9E75",
            lw=1.6, label=f"best group (Q{n if top_is_better else 1})")
    ax.plot(hs, [m["car_w"] * 100 for m in margins], marker="s", color="#D85A30",
            lw=1.4, label=f"worst group (Q{1 if top_is_better else n})")
    ax.plot(hs, [(m["car_b"] - m["car_w"]) * 100 for m in margins], marker="^",
            color="#378ADD", lw=1.2, ls="--", label="spread (best - worst)")
    ax.axhline(0, color="#888780", lw=0.5)
    ax.set_xlabel("holding days after buy signal")
    ax.set_ylabel("average cumulative return (%)")
    ax.set_title(f"{ctx.name}｜买入信号衰减（累计路径）")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(chart_path(ctx, "signal_decay"), dpi=110)
    plt.close(fig)

    # ---- 图 2：每期日均增量（真正的衰减曲线）----
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    x = np.arange(len(margins))
    w = 0.38
    ax.bar(x - w / 2, [m["mb"] * 100 for m in margins], w, color="#1D9E75",
           edgecolor="#0F6E56", lw=0.5, label="best group per-day")
    ax.bar(x + w / 2, [m["mw"] * 100 for m in margins], w, color="#D85A30",
           edgecolor="#993C1D", lw=0.5, label="worst group per-day")
    ax.axhline(0, color="#888780", lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels([m["label"] for m in margins], fontsize=8)
    ax.set_xlabel("holding interval (days after signal)")
    ax.set_ylabel("mean return per day (%)")
    ax.set_title(f"{ctx.name}｜信号增量（每期日均）")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(chart_path(ctx, "signal_marginal"), dpi=110)
    plt.close(fig)

    log("每期日均增量(最好组) "
        + "  ".join(f"{m['label']} {m['mb'] * 100:+.3f}%" for m in margins))
    log(f"半衰期：最好组 {hl_b or '未衰减'}｜最差组 {hl_w or '未衰减'}")
    return {"ok": True, "rows": margins, "hs": hs, "peak_h": peak_h,
            "best_group": n if top_is_better else 1,
            "worst_group": 1 if top_is_better else n,
            "hl_b": hl_b, "hl_w": hl_w}


def to_markdown(ctx: Context, res: dict) -> str:
    if not res.get("ok"):
        return "## 6. 买入信号衰减\n\n数据不足，跳过。\n"
    rows = res["rows"]
    bg, wg = res["best_group"], res["worst_group"]
    L = ["## 6. 买入信号衰减分析（标准版）\n",
         f"信号日买入后**不再调仓**，看这笔钱随时间怎么长出来。"
         f"顺势组 = **Q{bg}**，反向组 = Q{wg}。\n",
         "### 6.1 累计收益路径（能赚多少）\n",
         "| 持有天数 | 顺势组累计 | 反向组累计 | 最好−最差 |",
         "|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['horizon']} | {r['car_b'] * 100:+.2f}% | "
                 f"{r['car_w'] * 100:+.2f}% | "
                 f"{(r['car_b'] - r['car_w']) * 100:+.2f}% |")
    L += ["",
          "> 累计曲线单调上升是必然结果（每期均值为正就会一直涨），"
          "**它只能回答\"能赚多少\"，不能回答\"衰减没有\"。**"
          "形状判定请看 6.2。\n",
          "### 6.2 每期增量（衰减没有）\n",
          "累计曲线几乎必然单调上升，**真正看衰减要看增量**："
          "`日均增量 = (CAR(h) − CAR(上期)) / 天数`。\n",
          "| 区间 | 顺势组日均 | t | 归一化 | 反向组日均 | t | 归一化 |",
          "|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['label']} | {r['mb'] * 100:+.3f}% | {r['tb']:+.2f} | "
                 f"{r['nb']:.2f} | {r['mw'] * 100:+.3f}% | {r['tw']:+.2f} | "
                 f"{r['nw']:.2f} |")

    hl_b, hl_w = res["hl_b"], res["hl_w"]
    nb_last = rows[-1]["nb"]
    L += ["", "### 6.3 结论\n"]
    L.append(f"- **顺势组半衰期**：{('第 ' + str(hl_b) + ' 日') if hl_b else '未衰减（最长持有期内增量未掉到一半）'}")
    L.append(f"- **反向组半衰期**：{('第 ' + str(hl_w) + ' 日') if hl_w else '未衰减'}")
    L.append(f"- 顺势组末期归一化系数：**{nb_last:.2f}**"
             f"（>0.5 = 信号还在匀速兑现；<0.3 = 已经衰减殆尽）")
    if not hl_b and nb_last > 0.7:
        L.append("- 判定：**匀速兑现型**，单看收益可以长持；此时约束来自换手成本与信号自衰减，"
                 "不是收益曲线。")
    elif hl_b:
        L.append(f"- 判定：**有明确到期日**，第 {hl_b} 日之后增量不足首期一半，"
                 f"超过这个天数持有性价比快速下降。")
    if hl_w and hl_w < rows[-1]["horizon"]:
        L.append(f"- ⚠️ 反向组在第 {hl_w} 日增量转弱/转号 → **空头端不能久持**，"
                 f"与多头端的最优持有期不同。")
    L.append("")
    return "\n".join(L)
