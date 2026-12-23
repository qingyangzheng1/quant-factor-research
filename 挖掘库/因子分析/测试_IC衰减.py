#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""测试项 5：IC 衰减曲线（定持有期用）
=========================================

测什么
------
把「未来收益」的窗口从 1 日拉到 20 日，分别算 IC，看预测力如何随时间衰减。

和「买入信号衰减」的区别
------------------------
· **IC 衰减（本模块）**：看**排序预测能力**随 horizon 怎么变
· 买入信号衰减：看**实际收益**随持有天数怎么变（见 test_signal_decay.py）

输出
----
· 各 horizon 的 IC Mean / ICIR / t
· 峰值 horizon（= 因子的自然持有期）
· charts/IC衰减.png

判断标准
--------
峰值位置就是因子最自然的持有期。衰减越快，越需要短持有期（但成本越高）；
衰减越慢，越能容忍低换手。
"""
from __future__ import annotations

import numpy as np
import polars as pl

from 数据与引擎 import Context, chart_path, log
from 测试_IC import rank_ic, ic_stats      # IC 计算复用 test_ic，不重复实现


def run(ctx: Context) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = []
    for h in ctx.horizons:
        col = ctx.fwd(h)
        if col not in ctx.pool.columns:
            continue
        ic = rank_ic(ctx.pool, ctx.fcol, col, ctx.days)
        if ic.height < 20:
            continue
        s = ic_stats(ic)
        rows.append({"horizon": h, "ic_mean": s["ic_mean"], "icir": s["icir"],
                     "t_stat": s["t_stat"], "periods": s["periods"]})

    if not rows:
        log("IC 衰减样本不足，跳过")
        return {"ok": False}

    t = pl.DataFrame(rows).sort("horizon")
    peak = t.filter(pl.col("ic_mean").abs() == pl.col("ic_mean").abs().max())
    peak_h = int(peak["horizon"][0])
    peak_ic = float(peak["ic_mean"][0])

    fig, ax = plt.subplots(figsize=(7, 3.4))
    hs = t["horizon"].to_list()
    vs = t["ic_mean"].to_numpy().astype("float64")
    ax.plot(hs, vs, marker="o", color="#378ADD", lw=1.6)
    ax.axhline(0, color="#888780", lw=0.5)
    ax.axvline(peak_h, color="#D85A30", ls="--", lw=1,
               label=f"peak {peak_h}d ({peak_ic:+.4f})")
    ax.set_xlabel("forward horizon (trading days)")
    ax.set_ylabel("mean RankIC")
    ax.set_title(f"{ctx.name}｜IC 衰减")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(chart_path(ctx, "ic_decay"), dpi=110)
    plt.close(fig)

    log("IC 衰减: " + "  ".join(f"{r['horizon']}d {r['ic_mean']:+.4f}" for r in rows))
    return {"ok": True, "table": t, "peak_h": peak_h, "peak_ic": peak_ic}


def to_markdown(ctx: Context, res: dict) -> str:
    if not res.get("ok"):
        return "## 5. IC 衰减\n\n数据不足，跳过。\n"
    t = res["table"]
    L = ["## 5. IC 衰减曲线（定持有期用）\n",
         f"> **口径**：固定调仓频率（每 {ctx.holding} 日一个截面），只改变未来收益窗口。"
         f"这是标准做法——它测的是「同一批截面在不同预测期上的排序能力」。\n"
         f"> 旧版 `factor_eval.py` 的 IC 衰减会**同时改变调仓频率**（10 日 = 每 10 日一个截面），"
         f"截面数从 226 降到 113，两者数值不可直接比较。以本表为准。\n",
         "| 持有期(日) | IC Mean | ICIR | t 值 | 期数 |",
         "|---|---|---|---|---|"]
    for r in t.iter_rows(named=True):
        mark = " ← **峰值**" if r["horizon"] == res["peak_h"] else ""
        L.append(f"| {r['horizon']} | {r['ic_mean']:+.4f} | {r['icir']:+.3f} | "
                 f"{r['t_stat']:+.2f} | {r['periods']} |{mark}")
    L += ["",
          f"- **自然持有期（IC 峰值）：{res['peak_h']} 日**（IC {res['peak_ic']:+.4f}）"]
    if res["peak_h"] != ctx.holding:
        L.append(f"- 当前评估持有期为 {ctx.holding} 日，与峰值不一致——"
                 f"可考虑用 `--holding {res['peak_h']}` 重跑一次做对照。")
    L.append("")
    return "\n".join(L)
