#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""测试项 7：换手率（成本维度）
===================================

测什么
------
相邻两次调仓，组合成分股变了多少。换手越高，交易成本吃掉越多收益。

算法
----
个数法（与聚宽一致）：`turnover_t = |本期成分 − 上期成分| / |上期成分|`
其中「成分」= 该组当期持有的股票集合。

输出
----
· 各组平均每期换手率
· 月化换手率 = 每期换手 × (21 / 持有期)
· 成本估算：月化换手 × 单边费率 × 2（买+卖）
· charts/分组换手率.png

判断标准
--------
课程经验线「月换手 < 50%」针对月频策略；短持有期（5 日）因子月换手天然高，
关键看**扣成本后多空收益是否仍显著**。
"""
from __future__ import annotations

import numpy as np
import polars as pl

from 数据与引擎 import Context, by_group, chart_path, log


def run(ctx: Context, cost_rate: float = 0.00205) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = ctx.groups
    base = (ctx.rebalanced()
            .select("stock_code", "trade_date", ctx.fcol)
            .drop_nulls().drop_nans()
            .rename({ctx.fcol: "_f"}))
    g = by_group(base, n).select("trade_date", "grp", "stock_code")

    dates = sorted(g["trade_date"].unique().to_list())
    prev: dict[int, set] = {}
    recs = []
    for d in dates:
        cur = {}
        for i in range(1, n + 1):
            cur[i] = set(g.filter((pl.col("trade_date") == d) & (pl.col("grp") == i))
                         ["stock_code"].to_list())
        if prev:
            for i in range(1, n + 1):
                a, b = prev.get(i, set()), cur[i]
                if a:
                    recs.append({"trade_date": d, "grp": i,
                                 "turnover": len(b - a) / len(a)})
        prev = cur

    if not recs:
        log("换手率样本不足，跳过")
        return {"ok": False}

    tdf = pl.DataFrame(recs)
    mean_by_grp = {int(r["grp"]): float(r["turnover"])
                   for r in tdf.group_by("grp").agg(pl.col("turnover").mean()).iter_rows(named=True)}
    overall = float(tdf["turnover"].mean())
    monthly = overall * (21.0 / ctx.holding)
    cost_month = monthly * cost_rate * 2

    fig, ax = plt.subplots(figsize=(7, 3.4))
    ks = sorted(mean_by_grp)
    ax.bar([f"Q{k}" for k in ks], [mean_by_grp[k] * 100 for k in ks],
           color="#9FE1CB", edgecolor="#1D9E75", lw=0.5)
    ax.set_ylabel("avg turnover per rebalance (%)")
    ax.set_title(f"{ctx.name}｜分组换手率（持有 {ctx.holding} 日）")
    fig.tight_layout()
    fig.savefig(chart_path(ctx, "turnover"), dpi=110)
    plt.close(fig)

    log(f"每期换手 {overall * 100:.1f}%｜月化 {monthly * 100:.0f}%"
        f"｜估算月成本 {cost_month * 100:.2f}%")
    return {"ok": True, "by_group": mean_by_grp, "overall": overall,
            "monthly": monthly, "cost_month": cost_month, "cost_rate": cost_rate}


def to_markdown(ctx: Context, res: dict) -> str:
    if not res.get("ok"):
        return "## 7. 换手率\n\n数据不足，跳过。\n"
    L = ["## 7. 换手率（成本维度）\n",
         "| 组 | 平均每期换手 |", "|---|---|"]
    for k in sorted(res["by_group"]):
        L.append(f"| Q{k} | {res['by_group'][k] * 100:.2f}% |")
    L += ["",
          f"- 组合整体每期换手：**{res['overall'] * 100:.2f}%**",
          f"- 月化换手：**{res['monthly'] * 100:.0f}%**（每期换手 × 21/{ctx.holding}）",
          f"- 估算月成本：**{res['cost_month'] * 100:.2f}%**"
          f"（单边 {res['cost_rate'] * 100:.2f}% × 买卖两侧）",
          ""]
    if res["monthly"] > 1.0:
        L.append("> ⚠️ 月化换手超过 100%，属高换手因子。必须扣成本后重估多空收益，"
                 "否则纸面收益会被手续费吃光。考虑拉长持有期。\n")
    elif res["monthly"] > 0.5:
        L.append("> 月化换手高于课程经验线 50%，成本敏感度中等偏高。\n")
    return "\n".join(L)
