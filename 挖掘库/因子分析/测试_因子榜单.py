#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""测试项 8：因子值最大 / 最小股票榜单（逻辑自检）
======================================================

测什么
------
列出最近若干调仓日里，因子值最高和最低的股票，用来**核对因子逻辑是否符合直觉**。

为什么这项重要
--------------
这是最便宜、最有效的一类防错手段：

· 动量因子 → 榜单里应该是近期大涨的股票；如果全是银行股，说明字段写错了
· 换手率因子 → 榜首应该是游资票；如果出现茅台，多半是量纲搞反了
· 任何因子 → 榜单里不该出现 ST/退市股，也不该出现 None 代码

它不能证明因子有效，但能快速抓出**低级错误**。

输出
----
· 评价区间**首日与末日**的 top / bottom 榜单（`--top-days N` 可在中间另匀抽 N 天）
· CSV：`top_stocks.csv`
"""
from __future__ import annotations

import polars as pl

from 数据与引擎 import Context, log


def run(ctx: Context, n_days: int = 0, k: int = 10) -> dict:
    """默认取「评价区间首日 + 末日」两个截面；n_days>0 时在中间另匀抽 n_days 天。"""
    days = sorted(ctx.days)
    if not days:
        return {"ok": False}
    picks = list(days) if len(days) <= 1 else [days[0], days[-1]]
    if n_days > 0 and len(days) > 2:
        step = max(1, len(days) // (n_days + 1))
        for i in range(1, n_days + 1):
            j = step * i
            if 0 < j < len(days) - 1:
                picks.append(days[j])
    latest = sorted(set(picks))
    sub = (ctx.pool.filter(pl.col("trade_date").is_in(latest))
            .select("trade_date", "stock_code", ctx.fcol,
                    pl.col("S_DQ_CLOSE").alias("close"),
                    pl.col("S_DQ_NEG_MARKET_VALUE").alias("mv"))
            .drop_nulls(subset=[ctx.fcol]))

    out = []
    for d in latest:
        day = sub.filter(pl.col("trade_date") == d).sort(ctx.fcol, descending=True)
        for tag, part in (("TOP", day.head(k)), ("BOTTOM", day.tail(k).sort(ctx.fcol))):
            for rank, r in enumerate(part.iter_rows(named=True), 1):
                out.append({
                    "trade_date": d, "side": tag, "rank": rank,
                    "stock_code": r["stock_code"],
                    "factor": r[ctx.fcol],
                    "close": r["close"],
                    "float_mv_yi": (r["mv"] / 1e8) if r["mv"] is not None else None,
                })
    table = pl.DataFrame(out)
    table.write_csv(ctx.outdir / "top_stocks.csv")

    log(f"榜单已生成：{len(latest)} 个截面（首日 {latest[0]} / 末日 {latest[-1]}），"
        f"各取 top/bottom {k} 只")
    return {"ok": True, "table": table, "days": latest, "k": k,
            "first": days[0], "last": days[-1]}


def to_markdown(ctx: Context, res: dict) -> str:
    if not res.get("ok"):
        return "## 8. 因子值榜单\n\n数据不足，跳过。\n"
    t = res["table"]
    tags = {res.get("first"): "首日", res.get("last"): "末日"}
    L = ["## 8. 因子值最大 / 最小股票（逻辑自检）\n",
         f"> 取**评价区间首日（{res.get('first')}）与末日（{res.get('last')}）**两个截面，"
         f"各列因子值最高/最低 {res['k']} 只。用途：核对因子是否符合直觉，"
         f"首尾对照可同时暴露「早期数据问题」与「当下数据问题」。\n"]
    for d in res["days"]:
        for side in ("TOP", "BOTTOM"):
            part = t.filter((pl.col("trade_date") == d) & (pl.col("side") == side))
            if part.height == 0:
                continue
            tag = tags.get(d, "抽样日")
            L.append(f"**{d}（{tag}）· 因子值{('最高' if side == 'TOP' else '最低')} "
                     f"{res['k']} 只**\n")
            L.append("| # | 代码 | 因子值 | 收盘价 | 流通市值(亿) |")
            L.append("|---|---|---|---|---|")
            for r in part.iter_rows(named=True):
                mv = f"{r['float_mv_yi']:.1f}" if r["float_mv_yi"] is not None else "—"
                L.append(f"| {r['rank']} | {r['stock_code']} | {r['factor']:.6g} | "
                         f"{r['close']:.2f} | {mv} |")
            L.append("")
    return "\n".join(L)
