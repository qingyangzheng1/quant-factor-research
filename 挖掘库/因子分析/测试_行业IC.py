#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""测试项 3：行业 IC（行业维度）
===================================

测什么
------
把因子放到**行业内部**再算一遍 IC：每个调仓日、每个一级行业内，
因子值排名与未来收益排名是否相关。

为什么要分行业看
----------------
· 若因子只在少数行业有效 → 可以只在有效行业使用，或做行业中性化后再用
· 若各行业 IC 方向不一致（有的正有的负）→ 说明原始 IC 可能是行业轮动
  造成的假象，不是真的选股能力
· 与「中性化后 IC」互补：中性化看"剔掉行业后还剩多少"，
  行业 IC 看"在每个行业里分别剩多少"

输出
----
· 各行业 IC 均值 / 胜率 / 平均股票数 / 期数
· charts/分行业IC.png  行业 IC 横向条形图
"""
from __future__ import annotations

import numpy as np
import polars as pl

from 数据与引擎 import Context, chart_path, log, load_industry_asof


MIN_STOCKS_PER_IND = 8      # 行业内股票数少于该值不算 IC（样本太小不可信）
MIN_PERIODS = 60            # 行业至少要有这么多期才报告


def run(ctx: Context) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # 行业名是中文，字体由 common.setup_matplotlib() 统一配置（prepare 已调用）

    sub = (ctx.rebalanced()
            .select("stock_code", "trade_date", ctx.fcol, ctx.hcol)
            .drop_nulls().drop_nans())

    # asof 行业匹配（InfoPublDate <= 交易日 < CancelDate）
    ind = load_industry_asof(sub.select("stock_code", "trade_date"))
    if ind.height == 0:
        log("行业匹配为空，跳过行业 IC")
        return {"ok": False}

    data = sub.join(
        ind.select("stock_code", "trade_date", "FirstIndustryName"),
        on=["stock_code", "trade_date"], how="inner")
    log(f"行业 IC 样本: {data.height:,} 行，{data['FirstIndustryName'].n_unique()} 个行业")

    per = (data.group_by(["trade_date", "FirstIndustryName"])
             .agg(pl.corr(ctx.fcol, ctx.hcol, method="spearman").alias("ic"),
                  pl.len().alias("n"))
             .filter((pl.col("n") >= MIN_STOCKS_PER_IND)
                     & pl.col("ic").is_not_null() & pl.col("ic").is_finite()))

    summ = (per.group_by("FirstIndustryName")
              .agg(pl.col("ic").mean().alias("ic_mean"),
                   pl.col("ic").std().alias("ic_std"),
                   pl.len().alias("periods"),
                   (pl.col("ic") > 0).mean().alias("win_rate"),
                   pl.col("n").mean().alias("avg_stocks"))
              .filter(pl.col("periods") >= MIN_PERIODS)
              .sort("ic_mean"))

    if summ.height == 0:
        log("有效行业不足，跳过")
        return {"ok": False}

    overall = float(per["ic"].mean())

    # ---- 图：行业 IC 条形图 ----
    names = summ["FirstIndustryName"].to_list()
    vals = summ["ic_mean"].to_numpy().astype("float64")
    fig, ax = plt.subplots(figsize=(7.5, max(4.0, 0.26 * len(names) + 1.2)))
    colors = ["#D85A30" if v < 0 else "#1D9E75" for v in vals]
    ax.barh(range(len(names)), vals, color=colors, height=0.7)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=8)
    ax.axvline(0, color="#888780", lw=0.6)
    ax.axvline(overall, color="#185FA5", lw=1.2, ls="--",
               label=f"all-industry mean {overall:+.4f}")
    ax.set_xlabel("mean RankIC within industry")
    ax.set_title(f"{ctx.name}｜分行业 IC")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(chart_path(ctx, "industry_ic"), dpi=110)
    plt.close(fig)

    same_sign = float((np.sign(vals) == np.sign(overall)).mean())
    log(f"行业 IC 均值 {overall:+.4f}｜{len(names)} 个行业｜同向占比 {same_sign * 100:.0f}%")
    return {"ok": True, "overall": overall, "table": summ,
            "n_industries": len(names), "same_sign": same_sign}


def to_markdown(ctx: Context, res: dict) -> str:
    if not res.get("ok"):
        return "## 3. 行业 IC\n\n数据不足，跳过。\n"
    t = res["table"]
    L = ["## 3. 行业 IC（行业维度）\n",
         f"- 全行业平均 IC：**{res['overall']:+.4f}**",
         f"- 有效行业数：{res['n_industries']}（每行业至少 {MIN_PERIODS} 期、"
         f"期内至少 {MIN_STOCKS_PER_IND} 只股票）",
         f"- 与全市场 IC **同向**的行业占比：**{res['same_sign'] * 100:.0f}%**"
         f"（低于 70% 说明因子效果高度依赖行业）\n",
         "| 行业 | IC 均值 | IC 标准差 | 胜率 | 平均股票数 | 期数 |",
         "|---|---|---|---|---|---|"]
    rows = t.sort("ic_mean", descending=True)
    for r in rows.iter_rows(named=True):
        L.append(f"| {r['FirstIndustryName']} | {r['ic_mean']:+.4f} | "
                 f"{r['ic_std']:.4f} | {r['win_rate'] * 100:.0f}% | "
                 f"{r['avg_stocks']:.0f} | {r['periods']} |")
    L.append("")
    # 与全市场方向相反 = ic_mean 与 overall 异号（负向因子不能按「<0」判断）
    opp = rows.filter(pl.col("ic_mean") * res["overall"] < 0).height
    if opp:
        L.append(f"> ⚠️ 有 {opp} 个行业 IC 与全市场**方向相反**（正负号不同），"
                 f"这些行业内不适合单独使用该因子。\n")
    return "\n".join(L)
