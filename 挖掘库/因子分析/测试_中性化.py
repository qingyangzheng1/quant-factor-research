#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""测试项 4：行业 + 市值中性化对照（真 alpha 检验）
========================================================

测什么
------
把因子对「log 流通市值 + 行业哑变量」做每日截面回归，取残差再算 IC。
残差里已经没有市值和行业的影响了，剩下的才是**纯选股能力**。

为什么关键
----------
A 股小市值效应和行业轮动极强。一个没中性化的因子 IC 可能有 0.05，
但中性化后只剩 0.02——说明它 60% 的"本事"其实是在押注大小盘和行业，
一旦风格反转就会崩。

九方评分里这一项很关键：平台会给每只因子打分，而**风格暴露大的因子
在样本外更容易失效**。

输出
----
· 原始 IC vs 中性化后 IC 的均值
· **保留率 = 中性化后 IC / 原始 IC**（核心指标）
· charts/中性化对比.png  两条 IC 时序对照

判断标准
--------
保留率 > 80% → 信号很"纯"，是真 alpha
保留率 50~80% → 有部分风格暴露，可接受
保留率 < 50% → 主要是市值/行业代理，风险大
"""
from __future__ import annotations

import numpy as np
import polars as pl

from 数据与引擎 import Context, chart_path, log, load_industry_asof
from 测试_IC import rank_ic


# ---------------------------------------------------------------- 中性化回归（本测试项的核心逻辑）
def neutralize_ic(pool: pl.DataFrame, fcol: str, hcol: str,
                  days: list) -> tuple[pl.DataFrame, pl.DataFrame]:
    """每日截面 OLS：factor ~ 1 + log(流通市值) + 行业哑变量，取残差算 IC。
    返回 (中性化后残差表, 原始IC vs 中性化IC 对照表)。"""
    sub = (
        pool.filter(pl.col("trade_date").is_in(days))
        .select("trade_date", "stock_code", fcol, hcol, "S_DQ_NEG_MARKET_VALUE")
        .drop_nulls()
        .drop_nans()
        .sort(["stock_code", "trade_date"])
    )
    joined = load_industry_asof(sub)
    log(f"行业匹配: {joined.height:,} / {sub.height:,} 行有行业归属")

    resid_parts = []
    for _date, g in joined.group_by("trade_date", maintain_order=True):
        y = g[fcol].to_numpy().astype("float64")
        logmv = np.log(g["S_DQ_NEG_MARKET_VALUE"].to_numpy().astype("float64"))
        inds = g["FirstIndustryName"].to_numpy()
        cats = sorted(set(inds))
        cols = [np.ones(len(y)), logmv]
        for c in cats[1:]:      # 去掉一个基准类，避免共线
            cols.append((inds == c).astype("float64"))
        X = np.column_stack(cols)
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ beta
        resid_parts.append(
            g.select("trade_date", "stock_code", hcol)
             .with_columns(pl.Series("factor_neu", resid))
        )

    neu = pl.concat(resid_parts)
    ic_raw = rank_ic(pool, fcol, hcol, days).rename({"ic": "ic_raw"})
    ic_neu = (
        neu.drop_nulls()
        .drop_nans()
        .group_by("trade_date")
        .agg(pl.corr("factor_neu", hcol, method="spearman").alias("ic_neu"))
        .sort("trade_date")
        .drop_nulls()
        .drop_nans()
    )
    cmp = ic_raw.join(ic_neu, on="trade_date", how="inner").sort("trade_date")
    return neu, cmp


def run(ctx: Context) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    try:
        neu, cmp = neutralize_ic(ctx.pool, ctx.fcol, ctx.hcol, ctx.days)
    except Exception as e:      # SVD 不收敛等
        log(f"中性化失败（不阻断）：{type(e).__name__}: {e}")
        return {"ok": False, "error": str(e)}

    if cmp.height < 20:
        log("中性化对照样本不足，跳过")
        return {"ok": False}

    raw = float(cmp["ic_raw"].mean())
    neu_mean = float(cmp["ic_neu"].mean())
    keep = abs(neu_mean) / abs(raw) if abs(raw) > 1e-9 else float("nan")

    fig, ax = plt.subplots(figsize=(10, 3.4))
    ax.plot(range(cmp.height), cmp["ic_raw"].to_numpy(), lw=0.9,
            color="#85B7EB", label="raw IC")
    ax.plot(range(cmp.height), cmp["ic_neu"].to_numpy(), lw=0.9,
            color="#D85A30", alpha=0.85, label="industry+size neutralized IC")
    ax.axhline(0, color="#888780", lw=0.5)
    ax.set_title(f"{ctx.name}｜中性化前后 IC 对照")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(chart_path(ctx, "neutralize_compare"), dpi=110)
    plt.close(fig)

    log(f"原始 IC {raw:+.4f} → 中性化后 {neu_mean:+.4f}（保留 {keep * 100:.0f}%）")
    return {"ok": True, "ic_raw": raw, "ic_neu": neu_mean,
            "keep": keep, "periods": cmp.height, "compare": cmp}


def to_markdown(ctx: Context, res: dict) -> str:
    if not res.get("ok"):
        return ("## 4. 行业 + 市值中性化对照\n\n"
                f"未能完成（{res.get('error', '数据不足')}），不阻断评估。\n")
    keep = res["keep"]
    if keep >= 0.8:
        verdict = "✅ 信号很纯，主要是真 alpha"
    elif keep >= 0.5:
        verdict = "⚠️ 有部分风格暴露（市值/行业），可接受但仍需警惕"
    else:
        verdict = "❌ 主要靠市值/行业暴露支撑，风格反转时容易失效"
    L = ["## 4. 行业 + 市值中性化对照（真 alpha 检验）\n",
         "| 指标 | 数值 |", "|---|---|",
         f"| 原始 IC Mean | {res['ic_raw']:+.4f} |",
         f"| 中性化后 IC Mean | {res['ic_neu']:+.4f} |",
         f"| **IC 保留率** | **{keep * 100:.0f}%** |",
         f"| 对照期数 | {res['periods']} |",
         "",
         f"**判定：{verdict}**",
         "",
         "> 保留率 = 中性化后 IC / 原始 IC。它衡量「因子里有多少是真选股能力、"
         "有多少只是押注大小盘和行业」。\n"]
    return "\n".join(L)
