#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""测试项 0：时序 IC（时序因子专属）
========================================

测什么
------
**每只股票单独算一次**：把它的因子值序列和自己的未来收益序列做 Spearman 相关，
得到 M 个 IC（M = 股票数）。再汇总这 M 个 IC 的均值与显著性。

和截面 IC 的根本区别
--------------------
| | 截面 IC | 时序 IC（本模块） |
|---|---|---|
| 每次算的是什么 | 同一天，跨股票排序 | 同一只股票，跨时间 |
| 得到多少个 IC | N 个（N = 调仓日数；持有期 1 日时约 1,129） | M 个（M = 股票数，约 4,859） |
| 回答的问题 | 今天谁更强 | 它自己接下来怎么走 |
| ICIR 的分母 | 每日 IC 的跨时间波动 | 每只股票 IC 的跨股票离散度 |

时序因子**必须**同时报两个 IC：
· 时序 IC 高 → 它真的能预测自身走势
· 截面 IC 高 → 它还能用来选股
只有时序 IC 好、截面 IC 差，说明它选不出股票，对组合没帮助。

输出
----
· 时序 IC 均值 / 中位数 / 标准差 / ICIR / t / 胜率 / 有效股票数
· charts/时序IC分布.png
"""
from __future__ import annotations

import numpy as np
import polars as pl

from 数据与引擎 import Context, chart_path, log, p_value


MIN_OBS = 30        # 单只股票至少要这么多个观测点才算 IC


def run(ctx: Context) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sub = (ctx.rebalanced()
            .select("stock_code", "trade_date", ctx.fcol, ctx.hcol)
            .drop_nulls().drop_nans())

    per = (sub.group_by("stock_code")
              .agg(pl.len().alias("n"),
                   pl.corr(ctx.fcol, ctx.hcol, method="spearman").alias("ic"))
              .filter((pl.col("n") >= MIN_OBS)
                      & pl.col("ic").is_not_null() & pl.col("ic").is_finite()))

    if per.height < 30:
        log("时序 IC 有效股票太少，跳过")
        return {"ok": False}

    v = per["ic"].to_numpy().astype("float64")
    mean = float(np.mean(v))
    std = float(np.std(v, ddof=1))
    icir = mean / std if std > 0 else float("nan")
    t = icir * np.sqrt(len(v)) if std > 0 else float("nan")

    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    ax.hist(v, bins=50, color="#CECBF6", edgecolor="#7F77DD", lw=0.4)
    ax.axvline(mean, color="#D85A30", lw=1.5, label=f"mean={mean:+.4f}")
    ax.axvline(0, color="#888780", lw=0.6)
    ax.set_xlabel("per-stock RankIC")
    ax.set_ylabel("number of stocks")
    ax.set_title(f"{ctx.name}｜时序 IC 分布")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(chart_path(ctx, "ts_ic_hist"), dpi=110)
    plt.close(fig)

    log(f"时序 IC：均值={mean:+.4f} 中位={np.median(v):+.4f} "
        f"ICIR={icir:+.3f} t={t:+.2f} 有效股票={len(v)}")
    return {"ok": True, "ic_mean": mean, "ic_median": float(np.median(v)),
            "ic_std": std, "icir": icir, "t_stat": float(t),
            "p_value": p_value(float(t), len(v)),
            "win_rate": float(np.mean(v > 0)),
            "n_stocks": len(v), "table": per}


def to_markdown(ctx: Context, res: dict) -> str:
    if not res.get("ok"):
        return "## 0. 时序 IC\n\n有效股票不足，跳过。\n"
    d = "正向" if res["ic_mean"] > 0 else "负向（须取负）"
    L = ["## 0. 时序 IC（时序因子专属）\n",
         "> 每只股票独立算一次 IC，衡量「它能不能预测自身走势」。"
         "与截面 IC 回答的是不同问题，两者都要看。\n",
         "| 指标 | 数值 |", "|---|---|",
         f"| 时序 IC 均值 | **{res['ic_mean']:+.4f}** |",
         f"| 时序 IC 中位数 | {res['ic_median']:+.4f} |",
         f"| 跨股票标准差 | {res['ic_std']:.4f} |",
         f"| ICIR | {res['icir']:+.3f} |",
         f"| t 值 | {res['t_stat']:+.2f} |",
         f"| p 值 | {res['p_value']:.2e} |",
         f"| IC>0 股票占比 | {res['win_rate'] * 100:.1f}% |",
         f"| 有效股票数 | {res['n_stocks']}（每只至少 {MIN_OBS} 期） |",
         "",
         f"**方向：{d}**",
         "",
         "> ⚠️ **t 值不可直接与截面 IC 的 t 值比较**：时序 IC 的样本是「每只股票一个」，"
         f"共 {res['n_stocks']} 个；但同一市场内股票走势高度相关，**样本并不独立**，"
         "因此 t 值会被系统性放大（常见几十到上百）。判断显著性请看**均值 IC 的量级**"
         "与**IC>0 股票占比**，不要看 t。",
         "",
         "> 判读：时序 IC 显著但**截面 IC 不显著**时，说明这个因子能刻画个股自身节奏，"
         "但选不出强势股——对构建多头组合帮助有限，需谨慎提交。"
         "另需警惕：价格序列自相关会让任何「过去涨跌」类因子天然获得时序 IC，"
         "这不等于真实预测力。\n"]
    return "\n".join(L)
