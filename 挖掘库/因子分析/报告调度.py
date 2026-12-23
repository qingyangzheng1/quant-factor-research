#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""统一调度器 报告调度.py
==========================

把「参数解析 → 数据准备 → 依次跑测试 → 生成报告」这套流程收在一处。
截面 / 时序 `截面因子体检.py` 与 `时序因子体检.py` 只声明 **TESTS 清单**，不再各写一遍流程。

调用方（`截面因子体检.py`、`时序因子体检.py`）：

    import sys; sys.path.insert(0, ".")
    from 报告调度 import run
    import 测试_IC, 测试_分组, ...

    TESTS = [("ic", "IC 三件套", test_ic), ...]

    if __name__ == "__main__":
        run(TESTS, factor_type="cs", description="截面因子全量测试")
"""
from __future__ import annotations

import argparse
import sys
import time
import traceback
from pathlib import Path

BASE = Path(__file__).resolve().parent          # 挖掘库/因子分析/
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

import 数据与引擎 as common                         # noqa: E402


# 每个测试项对应的图（用 common.CHART_FILES 里的逻辑名），按此顺序插在该项表格下方
_CHART_MAP = {
    "ts_ic":      ["ts_ic_hist"],
    "ic":         ["ic_series", "ic_hist"],
    "group":      ["group_mean_ret", "group_cumret"],
    "industry":   ["industry_ic"],
    "turnover":   ["turnover"],
    "decay":      ["ic_decay"],
    "signal":     ["signal_decay", "signal_marginal"],
    "top":        [],
    "neutralize": ["neutralize_compare"],
}


def _img_html(path: Path, width: int = 660) -> str:
    """图片以相对路径引用 charts/ 下的文件。

    早先用 base64 内嵌，会让 report.md 出现十几万字符的单行，
    VS Code 打开时表现为一整屏"乱码"且严重卡顿。
    改为外置引用后：图仍然紧跟对应表格（预览效果一致），
    而 report.md 从约 700 KB 降到 30 KB，源码可读、可搜索、可 diff。
    """
    if not path.is_file():
        return ""
    return f"\n![{path.stem}](charts/{path.name})\n"


def _build_parser(description: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--expression", default=None,
                    help="因子表达式。首次运行必填；之后可省略，"
                         "工具会自动读取该因子已存 meta.json 里的表达式")
    ap.add_argument("--name", default=None, help="因子名（也是结果目录名）")
    ap.add_argument("--fields", action="store_true",
                    help="只列出四张表的全部可写字段，然后退出")
    ap.add_argument("--start", default=common.START, help="评估起点")
    ap.add_argument("--end", default=common.END, help="评估终点")
    ap.add_argument("--holding", type=int, default=common.HOLDING,
                    help="持有期（交易日）")
    ap.add_argument("--groups", type=int, default=common.GROUPS, help="分组数")
    ap.add_argument("--warmup-days", type=int, default=None,
                    help="向前多加载多少自然日用于算因子。"
                         "默认新因子 60，复跑沿用 meta.json 里的值")
    ap.add_argument("--cost-rate", type=float, default=0.00205,
                    help="单边交易成本（小数）")
    ap.add_argument("--no-mv-filter", action="store_true",
                    help="关闭市值≥25亿过滤（仅 A/B 对照）")
    ap.add_argument("--skip", default="",
                    help="跳过测试项，逗号分隔，如 industry,neutralize")
    ap.add_argument("--top-days", type=int, default=0,
                    help="榜单默认取评价区间首日+末日；>0 时在中间另匀抽 N 天")
    ap.add_argument("--outdir", default=None,
                    help="自定义结果目录（相对路径按本类型工作区解析）。"
                         "默认写 <类型>/<--name>/")
    ap.add_argument("--theory", default="",
                    help="因子的理论来源/经济逻辑，写入 meta.json。"
                         "不填则沿用已有值")
    return ap


def print_fields() -> None:
    """列出四张表的全部可写字段，供设计因子时查名。"""
    total = 0
    for name, cols in common.available_fields().items():
        total += len(cols)
        print(f"\n【{name}】{len(cols)} 列")
        for i in range(0, len(cols), 3):
            print("  " + "".join(f"{c:<34}" for c in cols[i:i + 3]).rstrip())
    print(f"\n合计 {total} 个可写字段。公式中字段名须与上表完全一致（区分大小写）。")


def run(tests: list, factor_type: str, description: str) -> None:
    """完整流程入口。tests = [(key, label, module), ...]"""
    ap = _build_parser(description)
    args = ap.parse_args()

    if args.fields:
        print_fields()
        return
    if not args.name:
        ap.error("必须提供 --name（或用 --fields 查看可写字段）")

    expression = args.expression
    outdir = args.outdir
    meta = None

    if not expression:
        # 只给名字 → 从已存 meta.json 里取回表达式与目录
        meta, path = common.find_meta(args.name, factor_type)
        if meta is None:
            ap.error(f'未找到名为「{args.name}」的因子。\n'
                     f'  首次运行请带上表达式：python 截面因子体检.py --name "{args.name}" '
                     f'--expression "因子公式"\n'
                     f'  之后只需写 --name，工具会自动读取已存表达式。')
        expression = meta.get("formula") or meta["expression"]
        if outdir is None:
            outdir = str(path)
        common.log(f"复用已存表达式（{path.relative_to(common.ROOT)}）：{expression}")
        if meta.get("type") not in (None, factor_type):
            print(f"⚠️ 该因子原声明为 {meta.get('type')}，本次按 {factor_type} 评估")
    else:
        old, path = common.find_meta(args.name, factor_type)
        if old is not None:
            meta = old
            if args.outdir is None and (old.get("formula") or old.get("expression")) != expression:
                print(f"⚠️ 已存在同名因子且表达式不同：{path}\n   本次运行会覆盖它。")

    t0 = time.time()
    skip = {s.strip() for s in args.skip.split(",") if s.strip()}

    ctx = common.prepare(
        name=args.name, expression=expression, factor_type=factor_type,
        start=args.start, end=args.end, holding=args.holding,
        groups=args.groups,
        warmup_days=(args.warmup_days if args.warmup_days is not None
                     else int((meta or {}).get("warmup_days")
                              or common.DEFAULT_WARMUP)),
        mv_filter=not args.no_mv_filter, outdir=outdir,
        theory=args.theory,
    )
    ctx.params["cost_rate"] = args.cost_rate

    results: dict[str, dict] = {}
    for key, label, mod in tests:
        if key in skip:
            common.log(f"[跳过] {label}")
            continue
        common.log(f"▶ {label}")
        try:
            if key == "top":
                results[key] = mod.run(ctx, n_days=args.top_days)
            elif key == "turnover":
                results[key] = mod.run(ctx, cost_rate=args.cost_rate)
            else:
                results[key] = mod.run(ctx)
        except Exception as e:                       # 单项失败不阻断整体
            common.log(f"[失败] {label}: {type(e).__name__}: {e}")
            traceback.print_exc()
            results[key] = {"ok": False, "error": f"{type(e).__name__}: {e}"}

    _write_report(ctx, results, tests, t0)
    _print_summary(ctx, results, t0)


def _write_report(ctx: common.Context, R: dict, tests: list, t0: float) -> None:
    type_label = "截面因子 cs" if ctx.factor_type == "cs" else "时序因子 ts"
    # 兼容两种命名：旧「波动类—20日反转」与新「截面—波动类—20日反转」
    _p = ctx.name.split("—")
    cat = _p[1] if len(_p) > 2 else (_p[0] if len(_p) > 1 else "—")
    L = [f"# 因子分析报告：{ctx.name}\n",
         "| 项目 | 内容 |",
         "|---|---|",
         f"| 因子名称 | {ctx.name} |",
         f"| 因子类别 | {cat} |",
         f"| 计算公式 | `{ctx.expression}` |",
         f"| 因子类型 | {type_label} |",
         f"| 评价区间 | {ctx.start} ~ {ctx.end} |",
         f"| 持有期 | {ctx.holding} 日（T+1 收益） |",
         f"| 股票池 | 全市场 A 股 {ctx.n_stocks:,} 只（流通市值 ≥ 25 亿 · 股价 ≥ 5 元 · 剔除停牌） |",
         f"| 数据处理 | 仅做股票池过滤；因子值未做去极值、标准化、中性化（交由平台框架处理） |",
         f"| 默认参数 | 分组 {ctx.groups} 组 · 调仓间隔 = 持有期 · 单边成本 {ctx.params.get('cost_rate', 0.00205) * 100:.3f}% |",
         f"| 调仓日数 | {ctx.n_days} 个截面 |",
         f"| 更新时间 | {time.strftime('%Y-%m-%d %H:%M')}（耗时 {time.time() - t0:.0f}s） |",
         "", "---\n"]

    L.append("## 总览\n")
    L.append("| 检查项 | 数值 | 判定 |")
    L.append("|---|---|---|")
    L.extend(_summary_rows(R))
    L.append("")
    L.extend(_verdict(R))
    L.append("")

    # 时序因子专属提示：时序 IC vs 截面 IC 的强弱关系
    ts = R.get("ts_ic")
    ic_s = (R.get("ic") or {}).get("stats")
    if ts and ts.get("ok") and ic_s:
        gap = abs(ts["ic_mean"]) - abs(ic_s["ic_mean"])
        if gap > 0.01 and abs(ic_s["ic_mean"]) < 0.02:
            L.append("> ⚠️ **时序 IC 明显强于截面 IC**：该因子能刻画个股自身节奏，"
                     "但选不出强势股——对多头组合帮助有限，提交前需谨慎。\n")
        elif gap < -0.01:
            L.append("> ℹ️ **截面 IC 强于时序 IC**：它在跨股票选股上更有效，"
                     "可能更适合声明为 cs 因子。\n")
        else:
            L.append("> 时序 IC 与截面 IC 强度接近，两条路都成立。\n")

    for key, label, mod in tests:
        r = R.get(key)
        if r is None:
            L.append(f"## {label}\n\n已跳过。\n")
            continue
        try:
            md = mod.to_markdown(ctx, r)
            # 版式统一为「图 → 表 → 结论」：图插在小节标题之后、表格之前
            imgs = [_img_html(ctx.charts / common.CHART_FILES[k])
                    for k in _CHART_MAP.get(key, [])]
            imgs = [x for x in imgs if x]
            if imgs:
                lines = md.split("\n")
                for i, ln in enumerate(lines):
                    if ln.startswith("## "):
                        lines.insert(i + 1, "\n" + "\n".join(imgs))
                        break
                md = "\n".join(lines)
            L.append(md)
        except Exception as e:
            L.append(f"## {label}\n\n报告生成失败：{type(e).__name__}: {e}\n")

    # 图在 charts/ 下，报告里按相对路径引用（不内嵌，避免超长行）

    L.append("## 产物清单\n")
    for p in sorted(ctx.outdir.iterdir()):
        if p.is_file():
            L.append(f"- `{p.name}`")
    L.append("- `charts/`（本次分析的全部图表）")
    L.append("")

    (ctx.outdir / "report.md").write_text("\n".join(L), encoding="utf-8")


def _verdict(R: dict) -> list[str]:
    """把八项测试翻译成人话：哪项合格、哪项是短板、这因子到底能不能用。"""
    s = (R.get("ic") or {}).get("stats") if (R.get("ic") or {}).get("ok") else None
    gp = R.get("group") or {}
    nz = R.get("neutralize") or {}
    tv = R.get("turnover") or {}
    ind = R.get("industry") or {}
    dc = R.get("decay") or {}

    L = ["**各项判读**\n"]
    bad: list[str] = []
    if s:
        a, t, ir = abs(s["ic_mean"]), abs(s["t_stat"]), abs(s["icir"])
        lvl = "合格" if a >= 0.03 else ("偏弱但可用" if a >= 0.02 else "不足")
        sig = "显著" if t >= 3 else ("勉强显著" if t >= 2 else "不显著")
        stab = "较稳定" if ir >= 0.5 else ("一般" if ir >= 0.3 else "波动较大")
        L.append(f"- **预测力**：IC {s['ic_mean']:+.4f}（{lvl}），"
                 f"t {s['t_stat']:+.2f}（{sig}），ICIR {s['icir']:+.3f}（{stab}）。")
        if a < 0.02 or t < 2:
            bad.append("预测力不足")
    if gp.get("ok"):
        L.append(f"- **收益形态**：五组{gp['monotonic']}，"
                 f"多空年化 {gp['ls_ann'] * 100:+.2f}%，夏普 {gp['sharpe']:.2f}，"
                 f"最大回撤 {gp['mdd'] * 100:.1f}%。")
        if gp["monotonic"] == "非单调":
            bad.append("分组非单调")
    if ind.get("ok"):
        L.append(f"- **适用范围**：{ind['n_industries']} 个行业中 "
                 f"{ind['same_sign'] * 100:.0f}% 与全市场同向。")
        if ind["same_sign"] < 0.7:
            bad.append("效果依赖行业")
    if nz.get("ok"):
        L.append(f"- **alpha 纯度**：市值+行业中性化后 IC 保留 "
                 f"{nz['keep'] * 100:.0f}%。")
        if nz["keep"] < 0.5:
            bad.append("主要靠风格暴露")
    if tv.get("ok"):
        L.append(f"- **可交易性**：月化换手 {tv['monthly'] * 100:.0f}%，"
                 f"估算月成本 {tv['cost_month'] * 100:.2f}%。")
        if tv["monthly"] > 1.0:
            bad.append("换手过高")
    if dc.get("ok"):
        L.append(f"- **时间尺度**：IC 峰值落在 {dc['peak_h']} 日。")

    if not s:
        v = "数据不足，无法判定。"
    elif "预测力不足" in bad:
        v = "**无有效信号，不建议提交。**"
    elif bad:
        v = (f"**信号真实，但存在短板（{'、'.join(bad)}）——"
             f"进因子库可以，单独实盘不行。**")
    else:
        v = "**各项指标达标，可进因子库，并可作为实盘候选。**"
    L.append(f"\n**综合判定**：{v}\n")
    return L


def _summary_rows(R: dict) -> list[str]:
    """摘要表行；cs/ts 共用，ts 多两行时序 IC。"""
    rows: list[str] = []

    def mark(cond: bool) -> str:
        return "PASS" if cond else "WARN"

    ts = R.get("ts_ic")
    if ts and ts.get("ok"):
        rows.append(f"| **时序 IC 均值** | **{ts['ic_mean']:+.4f}** | "
                    f"{mark(abs(ts['ic_mean']) > 0.02)} |")
        rows.append(f"| 时序 IC>0 股票占比 | {ts['win_rate'] * 100:.0f}% | "
                    f"{mark(abs(ts['win_rate'] - 0.5) > 0.05)} |")

    ic = R.get("ic")
    ic_s = ic.get("stats") if ic and ic.get("ok") else None
    if ic_s:
        prefix = "截面 " if ts else ""
        rows.append(f"| {prefix}IC 强度 | {ic_s['ic_mean']:+.4f} | "
                    f"{mark(abs(ic_s['ic_mean']) > 0.02)} |")
        rows.append(f"| {prefix}IC 显著性 (t) | {ic_s['t_stat']:+.2f} | "
                    f"{mark(abs(ic_s['t_stat']) > 2)} |")
        rows.append(f"| {prefix}IC 稳定性 (ICIR) | {ic_s['icir']:+.3f} | "
                    f"{mark(abs(ic_s['icir']) > 0.3)} |")

    gp = R.get("group") or {}
    if gp.get("ok"):
        rows.append(f"| 分组单调性 | {gp['monotonic']} | "
                    f"{mark(gp['monotonic'] != '非单调')} |")
        rows.append(f"| 多空年化 | {gp['ls_ann'] * 100:+.2f}% | "
                    f"{mark(abs(gp['ls_ann']) > 0.05)} |")

    ind = R.get("industry") or {}
    if ind.get("ok"):
        rows.append(f"| 行业同向占比 | {ind['same_sign'] * 100:.0f}% | "
                    f"{mark(ind['same_sign'] > 0.7)} |")

    nz = R.get("neutralize") or {}
    if nz.get("ok"):
        rows.append(f"| 中性化后 IC 保留率 | {nz['keep'] * 100:.0f}% | "
                    f"{mark(nz['keep'] > 0.5)} |")

    # 总览行序 = 正文章节顺序，避免"总览先于正文出现结论"
    dc = R.get("decay") or {}
    if dc.get("ok"):
        rows.append(f"| IC 峰值持有期 | {dc['peak_h']} 日 | 参考 |")

    tv = R.get("turnover") or {}
    if tv.get("ok"):
        rows.append(f"| 月化换手 | {tv['monthly'] * 100:.0f}% | "
                    f"{mark(tv['monthly'] <= 1.0)} |")

    return rows


def _print_summary(ctx: common.Context, R: dict, t0: float) -> None:
    ic = R.get("ic")
    ic_s = ic.get("stats") if ic and ic.get("ok") else None
    ts = R.get("ts_ic")
    gp = R.get("group") or {}
    nz = R.get("neutralize") or {}

    print("\n" + "=" * 66)
    print(f"{ctx.name}（{ctx.factor_type}）分析完成（{time.time() - t0:.0f}s）")
    if ts and ts.get("ok"):
        print(f"  时序 IC {ts['ic_mean']:+.4f}"
              f"（ICIR {ts['icir']:+.3f}, {ts['n_stocks']} 只）")
    if ic_s:
        print(f"  截面 IC {ic_s['ic_mean']:+.4f} | ICIR {ic_s['icir']:+.3f} | "
              f"t {ic_s['t_stat']:+.2f} | p {ic_s['p_value']:.2e}")
    if gp.get("ok"):
        print(f"  单调性 {gp['monotonic']} | 多空年化 {gp['ls_ann'] * 100:+.2f}%")
    if nz.get("ok"):
        print(f"  中性化后 IC {nz['ic_neu']:+.4f}"
              f"（保留 {nz['keep'] * 100:.0f}%）")
    print(f"  报告：{ctx.outdir / 'report.md'}")
    print("=" * 66)
