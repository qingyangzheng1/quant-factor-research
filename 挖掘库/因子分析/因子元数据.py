#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""因子元数据维护 因子元数据.py
====================================

只读写各因子目录下的 `meta.json`，**不重跑分析**，所以改「理论来源」零成本。

用法
----
    # 列出全部因子及其理论来源（缺失的会标出来）
    python 因子元数据.py

    # 看某一个因子的完整 meta
    python 因子元数据.py --name "动量类—20日反转"

    # 补写/修改理论来源（只改这一个字段，其余原样保留）
    python 因子元数据.py --name "动量类—20日反转" --theory "短期反转效应……"

注：`截面因子体检.py`/`时序因子体检.py --theory "..."` 也能写，但会顺便重跑一遍分析；
只想补注释时用本脚本更快。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

import 数据与引擎 as common  # noqa: E402


def iter_metas(factor_type: str | None = None):
    """遍历两个工作区下的全部 meta.json；factor_type 可按 cs/ts 过滤。"""
    for d in common.FACTOR_DIRS.values():
        if not d.is_dir():
            continue
        for meta in sorted(d.rglob("meta.json")):
            if "charts" in meta.parts:
                continue
            try:
                m = json.loads(meta.read_text(encoding="utf-8"))
            except Exception:
                continue
            if factor_type and m.get("type") != factor_type:
                continue
            yield m, meta


def missing_fields(m: dict) -> list[str]:
    """meta.json 必填字段（与 prepare() 写盘的 schema 一致）。

    旧版按「五段式」打分，但 direction / caveat 属于报告结论、本来就不写进 meta，
    所以永远不可能 5/5，会把完整因子全标成缺项。
    """
    return [k for k in common.META_FIELDS if not str(m.get(k) or "").strip()]


def cmd_list() -> None:
    rows = list(iter_metas())
    if not rows:
        print("未找到任何因子（还没有 meta.json）。")
        return
    full = sum(1 for m, _ in rows if not missing_fields(m))
    print(f"共 {len(rows)} 个因子，其中 {full} 个字段齐全"
          f"（{' / '.join(common.META_FIELDS)}）\n")
    for m, meta in rows:
        miss = missing_fields(m)
        flag = "  " if not miss else "⚠️"
        rel = meta.parent.relative_to(common.ROOT)
        print(f"{flag} {m.get('name', '?'):<26} [{m.get('type', '?'):<2}] {rel}")
        head = str(m.get("theory_source") or m.get("model") or "（尚未填写理论来源）").strip()
        tail = "齐全" if not miss else "缺 " + "、".join(miss)
        print(f"    {head[:56]}{'…' if len(head) > 56 else ''}   （{tail}）")
    if full < len(rows):
        print("\n补写方式：python 挖掘库/因子分析/因子元数据.py --type cs --name \"因子名\" "
              "--theory \"①理论：…②模型：…③公式：…⑤注意：…\"")


def cmd_show(name: str, factor_type: str | None = None) -> None:
    for m, meta in iter_metas(factor_type):
        if m.get("name") == name:
            print(f"# {meta.relative_to(common.ROOT)}")
            print(json.dumps(m, ensure_ascii=False, indent=2))
            return
    print(f"未找到名为「{name}」的因子")
    sys.exit(1)


def cmd_set(name: str, theory: str, factor_type: str | None = None) -> None:
    hits = [(m, meta) for m, meta in iter_metas(factor_type)
            if m.get("name") == name]
    if not hits:
        print(f"未找到名为「{name}」的因子")
        sys.exit(1)
    if len(hits) > 1:
        print(f"⚠️ 有 {len(hits)} 个同名因子，请用 --type 指定要改哪一个：")
        for _, meta in hits:
            print(f"   {meta.relative_to(common.ROOT)}")
        sys.exit(1)
    m, meta = hits[0]
    tp = common.split_theory(theory)
    # 直接写新 schema 的三个字段；不再产生 theory_direction / theory_caveat 这类死键
    if tp["source"]:
        m["theory_source"] = tp["source"]
    if tp["model"]:
        m["model"] = tp["model"]
    if tp["formula"]:
        m["formula_text"] = tp["formula"]
    if tp["caveat"]:
        old = str(m.get("explain") or "").strip()
        m["explain"] = f"{old}\n注意事项：{tp['caveat']}" if old else tp["caveat"]
    m["updated"] = time.strftime("%Y-%m-%d %H:%M")
    meta.write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"已更新 {meta.relative_to(common.ROOT)}")
    print(f"  理论来源：{m.get('theory_source', '')}")


def main() -> None:
    ap = argparse.ArgumentParser(description="因子元数据维护（读写 meta.json，不重跑分析）")
    ap.add_argument("--name", default=None, help="因子名；配合 --theory 时执行修改")
    ap.add_argument("--theory", default=None, help="新的理论来源文本")
    ap.add_argument("--type", choices=["cs", "ts"], default=None,
                    help="同名因子同时存在于 cs 与 ts 时，用它指定改哪一个")
    args = ap.parse_args()

    if args.name and args.theory is not None:
        cmd_set(args.name, args.theory, args.type)
    elif args.name:
        cmd_show(args.name, args.type)
    else:
        cmd_list()


if __name__ == "__main__":
    main()
