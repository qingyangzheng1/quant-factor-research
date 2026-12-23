#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""截面因子体检 截面因子体检.py
===============================

**只做一件事：声明截面因子要跑哪些测试项**，流程与报告交给 `报告调度.py`。

测试项（8 项，顺序 = 报告章节顺序）
----------------------------------
1. IC 三件套（含 p 值）        5. IC 衰减曲线（定持有期）
2. 分组回测（单调性/多空）      6. 买入信号衰减（实盘视角）
3. 行业 IC（申万一级，31 个）   7. 换手率（月化 + 成本）
4. 行业+市值中性化对照          8. 因子值榜单（逻辑自检）

用法
----
    cd 挖掘库/因子分析
    python 截面因子体检.py --expression "因子公式" --name 因子名
    python 截面因子体检.py --expression "..." --name x --holding 20
    python 截面因子体检.py --expression "..." --name x --skip industry,neutralize

输出
----
`因子库/截面因子/<因子名>/`（与因子同目录，重跑覆盖）
    report.md / charts/ / top_stocks.csv
"""
from __future__ import annotations

import sys
sys.dont_write_bytecode = True          # 不在 因子分析/ 下生成 __pycache__
from pathlib import Path

HERE = Path(__file__).resolve().parent          # 挖掘库/因子分析/
sys.path.insert(0, str(HERE))

import 测试_IC as test_ic                      # noqa: E402
import 测试_分组 as test_group                 # noqa: E402
import 测试_行业IC as test_industry_ic         # noqa: E402
import 测试_换手率 as test_turnover            # noqa: E402
import 测试_IC衰减 as test_decay               # noqa: E402
import 测试_信号衰减 as test_signal_decay      # noqa: E402
import 测试_因子榜单 as test_top_stocks        # noqa: E402
import 测试_中性化 as test_neutralize          # noqa: E402
from 报告调度 import run                       # noqa: E402

# ---------------------------------------------------------------- 测试清单
# 格式：(key, 中文名, 模块)。key 同时用于 --skip 参数。
TESTS = [
    # 顺序 = 报告章节顺序：先只依赖 T+1 收益的四项，再引入多持有期的两项，
    # 最后是成本与质检。任何一节都不引用后面才出现的结论。
    ("ic",         "IC 三件套",        test_ic),
    ("group",      "分组回测",          test_group),
    ("industry",   "行业 IC",           test_industry_ic),
    ("neutralize", "中性化对照",         test_neutralize),
    ("decay",      "IC 衰减",           test_decay),
    ("signal",     "买入信号衰减",       test_signal_decay),
    ("turnover",   "换手率",            test_turnover),
    ("top",        "因子值榜单",         test_top_stocks),
]

if __name__ == "__main__":
    run(TESTS, factor_type="cs", description="截面因子全量测试（8 项）")
