#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""时序因子体检 时序因子体检.py
===============================

**只做一件事：声明时序因子要跑哪些测试项**，流程与报告交给 `报告调度.py`。

与截面版的唯一区别：**多一项「时序 IC」**（每只股票独立算 IC，衡量能否预测自身走势）。

测试项（9 项，顺序 = 报告章节顺序）
----------------------------------
1. **时序 IC（ts 核心）**       6. IC 衰减曲线
2. IC 三件套（截面，看能否选股） 7. 买入信号衰减
3. 分组回测                     8. 换手率
4. 行业 IC（ts 参考价值有限）    9. 因子值榜单
5. 行业+市值中性化对照

用法
----
    cd 挖掘库/因子分析
    python 时序因子体检.py --expression "因子公式" --name 因子名
    python 时序因子体检.py --expression "..." --name x --skip industry,neutralize

输出
----
`因子库/时序因子/<因子名>/`（与因子同目录，重跑覆盖）
    report.md / charts/ / top_stocks.csv
"""
from __future__ import annotations

import sys
sys.dont_write_bytecode = True          # 不在 因子分析/ 下生成 __pycache__
from pathlib import Path

HERE = Path(__file__).resolve().parent          # 挖掘库/因子分析/
sys.path.insert(0, str(HERE))

import 测试_时序IC as test_timeseries_ic       # noqa: E402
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
# 与截面版的差别只有第一行：多一项「时序 IC」。
TESTS = [
    # 顺序 = 报告章节顺序：先只依赖 T+1 收益的四项，再引入多持有期的两项，
    # 最后是成本与质检。任何一节都不引用后面才出现的结论。
    ("ts_ic",      "时序 IC（ts 核心）", test_timeseries_ic),
    ("ic",         "IC 三件套",          test_ic),
    ("group",      "分组回测",            test_group),
    ("industry",   "行业 IC",             test_industry_ic),
    ("neutralize", "中性化对照",           test_neutralize),
    ("decay",      "IC 衰减",             test_decay),
    ("signal",     "买入信号衰减",         test_signal_decay),
    ("turnover",   "换手率",              test_turnover),
    ("top",        "因子值榜单",           test_top_stocks),
]

if __name__ == "__main__":
    run(TESTS, factor_type="ts", description="时序因子全量测试（9 项）")
