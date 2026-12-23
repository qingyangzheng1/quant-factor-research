#!/bin/bash
# 单轮完整流程：GP 跑完 → 归位 → 入库 → 清理。前台同步，退出码即结束信号。
# 用法: ./一轮挖掘.sh <mode> <fields> <topic> <seed> [pop] [extra_args]
# 例:   ./一轮挖掘.sh ts full full 18 80 "--price-gate 0"
set -u
PY="${PYTHON:-python}"
CODE="$(cd "$(dirname "$0")" && pwd)"
R="$CODE/../结果"
cd "$CODE" || exit 1
mkdir -p "$R/运行中/数据" "$R/运行中/日志"

MODE="${1:?mode required}"
FIELDS="${2:?fields required}"
TOPIC="${3:?topic required}"
SEED="${4:-18}"
POP="${5:-60}"
EXTRA="${6:-}"

TS=$(date +%Y%m%d-%H%M)
OUT="$R/运行中/数据/GP—${MODE}—${TOPIC}—${TS}.json"
LOG="$R/运行中/日志/GP—${MODE}—${TOPIC}—${TS}.log"

echo "[$(date '+%F %T')] ===== 开始 ${MODE}/${TOPIC} seed=${SEED} pop=${POP} ${EXTRA} ====="

# shellcheck disable=SC2086
"$PY" 遗传规划挖掘.py --mode "$MODE" --fields "$FIELDS" --seed "$SEED" \
    --clear-from 2 --clear-every 2 --clear-keep 1 \
    --pop "$POP" --gens 20 --keeper 6.0 --out "$OUT" $EXTRA > "$LOG" 2>&1
RC=$?
echo "[$(date '+%F %T')] GP 退出码 $RC"

[ "$RC" -ne 0 ] && { echo "[$(date '+%F %T')] GP 异常，跳过收尾"; exit "$RC"; }

BATCH="${TS}-GP${MODE}${TOPIC}"
B="$R/$BATCH"
mkdir -p "$B/报告" "$B/数据" "$B/日志"
if [ -f "$OUT" ]; then
    mv "$OUT" "$B/数据/"
else
    echo "[$(date '+%F %T')] 无产出文件，结束"; exit 0
fi
[ -f "$LOG" ] && mv "$LOG" "$B/日志/"

echo "[$(date '+%F %T')] 归位 $BATCH"
"$PY" 因子入库.py --batch "$BATCH" --apply 2>&1 | tail -18
[ "${PIPESTATUS[0]}" -ne 0 ] && { echo "[$(date '+%F %T')] 入库失败"; exit 1; }
"$PY" 因子库清理.py --apply 2>&1 | tail -8
[ "${PIPESTATUS[0]}" -ne 0 ] && { echo "[$(date '+%F %T')] 清理失败"; exit 1; }
echo "[$(date '+%F %T')] ===== 完成 $BATCH ====="
