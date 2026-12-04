#!/usr/bin/env bash
# 交付前一键自测：
#   1) pytest 全部用例（含晚到样本、重领、重复确认、配额、空/结束、短包拆包）
#   2) 启动 uvicorn
#   3) 运行标准库样例客户端打真实 HTTP（主流程 + 短包拆包 OOM 续领）
#
# 用法：
#   PYTHON=/tmp/packvenv/bin/python bash scripts/run_selftest.sh
# 或在已安装 requirements.txt + requirements-dev.txt 的环境直接：
#   bash scripts/run_selftest.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON:-python3}"
PORT="${PORT:-8000}"
BASE="http://127.0.0.1:${PORT}"
LOG="/tmp/pack-uvicorn-${PORT}.log"

cd "$ROOT"

echo "==> [1/4] 运行 pytest"
"$PYTHON_BIN" -m pytest tests/ -q

echo "==> [2/4] 启动 uvicorn :${PORT}（日志 ${LOG}）"
"$PYTHON_BIN" -m uvicorn app.main:app --host 127.0.0.1 --port "$PORT" >"$LOG" 2>&1 &
SRV_PID=$!
cleanup() { kill "$SRV_PID" 2>/dev/null || true; wait "$SRV_PID" 2>/dev/null || true; }
trap cleanup EXIT

for _ in $(seq 1 50); do
  if curl -fsS "$BASE/healthz" >/dev/null 2>&1; then break; fi
  sleep 0.2
done
curl -fsS "$BASE/healthz" >/dev/null || { echo "服务启动失败，日志："; cat "$LOG"; exit 1; }
echo "    健康检查通过：$BASE/healthz"

echo "==> [3/4] 运行端到端样例客户端（主流程：晚到/重领/确认/配额）"
"$PYTHON_BIN" examples/demo_client.py "$BASE"

echo "==> [4/4] 运行短包拆包样例客户端（OOM 拆包/回执/短包续领/超长/迟到原包确认）"
"$PYTHON_BIN" examples/split_demo.py "$BASE"

echo "==> 自测全部完成"
