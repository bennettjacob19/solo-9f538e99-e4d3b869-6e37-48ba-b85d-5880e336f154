#!/usr/bin/env bash
# 用 curl 走一遍完整 API 流程（可逐段复制，或直接运行：bash examples/curl_walkthrough.sh）
set -euo pipefail

BASE="${BASE:-http://127.0.0.1:8000}"
PY="${PYTHON:-python3}"

echo "==> 0. 健康检查（也可直接打开 $BASE/docs 操作）"
curl -sS "$BASE/healthz"; echo

echo "==> 1. 开轮：包长 32(<=256)，期望最低 20 token，领包等待 3s，未确认样本上限 8"
CREATE=$(curl -sS -X POST "$BASE/rounds" -H 'Content-Type: application/json' \
  -d '{"pack_len":32,"min_tokens":20,"claim_wait_seconds":3.0,"max_unconfirmed_samples":8}')
echo "$CREATE"
RID=$(printf '%s' "$CREATE" | "$PY" -c 'import sys,json; print(json.load(sys.stdin)["round_id"])')
echo "ROUND_ID=$RID"

echo "==> 2. 生产端陆续提交编号唯一的 token ID 序列"
curl -sS -X POST "$BASE/rounds/$RID/samples" -H 'Content-Type: application/json' \
  -d '{"sample_id":"s-0001","token_ids":[101,102,103,104,105,106]}'; echo
curl -sS -X POST "$BASE/rounds/$RID/samples" -H 'Content-Type: application/json' \
  -d '{"sample_id":"s-0002","token_ids":[201,202,203,204,205,206,207,208]}'; echo

echo "==> 3. 训练端领包（未达 20 会等新样本，最长 3s；这里直接领，可能等到超时封包）"
curl -sS "$BASE/rounds/$RID/claim" | "$PY" -m json.tool

echo "==> 4. 再次领包：返回同一未确认原包（replayed=true）"
curl -sS "$BASE/rounds/$RID/claim" | "$PY" -c 'import sys,json; p=json.load(sys.stdin); print("package_no=",p["package_no"],"replayed=",p["replayed"],"padding=",p["padding_count"],"wait_ms=",p["wait_ms"])'

echo "==> 5. 凭包号 1 确认，释放名额"
curl -sS -X POST "$BASE/rounds/$RID/packages/1/ack"; echo

echo "==> 6. 重复确认：duplicate=true, advanced=false（不推进）"
curl -sS -X POST "$BASE/rounds/$RID/packages/1/ack"; echo

echo "==> 7. 无样本时领包：轮次进行中 -> 200 status=empty（暂空）"
curl -sS -w '\nHTTP %{http_code}\n' "$BASE/rounds/$RID/claim"

echo "==> 8. 生产端报送完成，再领 -> 410 status=ended（已结束）"
curl -sS -X POST "$BASE/rounds/$RID/finish"; echo
curl -sS -w '\nHTTP %{http_code}\n' "$BASE/rounds/$RID/claim"

echo "==> 完成。交互式文档：$BASE/docs"
