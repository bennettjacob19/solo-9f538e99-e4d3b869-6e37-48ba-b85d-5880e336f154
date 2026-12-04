#!/usr/bin/env bash
# 短包拆包（OOM 续领）curl 走查脚本：可逐段复制到终端或在 /docs 按相同请求操作。
# 用法：bash examples/curl_split_walkthrough.sh [BASE_URL]
#   BASE_URL=http://127.0.0.1:8000 bash examples/curl_split_walkthrough.sh
set -euo pipefail

BASE="${1:-${BASE:-http://127.0.0.1:8000}}"
PY="${PYTHON:-python3}"

echo "==> 0. 健康检查（交互式文档：$BASE/docs，tags=split）"
curl -sS "$BASE/healthz"; echo

TS="$(date +%s)"
RID="curl-split-${TS}"
echo "==> 1. 开轮 $RID：原包长 24，min_tokens=1（领到即封），配额 32"
curl -sS -X POST "$BASE/rounds" -H 'Content-Type: application/json' -d "{
  \"round_id\":\"$RID\",\"pack_len\":24,\"min_tokens\":1,
  \"claim_wait_seconds\":0.5,\"max_unconfirmed_samples\":32
}" | "$PY" -m json.tool

echo "==> 2. 提交 4 条样本：长度 6/4/5/3（合计 18 <= 24，将同入 p1）"
for spec in 'sp-001|101,102,103,104,105,106' \
            'sp-002|201,202,203,204' \
            'sp-003|301,302,303,304,305' \
            'sp-004|401,402,403'; do
  SID="${spec%%|*}"; TOKS="${spec##*|}"
  JSON_TOKS="[$(echo "$TOKS" | sed 's/,/, /g')]"
  curl -sS -X POST "$BASE/rounds/$RID/samples" -H 'Content-Type: application/json' \
    -d "{\"sample_id\":\"$SID\",\"token_ids\":$JSON_TOKS}" >/dev/null
  echo "    submitted $SID (${#TOKS} chars token list)"
done

echo "==> 3. 训练端领普通包 p1"
curl -sS "$BASE/rounds/$RID/claim" | "$PY" -c '
import sys, json
p = json.load(sys.stdin)
print("  package_no=", p["package_no"], "kind=", p["kind"],
      "samples=", [s["sample_id"] for s in p["samples"]],
      "padding=", p["padding_count"], "wait_ms=", p["wait_ms"])'

echo "==> 4. 显存不足：凭未确认普通包号 1 请求 short_pack_len=8 拆包（回执含短包号+样本编号+split_ms）"
SPLIT_OUT="/tmp/curl-split-${TS}.json"
HTTP_META="$(curl -sS -o "$SPLIT_OUT" -w '%{http_code} %{time_total}' \
  -X POST "$BASE/rounds/$RID/packages/1/split" -H 'Content-Type: application/json' \
  -d '{"short_pack_len":8}')"
echo "  HTTP/time_total: $HTTP_META"
"$PY" -c '
import sys, json
r = json.load(open(sys.argv[1]))
print("  split_ms=", r.get("split_ms"), "replayed=", r.get("replayed"),
      "outstanding=", r.get("outstanding_package_no"), "inflight=", r.get("inflight_sample_count"))
for p in r.get("packages", []):
    print("   p%s -> %s pad=%s" % (p["package_no"], p["sample_ids"], p["padding_count"]))
' "$SPLIT_OUT"

echo "==> 5. 同参数重试拆包：返回原计划 replayed=true（不新建短包）"
curl -sS -X POST "$BASE/rounds/$RID/packages/1/split" -H 'Content-Type: application/json' \
  -d '{"short_pack_len":8}' | "$PY" -c '
import sys, json
r = json.load(sys.stdin)
print("  replayed=", r["replayed"], "replay_count=", r["replay_count"],
      "short_nos=", [p["package_no"] for p in r["packages"]])'

echo "==> 6. 迟到的原包确认 ack p1：result=superseded，提示被短包替换，名额不动"
curl -sS -X POST "$BASE/rounds/$RID/packages/1/ack" | "$PY" -m json.tool

echo "==> 7. 拆包期间生产端照常交样 sp-live（进入普通队列，整组短包确认后才会被领）"
curl -sS -X POST "$BASE/rounds/$RID/samples" -H 'Content-Type: application/json' \
  -d '{"sample_id":"sp-live","token_ids":[901,902,903]}' | "$PY" -c '
import sys, json
r = json.load(sys.stdin)
print("  accepted", r["sample_id"], "queued=", r["queued_samples"],
      "inflight=", r["inflight_sample_count"])'

echo "==> 8. 用原接口 GET /claim 按顺序领短包：首次领取 -> 重领 -> ack，循环 3 次"
for NO in 2 3 4; do
  echo "  -- 短包 p$NO 首次领取 --"
  curl -sS "$BASE/rounds/$RID/claim" | "$PY" -c '
import sys, json
p = json.load(sys.stdin)
print("   claim -> p%s kind=%s index=%s samples=%s pack_len=%s wait_ms=%s prepare_ms=%s replayed=%s" % (
    p["package_no"], p["kind"], p.get("split_index"),
    [s["sample_id"] for s in p["samples"]], p["pack_len"],
    p["wait_ms"], p.get("prepare_ms"), p["replayed"]))'
  echo "  -- 未确认重领同一包 --"
  curl -sS "$BASE/rounds/$RID/claim" | "$PY" -c '
import sys, json
p = json.load(sys.stdin)
print("   replay -> p%s replayed=%s reclaim_count=%s" % (
    p["package_no"], p["replayed"], p["reclaim_count"]))'
  echo "  -- 首次确认当前短包，释放本包名额 --"
  curl -sS -X POST "$BASE/rounds/$RID/packages/$NO/ack" | "$PY" -c '
import sys, json
a = json.load(sys.stdin)
print("   ack p%s -> result=%s advanced=%s released=%s inflight=%s next=%s" % (
    a["package_no"], a["result"], a["advanced"], a["released_sample_count"],
    a["inflight_sample_count"], a.get("next_short_package_no")))'
done

echo "==> 9. 整组确认完，下一次 claim 回到普通队列，领到拆包期间交的 sp-live（普通包 p5）"
curl -sS "$BASE/rounds/$RID/claim" | "$PY" -c '
import sys, json
p = json.load(sys.stdin)
print("  next -> p%s kind=%s samples=%s pack_len=%s" % (
    p["package_no"], p["kind"], [s["sample_id"] for s in p["samples"]], p["pack_len"]))'
curl -sS -X POST "$BASE/rounds/$RID/packages/5/ack" >/dev/null

echo "==> 10. 单条超长自测：len12 样本请求 short_pack_len=8 -> 422 报编号，原包仍可重领"
TID="curl-toolong-${TS}"
curl -sS -X POST "$BASE/rounds" -H 'Content-Type: application/json' -d "{
  \"round_id\":\"$TID\",\"pack_len\":16,\"min_tokens\":1,
  \"claim_wait_seconds\":0.3,\"max_unconfirmed_samples\":8}" >/dev/null
curl -sS -X POST "$BASE/rounds/$TID/samples" -H 'Content-Type: application/json' \
  -d '{"sample_id":"too-long","token_ids":[7,7,7,7,7,7,7,7,7,7,7,7]}' >/dev/null
curl -sS -X POST "$BASE/rounds/$TID/samples" -H 'Content-Type: application/json' \
  -d '{"sample_id":"ok-one","token_ids":[1,2]}' >/dev/null
curl -sS "$BASE/rounds/$TID/claim" >/dev/null
curl -sS -w '\n  HTTP %{http_code}\n' -X POST "$BASE/rounds/$TID/packages/1/split" \
  -H 'Content-Type: application/json' -d '{"short_pack_len":8}'
echo "  -- 原包重领仍返回 p1 --"
curl -sS "$BASE/rounds/$TID/claim" | "$PY" -c '
import sys, json
p = json.load(sys.stdin)
print("  reclaim p%s replayed=%s samples=%s" % (
    p["package_no"], p["replayed"], [s["sample_id"] for s in p["samples"]]))'

echo "==> 11. 原包已确认 -> 首次拆包 409 拒绝"
AID="curl-acked-${TS}"
curl -sS -X POST "$BASE/rounds" -H 'Content-Type: application/json' -d "{
  \"round_id\":\"$AID\",\"pack_len\":10,\"min_tokens\":1,
  \"claim_wait_seconds\":0.3,\"max_unconfirmed_samples\":8}" >/dev/null
curl -sS -X POST "$BASE/rounds/$AID/samples" -H 'Content-Type: application/json' \
  -d '{"sample_id":"only","token_ids":[1,2,3]}' >/dev/null
curl -sS "$BASE/rounds/$AID/claim" >/dev/null
curl -sS -X POST "$BASE/rounds/$AID/packages/1/ack" >/dev/null
curl -sS -w '\n  HTTP %{http_code}\n' -X POST "$BASE/rounds/$AID/packages/1/split" \
  -H 'Content-Type: application/json' -d '{"short_pack_len":2}'

echo "==> 走查完成。交互式复现：$BASE/docs -> split 分组 -> POST /rounds/{round_id}/packages/{package_no}/split"
