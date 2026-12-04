#!/usr/bin/env python3
"""短包拆包（显存不足 OOM 续领）端到端样例客户端（仅 Python 标准库）。

针对需求的完整演示（打真实运行中的服务，建议先 `docker compose up --build`
或 `uvicorn app.main:app --port 8000`，再 `python examples/split_demo.py`）：

  1. 主轮次：普通包 p1（pack_len=24，4 条样本 [6,4,5,3]，合计 18）；
  2. 训练端报显存不足，凭未确认普通包号 1 请求 short_pack_len=8 拆包：
     回执列出短包号 [2,3,4] 及对应样本编号，按原顺序连续分组；
     回执 split_ms 与短包首次领取 wait_ms/prepare_ms 均报耗时（张量准备计入领取请求）；
  3. 同参数重试拆包 -> 返回同一原计划（replayed=true）；不同长度 -> 409；
  4. 【自测主线 A】迟到的原包确认：ack 原包 1 -> result=superseded，
     提示已被 [2,3,4] 替换，advanced=false、名额不动；
  5. 拆包期间生产端照常交样（sp-live 进入普通队列）；
  6. 训练端用原 GET /claim 按顺序领短包、未确认重领同一包、逐个 ack 释放本包名额；
  7. 整组确认完才从普通队列领到拆包期间提交的 sp-live（普通包 p5）；
  8. 【自测主线 B】单条超长：len12 样本请求 short_pack_len=8 -> 422
     split_sample_too_long 报出编号，原包仍可重领；改用 12 拆包成功；
  9. 原包已确认后首次拆包 -> 409 split_rejected。

用法：
    python examples/split_demo.py [BASE_URL]
    # 或 PACK_API_BASE=http://127.0.0.1:8000 python examples/split_demo.py
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else os.environ.get(
    "PACK_API_BASE", "http://127.0.0.1:8000"
)
TIMEOUT = 20
FAILURES: list[str] = []


def call(method: str, path: str, payload: dict | None = None):
    url = BASE.rstrip("/") + path
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
            raw = resp.read().decode("utf-8")
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return resp.status, (json.loads(raw) if raw else {}), elapsed_ms
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        try:
            body = json.loads(raw)
        except json.JSONDecodeError:
            body = {"raw": raw}
        return exc.code, body, elapsed_ms


def check(condition: bool, message: str) -> None:
    mark = "✅" if condition else "❌"
    print(f"  {mark} {message}")
    if not condition:
        FAILURES.append(message)


def title(text: str) -> None:
    print("\n" + "=" * 78)
    print(text)
    print("=" * 78)


def render_mask(mask: list[list[int]]) -> list[str]:
    return ["".join("#" if v else "." for v in row) for row in mask]


def verify_short_pkg(pkg: dict, short_len: int) -> None:
    length = pkg["pack_len"]
    check(length == short_len, f"短包 {pkg['package_no']} pack_len={length} == 新包长 {short_len}")
    check(len(pkg["token_ids"]) == length, f"token_ids 长度={length}")
    mask = pkg["causal_mask"]
    check(len(mask) == length and all(len(row) == length for row in mask),
          f"causal_mask 形状=[{length}][{length}]")
    check(pkg["padding_count"] == length - pkg["real_token_count"], "padding_count 与真实长度一致")
    for span in pkg["samples"]:
        start, size = span["start"], span["length"]
        for p in range(size):
            i = start + p
            for j in range(start, start + p + 1):
                assert mask[i][j] == 1, "同一样本当前位置及前文必须可见"
            for j in range(start + p + 1, length):
                assert mask[i][j] == 0, "不得看未来/其他样本/填充"
    for i in range(pkg["real_token_count"], length):
        assert sum(mask[i]) == 0, "填充查询行必须全屏蔽"
    for i in range(length):
        if pkg["loss_mask"][i] == 1:
            assert pkg["labels"][i] == pkg["token_ids"][i + 1]
        else:
            assert pkg["labels"][i] == -100


def main() -> int:
    print(f"目标服务：{BASE}（可在浏览器打开 {BASE}/docs 按本脚本顺序点 Try it out 复现）")

    status, health, _ = call("GET", "/healthz")
    check(status == 200 and health.get("status") == "ok", f"健康检查 HTTP {status}")

    ts = int(time.time())

    # ------------------------------------------------------------------
    # 主轮次：普通包 -> OOM 拆包 -> 续领短包
    # ------------------------------------------------------------------
    title("步骤 1：开轮并提交 4 条样本（原包长 24），训练端领普通包 p1")
    rid = f"split-demo-{ts}"
    status, _body, _ = call("POST", "/rounds", {
        "round_id": rid,
        "pack_len": 24,
        "min_tokens": 1,
        "claim_wait_seconds": 0.5,
        "max_unconfirmed_samples": 32,
        "pad_token_id": 0,
    })
    check(status == 200, f"开轮 {rid}（pack_len=24）")

    samples = [
        ("sp-001", [101, 102, 103, 104, 105, 106]),          # len 6
        ("sp-002", [201, 202, 203, 204]),                      # len 4
        ("sp-003", [301, 302, 303, 304, 305]),                # len 5
        ("sp-004", [401, 402, 403]),                          # len 3
    ]  # 合计 18；short_pack_len=8 的期望连续分组：[sp-001] / [sp-002] / [sp-003,sp-004]
    for sid, toks in samples:
        st, bd, _ = call("POST", f"/rounds/{rid}/samples",
                          {"sample_id": sid, "token_ids": toks})
        check(st == 200, f"生产端提交 {sid}（长度 {len(toks)}）HTTP {st}")

    status, p1, claim_ms = call("GET", f"/rounds/{rid}/claim")
    check(status == 200 and p1["package_no"] == 1, f"领到普通包 p1 HTTP {status}")
    check([s["sample_id"] for s in p1["samples"]] == ["sp-001", "sp-002", "sp-003", "sp-004"],
          "p1 按原顺序包含全部 4 条样本")
    print(f"  p1: package_id={p1['package_id']} padding={p1['padding_count']} "
          f"server wait_ms={p1['wait_ms']} client={claim_ms:.1f}ms")

    title("步骤 2：显存不足 —— 凭未确认普通包号 1 请求 short_pack_len=8 拆包")
    status, receipt, split_client_ms = call(
        "POST", f"/rounds/{rid}/packages/1/split", {"short_pack_len": 8}
    )
    print(f"  拆包请求 HTTP {status}；客户端实测 {split_client_ms:.2f} ms；"
          f"回执 split_ms={receipt.get('split_ms')}")
    check(status == 200 and receipt.get("status") == "split", f"拆包成功 HTTP {status}")
    if status != 200:
        print(json.dumps(receipt, ensure_ascii=False, indent=2))
        return _finish(FAILURES)

    expected_map = [["sp-001"], ["sp-002"], ["sp-003", "sp-004"]]
    expected_nos = [2, 3, 4]
    items = receipt["packages"]
    print("  拆包回执（短包号 -> 样本编号）：")
    for item in items:
        print(f"    短包 p{item['package_no']} (组内 {item['split_index']}/"
              f"{item['split_group_size']}, pack_len={item['pack_len']}, "
              f"real={item['real_token_count']}, pad={item['padding_count']}) "
              f"-> 样本 {item['sample_ids']}")
    check([p["package_no"] for p in items] == expected_nos, "回执短包号为全局递增的 [2,3,4]")
    check([p["sample_ids"] for p in items] == expected_map,
          "按原顺序连续分组：[sp-001] / [sp-002] / [sp-003,sp-004]")
    check(receipt["sample_ids"] == ["sp-001", "sp-002", "sp-003", "sp-004"],
          "回执样本编号合起来不重不漏、保持原顺序")
    check(receipt["outstanding_package_no"] == 2, "拆包后未确认槽位移交第 1 个短包 p2")
    check(receipt["split_ms"] >= 0, f"回执报告拆包耗时 split_ms={receipt['split_ms']}")

    title("步骤 3：同参数重试返回原计划；不同长度被 409 拒绝")
    status, retry, retry_ms = call(
        "POST", f"/rounds/{rid}/packages/1/split", {"short_pack_len": 8}
    )
    check(status == 200 and retry["replayed"] is True, "同参数重试 replayed=true")
    check([p["package_no"] for p in retry["packages"]] == expected_nos, "重试返回同一组短包号")
    check(retry["split_ms"] == receipt["split_ms"], "重试沿用首次拆包耗时 split_ms")
    print(f"  重试客户端耗时 {retry_ms:.2f}ms，replay_count={retry['replay_count']}")

    status, conflict, _ = call(
        "POST", f"/rounds/{rid}/packages/1/split", {"short_pack_len": 6}
    )
    check(status == 409 and conflict["error"]["code"] == "split_plan_conflict",
          f"不同短包长重试 -> HTTP 409 split_plan_conflict（实测 {status}）")

    title("步骤 4【自测主线 A】：迟到的原包确认 —— 提示已被短包替换，名额不动")
    status, late_ack, ack_client_ms = call("POST", f"/rounds/{rid}/packages/1/ack")
    print(f"  ack 原包 1 -> HTTP {status}（客户端 {ack_client_ms:.2f}ms）")
    print(f"  响应：{json.dumps(late_ack, ensure_ascii=False)}")
    check(status == 200, "迟到的原包确认仍返回 200（幂等提示而非 5xx）")
    check(late_ack["result"] == "superseded" and late_ack["advanced"] is False,
          "原包 ack：result=superseded、advanced=false（不推进）")
    check(late_ack["superseded"] is True
          and late_ack["replaced_by_package_nos"] == expected_nos,
          f"明确提示原包已被短包 {expected_nos} 替换")
    check(late_ack["released_sample_count"] == 0, "原包确认释放样本数=0（名额不动）")
    check(late_ack["inflight_sample_count"] == 4,
          f"未确认计数仍为 4 条短包样本（实测 {late_ack['inflight_sample_count']}）")

    title("步骤 5：准备/消费短包期间生产端照常交样")
    status, live, _ = call("POST", f"/rounds/{rid}/samples",
                          {"sample_id": "sp-live", "token_ids": [901, 902, 903]})
    check(status == 200 and live["queued_samples"] == 1,
          f"拆包期间提交 sp-live（len3）被接受，进入普通队列（queued={live.get('queued_samples')}）")
    info = call("GET", f"/rounds/{rid}")[1]
    check(info["inflight_sample_count"] == 5,
          f"配额计数=4 条短包样本 + 1 条队列新样本（实测 {info['inflight_sample_count']}）")

    title("步骤 6：训练端用原 GET /claim 按顺序领短包；未确认重领；逐个确认释放本包名额")
    released = [1, 1, 2]
    inflight_after = [4, 3, 1]  # 每确认一个短包后剩余：后续短包样本 + 队列 sp-live
    for i, (want_ids, no, rel, infl) in enumerate(
        zip(expected_map, expected_nos, released, inflight_after)
    ):
        status, pkg, claim_ms = call("GET", f"/rounds/{rid}/claim")
        check(status == 200 and pkg["package_no"] == no,
              f"按顺序首次领取短包 p{no}（组内 {i + 1}/3）HTTP {status}")
        check(pkg["replayed"] is False and pkg["kind"] == "short"
              and pkg["split_of_package_no"] == 1 and pkg["split_index"] == i + 1,
              f"p{no} 标记为 short(split_of=1,index={i + 1})，首次领取 replayed=false")
        check([s["sample_id"] for s in pkg["samples"]] == want_ids,
              f"p{no} 样本顺序={want_ids}")
        check(pkg["pack_len"] == 8 and len(pkg["token_ids"]) == 8, "短包张量补齐到新包长 8")
        check(pkg["wait_ms"] >= 0 and pkg["prepare_ms"] is not None and pkg["prepare_ms"] >= 0,
              f"短包首次领取报耗时：wait_ms={pkg['wait_ms']}（含张量准备），"
              f"prepare_ms={pkg['prepare_ms']}，客户端实测 {claim_ms:.2f}ms")
        verify_short_pkg(pkg, 8)
        if i == 2:
            print("  最后一个短包 p4 的 8×8 块内因果掩码（#=可见 . =屏蔽）：")
            for row in render_mask(pkg["causal_mask"]):
                print(f"    {row}")

        status, replay, replay_ms = call("GET", f"/rounds/{rid}/claim")
        check(status == 200 and replay["replayed"] is True and replay["package_no"] == no,
              f"未确认时重领 p{no} -> replayed=true（客户端 {replay_ms:.2f}ms）")
        check(replay["token_ids"] == pkg["token_ids"], f"重领 p{no} 内容与首次完全一致")

        status, ab, _ = call("POST", f"/rounds/{rid}/packages/{no}/ack")
        check(status == 200 and ab["advanced"] is True and ab["result"] == "advanced",
              f"当前短包 p{no} 首次确认推进")
        check(ab["released_sample_count"] == rel, f"p{no} 释放本包 {rel} 条样本名额")
        check(ab["inflight_sample_count"] == infl,
              f"确认后未确认计数={infl}（实测 {ab['inflight_sample_count']}）")
        print(f"  ack p{no}: released={ab['released_sample_count']} "
              f"inflight={ab['inflight_sample_count']} next_short={ab.get('next_short_package_no')}")

    info = call("GET", f"/rounds/{rid}")[1]
    check(info["active_split_group_count"] == 0 and info["split_group_count"] == 1
          and info["superseded_package_count"] == 1,
          "整组短包确认完：active_split=0，拆包组与被替换原包各 1")
    check(info["inflight_sample_count"] == 1 and info["queued_samples"] == 1,
          "名额只剩普通队列中的 sp-live")

    title("步骤 7：整组确认完才从普通队列领下一包（拆包期间交的 sp-live -> 普通包 p5）")
    status, nxt, claim_ms = call("GET", f"/rounds/{rid}/claim")
    check(status == 200 and nxt["package_no"] == 5 and nxt["kind"] == "normal",
          f"下一包是普通包 p5（实测 no={nxt.get('package_no')}, kind={nxt.get('kind')}）")
    check([s["sample_id"] for s in nxt["samples"]] == ["sp-live"],
          "p5 只含拆包期间进入普通队列的 sp-live，顺序未被拆包打乱")
    check(nxt["pack_len"] == 24, "普通包仍使用开轮包长 24")
    verify_short_pkg(nxt, 24)
    status, ab5, _ = call("POST", f"/rounds/{rid}/packages/5/ack")
    check(ab5["advanced"] is True and ab5["inflight_sample_count"] == 0, "确认 p5，名额归零")
    call("POST", f"/rounds/{rid}/finish")
    status, ended, _ = call("GET", f"/rounds/{rid}/claim")
    check(status == 410 and ended["status"] == "ended", "轮次结束 -> 410 ended")
    check(ended["package_count"] == 5 and ended["acked_count"] == 4
          and ended["superseded_count"] == 1,
          f"结束计数 package={ended.get('package_count')} acked={ended.get('acked_count')} "
          f"superseded={ended.get('superseded_count')}（原包 1 被替换未 ack）")

    # ------------------------------------------------------------------
    # 自测主线 B：单条样本超长 -> 报编号，原包仍可重领
    # ------------------------------------------------------------------
    title("步骤 8【自测主线 B】：单条样本超过新包长 -> 422 报编号，原包仍可重领")
    tid = f"split-toolong-{ts}"
    call("POST", "/rounds", {
        "round_id": tid, "pack_len": 16, "min_tokens": 1,
        "claim_wait_seconds": 0.3, "max_unconfirmed_samples": 8,
    })
    call("POST", f"/rounds/{tid}/samples",
         {"sample_id": "too-long", "token_ids": [7] * 12})
    call("POST", f"/rounds/{tid}/samples",
         {"sample_id": "ok-one", "token_ids": [1, 2]})
    p_tl = call("GET", f"/rounds/{tid}/claim")[1]
    check([s["sample_id"] for s in p_tl["samples"]] == ["too-long", "ok-one"], "超长场景原包 p1 含两条样本")
    original_tokens = p_tl["token_ids"]

    status, err, err_ms = call("POST", f"/rounds/{tid}/packages/1/split",
                               {"short_pack_len": 8})
    print(f"  split(short_len=8) -> HTTP {status}（客户端 {err_ms:.2f}ms）")
    print(f"  错误体：{json.dumps(err, ensure_ascii=False)}")
    check(status == 422 and err["error"]["code"] == "split_sample_too_long",
          "单条超长 -> HTTP 422 split_sample_too_long")
    d = err["error"]["details"]
    check(d["sample_id"] == "too-long" and d["sample_length"] == 12
          and d["short_pack_len"] == 8,
          f"回执报出超长样本编号 {d.get('sample_id')}（长度 {d.get('sample_length')} > 8）")
    check([x["sample_id"] for x in d["offending_samples"]] == ["too-long"],
          "details.offending_samples 列出全部超长编号")

    info_tl = call("GET", f"/rounds/{tid}")[1]
    check(info_tl["split_group_count"] == 0 and info_tl["package_count"] == 1
          and info_tl["outstanding_package_no"] == 1,
          "失败拆包零状态变更：无拆包组、原包仍是 outstanding")

    status, re_p1, _ = call("GET", f"/rounds/{tid}/claim")
    check(status == 200 and re_p1["package_no"] == 1 and re_p1["replayed"] is True,
          "原包仍可通过 GET /claim 重领（replayed=true）")
    check(re_p1["token_ids"] == original_tokens, "重领原包张量与拆包前完全一致")

    status, recovered, _ = call("POST", f"/rounds/{tid}/packages/1/split",
                                {"short_pack_len": 12})
    check(status == 200, f"改用不小于超长样本的包长 12 拆包成功 HTTP {status}")
    if status == 200:
        rmap = [p["sample_ids"] for p in recovered["packages"]]
        check(rmap == [["too-long"], ["ok-one"]], f"len12 下拆为 {rmap}（超长样本独占零填充短包）")
        # 领完并确认两个短包收尾
        for _ in recovered["packages"]:
            pkg = call("GET", f"/rounds/{tid}/claim")[1]
            call("POST", f"/rounds/{tid}/packages/{pkg['package_no']}/ack")
    call("POST", f"/rounds/{tid}/finish")

    # ------------------------------------------------------------------
    # 原包已确认 -> 拒绝首次拆包
    # ------------------------------------------------------------------
    title("步骤 9：原包已确认后请求首次拆包 -> 409 拒绝")
    aid = f"split-acked-{ts}"
    call("POST", "/rounds", {
        "round_id": aid, "pack_len": 10, "min_tokens": 1,
        "claim_wait_seconds": 0.3, "max_unconfirmed_samples": 8,
    })
    call("POST", f"/rounds/{aid}/samples", {"sample_id": "only", "token_ids": [1, 2, 3]})
    p_a = call("GET", f"/rounds/{aid}/claim")[1]
    ack_a = call("POST", f"/rounds/{aid}/packages/{p_a['package_no']}/ack")[1]
    check(ack_a["advanced"] is True, f"先正常确认原包 p{p_a['package_no']}")
    status, rejected, _ = call("POST", f"/rounds/{aid}/packages/1/split",
                               {"short_pack_len": 2})
    print(f"  已确认原包拆包 -> HTTP {status}：{json.dumps(rejected, ensure_ascii=False)}")
    check(status == 409 and rejected["error"]["code"] == "split_rejected",
          "原包已确认 -> 首次拆包被 409 split_rejected 拒绝")
    check(call("GET", f"/rounds/{aid}")[1]["split_group_count"] == 0, "拒绝后未产生拆包计划")

    return _finish(FAILURES)


def _finish(failures: list[str]) -> int:
    title("短包拆包样例运行结果")
    if failures:
        print(f"❌ {len(failures)} 项检查未通过：")
        for item in failures:
            print(f"  - {item}")
        return 1
    print("✅ 全部检查通过：拆包回执（短包号+样本编号+耗时）、同参重试原计划、")
    print("   迟到原包确认提示替换且名额不动、短包按序续领/重领/逐个释放、")
    print("   整组完成才领普通下一包、拆包期间照常交样、单条超长报编号且原包可重领、")
    print("   原包已确认拒绝拆包。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
