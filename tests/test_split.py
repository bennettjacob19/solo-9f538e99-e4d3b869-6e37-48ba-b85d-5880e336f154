"""短包拆包（OOM split）端到端与纯逻辑测试。

覆盖需求主线：
- 拆包回执列出短包号及对应样本编号，按原顺序连续分组、各补齐到新包长；
- 单条样本超长 -> 422 报出编号，原包仍可重领，状态零变更；
- 原包已确认 -> 首次拆包 409 拒绝；
- 拆包生效后同参数重试返回原计划（幂等），不同长度冲突 409；
- 再确认原包 -> result=superseded 提示被短包替换，名额不动；
- 训练端用原 GET /claim 按顺序领短包、未确认重领同一包；
- 只有当前已领到的短包能首次确认并释放本包名额；
- 整组确认完才从普通队列领下一包；拆包期间生产端照常交样；
- 拆包回执 split_ms 与短包首次领取 wait_ms/prepare_ms 均报耗时。
"""

from __future__ import annotations

import asyncio
import uuid

import httpx
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.packing import Sample, SampleExceedsShortLen, partition_ordered_groups


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def new_round_id(prefix: str = "split") -> str:
    return f"{prefix}-{uuid.uuid4().hex[:10]}"


def create_round(client: TestClient, **overrides) -> str:
    body = {
        "pack_len": 20,
        "min_tokens": 1,
        "claim_wait_seconds": 0.2,
        "max_unconfirmed_samples": 20,
    }
    body.update(overrides)
    resp = client.post("/rounds", json=body)
    assert resp.status_code == 200, resp.text
    return resp.json()["round_id"]


def submit(client: TestClient, rid: str, sample_id: str, tokens: list[int]):
    return client.post(f"/rounds/{rid}/samples",
                       json={"sample_id": sample_id, "token_ids": tokens})


def claim(client: TestClient, rid: str) -> dict:
    r = client.get(f"/rounds/{rid}/claim")
    assert r.status_code == 200, r.text
    return r.json()


def split(client: TestClient, rid: str, package_no: int, length, *, key: str = "short_pack_len"):
    return client.post(
        f"/rounds/{rid}/packages/{package_no}/split",
        json={key: length} if key else {},
    )


def ack(client: TestClient, rid: str, package_no: int) -> dict:
    r = client.post(f"/rounds/{rid}/packages/{package_no}/ack")
    assert r.status_code == 200, r.text
    return r.json()


def verify_short_tensors(pkg: dict, short_len: int) -> None:
    """复核短包张量长度、分段块内因果掩码与标签约定。"""
    assert pkg["pack_len"] == short_len
    assert len(pkg["token_ids"]) == short_len
    assert len(pkg["position_ids"]) == short_len
    mask = pkg["causal_mask"]
    assert len(mask) == short_len and all(len(row) == short_len for row in mask)
    assert pkg["padding_count"] == short_len - pkg["real_token_count"]

    for span in pkg["samples"]:
        start, size = span["start"], span["length"]
        assert start + size <= short_len
        for p in range(size):
            i = start + p
            assert mask[i][i] == 1
            for j in range(start, start + p + 1):
                assert mask[i][j] == 1
            for j in range(start + p + 1, short_len):
                assert mask[i][j] == 0
    for i in range(pkg["real_token_count"], short_len):
        assert sum(mask[i]) == 0
    for i in range(short_len):
        if pkg["loss_mask"][i] == 1:
            assert pkg["labels"][i] == pkg["token_ids"][i + 1]
        else:
            assert pkg["labels"][i] == -100


# ---------------------------------------------------------------------------
# 纯分组逻辑
# ---------------------------------------------------------------------------


def _sample(sid: str, length: int) -> Sample:
    return Sample(sample_id=sid, seq=1, token_ids=tuple(range(length)))


def test_partition_groups_are_ordered_contiguous_and_fit():
    groups = partition_ordered_groups(
        [_sample("a", 6), _sample("b", 6), _sample("c", 4), _sample("d", 3)], 8
    )
    assert [[s.sample_id for s in g] for g in groups] == [["a"], ["b"], ["c", "d"]]
    for g in groups:
        assert sum(s.length for s in g) <= 8


def test_partition_greedy_uses_minimum_groups():
    # 容量 7：[3,3,2,2] 任意两个 3 不能同组；贪心分组 [3,3]? 3+3=6<=7 -> 同组；
    # 随后 [2,2]=4 -> 2 组，已是最少。
    groups = partition_ordered_groups(
        [_sample("x1", 3), _sample("x2", 3), _sample("x3", 2), _sample("x4", 2)], 7
    )
    assert [[s.sample_id for s in g] for g in groups] == [["x1", "x2"], ["x3", "x4"]]
    # 经典反例序列：最长可行前缀切点最优
    groups2 = partition_ordered_groups(
        [_sample("p", 2), _sample("q", 5), _sample("r", 2)], 7
    )
    # 贪心：[2,5]=7 一组，[2] 一组 -> 2 组（与 [2],[5,2] 同为 2 组，顺序切分确定）
    assert [[s.sample_id for s in g] for g in groups2] == [["p", "q"], ["r"]]


def test_partition_exact_fit_single_group_boundary():
    groups = partition_ordered_groups([_sample("one", 8)], 8)
    assert len(groups) == 1 and groups[0][0].sample_id == "one"
    assert sum(s.length for s in groups[0]) == 8


def test_partition_too_long_raises_with_all_offending_ids():
    with pytest.raises(SampleExceedsShortLen) as exc:
        partition_ordered_groups(
            [_sample("ok", 3), _sample("big1", 9), _sample("big2", 12)], 8
        )
    ids = [s.sample_id for s in exc.value.offending]
    assert ids == ["big1", "big2"]
    assert exc.value.short_pack_len == 8


# ---------------------------------------------------------------------------
# 主流程：拆包回执 -> 重试 -> 迟到原包确认 -> 顺序领短包/重领/逐个确认
# ---------------------------------------------------------------------------


def test_split_full_flow_receipt_retry_superseded_late_ack_and_ordered_claims(client: TestClient):
    rid = create_round(client)
    # 四条样本总长 19 <= 原包长 20，普通 claim 的 DP 会把它们全部封进 p1，且保持顺序。
    for sid, length in [("a", 6), ("b", 6), ("c", 4), ("d", 3)]:
        assert submit(client, rid, sid, [1] * length).status_code == 200

    p1 = claim(client, rid)
    assert p1["package_no"] == 1 and p1["kind"] == "normal"
    assert [s["sample_id"] for s in p1["samples"]] == ["a", "b", "c", "d"]

    # 准备/消费短包期间生产端照常交样：新样本进入普通队列并计入同一配额。
    r = submit(client, rid, "new-during-split", [9, 9])
    assert r.status_code == 200 and r.json()["queued_samples"] == 1

    # ---- 首次拆包：短包长 8 ----
    rs = split(client, rid, 1, 8)
    assert rs.status_code == 200, rs.text
    receipt = rs.json()
    assert receipt["status"] == "split"
    assert receipt["round_id"] == rid
    assert receipt["original_package_no"] == 1
    assert receipt["original_pack_len"] == 20
    assert receipt["short_pack_len"] == 8
    assert receipt["split_count"] == 3
    assert receipt["replayed"] is False and receipt["replay_count"] == 0
    assert isinstance(receipt["split_ms"], (int, float)) and receipt["split_ms"] >= 0
    assert receipt["outstanding_package_no"] == 2
    assert [p["package_no"] for p in receipt["packages"]] == [2, 3, 4]
    assert [p["split_index"] for p in receipt["packages"]] == [1, 2, 3]
    assert [p["split_group_size"] for p in receipt["packages"]] == [3, 3, 3]
    assert [p["sample_ids"] for p in receipt["packages"]] == [["a"], ["b"], ["c", "d"]]
    assert receipt["sample_ids"] == ["a", "b", "c", "d"]  # 原顺序全覆盖、不重不漏
    # 回执中的分段起点与短包补齐计数正确
    item3 = receipt["packages"][2]
    assert [(s["sample_id"], s["start"], s["length"], s["end"]) for s in item3["samples"]] == [
        ("c", 0, 4, 4), ("d", 4, 3, 7)
    ]
    assert item3["real_token_count"] == 7 and item3["padding_count"] == 1
    assert receipt["inflight_sample_count"] == 5  # 4 条原样本（短包承载）+ 1 条队列新样本

    # ---- 同参数重试：返回原计划 ----
    retry = split(client, rid, 1, 8)
    assert retry.status_code == 200, retry.text
    rb = retry.json()
    assert rb["replayed"] is True and rb["replay_count"] == 1
    assert [p["package_no"] for p in rb["packages"]] == [2, 3, 4]
    assert [p["sample_ids"] for p in rb["packages"]] == [["a"], ["b"], ["c", "d"]]
    assert rb["split_ms"] == receipt["split_ms"]  # 沿用首次实际执行耗时

    # ---- 不同短包长重试：冲突 ----
    conflict = split(client, rid, 1, 6)
    assert conflict.status_code == 409
    assert conflict.json()["error"]["code"] == "split_plan_conflict"

    # ---- 迟到的原包确认：提示已被短包替换，名额不动 ----
    late = ack(client, rid, 1)
    assert late["advanced"] is False
    assert late["duplicate"] is False  # 原包本身从未被首次确认
    assert late["result"] == "superseded"
    assert late["superseded"] is True
    assert late["reason"] == "package_superseded_by_split"
    assert late["replaced_by_package_nos"] == [2, 3, 4]
    assert late["short_pack_len"] == 8
    assert late["released_sample_count"] == 0
    assert late["inflight_sample_count"] == 5  # 名额不动
    assert late["outstanding_package_no"] == 2  # 当前槽位仍是第 1 个短包

    info = client.get(f"/rounds/{rid}").json()
    assert info["outstanding_package_no"] == 2
    assert info["outstanding_kind"] == "short"
    assert info["outstanding_split_of"] == 1
    assert info["split_group_count"] == 1
    assert info["active_split_group_count"] == 1
    assert info["superseded_package_count"] == 1
    assert info["inflight_sample_count"] == 5

    # ---- 按顺序领短包：首次领取 / 重领 / 确认，逐个释放本包名额 ----
    expected_groups = [["a"], ["b"], ["c", "d"]]
    expected_nos = [2, 3, 4]
    expected_released = [1, 1, 2]
    inflight_after_ack = [4, 3, 1]  # 最后剩队列里的 new-during-split
    for idx, (want_ids, no, released, inflight) in enumerate(
        zip(expected_groups, expected_nos, expected_released, inflight_after_ack)
    ):
        pkg = claim(client, rid)  # 首次领取该短包
        assert pkg["package_no"] == no
        assert pkg["replayed"] is False
        assert pkg["kind"] == "short"
        assert pkg["split_of_package_no"] == 1
        assert pkg["split_index"] == idx + 1
        assert pkg["split_group_size"] == 3
        assert pkg["pack_len"] == 8
        assert [s["sample_id"] for s in pkg["samples"]] == want_ids
        assert pkg["wait_ms"] >= 0
        assert pkg["prepare_ms"] is not None and pkg["prepare_ms"] >= 0
        verify_short_tensors(pkg, 8)

        # 未确认时重领同一短包：同号同内容、replayed=True、计数递增
        again = claim(client, rid)
        assert again["package_no"] == no
        assert again["replayed"] is True
        assert again["reclaim_count"] >= 1
        assert again["token_ids"] == pkg["token_ids"]
        assert again["causal_mask"] == pkg["causal_mask"]
        assert again["wait_ms"] == pkg["wait_ms"]  # 回传首次领取耗时

        # 只有当前已领到的短包能首次确认并释放本包名额
        ab = ack(client, rid, no)
        assert ab["advanced"] is True and ab["result"] == "advanced"
        assert ab["duplicate"] is False
        assert ab["released_sample_count"] == released
        assert ab["inflight_sample_count"] == inflight
        assert ab["kind"] == "short"
        if idx < 2:
            assert ab["next_short_package_no"] == expected_nos[idx + 1]
        else:
            assert ab["next_short_package_no"] is None

        # 重复确认同一短包：幂等 no-op，不再释放
        dup = ack(client, rid, no)
        assert dup["advanced"] is False and dup["duplicate"] is True
        assert dup["released_sample_count"] == 0
        assert dup["inflight_sample_count"] == inflight

    # 整组确认完：拆包组不再 active，原包仍保留 superseded 标记
    info = client.get(f"/rounds/{rid}").json()
    assert info["active_split_group_count"] == 0
    assert info["superseded_package_count"] == 1
    assert info["inflight_sample_count"] == 1  # 仅队列中的 new-during-split

    # 组完成后再次确认原包：仍是替换提示，名额不变（不会把原包样本再释放一遍）
    late2 = ack(client, rid, 1)
    assert late2["result"] == "superseded" and late2["advanced"] is False
    assert late2["released_sample_count"] == 0
    assert late2["inflight_sample_count"] == 1

    # ---- 整组确认完才从普通队列领下一包：领到的是拆包期间交的新样本，包号 5 ----
    nxt = claim(client, rid)
    assert nxt["package_no"] == 5
    assert nxt["kind"] == "normal"
    assert nxt["split_of_package_no"] is None
    assert [s["sample_id"] for s in nxt["samples"]] == ["new-during-split"]
    assert nxt["pack_len"] == 20
    ack(client, rid, 5)

    # 收尾：finish -> 410 ended，计数含被替换原包
    client.post(f"/rounds/{rid}/finish")
    ended = client.get(f"/rounds/{rid}/claim")
    assert ended.status_code == 410
    eb = ended.json()
    assert eb["status"] == "ended"
    assert eb["package_count"] == 5  # 原包 1 + 短包 2/3/4 + 新普通包 5
    assert eb["acked_count"] == 4   # 3 个短包 + 普通包 5；原包 1 从未 ack
    assert eb["superseded_count"] == 1


# ---------------------------------------------------------------------------
# 两条指定自测主线之一：单条超长报编号，原包仍可重领
# ---------------------------------------------------------------------------


def test_split_sample_too_long_reports_id_and_original_remains_reclaimable(client: TestClient):
    rid = create_round(client, pack_len=16)
    assert submit(client, rid, "big", [1] * 12).status_code == 200
    assert submit(client, rid, "small", [2] * 2).status_code == 200

    p1 = claim(client, rid)
    assert [s["sample_id"] for s in p1["samples"]] == ["big", "small"]
    original_tokens = p1["token_ids"]

    r = split(client, rid, 1, 8)
    assert r.status_code == 422, r.text
    err = r.json()["error"]
    assert err["code"] == "split_sample_too_long"
    d = err["details"]
    assert d["round_id"] == rid
    assert d["original_package_no"] == 1
    assert d["short_pack_len"] == 8
    assert d["sample_id"] == "big"  # 报出超长样本编号
    assert d["sample_length"] == 12
    assert [x["sample_id"] for x in d["offending_samples"]] == ["big"]

    # 零状态变更：没有拆包组、包数仍为 1、原包仍是 outstanding
    info = client.get(f"/rounds/{rid}").json()
    assert info["split_group_count"] == 0
    assert info["package_count"] == 1
    assert info["outstanding_package_no"] == 1
    assert info["inflight_sample_count"] == 2

    # 原包仍可通过原接口重领，内容与首次领取完全一致
    again = claim(client, rid)
    assert again["package_no"] == 1
    assert again["replayed"] is True
    assert again["token_ids"] == original_tokens
    assert [s["sample_id"] for s in again["samples"]] == ["big", "small"]

    # 改用不小于超长样本的包长（12）即可拆成两个短包
    ok = split(client, rid, 1, 12)
    assert ok.status_code == 200, ok.text
    receipt = ok.json()
    assert [p["sample_ids"] for p in receipt["packages"]] == [["big"], ["small"]]
    assert receipt["packages"][0]["padding_count"] == 0  # big 恰好 12
    assert receipt["packages"][1]["padding_count"] == 10


# ---------------------------------------------------------------------------
# 原包已确认 -> 拒绝首次拆包；其他前置校验
# ---------------------------------------------------------------------------


def test_split_rejected_after_original_acked_and_unknown_targets(client: TestClient):
    rid = create_round(client, pack_len=12)
    submit(client, rid, "a", [1, 2, 3])
    p1 = claim(client, rid)
    assert p1["package_no"] == 1
    assert ack(client, rid, 1)["advanced"] is True

    r = split(client, rid, 1, 4)
    assert r.status_code == 409
    err = r.json()["error"]
    assert err["code"] == "split_rejected"
    assert err["details"]["package_acked"] is True

    info = client.get(f"/rounds/{rid}").json()
    assert info["split_group_count"] == 0 and info["package_count"] == 1
    assert info["outstanding_package_no"] is None

    # 轮次不存在 / 包号不存在
    assert split(client, "no-round", 1, 4).status_code == 404
    r = split(client, rid, 99, 4)
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "package_not_found"


def test_split_requires_smaller_len_and_valid_range(client: TestClient):
    rid = create_round(client, pack_len=12)
    submit(client, rid, "a", [1, 2, 3])
    claim(client, rid)

    # 等于原包长不算“更小”
    r = split(client, rid, 1, 12)
    assert r.status_code == 422 and r.json()["error"]["code"] == "split_len_not_smaller"
    # 大于原包长同样拒绝
    r = split(client, rid, 1, 20)
    assert r.status_code == 422 and r.json()["error"]["code"] == "split_len_not_smaller"
    # Pydantic 范围约束
    assert split(client, rid, 1, 0).status_code == 422
    assert split(client, rid, 1, 257).status_code == 422
    # 缺少包长
    r = client.post(f"/rounds/{rid}/packages/1/split", json={})
    assert r.status_code == 422 and r.json()["error"]["code"] == "missing_short_pack_len"
    # 上述失败均未建立拆包
    assert client.get(f"/rounds/{rid}").json()["split_group_count"] == 0


def test_split_accepts_length_aliases_query_and_top_level_route(client: TestClient):
    # 别名 new_pack_len
    rid = create_round(client, pack_len=12)
    submit(client, rid, "a", [1] * 4)
    claim(client, rid)
    r = client.post(f"/rounds/{rid}/packages/1/split", json={"new_pack_len": 6})
    assert r.status_code == 200, r.text
    assert r.json()["short_pack_len"] == 6

    # 查询参数 ?short_pack_len=
    rid2 = create_round(client, pack_len=12)
    submit(client, rid2, "a", [1] * 4)
    claim(client, rid2)
    r = client.post(f"/rounds/{rid2}/packages/1/split?short_pack_len=5", json={})
    assert r.status_code == 200, r.text
    assert r.json()["short_pack_len"] == 5

    # 顶层别名路由 /rounds/{id}/split，body 带 package_no 与 pack_len 别名
    rid3 = create_round(client, pack_len=12)
    submit(client, rid3, "a", [1] * 4)
    claim(client, rid3)
    r = client.post(f"/rounds/{rid3}/split", json={"package_no": 1, "pack_len": 6})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["original_package_no"] == 1 and body["short_pack_len"] == 6
    assert [p["package_no"] for p in body["packages"]] == [2]


def test_split_short_package_cannot_be_split_again(client: TestClient):
    rid = create_round(client, pack_len=20)
    submit(client, rid, "a", [1] * 6)
    submit(client, rid, "b", [2] * 6)
    claim(client, rid)
    receipt = split(client, rid, 1, 8).json()
    short_no = receipt["packages"][0]["package_no"]
    r = split(client, rid, short_no, 3)
    assert r.status_code == 409
    assert r.json()["error"]["code"] == "package_not_splittable"


def test_ack_of_future_short_does_not_release(client: TestClient):
    rid = create_round(client, pack_len=20)
    for sid, length in [("a", 6), ("b", 6), ("c", 4)]:
        submit(client, rid, sid, [1] * length)
    claim(client, rid)
    nos = [p["package_no"] for p in split(client, rid, 1, 8).json()["packages"]]
    assert len(nos) == 3

    # 当前 outstanding 是 nos[0]；提前确认尚未领到的 nos[1] 不得推进/释放
    r = client.post(f"/rounds/{rid}/packages/{nos[1]}/ack")
    assert r.status_code == 200
    b = r.json()
    assert b["advanced"] is False and b["duplicate"] is True
    assert b["released_sample_count"] == 0
    assert b["reason"] == "not_current_outstanding"
    info = client.get(f"/rounds/{rid}").json()
    assert info["outstanding_package_no"] == nos[0]
    assert info["inflight_sample_count"] == 3

    # 顺序主流程不受影响
    pkg = claim(client, rid)
    assert pkg["package_no"] == nos[0] and pkg["replayed"] is False
    assert ack(client, rid, nos[0])["advanced"] is True
    pkg2 = claim(client, rid)
    assert pkg2["package_no"] == nos[1]


def test_first_short_must_be_claimed_before_ack(client: TestClient):
    """拆包后第 1 个短包虽占 outstanding 槽，但未经 GET /claim 首次领取不能确认。"""
    rid = create_round(client, pack_len=20)
    submit(client, rid, "a", [1] * 6)
    submit(client, rid, "b", [2] * 6)
    claim(client, rid)
    nos = [p["package_no"] for p in split(client, rid, 1, 8).json()["packages"]]
    assert len(nos) == 2

    # 仅凭回执包号直接 ack 尚未领取的首个短包 -> 409，名额不动
    r = client.post(f"/rounds/{rid}/packages/{nos[0]}/ack")
    assert r.status_code == 409
    assert r.json()["error"]["code"] == "short_package_not_claimed"
    info = client.get(f"/rounds/{rid}").json()
    assert info["outstanding_package_no"] == nos[0]
    assert info["inflight_sample_count"] == 2

    # 正常领取（首次交付）后即可确认并释放本包名额
    pkg = claim(client, rid)
    assert pkg["package_no"] == nos[0] and pkg["replayed"] is False
    ab = ack(client, rid, nos[0])
    assert ab["advanced"] is True and ab["released_sample_count"] == 1
    assert ab["inflight_sample_count"] == 1


# ---------------------------------------------------------------------------
# 并发：两个 split 请求同时到达，只建立一个计划，另一个拿到原计划
# ---------------------------------------------------------------------------


def test_concurrent_split_requests_create_one_plan():
    async def scenario() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
            rid = new_round_id("concsplit")
            r = await ac.post("/rounds", json={
                "round_id": rid, "pack_len": 20, "min_tokens": 1,
                "claim_wait_seconds": 0.2, "max_unconfirmed_samples": 20,
            })
            assert r.status_code == 200, r.text
            for sid, length in [("a", 6), ("b", 6), ("c", 4)]:
                r = await ac.post(f"/rounds/{rid}/samples",
                                  json={"sample_id": sid, "token_ids": [1] * length})
                assert r.status_code == 200
            r = await ac.get(f"/rounds/{rid}/claim")
            assert r.status_code == 200 and r.json()["package_no"] == 1

            t1 = asyncio.create_task(
                ac.post(f"/rounds/{rid}/packages/1/split", json={"short_pack_len": 8})
            )
            t2 = asyncio.create_task(
                ac.post(f"/rounds/{rid}/packages/1/split", json={"short_pack_len": 8})
            )
            r1, r2 = await asyncio.gather(t1, t2)
            assert r1.status_code == 200, r1.text
            assert r2.status_code == 200, r2.text
            b1, b2 = r1.json(), r2.json()
            assert {b1["replayed"], b2["replayed"]} == {False, True}
            nos1 = [p["package_no"] for p in b1["packages"]]
            nos2 = [p["package_no"] for p in b2["packages"]]
            assert nos1 == nos2 == [2, 3, 4]
            assert b1["sample_ids"] == b2["sample_ids"] == ["a", "b", "c"]

            info = (await ac.get(f"/rounds/{rid}")).json()
            assert info["package_count"] == 4  # 原包 + 3 短包，没有重复建计划
            assert info["split_group_count"] == 1

    asyncio.run(scenario())
