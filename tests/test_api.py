"""端到端 API 测试：用 FastAPI TestClient 与 httpx ASGI 直连。

重点覆盖需求中的两条自测主线：
- 晚到样本：领包等待期间提交的新样本被纳入同一包；
- 重领与确认：未确认时重领返回原包，凭包号 ack 释放名额，重复确认不推进。
"""

from __future__ import annotations

import asyncio
import uuid

import httpx
import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def new_round_id(prefix: str = "t") -> str:
    return f"{prefix}-{uuid.uuid4().hex[:10]}"


def create_round(client: TestClient, **overrides) -> str:
    body = {
        "pack_len": 16,
        "min_tokens": 8,
        "claim_wait_seconds": 0.3,
        "max_unconfirmed_samples": 10,
    }
    body.update(overrides)
    resp = client.post("/rounds", json=body)
    assert resp.status_code == 200, resp.text
    return resp.json()["round_id"]


def submit(client: TestClient, rid: str, sample_id: str, tokens: list[int]):
    return client.post(f"/rounds/{rid}/samples", json={"sample_id": sample_id, "token_ids": tokens})


# ---------------------------------------------------------------------------
# 开轮校验
# ---------------------------------------------------------------------------


def test_create_round_validation(client: TestClient):
    r = client.post("/rounds", json={
        "pack_len": 257, "min_tokens": 1, "claim_wait_seconds": 1,
        "max_unconfirmed_samples": 1,
    })
    assert r.status_code == 422

    r = client.post("/rounds", json={
        "pack_len": 0, "min_tokens": 1, "claim_wait_seconds": 1,
        "max_unconfirmed_samples": 1,
    })
    assert r.status_code == 422

    r = client.post("/rounds", json={
        "pack_len": 1, "min_tokens": 1, "claim_wait_seconds": -0.1,
        "max_unconfirmed_samples": 1,
    })
    assert r.status_code == 422

    r = client.post("/rounds", json={
        "pack_len": 256, "min_tokens": 1, "claim_wait_seconds": 0,
        "max_unconfirmed_samples": 1, "round_id": new_round_id("boundary"),
    })
    assert r.status_code == 200, r.text
    assert r.json()["pack_len"] == 256


def test_round_not_found(client: TestClient):
    assert client.get("/rounds/no-such-round").status_code == 404
    assert client.get("/rounds/no-such-round/claim").status_code == 404
    r = client.post("/rounds/no-such-round/samples",
                    json={"sample_id": "x", "token_ids": [1]})
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "round_not_found"


# ---------------------------------------------------------------------------
# 主流程：领包 -> 重领 -> 确认 -> 重复确认 -> 暂空 -> 结束
# ---------------------------------------------------------------------------


def test_happy_path_reclaim_ack_idempotent_empty_ended(client: TestClient):
    rid = create_round(client, claim_wait_seconds=0.3)

    r = submit(client, rid, "s1", [1, 2, 3, 4, 5])          # len 5
    assert r.status_code == 200, r.text
    r = submit(client, rid, "s2", [6, 7, 8, 9, 10, 11])     # len 6
    assert r.status_code == 200, r.text

    claim = client.get(f"/rounds/{rid}/claim")
    assert claim.status_code == 200, claim.text
    pkg = claim.json()
    assert pkg["status"] == "package"
    assert pkg["package_no"] == 1
    assert pkg["package_id"] == f"{rid}-p0001"
    assert pkg["replayed"] is False
    assert [s["sample_id"] for s in pkg["samples"]] == ["s1", "s2"]
    assert pkg["real_token_count"] == 11
    assert pkg["padding_count"] == 5
    assert len(pkg["token_ids"]) == 16
    assert len(pkg["position_ids"]) == 16
    assert len(pkg["causal_mask"]) == 16 and all(len(row) == 16 for row in pkg["causal_mask"])
    # 标签与损失掩码：s1=[1..5] -> labels[0]=2, labels[3]=5? 索引0..4
    assert pkg["labels"][0] == 2
    assert pkg["labels"][3] == 5
    assert pkg["labels"][4] == -100  # s1 末 token
    assert pkg["loss_mask"][0] == 1 and pkg["loss_mask"][4] == 0
    assert pkg["wait_ms"] >= 0

    # 重领原包：同包号、同内容、replayed=True
    again = client.get(f"/rounds/{rid}/claim")
    assert again.status_code == 200, again.text
    replay = again.json()
    assert replay["package_no"] == 1
    assert replay["replayed"] is True
    assert replay["reclaim_count"] >= 1
    assert replay["token_ids"] == pkg["token_ids"]
    assert replay["causal_mask"] == pkg["causal_mask"]
    assert replay["package_id"] == pkg["package_id"]

    # 凭包号首次确认 -> 释放 2 个样本名额
    ack = client.post(f"/rounds/{rid}/packages/1/ack")
    assert ack.status_code == 200, ack.text
    body = ack.json()
    assert body["duplicate"] is False
    assert body["advanced"] is True
    assert body["released_sample_count"] == 2
    assert body["inflight_sample_count"] == 0
    assert body["outstanding_package_no"] is None

    # 重复确认：幂等，不推进
    dup = client.post(f"/rounds/{rid}/packages/1/ack")
    assert dup.status_code == 200
    dbody = dup.json()
    assert dbody["duplicate"] is True
    assert dbody["advanced"] is False
    assert dbody["released_sample_count"] == 0

    # 请求体别名同样可确认（对历史包仍是重复）
    alias = client.post(f"/rounds/{rid}/ack", json={"package_no": 1})
    assert alias.status_code == 200
    assert alias.json()["duplicate"] is True

    # 无样本且轮次进行中 -> 暂空（200 + status=empty）
    empty = client.get(f"/rounds/{rid}/claim")
    assert empty.status_code == 200
    ebody = empty.json()
    assert ebody["status"] == "empty"
    assert ebody["code"] == "ROUND_TEMPORARILY_EMPTY"
    assert ebody["waited_ms"] >= 200  # 窗口 0.3s，确实等了

    # 报送完成后再领 -> 已结束（410）
    fin = client.post(f"/rounds/{rid}/finish")
    assert fin.status_code == 200
    assert fin.json()["finished"] is True
    ended = client.get(f"/rounds/{rid}/claim")
    assert ended.status_code == 410
    assert ended.json()["status"] == "ended"
    assert ended.json()["code"] == "ROUND_ENDED"

    # finish 幂等
    assert client.post(f"/rounds/{rid}/finish").status_code == 200


def test_ack_unknown_package_404(client: TestClient):
    rid = create_round(client)
    r = client.post(f"/rounds/{rid}/packages/99/ack")
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "package_not_found"


def test_historical_duplicate_ack_must_not_clear_new_outstanding(client: TestClient):
    rid = create_round(client, max_unconfirmed_samples=10)
    submit(client, rid, "a", [1, 2])
    p1 = client.get(f"/rounds/{rid}/claim").json()
    assert p1["package_no"] == 1
    assert client.post(f"/rounds/{rid}/packages/1/ack").json()["advanced"] is True

    submit(client, rid, "b", [3, 4, 5])
    p2 = client.get(f"/rounds/{rid}/claim").json()
    assert p2["package_no"] == 2

    # 对旧包 1 的重复确认不得清掉当前未确认包 2
    dup = client.post(f"/rounds/{rid}/packages/1/ack").json()
    assert dup["duplicate"] is True and dup["advanced"] is False
    info = client.get(f"/rounds/{rid}").json()
    assert info["outstanding_package_no"] == 2

    ack2 = client.post(f"/rounds/{rid}/packages/2/ack").json()
    assert ack2["advanced"] is True
    assert client.get(f"/rounds/{rid}").json()["outstanding_package_no"] is None


# ---------------------------------------------------------------------------
# 提交侧规则
# ---------------------------------------------------------------------------


def test_duplicate_sample_id_rejected(client: TestClient):
    rid = create_round(client)
    assert submit(client, rid, "dup", [1, 2, 3]).status_code == 200
    r = submit(client, rid, "dup", [4, 5])
    assert r.status_code == 409
    assert r.json()["error"]["code"] == "duplicate_sample_id"


def test_sample_longer_than_pack_rejected_but_boundary_accepted(client: TestClient):
    rid = create_round(client, pack_len=8, min_tokens=1)
    r = submit(client, rid, "too-long", list(range(9)))
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "sample_too_long"

    r = submit(client, rid, "exact", list(range(8)))
    assert r.status_code == 200, r.text
    pkg = client.get(f"/rounds/{rid}/claim").json()
    assert pkg["padding_count"] == 0
    assert pkg["real_token_count"] == 8


def test_unconfirmed_quota_rejects_and_ack_releases(client: TestClient):
    rid = create_round(client, pack_len=8, min_tokens=1,
                       claim_wait_seconds=0.2, max_unconfirmed_samples=2)

    assert submit(client, rid, "q1", [1]).status_code == 200
    assert submit(client, rid, "q2", [2]).status_code == 200
    r = submit(client, rid, "q3", [3])
    assert r.status_code == 409
    err = r.json()["error"]
    assert err["code"] == "unconfirmed_quota_exceeded"
    assert err["details"]["limit"] == 2
    assert err["details"]["current_inflight"] == 2

    info = client.get(f"/rounds/{rid}").json()
    assert info["inflight_sample_count"] == 2

    pkg = client.get(f"/rounds/{rid}/claim").json()
    assert pkg["package_no"] == 1
    assert {s["sample_id"] for s in pkg["samples"]} == {"q1", "q2"}
    # 包未确认期间名额仍被占用
    info = client.get(f"/rounds/{rid}").json()
    assert info["inflight_sample_count"] == 2
    assert info["outstanding_package_no"] == 1

    ack = client.post(f"/rounds/{rid}/packages/1/ack").json()
    assert ack["released_sample_count"] == 2
    assert ack["inflight_sample_count"] == 0

    # 释放后 q3 可以提交并进入下一包
    assert submit(client, rid, "q3", [3]).status_code == 200
    pkg2 = client.get(f"/rounds/{rid}/claim").json()
    assert pkg2["package_no"] == 2
    assert [s["sample_id"] for s in pkg2["samples"]] == ["q3"]
    client.post(f"/rounds/{rid}/packages/2/ack")


def test_submit_after_finish_rejected(client: TestClient):
    rid = create_round(client)
    assert client.post(f"/rounds/{rid}/finish").status_code == 200
    r = submit(client, rid, "late-producer", [1, 2])
    assert r.status_code == 409
    assert r.json()["error"]["code"] == "round_finished"


def test_finish_flushes_partial_package_below_min(client: TestClient):
    # min_tokens 故意大于包长：正常永远凑不到期望量，送完即发必须生效。
    rid = create_round(client, pack_len=8, min_tokens=100, claim_wait_seconds=0.5)
    assert submit(client, rid, "only", [1, 2, 3]).status_code == 200
    assert client.post(f"/rounds/{rid}/finish").status_code == 200

    pkg = client.get(f"/rounds/{rid}/claim")
    assert pkg.status_code == 200, pkg.text
    body = pkg.json()
    assert body["package_no"] == 1
    assert [s["sample_id"] for s in body["samples"]] == ["only"]
    assert body["padding_count"] == 5
    assert body["wait_ms"] < 1000

    assert client.post(f"/rounds/{rid}/packages/1/ack").status_code == 200
    ended = client.get(f"/rounds/{rid}/claim")
    assert ended.status_code == 410


def test_get_package_by_number(client: TestClient):
    rid = create_round(client)
    submit(client, rid, "g", [1, 2])
    pkg = client.get(f"/rounds/{rid}/claim").json()
    fetched = client.get(f"/rounds/{rid}/packages/{pkg['package_no']}")
    assert fetched.status_code == 200
    assert fetched.json()["token_ids"] == pkg["token_ids"]


# ---------------------------------------------------------------------------
# 并发：两个 claim 同时到达，只产生一个未确认包，第二个重领原包
# ---------------------------------------------------------------------------


def test_concurrent_claims_return_same_package():
    async def scenario() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
            rid = new_round_id("conc")
            r = await ac.post("/rounds", json={
                "round_id": rid, "pack_len": 16, "min_tokens": 1,
                "claim_wait_seconds": 1.0, "max_unconfirmed_samples": 10,
            })
            assert r.status_code == 200, r.text
            await ac.post(f"/rounds/{rid}/samples",
                          json={"sample_id": "c1", "token_ids": [1] * 4})
            await ac.post(f"/rounds/{rid}/samples",
                          json={"sample_id": "c2", "token_ids": [2] * 5})

            t1 = asyncio.create_task(ac.get(f"/rounds/{rid}/claim"))
            t2 = asyncio.create_task(ac.get(f"/rounds/{rid}/claim"))
            r1, r2 = await asyncio.gather(t1, t2)
            assert r1.status_code == 200, r1.text
            assert r2.status_code == 200, r2.text
            p1, p2 = r1.json(), r2.json()
            assert p1["package_no"] == p2["package_no"] == 1
            assert p1["token_ids"] == p2["token_ids"]
            assert {p1["replayed"], p2["replayed"]} == {False, True}

            ack = await ac.post(f"/rounds/{rid}/packages/1/ack")
            assert ack.json()["advanced"] is True
            await ac.post(f"/rounds/{rid}/finish")
            ended = await ac.get(f"/rounds/{rid}/claim")
            assert ended.status_code == 410

    asyncio.run(scenario())


# ---------------------------------------------------------------------------
# 晚到样本：claim 等待期间提交，必须被纳入同一个包（核心自测项）
# ---------------------------------------------------------------------------


def test_late_arrival_sample_included_in_waiting_package():
    async def scenario() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
            rid = new_round_id("late")
            r = await ac.post("/rounds", json={
                "round_id": rid,
                "pack_len": 32,
                "min_tokens": 30,          # A(6) 远不够，必须等
                "claim_wait_seconds": 2.0,
                "max_unconfirmed_samples": 10,
            })
            assert r.status_code == 200, r.text

            r = await ac.post(f"/rounds/{rid}/samples",
                              json={"sample_id": "A-short", "token_ids": [1] * 6})
            assert r.status_code == 200

            claim_task = asyncio.create_task(ac.get(f"/rounds/{rid}/claim"))
            await asyncio.sleep(0.5)  # 领包已进入“未达期望量，等新样本”状态

            # 晚到的 B 长度 24：与 A 合计 30，恰好达到期望量且填满 32? 6+24=30，填充2
            r = await ac.post(f"/rounds/{rid}/samples",
                              json={"sample_id": "B-late", "token_ids": [2] * 24})
            assert r.status_code == 200, r.text

            resp = await claim_task
            assert resp.status_code == 200, resp.text
            pkg = resp.json()
            assert pkg["status"] == "package"
            assert [s["sample_id"] for s in pkg["samples"]] == ["A-short", "B-late"]
            assert pkg["real_token_count"] == 30
            assert pkg["padding_count"] == 2
            # 确实经历了等待（约 0.5s），而不是立即封包
            assert pkg["wait_ms"] >= 350, pkg["wait_ms"]

            # 晚到场景收尾确认
            ack = await ac.post(f"/rounds/{rid}/packages/{pkg['package_no']}/ack")
            assert ack.json()["advanced"] is True
            await ac.post(f"/rounds/{rid}/finish")
            ended = await ac.get(f"/rounds/{rid}/claim")
            assert ended.status_code == 410

    asyncio.run(scenario())


def test_late_sample_that_improves_fill_is_chosen_over_earlier_alternatives():
    """等待中出现更优组合时，封包按最小填充选组合，且队首必在。"""

    async def scenario() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
            rid = new_round_id("latefill")
            await ac.post("/rounds", json={
                "round_id": rid, "pack_len": 24, "min_tokens": 20,
                "claim_wait_seconds": 2.0, "max_unconfirmed_samples": 20,
            })
            # 开领前只有队首 h(len6) 与 x(len8)：最优合计 14 < 20 -> 等待
            await ac.post(f"/rounds/{rid}/samples",
                          json={"sample_id": "h", "token_ids": [1] * 6})
            await ac.post(f"/rounds/{rid}/samples",
                          json={"sample_id": "x8", "token_ids": [2] * 8})

            claim_task = asyncio.create_task(ac.get(f"/rounds/{rid}/claim"))
            await asyncio.sleep(0.4)
            # 晚到 y(len10)：h+x8+y = 24 零填充，立即封包
            await ac.post(f"/rounds/{rid}/samples",
                          json={"sample_id": "y10", "token_ids": [3] * 10})
            resp = await claim_task
            pkg = resp.json()
            assert resp.status_code == 200, resp.text
            assert [s["sample_id"] for s in pkg["samples"]] == ["h", "x8", "y10"]
            assert pkg["padding_count"] == 0

            await ac.post(f"/rounds/{rid}/packages/{pkg['package_no']}/ack")
            await ac.post(f"/rounds/{rid}/finish")
            assert (await ac.get(f"/rounds/{rid}/claim")).status_code == 410

    asyncio.run(scenario())
