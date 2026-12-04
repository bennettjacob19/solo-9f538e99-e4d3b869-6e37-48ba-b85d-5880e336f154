"""FastAPI 单训练端打包 API 入口。

启动：
    uvicorn app.main:app --host 0.0.0.0 --port 8000
然后打开 http://localhost:8000/docs 进行交互式操作。
"""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, Query, Request
from fastapi.responses import JSONResponse, RedirectResponse

from .models import (
    AckIn,
    AckOut,
    PackageOut,
    RoundCreate,
    RoundInfoOut,
    SampleAcceptedOut,
    SampleIn,
    SplitByPackageIn,
    SplitReceiptOut,
    SplitRequest,
)
from .store import (
    ClaimEnded,
    ClaimTemporarilyEmpty,
    MissingShortPackLen,
    PackApiError,
    RoundConfig,
    RoundStore,
)

# 拆包新包长的兼容字段名：规范名 short_pack_len，其余为常见别名。
_SHORT_LEN_KEYS = (
    "short_pack_len",
    "new_pack_len",
    "split_pack_len",
    "short_len",
    "target_pack_len",
    "new_length",
    "short_length",
    "pack_len",
)


def resolve_short_pack_len(body: SplitRequest | SplitByPackageIn, query_value: int | None) -> int:
    """从请求体（多别名）或查询参数中解析更小的短包长。"""
    if getattr(body, "short_pack_len", None) is not None:
        return int(body.short_pack_len)  # type: ignore[arg-type]
    extra: dict[str, Any] = getattr(body, "model_extra", None) or {}
    for key in _SHORT_LEN_KEYS:
        if key == "short_pack_len":
            continue
        value = extra.get(key)
        if isinstance(value, bool):
            continue
        if isinstance(value, int):
            if 1 <= value <= 256:
                return value
        elif isinstance(value, str) and value.strip().isdigit():
            parsed = int(value.strip())
            if 1 <= parsed <= 256:
                return parsed
    if query_value is not None:
        return query_value
    raise MissingShortPackLen(
        "拆包请求缺少更小的新包长：请在 JSON 体中传 \"short_pack_len\": <1..256 且小于原包长>，"
        "或使用查询参数 ?short_pack_len=<n>。",
        {"accepted_keys": list(_SHORT_LEN_KEYS), "query_param": "short_pack_len"},
    )

app = FastAPI(
    title="Token Packing API（微调短样本打包 + 显存不足短包拆包）",
    version="1.1.0",
    description=(
        "面向语言模型微调的单训练端打包服务。\n\n"
        "1. `POST /rounds` 开轮：填包长（≤256）、期望最低 token 数、"
        "领包最长等待时间、未确认样本数上限。\n"
        "2. 生产端 `POST /rounds/{id}/samples` 陆续提交编号唯一的 token ID 序列，"
        "最后 `POST /rounds/{id}/finish` 报送完成。\n"
        "3. 训练端 `GET /rounds/{id}/claim` 领包；未确认期间重复领取返回原包；"
        "`POST /rounds/{id}/packages/{no}/ack` 凭包号确认释放名额。\n"
        "4. 无样本时区分 `status=empty`（暂空，可继续等）与 HTTP 410 "
        "`status=ended`（已结束）。\n"
        "5. **显存不足拆包**：训练端凭当前未确认的普通包号调用 "
        "`POST /rounds/{id}/packages/{no}/split`，传更小的 `short_pack_len`；"
        "服务端按原顺序把完整样本分到短包、各补齐到新包长，回执列出短包号与样本编号及耗时。"
        "单条样本超长返回 `422 split_sample_too_long` 并报编号，原包仍可重领；"
        "原包已确认则首次拆包 `409` 拒绝；拆包生效后同参数重试返回原计划；"
        "再确认原包返回 `result=superseded` 提示已被短包替换、名额不动。"
        "之后仍用 `GET /claim` 按顺序领短包、未确认重领同一包，"
        "只有当前领到的短包能首次确认并释放本包名额，整组确认完才领普通队列下一包。\n\n"
        "所有状态保存在进程内存中，适合单训练端/单容器场景。"
    ),
    openapi_tags=[
        {"name": "meta", "description": "健康检查与入口"},
        {"name": "rounds", "description": "开轮、轮次查询、报送完成"},
        {"name": "samples", "description": "生产端提交样本"},
        {"name": "packages", "description": "训练端领包、重领、确认、查包"},
        {"name": "split", "description": "显存不足时把未确认普通包按更小包长拆成有序短包组"},
    ],
)

store = RoundStore()


# ---------------------------------------------------------------------------
# 异常处理：统一错误体 {"error": {"code", "message", "details"}}
# ---------------------------------------------------------------------------


@app.exception_handler(PackApiError)
async def pack_api_error_handler(_: Request, exc: PackApiError) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": {"code": exc.code, "message": exc.message, "details": exc.details}},
    )


@app.exception_handler(ClaimTemporarilyEmpty)
async def claim_empty_handler(_: Request, exc: ClaimTemporarilyEmpty) -> JSONResponse:
    return JSONResponse(
        status_code=200,
        content={
            "status": "empty",
            "code": "ROUND_TEMPORARILY_EMPTY",
            "round_id": exc.round_id,
            "message": "轮次仍在进行，但在领包等待窗口内没有任何待打包样本（暂空）。",
            "waited_ms": round(exc.waited_ms, 3),
            "claim_wait_seconds": exc.claim_wait_seconds,
            "queued_samples": exc.queued_samples,
            "finished": False,
        },
    )


@app.exception_handler(ClaimEnded)
async def claim_ended_handler(_: Request, exc: ClaimEnded) -> JSONResponse:
    return JSONResponse(
        status_code=410,
        content={
            "status": "ended",
            "code": "ROUND_ENDED",
            "round_id": exc.round_id,
            "message": "生产端已报送完成，队列已空且没有未确认包：轮次已结束。",
            "finished": True,
            "package_count": exc.package_count,
            "acked_count": exc.acked_count,
            "superseded_count": exc.superseded_count,
        },
    )


# ---------------------------------------------------------------------------
# meta
# ---------------------------------------------------------------------------


@app.get("/", include_in_schema=False)
async def root() -> RedirectResponse:
    return RedirectResponse(url="/docs")


@app.get("/healthz", tags=["meta"], summary="健康检查")
async def healthz() -> dict[str, str]:
    return {"status": "ok"}


# ---------------------------------------------------------------------------
# rounds
# ---------------------------------------------------------------------------


@app.post(
    "/rounds",
    response_model=RoundInfoOut,
    tags=["rounds"],
    summary="开轮：设置包长、期望最低 token 数、等待时间与未确认样本上限",
)
async def create_round(body: RoundCreate) -> dict:
    config = RoundConfig(
        pack_len=body.pack_len,
        min_tokens=body.min_tokens,
        claim_wait_seconds=body.claim_wait_seconds,
        max_unconfirmed_samples=body.max_unconfirmed_samples,
        pad_token_id=body.pad_token_id,
    )
    round_obj = await store.create_round(config, round_id=body.round_id, name=body.name)
    return round_obj.info()


@app.get("/rounds", tags=["rounds"], summary="列出全部轮次")
async def list_rounds() -> dict[str, list[dict]]:
    return {"rounds": store.list_rounds()}


@app.get(
    "/rounds/{round_id}",
    response_model=RoundInfoOut,
    tags=["rounds"],
    summary="查询轮次状态与计数",
)
async def get_round(round_id: str) -> dict:
    return store.get_round(round_id).info()


@app.post(
    "/rounds/{round_id}/finish",
    tags=["rounds"],
    summary="生产端报送完成（最后一个样本之后调用，可重复调用，幂等）",
)
async def finish_round(round_id: str) -> dict:
    return await store.finish_round(round_id)


# ---------------------------------------------------------------------------
# samples
# ---------------------------------------------------------------------------


@app.post(
    "/rounds/{round_id}/samples",
    response_model=SampleAcceptedOut,
    tags=["samples"],
    summary="提交一条编号唯一的 token ID 序列（样本整条入包）",
)
async def submit_sample(round_id: str, body: SampleIn) -> dict:
    return await store.add_sample(
        round_id,
        sample_id=body.normalized_sample_id,
        token_ids=body.token_ids,
    )


# ---------------------------------------------------------------------------
# packages
# ---------------------------------------------------------------------------


@app.get(
    "/rounds/{round_id}/claim",
    response_model=PackageOut,
    tags=["packages"],
    summary="领包（长轮询凑包）；未确认时重复调用返回同一原包",
    responses={
        200: {
            "description": "成功返回 PackageOut；等待窗口内无样本时返回 "
            '{"status":"empty", ...}（HTTP 200）。',
            "content": {
                "application/json": {
                    "examples": {
                        "package": {"summary": "领到包", "value": {"status": "package", "package_no": 1}},
                        "empty": {
                            "summary": "暂空（轮次进行中）",
                            "value": {
                                "status": "empty",
                                "code": "ROUND_TEMPORARILY_EMPTY",
                                "waited_ms": 300.0,
                            },
                        },
                    }
                }
            },
        },
        410: {
            "description": "轮次已结束且无待领包（已结束，区别于暂空）",
            "content": {
                "application/json": {
                    "example": {
                        "status": "ended",
                        "code": "ROUND_ENDED",
                        "package_count": 3,
                        "acked_count": 3,
                    }
                }
            },
        },
        404: {"description": "轮次不存在"},
    },
)
async def claim_package(round_id: str) -> dict:
    return await store.claim(round_id)


@app.post(
    "/rounds/{round_id}/packages/{package_no}/ack",
    response_model=AckOut,
    tags=["packages"],
    summary="凭包号确认包并释放未确认样本名额（重复确认幂等不推进）",
)
async def acknowledge_package(round_id: str, package_no: int) -> dict:
    return await store.ack(round_id, package_no)


@app.post(
    "/rounds/{round_id}/ack",
    response_model=AckOut,
    tags=["packages"],
    summary="确认包的请求体别名：body 传 {\"package_no\": 1}",
)
async def acknowledge_package_by_body(round_id: str, body: AckIn) -> dict:
    return await store.ack(round_id, body.package_no)


# ---------------------------------------------------------------------------
# split：显存不足时把当前未确认普通包拆成有序短包组
# ---------------------------------------------------------------------------


@app.post(
    "/rounds/{round_id}/packages/{package_no}/split",
    response_model=SplitReceiptOut,
    tags=["split"],
    summary="拆包：凭当前未确认普通包号 + 更小包长，按原顺序生成短包组",
    responses={
        200: {
            "description": "拆包生效（或同参数重试返回原计划，replayed=true）；"
            "回执 packages 列出短包号与对应样本编号，split_ms 为本次执行耗时。",
        },
        404: {"description": "轮次或原包不存在（round_not_found / package_not_found）"},
        409: {
            "description": "原包已确认/非当前未确认普通包（split_rejected）、"
            "短包再次拆包（package_not_splittable）或同原包不同短包长冲突（split_plan_conflict）。",
        },
        422: {
            "description": "短包长越界/不小于原包长（split_len_not_smaller）、"
            "缺少新包长（missing_short_pack_len）或单条样本超长（split_sample_too_long，"
            "details.offending_samples 报出编号；原包仍可 GET /claim 重领）。",
        },
    },
)
async def split_package(
    round_id: str,
    package_no: int,
    body: SplitRequest,
    short_pack_len: int | None = Query(default=None, ge=1, le=256, description="可选查询参数形式的新包长"),
) -> dict:
    new_len = resolve_short_pack_len(body, short_pack_len)
    return await store.split_package(round_id, package_no, new_len)


@app.post(
    "/rounds/{round_id}/split",
    response_model=SplitReceiptOut,
    tags=["split"],
    summary="拆包别名路由：请求体显式传 {\"package_no\": 1, \"short_pack_len\": 8}",
)
async def split_round_by_body(
    round_id: str,
    body: SplitByPackageIn,
    short_pack_len: int | None = Query(default=None, ge=1, le=256),
) -> dict:
    new_len = resolve_short_pack_len(body, short_pack_len)
    return await store.split_package(round_id, body.package_no, new_len)


@app.get(
    "/rounds/{round_id}/packages/{package_no}",
    response_model=PackageOut,
    tags=["packages"],
    summary="按包号查看已封包内容（重领的官方路径仍是 GET /claim）",
)
async def get_package(round_id: str, package_no: int) -> dict:
    return await store.get_package(round_id, package_no)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=False)

