"""Pydantic 请求模型与 OpenAPI 展示用响应模型。"""

from __future__ import annotations

from typing import Literal, Union

from pydantic import BaseModel, Field, field_validator


class RoundCreate(BaseModel):
    """开轮参数。"""

    pack_len: int = Field(
        ...,
        ge=1,
        le=256,
        description="填包长：每个包补齐后的固定 token 长度，上限 256。",
        examples=[64],
    )
    min_tokens: int = Field(
        ...,
        ge=1,
        description="期望最低真实 token 数。当前组合达到该值即可提前封包；"
        "未达到时在等待窗口内继续等新样本。",
        examples=[32],
    )
    claim_wait_seconds: float = Field(
        ...,
        ge=0,
        le=3600,
        description="领包最长等待时间（秒）：凑包等待与 claim 长轮询共用的预算；"
        "到点则用当前最优组合封包。0 表示不等待。",
        examples=[3.0],
    )
    max_unconfirmed_samples: int = Field(
        ...,
        ge=1,
        le=1_000_000,
        description="未确认样本数上限：已提交但所在包尚未按包号 ack 的样本总数"
        "（待队列 + 唯一未确认包内）达到该值后，新提交拒收（409）。",
        examples=[16],
    )
    pad_token_id: int = Field(
        0,
        ge=0,
        description="补齐位使用的 token ID，默认 0。",
        examples=[0],
    )
    round_id: str | None = Field(
        None,
        min_length=1,
        max_length=128,
        description="可选的自定义轮次 ID；不传则服务端生成。",
    )
    name: str | None = Field(None, max_length=256, description="可选备注名。")


class SampleIn(BaseModel):
    """生产端提交的一条编号唯一的 token ID 序列。"""

    sample_id: Union[str, int, None] = Field(
        None,
        description="样本唯一编号（轮次内唯一）；重复提交返回 409。"
        "不传则由服务端分配 auto-<序号>。",
        examples=["s-0001"],
    )
    token_ids: list[int] = Field(
        ...,
        min_length=1,
        description="token ID 序列，整条入包；长度必须不超过开轮 pack_len。",
        examples=[[101, 203, 45, 77]],
    )

    @field_validator("token_ids")
    @classmethod
    def _validate_token_ids(cls, value: list[int]) -> list[int]:
        for token in value:
            if isinstance(token, bool) or not isinstance(token, int):
                raise ValueError("token_ids 必须全部为整数")
            if token < 0:
                raise ValueError("token_ids 不允许负数")
        return value

    @property
    def normalized_sample_id(self) -> str | None:
        if self.sample_id is None:
            return None
        return str(self.sample_id)


class AckIn(BaseModel):
    """按包号确认（/rounds/{id}/ack 的请求体别名）。"""

    package_no: int = Field(..., ge=1, description="要确认的包号（每轮单调递增，从 1 开始）。")


class SampleSpanOut(BaseModel):
    sample_id: str
    seq: int
    start: int
    length: int
    end: int


class PackageOut(BaseModel):
    """领包成功时返回的完整打包结果。"""

    status: Literal["package"] = "package"
    round_id: str
    package_no: int
    package_id: str
    replayed: bool = Field(False, description="True 表示这是未确认期间重领的原包。")
    reclaim_count: int = Field(0, description="该包被重复领取的次数。")
    pack_len: int
    pad_token_id: int
    token_ids: list[int] = Field(..., description="补齐到 pack_len 后的 token ID。")
    position_ids: list[int] = Field(
        ..., description="每个 token 在其所属样本内从 0 开始的位置；填充位为 0（已屏蔽）。"
    )
    causal_mask: list[list[int]] = Field(
        ...,
        description="形状 [pack_len][pack_len] 的 0/1 块内因果掩码："
        "1 表示允许第 i 行看第 j 列（同一样本且 j<=i）；填充位全 0。",
    )
    labels: list[int] = Field(
        ..., description="同一样本下一 token 标签；样本末 token 与填充位为 -100。"
    )
    loss_mask: list[int] = Field(..., description="1 表示参与损失（非末 token 的真实位置）。")
    padding_count: int = Field(..., description="填充位数。")
    real_token_count: int
    sample_count: int
    samples: list[SampleSpanOut]
    wait_ms: float = Field(..., description="等包耗时（毫秒）：本次凑包从领包到封包的等待时长。")
    sealed_at: str = Field(..., description="封包时间（ISO 8601，UTC）。")


class EmptyClaimOut(BaseModel):
    status: Literal["empty"]
    code: Literal["ROUND_TEMPORARILY_EMPTY"] = "ROUND_TEMPORARILY_EMPTY"
    round_id: str
    message: str
    waited_ms: float
    claim_wait_seconds: float
    queued_samples: int
    finished: bool = False


class EndedClaimOut(BaseModel):
    status: Literal["ended"]
    code: Literal["ROUND_ENDED"] = "ROUND_ENDED"
    round_id: str
    message: str
    finished: bool = True
    package_count: int
    acked_count: int


class RoundInfoOut(BaseModel):
    round_id: str
    name: str | None
    pack_len: int
    min_tokens: int
    claim_wait_seconds: float
    max_unconfirmed_samples: int
    pad_token_id: int
    finished: bool
    created_at: str
    queued_samples: int
    queued_token_count: int
    package_count: int
    acked_package_count: int
    outstanding_package_no: int | None
    inflight_sample_count: int
    unconfirmed_sample_limit: int


class SampleAcceptedOut(BaseModel):
    status: Literal["accepted"] = "accepted"
    round_id: str
    sample_id: str
    seq: int
    length: int
    queued_samples: int
    inflight_sample_count: int
    max_unconfirmed_samples: int


class AckOut(BaseModel):
    status: Literal["acknowledged"] = "acknowledged"
    round_id: str
    package_no: int
    duplicate: bool = Field(..., description="True 表示重复确认，未推进任何状态、未重复释放名额。")
    advanced: bool = Field(..., description="是否发生了新的确认推进（首次确认当前未确认包）。")
    released_sample_count: int = 0
    inflight_sample_count: int
    outstanding_package_no: int | None = None
