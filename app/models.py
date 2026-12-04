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


class SplitRequest(BaseModel):
    """拆包请求体。

    规范字段为 ``short_pack_len``（更小的新包长）；为兼容不同调用习惯，
    服务端还接受 ``new_pack_len / split_pack_len / short_len /
    target_pack_len / pack_len`` 等别名（见 main.resolve_short_pack_len）。
    """

    model_config = {"extra": "allow", "populate_by_name": True}

    short_pack_len: int | None = Field(
        default=None,
        ge=1,
        le=256,
        description="短包新包长：必须小于被拆普通包的 pack_len，且 1..=256。",
        examples=[8],
    )


class SplitByPackageIn(BaseModel):
    """``POST /rounds/{id}/split`` 别名路由的请求体：显式带原包号。"""

    model_config = {"extra": "allow", "populate_by_name": True}

    package_no: int = Field(..., ge=1, description="当前未确认的普通包号。")
    short_pack_len: int | None = Field(default=None, ge=1, le=256, examples=[8])


class SampleSpanOut(BaseModel):
    sample_id: str
    seq: int
    start: int
    length: int
    end: int


class SplitPackageItemOut(BaseModel):
    """拆包回执中的一个短包计划。"""

    package_no: int
    package_id: str
    split_index: int = Field(..., description="在拆包组内的序号，从 1 开始（即领取顺序）。")
    split_group_size: int
    pack_len: int
    pad_token_id: int
    sample_count: int
    real_token_count: int
    padding_count: int
    sample_ids: list[str] = Field(..., description="该短包按原顺序包含的样本编号。")
    samples: list[SampleSpanOut]


class SplitReceiptOut(BaseModel):
    """拆包回执：列出短包号及对应样本编号；重试返回同一原计划。"""

    status: Literal["split"] = "split"
    round_id: str
    original_package_no: int
    original_package_id: str
    original_pack_len: int
    short_pack_len: int
    split_count: int
    replayed: bool = Field(False, description="True 表示拆包已生效，本次是同参数重试，返回原计划。")
    replay_count: int = 0
    split_ms: float = Field(..., description="拆包请求服务端耗时（毫秒）：校验、顺序分组、分配短包号与建计划。")
    created_at: str
    packages: list[SplitPackageItemOut]
    sample_ids: list[str] = Field(..., description="整组短包按顺序覆盖的全部样本编号。")
    inflight_sample_count: int
    outstanding_package_no: int | None
    message: str | None = None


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
    wait_ms: float = Field(
        ...,
        description="本次领取交付耗时（毫秒）。普通包为从领包到封包（含凑包等待与张量构造）；"
        "短包首次领取为从该请求进入到短包张量准备完成（张量准备计入本请求），重领回传首次值。",
    )
    sealed_at: str = Field(..., description="封包时间（ISO 8601，UTC）。")
    kind: Literal["normal", "short"] = Field(
        "normal", description="包类型：normal 为普通队列包；short 为 OOM 拆包生成的短包。"
    )
    split_of_package_no: int | None = Field(
        None, description="短包所属的原普通包号；普通包为 null。"
    )
    split_index: int | None = Field(None, description="短包在拆包组内的顺序号（从 1 开始）。")
    split_group_size: int | None = Field(None, description="该拆包组的短包总数。")
    prepare_ms: float | None = Field(
        None, description="张量准备（build_package：拼接/位置/掩码/标签）实测耗时（毫秒）。"
    )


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
    split_group_count: int = Field(0, description="本轮回放中已发生的拆包组数（按原普通包号计）。")
    active_split_group_count: int = Field(
        0, description="尚有短包未全部确认的拆包组数。"
    )
    superseded_package_count: int = Field(
        0, description="已被拆包短包替换、不再作为领取槽位的原普通包数。"
    )
    outstanding_kind: Literal["normal", "short"] | None = Field(
        None, description="当前未确认槽位上的包类型。"
    )
    outstanding_split_of: int | None = Field(
        None, description="当前未确认短包所属的原普通包号。"
    )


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
    result: Literal["advanced", "duplicate", "superseded"] = Field(
        "duplicate",
        description="advanced=首次确认当前包并释放名额；duplicate=重复/非当前包确认，不推进；"
        "superseded=确认的原包已被拆包短包替换，仅提示，名额不动。",
    )
    released_sample_count: int = 0
    inflight_sample_count: int
    outstanding_package_no: int | None = None
    kind: Literal["normal", "short"] = "normal"
    superseded: bool = Field(False, description="True 表示被确认的原普通包已被短包组替换。")
    replaced_by_package_nos: list[int] = Field(
        default_factory=list, description="原包被拆成的短包号列表（按领取顺序）。"
    )
    short_pack_len: int | None = None
    next_short_package_no: int | None = Field(
        None, description="刚确认的短包所在拆包组中，下一个待领短包号；无则 null。"
    )
    reason: str | None = Field(
        None,
        description="未推进原因，如 already_acked / not_current_outstanding / "
        "package_superseded_by_split。",
    )
    message: str | None = None
