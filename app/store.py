"""轮次内存状态与打包编排（asyncio 单进程）。

一致性要点
----------
* 每个轮次一把 ``lock`` 保护队列/包状态，一把 ``claim_lock`` 串行化领包编排，
  保证同一轮次任意时刻至多有一个“已交付未确认”的包（``outstanding``）。
* 领包时若已有 outstanding，直接返回原包（重领），不重新选样、不生成新包号；
  拆包生成的短包在**首次领取**时才做张量准备（耗时计入该 claim 请求），
  首次领取返回 ``replayed=false``，之后未确认重领返回同一短包（``replayed=true``）。
* ack 只在确认号恰好等于当前 outstanding 包号时清除 outstanding 并释放该包样本名额；
  对已确认包的重复 ack 是幂等 no-op，不会触碰更新的 outstanding，也不推进包号。
* “未确认样本数”= 待打包队列样本数 + 当前普通 outstanding 包内样本数
  + 所有未确认拆包短包内样本数（拆包后原包被短包组替换，原包 ack 只提示替换、
  不释放名额；名额由短包逐个首次确认释放）；ack 后对应样本才移出计数，
  形成生产端背压配额。

短包拆包（显存不足时的 OOM 续领）
----------------------------------
* ``POST .../packages/{no}/split`` 仅凭“当前未确认的普通包号 + 更小的包长”
  发起；服务端按原顺序把原包完整样本切成连续分组，分配**全局递增的新包号**
  作为短包号，回执列出每个短包号及其样本编号与耗时 ``split_ms``。
* 任一单条样本长于新包长：``422 split_sample_too_long`` 并报出编号，
  不产生任何状态变更，原普通包仍是 outstanding，``GET /claim`` 可照常重领。
* 原包已确认（或不是当前 outstanding 普通包）时首次拆包：``409`` 拒绝。
* 拆包生效后同参数重试：返回同一原计划（``replayed=true``，原 ``split_ms``），
  不新建包；不同短包长重试：``409 split_plan_conflict``。
* 拆包后 outstanding 切换为组内第 1 个短包；训练端仍用 ``GET /claim`` 按顺序
  领短包、未确认重领同一包；只有当前 outstanding 短包能首次 ack 并释放本包名额；
  整组短包全部确认后，claim 才回到普通队列选下一包。准备/消费短包期间
  生产端提交的新样本照常进入普通队列并受同一配额约束。
* 对已被替换的原包发 ack：``200`` 但 ``advanced=false, result=superseded``，
  带回 ``replaced_by_package_nos`` 提示，名额不动。
"""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from .packing import Sample, SampleExceedsShortLen, build_package, partition_ordered_groups, select_combo


# ---------------------------------------------------------------------------
# 领域异常（由 main 映射为 HTTP 响应）
# ---------------------------------------------------------------------------


class PackApiError(Exception):
    code: str = "pack_api_error"
    status_code: int = 400

    def __init__(self, message: str, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.message = message
        self.details = details or {}


class RoundNotFound(PackApiError):
    code = "round_not_found"
    status_code = 404


class PackageNotFound(PackApiError):
    code = "package_not_found"
    status_code = 404


class DuplicateSample(PackApiError):
    code = "duplicate_sample_id"
    status_code = 409


class RoundAlreadyFinished(PackApiError):
    code = "round_finished"
    status_code = 409


class QuotaExceeded(PackApiError):
    code = "unconfirmed_quota_exceeded"
    status_code = 409


class SampleTooLong(PackApiError):
    code = "sample_too_long"
    status_code = 422


class SplitSampleTooLong(PackApiError):
    """拆包时单条样本超过新短包长：报出编号，原包保持可重领。"""

    code = "split_sample_too_long"
    status_code = 422


class SplitRejected(PackApiError):
    """首次拆包前置条件不满足（原包已确认 / 非当前未确认普通包等）。"""

    code = "split_rejected"
    status_code = 409


class SplitPlanConflict(PackApiError):
    """同一原包已按另一个短包长拆过，不能重复建立不同计划。"""

    code = "split_plan_conflict"
    status_code = 409


class PackageNotSplittable(PackApiError):
    """对短包再次拆包等不支持的操作。"""

    code = "package_not_splittable"
    status_code = 409


class ShortPackageNotClaimed(PackApiError):
    """短包尚未经 GET /claim 首次领取，不能首次确认释放名额。"""

    code = "short_package_not_claimed"
    status_code = 409


class SplitLenNotSmaller(PackApiError):
    """请求的短包长不小于原包长（拆包要求更小的包长）。"""

    code = "split_len_not_smaller"
    status_code = 422


class MissingShortPackLen(PackApiError):
    """拆包请求未提供新包长。"""

    code = "missing_short_pack_len"
    status_code = 422


class ClaimEnded(Exception):
    """领包时轮次已结束且无待领包（HTTP 410）。"""

    def __init__(
        self,
        round_id: str,
        package_count: int,
        acked_count: int,
        superseded_count: int = 0,
    ):
        self.round_id = round_id
        self.package_count = package_count
        self.acked_count = acked_count
        self.superseded_count = superseded_count


class ClaimTemporarilyEmpty(Exception):
    """等待窗口内始终没有样本（HTTP 200 + status=empty）。"""

    def __init__(
        self,
        round_id: str,
        waited_ms: float,
        claim_wait_seconds: float,
        queued_samples: int = 0,
    ):
        self.round_id = round_id
        self.waited_ms = waited_ms
        self.claim_wait_seconds = claim_wait_seconds
        self.queued_samples = queued_samples


# ---------------------------------------------------------------------------
# 配置与运行时对象
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RoundConfig:
    pack_len: int
    min_tokens: int
    claim_wait_seconds: float
    max_unconfirmed_samples: int
    pad_token_id: int = 0


@dataclass
class Package:
    no: int
    round_id: str
    samples: list[Sample]
    payload: dict[str, Any] | None
    pack_len: int
    pad_token_id: int
    created_monotonic: float
    sealed_at_iso: str
    wait_ms: float
    acked: bool = False
    acked_at_iso: str | None = None
    reclaim_count: int = 0
    # 拆包相关
    kind: str = "normal"  # "normal" | "short"
    split_of_package_no: int | None = None
    split_index: int | None = None
    split_group_size: int | None = None
    superseded: bool = False  # 原普通包已被拆包短包组替换
    delivered: bool = True  # 短包在 split 时仅建计划，首次 claim 才交付并构造张量
    prepare_ms: float = 0.0  # 张量准备耗时（毫秒）

    @property
    def sample_count(self) -> int:
        return len(self.samples)

    def to_response(self, replayed: bool) -> dict[str, Any]:
        assert self.payload is not None, "短包张量必须在首次领取前惰性构造"
        return {
            **self.payload,
            "status": "package",
            "round_id": self.round_id,
            "package_no": self.no,
            "package_id": f"{self.round_id}-p{self.no:04d}",
            "replayed": replayed,
            "reclaim_count": self.reclaim_count,
            "pack_len": self.pack_len,
            "pad_token_id": self.pad_token_id,
            "wait_ms": round(self.wait_ms, 3),
            "sealed_at": self.sealed_at_iso,
            "sample_count": self.sample_count,
            "kind": self.kind,
            "split_of_package_no": self.split_of_package_no,
            "split_index": self.split_index,
            "split_group_size": self.split_group_size,
            "prepare_ms": round(self.prepare_ms, 3) if self.prepare_ms else None,
        }


@dataclass
class SplitPlan:
    """一次拆包的原计划：原普通包 -> 有序短包组。"""

    original_package_no: int
    short_pack_len: int
    created_monotonic: float
    created_at_iso: str
    split_ms: float
    short_packages: list[Package]
    replay_count: int = 0

    @property
    def short_nos(self) -> list[int]:
        return [p.no for p in self.short_packages]

    def has_unacked(self) -> bool:
        return any(not p.acked for p in self.short_packages)


@dataclass
class Round:
    id: str
    config: RoundConfig
    name: str | None = None
    created_at_iso: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    claim_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    cond: asyncio.Condition = field(init=False)

    queue: list[Sample] = field(default_factory=list)
    known_sample_ids: set[str] = field(default_factory=set)
    packages: dict[int, Package] = field(default_factory=dict)
    # key = 被拆的原普通包号；按拆包发生顺序插入
    splits: dict[int, SplitPlan] = field(default_factory=dict)
    outstanding: Package | None = None
    finished: bool = False
    next_package_no: int = 1
    seq_counter: int = 0

    def __post_init__(self) -> None:
        # Condition 复用同一把锁，notify 必须在持有 lock 时调用。
        self.cond = asyncio.Condition(self.lock)

    def inflight_sample_count(self) -> int:
        """未确认样本数 = 待队列 + 当前普通 outstanding 包 + 所有未确认短包。

        拆包后原普通包已被短包组替换（不计），其样本由组内短包承载；
        短包即使尚未成为 outstanding（组内排在后面）也仍占名额，
        直到该短包被首次 ack 才释放本包样本。
        """
        count = len(self.queue)
        if self.outstanding is not None and self.outstanding.kind == "normal":
            count += len(self.outstanding.samples)
        for plan in self.splits.values():
            count += sum(len(sp.samples) for sp in plan.short_packages if not sp.acked)
        return count

    def first_pending_short(self) -> Package | None:
        """按拆包组/组内顺序返回第一个尚未确认的短包（即下一个该领的短包）。"""
        for plan in self.splits.values():
            for sp in plan.short_packages:
                if not sp.acked:
                    return sp
        return None

    def split_plan_for(self, package_no: int) -> SplitPlan | None:
        return self.splits.get(package_no)

    def info(self) -> dict[str, Any]:
        queued_tokens = sum(s.length for s in self.queue)
        acked = sum(1 for p in self.packages.values() if p.acked)
        superseded = sum(1 for p in self.packages.values() if p.superseded)
        active_splits = sum(1 for plan in self.splits.values() if plan.has_unacked())
        return {
            "round_id": self.id,
            "name": self.name,
            "pack_len": self.config.pack_len,
            "min_tokens": self.config.min_tokens,
            "claim_wait_seconds": self.config.claim_wait_seconds,
            "max_unconfirmed_samples": self.config.max_unconfirmed_samples,
            "pad_token_id": self.config.pad_token_id,
            "finished": self.finished,
            "created_at": self.created_at_iso,
            "queued_samples": len(self.queue),
            "queued_token_count": queued_tokens,
            "package_count": len(self.packages),
            "acked_package_count": acked,
            "outstanding_package_no": self.outstanding.no if self.outstanding else None,
            "inflight_sample_count": self.inflight_sample_count(),
            "unconfirmed_sample_limit": self.config.max_unconfirmed_samples,
            "split_group_count": len(self.splits),
            "active_split_group_count": active_splits,
            "superseded_package_count": superseded,
            "outstanding_kind": self.outstanding.kind if self.outstanding else None,
            "outstanding_split_of": (
                self.outstanding.split_of_package_no if self.outstanding else None
            ),
        }


class RoundStore:
    """进程内轮次存储（单训练端场景，单 uvicorn 进程即可）。"""

    def __init__(self) -> None:
        self._rounds: dict[str, Round] = {}
        self._registry_lock = asyncio.Lock()

    async def create_round(
        self,
        config: RoundConfig,
        round_id: str | None = None,
        name: str | None = None,
    ) -> Round:
        rid = round_id or f"r{uuid.uuid4().hex[:12]}"
        async with self._registry_lock:
            if rid in self._rounds:
                raise PackApiError(
                    f"轮次 {rid!r} 已存在",
                    code="round_id_conflict",
                    status_code=409,
                )
            round_obj = Round(id=rid, config=config, name=name)
            self._rounds[rid] = round_obj
        return round_obj

    def get_round(self, round_id: str) -> Round:
        round_obj = self._rounds.get(round_id)
        if round_obj is None:
            raise RoundNotFound(f"轮次 {round_id!r} 不存在", {"round_id": round_id})
        return round_obj

    def list_rounds(self) -> list[dict[str, Any]]:
        return [r.info() for r in sorted(self._rounds.values(), key=lambda r: r.created_at_iso)]

    # ------------------------------------------------------------------
    # 生产端
    # ------------------------------------------------------------------

    async def add_sample(
        self,
        round_id: str,
        sample_id: str | None,
        token_ids: list[int],
    ) -> dict[str, Any]:
        round_obj = self.get_round(round_id)
        async with round_obj.lock:
            if round_obj.finished:
                raise RoundAlreadyFinished(
                    "轮次已报送完成，不能再提交样本",
                    {"round_id": round_id},
                )

            round_obj.seq_counter += 1
            seq = round_obj.seq_counter
            sid = sample_id or f"auto-{seq}"

            if sid in round_obj.known_sample_ids:
                raise DuplicateSample(
                    f"样本编号 {sid!r} 在轮次 {round_id!r} 中已存在",
                    {"round_id": round_id, "sample_id": sid},
                )

            length = len(token_ids)
            if length > round_obj.config.pack_len:
                raise SampleTooLong(
                    f"样本 {sid!r} 长度 {length} 超过填包长 "
                    f"{round_obj.config.pack_len}（样本须整条入包）",
                    {
                        "round_id": round_id,
                        "sample_id": sid,
                        "sample_length": length,
                        "pack_len": round_obj.config.pack_len,
                    },
                )

            inflight = round_obj.inflight_sample_count()
            limit = round_obj.config.max_unconfirmed_samples
            if inflight + 1 > limit:
                raise QuotaExceeded(
                    f"未确认样本数上限 {limit} 已达（当前 {inflight}），拒收新样本；"
                    "请训练端凭包号确认后再提交",
                    {
                        "round_id": round_id,
                        "limit": limit,
                        "current_inflight": inflight,
                        "attempted_sample_id": sid,
                    },
                )

            sample = Sample(sample_id=sid, seq=seq, token_ids=tuple(token_ids))
            round_obj.queue.append(sample)
            round_obj.known_sample_ids.add(sid)
            # 唤醒正在凑包等待的领包请求；等待期间照常接样。
            round_obj.cond.notify_all()

            return {
                "status": "accepted",
                "round_id": round_id,
                "sample_id": sid,
                "seq": seq,
                "length": length,
                "queued_samples": len(round_obj.queue),
                "inflight_sample_count": round_obj.inflight_sample_count(),
                "max_unconfirmed_samples": limit,
            }

    async def finish_round(self, round_id: str) -> dict[str, Any]:
        round_obj = self.get_round(round_id)
        async with round_obj.lock:
            already = round_obj.finished
            round_obj.finished = True
            round_obj.cond.notify_all()
            info = round_obj.info()
        info["already_finished"] = already
        return info

    # ------------------------------------------------------------------
    # 训练端：领包 / 重领 / 确认
    # ------------------------------------------------------------------

    @staticmethod
    def _build_payload(pkg: Package) -> None:
        """构造（或复用）包的训练张量；张量准备耗时记入 ``pkg.prepare_ms``。

        短包在拆包时只建计划，首次领取时才调用本方法，因此张量准备的
        实际执行请求就是“短包首次领取”，其 ``wait_ms`` 包含本耗时。
        """
        if pkg.payload is not None:
            return
        t0 = time.perf_counter()
        built = build_package(
            pkg.samples,
            pack_len=pkg.pack_len,
            pad_token_id=pkg.pad_token_id,
        )
        pkg.payload = built.to_dict()
        pkg.prepare_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    def _serve_outstanding(
        self, round_obj: Round, pkg: Package, start_monotonic: float, start_perf: float
    ) -> dict[str, Any]:
        """返回当前 outstanding 包：短包首次领取则此刻构造张量并交付，否则重领。"""
        if not pkg.delivered:
            self._build_payload(pkg)
            pkg.delivered = True
            # 短包首次领取耗时用 perf_counter 高分辨率计时（uvloop 的 loop.time
            # 在亚毫秒级可能只有毫秒粒度），包含张量准备与响应字典构造。
            pkg.wait_ms = (time.perf_counter() - start_perf) * 1000.0
            return pkg.to_response(replayed=False)
        pkg.reclaim_count += 1
        return pkg.to_response(replayed=True)

    def _deliver_next_short(
        self, round_obj: Round, pkg: Package, start_monotonic: float, start_perf: float
    ) -> dict[str, Any]:
        """按顺序交付拆包组中的下一个短包（首次领取即构造张量）。"""
        self._build_payload(pkg)
        pkg.delivered = True
        pkg.wait_ms = (time.perf_counter() - start_perf) * 1000.0
        round_obj.outstanding = pkg
        return pkg.to_response(replayed=False)

    async def claim(self, round_id: str) -> dict[str, Any]:
        round_obj = self.get_round(round_id)

        # claim_lock 串行化同一轮的领包编排，避免两个并发 claim 各封一个包。
        async with round_obj.claim_lock:
            loop = asyncio.get_running_loop()
            start_monotonic = loop.time()
            start_perf = time.perf_counter()

            # 1) 已有未确认包：普通包重领原包；短包则区分首次领取/重领。
            async with round_obj.lock:
                if round_obj.outstanding is not None:
                    return self._serve_outstanding(
                        round_obj, round_obj.outstanding, start_monotonic, start_perf
                    )

                # 2) 拆包组还有按顺序待领的短包：整组确认完之前不回普通队列。
                next_short = round_obj.first_pending_short()
                if next_short is not None:
                    return self._deliver_next_short(
                        round_obj, next_short, start_monotonic, start_perf
                    )

            deadline = start_monotonic + round_obj.config.claim_wait_seconds

            # cond 复用 round_obj.lock；wait 期间释放锁，样本提交可进入。
            async with round_obj.cond:
                while True:
                    # 防御性复查（claim_lock 已保证编排串行）。
                    if round_obj.outstanding is not None:
                        return self._serve_outstanding(
                            round_obj, round_obj.outstanding, start_monotonic, start_perf
                        )

                    # 拆包短包优先：例如上一个短包刚被 ack、槽位清空后的下一次 claim。
                    next_short = round_obj.first_pending_short()
                    if next_short is not None:
                        return self._deliver_next_short(
                            round_obj, next_short, start_monotonic, start_perf
                        )

                    if not round_obj.queue:
                        if round_obj.finished:
                            raise ClaimEnded(
                                round_id,
                                len(round_obj.packages),
                                sum(1 for p in round_obj.packages.values() if p.acked),
                                sum(1 for p in round_obj.packages.values() if p.superseded),
                            )
                        remaining = deadline - loop.time()
                        if remaining <= 0:
                            raise ClaimTemporarilyEmpty(
                                round_id,
                                waited_ms=(loop.time() - start_monotonic) * 1000.0,
                                claim_wait_seconds=round_obj.config.claim_wait_seconds,
                                queued_samples=len(round_obj.queue),
                            )
                        # asyncio.Condition.wait 本身不支持 timeout，用 wait_for 封顶。
                        try:
                            await asyncio.wait_for(round_obj.cond.wait(), timeout=remaining)
                        except asyncio.TimeoutError:
                            pass
                        continue

                    combo = select_combo(round_obj.queue, round_obj.config.pack_len)
                    real_tokens = sum(s.length for s in combo)
                    padding = round_obj.config.pack_len - real_tokens
                    now = loop.time()

                    seal_by_target = real_tokens >= round_obj.config.min_tokens
                    seal_by_full = padding == 0
                    seal_by_finish = round_obj.finished
                    seal_by_timeout = now >= deadline

                    if not (seal_by_target or seal_by_full or seal_by_finish or seal_by_timeout):
                        remaining = deadline - now
                        if remaining <= 0:
                            pass  # 到时限，用当前最优组合封包
                        else:
                            # 未达期望量：等新样本；notify 后回到循环重新选组合。
                            try:
                                await asyncio.wait_for(
                                    round_obj.cond.wait(), timeout=remaining
                                )
                            except asyncio.TimeoutError:
                                pass
                            continue

                    # 封包：从队列移除入选样本。
                    chosen_ids = {s.sample_id for s in combo}
                    round_obj.queue = [
                        s for s in round_obj.queue if s.sample_id not in chosen_ids
                    ]

                    package_no = round_obj.next_package_no
                    round_obj.next_package_no += 1

                    t_build = time.perf_counter()
                    built = build_package(
                        combo,
                        pack_len=round_obj.config.pack_len,
                        pad_token_id=round_obj.config.pad_token_id,
                    )
                    prepare_ms = round((time.perf_counter() - t_build) * 1000.0, 3)
                    payload = built.to_dict()

                    # 与 deadline 用的 loop 时钟分开：wait_ms 面向观测，
                    # 用 perf_counter 保证亚毫秒封包（含张量准备）也有非零耗时。
                    wait_ms = (time.perf_counter() - start_perf) * 1000.0
                    package = Package(
                        no=package_no,
                        round_id=round_id,
                        samples=combo,
                        payload=payload,
                        pack_len=round_obj.config.pack_len,
                        pad_token_id=round_obj.config.pad_token_id,
                        created_monotonic=time.monotonic(),
                        sealed_at_iso=datetime.now(timezone.utc).isoformat(),
                        wait_ms=wait_ms,
                        kind="normal",
                        delivered=True,
                        prepare_ms=prepare_ms,
                    )

                    round_obj.packages[package_no] = package
                    round_obj.outstanding = package
                    return package.to_response(replayed=False)

    async def ack(self, round_id: str, package_no: int) -> dict[str, Any]:
        round_obj = self.get_round(round_id)
        async with round_obj.lock:
            package = round_obj.packages.get(package_no)
            if package is None:
                raise PackageNotFound(
                    f"包号 {package_no} 在轮次 {round_id!r} 中不存在",
                    {"round_id": round_id, "package_no": package_no},
                )

            # 1) 确认的是已被拆包短包替换的原普通包：只提示，绝不释放名额。
            plan = round_obj.split_plan_for(package_no)
            if package.kind == "normal" and package.superseded and plan is not None:
                next_short = round_obj.first_pending_short()
                return {
                    "status": "acknowledged",
                    "round_id": round_id,
                    "package_no": package_no,
                    "duplicate": False,
                    "advanced": False,
                    "result": "superseded",
                    "released_sample_count": 0,
                    "inflight_sample_count": round_obj.inflight_sample_count(),
                    "outstanding_package_no": (
                        round_obj.outstanding.no if round_obj.outstanding is not None else None
                    ),
                    "kind": "normal",
                    "superseded": True,
                    "replaced_by_package_nos": plan.short_nos,
                    "short_pack_len": plan.short_pack_len,
                    "next_short_package_no": next_short.no if next_short is not None else None,
                    "reason": "package_superseded_by_split",
                    "message": (
                        f"原包 {package_no} 已因显存不足被拆为 {len(plan.short_packages)} 个"
                        f"短包（包号 {plan.short_nos}，新包长 {plan.short_pack_len}）替换；"
                        "请用 GET /claim 按短包号顺序领取并逐个确认，"
                        "每个短包首次确认时只释放本包样本名额；本次对原包的确认不推进、不释放名额。"
                    ),
                }

            current = round_obj.outstanding
            if current is not None and current.no == package_no:
                # 协议顺序：短包必须先经 GET /claim 首次领取（张量在该请求构造），
                # 才能首次确认并释放本包名额；仅凭回执包号直接 ack 第一个短包将被拒绝。
                if package.kind == "short" and not package.delivered:
                    raise ShortPackageNotClaimed(
                        f"短包 {package_no} 已在拆包计划中但尚未通过 GET /claim 首次领取；"
                        "请先按顺序调用 GET /rounds/{round_id}/claim 领取该短包，"
                        "再凭包号确认。",
                        {
                            "round_id": round_id,
                            "package_no": package_no,
                            "kind": "short",
                            "split_of_package_no": package.split_of_package_no,
                            "outstanding_package_no": current.no,
                        },
                    )
                # 2) 首次确认当前未确认包（普通包或当前已领到的短包）：释放该包样本名额。
                package.acked = True
                package.acked_at_iso = datetime.now(timezone.utc).isoformat()
                round_obj.outstanding = None

                next_short: Package | None = None
                if package.kind == "short" and package.split_of_package_no is not None:
                    plan = round_obj.split_plan_for(package.split_of_package_no)
                    if plan is not None:
                        # 同组内下一个未确认短包（可能正是下一次 claim 要交付的）。
                        next_short = round_obj.first_pending_short()

                return {
                    "status": "acknowledged",
                    "round_id": round_id,
                    "package_no": package_no,
                    "duplicate": False,
                    "advanced": True,
                    "result": "advanced",
                    "released_sample_count": package.sample_count,
                    "inflight_sample_count": round_obj.inflight_sample_count(),
                    "outstanding_package_no": None,
                    "kind": package.kind,
                    "superseded": False,
                    "replaced_by_package_nos": [],
                    "short_pack_len": package.pack_len if package.kind == "short" else None,
                    "next_short_package_no": next_short.no if next_short is not None else None,
                    "reason": None,
                    "message": None,
                }

            # 3) 重复确认（包已确认，或确认的是历史包/尚未轮到的短包）：
            #    不推进、不释放、不动当前包。
            reason = "already_acked" if package.acked else "not_current_outstanding"
            return {
                "status": "acknowledged",
                "round_id": round_id,
                "package_no": package_no,
                "duplicate": True,
                "advanced": False,
                "result": "duplicate",
                "released_sample_count": 0,
                "inflight_sample_count": round_obj.inflight_sample_count(),
                "outstanding_package_no": current.no if current is not None else None,
                "kind": package.kind,
                "superseded": False,
                "replaced_by_package_nos": [],
                "short_pack_len": package.pack_len if package.kind == "short" else None,
                "next_short_package_no": None,
                "reason": reason,
                "message": (
                    "该包不是当前已领取的未确认包：确认不推进、不释放名额；"
                    "短包需按顺序领取，只有当前 outstanding 短包可首次确认。"
                    if package.kind == "short" and not package.acked
                    else "重复确认：包已确认或为历史包，幂等 no-op。"
                ),
            }

    async def get_package(self, round_id: str, package_no: int) -> dict[str, Any]:
        round_obj = self.get_round(round_id)
        async with round_obj.lock:
            package = round_obj.packages.get(package_no)
            if package is None:
                raise PackageNotFound(
                    f"包号 {package_no} 在轮次 {round_id!r} 中不存在",
                    {"round_id": round_id, "package_no": package_no},
                )
            # 直接按号查未首次领取的短包时，也把张量准备补齐（耗时计入本请求）。
            self._build_payload(package)
            return package.to_response(replayed=False)

    # ------------------------------------------------------------------
    # 训练端：显存不足 -> 凭未确认普通包号拆短包
    # ------------------------------------------------------------------

    def _split_receipt(
        self,
        round_obj: Round,
        plan: SplitPlan,
        *,
        replayed: bool,
        message: str | None = None,
    ) -> dict[str, Any]:
        items: list[dict[str, Any]] = []
        all_sample_ids: list[str] = []
        for sp in plan.short_packages:
            # 短包内分段起点可由组内样本长度顺序确定（与 build_package 拼接一致）。
            spans = []
            cursor = 0
            for sample in sp.samples:
                spans.append(
                    {
                        "sample_id": sample.sample_id,
                        "seq": sample.seq,
                        "start": cursor,
                        "length": sample.length,
                        "end": cursor + sample.length,
                    }
                )
                cursor += sample.length
            real_tokens = sum(s.length for s in sp.samples)
            items.append(
                {
                    "package_no": sp.no,
                    "package_id": f"{round_obj.id}-p{sp.no:04d}",
                    "split_index": sp.split_index,
                    "split_group_size": sp.split_group_size,
                    "pack_len": sp.pack_len,
                    "pad_token_id": sp.pad_token_id,
                    "sample_count": len(sp.samples),
                    "real_token_count": real_tokens,
                    "padding_count": sp.pack_len - real_tokens,
                    "sample_ids": [s.sample_id for s in sp.samples],
                    "samples": spans,
                }
            )
            all_sample_ids.extend(s.sample_id for s in sp.samples)

        return {
            "status": "split",
            "round_id": round_obj.id,
            "original_package_no": plan.original_package_no,
            "original_package_id": f"{round_obj.id}-p{plan.original_package_no:04d}",
            "original_pack_len": round_obj.packages[plan.original_package_no].pack_len,
            "short_pack_len": plan.short_pack_len,
            "split_count": len(plan.short_packages),
            "replayed": replayed,
            "replay_count": plan.replay_count,
            # 重试返回原计划时沿用首次实际执行的拆包耗时。
            "split_ms": round(plan.split_ms, 3),
            "created_at": plan.created_at_iso,
            "packages": items,
            "sample_ids": all_sample_ids,
            "inflight_sample_count": round_obj.inflight_sample_count(),
            "outstanding_package_no": (
                round_obj.outstanding.no if round_obj.outstanding is not None else None
            ),
            "message": message,
        }

    async def split_package(
        self,
        round_id: str,
        package_no: int,
        short_pack_len: int,
    ) -> dict[str, Any]:
        round_obj = self.get_round(round_id)

        # 与 claim 同一把编排锁：拆包切换 outstanding 时不会有并发领包封包。
        async with round_obj.claim_lock:
            async with round_obj.lock:
                t_start = time.perf_counter()
                pkg = round_obj.packages.get(package_no)
                if pkg is None:
                    raise PackageNotFound(
                        f"包号 {package_no} 在轮次 {round_id!r} 中不存在",
                        {"round_id": round_id, "package_no": package_no},
                    )

                # 拆包已生效：同参数重试返回原计划（幂等）；不同长度冲突。
                existing = round_obj.splits.get(package_no)
                if existing is not None:
                    if existing.short_pack_len != short_pack_len:
                        raise SplitPlanConflict(
                            f"原包 {package_no} 已按短包长 {existing.short_pack_len} 拆过"
                            f"（短包号 {existing.short_nos}），不能再按 {short_pack_len} "
                            "建立不同拆包计划；如需其他包长请在短包全部确认后对新普通包拆包。",
                            {
                                "round_id": round_id,
                                "original_package_no": package_no,
                                "existing_short_pack_len": existing.short_pack_len,
                                "requested_short_pack_len": short_pack_len,
                                "short_package_nos": existing.short_nos,
                            },
                        )
                    existing.replay_count += 1
                    return self._split_receipt(
                        round_obj,
                        existing,
                        replayed=True,
                        message=(
                            "拆包已生效，本次为同参数重试：返回原拆包计划，未新建短包、"
                            "未改变领取顺序与名额计数。"
                        ),
                    )

                # ---- 首次拆包的前置校验（任一不满足都不得变更状态）----
                if pkg.kind != "normal":
                    raise PackageNotSplittable(
                        f"包号 {package_no} 本身是拆包短包（split_of="
                        f"{pkg.split_of_package_no}, index={pkg.split_index}），"
                        "短包不能再次拆包；请对当前未确认的普通包发起拆包。",
                        {
                            "round_id": round_id,
                            "package_no": package_no,
                            "kind": pkg.kind,
                            "split_of_package_no": pkg.split_of_package_no,
                        },
                    )

                if pkg.acked or round_obj.outstanding is not pkg:
                    raise SplitRejected(
                        f"原普通包 {package_no} 已确认（或已不在未确认槽位），"
                        "拒绝首次拆包；拆包只能凭当前未确认的普通包号发起。"
                        "若该包刚被拆包替换，请直接重试同一拆包请求以取回原计划。",
                        {
                            "round_id": round_id,
                            "package_no": package_no,
                            "package_acked": pkg.acked,
                            "outstanding_package_no": (
                                round_obj.outstanding.no if round_obj.outstanding else None
                            ),
                            "code_hint": "package_already_acked",
                        },
                    )

                if short_pack_len >= pkg.pack_len:
                    raise SplitLenNotSmaller(
                        f"短包长 {short_pack_len} 必须小于原包长 {pkg.pack_len}（显存不足时"
                        "应请求更小的包长）；若担心单条样本超长，服务端会在分组前报出编号。",
                        {
                            "round_id": round_id,
                            "original_package_no": package_no,
                            "original_pack_len": pkg.pack_len,
                            "short_pack_len": short_pack_len,
                        },
                    )

                # ---- 纯规划：按原顺序连续分组；单条超长在此报出且零状态变更 ----
                try:
                    groups = partition_ordered_groups(pkg.samples, short_pack_len)
                except SampleExceedsShortLen as exc:
                    offending = [
                        {
                            "sample_id": s.sample_id,
                            "seq": s.seq,
                            "sample_length": s.length,
                        }
                        for s in exc.offending
                    ]
                    first = exc.offending[0]
                    raise SplitSampleTooLong(
                        f"原包 {package_no} 中样本 {first.sample_id!r} 长度 "
                        f"{first.length} 超过请求的短包长 {short_pack_len}，"
                        "无法整条放入短包；请改用不小于该样本长度的新包长，"
                        "或在训练端跳过/处理该样本。原包未受影响，仍可 GET /claim 重领。",
                        {
                            "round_id": round_id,
                            "original_package_no": package_no,
                            "short_pack_len": short_pack_len,
                            "sample_id": first.sample_id,
                            "sample_length": first.length,
                            "offending_samples": offending,
                        },
                    ) from exc

                # ---- 分配全局递增短包号、建短包记录（张量惰性到首次领取）----
                now_iso = datetime.now(timezone.utc).isoformat()
                short_packages: list[Package] = []
                for index, group in enumerate(groups, start=1):
                    short_no = round_obj.next_package_no
                    round_obj.next_package_no += 1
                    sp = Package(
                        no=short_no,
                        round_id=round_id,
                        samples=group,
                        payload=None,
                        pack_len=short_pack_len,
                        pad_token_id=pkg.pad_token_id,
                        created_monotonic=time.monotonic(),
                        sealed_at_iso=now_iso,
                        wait_ms=0.0,
                        kind="short",
                        split_of_package_no=package_no,
                        split_index=index,
                        split_group_size=len(groups),
                        delivered=False,
                    )
                    round_obj.packages[short_no] = sp
                    short_packages.append(sp)

                split_ms = (time.perf_counter() - t_start) * 1000.0
                plan = SplitPlan(
                    original_package_no=package_no,
                    short_pack_len=short_pack_len,
                    created_monotonic=time.monotonic(),
                    created_at_iso=now_iso,
                    split_ms=split_ms,
                    short_packages=short_packages,
                )
                round_obj.splits[package_no] = plan

                # 原包标记被替换；未确认槽位移交组内第 1 个短包（首次 claim 交付）。
                pkg.superseded = True
                round_obj.outstanding = short_packages[0]

                return self._split_receipt(
                    round_obj,
                    plan,
                    replayed=False,
                    message=(
                        f"已按原顺序把原包 {package_no} 的 {pkg.sample_count} 条完整样本"
                        f"分为 {len(short_packages)} 个短包（新包长 {short_pack_len}）；"
                        "请用 GET /claim 按回执短包号顺序领取，未确认时重领同一包。"
                    ),
                )
