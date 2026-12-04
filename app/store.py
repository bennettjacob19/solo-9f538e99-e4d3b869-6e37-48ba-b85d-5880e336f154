"""轮次内存状态与打包编排（asyncio 单进程）。

一致性要点
----------
* 每个轮次一把 ``lock`` 保护队列/包状态，一把 ``claim_lock`` 串行化领包编排，
  保证同一轮次任意时刻至多有一个“已交付未确认”的包（``outstanding``）。
* 领包时若已有 outstanding，直接返回原包（重领），不重新选样、不生成新包号。
* ack 只在确认号恰好等于当前 outstanding 包号时清除 outstanding 并释放样本名额；
  对已确认包的重复 ack 是幂等 no-op，不会触碰更新的 outstanding，也不推进包号。
* “未确认样本数”= 待打包队列样本数 + outstanding 包内样本数；
  ack 后该包样本才移出计数，形成生产端背压配额。
"""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from .packing import Sample, build_package, select_combo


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


class ClaimEnded(Exception):
    """领包时轮次已结束且无待领包（HTTP 410）。"""

    def __init__(self, round_id: str, package_count: int, acked_count: int):
        self.round_id = round_id
        self.package_count = package_count
        self.acked_count = acked_count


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
    payload: dict[str, Any]
    pack_len: int
    pad_token_id: int
    created_monotonic: float
    sealed_at_iso: str
    wait_ms: float
    acked: bool = False
    acked_at_iso: str | None = None
    reclaim_count: int = 0

    @property
    def sample_count(self) -> int:
        return len(self.samples)

    def to_response(self, replayed: bool) -> dict[str, Any]:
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
        }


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
    outstanding: Package | None = None
    finished: bool = False
    next_package_no: int = 1
    seq_counter: int = 0

    def __post_init__(self) -> None:
        # Condition 复用同一把锁，notify 必须在持有 lock 时调用。
        self.cond = asyncio.Condition(self.lock)

    def inflight_sample_count(self) -> int:
        return len(self.queue) + (len(self.outstanding.samples) if self.outstanding else 0)

    def info(self) -> dict[str, Any]:
        queued_tokens = sum(s.length for s in self.queue)
        acked = sum(1 for p in self.packages.values() if p.acked)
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

    async def claim(self, round_id: str) -> dict[str, Any]:
        round_obj = self.get_round(round_id)

        # claim_lock 串行化同一轮的领包编排，避免两个并发 claim 各封一个包。
        async with round_obj.claim_lock:
            # 已有未确认包：重领原包。
            async with round_obj.lock:
                if round_obj.outstanding is not None:
                    pkg = round_obj.outstanding
                    pkg.reclaim_count += 1
                    return pkg.to_response(replayed=True)

            loop = asyncio.get_running_loop()
            start_monotonic = loop.time()
            deadline = start_monotonic + round_obj.config.claim_wait_seconds

            # cond 复用 round_obj.lock；wait 期间释放锁，样本提交可进入。
            async with round_obj.cond:
                while True:
                    # 防御性复查（claim_lock 已保证编排串行）。
                    if round_obj.outstanding is not None:
                        pkg = round_obj.outstanding
                        pkg.reclaim_count += 1
                        return pkg.to_response(replayed=True)

                    if not round_obj.queue:
                        if round_obj.finished:
                            raise ClaimEnded(
                                round_id,
                                len(round_obj.packages),
                                sum(1 for p in round_obj.packages.values() if p.acked),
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

                    built = build_package(
                        combo,
                        pack_len=round_obj.config.pack_len,
                        pad_token_id=round_obj.config.pad_token_id,
                    )
                    payload = built.to_dict()

                    wait_ms = (loop.time() - start_monotonic) * 1000.0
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

            current = round_obj.outstanding
            if current is not None and current.no == package_no:
                # 首次确认当前未确认包：释放该包样本名额。
                package.acked = True
                package.acked_at_iso = datetime.now(timezone.utc).isoformat()
                round_obj.outstanding = None
                return {
                    "status": "acknowledged",
                    "round_id": round_id,
                    "package_no": package_no,
                    "duplicate": False,
                    "advanced": True,
                    "released_sample_count": package.sample_count,
                    "inflight_sample_count": round_obj.inflight_sample_count(),
                    "outstanding_package_no": None,
                }

            # 重复确认（包已确认，或确认的是历史包）：不推进、不释放、不动当前包。
            return {
                "status": "acknowledged",
                "round_id": round_id,
                "package_no": package_no,
                "duplicate": True,
                "advanced": False,
                "released_sample_count": 0,
                "inflight_sample_count": round_obj.inflight_sample_count(),
                "outstanding_package_no": current.no if current is not None else None,
            }

    async def get_package(self, round_id: str, package_no: int) -> dict[str, Any]:
        round_obj = self.get_round(round_id)
        package = round_obj.packages.get(package_no)
        if package is None:
            raise PackageNotFound(
                f"包号 {package_no} 在轮次 {round_id!r} 中不存在",
                {"round_id": round_id, "package_no": package_no},
            )
        return package.to_response(replayed=False)
