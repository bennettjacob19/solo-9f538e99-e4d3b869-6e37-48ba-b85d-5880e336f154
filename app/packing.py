"""打包核心逻辑：选样组合、补齐、位置、因果掩码与标签。

本模块不依赖 FastAPI / asyncio，可独立单测。

语义约定
--------
* 每个包固定补齐到 ``pack_len``（填包长，<= 256）。
* 样本整条入包，任何样本长度都不得超过 ``pack_len``（提交时拦截）。
* 每包必须包含待领队列中最早的样本（FIFO 队首），其余样本用
  0/1 子集和 DP 在剩余容量内选“总长度最大”的组合，等价于填充位最少。
* 输出按样本在原队列中的顺序拼接。
* ``causal_mask[i][j] == 1`` 当且仅当位置 ``j`` 与位置 ``i`` 属于同一样本，
  且 ``j <= i``（同一样本内“当前位置及前文”的因果可见性）。
  填充行/填充列全为 0，即填充位对查询和键都完全屏蔽。
* ``labels[i]`` 是同一样本内位置 ``i`` 的下一 token；样本末 token 与
  填充位使用 ``-100``（不计损失）。``loss_mask`` 与之一致。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

IGNORE_INDEX = -100


class SampleExceedsShortLen(ValueError):
    """拆包时存在单条样本长度超过新短包长（无法整条放入任何短包）。"""

    def __init__(self, short_pack_len: int, offending: Sequence["Sample"]):
        self.short_pack_len = short_pack_len
        self.offending = list(offending)
        ids = ", ".join(s.sample_id for s in self.offending)
        super().__init__(
            f"样本 {ids} 的长度超过短包长 {short_pack_len}（样本须整条入包，不能再拆样本）"
        )


@dataclass(frozen=True)
class Sample:
    """一条生产端提交的样本。"""

    sample_id: str
    seq: int
    token_ids: tuple[int, ...]

    @property
    def length(self) -> int:
        return len(self.token_ids)


def select_combo(queue: Sequence[Sample], pack_len: int) -> list[Sample]:
    """从待领队列中选出本包样本组合。

    强制包含最早未领样本 ``queue[0]``；在剩余容量
    ``pack_len - len(head)`` 内对其余样本做精确 0/1 子集和 DP，
    取可达的最大总长度（= 填充位最少）。

    返回的样本保持它们在原队列中的先后顺序。
    """
    if not queue:
        return []

    head = queue[0]
    head_len = head.length
    if head_len > pack_len:  # 正常情况下提交阶段已拦截
        raise ValueError(f"样本 {head.sample_id!r} 长度 {head_len} 超过包长 {pack_len}")

    capacity = pack_len - head_len
    candidates = queue[1:]

    # dp[c] = 能精确凑出长度 c 的候选样本下标元组；None 表示不可达。
    # 权重 == 长度，所以达到同一 c 的任意组合填充数相同，保留先发现的即可。
    dp: list[tuple[int, ...] | None] = [None] * (capacity + 1)
    dp[0] = ()

    for i, sample in enumerate(candidates):
        w = sample.length
        if w > capacity:
            continue
        # 倒序枚举容量，保证每个候选最多使用一次。
        for c in range(capacity, w - 1, -1):
            previous = dp[c - w]
            if previous is not None and dp[c] is None:
                dp[c] = previous + (i,)

    best_capacity = 0
    for c in range(capacity, -1, -1):
        if dp[c] is not None:
            best_capacity = c
            break

    chosen_indices = dp[best_capacity] or ()
    chosen: list[Sample] = [head]
    for i in chosen_indices:  # 下标元组按候选处理顺序递增
        chosen.append(candidates[i])
    return chosen


def partition_ordered_groups(
    samples: Sequence[Sample], short_pack_len: int
) -> list[list[Sample]]:
    """拆包：按原顺序把完整样本切成连续的短包分组。

    规则（对应“按原顺序把完整样本分到短包里，各包补齐到新包长”）：

    * 不拆分任何单条样本；任一样本 ``length > short_pack_len`` 都抛
      :class:`SampleExceedsShortLen`，并携带全部超长样本（调用方据此报出编号，
      且不得产生任何状态变更）。
    * 分组保持样本在原包中的先后顺序，且每组是一段**连续**子序列
      （短包 1 取最前面的若干条，短包 2 接其后，依此类推）。
    * 贪心“当前组还放得下就继续放，下一条放不下就封本组、另起一组”，
      即每次取最长可行前缀。该策略得到的分组数最少：任意可行切分的第一刀
      不会超过贪心的切点，而更短的后缀所需分组数不会更多（交换论证）。
    * 每组总长度必然 ``<= short_pack_len``；补齐由 :func:`build_package`
      统一完成（短包长度恒为 ``short_pack_len``）。
    """
    if short_pack_len < 1:
        raise ValueError(f"短包长必须 >= 1，收到 {short_pack_len}")

    offending = [s for s in samples if s.length > short_pack_len]
    if offending:
        raise SampleExceedsShortLen(short_pack_len, offending)

    groups: list[list[Sample]] = []
    current: list[Sample] = []
    used = 0
    for sample in samples:
        if current and used + sample.length > short_pack_len:
            groups.append(current)
            current = []
            used = 0
        current.append(sample)
        used += sample.length
    if current:
        groups.append(current)
    return groups


@dataclass(frozen=True)
class SampleSpan:
    sample_id: str
    seq: int
    start: int
    length: int

    def to_dict(self) -> dict:
        return {
            "sample_id": self.sample_id,
            "seq": self.seq,
            "start": self.start,
            "length": self.length,
            "end": self.start + self.length,
        }


@dataclass(frozen=True)
class BuiltPackage:
    token_ids: list[int]
    position_ids: list[int]
    causal_mask: list[list[int]]
    labels: list[int]
    loss_mask: list[int]
    padding_count: int
    real_token_count: int
    spans: list[SampleSpan]

    def to_dict(self) -> dict:
        return {
            "token_ids": self.token_ids,
            "position_ids": self.position_ids,
            "causal_mask": self.causal_mask,
            "labels": self.labels,
            "loss_mask": self.loss_mask,
            "padding_count": self.padding_count,
            "real_token_count": self.real_token_count,
            "samples": [span.to_dict() for span in self.spans],
        }


def build_package(
    samples: Sequence[Sample],
    pack_len: int,
    pad_token_id: int,
) -> BuiltPackage:
    """把选中的样本整条拼接、右侧补齐到 ``pack_len``，并构造训练张量。"""
    if not samples:
        raise ValueError("不能构造空包")

    tokens: list[int] = []
    positions: list[int] = []
    spans: list[SampleSpan] = []

    for sample in samples:
        start = len(tokens)
        length = sample.length
        tokens.extend(sample.token_ids)
        positions.extend(range(length))  # 样本内从 0 重新编号
        spans.append(
            SampleSpan(
                sample_id=sample.sample_id,
                seq=sample.seq,
                start=start,
                length=length,
            )
        )

    real_token_count = len(tokens)
    padding_count = pack_len - real_token_count
    if padding_count < 0:
        raise ValueError("组合总长度超过包长")

    token_ids = tokens + [pad_token_id] * padding_count
    # 填充位的位置编号无意义（掩码全屏蔽），统一填 0。
    position_ids = positions + [0] * padding_count

    labels = [IGNORE_INDEX] * pack_len
    loss_mask = [0] * pack_len
    causal_mask = [[0] * pack_len for _ in range(pack_len)]

    for span in spans:
        start, length = span.start, span.length
        for p in range(length):
            i = start + p
            if p + 1 < length:
                # 同一样本内的下一 token；末 token 保持 -100。
                labels[i] = token_ids[i + 1]
                loss_mask[i] = 1
            # 因果块：只可见同段内 [start, start+p]。
            for j in range(start, start + p + 1):
                causal_mask[i][j] = 1

    return BuiltPackage(
        token_ids=token_ids,
        position_ids=position_ids,
        causal_mask=causal_mask,
        labels=labels,
        loss_mask=loss_mask,
        padding_count=padding_count,
        real_token_count=real_token_count,
        spans=spans,
    )
