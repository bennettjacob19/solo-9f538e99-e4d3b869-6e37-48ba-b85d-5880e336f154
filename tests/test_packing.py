"""打包选样与张量构造的单元测试。"""

from app.packing import IGNORE_INDEX, Sample, build_package, select_combo


def s(sample_id: str, tokens: list[int], seq: int = 0) -> Sample:
    return Sample(sample_id=sample_id, seq=seq, token_ids=tuple(tokens))


def test_select_forces_head_and_minimizes_padding():
    # L=12；队首长度 5 必须入选；候选 6/7，容量 7，最优为长度 7 → 零填充。
    queue = [s("head", [1] * 5, 1), s("c6", [2] * 6, 2), s("c7", [3] * 7, 3)]
    chosen = select_combo(queue, pack_len=12)
    assert [x.sample_id for x in chosen] == ["head", "c7"]


def test_select_beats_greedy_first_fit():
    # L=10，队首长度 2 强制；候选长度 6/4/3，剩余容量 8。
    # 贪心按序会选 6（总 8，填充 2）；最优是 4+3=7（总 9，填充 1）。
    queue = [
        s("head", [1] * 2, 1),
        s("a6", [2] * 6, 2),
        s("b4", [3] * 4, 3),
        s("c3", [4] * 3, 4),
    ]
    chosen = select_combo(queue, pack_len=10)
    ids = [x.sample_id for x in chosen]
    assert ids == ["head", "b4", "c3"]
    total = sum(x.length for x in chosen)
    assert total == 9
    assert 10 - total == 1


def test_select_head_fills_whole_pack():
    queue = [s("full", list(range(8)), 1), s("other", [1] * 1, 2)]
    chosen = select_combo(queue, pack_len=8)
    assert [x.sample_id for x in chosen] == ["full"]


def test_select_preserves_queue_order():
    queue = [
        s("h", [1] * 1, 1),
        s("a", [1] * 3, 2),
        s("b", [1] * 2, 3),
        s("c", [1] * 4, 4),
    ]
    # L=7，head=1，容量 6；最优 2+4=6（b,c），拼接顺序仍为 h,b,c?
    # 队列顺序中 a(3) b(2) c(4)：可达最大 6 = b+c；结果按原序 h,b,c。
    chosen = select_combo(queue, pack_len=7)
    assert [x.sample_id for x in chosen] == ["h", "b", "c"]


def test_build_single_sample_mask_positions_labels():
    pkg = build_package([s("a", [10, 11, 12], 1)], pack_len=8, pad_token_id=0)

    assert pkg.token_ids == [10, 11, 12, 0, 0, 0, 0, 0]
    assert pkg.position_ids == [0, 1, 2, 0, 0, 0, 0, 0]
    assert pkg.padding_count == 5
    assert pkg.real_token_count == 3

    # 下一 token 对齐；末 token 与填充位 -100
    assert pkg.labels == [11, 12, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX,
                          IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX]
    assert pkg.loss_mask == [1, 1, 0, 0, 0, 0, 0, 0]

    mask = pkg.causal_mask
    assert len(mask) == 8 and all(len(row) == 8 for row in mask)
    # 样本内因果块
    assert mask[0] == [1, 0, 0, 0, 0, 0, 0, 0]
    assert mask[1] == [1, 1, 0, 0, 0, 0, 0, 0]
    assert mask[2] == [1, 1, 1, 0, 0, 0, 0, 0]
    # 填充查询行全屏蔽
    for i in range(3, 8):
        assert mask[i] == [0] * 8
    # 填充键列全屏蔽（真实行也不能看填充）
    for i in range(3):
        assert all(mask[i][j] == 0 for j in range(3, 8))


def test_build_two_samples_are_block_causal_and_independent():
    pkg = build_package(
        [s("a", [1, 2], 1), s("b", [3], 2)],
        pack_len=5,
        pad_token_id=9,
    )
    assert pkg.token_ids == [1, 2, 3, 9, 9]
    assert pkg.position_ids == [0, 1, 0, 0, 0]
    assert pkg.padding_count == 2
    # a: 位置0 label=2 有损失；a 末位(索引1) -100；b 唯一位即末位 -100
    assert pkg.labels == [2, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX]
    assert pkg.loss_mask == [1, 0, 0, 0, 0]

    mask = pkg.causal_mask
    # a 段 [0,2)
    assert mask[0][0] == 1 and mask[0][1:] == [0, 0, 0, 0]
    assert mask[1] == [1, 1, 0, 0, 0]
    # b 段 [2,3)：只能看自己
    assert mask[2] == [0, 0, 1, 0, 0]
    # 填充行
    assert mask[3] == [0] * 5
    assert mask[4] == [0] * 5


def test_mask_is_symmetric_invariant_for_demo_check():
    # 对任意构造结果，掩码都是下三角块结构且对角线为 1（真实 token）。
    import random

    rng = random.Random(42)
    for _ in range(20):
        n_samples = rng.randint(1, 5)
        samples = [
            s(f"x{i}", [rng.randint(1, 500) for _ in range(rng.randint(1, 6))], i)
            for i in range(n_samples)
        ]
        total = sum(x.length for x in samples)
        pack_len = max(total, rng.randint(total, min(256, total + 20)))
        pkg = build_package(samples, pack_len=pack_len, pad_token_id=0)
        for i in range(pkg.real_token_count):
            assert pkg.causal_mask[i][i] == 1
            for j in range(i + 1, pack_len):
                assert pkg.causal_mask[i][j] == 0  # 不能看未来
        for i in range(pkg.real_token_count, pack_len):
            assert sum(pkg.causal_mask[i]) == 0  # 填充行全屏蔽
