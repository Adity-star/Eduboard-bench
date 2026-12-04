"""Test shard round-robin logic is disjoint and complete."""

def apply_shard(items, shard_i, shard_n):
    return [x for idx, x in enumerate(items) if idx % shard_n == shard_i]


def test_shard_disjoint_and_complete():
    items = list(range(10))
    for n in [1, 2, 3, 4, 5, 10]:
        shards = [apply_shard(items, i, n) for i in range(n)]
        # All disjoint
        seen = []
        for s in shards:
            for x in s:
                assert x not in seen, f"n={n}: {x} appears in multiple shards"
                seen.append(x)
        # Complete coverage
        assert sorted(seen) == items, f"n={n}: not all items covered"


def test_shard_edge_cases():
    items = list(range(7))
    # 7 items into 3 shards: 3+2+2
    s0 = apply_shard(items, 0, 3)  # indices 0,3,6 → [0,3,6]
    s1 = apply_shard(items, 1, 3)  # indices 1,4   → [1,4]
    s2 = apply_shard(items, 2, 3)  # indices 2,5   → [2,5]
    assert s0 == [0, 3, 6]
    assert s1 == [1, 4]
    assert s2 == [2, 5]
    assert sorted(s0 + s1 + s2) == items


def test_shard_single():
    items = list(range(5))
    assert apply_shard(items, 0, 1) == items  # 0/1 returns everything


if __name__ == "__main__":
    test_shard_disjoint_and_complete()
    test_shard_edge_cases()
    test_shard_single()
    print("All shard tests passed.")
