"""Pure arithmetic cross-check of the private offset decomposition, without a build."""
from random import Random


def intervals(length):
    sizes = []
    for _ in range(3):
        width = (1 << (length.bit_length() - 1)) if length else 0
        sizes.append(width)
        length -= width
    return [*sizes, (1 << (length - 1).bit_length()) if length else 0]


def check_layout(shapes, log):
    # Symbolic monomials: bit i records x_i. The constant one has a separate tag.
    # The product of disjoint monomials is their union. This checks the identity
    # for every choice of coordinates (including zero) in both extension fields.
    slots = len(shapes)
    assert slots and slots & (slots - 1) == 0
    bound = 8 * slots
    span = ((bound.bit_length() - 1) + 6) // 4
    n = (log + 3) // 4
    assert n > span + 1
    sizes = sorted(
        (h * w for rows, cols in shapes for h in intervals(rows) for w in intervals(cols)),
        reverse=True,
    )
    end = sum(sizes)
    assert 0 < end <= 1 << log
    one = 1 << log
    tails = {}
    same = prev = one
    for i in reversed(range(4 * span, log)):
        x = 1 << i
        if end & x:
            same, prev = same | x, same
        else:
            prev |= x
        if i % 4 == 0:
            tails[i // 4] = (same, prev)
    offset = 0
    tight = borrows = 0
    for area in sizes:
        pos = offset if area else 0
        if area:
            assert (pos % area) == 0 and 0 < end - pos <= bound * area
            tight += int(end - pos == bound * area)
        active = area > 0
        suffix = one
        acc = []
        for idx in range(n):
            raw = one | (pos & (15 << (idx * 4)))
            if idx < span:
                acc.append(raw)
                continue
            keep = area >= 1 << (4 * (idx - span + 1))
            if keep:
                # At most one non-unit retained window per residue class.
                assert acc[idx % span] == one or raw == one
                acc[idx % span] ^= raw ^ one
            if active ^ keep:
                borrow = ((end ^ pos) >> (4 * idx)) & 1
                suffix = tails[idx][borrow]
                borrows += borrow
            active = keep
        for piece in acc:
            assert suffix & piece == one
            suffix |= piece
        assert suffix == (one | pos), (shapes, log, pos, area)
        offset += area
    return len(sizes), tight, borrows


def test_private_offset_folding():
    rng = Random(0xC011EC7)
    counts = [0, 0, 0]

    def check(shapes, log):
        counts[:] = [x + y for x, y in zip(counts, check_layout(shapes, log))]

    for slots, log in [(1, 17), (2, 17), (8, 17), (512, 34), (1024, 37)]:
        check([(31, 31)] * slots, log)
        check([(1 << ((log - slots.bit_length() + 1) // 2),
                1 << ((log - slots.bit_length() + 2) // 2))] * slots, log)
        maximum = 1 << ((log - slots.bit_length() + 1) // 2)
        for _ in range(8):
            active = rng.randrange(1, slots + 1)
            shapes = [(rng.randint(1, maximum), rng.randint(1, maximum)) for _ in range(active)]
            check(shapes + [(0, 0)] * (slots - active), log)
    # Borrow from K at both available full-window boundaries for two slots.
    check([(15, 17), (1, 1)], 17)
    check([(15, 273), (1, 1)], 17)
    assert min(counts) > 0
    print("Checked %d tiles (%d tight, %d predecessor selections)" % tuple(counts))


if __name__ == "__main__":
    test_private_offset_folding()
