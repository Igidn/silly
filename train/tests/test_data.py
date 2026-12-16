"""Unit tests for ``train/data.py`` (pytest + NumPy only; no JAX).

Covers the correctness gates from AGENT.md §5.2 / §6.1 and reports/design.md §6:
loss shift (interior and packed boundary), segment ids, cross-document loss
masking, ``loss_mask`` propagation, epoch determinism, the
``[accum, n_devices, micro_batch]`` layout being device-count independent, epoch
wrapping, and the dropped tail row.
"""

from __future__ import annotations

import numpy as np
import pytest

from train.data import BatchPlan, PackedTokenStream, synthetic_stream

S = 8


def _grid_stream(n_rows: int = 16) -> PackedTokenStream:
    """Exactly ``n_rows`` rows of a simple increasing stream (no RNG)."""
    tokens = np.arange(n_rows * S + 1, dtype=np.int32)
    offsets = np.array([0, n_rows * S // 2], dtype=np.int64)
    return PackedTokenStream(tokens, offsets, S)


def _tiny_stream(loss_mask: np.ndarray | None = None) -> PackedTokenStream:
    """18 tokens, S=8 -> 2 rows; docs [0,5) [5,9) [9,14) [14,18).

    Every document ends with eos 0, like a real packed stream.
    """
    tokens = np.array(
        [101, 102, 103, 104, 0,
         105, 106, 107, 0,
         108, 109, 110, 111, 0,
         112, 113, 114, 0],
        dtype=np.int32,
    )
    offsets = np.array([0, 5, 9, 14], dtype=np.int64)
    return PackedTokenStream(tokens, offsets, S, loss_mask=loss_mask)


# ---------------------------------------------------------------------------
# 1. loss shift
# ---------------------------------------------------------------------------
def test_loss_shift_interior_and_row_boundary() -> None:
    ds = _tiny_stream()
    rows = ds.rows([0, 1])

    # interior: labels[t] == ids[t+1] within every row
    for r in range(2):
        np.testing.assert_array_equal(rows["labels"][r][:-1], rows["ids"][r][1:])

    # row boundary: the target after row 0's last id is row 1's first id
    assert rows["labels"][0, -1] == rows["ids"][1, 0]

    # and the slices are the flat stream shifted by one
    np.testing.assert_array_equal(rows["ids"][0], ds.tokens[:S])
    np.testing.assert_array_equal(rows["labels"][0], ds.tokens[1:S + 1])
    np.testing.assert_array_equal(rows["ids"][1], ds.tokens[S:2 * S])
    np.testing.assert_array_equal(rows["labels"][1], ds.tokens[S + 1:2 * S + 1])


# ---------------------------------------------------------------------------
# 2. segment ids
# ---------------------------------------------------------------------------
def test_segment_ids_are_doc_indices_with_correct_boundary() -> None:
    ds = _tiny_stream()

    row0 = ds.row(0)
    np.testing.assert_array_equal(
        row0["seg"], np.array([0, 0, 0, 0, 0, 1, 1, 1], dtype=np.int32)
    )
    # seg is exactly searchsorted(offsets, position, side="right") - 1
    positions = np.arange(S, dtype=np.int64)
    np.testing.assert_array_equal(
        row0["seg"], np.searchsorted(ds.offsets, positions, side="right") - 1
    )

    # a row spanning 3 documents: [doc 1 | doc 2 | doc 3]
    row1 = ds.row(1)
    np.testing.assert_array_equal(
        row1["seg"], np.array([1, 2, 2, 2, 2, 2, 3, 3], dtype=np.int32)
    )
    # boundaries land exactly where the offsets say (position 9 and 14)
    assert row0["seg"][4] == 0 and row0["seg"][5] == 1
    assert row1["seg"][0] == 1 and row1["seg"][1] == 2
    assert row1["seg"][5] == 2 and row1["seg"][6] == 3
    assert row1["seg"].dtype == np.int32


# ---------------------------------------------------------------------------
# 3. cross-doc loss weight
# ---------------------------------------------------------------------------
def test_weight_is_zero_only_at_cross_doc_targets() -> None:
    ds = _tiny_stream()  # no loss_mask -> pretraining, all ones
    for r in range(ds.n_rows):
        row = ds.row(r)
        start = r * S
        positions = np.arange(start, start + S + 1, dtype=np.int64)
        seg = np.searchsorted(ds.offsets, positions, side="right") - 1
        boundary = seg[1:] != seg[:-1]
        assert row["weight"].dtype == np.float32
        np.testing.assert_array_equal(
            row["weight"], (~boundary).astype(np.float32)
        )

    # predicting a document's own eos is kept ...
    row0 = ds.row(0)
    assert row0["weight"][3] == 1.0   # position 3 -> token 4, doc 0's eos
    assert row0["weight"][7] == 1.0   # position 7 -> token 8, doc 1's eos
    # ... and the token right after the eos is not predicted from it
    assert row0["weight"][4] == 0.0   # position 4 (eos) -> token 5 (doc 1)


# ---------------------------------------------------------------------------
# 4. loss_mask propagation combined with the boundary rule
# ---------------------------------------------------------------------------
def test_loss_mask_is_propagated_and_combined_with_boundary() -> None:
    mask = np.ones(18, dtype=np.uint8)
    mask[10:13] = 0  # e.g. a system/user span that must not be a target
    ds = _tiny_stream(loss_mask=mask)

    # row 0 targets positions 1..8: untouched by the masked span
    np.testing.assert_array_equal(
        ds.row(0)["weight"], np.array([1, 1, 1, 1, 0, 1, 1, 1], dtype=np.float32)
    )
    # row 1 targets positions 9..16:
    #   9 boundary, 10-12 masked, 13 kept, 14 boundary, 15-16 kept
    np.testing.assert_array_equal(
        ds.row(1)["weight"], np.array([0, 0, 0, 0, 1, 0, 1, 1], dtype=np.float32)
    )


# ---------------------------------------------------------------------------
# 5. epoch determinism
# ---------------------------------------------------------------------------
def test_epoch_order_is_seeded_and_deterministic() -> None:
    ds = _grid_stream()
    a = BatchPlan(ds, global_batch_rows=4, micro_batch=1, n_devices=1, seed=42)
    b = BatchPlan(ds, global_batch_rows=4, micro_batch=1, n_devices=1, seed=42)
    c = BatchPlan(ds, global_batch_rows=4, micro_batch=1, n_devices=1, seed=43)

    for step in range(3):
        np.testing.assert_array_equal(a.step_rows(step), b.step_rows(step))

    # a different seed gives a different permutation (16! orderings)
    assert not np.array_equal(a.epoch_order(0), c.epoch_order(0))
    assert any(
        not np.array_equal(a.step_rows(step), c.step_rows(step))
        for step in range(5)
    )

    # epoch_order is cached per (instance, epoch)
    assert a.epoch_order(0) is a.epoch_order(0)


# ---------------------------------------------------------------------------
# 6. n_devices=1 vs 2: same global rows, disjoint ranks, right layout
# ---------------------------------------------------------------------------
def test_device_count_does_not_change_the_global_batch() -> None:
    ds = _grid_stream()  # 16 rows, so step 1 (rows 8..15) stays inside epoch 0
    step = 1
    one = BatchPlan(ds, global_batch_rows=8, micro_batch=2, n_devices=1, seed=7)
    two = BatchPlan(ds, global_batch_rows=8, micro_batch=2, n_devices=2, seed=7)

    rows = one.step_rows(step)
    np.testing.assert_array_equal(rows, two.step_rows(step))
    assert one.accum_steps == 4 and two.accum_steps == 2

    layout = rows.reshape(two.accum_steps, two.n_devices, two.micro_batch)
    per_rank = [layout[:, rank, :].reshape(-1) for rank in range(2)]
    # ranks are disjoint and together are exactly the step's rows
    assert np.intersect1d(per_rank[0], per_rank[1]).size == 0
    np.testing.assert_array_equal(
        np.sort(np.concatenate(per_rank)), np.sort(rows)
    )

    # micro_batches is that rank's layout slice stacked [accum, mb, S]
    for rank in range(2):
        batch = two.micro_batches(step, rank)
        assert batch["ids"].shape == (two.accum_steps, two.micro_batch, ds.seq_len)
        assert batch["seg"].shape == (two.accum_steps, two.micro_batch, ds.seq_len)
        assert batch["weight"].dtype == np.float32
        for a in range(two.accum_steps):
            for m in range(two.micro_batch):
                expected = ds.row(int(layout[a, rank, m]))
                for key in ("ids", "labels", "seg", "weight"):
                    np.testing.assert_array_equal(batch[key][a, m], expected[key])


# ---------------------------------------------------------------------------
# 7. epoch wrap
# ---------------------------------------------------------------------------
def test_step_rows_wraps_across_epochs() -> None:
    tokens = np.arange(21, dtype=np.int32)          # (21 - 1) // 4 == 5 rows
    ds = PackedTokenStream(tokens, np.array([0, 6, 13], dtype=np.int64), 4)
    assert ds.n_rows == 5

    plan = BatchPlan(ds, global_batch_rows=3, micro_batch=1, n_devices=1, seed=0)
    perm0 = plan.epoch_order(0)
    perm1 = plan.epoch_order(1)

    np.testing.assert_array_equal(plan.step_rows(0), perm0[:3])
    # positions 3, 4, 5 -> epoch 0 twice, then epoch 1 offset 0
    np.testing.assert_array_equal(
        plan.step_rows(1), np.array([perm0[3], perm0[4], perm1[0]])
    )

    # one epoch's worth of positions is a permutation of all rows
    first_epoch = np.concatenate([plan.step_rows(0), plan.step_rows(1)])[:5]
    np.testing.assert_array_equal(np.sort(first_epoch), np.arange(5))


# ---------------------------------------------------------------------------
# 8. tail row is dropped
# ---------------------------------------------------------------------------
def test_tail_shorter_than_a_row_is_dropped() -> None:
    tokens = np.arange(29, dtype=np.int32)
    ds = PackedTokenStream(tokens, np.array([0, 10], dtype=np.int64), S)

    assert ds.n_rows == (29 - 1) // S == 3
    # three rows need 3*S+1 == 25 tokens; the last 4 are an unusable tail
    assert len(tokens) - (ds.n_rows * S + 1) == 4
    assert ds.row(2)["ids"].shape == (S,)
    with pytest.raises(IndexError):
        ds.row(3)

    # exactly n_rows*S+1 tokens: the last row is complete, no tail
    exact = PackedTokenStream(np.arange(25, dtype=np.int32),
                              np.array([0, 12], dtype=np.int64), S)
    assert exact.n_rows == 3
    assert exact.row(2)["labels"][-1] == 24


# ---------------------------------------------------------------------------
# stream construction / validation / synthetic helper
# ---------------------------------------------------------------------------
def test_stream_validation() -> None:
    with pytest.raises(ValueError):   # offsets must start at 0
        PackedTokenStream(np.arange(10), np.array([1, 5]), 4)
    with pytest.raises(ValueError):   # last doc start must be < len(tokens)
        PackedTokenStream(np.arange(10), np.array([0, 10]), 4)
    with pytest.raises(ValueError):   # strictly increasing
        PackedTokenStream(np.arange(10), np.array([0, 5, 5]), 4)
    with pytest.raises(ValueError):   # loss_mask aligned with tokens
        PackedTokenStream(np.arange(10), np.array([0, 5]), 4,
                          loss_mask=np.ones(9, dtype=np.uint8))

    # empty index set keeps the [0, S] shape
    empty = _tiny_stream().rows([])
    assert empty["ids"].shape == (0, S)
    assert empty["weight"].dtype == np.float32


def test_synthetic_stream_is_well_formed_and_reproducible() -> None:
    ds = synthetic_stream(n_docs=8, seq_len=16, vocab_size=32, seed=0)
    assert ds.offsets[0] == 0
    assert np.all(np.diff(ds.offsets) > 0)
    assert ds.offsets[-1] < len(ds.tokens)
    assert ds.tokens.min() >= 0 and ds.tokens.max() < 32

    # every document (including the last) ends with eos 0
    ends = np.append(ds.offsets[1:], len(ds.tokens)) - 1
    np.testing.assert_array_equal(ds.tokens[ends], np.zeros_like(ends))

    again = synthetic_stream(n_docs=8, seq_len=16, vocab_size=32, seed=0)
    np.testing.assert_array_equal(ds.tokens, again.tokens)
    np.testing.assert_array_equal(ds.offsets, again.offsets)
