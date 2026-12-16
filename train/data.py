"""Packed-token data pipeline for the silly trainer (pure NumPy).

The packer (``s3_pack.py``) writes one flat token stream with an ``eos`` after
every document plus ``offsets.npy`` (document starts).  :class:`PackedTokenStream`
chunks that stream into fixed ``seq_len`` rows and derives, from the offsets
alone, the segment ids used by the attention mask and the loss weights that stop
the model from being trained to predict across a document boundary
(AGENT.md R4 / §5.2).

:class:`BatchPlan` turns a stream into a deterministic global-batch order.  The
global batch is arranged as ``[accum, n_devices, micro_batch]`` so rank ``r``'s
microbatch ``a`` is always the same rows no matter how many processes consume the
step (AGENT.md §6.1 batching determinism).

Nothing here imports JAX; the trainer converts these arrays at the boundary.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

__all__ = ["PackedTokenStream", "BatchPlan", "synthetic_stream"]

Row = dict[str, np.ndarray]
_ROW_KEYS = ("ids", "labels", "seg", "weight")


class PackedTokenStream:
    """A flat token stream + document start offsets, chunked into fixed rows.

    ``tokens`` is a 1-D integer array (``np.memmap`` or ``np.ndarray``): documents
    concatenated, each ending with its eos token.  ``offsets`` holds the int64
    start position of every document (``offsets[0] == 0``, strictly increasing,
    ``offsets[-1] < len(tokens)``); the last document ends at ``len(tokens)``.
    ``seq_len`` is the row length ``S``.  ``loss_mask`` is an optional 1-D uint8
    array aligned with ``tokens`` (1 = the token may be a training target, e.g.
    assistant spans in SFT); ``None`` means all ones (pretraining).

    Row ``r`` covers token indices ``[r*S, (r+1)*S)`` and predicts
    ``tokens[r*S+1 : (r+1)*S+1]``, so the last row needs ``len(tokens) >= n_rows*S+1``.
    """

    def __init__(
        self,
        tokens: np.ndarray,
        offsets: np.ndarray,
        seq_len: int,
        loss_mask: np.ndarray | None = None,
    ) -> None:
        if np.ndim(tokens) != 1:
            raise ValueError("tokens must be 1-D")
        if len(tokens) < 1:
            raise ValueError("tokens must be non-empty")
        if seq_len < 1:
            raise ValueError(f"seq_len must be >= 1, got {seq_len}")

        off = np.asarray(offsets, dtype=np.int64)
        if off.ndim != 1 or off.size == 0:
            raise ValueError("offsets must be a non-empty 1-D array")
        if off[0] != 0:
            raise ValueError(f"offsets[0] must be 0, got {off[0]}")
        if np.any(np.diff(off) <= 0):
            raise ValueError("offsets must be strictly increasing")
        if off[-1] >= len(tokens):
            raise ValueError(
                f"offsets[-1] ({off[-1]}) must be < len(tokens) ({len(tokens)})"
            )

        if loss_mask is not None:
            lm = np.asarray(loss_mask)
            if lm.ndim != 1 or lm.shape[0] != len(tokens):
                raise ValueError("loss_mask must be 1-D and aligned with tokens")
            self.loss_mask = lm
        else:
            self.loss_mask = None

        self.tokens = tokens
        self.offsets = off
        self.seq_len = int(seq_len)

    @property
    def n_rows(self) -> int:
        """Number of complete rows; a tail shorter than ``S+1`` is dropped."""
        return (len(self.tokens) - 1) // self.seq_len

    def row(self, index: int) -> Row:
        """Return one row as ``ids/labels/seg/weight`` arrays of length ``S``.

        ``seg[t]`` is the document index of position ``r*S+t``;
        ``weight[t]`` is ``loss_mask[r*S+t+1]`` times 1 only when the target
        ``r*S+t+1`` is in the same document as ``r*S+t`` (so it is exactly 0 at
        every cross-document prediction, including the target after an eos).
        """
        if index < 0 or index >= self.n_rows:
            raise IndexError(f"row {index} out of range [0, {self.n_rows})")

        start = index * self.seq_len
        stop = start + self.seq_len
        # np.array copies, so callers never get a view into the (memmapped) stream
        ids = np.array(self.tokens[start:stop], dtype=np.int32)
        labels = np.array(self.tokens[start + 1:stop + 1], dtype=np.int32)

        # Doc index of every position start..stop (inclusive): the row's own
        # positions and their shifted targets.  side="right" keeps a document's
        # eos inside its own segment (it starts the next doc only after it).
        positions = np.arange(start, stop + 1, dtype=np.int64)
        seg_all = np.searchsorted(self.offsets, positions, side="right") - 1
        seg = seg_all[:-1].astype(np.int32)
        target_seg = seg_all[1:]

        if self.loss_mask is None:
            mask = np.ones(self.seq_len, dtype=np.float32)
        else:
            mask = self.loss_mask[start + 1:stop + 1].astype(np.float32)
        weight = (mask * (target_seg == seg)).astype(np.float32)

        return {"ids": ids, "labels": labels, "seg": seg, "weight": weight}

    def rows(self, indices: Iterable[int] | np.ndarray) -> Row:
        """Stack :meth:`row` over ``indices`` -> arrays of shape ``[len, S]``."""
        if isinstance(indices, np.ndarray):
            idx = indices.astype(np.int64, copy=False).reshape(-1)
        else:
            idx = np.asarray(list(indices), dtype=np.int64).reshape(-1)

        if idx.size == 0:
            return {
                "ids": np.empty((0, self.seq_len), dtype=np.int32),
                "labels": np.empty((0, self.seq_len), dtype=np.int32),
                "seg": np.empty((0, self.seq_len), dtype=np.int32),
                "weight": np.empty((0, self.seq_len), dtype=np.float32),
            }

        parts = [self.row(int(i)) for i in idx]
        return {key: np.stack([part[key] for part in parts], axis=0) for key in _ROW_KEYS}


class BatchPlan:
    """Deterministic global-batch order over a :class:`PackedTokenStream`.

    ``global_batch_rows`` (G) rows per optimizer step, laid out as
    ``[accum, n_devices, micro_batch]``: rank ``r``'s microbatch ``a`` is
    ``rows.reshape(accum, n_devices, mb)[a, r]``.  The G rows of a step do not
    depend on ``n_devices`` -- the layout only changes how they are split -- so
    1-process and 2-process runs see identical data (AGENT.md §6.1).

    Epochs walk the stream in order: global position ``i`` is
    ``epoch_order(i // n_rows)[i % n_rows]``, with ``epoch_order(e)`` the
    permutation seeded by ``seed + e``.
    """

    def __init__(
        self,
        dataset: PackedTokenStream,
        global_batch_rows: int,
        micro_batch: int,
        n_devices: int,
        seed: int = 42,
    ) -> None:
        if micro_batch < 1 or n_devices < 1:
            raise ValueError("micro_batch and n_devices must be >= 1")
        if global_batch_rows < 1:
            raise ValueError("global_batch_rows must be >= 1")
        per_micro = micro_batch * n_devices
        if global_batch_rows % per_micro != 0:
            raise ValueError(
                f"global_batch_rows {global_batch_rows} not divisible by "
                f"micro_batch*n_devices {per_micro}"
            )
        self.dataset = dataset
        self.global_batch_rows = int(global_batch_rows)
        self.micro_batch = int(micro_batch)
        self.n_devices = int(n_devices)
        self.seed = int(seed)
        self._epoch_orders: dict[int, np.ndarray] = {}

    @property
    def accum_steps(self) -> int:
        """Gradient-accumulation micro-steps per optimizer step."""
        return self.global_batch_rows // (self.micro_batch * self.n_devices)

    def epoch_order(self, epoch: int) -> np.ndarray:
        """Cached permutation of all rows for ``epoch`` (seeded ``seed + epoch``)."""
        if epoch < 0:
            raise ValueError("epoch must be >= 0")
        order = self._epoch_orders.get(epoch)
        if order is None:
            rng = np.random.default_rng(self.seed + epoch)
            order = rng.permutation(self.dataset.n_rows).astype(np.int64, copy=False)
            self._epoch_orders[epoch] = order
        return order

    def step_rows(self, step: int) -> np.ndarray:
        """The ``G`` row indices of ``step`` as int64, wrapping across epochs."""
        if step < 0:
            raise ValueError("step must be >= 0")
        n = self.dataset.n_rows
        if n == 0:
            raise ValueError("dataset has no rows")

        start = step * self.global_batch_rows
        positions = np.arange(start, start + self.global_batch_rows, dtype=np.int64)
        epochs, within = np.divmod(positions, n)
        rows = np.empty(self.global_batch_rows, dtype=np.int64)
        for epoch in np.unique(epochs):
            selected = epochs == epoch
            rows[selected] = self.epoch_order(int(epoch))[within[selected]]
        return rows

    def micro_batches(self, step: int, rank: int) -> Row:
        """One rank's rows for ``step``, stacked ``[accum, mb, S]`` per field."""
        if rank < 0 or rank >= self.n_devices:
            raise IndexError(f"rank {rank} out of range [0, {self.n_devices})")
        rows = self.step_rows(step).reshape(
            self.accum_steps, self.n_devices, self.micro_batch
        )
        rank_rows = rows[:, rank, :].reshape(-1)
        flat = self.dataset.rows(rank_rows)
        shape = (self.accum_steps, self.micro_batch, self.dataset.seq_len)
        return {key: value.reshape(shape) for key, value in flat.items()}


def synthetic_stream(
    n_docs: int = 64,
    seq_len: int = 4096,
    vocab_size: int = 49280,
    seed: int = 0,
) -> PackedTokenStream:
    """Random eos-terminated packed stream, for the smoke trainer and tests.

    Document lengths are uniform in ``[1, seq_len]``; content ids are drawn from
    ``[1, vocab_size)`` and every document ends with eos (0).  Offsets are the
    cumulative document starts.
    """
    if n_docs < 1:
        raise ValueError("n_docs must be >= 1")
    if seq_len < 1:
        raise ValueError("seq_len must be >= 1")
    if vocab_size < 2:
        raise ValueError("vocab_size must be >= 2 (content ids + eos)")

    rng = np.random.default_rng(seed)
    lengths = rng.integers(1, seq_len + 1, size=n_docs, dtype=np.int64)
    tokens = np.empty(int(lengths.sum()), dtype=np.int32)
    offsets = np.empty(n_docs, dtype=np.int64)

    cursor = 0
    for i, length in enumerate(lengths):
        offsets[i] = cursor
        end = cursor + int(length)
        tokens[cursor:end - 1] = rng.integers(
            1, vocab_size, size=int(length) - 1, dtype=np.int32
        )
        tokens[end - 1] = 0  # eos
        cursor = end

    return PackedTokenStream(tokens, offsets, seq_len)
