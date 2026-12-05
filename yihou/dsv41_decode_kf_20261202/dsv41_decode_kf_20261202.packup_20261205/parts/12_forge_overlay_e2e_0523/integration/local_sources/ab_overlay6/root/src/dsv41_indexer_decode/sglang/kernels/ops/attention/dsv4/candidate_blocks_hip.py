"""Candidate blocks of the DeepSeek V4.1 two-level indexer on ROCm: level-one block scores and
top blocks, the top-k within them, and the sorted paged top-k (the HIP side of candidate_blocks)."""

from __future__ import annotations

from typing import List, NamedTuple, Optional, Tuple

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from sglang.kernels.ops.attention.dsv4 import plan_topk_v2, topk_transform_paged_v2

# the k the block top-k kernel path is taken for; any other k takes torch.topk
_BLOCK_TOPK_K = 2048


def topk_transform_paged_hip(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_table: Optional[torch.Tensor],
    page_indices: torch.Tensor,
    page_size: int,
    raw_indices: Optional[torch.Tensor],
) -> None:
    """topk_transform_paged (rows unordered) on the top-k v2 kernel."""
    assert scores.stride(0) % 4 == 0, "top-k v2 needs 16-byte aligned score rows"
    topk_transform_paged_v2(
        scores,
        seq_lens,
        page_table,
        page_indices,
        page_size,
        plan_topk_v2(seq_lens),
        raw_indices,
    )


def topk_transform_paged_sorted(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_table: torch.Tensor,
    page_indices: torch.Tensor,
    page_size: int,
    raw_indices: Optional[torch.Tensor],
) -> None:
    """topk_transform_paged with every row sorted ascending by position in the AOT
    kernel's epilogue, -1 padding last."""
    torch.ops.sgl_kernel.deepseek_v4_topk_transform_512(
        scores, seq_lens, page_table, page_indices, page_size, raw_indices, True
    )


# Candidate blocks one Triton program reduces; times block_size positions of logits.
_LEVEL_ONE_BLOCKS_PER_PROGRAM = 256
# Kept blocks one gather program copies (a divisor of the 2048-block candidate cap).
_GATHER_BLOCKS_PER_PROGRAM = 128


@triton.jit
def _candidate_block_scores_kernel(
    logits_ptr,
    seq_lens_ptr,
    out_ptr,
    logits_stride,
    width,
    num_blocks,
    out_stride,
    BLOCK_SIZE: tl.constexpr,
    BLOCKS_PER_PROGRAM: tl.constexpr,
    FILL_TAIL: tl.constexpr,
    block_lens_ptr=None,
    compact_lens_ptr=None,
    compact_pt_ptr=None,
    topk_blocks=0,
    WRITE_LENS: tl.constexpr = False,
    WHOLE_BLOCKS: tl.constexpr = False,
    LENS_ONLY: tl.constexpr = False,
):
    """out[row, blk] = max(logits[row, blk * BLOCK_SIZE : (blk + 1) * BLOCK_SIZE])
    over the positions < seq_lens[row]; +inf for the block holding the newest
    position, -inf for blocks past the reach (written only with FILL_TAIL). A
    program whose blocks all lie past the reach reads no logits. With WRITE_LENS,
    program (row, 0) also writes the row's block_lens, compact_lens and zero
    compact page table (see _candidate_lengths_kernel). LENS_ONLY: out already holds
    the block maxima below the newest block (from the logits kernel): only the
    lengths and the newest block's +inf, one program a row, no logits read."""
    row = tl.program_id(0)
    block0 = tl.program_id(1) * BLOCKS_PER_PROGRAM
    length = tl.load(seq_lens_ptr + row)
    if WRITE_LENS:
        if tl.program_id(1) == 0:
            nb = (length + (BLOCK_SIZE - 1)) // BLOCK_SIZE
            tl.store(block_lens_ptr + row, nb)
            tl.store(compact_lens_ptr + row, tl.minimum(nb, topk_blocks) * BLOCK_SIZE)
            tl.store(compact_pt_ptr + row, 0)
    if LENS_ONLY:
        if length > 0:
            tl.store(out_ptr + row * out_stride + (length - 1) // BLOCK_SIZE, float("inf"))
        return
    blocks = block0 + tl.arange(0, BLOCKS_PER_PROGRAM)
    in_table = blocks < num_blocks
    if block0 * BLOCK_SIZE >= length:
        if FILL_TAIL:
            tl.store(out_ptr + row * out_stride + blocks, float("-inf"), mask=in_table)
        return
    cols = blocks[:, None] * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)[None, :]
    if WHOLE_BLOCKS:
        # width is a whole number of blocks: a mask uniform within each block keeps the
        # block one vector load; the newest block's unreachable tail is dropped after it
        nb_live = tl.minimum(num_blocks, (length + (BLOCK_SIZE - 1)) // BLOCK_SIZE)
        vals = tl.load(
            logits_ptr + row * logits_stride + cols,
            mask=(blocks < nb_live)[:, None],
            other=float("-inf"),
        )
        vals = tl.where(cols < length, vals, float("-inf"))
    else:
        vals = tl.load(
            logits_ptr + row * logits_stride + cols,
            mask=(cols < length) & (cols < width),
            other=float("-inf"),
        )
    scores = tl.max(vals, axis=1)
    last = (length - 1) // BLOCK_SIZE
    scores = tl.where(blocks == last, float("inf"), scores)
    tl.store(out_ptr + row * out_stride + blocks, scores, mask=in_table)


@triton.jit
def _gather_candidate_blocks_kernel(
    logits_ptr,
    seq_lens_ptr,
    ids_ptr,
    out_ptr,
    logits_stride,
    width,
    ids_stride,
    out_stride,
    BLOCK_SIZE: tl.constexpr,
    BLOCKS_PER_PROGRAM: tl.constexpr,
    WHOLE_BLOCKS: tl.constexpr = False,
):
    """out[row, j * BLOCK_SIZE + t] = logits[row, ids[row, j] * BLOCK_SIZE + t] for
    the reachable positions of the kept blocks, -inf elsewhere (an id of -1, or a
    position past the reach in the newest block)."""
    row = tl.program_id(0)
    j0 = tl.program_id(1) * BLOCKS_PER_PROGRAM
    length = tl.load(seq_lens_ptr + row)
    j = j0 + tl.arange(0, BLOCKS_PER_PROGRAM)
    ids = tl.load(ids_ptr + row * ids_stride + j)
    t = tl.arange(0, BLOCK_SIZE)[None, :]
    cols = ids[:, None] * BLOCK_SIZE + t
    if WHOLE_BLOCKS:
        # width is a whole number of blocks: a mask uniform within each block keeps it one
        # vector load, the unreachable tail dropped after it
        vals = tl.load(
            logits_ptr + row * logits_stride + cols,
            mask=((ids >= 0) & (ids < width // BLOCK_SIZE))[:, None],
            other=float("-inf"),
        )
        vals = tl.where(cols < length, vals, float("-inf"))
    else:
        vals = tl.load(
            logits_ptr + row * logits_stride + cols,
            mask=(ids[:, None] >= 0) & (cols < length) & (cols < width),
            other=float("-inf"),
        )
    tl.store(out_ptr + row * out_stride + j[:, None] * BLOCK_SIZE + t, vals)


def candidate_block_scores(
    logits: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    block_size: int,
    fill_tail: bool,
) -> torch.Tensor:
    """[rows, num_blocks] fp32 block maxima of logits over the reachable positions
    (see _candidate_block_scores_kernel). seq_lens int32 [rows], contiguous."""
    assert logits.dim() == 2 and logits.dtype == torch.float32 and logits.stride(1) == 1
    assert block_size & (block_size - 1) == 0, f"{block_size = } must be a power of 2"
    rows, width = logits.shape
    num_blocks = triton.cdiv(width, block_size)
    # rows padded to 16 bytes: the top-k v2 kernel only takes 16-byte aligned rows
    scores = torch.empty(
        (rows, triton.cdiv(num_blocks, 4) * 4),
        dtype=torch.float32,
        device=logits.device,
    )[:, :num_blocks]
    grid = (rows, triton.cdiv(num_blocks, _LEVEL_ONE_BLOCKS_PER_PROGRAM))
    _candidate_block_scores_kernel[grid](
        logits,
        seq_lens,
        scores,
        logits.stride(0),
        width,
        num_blocks,
        scores.stride(0),
        BLOCK_SIZE=block_size,
        BLOCKS_PER_PROGRAM=_LEVEL_ONE_BLOCKS_PER_PROGRAM,
        FILL_TAIL=fill_tail,
    )
    return scores


@triton.jit
def _candidate_lengths_kernel(
    seq_lens_ptr,
    block_lens_ptr,
    compact_lens_ptr,
    rows,
    topk_blocks,
    BLOCK_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """block_lens = ceil(len / BLOCK_SIZE): the blocks with a reachable position;
    compact_lens = min(block_lens, topk_blocks) * BLOCK_SIZE: the width of the
    compact candidate row (every block is kept while there are at most
    topk_blocks of them)."""
    r = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = r < rows
    length = tl.load(seq_lens_ptr + r, mask=mask, other=0)
    block_lens = (length + (BLOCK_SIZE - 1)) // BLOCK_SIZE
    tl.store(block_lens_ptr + r, block_lens, mask=mask)
    tl.store(
        compact_lens_ptr + r,
        tl.minimum(block_lens, topk_blocks) * BLOCK_SIZE,
        mask=mask,
    )


@triton.jit
def _identity_candidates_kernel(
    seq_lens_ptr,
    ids_ptr,
    compact_lens_ptr,
    compact_pt_ptr,
    ids_stride,
    topk_blocks,
    BLOCK_SIZE: tl.constexpr,
    K_POW2: tl.constexpr,
):
    """Every block kept (the table has at most topk_blocks of them): ids = 0 .. block_lens - 1,
    -1 padded; compact_lens = min(block_lens, topk_blocks) * BLOCK_SIZE; compact page table 0."""
    row = tl.program_id(0)
    length = tl.load(seq_lens_ptr + row)
    nb = (length + (BLOCK_SIZE - 1)) // BLOCK_SIZE
    j = tl.arange(0, K_POW2)
    tl.store(ids_ptr + row * ids_stride + j, tl.where(j < nb, j, -1), mask=j < topk_blocks)
    tl.store(compact_lens_ptr + row, tl.minimum(nb, topk_blocks) * BLOCK_SIZE)
    tl.store(compact_pt_ptr + row, 0)


@triton.jit
def _map_compact_selection_kernel(
    compact_pos_ptr,
    ids_ptr,
    seq_lens_ptr,
    page_table_ptr,
    page_indices_ptr,
    raw_indices_ptr,
    ids_stride,
    pt_stride,
    out_stride,
    n_pages,
    BLOCK_SIZE: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK: tl.constexpr,
    WRITE_RAW: tl.constexpr,
    SORT: tl.constexpr,
    PAD_KEY: tl.constexpr,
    RAW_ONLY: tl.constexpr = False,
):
    """Compact position c -> real position ids[c // BLOCK_SIZE] * BLOCK_SIZE + c % BLOCK_SIZE ->
    slot via the row's page table; reachable selections packed first, -1 after. With SORT the valid
    prefix is ascending by (position, slot)."""
    row = tl.program_id(0)
    j = tl.arange(0, BLOCK)
    in_k = j < TOPK
    if RAW_ONLY:
        # the top-k already wrote the slots and left the compact positions (all reachable)
        # in raw_indices: turn each into its real position in place
        c = tl.load(raw_indices_ptr + row * out_stride + j, mask=in_k, other=-1)
        live = c >= 0
        blk = tl.load(ids_ptr + row * ids_stride + c // BLOCK_SIZE, mask=live, other=0)
        tl.store(
            raw_indices_ptr + row * out_stride + j,
            tl.where(live, blk * BLOCK_SIZE + c % BLOCK_SIZE, -1),
            mask=in_k,
        )
        return
    length = tl.load(seq_lens_ptr + row)
    c = tl.load(compact_pos_ptr + row * TOPK + j, mask=in_k, other=-1)
    valid = c >= 0
    cc = tl.where(valid, c, 0)
    blk = tl.load(ids_ptr + row * ids_stride + cc // BLOCK_SIZE)
    real = blk * BLOCK_SIZE + cc % BLOCK_SIZE
    valid = valid & (blk >= 0) & (real < length)
    page = tl.load(
        page_table_ptr + row * pt_stride + tl.minimum(real // PAGE_SIZE, n_pages - 1),
        mask=valid,
        other=0,
    )
    slot = page * PAGE_SIZE + real % PAGE_SIZE
    if SORT:
        # BLOCK == TOPK (power of two): the sort key is the position with raw indices, else the slot
        if WRITE_RAW:
            hi = real
        else:
            hi = slot
        key = tl.where(valid, hi, PAD_KEY).to(tl.int64) << 32
        key = tl.sort(
            key | (tl.where(valid, slot, -1).to(tl.int64) & 0xFFFFFFFF), dim=0
        )
        pad = (key >> 32) == PAD_KEY
        tl.store(
            page_indices_ptr + row * out_stride + j,
            tl.where(pad, -1, (key & 0xFFFFFFFF).to(tl.int32)),
        )
        if WRITE_RAW:
            tl.store(
                raw_indices_ptr + row * out_stride + j,
                tl.where(pad, -1, (key >> 32).to(tl.int32)),
            )
    else:
        v = valid.to(tl.int32)
        count = tl.sum(v, axis=0)
        wpos = tl.cumsum(v, axis=0) - 1
        # The packed entries and the padding never share an address.
        tl.store(page_indices_ptr + row * out_stride + j, -1, mask=in_k & (j >= count))
        tl.store(page_indices_ptr + row * out_stride + wpos, slot, mask=valid)
        if WRITE_RAW:
            tl.store(
                raw_indices_ptr + row * out_stride + j, -1, mask=in_k & (j >= count)
            )
            tl.store(raw_indices_ptr + row * out_stride + wpos, real, mask=valid)


class CandidatePage8Table(NamedTuple):
    """The candidate blocks of each row as a page-8 pool's row-group sequence: one row per
    sequence, its blocks one 8-slot page each, the valid columns a prefix."""

    # int32 [rows, topk_blocks]: the kept ids, the newest (partial) block last, -1 padded
    ids: torch.Tensor
    # int32 [rows, topk_blocks]: the 8-slot pool page of each id, 0 padded
    block_tables: torch.Tensor
    # int32 [rows]: the reachable columns of the compact row
    compact_lens: torch.Tensor
    # int32 [rows + 1]: arange, one row a sequence
    query_start_loc: torch.Tensor


class CandidateBlocks(NamedTuple):
    """What the candidate-source layer publishes for the decode rows of a step."""

    # int32 [rows, topk_blocks]: kept block ids in no particular order, -1 padded after the last
    ids: torch.Tensor
    # int32 [rows]: kept blocks * block_size, the width of the compact row.
    compact_lens: torch.Tensor
    # int32 [rows, 1] zeros; with page_size = compact_page_size a position maps to itself
    compact_page_table: torch.Tensor
    compact_page_size: int
    block_size: int
    # on a page8 pool, built once and shared by the consumer layers
    page8: Optional[CandidatePage8Table] = None


def slice_candidate_blocks(candidates: CandidateBlocks, rows: slice) -> CandidateBlocks:
    """The rows rows of a per-request publication."""
    ids = candidates.ids[rows]
    page8 = candidates.page8
    if page8 is not None:
        page8 = CandidatePage8Table(
            page8.ids[rows],
            page8.block_tables[rows],
            page8.compact_lens[rows],
            page8.query_start_loc[: ids.shape[0] + 1],
        )
    return candidates._replace(
        ids=ids,
        compact_lens=candidates.compact_lens[rows],
        compact_page_table=candidates.compact_page_table[rows],
        page8=page8,
    )


def cat_candidate_blocks(pieces: List[CandidateBlocks]) -> CandidateBlocks:
    """Row chunks of one request's publication, in row order."""
    if len(pieces) == 1:
        return pieces[0]
    return pieces[0]._replace(
        ids=torch.cat([p.ids for p in pieces]),
        compact_lens=torch.cat([p.compact_lens for p in pieces]),
        compact_page_table=torch.cat([p.compact_page_table for p in pieces]),
        page8=None,
    )


def select_candidate_blocks_hip(
    logits: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    topk_blocks: int,
    block_size: int,
    block_scores: Optional[torch.Tensor] = None,
    identity: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    block_lens: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
) -> CandidateBlocks:
    """Level one over a [rows, capacity] logits rectangle, bounded by seq_lens: the topk_blocks
    best blocks of each row, the block with its newest position always among them; as a set per
    row the ids equal the reference's select_candidate_blocks. Graph-safe: no host sync.
    block_scores: [rows, cdiv(capacity, block_size)] fp32, 16-byte rows, holding the block
    maxima of every block below each row's newest one (the logits kernel's epilogue); its
    newest block is overwritten with +inf here and the logits are not read.
    identity: (ids, compact_lens, compact_page_table) already written for these seq_lens
    (the logits kernel's tail), used when every block is kept. block_lens: with
    block_scores, (block_lens, compact_lens, compact_page_table) already written for these
    seq_lens with the newest block's +inf in block_scores (the same launch): no fixup."""
    seq_lens = seq_lens.to(torch.int32).contiguous()
    written_lens = block_lens
    rows, width = logits.shape
    device = logits.device
    num_blocks = triton.cdiv(width, block_size)
    compact_width = topk_blocks * block_size
    compact_lens = torch.empty(rows, dtype=torch.int32, device=device)
    compact_page_table = torch.empty((rows, 1), dtype=torch.int32, device=device)
    if num_blocks <= topk_blocks and identity is not None:
        ids, ident_lens, ident_pt = identity
        assert ids.shape == (rows, topk_blocks) and ids.dtype == torch.int32
        assert ident_lens.shape == (rows,) and ident_pt.shape == (rows, 1)
        return CandidateBlocks(
            ids=ids,
            compact_lens=ident_lens,
            compact_page_table=ident_pt,
            compact_page_size=triton.next_power_of_2(compact_width),
            block_size=block_size,
        )
    if num_blocks <= topk_blocks and rows:
        # every block of the table is kept: the top-k of the block scores is the whole
        # reachable prefix, so the ids need no scores (one launch, exact as a set)
        ids = torch.empty((rows, topk_blocks), dtype=torch.int32, device=device)
        _identity_candidates_kernel[(rows,)](
            seq_lens,
            ids,
            compact_lens,
            compact_page_table,
            ids.stride(0),
            topk_blocks,
            BLOCK_SIZE=block_size,
            K_POW2=triton.next_power_of_2(topk_blocks),
        )
        return CandidateBlocks(
            ids=ids,
            compact_lens=compact_lens,
            compact_page_table=compact_page_table,
            compact_page_size=triton.next_power_of_2(compact_width),
            block_size=block_size,
        )
    use_kernel = topk_blocks == _BLOCK_TOPK_K
    assert logits.dim() == 2 and logits.dtype == torch.float32 and logits.stride(1) == 1
    assert block_size & (block_size - 1) == 0, f"{block_size = } must be a power of 2"
    block_lens = torch.empty(rows, dtype=torch.int32, device=device)
    # rows padded to 16 bytes: the top-k v2 kernel only takes 16-byte aligned rows
    if block_scores is not None:
        assert use_kernel and block_scores.dtype == torch.float32
        assert block_scores.shape == (rows, num_blocks) and block_scores.stride(1) == 1
        assert block_scores.stride(0) % 4 == 0
        scores = block_scores
        if written_lens is not None:
            block_lens, compact_lens, compact_page_table = written_lens
            assert block_lens.shape == compact_lens.shape == (rows,)
            assert compact_page_table.shape == (rows, 1)
        elif rows:
            _candidate_block_scores_kernel[(rows, 1)](
                logits,
                seq_lens,
                scores,
                logits.stride(0),
                width,
                num_blocks,
                scores.stride(0),
                BLOCK_SIZE=block_size,
                BLOCKS_PER_PROGRAM=_LEVEL_ONE_BLOCKS_PER_PROGRAM,
                FILL_TAIL=False,
                block_lens_ptr=block_lens,
                compact_lens_ptr=compact_lens,
                compact_pt_ptr=compact_page_table,
                topk_blocks=topk_blocks,
                WRITE_LENS=True,
                LENS_ONLY=True,
            )
    else:
        scores = torch.empty(
            (rows, triton.cdiv(num_blocks, 4) * 4), dtype=torch.float32, device=device
        )[:, :num_blocks]
    if rows and block_scores is None:
        # block maxima plus, in program (row, 0), the row's lengths and zero page table
        _candidate_block_scores_kernel[
            (rows, triton.cdiv(num_blocks, _LEVEL_ONE_BLOCKS_PER_PROGRAM))
        ](
            logits,
            seq_lens,
            scores,
            logits.stride(0),
            width,
            num_blocks,
            scores.stride(0),
            BLOCK_SIZE=block_size,
            BLOCKS_PER_PROGRAM=_LEVEL_ONE_BLOCKS_PER_PROGRAM,
            FILL_TAIL=not use_kernel,
            block_lens_ptr=block_lens,
            compact_lens_ptr=compact_lens,
            compact_pt_ptr=compact_page_table,
            topk_blocks=topk_blocks,
            WRITE_LENS=True,
            WHOLE_BLOCKS=width % block_size == 0,
        )
    if use_kernel:
        # exact top-k over the first ceil(len / block_size) block scores of each row, -1 padded
        ids = torch.empty((rows, topk_blocks), dtype=torch.int32, device=device)
        topk_transform_paged_hip(scores, block_lens, None, ids, 1, None)
    else:
        picked = scores.topk(min(topk_blocks, num_blocks), dim=-1)
        ids = picked.indices.to(torch.int32).masked_fill(
            picked.values == -torch.inf, -1
        )
        # the gather takes the width from ids and tiles it in fixed-size block programs
        ids = F.pad(ids, (0, topk_blocks - ids.shape[1]), value=-1)
    return CandidateBlocks(
        ids=ids,
        compact_lens=compact_lens,
        compact_page_table=compact_page_table,
        compact_page_size=triton.next_power_of_2(compact_width),
        block_size=block_size,
    )


def gather_candidate_blocks(
    logits: torch.Tensor,
    seq_lens: torch.Tensor,
    ids: torch.Tensor,
    *,
    block_size: int,
) -> torch.Tensor:
    """The compact [rows, topk_blocks * block_size] fp32 row of each request's
    candidate positions in id order (see _gather_candidate_blocks_kernel)."""
    rows, width = logits.shape
    topk_blocks = ids.shape[1]
    assert ids.shape[0] == rows and ids.dtype == torch.int32 and ids.stride(1) == 1
    per_program = min(topk_blocks, _GATHER_BLOCKS_PER_PROGRAM)
    assert topk_blocks % per_program == 0, topk_blocks
    compact = torch.empty(
        (rows, topk_blocks * block_size), dtype=torch.float32, device=logits.device
    )
    grid = (rows, topk_blocks // per_program)
    _gather_candidate_blocks_kernel[grid](
        logits,
        seq_lens.to(torch.int32).contiguous(),
        ids,
        compact,
        logits.stride(0),
        width,
        ids.stride(0),
        compact.stride(0),
        BLOCK_SIZE=block_size,
        BLOCKS_PER_PROGRAM=per_program,
        WHOLE_BLOCKS=width % block_size == 0,
    )
    return compact


def topk_within_candidate_blocks_hip(
    logits: torch.Tensor,
    seq_lens: torch.Tensor,
    candidates: CandidateBlocks,
    *,
    page_table: torch.Tensor,
    page_size: int,
    page_indices: torch.Tensor,
    raw_indices: Optional[torch.Tensor],
    sort_output: bool = False,
) -> None:
    """Level two for a consumer layer: the top-k of logits inside the published candidate
    blocks, written as the paged transform writes it (-1 padded, valid prefix first; ascending with
    sort_output, k a power of two). Runs on the compact row, so the cost stops growing with context."""
    seq_lens = seq_lens.to(torch.int32).contiguous()
    compact = gather_candidate_blocks(
        logits, seq_lens, candidates.ids, block_size=candidates.block_size
    )
    topk_compact_candidate_rows(
        compact,
        candidates.compact_lens,
        candidates.ids,
        candidates,
        seq_lens,
        page_table=page_table,
        page_size=page_size,
        page_indices=page_indices,
        raw_indices=raw_indices,
        sort_output=sort_output,
    )


@triton.jit
def _candidate_page8_table_kernel(
    ids_ptr,
    seq_lens_ptr,
    page_table_ptr,
    out_ids_ptr,
    pages_ptr,
    lens_ptr,
    query_start_loc_ptr,
    ids_stride,
    pt_stride,
    out_stride,
    n_pages,
    K,
    BLOCK_SIZE: tl.constexpr,
    BLOCKS_PER_PAGE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """One program per row (kept ids a -1 padded prefix): moves the newest, partial block
    last so the reachable columns are a prefix, and writes the physical page table and that
    exact length."""
    row = tl.program_id(0)
    j = tl.arange(0, BLOCK)
    in_k = j < K
    base = ids_ptr + row * ids_stride
    ids = tl.load(base + j, mask=in_k, other=-1)
    live = ids >= 0
    kept = tl.sum(live.to(tl.int32), axis=0)
    length = tl.load(seq_lens_ptr + row)
    newest = tl.maximum(length - 1, 0) // BLOCK_SIZE
    at = tl.max(tl.where(live & (ids == newest), j, -1), axis=0)
    last = kept - 1
    swap = at >= 0
    at_last = tl.sum(tl.where(j == last, ids, 0), axis=0)
    ids = tl.where(swap & (j == last), newest, tl.where(swap & (j == at), at_last, ids))
    span = tl.where(
        swap,
        tl.minimum(tl.maximum(length - newest * BLOCK_SIZE, 0), BLOCK_SIZE),
        BLOCK_SIZE,
    )
    tl.store(lens_ptr + row, tl.where(kept > 0, last * BLOCK_SIZE + span, 0))
    blk = tl.where(live, ids, 0)
    page = tl.load(
        page_table_ptr
        + row * pt_stride
        + tl.minimum(blk // BLOCKS_PER_PAGE, n_pages - 1),
        mask=live,
        other=0,
    )
    pages = page * BLOCKS_PER_PAGE + blk % BLOCKS_PER_PAGE
    tl.store(out_ids_ptr + row * out_stride + j, ids, mask=in_k)
    tl.store(pages_ptr + row * out_stride + j, tl.where(live, pages, 0), mask=in_k)
    tl.store(query_start_loc_ptr + row + 1, row + 1)
    if row == 0:
        tl.store(query_start_loc_ptr, 0)


def candidate_page8_table(
    ids: torch.Tensor,
    seq_lens: torch.Tensor,
    page_table: torch.Tensor,
    *,
    block_size: int,
    page_size: int,
) -> CandidatePage8Table:
    """The CandidatePage8Table of each row's kept block ids."""
    rows, k = ids.shape
    assert block_size == 8 and page_size % block_size == 0, (block_size, page_size)
    assert ids.dtype == torch.int32 and ids.stride(1) == 1
    assert page_table.dtype == torch.int32 and page_table.stride(1) == 1
    out_ids = torch.empty((rows, k), dtype=torch.int32, device=ids.device)
    pages = torch.empty_like(out_ids)
    lens = torch.empty(rows, dtype=torch.int32, device=ids.device)
    query_start_loc = torch.empty(rows + 1, dtype=torch.int32, device=ids.device)
    if not rows:
        query_start_loc.zero_()
    else:
        _candidate_page8_table_kernel[(rows,)](
            ids,
            seq_lens.to(torch.int32).contiguous(),
            page_table,
            out_ids,
            pages,
            lens,
            query_start_loc,
            ids.stride(0),
            page_table.stride(0),
            out_ids.stride(0),
            page_table.shape[1],
            k,
            BLOCK_SIZE=block_size,
            BLOCKS_PER_PAGE=page_size // block_size,
            BLOCK=triton.next_power_of_2(k),
        )
    return CandidatePage8Table(out_ids, pages, lens, query_start_loc)


def with_candidate_page8_table(
    candidates: CandidateBlocks,
    seq_lens: torch.Tensor,
    page_table: torch.Tensor,
    *,
    page_size: int,
) -> CandidateBlocks:
    """candidates with their page8 table attached."""
    return candidates._replace(
        page8=candidate_page8_table(
            candidates.ids,
            seq_lens,
            page_table,
            block_size=candidates.block_size,
            page_size=page_size,
        )
    )


# Rows of one decode request (one page-table row, non-decreasing bounds) and the requests
# from which the page8 consumer scores each request's rows as one row-group sequence.
_ROWS_PER_REQUEST = 6
_PAGE8_GROUPED_MIN_SEQS = 4


def _page8_grouped_full_rows(
    *,
    q_fp4: torch.Tensor,
    q_scale: torch.Tensor,
    weights: torch.Tensor,
    k_payload: torch.Tensor,
    k_scale: torch.Tensor,
    seq_lens: torch.Tensor,
    page_table: torch.Tensor,
    page_size: int,
    page_indices: torch.Tensor,
    raw_indices: Optional[torch.Tensor],
    is_decode: bool,
) -> None:
    """Every candidate block kept: score each request's rows once as a row-group sequence
    over the whole 64-slot table and take the paged top-k of the full rows."""
    from sglang.kernels.ops.attention.dsv4.fp4_indexer_hip import (
        _guarded_pages,
        rowgroup_paged_mqa_logits,
    )

    padded = _guarded_pages(page_table.shape[1])
    rows = page_table.shape[0]
    rps = _ROWS_PER_REQUEST if rows // _ROWS_PER_REQUEST >= _PAGE8_GROUPED_MIN_SEQS else 1
    # Each request's lead row of the table as is (strided, no copy): the kernel clamps a
    # table read past its columns to the last one, read only for keys past every bound.
    # Uniform 6-row sequences: no query_start_loc either, so the logits are the first
    # launch.
    logits = rowgroup_paged_mqa_logits(
        q_fp4=q_fp4,
        q_scale=q_scale,
        k_payload=k_payload,
        k_scale=k_scale,
        weights=weights,
        weight_scale=1.0,
        block_tables=page_table[::rps],
        query_start_loc=None,
        row_ends=seq_lens,
        max_query_len=rps,
        max_seq_len=padded * page_size,
        page8=True,
        pages_per_block=page_size // 8,
        is_decode=is_decode,
        uniform_rows=rps,
    )
    topk_transform_paged_hip(
        logits, seq_lens, page_table, page_indices, page_size, raw_indices
    )


def topk_within_candidate_blocks_page8(
    *,
    q_fp4: torch.Tensor,
    q_scale: torch.Tensor,
    weights: torch.Tensor,
    k_payload: torch.Tensor,
    k_scale: torch.Tensor,
    candidates: CandidateBlocks,
    seq_lens: torch.Tensor,
    page_table: torch.Tensor,
    page_size: int,
    page_indices: torch.Tensor,
    raw_indices: Optional[torch.Tensor],
    is_decode: bool = True,
) -> None:
    """topk_within_candidate_blocks_hip on a page8 index-K pool, scoring only the candidate
    blocks."""
    from sglang.kernels.ops.attention.dsv4.fp4_indexer_hip import (
        rowgroup_paged_mqa_logits,
    )

    block_size = candidates.block_size
    rows = page_table.shape[0]
    if (
        page_size == 64
        and block_size == 8
        and page_table.shape[1] * page_size <= candidates.ids.shape[1] * block_size
        and rows % _ROWS_PER_REQUEST == 0
        and page_table.dtype == torch.int32
        and page_table.stride(1) == 1
    ):
        # The table reaches at most topk_blocks blocks, so every reachable block is a
        # candidate and the top-k within the candidates is the top-k of the full row.
        _page8_grouped_full_rows(
            q_fp4=q_fp4,
            q_scale=q_scale,
            weights=weights,
            k_payload=k_payload,
            k_scale=k_scale,
            seq_lens=seq_lens.to(torch.int32).contiguous(),
            page_table=page_table,
            page_size=page_size,
            page_indices=page_indices,
            raw_indices=raw_indices,
            is_decode=is_decode,
        )
        return
    table = candidates.page8 or candidate_page8_table(
        candidates.ids, seq_lens, page_table, block_size=block_size, page_size=page_size
    )
    compact = rowgroup_paged_mqa_logits(
        q_fp4=q_fp4,
        q_scale=q_scale,
        k_payload=k_payload,
        k_scale=k_scale,
        weights=weights,
        weight_scale=1.0,
        block_tables=table.block_tables,
        query_start_loc=table.query_start_loc,
        row_ends=table.compact_lens,
        max_query_len=1,
        max_seq_len=candidates.ids.shape[1] * block_size,
        page8=True,
        pages_per_block=1,
        is_decode=is_decode,
    )
    topk_compact_candidate_rows(
        compact,
        table.compact_lens,
        table.ids,
        candidates,
        seq_lens,
        page_table=page_table,
        page_size=page_size,
        page_indices=page_indices,
        raw_indices=raw_indices,
        slot_pages=table.block_tables,
    )


def topk_compact_candidate_rows(
    compact: torch.Tensor,
    compact_lens: torch.Tensor,
    ids: torch.Tensor,
    candidates: CandidateBlocks,
    seq_lens: torch.Tensor,
    *,
    page_table: torch.Tensor,
    page_size: int,
    page_indices: torch.Tensor,
    raw_indices: Optional[torch.Tensor],
    sort_output: bool = False,
    slot_pages: Optional[torch.Tensor] = None,
) -> None:
    """The top-k of each compact candidate row (column j * block_size + t is position
    ids[j] * block_size + t, valid up to compact_lens), mapped back to pool slots as
    topk_within_candidate_blocks_hip writes them. With slot_pages (int32 [rows, >= blocks]:
    the block_size-slot pool page of each column block, every column below compact_lens
    reachable, as a CandidatePage8Table has it) the top-k writes the slots itself and only the
    raw positions are mapped afterwards."""
    rows = compact.shape[0]
    topk = page_indices.shape[1]
    block_size = candidates.block_size
    if (
        slot_pages is not None
        and not sort_output
        and raw_indices is not None
        and rows
        and slot_pages.dtype == torch.int32
        and slot_pages.stride(1) == 1
        and slot_pages.shape[0] == rows
        and slot_pages.shape[1] * block_size >= compact.shape[1]
        and page_indices.stride(1) == 1
        and raw_indices.shape == (rows, topk)
        and raw_indices.stride() == page_indices.stride()
        and raw_indices.dtype == torch.int32
        and ids.stride(1) == 1
    ):
        topk_transform_paged_hip(
            compact, compact_lens, slot_pages, page_indices, block_size, raw_indices
        )
        _map_compact_selection_kernel[(rows,)](
            raw_indices,
            ids,
            compact_lens,
            slot_pages,
            page_indices,
            raw_indices,
            ids.stride(0),
            slot_pages.stride(0),
            raw_indices.stride(0),
            slot_pages.shape[1],
            BLOCK_SIZE=block_size,
            PAGE_SIZE=block_size,
            TOPK=topk,
            BLOCK=triton.next_power_of_2(topk),
            WRITE_RAW=True,
            SORT=False,
            PAD_KEY=torch.iinfo(torch.int32).max,
            RAW_ONLY=True,
        )
        return
    seq_lens = seq_lens.to(torch.int32).contiguous()
    assert compact.shape[1] <= candidates.compact_page_size
    compact_pos = torch.empty((rows, topk), dtype=torch.int32, device=compact.device)
    topk_transform_paged_hip(
        compact,
        compact_lens,
        candidates.compact_page_table,
        compact_pos,
        candidates.compact_page_size,
        None,
    )
    assert page_indices.stride(1) == 1 and page_indices.shape == (rows, topk)
    assert page_table.stride(1) == 1 and page_table.shape[0] == rows
    write_raw = raw_indices is not None
    if write_raw:
        assert raw_indices.shape == (rows, topk) and raw_indices.stride(1) == 1
        assert raw_indices.stride(0) == page_indices.stride(0)
    assert not sort_output or topk & (topk - 1) == 0, topk
    _map_compact_selection_kernel[(rows,)](
        compact_pos,
        ids,
        seq_lens,
        page_table,
        page_indices,
        raw_indices if write_raw else page_indices,
        ids.stride(0),
        page_table.stride(0),
        page_indices.stride(0),
        page_table.shape[1],
        BLOCK_SIZE=block_size,
        PAGE_SIZE=page_size,
        TOPK=topk,
        BLOCK=triton.next_power_of_2(topk),
        WRITE_RAW=write_raw,
        SORT=sort_output,
        PAD_KEY=torch.iinfo(torch.int32).max,
    )
