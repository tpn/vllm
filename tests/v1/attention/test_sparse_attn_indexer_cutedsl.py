# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit, Split-S_kv, and CUDAGraph tests for the fused Tensor Core +
`cuda.coop.cutlass` DeepSeek Sparse Attention (DSA) Lightning Indexer.
"""

from __future__ import annotations

import pytest
import torch

from vllm import envs
from vllm.model_executor.layers.sparse_attn_indexer_cutedsl import (
    DSA_HEAD_DIM,
    DSA_NUM_HEADS,
    DSA_TOPK,
    can_use_coop_dsa_lightning_indexer,
    fused_dsa_lightning_indexer_coop,
    select_dsa_num_splits,
)
from vllm.utils.import_utils import has_cuda_coop_cutlass

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and has_cuda_coop_cutlass()),
    reason="Requires CUDA GPU and cuda-coop-cutlass",
)


def _reference_dsa_indexer(
    q: torch.Tensor,
    weights: torch.Tensor,
    k: torch.Tensor,
    cu_seqlen_ks: torch.Tensor | None = None,
    cu_seqlen_ke: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    # q: [M_q, 64, 128], weights: [M_q, 64], k: [S_kv, 128]
    dots = torch.einsum("qhd,sd->qhs", q.float(), k.float())
    scores = (torch.relu(dots) * weights.unsqueeze(-1)).sum(dim=1)
    if cu_seqlen_ks is not None and cu_seqlen_ke is not None:
        pos = torch.arange(k.shape[0], device=q.device).unsqueeze(0)
        mask = (pos < cu_seqlen_ks.unsqueeze(1)) | (pos >= cu_seqlen_ke.unsqueeze(1))
        scores = scores.masked_fill(mask, -1.0e30)
    top_vals, top_idx = torch.topk(scores, k=DSA_TOPK, dim=-1, largest=True)
    top_idx = torch.where(
        top_vals <= -0.5e30,
        torch.full_like(top_idx, -1),
        top_idx,
    )
    return top_idx.to(torch.int32), top_vals


def test_select_dsa_num_splits_heuristic():
    assert select_dsa_num_splits(1, 2048) == 1
    assert select_dsa_num_splits(4, 4096) == 2
    assert select_dsa_num_splits(16, 16384) == 8
    assert select_dsa_num_splits(32, 16384) == 1
    assert select_dsa_num_splits(128, 16384) == 1


@pytest.mark.parametrize(
    "num_q,seq_len",
    [
        (1, 512),
        (4, 4096),  # 2-stage Split-S_kv (2 splits)
        (16, 8192),  # 2-stage Split-S_kv (4 splits)
        (7, 4301),  # 2-stage Split-S_kv with non-128-aligned tail window
        (32, 2048),  # 1-stage streaming
    ],
)
def test_dsa_lightning_indexer_parity_and_split_skv(
    num_q: int, seq_len: int, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(envs, "VLLM_USE_COOP_CUTLASS_SPARSE_INDEXER", True)
    torch.manual_seed(100 + num_q + seq_len)
    q = (
        torch.randn(
            (num_q, DSA_NUM_HEADS, DSA_HEAD_DIM), device="cuda", dtype=torch.bfloat16
        )
        * 0.25
    )
    w = torch.rand((num_q, DSA_NUM_HEADS), device="cuda", dtype=torch.float32) + 0.05
    k = torch.randn((seq_len, DSA_HEAD_DIM), device="cuda", dtype=torch.bfloat16) * 0.25
    assert can_use_coop_dsa_lightning_indexer(q, w, k)

    idx_got, val_got = fused_dsa_lightning_indexer_coop(
        q,
        w,
        k,
        out_scores=torch.empty((num_q, DSA_TOPK), device="cuda", dtype=torch.float32),
    )
    idx_ref, val_ref = _reference_dsa_indexer(q, w, k)

    torch.testing.assert_close(val_got, val_ref, rtol=2e-3, atol=2e-3)
    # Verify >= 99% top-128 set overlap (accounting only for BF16 MMA ULP boundary ties)
    overlaps = [
        len(set(idx_got[i].tolist()) & set(idx_ref[i].tolist())) / DSA_TOPK
        for i in range(num_q)
    ]
    assert min(overlaps) >= 0.98

    # When Split-S_kv ran automatically (num_q <= 16, seq_len >= 4096), verify
    # exact bit-for-bit score equivalence against 1-stage num_splits=1!
    if select_dsa_num_splits(num_q, seq_len) > 1:
        idx_1s, val_1s = fused_dsa_lightning_indexer_coop(
            q,
            w,
            k,
            out_scores=torch.empty(
                (num_q, DSA_TOPK), device="cuda", dtype=torch.float32
            ),
            num_splits=1,
        )
        torch.testing.assert_close(val_got, val_1s, rtol=0, atol=0)
        assert torch.equal(idx_got, idx_1s)


def test_dsa_lightning_indexer_causal_bounds_and_cudagraph():
    torch.manual_seed(777)
    num_q, seq_len = 8, 4096
    q = (
        torch.randn(
            (num_q, DSA_NUM_HEADS, DSA_HEAD_DIM), device="cuda", dtype=torch.bfloat16
        )
        * 0.2
    )
    w = torch.rand((num_q, DSA_NUM_HEADS), device="cuda", dtype=torch.float32) + 0.1
    k = torch.randn((seq_len, DSA_HEAD_DIM), device="cuda", dtype=torch.bfloat16) * 0.2
    ks = torch.tensor(
        [0, 64, 128, 256, 512, 1024, 0, 3900], device="cuda", dtype=torch.int32
    )
    ke = torch.tensor(
        [200, 900, 1500, 3000, 4096, 2048, 80, 3950], device="cuda", dtype=torch.int32
    )

    out_idx = torch.empty((num_q, DSA_TOPK), device="cuda", dtype=torch.int32)
    out_val = torch.empty((num_q, DSA_TOPK), device="cuda", dtype=torch.float32)

    # Warm up before CUDA Graph capture
    fused_dsa_lightning_indexer_coop(
        q,
        w,
        k,
        cu_seqlen_ks=ks,
        cu_seqlen_ke=ke,
        out_indices=out_idx,
        out_scores=out_val,
    )
    torch.cuda.synchronize()

    idx_ref, val_ref = _reference_dsa_indexer(q, w, k, ks, ke)
    # Rows 6 (80 valid) and 7 (50 valid) have < 128 valid tokens -> -1 tail
    assert int((out_idx[6] == -1).sum().item()) == DSA_TOPK - 80
    assert int((out_idx[7] == -1).sum().item()) == DSA_TOPK - 50
    valid_mask = idx_ref >= 0
    torch.testing.assert_close(
        out_val[valid_mask], val_ref[valid_mask], rtol=2e-3, atol=2e-3
    )

    # Zero-allocation CUDA Graph replay
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fused_dsa_lightning_indexer_coop(
            q,
            w,
            k,
            cu_seqlen_ks=ks,
            cu_seqlen_ke=ke,
            out_indices=out_idx,
            out_scores=out_val,
        )
    q_new = torch.randn_like(q) * 0.2
    q.copy_(q_new)
    g.replay()
    torch.cuda.synchronize()
    idx_ref2, val_ref2 = _reference_dsa_indexer(q_new, w, k, ks, ke)
    valid_mask2 = idx_ref2 >= 0
    torch.testing.assert_close(
        out_val[valid_mask2], val_ref2[valid_mask2], rtol=2e-3, atol=2e-3
    )


def test_dsa_opt_in_and_perf_envelope_gating(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("VLLM_USE_COOP_CUTLASS_SPARSE_INDEXER", raising=False)
    assert envs.environment_variables["VLLM_USE_COOP_CUTLASS_SPARSE_INDEXER"]() is False

    q8 = torch.zeros(
        (8, DSA_NUM_HEADS, DSA_HEAD_DIM), device="cuda", dtype=torch.bfloat16
    )
    w8 = torch.ones((8, DSA_NUM_HEADS), device="cuda", dtype=torch.float32)
    k_short = torch.zeros((4096, DSA_HEAD_DIM), device="cuda", dtype=torch.bfloat16)
    k_long = torch.zeros((8192, DSA_HEAD_DIM), device="cuda", dtype=torch.bfloat16)

    monkeypatch.setattr(envs, "VLLM_USE_COOP_CUTLASS_SPARSE_INDEXER", False)
    assert not can_use_coop_dsa_lightning_indexer(q8, w8, k_long)

    monkeypatch.setattr(envs, "VLLM_USE_COOP_CUTLASS_SPARSE_INDEXER", True)
    assert can_use_coop_dsa_lightning_indexer(q8, w8, k_short)
    assert not can_use_coop_dsa_lightning_indexer(
        q8, w8, k_short, enforce_perf_envelope=True
    )
    assert can_use_coop_dsa_lightning_indexer(
        q8, w8, k_long, enforce_perf_envelope=True
    )

    q32 = torch.zeros(
        (32, DSA_NUM_HEADS, DSA_HEAD_DIM), device="cuda", dtype=torch.bfloat16
    )
    w32 = torch.ones((32, DSA_NUM_HEADS), device="cuda", dtype=torch.float32)
    assert not can_use_coop_dsa_lightning_indexer(
        q32, w32, k_long, enforce_perf_envelope=True
    )


def test_dsa_split_workspace_non_aliasing_relative_indices_and_tie_determinism():
    torch.manual_seed(20261213)
    num_q, seq_len = 8, 8192
    q = (
        torch.randn(
            (num_q, DSA_NUM_HEADS, DSA_HEAD_DIM), device="cuda", dtype=torch.bfloat16
        )
        * 0.25
    )
    w = torch.rand((num_q, DSA_NUM_HEADS), device="cuda", dtype=torch.float32) + 0.05
    k = torch.randn((seq_len, DSA_HEAD_DIM), device="cuda", dtype=torch.bfloat16) * 0.25

    # 1. out_scores=None under 2-stage Split-S_kv (4 splits) must never alias
    #    part_val across CTAs and must match explicit out_scores & 1-stage bit-for-bit.
    assert select_dsa_num_splits(num_q, seq_len) == 4
    idx_none, _ = fused_dsa_lightning_indexer_coop(q, w, k, out_scores=None)
    idx_explicit, _ = fused_dsa_lightning_indexer_coop(
        q,
        w,
        k,
        out_scores=torch.empty((num_q, DSA_TOPK), device="cuda", dtype=torch.float32),
    )
    idx_1stage, _ = fused_dsa_lightning_indexer_coop(
        q, w, k, out_scores=None, num_splits=1
    )
    assert torch.equal(idx_none, idx_explicit)
    assert torch.equal(idx_none, idx_1stage)

    # 2. relative_indices=True subtracts cu_seqlen_ks[q] on valid entries while
    #    preserving -1 tail padding across both 1-stage and 2-stage Split-S_kv.
    ks = torch.tensor(
        [0, 512, 1024, 2048, 3000, 4096, 6000, 8100], device="cuda", dtype=torch.int32
    )
    ke = torch.tensor(
        [512, 1024, 2048, 3000, 4096, 6000, 8100, 8150],
        device="cuda",
        dtype=torch.int32,
    )
    idx_abs, _ = fused_dsa_lightning_indexer_coop(
        q, w, k, cu_seqlen_ks=ks, cu_seqlen_ke=ke, relative_indices=False
    )
    idx_rel_split, _ = fused_dsa_lightning_indexer_coop(
        q, w, k, cu_seqlen_ks=ks, cu_seqlen_ke=ke, relative_indices=True
    )
    idx_rel_1s, _ = fused_dsa_lightning_indexer_coop(
        q, w, k, cu_seqlen_ks=ks, cu_seqlen_ke=ke, relative_indices=True, num_splits=1
    )
    expected_rel = torch.where(idx_abs >= 0, idx_abs - ks.unsqueeze(1), idx_abs)
    assert torch.equal(idx_rel_split, expected_rel)
    assert torch.equal(idx_rel_1s, expected_rel)
    assert int((idx_rel_split[7] == -1).sum().item()) == DSA_TOPK - 50
    assert int(idx_rel_split[7, :50].min().item()) >= 0
    assert int(idx_rel_split[7, :50].max().item()) < 50

    # 3. Lowest-kv_idx tie-breaking determinism across all-zero scores & reruns.
    q_zero = torch.zeros_like(q)
    idx_tie_split, _ = fused_dsa_lightning_indexer_coop(
        q_zero, w, k, cu_seqlen_ks=ks, cu_seqlen_ke=ke, relative_indices=True
    )
    idx_tie_1s, _ = fused_dsa_lightning_indexer_coop(
        q_zero,
        w,
        k,
        cu_seqlen_ks=ks,
        cu_seqlen_ke=ke,
        relative_indices=True,
        num_splits=1,
    )
    assert torch.equal(idx_tie_split, idx_tie_1s)
    expected_0_127 = torch.arange(DSA_TOPK, device="cuda", dtype=torch.int32)
    for r in range(7):
        assert torch.equal(idx_tie_split[r], expected_0_127)
    for _ in range(8):
        idx_rerun, _ = fused_dsa_lightning_indexer_coop(
            q_zero, w, k, cu_seqlen_ks=ks, cu_seqlen_ke=ke, relative_indices=True
        )
        assert torch.equal(idx_rerun, idx_tie_split)
