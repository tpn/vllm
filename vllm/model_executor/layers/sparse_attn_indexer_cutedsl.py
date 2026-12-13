# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# CuTe DSL kernels distinguish compile-time `if const_expr(...)` from dynamic
# SCF `if`.
# ruff: noqa: SIM102
"""Fused Tensor Core (`tcgen05` TMEM / `WarpMMA`) + `cuda.coop.cutlass`
DeepSeek Sparse Attention (DSA) Lightning Indexer with 2-stage Split-`S_kv`.

Computes the 64-head ReLU-weighted sparse-attention relevance score
`score(q, s) = sum_{h=0..63} W[q, h] * max(0, dot(Q[q, h, :], K[s, :]))`
and selects the top-128 KV token indices per query without materializing an
intermediate `[M_q, S_kv]` score matrix in global memory:

- `SM 10.0 / 10.3 / 10.7` (`Tcgen05TmemCoopIndexerKernel`): 2-stage `cp.async`
  double-buffered KV streaming into 5th-gen `tcgen05.mma` (`128 x 64 x 16`)
  accumulating FP32 head dot-products in Tensor Memory (`TMEM`), loaded directly
  into thread `tid`'s 64 registers via `tcgen05.Ld32x32bOp(Repetition.x64)`,
  followed by `coop.topk_max_pairs(k=128)` and `coop.radix_sort_pairs`.
- `SM 8.0+ / 12.0 / 12.1` (`WarpMmaCoopIndexerKernel`): portable warp-level
  `mma.sync.aligned.m16n8k16` (`WarpMMA`) with bank-conflict-padded shared
  memory, 4-lane butterfly head reduction, `coop.topk_max_pairs(k=128)`, and
  `coop.radix_sort_pairs`.
- `2-Stage Split-S_kv` (`M_q <= 16` and `S_kv >= 4096`): partitions the KV
  sequence across `(num_q, num_splits)` CTAs (`2048` KV tokens/split, up to 32
  splits) to saturate high-SM GPUs at decode / small-chunk query counts, then
  merges per-split top-128 winners in `CoopSplitKvMergeKernel`.
"""

from functools import cache

import torch

from vllm import envs
from vllm.utils.import_utils import has_cuda_coop_cutlass

DSA_NUM_HEADS = 64
DSA_HEAD_DIM = 128
DSA_TOPK = 128
SPLIT_KV_MAX_QUERIES = 16
SPLIT_KV_MIN_SEQLEN = 4096
SPLIT_KV_TOKENS_PER_SPLIT = 2048
SPLIT_KV_MAX_SPLITS = 32

_SPLIT_WORKSPACE_CACHE: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
_DUMMY_SCORES_CACHE: dict[tuple[int, int], torch.Tensor] = {}


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def select_dsa_num_splits(
    num_q: int,
    seq_len: int,
    *,
    max_splits: int = SPLIT_KV_MAX_SPLITS,
) -> int:
    """Choose Split-`S_kv` partition factor (`> 1` for `M_q <= 16, S_kv >= 4096`)."""
    if num_q <= 0 or num_q > SPLIT_KV_MAX_QUERIES or seq_len < SPLIT_KV_MIN_SEQLEN:
        return 1
    total_wins = _ceil_div(seq_len, 128)
    wins_per_split = SPLIT_KV_TOKENS_PER_SPLIT // 128
    splits = min(max_splits, _ceil_div(total_wins, wins_per_split))
    return max(1, splits)


def _validate_dsa_tensors(
    q: torch.Tensor | None = None,
    weights: torch.Tensor | None = None,
    k: torch.Tensor | None = None,
    topk_tokens: int = DSA_TOPK,
) -> bool:
    """Return True when toolchain, device capability, and tensor contracts match."""
    if not has_cuda_coop_cutlass():
        return False
    if topk_tokens != DSA_TOPK:
        return False
    if q is None:
        return True
    if not q.is_cuda or q.dtype != torch.bfloat16 or q.ndim != 3:
        return False
    if q.shape[1] != DSA_NUM_HEADS or q.shape[2] != DSA_HEAD_DIM:
        return False
    if not q.is_contiguous() or (q.data_ptr() % 16) != 0:
        return False
    if weights is not None:
        if (
            not weights.is_cuda
            or weights.device != q.device
            or weights.dtype != torch.float32
            or weights.shape != (q.shape[0], DSA_NUM_HEADS)
            or not weights.is_contiguous()
            or (weights.data_ptr() % 16) != 0
        ):
            return False
    if k is not None:
        if (
            not k.is_cuda
            or k.device != q.device
            or k.dtype != torch.bfloat16
            or k.ndim != 2
            or k.shape[1] != DSA_HEAD_DIM
            or not k.is_contiguous()
            or (k.data_ptr() % 16) != 0
        ):
            return False
    major, _ = torch.cuda.get_device_capability(q.device)
    return major >= 8


def can_use_coop_dsa_lightning_indexer(
    q: torch.Tensor | None = None,
    weights: torch.Tensor | None = None,
    k: torch.Tensor | None = None,
    topk_tokens: int = DSA_TOPK,
    *,
    enforce_perf_envelope: bool = False,
) -> bool:
    """Return True when the fused BF16 `topk_tokens == 128` (`DSA_TOPK`) Tensor
    Core + `coop` DSA indexer can execute. Quantized FP8 `q_quant` and wider
    `index_topk` configs (e.g. stock DeepSeek-V3.2 `index_topk=2048`) return
    False and remain on the DeepGEMM path.
    """
    if not envs.VLLM_USE_COOP_CUTLASS_SPARSE_INDEXER:
        return False
    if not _validate_dsa_tensors(q, weights, k, topk_tokens):
        return False
    if enforce_perf_envelope and q is not None and k is not None:
        if q.shape[0] <= 0:
            return False
        if k.shape[0] < envs.VLLM_COOP_CUTLASS_SPARSE_INDEXER_MIN_SEQLEN:
            return False
    return True


if has_cuda_coop_cutlass():
    import cuda.coop.cutlass as coop
    import cutlass
    import cutlass.cute as cute
    import cutlass.pipeline as pipeline
    import cutlass.utils.blackwell_helpers as sm100_utils
    from cuda.bindings.driver import CUstream
    from cutlass import BFloat16, Float32, Int32, Int64, Uint32, Uint64
    from cutlass._mlir.dialects import llvm
    from cutlass.cute.nvgpu import cpasync, tcgen05, warp
    from cutlass.cute.runtime import make_ptr
    from cutlass.cutlass_dsl import T, dsl_user_op

    _GMEM = (
        cutlass.AddressSpace.gmem
        if hasattr(cutlass, "AddressSpace")
        else cute.AddressSpace.gmem
    )
    _NEG_INF_SCORE = -1.0e30
    _WMMA_M = 64
    _WMMA_K = 16

    def _has_tcgen05_tmem(device: torch.device) -> bool:
        major, minor = torch.cuda.get_device_capability(device)
        return (major == 10 and minor in (0, 3, 7)) or (major == 11 and minor == 0)

    @cache
    def _nvrtc_supported_archs() -> frozenset[int]:
        try:
            from cuda.bindings import nvrtc

            err, archs = nvrtc.nvrtcGetSupportedArchs()
            if int(err) == 0 and archs:
                return frozenset(int(a) for a in archs)
        except Exception:
            pass
        return frozenset()

    def _compile_options_for_device(device: torch.device) -> str:
        major, minor = torch.cuda.get_device_capability(device)
        supported = _nvrtc_supported_archs()
        if major == 10 and minor >= 7 and supported and 107 not in supported:
            if 103 in supported:
                return "--gpu-arch sm_103f"
            if 100 in supported:
                return "--gpu-arch sm_100f"
        return ""

    @dsl_user_op
    def _fmax_f32(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
        out = llvm.inline_asm(
            T.f32(),
            [a.ir_value(loc=loc, ip=ip), b.ir_value(loc=loc, ip=ip)],
            "max.f32 $0, $1, $2;",
            "=f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return Float32(out)

    @dsl_user_op
    def _shfl_bfly_f32(val: Float32, offset: int, *, loc=None, ip=None) -> Float32:
        out = llvm.inline_asm(
            T.f32(),
            [val.ir_value(loc=loc, ip=ip), Int32(offset).ir_value(loc=loc, ip=ip)],
            "shfl.sync.bfly.b32 $0, $1, $2, 31, -1;",
            "=f,f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return Float32(out)

    @dsl_user_op
    def _f32_to_u32_bits(val: Float32, *, loc=None, ip=None) -> Uint32:
        out = llvm.inline_asm(
            T.i32(),
            [val.ir_value(loc=loc, ip=ip)],
            "mov.b32 $0, $1;",
            "=r,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return Uint32(out)

    @dsl_user_op
    def _u32_bits_to_f32(val: Uint32, *, loc=None, ip=None) -> Float32:
        out = llvm.inline_asm(
            T.f32(),
            [val.ir_value(loc=loc, ip=ip)],
            "mov.b32 $0, $1;",
            "=f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return Float32(out)

    @cute.jit
    def _pack_score_idx_u64(score: Float32, kv_idx: Int32) -> Uint64:
        """Pack `(score, kv_idx)` into a strictly unique 64-bit unsigned key
        ordered descending by `score` with deterministic lowest-`kv_idx` tie
        breaking. Invalid slots (`kv_idx < 0`) map to `Uint64(0)`.
        """
        key = Uint64(0)
        if kv_idx >= Int32(0):
            raw = _f32_to_u32_bits(score)
            if (raw & Uint32(0x7FFFFFFF)) == Uint32(0):
                raw = Uint32(0)
            ord_u = raw ^ Uint32(0x80000000)
            if (raw & Uint32(0x80000000)) != Uint32(0):
                ord_u = ~raw
            if ord_u == Uint32(0):
                ord_u = Uint32(1)
            inv_idx = Uint32(0xFFFFFFFF) - kv_idx.to(Uint32)
            key = (ord_u.to(Uint64) << Uint64(32)) | inv_idx.to(Uint64)
        return key

    @cute.jit
    def _unpack_score_idx_u64(
        key: Uint64, subtract_offset: Int32
    ) -> tuple[Float32, Int32]:
        out_s = Float32(_NEG_INF_SCORE)
        out_i = Int32(-1)
        if key != Uint64(0):
            ord_u = (key >> Uint64(32)).to(Uint32)
            inv_idx = (key & Uint64(0xFFFFFFFF)).to(Uint32)
            raw = ord_u ^ Uint32(0x80000000)
            if (ord_u & Uint32(0x80000000)) == Uint32(0):
                raw = ~ord_u
            out_s = _u32_bits_to_f32(raw)
            out_i = (Uint32(0xFFFFFFFF) - inv_idx).to(Int32) - subtract_offset
        return out_s, out_i

    class WarpMmaCoopIndexerKernel:
        """Portable `mma.sync.m16n8k16` + `cuda.coop.cutlass` DSA indexer."""

        def __init__(self, has_bounds: bool) -> None:
            self.has_bounds = has_bounds

        @cute.jit
        def __call__(
            self,
            q_ptr: cute.Pointer,
            w_ptr: cute.Pointer,
            k_ptr: cute.Pointer,
            ks_ptr: cute.Pointer,
            ke_ptr: cute.Pointer,
            out_idx_ptr: cute.Pointer,
            out_val_ptr: cute.Pointer,
            num_q: Int32,
            seq_len: Int32,
            num_splits: Int32,
            wins_per_split: Int32,
            subtract_ks: Int32,
            stream: CUstream,
        ):
            self.kernel(
                q_ptr,
                w_ptr,
                k_ptr,
                ks_ptr,
                ke_ptr,
                out_idx_ptr,
                out_val_ptr,
                seq_len,
                num_splits,
                wins_per_split,
                subtract_ks,
            ).launch(grid=(num_q, num_splits, 1), block=128, stream=stream)

        @cute.kernel
        def kernel(
            self,
            q_ptr: cute.Pointer,
            w_ptr: cute.Pointer,
            k_ptr: cute.Pointer,
            ks_ptr: cute.Pointer,
            ke_ptr: cute.Pointer,
            out_idx_ptr: cute.Pointer,
            out_val_ptr: cute.Pointer,
            seq_len: Int32,
            num_splits: Int32,
            wins_per_split: Int32,
            subtract_ks: Int32,
        ):
            q_id, split_id, _ = cute.arch.block_idx()
            tid, _, _ = cute.arch.thread_idx()
            lane = tid & Int32(31)

            block = coop.this_block()
            scratch = coop.TempStorage(alignment=16, auto_sync=True)
            s_win_s = coop.TempStorage().reserve(128, Float32, alignment=16)
            s_run_k = coop.TempStorage().reserve(128, Uint64, alignment=16)
            s_w = coop.TempStorage().reserve(DSA_NUM_HEADS, Float32, alignment=16)

            smem = cutlass.memory.SmemAllocator()
            sA = smem.allocate_tensor(
                BFloat16,
                cute.make_layout((_WMMA_M, DSA_HEAD_DIM), stride=(DSA_HEAD_DIM + 8, 1)),
                16,
            )
            sB = smem.allocate_tensor(
                BFloat16,
                cute.make_layout(
                    (DSA_NUM_HEADS, DSA_HEAD_DIM), stride=(DSA_HEAD_DIM + 8, 1)
                ),
                16,
            )

            w_op = warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16))
            tiled_mma = cute.make_tiled_mma(
                w_op,
                cute.make_layout((4, 1, 1)),
                permutation_mnk=(_WMMA_M, DSA_NUM_HEADS, _WMMA_K),
            )
            thr_mma = tiled_mma.get_slice(tid)
            tCsA = thr_mma.partition_A(sA)
            tCsB = thr_mma.partition_B(sB)
            idC = thr_mma.partition_C(
                cute.make_identity_tensor((_WMMA_M, DSA_NUM_HEADS))
            )

            cp_atom = cute.make_copy_atom(
                cpasync.CopyG2SOp(cute.nvgpu.LoadCacheMode.GLOBAL),
                BFloat16,
                num_bits_per_copy=128,
            )
            tiled_cp = cute.make_tiled_copy_tv(
                cp_atom,
                cute.make_layout((8, 16), stride=(16, 1)),
                cute.make_layout((1, 8), stride=(8, 1)),
            )
            thr_cp = tiled_cp.get_slice(tid)

            gQ_all = cute.make_tensor(
                q_ptr,
                cute.make_layout(
                    (1048576, DSA_NUM_HEADS, DSA_HEAD_DIM),
                    stride=(DSA_NUM_HEADS * DSA_HEAD_DIM, DSA_HEAD_DIM, 1),
                ),
            )
            gK_tiles = cute.make_tensor(
                k_ptr,
                cute.make_layout(
                    (1048576, _WMMA_M, DSA_HEAD_DIM),
                    stride=(_WMMA_M * DSA_HEAD_DIM, DSA_HEAD_DIM, 1),
                ),
            )
            gK_rows = cute.make_tensor(
                k_ptr,
                cute.make_layout(
                    (134217728, DSA_HEAD_DIM),
                    stride=(DSA_HEAD_DIM, 1),
                ),
            )
            gQ = gQ_all[q_id, None, None]
            gW = cute.make_tensor(
                w_ptr + q_id.to(Int64) * Int64(DSA_NUM_HEADS),
                cute.make_layout((DSA_NUM_HEADS,)),
            )
            cute.copy(tiled_cp, thr_cp.partition_S(gQ), thr_cp.partition_D(sB))
            if tid < DSA_NUM_HEADS:
                s_w[tid] = gW[tid]
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()

            ks_val = Int32(0)
            ke_val = seq_len
            if cutlass.const_expr(self.has_bounds):
                gKs = cute.make_tensor(ks_ptr, cute.make_layout((1048576,)))
                gKe = cute.make_tensor(ke_ptr, cute.make_layout((1048576,)))
                ks_val = gKs[q_id]
                ke_raw = gKe[q_id]
                ke_val = ke_raw if ke_raw < seq_len else seq_len

            rA = cute.make_rmem_tensor_like(tCsA[None, None, 0])
            rB = cute.make_rmem_tensor_like(tCsB[None, None, 0])
            acc = cute.make_rmem_tensor(idC.shape, Float32)

            run_k64 = Uint64(0)

            total_wins = (seq_len + Int32(127)) // Int32(128)
            win_start = split_id * wins_per_split
            win_end_cand = win_start + wins_per_split
            win_end = win_end_cand if win_end_cand < total_wins else total_wins

            chunk = win_start
            while chunk < win_end:
                chunk_base = chunk * Int32(128)
                for half in cutlass.range_constexpr(2):
                    half_base = chunk_base + Int32(half * _WMMA_M)
                    if half_base + Int32(_WMMA_M) <= seq_len:
                        gK = gK_tiles[chunk * Int32(2) + Int32(half), None, None]
                        cute.copy(
                            tiled_cp, thr_cp.partition_S(gK), thr_cp.partition_D(sA)
                        )
                        cute.arch.cp_async_commit_group()
                        cute.arch.cp_async_wait_group(0)
                    else:
                        # Bounds-checked load on partial tail tile
                        idx = tid
                        while idx < Int32(_WMMA_M * DSA_HEAD_DIM):
                            r_loc = idx // Int32(DSA_HEAD_DIM)
                            c_loc = idx - r_loc * Int32(DSA_HEAD_DIM)
                            g_row = half_base + r_loc
                            val = BFloat16(0.0)
                            if g_row < seq_len:
                                val = gK_rows[g_row, c_loc]
                            sA[r_loc, c_loc] = val
                            idx = idx + Int32(128)
                    cute.arch.sync_threads()

                    acc.fill(0.0)
                    for kb in cutlass.range_constexpr(DSA_HEAD_DIM // _WMMA_K):
                        cute.autovec_copy(tCsA[None, None, kb], rA)
                        cute.autovec_copy(tCsB[None, None, kb], rB)
                        cute.gemm(tiled_mma, acc, rA, rB, acc)

                    sum_r0 = Float32(0.0)
                    sum_r1 = Float32(0.0)
                    for nb in cutlass.range_constexpr(8):
                        for v0 in cutlass.range_constexpr(2):
                            _, h0 = idC[(v0, 0), 0, nb]
                            _, h1 = idC[(v0, 1), 0, nb]
                            w0 = s_w[h0]
                            d0 = _fmax_f32(acc[(v0, 0), 0, nb], Float32(0.0))
                            d1 = _fmax_f32(acc[(v0, 1), 0, nb], Float32(0.0))
                            sum_r0 = sum_r0 + d0 * w0
                            sum_r1 = sum_r1 + d1 * s_w[h1]

                    sum_r0 = sum_r0 + _shfl_bfly_f32(sum_r0, 1)
                    sum_r0 = sum_r0 + _shfl_bfly_f32(sum_r0, 2)
                    sum_r1 = sum_r1 + _shfl_bfly_f32(sum_r1, 1)
                    sum_r1 = sum_r1 + _shfl_bfly_f32(sum_r1, 2)

                    row0, _ = idC[(0, 0), 0, 0]
                    row1, _ = idC[(0, 1), 0, 0]
                    if (lane & Int32(3)) == Int32(0):
                        s_win_s[half * _WMMA_M + row0] = sum_r0
                        s_win_s[half * _WMMA_M + row1] = sum_r1
                    cute.arch.sync_threads()

                kv_idx = chunk_base + tid
                cand_score = s_win_s[tid]
                cand_id = kv_idx
                if kv_idx < ks_val or kv_idx >= ke_val:
                    cand_score = Float32(_NEG_INF_SCORE)
                    cand_id = Int32(-1)

                cand_k = coop.ThreadData(2)
                cand_k[0] = run_k64
                cand_k[1] = _pack_score_idx_u64(cand_score, cand_id)

                sel_k = coop.topk_max_keys(
                    block, cand_k, k=DSA_TOPK, temp_storage=scratch
                )
                if tid < Int32(64):
                    s_run_k[tid * Int32(2)] = sel_k[0]
                    s_run_k[tid * Int32(2) + Int32(1)] = sel_k[1]
                cute.arch.sync_threads()
                run_k64 = s_run_k[tid]
                cute.arch.sync_threads()
                chunk = chunk + Int32(1)

            fin_k = coop.ThreadData(1)
            fin_k[0] = run_k64
            ord_k = coop.radix_sort_keys(
                block, fin_k, descending=True, temp_storage=scratch
            )
            sub_off = Int32(0)
            if cutlass.const_expr(self.has_bounds):
                if subtract_ks != Int32(0):
                    sub_off = ks_val
            out_s, out_i = _unpack_score_idx_u64(ord_k[0], sub_off)
            out_row = q_id.to(Int64) * num_splits.to(Int64) + split_id.to(Int64)
            gOutI = cute.make_tensor(
                out_idx_ptr + out_row * Int64(DSA_TOPK),
                cute.make_layout((DSA_TOPK,)),
            )
            gOutV = cute.make_tensor(
                out_val_ptr + out_row * Int64(DSA_TOPK),
                cute.make_layout((DSA_TOPK,)),
            )
            gOutI[tid] = out_i
            gOutV[tid] = out_s

    @cute.struct
    class _TcIdxShared:
        mbar: cutlass.Int64
        tmem_addr: cutlass.Int32

    class Tcgen05TmemCoopIndexerKernel:
        """SM10x `tcgen05.mma` + `TMEM` + `cuda.coop.cutlass` DSA indexer."""

        def __init__(self, has_bounds: bool) -> None:
            self.has_bounds = has_bounds

        @cute.jit
        def __call__(
            self,
            q_ptr: cute.Pointer,
            w_ptr: cute.Pointer,
            k_ptr: cute.Pointer,
            ks_ptr: cute.Pointer,
            ke_ptr: cute.Pointer,
            out_idx_ptr: cute.Pointer,
            out_val_ptr: cute.Pointer,
            num_q: Int32,
            seq_len: Int32,
            num_splits: Int32,
            wins_per_split: Int32,
            subtract_ks: Int32,
            stream: CUstream,
        ):
            self.kernel(
                q_ptr,
                w_ptr,
                k_ptr,
                ks_ptr,
                ke_ptr,
                out_idx_ptr,
                out_val_ptr,
                seq_len,
                num_splits,
                wins_per_split,
                subtract_ks,
            ).launch(grid=(num_q, num_splits, 1), block=128, stream=stream)

        @cute.kernel
        def kernel(
            self,
            q_ptr: cute.Pointer,
            w_ptr: cute.Pointer,
            k_ptr: cute.Pointer,
            ks_ptr: cute.Pointer,
            ke_ptr: cute.Pointer,
            out_idx_ptr: cute.Pointer,
            out_val_ptr: cute.Pointer,
            seq_len: Int32,
            num_splits: Int32,
            wins_per_split: Int32,
            subtract_ks: Int32,
        ):
            q_id, split_id, _ = cute.arch.block_idx()
            tid, _, _ = cute.arch.thread_idx()
            warp_id = cute.arch.make_warp_uniform(cute.arch.warp_idx())

            block = coop.this_block()
            scratch = coop.TempStorage(alignment=16, auto_sync=True)
            s_run_k = coop.TempStorage().reserve(128, Uint64, alignment=16)
            s_w = coop.TempStorage().reserve(DSA_NUM_HEADS, Float32, alignment=16)

            mma = cute.make_tiled_mma(
                tcgen05.MmaF16BF16Op(
                    BFloat16,
                    Float32,
                    (128, DSA_NUM_HEADS, 16),
                    tcgen05.CtaGroup.ONE,
                    tcgen05.OperandSource.SMEM,
                    cute.nvgpu.OperandMajorMode.K,
                    cute.nvgpu.OperandMajorMode.K,
                )
            )
            sA_lay = sm100_utils.make_smem_layout(
                cute.nvgpu.OperandMajorMode.K, (128, DSA_HEAD_DIM), BFloat16, 2
            )
            sB_lay = sm100_utils.make_smem_layout(
                cute.nvgpu.OperandMajorMode.K,
                (DSA_NUM_HEADS, DSA_HEAD_DIM),
                BFloat16,
                1,
            )
            smem = cutlass.memory.SmemAllocator()
            st = smem.allocate(_TcIdxShared)
            sA = smem.allocate_tensor(BFloat16, sA_lay.outer, 128, sA_lay.inner)
            sB = smem.allocate_tensor(BFloat16, sB_lay.outer, 128, sB_lay.inner)

            fragA = mma.make_fragment_A(mma.get_slice(0).partition_A(sA))
            fragB = mma.make_fragment_B(mma.get_slice(0).partition_B(sB))
            acc_frag = mma.make_fragment_C(mma.partition_shape_C((128, DSA_NUM_HEADS)))

            tmem = cutlass.memory.TmemAllocator(
                st.tmem_addr.ptr,
                barrier_for_retrieve=pipeline.NamedBarrier(1, 128),
            )
            tmem.allocate(DSA_NUM_HEADS)
            if warp_id == 0:
                with cute.arch.elect_one():
                    cute.arch.mbarrier_init(st.mbar.ptr, 1)
            cute.arch.mbarrier_init_fence()
            tmem.wait_for_alloc()
            tptr = tmem.retrieve_ptr(Float32)
            acc = cute.make_tensor(tptr, acc_frag.layout)
            tmem.relinquish_alloc_permit()

            load_copy = tcgen05.make_tmem_copy(
                cute.make_copy_atom(
                    tcgen05.Ld32x32bOp(tcgen05.Repetition.x64), Float32
                ),
                acc[(None, None), 0, 0],
            )
            tmem_src = load_copy.get_slice(tid).partition_S(acc[(None, None), 0, 0])
            c_coords = mma.get_slice(0).partition_C(
                cute.make_identity_tensor((128, DSA_NUM_HEADS))
            )
            dst_coords = load_copy.get_slice(tid).partition_D(
                c_coords[(None, None), 0, 0]
            )
            regs = cute.make_rmem_tensor(dst_coords.shape, Float32)

            cp_atom = cute.make_copy_atom(
                cpasync.CopyG2SOp(cute.nvgpu.LoadCacheMode.GLOBAL),
                BFloat16,
                num_bits_per_copy=128,
            )
            tiled_cp = cute.make_tiled_copy_tv(
                cp_atom,
                cute.make_layout((8, 16), stride=(16, 1)),
                cute.make_layout((1, 8), stride=(8, 1)),
            )
            thr_cp = tiled_cp.get_slice(tid)

            gQ_all = cute.make_tensor(
                q_ptr,
                cute.make_layout(
                    (1048576, DSA_NUM_HEADS, DSA_HEAD_DIM),
                    stride=(DSA_NUM_HEADS * DSA_HEAD_DIM, DSA_HEAD_DIM, 1),
                ),
            )
            gK_all = cute.make_tensor(
                k_ptr,
                cute.make_layout(
                    (1048576, 128, DSA_HEAD_DIM),
                    stride=(128 * DSA_HEAD_DIM, DSA_HEAD_DIM, 1),
                ),
            )
            gK_rows = cute.make_tensor(
                k_ptr,
                cute.make_layout((134217728, DSA_HEAD_DIM), stride=(DSA_HEAD_DIM, 1)),
            )
            gQ = gQ_all[q_id, None, None]
            gW = cute.make_tensor(
                w_ptr + q_id.to(Int64) * Int64(DSA_NUM_HEADS),
                cute.make_layout((DSA_NUM_HEADS,)),
            )
            cute.copy(
                tiled_cp,
                thr_cp.partition_S(gQ),
                thr_cp.partition_D(sB[None, None, 0]),
            )
            if tid < DSA_NUM_HEADS:
                s_w[tid] = gW[tid]
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()

            ks_val = Int32(0)
            ke_val = seq_len
            if cutlass.const_expr(self.has_bounds):
                gKs = cute.make_tensor(ks_ptr, cute.make_layout((1048576,)))
                gKe = cute.make_tensor(ke_ptr, cute.make_layout((1048576,)))
                ks_val = gKs[q_id]
                ke_raw = gKe[q_id]
                ke_val = ke_raw if ke_raw < seq_len else seq_len

            total_wins = (seq_len + Int32(127)) // Int32(128)
            win_start = split_id * wins_per_split
            win_end_cand = win_start + wins_per_split
            win_end = win_end_cand if win_end_cand < total_wins else total_wins

            run_k64 = Uint64(0)
            phase = Int32(0)

            win = win_start
            while win < win_end:
                win_base = win * Int32(128)
                if win_base + Int32(128) <= seq_len:
                    gKw = gK_all[win, None, None]
                    cute.copy(
                        tiled_cp,
                        thr_cp.partition_S(gKw),
                        thr_cp.partition_D(sA[None, None, 0]),
                    )
                    cute.arch.cp_async_commit_group()
                    cute.arch.cp_async_wait_group(0)
                else:
                    idx = tid
                    while idx < Int32(128 * DSA_HEAD_DIM):
                        r_loc = idx // Int32(DSA_HEAD_DIM)
                        c_loc = idx - r_loc * Int32(DSA_HEAD_DIM)
                        g_row = win_base + r_loc
                        val = BFloat16(0.0)
                        if g_row < seq_len:
                            val = gK_rows[g_row, c_loc]
                        sA[r_loc, c_loc, 0] = val
                        idx = idx + Int32(128)

                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.sync_threads()

                if warp_id == 0:
                    mma.set(tcgen05.Field.ACCUMULATE, False)
                    for kb in cutlass.range_constexpr(DSA_HEAD_DIM // 16):
                        if kb > 0:
                            mma.set(tcgen05.Field.ACCUMULATE, True)
                        cute.gemm(
                            mma,
                            acc,
                            fragA[None, None, kb, 0],
                            fragB[None, None, kb, 0],
                            acc,
                        )
                    with cute.arch.elect_one():
                        tcgen05.commit(st.mbar.ptr)
                cute.arch.mbarrier_wait(st.mbar.ptr, phase)
                phase = phase ^ Int32(1)

                cute.copy(load_copy, tmem_src, regs)
                score = Float32(0.0)
                for h_it in cutlass.range_constexpr(DSA_NUM_HEADS):
                    _, h_col = dst_coords[h_it]
                    d_val = _fmax_f32(regs[h_it], Float32(0.0))
                    score = score + d_val * s_w[h_col]
                cute.arch.fence_view_async_tmem_load()

                kv_idx = win_base + tid
                cand_id = kv_idx
                if kv_idx < ks_val or kv_idx >= ke_val:
                    score = Float32(_NEG_INF_SCORE)
                    cand_id = Int32(-1)

                cand_k = coop.ThreadData(2)
                cand_k[0] = run_k64
                cand_k[1] = _pack_score_idx_u64(score, cand_id)

                sel_k = coop.topk_max_keys(
                    block, cand_k, k=DSA_TOPK, temp_storage=scratch
                )
                if tid < Int32(64):
                    s_run_k[tid * Int32(2)] = sel_k[0]
                    s_run_k[tid * Int32(2) + Int32(1)] = sel_k[1]
                cute.arch.sync_threads()
                run_k64 = s_run_k[tid]
                cute.arch.sync_threads()
                win = win + Int32(1)

            fin_k = coop.ThreadData(1)
            fin_k[0] = run_k64
            ord_k = coop.radix_sort_keys(
                block, fin_k, descending=True, temp_storage=scratch
            )
            sub_off = Int32(0)
            if cutlass.const_expr(self.has_bounds):
                if subtract_ks != Int32(0):
                    sub_off = ks_val
            out_s, out_i = _unpack_score_idx_u64(ord_k[0], sub_off)
            out_row = q_id.to(Int64) * num_splits.to(Int64) + split_id.to(Int64)
            gOutI = cute.make_tensor(
                out_idx_ptr + out_row * Int64(DSA_TOPK),
                cute.make_layout((DSA_TOPK,)),
            )
            gOutV = cute.make_tensor(
                out_val_ptr + out_row * Int64(DSA_TOPK),
                cute.make_layout((DSA_TOPK,)),
            )
            gOutI[tid] = out_i
            gOutV[tid] = out_s
            tmem.free(tptr)

    class CoopSplitKvMergeKernel:
        """Stage-2 Split-`S_kv` merge via packed 64-bit `topk_max_keys`."""

        @cute.jit
        def __call__(
            self,
            part_idx_ptr: cute.Pointer,
            part_val_ptr: cute.Pointer,
            ks_ptr: cute.Pointer,
            out_idx_ptr: cute.Pointer,
            out_val_ptr: cute.Pointer,
            num_q: Int32,
            num_splits: Int32,
            subtract_ks: Int32,
            stream: CUstream,
        ):
            self.kernel(
                part_idx_ptr,
                part_val_ptr,
                ks_ptr,
                out_idx_ptr,
                out_val_ptr,
                num_splits,
                subtract_ks,
            ).launch(grid=(num_q, 1, 1), block=128, stream=stream)

        @cute.kernel
        def kernel(
            self,
            part_idx_ptr: cute.Pointer,
            part_val_ptr: cute.Pointer,
            ks_ptr: cute.Pointer,
            out_idx_ptr: cute.Pointer,
            out_val_ptr: cute.Pointer,
            num_splits: Int32,
            subtract_ks: Int32,
        ):
            q_id, _, _ = cute.arch.block_idx()
            tid, _, _ = cute.arch.thread_idx()

            block = coop.this_block()
            scratch = coop.TempStorage(alignment=16, auto_sync=True)
            s_run_k = coop.TempStorage().reserve(128, Uint64, alignment=16)

            base_split = q_id.to(Int64) * num_splits.to(Int64)
            gPartI0 = cute.make_tensor(
                part_idx_ptr + base_split * Int64(DSA_TOPK),
                cute.make_layout((DSA_TOPK,)),
            )
            gPartV0 = cute.make_tensor(
                part_val_ptr + base_split * Int64(DSA_TOPK),
                cute.make_layout((DSA_TOPK,)),
            )
            run_k64 = _pack_score_idx_u64(gPartV0[tid], gPartI0[tid])

            sp = Int32(1)
            while sp < num_splits:
                sp_off = (base_split + sp.to(Int64)) * Int64(DSA_TOPK)
                gPartI = cute.make_tensor(
                    part_idx_ptr + sp_off, cute.make_layout((DSA_TOPK,))
                )
                gPartV = cute.make_tensor(
                    part_val_ptr + sp_off, cute.make_layout((DSA_TOPK,))
                )
                cand_k = coop.ThreadData(2)
                cand_k[0] = run_k64
                cand_k[1] = _pack_score_idx_u64(gPartV[tid], gPartI[tid])

                sel_k = coop.topk_max_keys(
                    block, cand_k, k=DSA_TOPK, temp_storage=scratch
                )
                if tid < Int32(64):
                    s_run_k[tid * Int32(2)] = sel_k[0]
                    s_run_k[tid * Int32(2) + Int32(1)] = sel_k[1]
                cute.arch.sync_threads()
                run_k64 = s_run_k[tid]
                cute.arch.sync_threads()
                sp = sp + Int32(1)

            fin_k = coop.ThreadData(1)
            fin_k[0] = run_k64
            ord_k = coop.radix_sort_keys(
                block, fin_k, descending=True, temp_storage=scratch
            )
            sub_off = Int32(0)
            if subtract_ks != Int32(0):
                gKs = cute.make_tensor(ks_ptr, cute.make_layout((1048576,)))
                sub_off = gKs[q_id]
            out_s, out_i = _unpack_score_idx_u64(ord_k[0], sub_off)
            gOutI = cute.make_tensor(
                out_idx_ptr + q_id.to(Int64) * Int64(DSA_TOPK),
                cute.make_layout((DSA_TOPK,)),
            )
            gOutV = cute.make_tensor(
                out_val_ptr + q_id.to(Int64) * Int64(DSA_TOPK),
                cute.make_layout((DSA_TOPK,)),
            )
            gOutI[tid] = out_i
            gOutV[tid] = out_s

    @cache
    def _compile_indexer(dev_idx: int, use_tcgen05: bool, has_bounds: bool):
        dev = torch.device("cuda", dev_idx)
        opts = _compile_options_for_device(dev)
        inst = (
            Tcgen05TmemCoopIndexerKernel(has_bounds)
            if use_tcgen05
            else WarpMmaCoopIndexerKernel(has_bounds)
        )
        with torch.cuda.device(dev_idx):
            return cute.compile(
                inst,
                make_ptr(BFloat16, 0, _GMEM, assumed_align=16),
                make_ptr(Float32, 0, _GMEM, assumed_align=16),
                make_ptr(BFloat16, 0, _GMEM, assumed_align=16),
                make_ptr(Int32, 0, _GMEM, assumed_align=4),
                make_ptr(Int32, 0, _GMEM, assumed_align=4),
                make_ptr(Int32, 0, _GMEM, assumed_align=16),
                make_ptr(Float32, 0, _GMEM, assumed_align=16),
                Int32(16),
                Int32(2048),
                Int32(1),
                Int32(16),
                Int32(0),
                CUstream(0),
                options=opts,
            )

    @cache
    def _compile_split_merge(dev_idx: int):
        dev = torch.device("cuda", dev_idx)
        opts = _compile_options_for_device(dev)
        inst = CoopSplitKvMergeKernel()
        with torch.cuda.device(dev_idx):
            return cute.compile(
                inst,
                make_ptr(Int32, 0, _GMEM, assumed_align=16),
                make_ptr(Float32, 0, _GMEM, assumed_align=16),
                make_ptr(Int32, 0, _GMEM, assumed_align=4),
                make_ptr(Int32, 0, _GMEM, assumed_align=16),
                make_ptr(Float32, 0, _GMEM, assumed_align=16),
                Int32(16),
                Int32(4),
                Int32(0),
                CUstream(0),
                options=opts,
            )


def _get_split_workspace(
    device: torch.device,
    rows_needed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    cap = max(rows_needed, SPLIT_KV_MAX_QUERIES * SPLIT_KV_MAX_SPLITS)
    if torch.cuda.is_current_stream_capturing():
        return (
            torch.empty((cap, DSA_TOPK), device=device, dtype=torch.int32),
            torch.empty((cap, DSA_TOPK), device=device, dtype=torch.float32),
        )
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    stream_id = int(torch.cuda.current_stream(device).cuda_stream)
    cached = _SPLIT_WORKSPACE_CACHE.get((dev_idx, stream_id))
    if cached is None or cached[0].shape[0] < cap:
        part_idx = torch.empty((cap, DSA_TOPK), device=device, dtype=torch.int32)
        part_val = torch.empty((cap, DSA_TOPK), device=device, dtype=torch.float32)
        cached = (part_idx, part_val)
        _SPLIT_WORKSPACE_CACHE[(dev_idx, stream_id)] = cached
    return cached


def _get_dummy_scores_workspace(
    device: torch.device,
    rows_needed: int,
) -> torch.Tensor:
    """Dedicated dummy score buffer for `out_scores=None` that never aliases
    `_SPLIT_WORKSPACE_CACHE` during 2-stage Split-`S_kv` merge.
    """
    cap = max(rows_needed, 64)
    if torch.cuda.is_current_stream_capturing():
        return torch.empty((cap, DSA_TOPK), device=device, dtype=torch.float32)
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    stream_id = int(torch.cuda.current_stream(device).cuda_stream)
    cached = _DUMMY_SCORES_CACHE.get((dev_idx, stream_id))
    if cached is None or cached.shape[0] < cap:
        cached = torch.empty((cap, DSA_TOPK), device=device, dtype=torch.float32)
        _DUMMY_SCORES_CACHE[(dev_idx, stream_id)] = cached
    return cached


def fused_dsa_lightning_indexer_coop(
    q: torch.Tensor,
    weights: torch.Tensor,
    k: torch.Tensor,
    *,
    cu_seqlen_ks: torch.Tensor | None = None,
    cu_seqlen_ke: torch.Tensor | None = None,
    out_indices: torch.Tensor | None = None,
    out_scores: torch.Tensor | None = None,
    num_splits: int | None = None,
    relative_indices: bool = False,
    force_warp_mma: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run fused Tensor Core (`tcgen05` TMEM / `WarpMMA`) + `coop` DSA indexer.

    Automatically dispatches to 2-stage Split-`S_kv` when `num_q <= 16` and
    `seq_len >= 4096` (unless `num_splits` is explicitly specified).
    When `relative_indices=True` and `cu_seqlen_ks` is provided, valid selected
    indices are returned relative to `cu_seqlen_ks[q]` (`[0, ke - ks)`), while
    unfilled tail entries remain `-1`.
    """
    if not _validate_dsa_tensors(q, weights, k, DSA_TOPK):
        raise ValueError(
            "fused_dsa_lightning_indexer_coop requires contiguous 16B-aligned CUDA "
            f"bfloat16 q [M_q, {DSA_NUM_HEADS}, {DSA_HEAD_DIM}], float32 weights "
            f"[M_q, {DSA_NUM_HEADS}], and bfloat16 k [S_kv, {DSA_HEAD_DIM}] with "
            "cuda-coop-cutlass available."
        )

    num_q = int(q.shape[0])
    seq_len = int(k.shape[0])
    dev = q.device
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()

    if out_indices is None:
        out_idx = torch.empty((num_q, DSA_TOPK), device=dev, dtype=torch.int32)
    else:
        if (
            out_indices.device != dev
            or out_indices.shape != (num_q, DSA_TOPK)
            or out_indices.dtype != torch.int32
            or not out_indices.is_contiguous()
            or (out_indices.data_ptr() % 16) != 0
        ):
            raise ValueError(
                "out_indices must be contiguous 16B-aligned int32 "
                f"({num_q}, {DSA_TOPK}) on {dev}"
            )
        out_idx = out_indices

    if out_scores is None:
        score_ws = _get_dummy_scores_workspace(dev, max(num_q, 1))
        out_val = score_ws[:num_q]
    else:
        if (
            out_scores.device != dev
            or out_scores.shape != (num_q, DSA_TOPK)
            or out_scores.dtype != torch.float32
            or not out_scores.is_contiguous()
            or (out_scores.data_ptr() % 16) != 0
        ):
            raise ValueError(
                "out_scores must be contiguous 16B-aligned float32 "
                f"({num_q}, {DSA_TOPK}) on {dev}"
            )
        out_val = out_scores

    if num_q == 0 or seq_len == 0:
        out_idx.fill_(-1)
        out_val.fill_(_NEG_INF_SCORE)
        return out_idx, out_val

    has_bounds = cu_seqlen_ks is not None or cu_seqlen_ke is not None
    if has_bounds:
        if cu_seqlen_ks is None or cu_seqlen_ke is None:
            raise ValueError(
                "cu_seqlen_ks and cu_seqlen_ke must both be provided together"
            )
        if (
            cu_seqlen_ks.device != dev
            or cu_seqlen_ke.device != dev
            or cu_seqlen_ks.shape != (num_q,)
            or cu_seqlen_ke.shape != (num_q,)
            or cu_seqlen_ks.dtype != torch.int32
            or cu_seqlen_ke.dtype != torch.int32
            or not cu_seqlen_ks.is_contiguous()
            or not cu_seqlen_ke.is_contiguous()
        ):
            raise ValueError(
                f"cu_seqlen_ks/ke must be contiguous int32 ({num_q},) tensors on {dev}"
            )
        ks_ptr_addr = cu_seqlen_ks.data_ptr()
        ke_ptr_addr = cu_seqlen_ke.data_ptr()
    else:
        ks_ptr_addr = out_idx.data_ptr()
        ke_ptr_addr = out_idx.data_ptr()

    subtract_ks_flag = 1 if (relative_indices and has_bounds) else 0

    splits = (
        select_dsa_num_splits(num_q, seq_len)
        if num_splits is None
        else max(1, int(num_splits))
    )
    total_wins = _ceil_div(seq_len, 128)
    if total_wins <= 1:
        splits = 1
    elif splits > total_wins:
        splits = total_wins
    wins_per_split = _ceil_div(total_wins, splits)

    use_tcgen05 = _has_tcgen05_tmem(dev) and not force_warp_mma
    fn_stage1 = _compile_indexer(dev_idx, use_tcgen05, has_bounds)
    stream = CUstream(torch.cuda.current_stream(dev).cuda_stream)

    if splits == 1:
        fn_stage1(
            make_ptr(BFloat16, q.data_ptr(), _GMEM, assumed_align=16),
            make_ptr(Float32, weights.data_ptr(), _GMEM, assumed_align=16),
            make_ptr(BFloat16, k.data_ptr(), _GMEM, assumed_align=16),
            make_ptr(Int32, ks_ptr_addr, _GMEM, assumed_align=4),
            make_ptr(Int32, ke_ptr_addr, _GMEM, assumed_align=4),
            make_ptr(Int32, out_idx.data_ptr(), _GMEM, assumed_align=16),
            make_ptr(Float32, out_val.data_ptr(), _GMEM, assumed_align=16),
            Int32(num_q),
            Int32(seq_len),
            Int32(1),
            Int32(wins_per_split),
            Int32(subtract_ks_flag),
            stream,
        )
        return out_idx, out_val

    part_idx, part_val = _get_split_workspace(dev, num_q * splits)
    fn_merge = _compile_split_merge(dev_idx)
    fn_stage1(
        make_ptr(BFloat16, q.data_ptr(), _GMEM, assumed_align=16),
        make_ptr(Float32, weights.data_ptr(), _GMEM, assumed_align=16),
        make_ptr(BFloat16, k.data_ptr(), _GMEM, assumed_align=16),
        make_ptr(Int32, ks_ptr_addr, _GMEM, assumed_align=4),
        make_ptr(Int32, ke_ptr_addr, _GMEM, assumed_align=4),
        make_ptr(Int32, part_idx.data_ptr(), _GMEM, assumed_align=16),
        make_ptr(Float32, part_val.data_ptr(), _GMEM, assumed_align=16),
        Int32(num_q),
        Int32(seq_len),
        Int32(splits),
        Int32(wins_per_split),
        Int32(0),
        stream,
    )
    fn_merge(
        make_ptr(Int32, part_idx.data_ptr(), _GMEM, assumed_align=16),
        make_ptr(Float32, part_val.data_ptr(), _GMEM, assumed_align=16),
        make_ptr(Int32, ks_ptr_addr, _GMEM, assumed_align=4),
        make_ptr(Int32, out_idx.data_ptr(), _GMEM, assumed_align=16),
        make_ptr(Float32, out_val.data_ptr(), _GMEM, assumed_align=16),
        Int32(num_q),
        Int32(splits),
        Int32(subtract_ks_flag),
        stream,
    )
    return out_idx, out_val
