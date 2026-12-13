# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# CuTe DSL kernels distinguish compile-time `if const_expr(...)` from dynamic
# SCF `if` and evaluate `and` eagerly around side-effecting atomics/smem loads.
# ruff: noqa: SIM102
"""Fused in-place Top-K and Top-P logit masking using CUTLASS CuTe DSL and
`cuda.coop.cutlass` block-wide CUB primitives.

Algorithm overview (1 CTA of 512 threads x 8 items = 4096-item tile per row,
zero HBM workspace buffers):
- Maps valid IEEE-754 float32 logits (`x > -inf`, non-NaN, normalizing
  `-0.0 -> +0.0`) through an exact order-preserving bijection to `uint32`.
- Top-K (and Stage 0 of joint Top-K + Top-P) executes without a separate max
  pre-pass: threads stream the row with 128-bit (`float4`) loads into a 12-bit
  (`4096`-bin) shared-memory radix histogram using warp-peer aggregation
  (`match.any.sync.b32` + `popc`), then scan bin counts via `coop.load` and
  `coop.exclusive_sum`.
- Standalone Top-P streams a 2x-unrolled 128-bit bounds pass (`coop.reduce` /
  `coop.sum`) to obtain `row_max` and `[u_min, u_max]`, using
  `clz(u_max ^ u_min)` so its 12-bit (`4096`-bin) weighted radix stages start
  at the highest differing bit rather than wasting bins on shared exponent bits.
- Whenever a 12-bit stage narrows the active boundary bucket to `<= 4096`
  candidates (Stage 0 on both Zipfian and Gaussian distributions up to
  `vocab_size = 262,144`), candidates are gathered from L2 and sorted in
  registers via a single `coop.radix_sort_keys` site (fusing joint Top-K + Top-P
  directly in registers via `coop.exclusive_sum` when bins `0..b0` contain
  `<= 4096` items).
- A coalesced 128-bit (`float4`) writeback pass masks rejected tokens in-place,
  skipping stores to 16-byte sectors whose bits are unchanged.
"""

from __future__ import annotations

from functools import cache

import torch

from vllm import envs
from vllm.logger import init_logger
from vllm.triton_utils import HAS_TRITON
from vllm.utils.import_utils import has_cuda_coop_cutlass

logger = init_logger(__name__)

_BLOCK_THREADS = 512
_ITEMS_PER_THREAD = 8
_TILE_ITEMS = _BLOCK_THREADS * _ITEMS_PER_THREAD  # 4096
_STAGE_BITS = 12  # 2^12 == 4096 == _TILE_ITEMS (12 + 12 + 8 = 32 bits)
_RCP_LN2 = 1.4426950408889634

_COMPILE_DISABLED = False


def can_use_topk_topp_cutedsl(logits: torch.Tensor | None = None) -> bool:
    """Return True if the `cuda.coop.cutlass` Top-K/Top-P kernel is enabled,
    supported by the active toolchain, and compatible with `logits`.
    """
    if _COMPILE_DISABLED or not envs.VLLM_USE_COOP_CUTLASS_TOPK_TOPP:
        return False
    if not has_cuda_coop_cutlass():
        return False
    if logits is None:
        return True
    if not (logits.is_cuda and logits.ndim == 2 and logits.dtype == torch.float32):
        return False
    min_batch = envs.VLLM_COOP_CUTLASS_TOPK_TOPP_MIN_BATCH if HAS_TRITON else 1
    return int(logits.shape[0]) >= min_batch


if has_cuda_coop_cutlass():
    import inspect

    import cuda.coop.cutlass as coop
    import cutlass
    import cutlass.cute as cute
    from cuda.bindings.driver import CUstream
    from cutlass import Float32, Int32, Int64, Uint32, Uint64
    from cutlass._mlir.dialects import llvm
    from cutlass.cute.runtime import make_ptr
    from cutlass.cutlass_dsl import T, dsl_user_op

    _GMEM_SPACE = (
        cutlass.AddressSpace.gmem
        if hasattr(cutlass, "AddressSpace")
        else cute.AddressSpace.gmem
    )

    @cache
    def _has_usable_tvm_ffi() -> bool:
        """Return True iff `apache-tvm-ffi` is installed and ABI-compatible
        with the active `nvidia-cutlass-dsl` TVM-FFI provider.
        """
        try:
            import tvm_ffi.utils.kwargs_wrapper as kw

            sig = inspect.signature(kw.make_kwargs_wrapper)
            return "map_dataclass_to_tuple" in sig.parameters
        except Exception:
            return False

    @dsl_user_op
    def _f32_to_u32_bits(x: Float32, *, loc=None, ip=None) -> Uint32:
        return Uint32(
            llvm.bitcast(Uint32.mlir_type, x.ir_value(loc=loc, ip=ip), loc=loc, ip=ip)
        )

    @dsl_user_op
    def _float_to_ordered_u32(x: Float32, *, loc=None, ip=None) -> Uint32:
        """Order-preserving float32 -> uint32 bijection (`-0.0` -> `+0.0`)."""
        out = llvm.inline_asm(
            T.i32(),
            [x.ir_value(loc=loc, ip=ip)],
            "{\n\t"
            ".reg .f32 %fnorm;\n\t"
            ".reg .b32 %raw, %mask;\n\t"
            "add.f32 %fnorm, $1, 0f00000000;\n\t"
            "mov.b32 %raw, %fnorm;\n\t"
            "shr.s32 %mask, %raw, 31;\n\t"
            "or.b32 %mask, %mask, 0x80000000;\n\t"
            "xor.b32 $0, %raw, %mask;\n\t"
            "}",
            "=r,f",
            has_side_effects=False,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
        return Uint32(out)

    @dsl_user_op
    def _ordered_u32_to_float(u: Uint32, *, loc=None, ip=None) -> Float32:
        """Inverse of `_float_to_ordered_u32`."""
        out = llvm.inline_asm(
            T.f32(),
            [u.ir_value(loc=loc, ip=ip)],
            "{\n\t"
            ".reg .b32 %inv, %mask, %raw;\n\t"
            "not.b32 %inv, $1;\n\t"
            "shr.s32 %mask, %inv, 31;\n\t"
            "or.b32 %mask, %mask, 0x80000000;\n\t"
            "xor.b32 %raw, $1, %mask;\n\t"
            "mov.b32 $0, %raw;\n\t"
            "}",
            "=f,r",
            has_side_effects=False,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
        return Float32(out)

    @dsl_user_op
    def _clz_u32(val: Uint32, *, loc=None, ip=None) -> Int32:
        out = llvm.inline_asm(
            T.i32(),
            [val.ir_value(loc=loc, ip=ip)],
            "clz.b32 $0, $1;",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
        return Int32(out)

    @dsl_user_op
    def _smem_atomic_add_u32(
        smem_addr: Int32, val: Uint32, *, loc=None, ip=None
    ) -> Uint32:
        out = llvm.inline_asm(
            T.i32(),
            [smem_addr.ir_value(loc=loc, ip=ip), val.ir_value(loc=loc, ip=ip)],
            "atom.shared.add.u32 $0, [$1], $2;",
            "=r,r,r",
            has_side_effects=True,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
        return Uint32(out)

    @dsl_user_op
    def _smem_warp_agg_atomic_add_u32(
        smem_addr: Int32, lane_id: Uint32, *, loc=None, ip=None
    ) -> None:
        """Aggregate equal `smem_addr` targets across active warp lanes using
        `match.any.sync.b32`, issuing one `atom.shared.add.u32` per unique bin.
        """
        llvm.inline_asm(
            None,
            [smem_addr.ir_value(loc=loc, ip=ip), lane_id.ir_value(loc=loc, ip=ip)],
            "{\n\t"
            ".reg .b32 %act, %peers, %cnt, %leader;\n\t"
            ".reg .pred %p;\n\t"
            "activemask.b32 %act;\n\t"
            "match.any.sync.b32 %peers, $0, %act;\n\t"
            "popc.b32 %cnt, %peers;\n\t"
            "bfind.u32 %leader, %peers;\n\t"
            "setp.eq.u32 %p, $1, %leader;\n\t"
            "@%p atom.shared.add.u32 %cnt, [$0], %cnt;\n\t"
            "}",
            "r,r",
            has_side_effects=True,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _smem_atomic_add_u64(
        smem_addr: Int32, val: Uint64, *, loc=None, ip=None
    ) -> Uint64:
        """Associative shared-memory 64-bit integer atomic add for deterministic
        Q22.42 fixed-point Top-P bin mass accumulation.
        """
        out = llvm.inline_asm(
            T.i64(),
            [smem_addr.ir_value(loc=loc, ip=ip), val.ir_value(loc=loc, ip=ip)],
            "atom.shared.add.u64 $0, [$1], $2;",
            "=l,r,l",
            has_side_effects=True,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
        return Uint64(out)

    @dsl_user_op
    def _f32_weight_to_fx42_u64(w: Float32, *, loc=None, ip=None) -> Uint64:
        """Convert normalized weight `w in [0.0, 1.0]` to Q22.42 fixed-point
        `uint64` (`round(w * 2^42)`, where `0f54800000 == 2^42`).
        """
        out = llvm.inline_asm(
            T.i64(),
            [w.ir_value(loc=loc, ip=ip)],
            "{\n\t"
            ".reg .f32 %scaled;\n\t"
            "mul.rn.f32 %scaled, $1, 0f54800000;\n\t"
            "cvt.rni.u64.f32 $0, %scaled;\n\t"
            "}",
            "=l,f",
            has_side_effects=False,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
        return Uint64(out)

    @dsl_user_op
    def _fx42_u64_to_f32(u: Uint64, *, loc=None, ip=None) -> Float32:
        """Convert Q22.42 fixed-point `uint64` back to `float32` (`u * 2^-42`,
        where `0f2A800000 == 2^-42`).
        """
        out = llvm.inline_asm(
            T.f32(),
            [u.ir_value(loc=loc, ip=ip)],
            "{\n\t"
            ".reg .f32 %uf;\n\t"
            "cvt.rn.f32.u64 %uf, $1;\n\t"
            "mul.rn.f32 $0, %uf, 0f2A800000;\n\t"
            "}",
            "=f,l",
            has_side_effects=False,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
        return Float32(out)

    @dsl_user_op
    def _gmem_load_f32(gmem_addr: Int64, *, loc=None, ip=None) -> Float32:
        out = llvm.inline_asm(
            T.f32(),
            [gmem_addr.ir_value(loc=loc, ip=ip)],
            "ld.global.f32 $0, [$1];",
            "=f,l",
            has_side_effects=False,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
        return Float32(out)

    @dsl_user_op
    def _gmem_store_f32(gmem_addr: Int64, val: Float32, *, loc=None, ip=None) -> None:
        llvm.inline_asm(
            None,
            [gmem_addr.ir_value(loc=loc, ip=ip), val.ir_value(loc=loc, ip=ip)],
            "st.global.f32 [$0], $1;",
            "l,f",
            has_side_effects=True,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _gmem_load_f32x4(
        gmem_addr: Int64, *, loc=None, ip=None
    ) -> tuple[Float32, Float32, Float32, Float32]:
        out = llvm.inline_asm(
            llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
            [gmem_addr.ir_value(loc=loc, ip=ip)],
            "ld.global.v4.f32 {$0, $1, $2, $3}, [$4];",
            "=f,=f,=f,=f,l",
            has_side_effects=False,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
        return (
            Float32(llvm.extractvalue(T.f32(), out, [0], loc=loc, ip=ip)),
            Float32(llvm.extractvalue(T.f32(), out, [1], loc=loc, ip=ip)),
            Float32(llvm.extractvalue(T.f32(), out, [2], loc=loc, ip=ip)),
            Float32(llvm.extractvalue(T.f32(), out, [3], loc=loc, ip=ip)),
        )

    @dsl_user_op
    def _gmem_store_f32x4(
        gmem_addr: Int64,
        v0: Float32,
        v1: Float32,
        v2: Float32,
        v3: Float32,
        *,
        loc=None,
        ip=None,
    ) -> None:
        llvm.inline_asm(
            None,
            [
                gmem_addr.ir_value(loc=loc, ip=ip),
                v0.ir_value(loc=loc, ip=ip),
                v1.ir_value(loc=loc, ip=ip),
                v2.ir_value(loc=loc, ip=ip),
                v3.ir_value(loc=loc, ip=ip),
            ],
            "st.global.v4.f32 [$0], {$1, $2, $3, $4};",
            "l,f,f,f,f",
            has_side_effects=True,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _ceil_div_f32_to_u32(
        num: Float32, den: Float32, *, loc=None, ip=None
    ) -> Uint32:
        out = llvm.inline_asm(
            T.i32(),
            [num.ir_value(loc=loc, ip=ip), den.ir_value(loc=loc, ip=ip)],
            "{\n\t"
            ".reg .f32 %q;\n\t"
            "div.rn.f32 %q, $1, $2;\n\t"
            "cvt.rpi.u32.f32 $0, %q;\n\t"
            "}",
            "=r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            loc=loc,
            ip=ip,
        )
        return Uint32(out)

    @cute.jit
    def _is_valid_raw(raw: Uint32) -> Int32:
        res = Int32(0)
        if ((raw & Uint32(0x7FFFFFFF)) <= Uint32(0x7F800000)) and (
            raw != Uint32(0xFF800000)
        ):
            res = Int32(1)
        return res

    @cute.jit
    def _is_nan_raw(raw: Uint32) -> Int32:
        res = Int32(0)
        if (raw & Uint32(0x7FFFFFFF)) > Uint32(0x7F800000):
            res = Int32(1)
        return res

    @cute.jit
    def _safe_exp_weight(
        x: Float32, row_max: Float32, row_max_is_posinf: Int32
    ) -> Float32:
        w = Float32(0.0)
        if row_max_is_posinf != Int32(0):
            if _f32_to_u32_bits(x) == Uint32(0x7F800000):
                w = Float32(1.0)
        else:
            diff = x - row_max
            if diff > Float32(-104.0):
                w = cute.math.exp2(diff * Float32(_RCP_LN2), fastmath=True)
        return w

    @cute.jit
    def _exact_equal_weight_ties(
        rem_piv: Float32, w_piv: Float32, c_bin: Uint32
    ) -> Uint32:
        ties = Uint32(1)
        if rem_piv <= Float32(0.0):
            ties = Uint32(1)
        elif w_piv <= Float32(0.0):
            ties = c_bin
        else:
            q = _ceil_div_f32_to_u32(rem_piv, w_piv)
            if q < Uint32(1):
                q = Uint32(1)
            if q > c_bin:
                q = c_bin
            if (q > Uint32(1)) and (Float32(q - Uint32(1)) * w_piv >= rem_piv):
                q = q - Uint32(1)
            if (q < c_bin) and (Float32(q) * w_piv < rem_piv):
                q = q + Uint32(1)
            ties = q
        return ties

    @cute.jit
    def _zero_smem_u32(s_u32: cute.Tensor, s_ctrl_u32: cute.Tensor, tid: Int32):
        cute.arch.sync_threads()
        for i in cutlass.range_constexpr(_ITEMS_PER_THREAD):
            s_u32[tid * _ITEMS_PER_THREAD + i] = Uint32(0)
        if tid < Int32(8):
            s_ctrl_u32[tid] = Uint32(0)
        cute.arch.sync_threads()

    @cute.jit
    def _zero_smem_u32_u64(
        s_u32: cute.Tensor,
        s_u64: cute.Tensor,
        s_ctrl_u32: cute.Tensor,
        tid: Int32,
    ):
        cute.arch.sync_threads()
        for i in cutlass.range_constexpr(_ITEMS_PER_THREAD):
            idx = tid * _ITEMS_PER_THREAD + i
            s_u32[idx] = Uint32(0)
            s_u64[idx] = Uint64(0)
        if tid < Int32(8):
            s_ctrl_u32[tid] = Uint32(0)
        cute.arch.sync_threads()

    @cute.jit
    def _scan_row_bounds(
        block,
        scratch,
        row_addr: Int64,
        n_vec: Int32,
        scalar_start: Int32,
        vocab_size: Int32,
        tid: Int32,
        s_ctrl_u32: cute.Tensor,
        s_ctrl_f32: cute.Tensor,
    ) -> tuple[Uint32, Uint32, Uint32, Int32, Float32, Uint32]:
        """2x-unrolled 128-bit bounds + online-softmax pre-pass for standalone
        Top-P. Returns `(u_min, u_max, total_valid, has_nan, total_mass,
        max_count)` so peaked rows where `max_count >= p * total_mass`
        (`top1_prob >= p`) can short-circuit immediately without histogram or
        radix-sort passes.
        """
        local_min_u = Uint32(0xFFFFFFFF)
        local_max_u = Uint32(0)
        local_valid = Uint32(0)
        local_nan = Uint32(0)
        local_posinf = Uint32(0)
        local_fin_max_u = Uint32(0)
        local_fin_max_f = Float32(-float("inf"))
        local_fin_max_cnt = Uint32(0)
        local_sum_exp = Float32(0.0)

        n_vec_pair = (n_vec // Int32(2)) * Int32(2)
        vec_idx = tid * Int32(2)
        while vec_idx < n_vec_pair:
            addr0 = row_addr + vec_idx.to(Int64) * Int64(16)
            a0, a1, a2, a3 = _gmem_load_f32x4(addr0)
            b0, b1, b2, b3 = _gmem_load_f32x4(addr0 + Int64(16))

            for idx8 in cutlass.range_constexpr(8):
                v = a0
                if cutlass.const_expr(idx8 == 1):
                    v = a1
                elif cutlass.const_expr(idx8 == 2):
                    v = a2
                elif cutlass.const_expr(idx8 == 3):
                    v = a3
                elif cutlass.const_expr(idx8 == 4):
                    v = b0
                elif cutlass.const_expr(idx8 == 5):
                    v = b1
                elif cutlass.const_expr(idx8 == 6):
                    v = b2
                elif cutlass.const_expr(idx8 == 7):
                    v = b3
                r = _f32_to_u32_bits(v)
                if _is_valid_raw(r) != Int32(0):
                    u = _float_to_ordered_u32(v)
                    if u < local_min_u:
                        local_min_u = u
                    if u > local_max_u:
                        local_max_u = u
                    local_valid = local_valid + Uint32(1)
                    if r == Uint32(0x7F800000):
                        local_posinf = local_posinf + Uint32(1)
                    else:
                        if u > local_fin_max_u:
                            if local_fin_max_cnt > Uint32(0):
                                diff = local_fin_max_f - v
                                scale = Float32(0.0)
                                if diff > Float32(-104.0):
                                    scale = cute.math.exp2(
                                        diff * Float32(_RCP_LN2), fastmath=True
                                    )
                                local_sum_exp = local_sum_exp * scale + Float32(1.0)
                            else:
                                local_sum_exp = Float32(1.0)
                            local_fin_max_u = u
                            local_fin_max_f = v
                            local_fin_max_cnt = Uint32(1)
                        elif u == local_fin_max_u:
                            local_sum_exp = local_sum_exp + Float32(1.0)
                            local_fin_max_cnt = local_fin_max_cnt + Uint32(1)
                        else:
                            diff = v - local_fin_max_f
                            if diff > Float32(-104.0):
                                local_sum_exp = local_sum_exp + cute.math.exp2(
                                    diff * Float32(_RCP_LN2), fastmath=True
                                )
                elif _is_nan_raw(r) != Int32(0):
                    local_nan = local_nan + Uint32(1)

            vec_idx = vec_idx + Int32(_BLOCK_THREADS * 2)

        rem_vec = n_vec_pair + tid
        if rem_vec < n_vec:
            addr_r = row_addr + rem_vec.to(Int64) * Int64(16)
            v0, v1, v2, v3 = _gmem_load_f32x4(addr_r)
            for lane_idx in cutlass.range_constexpr(4):
                v = v0
                if cutlass.const_expr(lane_idx == 1):
                    v = v1
                elif cutlass.const_expr(lane_idx == 2):
                    v = v2
                elif cutlass.const_expr(lane_idx == 3):
                    v = v3
                r = _f32_to_u32_bits(v)
                if _is_valid_raw(r) != Int32(0):
                    u = _float_to_ordered_u32(v)
                    if u < local_min_u:
                        local_min_u = u
                    if u > local_max_u:
                        local_max_u = u
                    local_valid = local_valid + Uint32(1)
                    if r == Uint32(0x7F800000):
                        local_posinf = local_posinf + Uint32(1)
                    else:
                        if u > local_fin_max_u:
                            if local_fin_max_cnt > Uint32(0):
                                diff = local_fin_max_f - v
                                scale = Float32(0.0)
                                if diff > Float32(-104.0):
                                    scale = cute.math.exp2(
                                        diff * Float32(_RCP_LN2), fastmath=True
                                    )
                                local_sum_exp = local_sum_exp * scale + Float32(1.0)
                            else:
                                local_sum_exp = Float32(1.0)
                            local_fin_max_u = u
                            local_fin_max_f = v
                            local_fin_max_cnt = Uint32(1)
                        elif u == local_fin_max_u:
                            local_sum_exp = local_sum_exp + Float32(1.0)
                            local_fin_max_cnt = local_fin_max_cnt + Uint32(1)
                        else:
                            diff = v - local_fin_max_f
                            if diff > Float32(-104.0):
                                local_sum_exp = local_sum_exp + cute.math.exp2(
                                    diff * Float32(_RCP_LN2), fastmath=True
                                )
                elif _is_nan_raw(r) != Int32(0):
                    local_nan = local_nan + Uint32(1)

        col = scalar_start + tid
        while col < vocab_size:
            v = _gmem_load_f32(row_addr + col.to(Int64) * Int64(4))
            r = _f32_to_u32_bits(v)
            if _is_valid_raw(r) != Int32(0):
                u = _float_to_ordered_u32(v)
                if u < local_min_u:
                    local_min_u = u
                if u > local_max_u:
                    local_max_u = u
                local_valid = local_valid + Uint32(1)
                if r == Uint32(0x7F800000):
                    local_posinf = local_posinf + Uint32(1)
                else:
                    if u > local_fin_max_u:
                        if local_fin_max_cnt > Uint32(0):
                            diff = local_fin_max_f - v
                            scale = Float32(0.0)
                            if diff > Float32(-104.0):
                                scale = cute.math.exp2(
                                    diff * Float32(_RCP_LN2), fastmath=True
                                )
                            local_sum_exp = local_sum_exp * scale + Float32(1.0)
                        else:
                            local_sum_exp = Float32(1.0)
                        local_fin_max_u = u
                        local_fin_max_f = v
                        local_fin_max_cnt = Uint32(1)
                    elif u == local_fin_max_u:
                        local_sum_exp = local_sum_exp + Float32(1.0)
                        local_fin_max_cnt = local_fin_max_cnt + Uint32(1)
                    else:
                        diff = v - local_fin_max_f
                        if diff > Float32(-104.0):
                            local_sum_exp = local_sum_exp + cute.math.exp2(
                                diff * Float32(_RCP_LN2), fastmath=True
                            )
            elif _is_nan_raw(r) != Int32(0):
                local_nan = local_nan + Uint32(1)
            col = col + Int32(_BLOCK_THREADS)

        cute.arch.sync_threads()
        min_red = coop.reduce(block, local_min_u, binary_op="min", temp_storage=scratch)
        max_red = coop.reduce(block, local_max_u, binary_op="max", temp_storage=scratch)
        val_red = coop.sum(block, local_valid, temp_storage=scratch)
        nan_red = coop.sum(block, local_nan, temp_storage=scratch)
        if tid == Int32(0):
            s_ctrl_u32[0] = min_red
            s_ctrl_u32[1] = max_red
            s_ctrl_u32[2] = val_red
            s_ctrl_u32[3] = nan_red
        cute.arch.sync_threads()

        u_max_glob = s_ctrl_u32[1]
        row_max_glob = _ordered_u32_to_float(u_max_glob)
        my_mass = Float32(0.0)
        my_max_cnt = Uint32(0)
        if s_ctrl_u32[2] > Uint32(0):
            if _f32_to_u32_bits(row_max_glob) == Uint32(0x7F800000):
                my_mass = Float32(local_posinf)
                my_max_cnt = local_posinf
            else:
                if local_fin_max_cnt > Uint32(0):
                    d_glob = local_fin_max_f - row_max_glob
                    if d_glob > Float32(-104.0):
                        my_mass = local_sum_exp * cute.math.exp2(
                            d_glob * Float32(_RCP_LN2), fastmath=True
                        )
                    if local_fin_max_u == u_max_glob:
                        my_max_cnt = local_fin_max_cnt

        tot_mass_red = coop.sum(block, my_mass, temp_storage=scratch)
        max_cnt_red = coop.sum(block, my_max_cnt, temp_storage=scratch)
        if tid == Int32(0):
            s_ctrl_f32[0] = tot_mass_red
            s_ctrl_u32[7] = max_cnt_red
        cute.arch.sync_threads()

        has_nan = Int32(0)
        if s_ctrl_u32[3] > Uint32(0):
            has_nan = Int32(1)
        return (
            s_ctrl_u32[0],
            u_max_glob,
            s_ctrl_u32[2],
            has_nan,
            s_ctrl_f32[0],
            s_ctrl_u32[7],
        )

    @cute.jit
    def _collect_candidates_to_smem(
        row_addr: Int64,
        n_vec: Int32,
        scalar_start: Int32,
        vocab_size: Int32,
        tid: Int32,
        s_u32: cute.Tensor,
        s_ctrl_u32: cute.Tensor,
        mode: Int32,
        collect_mask: Uint32,
        collect_val: Uint32,
        u_threshold: Uint32,
        ties_limit: Uint32,
    ):
        """Collect <= 4096 ordered-u32 candidates into `s_u32`:
        - `mode == 1`: `(u & collect_mask) == collect_val`
        - `mode == 2`: `u >= u_threshold`
        - `mode == 3`: `u > u_threshold` or (`u == u_threshold` up to `ties_limit`)
        """
        _zero_smem_u32(s_u32, s_ctrl_u32, tid)
        cnt_addr = (s_ctrl_u32.iterator + Int32(4)).toint()
        tie_addr = (s_ctrl_u32.iterator + Int32(5)).toint()

        vec_idx = tid
        while vec_idx < n_vec:
            addr = row_addr + vec_idx.to(Int64) * Int64(16)
            v0, v1, v2, v3 = _gmem_load_f32x4(addr)

            for lane_idx in cutlass.range_constexpr(4):
                v = v0
                if cutlass.const_expr(lane_idx == 1):
                    v = v1
                elif cutlass.const_expr(lane_idx == 2):
                    v = v2
                elif cutlass.const_expr(lane_idx == 3):
                    v = v3
                if _is_valid_raw(_f32_to_u32_bits(v)) != Int32(0):
                    u = _float_to_ordered_u32(v)
                    take = Int32(0)
                    if mode == Int32(1):
                        if (u & collect_mask) == collect_val:
                            take = Int32(1)
                    elif mode == Int32(2):
                        if u >= u_threshold:
                            take = Int32(1)
                    else:
                        if u > u_threshold:
                            take = Int32(1)
                        elif u == u_threshold:
                            if _smem_atomic_add_u32(tie_addr, Uint32(1)) < ties_limit:
                                take = Int32(1)
                    if take != Int32(0):
                        pos = _smem_atomic_add_u32(cnt_addr, Uint32(1))
                        if pos < Uint32(_TILE_ITEMS):
                            s_u32[pos.to(Int32)] = u

            vec_idx = vec_idx + Int32(_BLOCK_THREADS)

        col = scalar_start + tid
        while col < vocab_size:
            v = _gmem_load_f32(row_addr + col.to(Int64) * Int64(4))
            if _is_valid_raw(_f32_to_u32_bits(v)) != Int32(0):
                u = _float_to_ordered_u32(v)
                take = Int32(0)
                if mode == Int32(1):
                    if (u & collect_mask) == collect_val:
                        take = Int32(1)
                elif mode == Int32(2):
                    if u >= u_threshold:
                        take = Int32(1)
                else:
                    if u > u_threshold:
                        take = Int32(1)
                    elif u == u_threshold:
                        if _smem_atomic_add_u32(tie_addr, Uint32(1)) < ties_limit:
                            take = Int32(1)
                if take != Int32(0):
                    pos = _smem_atomic_add_u32(cnt_addr, Uint32(1))
                    if pos < Uint32(_TILE_ITEMS):
                        s_u32[pos.to(Int32)] = u
            col = col + Int32(_BLOCK_THREADS)

        cute.arch.sync_threads()

    @cute.jit
    def _sort_and_select_smem(
        block,
        scratch,
        s_u32: cute.Tensor,
        s_ctrl_u32: cute.Tensor,
        s_ctrl_f32: cute.Tensor,
        tid: Int32,
        is_topp_mode: Int32,
        limit_or_need: Uint32,
        p_row: Float32,
        base_excl_mass: Float32,
        global_rank_offset: Uint32,
        target_mass_in: Float32,
        use_tile_mass_for_target: Int32,
        use_tile_max: Int32,
        row_max_in: Float32,
        enable_topp_code: cutlass.Constexpr,
    ) -> tuple[Uint32, Uint32]:
        """Single unified `coop.radix_sort_keys` site for the entire kernel."""
        cand = coop.load(
            block,
            s_u32,
            items_per_thread=_ITEMS_PER_THREAD,
            algorithm="vectorize",
        )
        sorted_u = coop.radix_sort_keys(
            block, cand, descending=True, temp_storage=scratch
        )

        u_pivot_out = Uint32(0)
        ties_out = Uint32(0)

        if is_topp_mode == Int32(0):
            target_rank = limit_or_need - Uint32(1)
            for i in cutlass.range_constexpr(_ITEMS_PER_THREAD):
                rank = Uint32(tid * _ITEMS_PER_THREAD + i)
                if rank == target_rank:
                    s_ctrl_u32[0] = sorted_u[i]
            cute.arch.sync_threads()
            u_pivot_out = s_ctrl_u32[0]

            local_ties_k = Uint32(0)
            for i in cutlass.range_constexpr(_ITEMS_PER_THREAD):
                rank = Uint32(tid * _ITEMS_PER_THREAD + i)
                if (rank < limit_or_need) and (sorted_u[i] == u_pivot_out):
                    local_ties_k = local_ties_k + Uint32(1)
            tot_ties_k = coop.sum(block, local_ties_k, temp_storage=scratch)
            if tid == Int32(0):
                s_ctrl_u32[1] = tot_ties_k
            cute.arch.sync_threads()
            ties_out = s_ctrl_u32[1]
        elif cutlass.const_expr(enable_topp_code):
            row_max = row_max_in
            if use_tile_max != Int32(0):
                if tid == Int32(0):
                    s_ctrl_f32[2] = _ordered_u32_to_float(sorted_u[0])
                cute.arch.sync_threads()
                row_max = s_ctrl_f32[2]

            row_max_is_posinf = Int32(0)
            if _f32_to_u32_bits(row_max) == Uint32(0x7F800000):
                row_max_is_posinf = Int32(1)

            weights = coop.ThreadData(_ITEMS_PER_THREAD)
            for i in cutlass.range_constexpr(_ITEMS_PER_THREAD):
                rank = Uint32(tid * _ITEMS_PER_THREAD + i)
                w_val = Float32(0.0)
                if rank < limit_or_need:
                    x_val = _ordered_u32_to_float(sorted_u[i])
                    w_val = _safe_exp_weight(x_val, row_max, row_max_is_posinf)
                weights[i] = w_val

            agg_w = coop.ThreadData(1)
            excl_w = coop.exclusive_sum(
                block, weights, aggregate_output=agg_w, temp_storage=scratch
            )

            target_mass = target_mass_in
            if use_tile_mass_for_target != Int32(0):
                if p_row <= Float32(0.0):
                    target_mass = Float32(0.0)
                else:
                    target_mass = p_row * agg_w[0]

            local_min_kept_u = Uint32(0xFFFFFFFF)
            for i in cutlass.range_constexpr(_ITEMS_PER_THREAD):
                rank = Uint32(tid * _ITEMS_PER_THREAD + i)
                if rank < limit_or_need:
                    if (global_rank_offset + rank == Uint32(0)) or (
                        base_excl_mass + excl_w[i] < target_mass
                    ):
                        if sorted_u[i] < local_min_kept_u:
                            local_min_kept_u = sorted_u[i]

            min_u = coop.reduce(
                block, local_min_kept_u, binary_op="min", temp_storage=scratch
            )
            if tid == Int32(0):
                s_ctrl_u32[0] = min_u
            cute.arch.sync_threads()
            u_pivot_out = s_ctrl_u32[0]

            local_ties_p = Uint32(0)
            for i in cutlass.range_constexpr(_ITEMS_PER_THREAD):
                rank = Uint32(tid * _ITEMS_PER_THREAD + i)
                if rank < limit_or_need:
                    if (global_rank_offset + rank == Uint32(0)) or (
                        base_excl_mass + excl_w[i] < target_mass
                    ):
                        if sorted_u[i] == u_pivot_out:
                            local_ties_p = local_ties_p + Uint32(1)

            tot_ties_p = coop.sum(block, local_ties_p, temp_storage=scratch)
            if tid == Int32(0):
                s_ctrl_u32[1] = tot_ties_p
            cute.arch.sync_threads()
            ties_out = s_ctrl_u32[1]

        return u_pivot_out, ties_out

    @cute.jit
    def _apply_mask_writeback(
        block,
        scratch,
        row_addr: Int64,
        n_vec: Int32,
        scalar_start: Int32,
        vocab_size: Int32,
        tid: Int32,
        u_pivot: Uint32,
        ties_to_keep: Uint32,
        mask_value: Float32,
        s_ctrl_u32: cute.Tensor,
    ):
        """Vectorized 128-bit in-place mask writeback, skipping unchanged sectors
        and assigning tie quotas deterministically in ascending column order via
        block-wide `coop.exclusive_sum` (zero atomic races across reruns).
        """
        mask_raw = _f32_to_u32_bits(mask_value)
        running_ties = Uint32(0)

        n_vec_tiles = (n_vec + Int32(_BLOCK_THREADS - 1)) // Int32(_BLOCK_THREADS)
        tile_idx = Int32(0)
        while tile_idx < n_vec_tiles:
            vec_idx = tile_idx * Int32(_BLOCK_THREADS) + tid
            in_bounds = Int32(0)
            addr = row_addr + vec_idx.to(Int64) * Int64(16)
            v0 = mask_value
            v1 = mask_value
            v2 = mask_value
            v3 = mask_value
            r0 = mask_raw
            r1 = mask_raw
            r2 = mask_raw
            r3 = mask_raw
            gt0 = Int32(0)
            gt1 = Int32(0)
            gt2 = Int32(0)
            gt3 = Int32(0)
            t0 = Uint32(0)
            t1 = Uint32(0)
            t2 = Uint32(0)
            t3 = Uint32(0)

            if vec_idx < n_vec:
                in_bounds = Int32(1)
                v0, v1, v2, v3 = _gmem_load_f32x4(addr)
                r0 = _f32_to_u32_bits(v0)
                r1 = _f32_to_u32_bits(v1)
                r2 = _f32_to_u32_bits(v2)
                r3 = _f32_to_u32_bits(v3)

                if _is_valid_raw(r0) != Int32(0):
                    u0 = _float_to_ordered_u32(v0)
                    if u0 > u_pivot:
                        gt0 = Int32(1)
                    elif u0 == u_pivot:
                        t0 = Uint32(1)
                if _is_valid_raw(r1) != Int32(0):
                    u1 = _float_to_ordered_u32(v1)
                    if u1 > u_pivot:
                        gt1 = Int32(1)
                    elif u1 == u_pivot:
                        t1 = Uint32(1)
                if _is_valid_raw(r2) != Int32(0):
                    u2 = _float_to_ordered_u32(v2)
                    if u2 > u_pivot:
                        gt2 = Int32(1)
                    elif u2 == u_pivot:
                        t2 = Uint32(1)
                if _is_valid_raw(r3) != Int32(0):
                    u3 = _float_to_ordered_u32(v3)
                    if u3 > u_pivot:
                        gt3 = Int32(1)
                    elif u3 == u_pivot:
                        t3 = Uint32(1)

            base_tie = running_ties
            if running_ties < ties_to_keep:
                td_t = coop.ThreadData(1)
                td_t[0] = t0 + t1 + t2 + t3
                agg_t = coop.ThreadData(1)
                pref_t = coop.exclusive_sum(
                    block, td_t, aggregate_output=agg_t, temp_storage=scratch
                )
                base_tie = running_ties + pref_t[0]
                if tid == Int32(0):
                    s_ctrl_u32[6] = running_ties + agg_t[0]
                cute.arch.sync_threads()
                running_ties = s_ctrl_u32[6]

            if in_bounds != Int32(0):
                cur = base_tie
                o0 = mask_value
                if (gt0 != Int32(0)) or ((t0 != Uint32(0)) and (cur < ties_to_keep)):
                    o0 = v0
                cur = cur + t0

                o1 = mask_value
                if (gt1 != Int32(0)) or ((t1 != Uint32(0)) and (cur < ties_to_keep)):
                    o1 = v1
                cur = cur + t1

                o2 = mask_value
                if (gt2 != Int32(0)) or ((t2 != Uint32(0)) and (cur < ties_to_keep)):
                    o2 = v2
                cur = cur + t2

                o3 = mask_value
                if (gt3 != Int32(0)) or ((t3 != Uint32(0)) and (cur < ties_to_keep)):
                    o3 = v3

                if (
                    (_f32_to_u32_bits(o0) != r0)
                    or (_f32_to_u32_bits(o1) != r1)
                    or (_f32_to_u32_bits(o2) != r2)
                    or (_f32_to_u32_bits(o3) != r3)
                ):
                    _gmem_store_f32x4(addr, o0, o1, o2, o3)

            tile_idx = tile_idx + Int32(1)

        rem_cols = vocab_size - scalar_start
        n_scal_tiles = (rem_cols + Int32(_BLOCK_THREADS - 1)) // Int32(_BLOCK_THREADS)
        s_tile = Int32(0)
        while s_tile < n_scal_tiles:
            col = scalar_start + s_tile * Int32(_BLOCK_THREADS) + tid
            in_col = Int32(0)
            addr_s = row_addr + col.to(Int64) * Int64(4)
            v_s = mask_value
            r_s = mask_raw
            gt_s = Int32(0)
            t_s = Uint32(0)
            if col < vocab_size:
                in_col = Int32(1)
                v_s = _gmem_load_f32(addr_s)
                r_s = _f32_to_u32_bits(v_s)
                if _is_valid_raw(r_s) != Int32(0):
                    u_s = _float_to_ordered_u32(v_s)
                    if u_s > u_pivot:
                        gt_s = Int32(1)
                    elif u_s == u_pivot:
                        t_s = Uint32(1)

            base_tie_s = running_ties
            if running_ties < ties_to_keep:
                td_ts = coop.ThreadData(1)
                td_ts[0] = t_s
                agg_ts = coop.ThreadData(1)
                pref_ts = coop.exclusive_sum(
                    block, td_ts, aggregate_output=agg_ts, temp_storage=scratch
                )
                base_tie_s = running_ties + pref_ts[0]
                if tid == Int32(0):
                    s_ctrl_u32[6] = running_ties + agg_ts[0]
                cute.arch.sync_threads()
                running_ties = s_ctrl_u32[6]

            if in_col != Int32(0):
                keep_s = Int32(0)
                if (gt_s != Int32(0)) or (
                    (t_s != Uint32(0)) and (base_tie_s < ties_to_keep)
                ):
                    keep_s = Int32(1)
                if (keep_s == Int32(0)) and (r_s != mask_raw):
                    _gmem_store_f32(addr_s, mask_value)

            s_tile = s_tile + Int32(1)

        cute.arch.sync_threads()

    @cute.jit
    def _fill_row_constant(
        row_addr: Int64,
        n_vec: Int32,
        scalar_start: Int32,
        vocab_size: Int32,
        tid: Int32,
        mask_value: Float32,
    ):
        vec_idx = tid
        while vec_idx < n_vec:
            addr = row_addr + vec_idx.to(Int64) * Int64(16)
            _gmem_store_f32x4(addr, mask_value, mask_value, mask_value, mask_value)
            vec_idx = vec_idx + Int32(_BLOCK_THREADS)
        col = scalar_start + tid
        while col < vocab_size:
            addr = row_addr + col.to(Int64) * Int64(4)
            _gmem_store_f32(addr, mask_value)
            col = col + Int32(_BLOCK_THREADS)
        cute.arch.sync_threads()

    class TopKTopPCoopKernel:
        def __init__(self, topk_enabled: bool, topp_enabled: bool):
            self.topk_enabled = topk_enabled
            self.topp_enabled = topp_enabled

        @cute.jit
        def __call__(
            self,
            logits: cute.Tensor,
            k_tensor: cute.Tensor,
            p_tensor: cute.Tensor,
            mask_value: Float32,
            stream,
        ):
            grid = (logits.shape[0], 1, 1)
            self.kernel(logits, k_tensor, p_tensor, mask_value).launch(
                grid=grid,
                block=_BLOCK_THREADS,
                stream=stream,
            )

        @cute.jit
        def call_ptrs(
            self,
            logits_ptr: cute.Pointer,
            batch_size: Int32,
            vocab_size: Int32,
            row_stride: Int64,
            k_ptr: cute.Pointer,
            k_len: Int32,
            k_stride: Int64,
            p_ptr: cute.Pointer,
            p_len: Int32,
            p_stride: Int64,
            mask_value: Float32,
            stream: CUstream,
        ):
            logits = cute.make_tensor(
                logits_ptr,
                cute.make_layout((batch_size, vocab_size), stride=(row_stride, 1)),
            )
            k_tensor = cute.make_tensor(
                k_ptr,
                cute.make_layout((k_len,), stride=(k_stride,)),
            )
            p_tensor = cute.make_tensor(
                p_ptr,
                cute.make_layout((p_len,), stride=(p_stride,)),
            )
            grid = (batch_size, 1, 1)
            self.kernel(logits, k_tensor, p_tensor, mask_value).launch(
                grid=grid,
                block=_BLOCK_THREADS,
                stream=stream,
            )

        @cute.kernel
        def kernel(
            self,
            logits: cute.Tensor,
            k_tensor: cute.Tensor,
            p_tensor: cute.Tensor,
            mask_value: Float32,
        ):
            row_id, _, _ = cute.arch.block_idx()
            tid, _, _ = cute.arch.thread_idx()
            lane_id = Uint32(tid & Int32(31))
            vocab_size = logits.shape[1]

            block = coop.this_block()
            scratch = coop.TempStorage(alignment=16, auto_sync=True)
            s_u32 = coop.TempStorage().reserve(_TILE_ITEMS, Uint32, alignment=16)
            s_u64 = coop.TempStorage().reserve(
                _TILE_ITEMS if self.topp_enabled else 8, Uint64, alignment=16
            )
            s_ctrl_u32 = coop.TempStorage().reserve(8, Uint32, alignment=16)
            s_ctrl_f32 = coop.TempStorage().reserve(4, Float32, alignment=16)

            row_k_active = Int32(0)
            k_row = Uint32(0)
            if cutlass.const_expr(self.topk_enabled):
                k_idx = row_id
                if k_tensor.shape[0] == Int32(1):
                    k_idx = Int32(0)
                k_raw = k_tensor[k_idx]
                if k_raw < vocab_size:
                    row_k_active = Int32(1)
                    k_clamped = k_raw
                    if k_clamped < Int32(1):
                        k_clamped = Int32(1)
                    k_row = Uint32(k_clamped)

            row_p_active = Int32(0)
            p_row = Float32(1.0)
            if cutlass.const_expr(self.topp_enabled):
                p_idx = row_id
                if p_tensor.shape[0] == Int32(1):
                    p_idx = Int32(0)
                p_val = p_tensor[p_idx]
                if p_val < Float32(1.0):
                    row_p_active = Int32(1)
                    p_row = p_val

            if (row_k_active != Int32(0)) or (row_p_active != Int32(0)):
                row_base_ptr = logits.iterator + row_id.to(Int64) * logits.stride[0]
                row_addr = row_base_ptr.toint()
                n_vec = Int32(0)
                if (row_addr & Int64(15)) == Int32(0):
                    n_vec = vocab_size // Int32(4)
                scalar_start = n_vec * Int32(4)
                mask_is_neginf = Int32(0)
                if _f32_to_u32_bits(mask_value) == Uint32(0xFF800000):
                    mask_is_neginf = Int32(1)

                action = Int32(0)
                final_u_pivot = Uint32(0)
                final_ties_to_keep = Uint32(0)

                need_sort = Int32(0)
                sort_is_topp = Int32(0)
                sort_limit_or_need = Uint32(0)
                sort_base_excl_mass = Float32(0.0)
                sort_global_rank_offset = Uint32(0)
                sort_target_mass = Float32(0.0)
                sort_use_tile_mass = Int32(0)
                sort_use_tile_max = Int32(0)
                sort_row_max = Float32(0.0)

                collect_mode = Int32(0)
                collect_mask = Uint32(0)
                collect_val = Uint32(0)
                collect_u_thresh = Uint32(0)
                collect_ties_lim = Uint32(0)

                need_post_topk_topp = Int32(0)
                run_standalone_topp = Int32(0)
                if row_k_active == Int32(0):
                    run_standalone_topp = Int32(1)

                # =============================================================
                # Phase 1: Single-Pass 12-Bit (4096-bin) Warp-Aggregated Top-K
                # =============================================================
                if cutlass.const_expr(self.topk_enabled):
                    if row_k_active != Int32(0):
                        rem_bits = Int32(32)
                        prefix_mask = Uint32(0)
                        prefix_val = Uint32(0)
                        rem_k = k_row
                        k_state = Int32(0)
                        is_first_k_stage = Int32(1)
                        total_valid_k = Uint32(0)
                        has_nan_k = Int32(0)

                        while (rem_bits > Int32(0)) and (k_state == Int32(0)):
                            bits_cur = Int32(_STAGE_BITS)
                            if rem_bits < Int32(_STAGE_BITS):
                                bits_cur = rem_bits
                            shift = Uint32(rem_bits - bits_cur)
                            digit_mask = (Uint32(1) << Uint32(bits_cur)) - Uint32(1)

                            _zero_smem_u32(s_u32, s_ctrl_u32, tid)
                            local_nan = Uint32(0)

                            vec_idx = tid
                            while vec_idx < n_vec:
                                addr = row_addr + vec_idx.to(Int64) * Int64(16)
                                v0, v1, v2, v3 = _gmem_load_f32x4(addr)
                                for lane_idx in cutlass.range_constexpr(4):
                                    v = v0
                                    if cutlass.const_expr(lane_idx == 1):
                                        v = v1
                                    elif cutlass.const_expr(lane_idx == 2):
                                        v = v2
                                    elif cutlass.const_expr(lane_idx == 3):
                                        v = v3
                                    r = _f32_to_u32_bits(v)
                                    if _is_valid_raw(r) != Int32(0):
                                        u = _float_to_ordered_u32(v)
                                        if (u & prefix_mask) == prefix_val:
                                            b = (
                                                digit_mask - ((u >> shift) & digit_mask)
                                            ).to(Int32)
                                            _smem_warp_agg_atomic_add_u32(
                                                (s_u32.iterator + b).toint(),
                                                lane_id,
                                            )
                                    elif (is_first_k_stage != Int32(0)) and (
                                        _is_nan_raw(r) != Int32(0)
                                    ):
                                        local_nan = local_nan + Uint32(1)
                                vec_idx = vec_idx + Int32(_BLOCK_THREADS)

                            col = scalar_start + tid
                            while col < vocab_size:
                                v = _gmem_load_f32(row_addr + col.to(Int64) * Int64(4))
                                r = _f32_to_u32_bits(v)
                                if _is_valid_raw(r) != Int32(0):
                                    u = _float_to_ordered_u32(v)
                                    if (u & prefix_mask) == prefix_val:
                                        b = (
                                            digit_mask - ((u >> shift) & digit_mask)
                                        ).to(Int32)
                                        _smem_warp_agg_atomic_add_u32(
                                            (s_u32.iterator + b).toint(),
                                            lane_id,
                                        )
                                elif (is_first_k_stage != Int32(0)) and (
                                    _is_nan_raw(r) != Int32(0)
                                ):
                                    local_nan = local_nan + Uint32(1)
                                col = col + Int32(_BLOCK_THREADS)

                            if (is_first_k_stage != Int32(0)) and (
                                local_nan > Uint32(0)
                            ):
                                _smem_atomic_add_u32(
                                    (s_ctrl_u32.iterator + Int32(7)).toint(),
                                    Uint32(1),
                                )
                            cute.arch.sync_threads()

                            if is_first_k_stage != Int32(0):
                                if s_ctrl_u32[7] > Uint32(0):
                                    has_nan_k = Int32(1)

                            counts_k = coop.load(
                                block,
                                s_u32,
                                items_per_thread=_ITEMS_PER_THREAD,
                                algorithm="vectorize",
                            )
                            agg_k = coop.ThreadData(1)
                            excl_k = coop.exclusive_sum(
                                block,
                                counts_k,
                                aggregate_output=agg_k,
                                temp_storage=scratch,
                            )

                            if is_first_k_stage != Int32(0):
                                total_valid_k = agg_k[0]

                            if (is_first_k_stage != Int32(0)) and (
                                total_valid_k <= k_row
                            ):
                                k_state = Int32(4)
                            else:
                                for i in cutlass.range_constexpr(_ITEMS_PER_THREAD):
                                    c_i = counts_k[i]
                                    e_i = excl_k[i]
                                    if (
                                        (c_i > Uint32(0))
                                        and (e_i < rem_k)
                                        and (rem_k <= e_i + c_i)
                                    ):
                                        s_ctrl_u32[0] = Uint32(
                                            tid * _ITEMS_PER_THREAD + i
                                        )
                                        s_ctrl_u32[1] = e_i
                                        s_ctrl_u32[2] = c_i
                                cute.arch.sync_threads()

                                b_sel = s_ctrl_u32[0]
                                e_sel = s_ctrl_u32[1]
                                c_sel = s_ctrl_u32[2]
                                digit_val = digit_mask - b_sel
                                need = rem_k - e_sel
                                new_pval = prefix_val | (digit_val << shift)
                                new_pmask = prefix_mask | (digit_mask << shift)

                                if (
                                    (is_first_k_stage != Int32(0))
                                    and (row_p_active != Int32(0))
                                    and (e_sel + c_sel <= Uint32(_TILE_ITEMS))
                                ):
                                    k_state = Int32(3)
                                    collect_mode = Int32(2)
                                    collect_u_thresh = new_pval
                                elif shift == Uint32(0):
                                    k_state = Int32(1)
                                    final_u_pivot = new_pval
                                    final_ties_to_keep = need
                                elif need == c_sel:
                                    k_state = Int32(1)
                                    final_u_pivot = new_pval
                                    final_ties_to_keep = k_row
                                elif (row_p_active == Int32(0)) and (
                                    c_sel <= Uint32(_TILE_ITEMS)
                                ):
                                    k_state = Int32(2)
                                    collect_mode = Int32(1)
                                    collect_mask = new_pmask
                                    collect_val = new_pval
                                    sort_limit_or_need = need
                                else:
                                    prefix_mask = new_pmask
                                    prefix_val = new_pval
                                    rem_k = need

                            rem_bits = rem_bits - bits_cur
                            is_first_k_stage = Int32(0)

                        if k_state == Int32(4):
                            if total_valid_k == Uint32(0):
                                if (has_nan_k != Int32(0)) or (
                                    mask_is_neginf == Int32(0)
                                ):
                                    action = Int32(1)
                            elif row_p_active == Int32(0):
                                if (has_nan_k != Int32(0)) or (
                                    mask_is_neginf == Int32(0)
                                ):
                                    action = Int32(2)
                                    final_u_pivot = Uint32(1)
                                    final_ties_to_keep = total_valid_k
                            else:
                                run_standalone_topp = Int32(1)
                        elif k_state == Int32(3):
                            need_sort = Int32(1)
                            sort_is_topp = Int32(1)
                            sort_limit_or_need = k_row
                            sort_use_tile_mass = Int32(1)
                            sort_use_tile_max = Int32(1)
                            action = Int32(2)
                        elif k_state == Int32(2):
                            need_sort = Int32(1)
                            sort_is_topp = Int32(0)
                            action = Int32(2)
                        else:
                            if row_p_active == Int32(0):
                                action = Int32(2)
                            else:
                                need_post_topk_topp = Int32(1)

                if cutlass.const_expr(self.topk_enabled and self.topp_enabled):
                    if need_post_topk_topp != Int32(0):
                        if k_row <= Uint32(_TILE_ITEMS):
                            collect_mode = Int32(3)
                            collect_u_thresh = final_u_pivot
                            collect_ties_lim = final_ties_to_keep
                            need_sort = Int32(1)
                            sort_is_topp = Int32(1)
                            sort_limit_or_need = k_row
                            sort_use_tile_mass = Int32(1)
                            sort_use_tile_max = Int32(1)
                            action = Int32(2)
                        else:
                            _apply_mask_writeback(
                                block,
                                scratch,
                                row_addr,
                                n_vec,
                                scalar_start,
                                vocab_size,
                                tid,
                                final_u_pivot,
                                final_ties_to_keep,
                                Float32(-float("inf")),
                                s_ctrl_u32,
                            )
                            run_standalone_topp = Int32(1)
                            action = Int32(0)

                # =============================================================
                # Phase 2: Dynamic-Window 12-Bit (4096-bin) Top-P Radix Select
                # =============================================================
                if cutlass.const_expr(self.topp_enabled):
                    if run_standalone_topp != Int32(0):
                        (
                            u_min_p,
                            u_max_p,
                            total_valid_p,
                            has_nan_p,
                            row_total_mass,
                            row_max_cnt,
                        ) = _scan_row_bounds(
                            block,
                            scratch,
                            row_addr,
                            n_vec,
                            scalar_start,
                            vocab_size,
                            tid,
                            s_ctrl_u32,
                            s_ctrl_f32,
                        )

                        row_max = _ordered_u32_to_float(u_max_p)
                        sort_row_max = row_max
                        row_max_is_posinf = Int32(0)
                        if _f32_to_u32_bits(row_max) == Uint32(0x7F800000):
                            row_max_is_posinf = Int32(1)

                        t_mass_fast = Float32(0.0)
                        if p_row > Float32(0.0):
                            t_mass_fast = p_row * row_total_mass

                        if total_valid_p == Uint32(0):
                            if (has_nan_p != Int32(0)) or (mask_is_neginf == Int32(0)):
                                action = Int32(1)
                        elif total_valid_p == Uint32(1):
                            if (has_nan_p != Int32(0)) or (mask_is_neginf == Int32(0)):
                                action = Int32(2)
                                final_u_pivot = Uint32(1)
                                final_ties_to_keep = Uint32(1)
                        elif u_min_p == u_max_p:
                            t_mass = Float32(0.0)
                            if p_row > Float32(0.0):
                                t_mass = p_row * Float32(total_valid_p)
                            eff_p = _exact_equal_weight_ties(
                                t_mass, Float32(1.0), total_valid_p
                            )
                            if (
                                (eff_p < total_valid_p)
                                or (has_nan_p != Int32(0))
                                or (mask_is_neginf == Int32(0))
                            ):
                                action = Int32(2)
                                final_u_pivot = u_max_p
                                final_ties_to_keep = eff_p
                        elif (row_max_cnt > Uint32(0)) and (
                            Float32(row_max_cnt) >= t_mass_fast
                        ):
                            # Single-pass peaked-logit fast-exit: argmax token(s)
                            # alone cover >= p of total row probability mass.
                            eff_top1 = _exact_equal_weight_ties(
                                t_mass_fast, Float32(1.0), row_max_cnt
                            )
                            action = Int32(2)
                            final_u_pivot = u_max_p
                            final_ties_to_keep = eff_top1
                        elif total_valid_p <= Uint32(_TILE_ITEMS):
                            collect_mode = Int32(1)
                            collect_mask = Uint32(0)
                            collect_val = Uint32(0)
                            need_sort = Int32(1)
                            sort_is_topp = Int32(1)
                            sort_limit_or_need = total_valid_p
                            sort_use_tile_mass = Int32(1)
                            sort_use_tile_max = Int32(0)
                            action = Int32(2)
                        else:
                            lz_p = _clz_u32(u_max_p ^ u_min_p)
                            rem_bits_p = Int32(32) - lz_p
                            p_pmask = Uint32(0)
                            p_pval = Uint32(0)
                            if lz_p > Int32(0):
                                p_pmask = Uint32(0xFFFFFFFF) << Uint32(rem_bits_p)
                                p_pval = u_max_p & p_pmask

                            p_state = Int32(0)
                            is_first_p_stage = Int32(1)
                            rem_target = Float32(0.0)
                            cum_excl_c = Uint32(0)

                            while (rem_bits_p > Int32(0)) and (p_state == Int32(0)):
                                bits_cur = Int32(_STAGE_BITS)
                                if rem_bits_p < Int32(_STAGE_BITS):
                                    bits_cur = rem_bits_p
                                shift = Uint32(rem_bits_p - bits_cur)
                                digit_mask = (Uint32(1) << Uint32(bits_cur)) - Uint32(1)

                                _zero_smem_u32_u64(s_u32, s_u64, s_ctrl_u32, tid)

                                vec_idx = tid
                                while vec_idx < n_vec:
                                    addr = row_addr + vec_idx.to(Int64) * Int64(16)
                                    v0, v1, v2, v3 = _gmem_load_f32x4(addr)
                                    for lane_idx in cutlass.range_constexpr(4):
                                        v = v0
                                        if cutlass.const_expr(lane_idx == 1):
                                            v = v1
                                        elif cutlass.const_expr(lane_idx == 2):
                                            v = v2
                                        elif cutlass.const_expr(lane_idx == 3):
                                            v = v3
                                        if _is_valid_raw(_f32_to_u32_bits(v)) != Int32(
                                            0
                                        ):
                                            u = _float_to_ordered_u32(v)
                                            if (u & p_pmask) == p_pval:
                                                b = (
                                                    digit_mask
                                                    - ((u >> shift) & digit_mask)
                                                ).to(Int32)
                                                w = _safe_exp_weight(
                                                    v,
                                                    row_max,
                                                    row_max_is_posinf,
                                                )
                                                _smem_warp_agg_atomic_add_u32(
                                                    (s_u32.iterator + b).toint(),
                                                    lane_id,
                                                )
                                                w_fx = _f32_weight_to_fx42_u64(w)
                                                if w_fx > Uint64(0):
                                                    _smem_atomic_add_u64(
                                                        (s_u64.iterator + b).toint(),
                                                        w_fx,
                                                    )
                                    vec_idx = vec_idx + Int32(_BLOCK_THREADS)

                                col = scalar_start + tid
                                while col < vocab_size:
                                    v = _gmem_load_f32(
                                        row_addr + col.to(Int64) * Int64(4)
                                    )
                                    if _is_valid_raw(_f32_to_u32_bits(v)) != Int32(0):
                                        u = _float_to_ordered_u32(v)
                                        if (u & p_pmask) == p_pval:
                                            b = (
                                                digit_mask - ((u >> shift) & digit_mask)
                                            ).to(Int32)
                                            w = _safe_exp_weight(
                                                v, row_max, row_max_is_posinf
                                            )
                                            _smem_warp_agg_atomic_add_u32(
                                                (s_u32.iterator + b).toint(),
                                                lane_id,
                                            )
                                            w_fx = _f32_weight_to_fx42_u64(w)
                                            if w_fx > Uint64(0):
                                                _smem_atomic_add_u64(
                                                    (s_u64.iterator + b).toint(),
                                                    w_fx,
                                                )
                                    col = col + Int32(_BLOCK_THREADS)
                                cute.arch.sync_threads()

                                counts_p = coop.load(
                                    block,
                                    s_u32,
                                    items_per_thread=_ITEMS_PER_THREAD,
                                    algorithm="vectorize",
                                )
                                masses_u64 = coop.load(
                                    block,
                                    s_u64,
                                    items_per_thread=_ITEMS_PER_THREAD,
                                    algorithm="vectorize",
                                )
                                excl_cp = coop.exclusive_sum(
                                    block, counts_p, temp_storage=scratch
                                )
                                agg_mu64 = coop.ThreadData(1)
                                excl_mu64 = coop.exclusive_sum(
                                    block,
                                    masses_u64,
                                    aggregate_output=agg_mu64,
                                    temp_storage=scratch,
                                )
                                agg_mp_f32 = _fx42_u64_to_f32(agg_mu64[0])
                                excl_mp = coop.ThreadData(_ITEMS_PER_THREAD)
                                for i in cutlass.range_constexpr(_ITEMS_PER_THREAD):
                                    excl_mp[i] = _fx42_u64_to_f32(excl_mu64[i])

                                if is_first_p_stage != Int32(0):
                                    if p_row > Float32(0.0):
                                        rem_target = p_row * agg_mp_f32
                                    else:
                                        rem_target = Float32(0.0)
                                else:
                                    if rem_target > agg_mp_f32:
                                        rem_target = agg_mp_f32

                                local_best_b = Int32(-1)
                                for i in cutlass.range_constexpr(_ITEMS_PER_THREAD):
                                    if counts_p[i] > Uint32(0):
                                        if (excl_mp[i] < rem_target) or (
                                            excl_cp[i] == Uint32(0)
                                        ):
                                            local_best_b = Int32(
                                                tid * _ITEMS_PER_THREAD + i
                                            )
                                best_b_i32 = coop.reduce(
                                    block,
                                    local_best_b,
                                    binary_op="max",
                                    temp_storage=scratch,
                                )
                                if tid == Int32(0):
                                    s_ctrl_u32[0] = Uint32(best_b_i32)
                                cute.arch.sync_threads()
                                b_p = s_ctrl_u32[0]

                                for i in cutlass.range_constexpr(_ITEMS_PER_THREAD):
                                    if Uint32(tid * _ITEMS_PER_THREAD + i) == b_p:
                                        s_ctrl_f32[1] = excl_mp[i]
                                        s_ctrl_u32[1] = excl_cp[i]
                                        s_ctrl_u32[2] = counts_p[i]
                                cute.arch.sync_threads()

                                e_mp = s_ctrl_f32[1]
                                e_cp = s_ctrl_u32[1]
                                c_p = s_ctrl_u32[2]
                                digit_val = digit_mask - b_p
                                new_pval = p_pval | (digit_val << shift)
                                new_pmask = p_pmask | (digit_mask << shift)

                                if shift == Uint32(0):
                                    p_state = Int32(1)
                                    final_u_pivot = new_pval
                                    x_piv = _ordered_u32_to_float(new_pval)
                                    w_piv = _safe_exp_weight(
                                        x_piv, row_max, row_max_is_posinf
                                    )
                                    final_ties_to_keep = _exact_equal_weight_ties(
                                        rem_target - e_mp, w_piv, c_p
                                    )
                                    action = Int32(2)
                                elif c_p <= Uint32(_TILE_ITEMS):
                                    p_state = Int32(2)
                                    collect_mode = Int32(1)
                                    collect_mask = new_pmask
                                    collect_val = new_pval
                                    need_sort = Int32(1)
                                    sort_is_topp = Int32(1)
                                    sort_limit_or_need = c_p
                                    sort_base_excl_mass = e_mp
                                    sort_global_rank_offset = cum_excl_c + e_cp
                                    sort_target_mass = rem_target
                                    sort_use_tile_mass = Int32(0)
                                    sort_use_tile_max = Int32(0)
                                    action = Int32(2)
                                else:
                                    p_pmask = new_pmask
                                    p_pval = new_pval
                                    rem_target = rem_target - e_mp
                                    cum_excl_c = cum_excl_c + e_cp

                                rem_bits_p = rem_bits_p - bits_cur
                                is_first_p_stage = Int32(0)

                if need_sort != Int32(0):
                    _collect_candidates_to_smem(
                        row_addr,
                        n_vec,
                        scalar_start,
                        vocab_size,
                        tid,
                        s_u32,
                        s_ctrl_u32,
                        collect_mode,
                        collect_mask,
                        collect_val,
                        collect_u_thresh,
                        collect_ties_lim,
                    )
                    final_u_pivot, final_ties_to_keep = _sort_and_select_smem(
                        block,
                        scratch,
                        s_u32,
                        s_ctrl_u32,
                        s_ctrl_f32,
                        tid,
                        sort_is_topp,
                        sort_limit_or_need,
                        p_row,
                        sort_base_excl_mass,
                        sort_global_rank_offset,
                        sort_target_mass,
                        sort_use_tile_mass,
                        sort_use_tile_max,
                        sort_row_max,
                        self.topp_enabled,
                    )

                if action == Int32(1):
                    _fill_row_constant(
                        row_addr,
                        n_vec,
                        scalar_start,
                        vocab_size,
                        tid,
                        mask_value,
                    )
                elif action == Int32(2):
                    _apply_mask_writeback(
                        block,
                        scratch,
                        row_addr,
                        n_vec,
                        scalar_start,
                        vocab_size,
                        tid,
                        final_u_pivot,
                        final_ties_to_keep,
                        mask_value,
                        s_ctrl_u32,
                    )

        @cache
        @staticmethod
        def _compile_cached(
            topk_enabled: bool,
            topp_enabled: bool,
            use_tvm_ffi: bool,
        ):
            kernel = TopKTopPCoopKernel(
                topk_enabled=topk_enabled, topp_enabled=topp_enabled
            )
            if use_tvm_ffi:
                batch_size = cute.sym_int()
                vocab_size = cute.sym_int()
                k_len = cute.sym_int()
                p_len = cute.sym_int()

                fake_logits = cute.runtime.make_fake_tensor(
                    Float32,
                    (batch_size, vocab_size),
                    stride=(cute.sym_int64(divisibility=1), 1),
                    assumed_align=4,
                )
                fake_k = cute.runtime.make_fake_tensor(
                    Int32,
                    (k_len,),
                    stride=(cute.sym_int64(divisibility=1),),
                    assumed_align=4,
                )
                fake_p = cute.runtime.make_fake_tensor(
                    Float32,
                    (p_len,),
                    stride=(cute.sym_int64(divisibility=1),),
                    assumed_align=4,
                )
                stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
                return cute.compile(
                    kernel,
                    fake_logits,
                    fake_k,
                    fake_p,
                    Float32(-float("inf")),
                    stream,
                    options="--enable-tvm-ffi",
                )

            fake_logits_ptr = make_ptr(Float32, 0, _GMEM_SPACE, assumed_align=4)
            fake_k_ptr = make_ptr(Int32, 0, _GMEM_SPACE, assumed_align=4)
            fake_p_ptr = make_ptr(Float32, 0, _GMEM_SPACE, assumed_align=4)
            return cute.compile(
                kernel.call_ptrs,
                fake_logits_ptr,
                Int32(1),
                Int32(1024),
                Int64(1024),
                fake_k_ptr,
                Int32(1),
                Int64(1),
                fake_p_ptr,
                Int32(1),
                Int64(1),
                Float32(-float("inf")),
                CUstream(0),
            )

        @staticmethod
        def compile(
            topk_enabled: bool,
            topp_enabled: bool,
            use_tvm_ffi: bool | None = None,
        ):
            resolved_ffi = (
                _has_usable_tvm_ffi() if use_tvm_ffi is None else bool(use_tvm_ffi)
            )
            return TopKTopPCoopKernel._compile_cached(
                bool(topk_enabled), bool(topp_enabled), resolved_ffi
            )


def warmup_topk_topp_cutedsl() -> None:
    """Ahead-of-time compile all three `(topk_enabled, topp_enabled)` CuTe DSL
    specializations so subsequent launches (including CUDA Graph capture) incur
    zero JIT overhead.
    """
    if _COMPILE_DISABLED or not has_cuda_coop_cutlass():
        return
    for topk_enabled, topp_enabled in ((True, False), (False, True), (True, True)):
        TopKTopPCoopKernel.compile(topk_enabled, topp_enabled)


def apply_top_k_top_p_cutedsl(
    logits: torch.Tensor,
    k: torch.Tensor | None,
    p: torch.Tensor | None,
    mask_value: float = float("-inf"),
) -> torch.Tensor:
    """Apply combined top-k and top-p masking in-place using `cuda.coop.cutlass`.

    Top-k is applied first (by logit value), then top-p is applied to the
    remaining top-k tokens (by probability). Uses zero HBM workspace buffers
    and is safe for `torch.cuda.CUDAGraph` capture and replay.

    Args:
        logits: `[batch_size, vocab_size]` float32 CUDA tensor. Modified in-place
            when `logits.stride(1) == 1`.
        k: `[batch_size]` (or `[1]`) integer tensor of top-k values per row, or
            `None` to disable top-k.
        p: `[batch_size]` (or `[1]`) float tensor of top-p values per row in
            `[0, 1]`, or `None` to disable top-p.
        mask_value: Value written to masked positions (default: `-inf`).

    Returns:
        The masked logits tensor (aliasing `logits` when `stride(1) == 1`).
    """
    if not has_cuda_coop_cutlass():
        raise RuntimeError(
            "apply_top_k_top_p_cutedsl requires cuda-coop-cutlass and "
            "nvidia-cutlass-dsl[cu13]>=4.9.0.dev1,<5 on CUDA 13."
        )

    assert logits.ndim == 2, f"Expected 2D logits, got shape {logits.shape}"
    assert logits.dtype == torch.float32, f"Expected float32 logits, got {logits.dtype}"
    assert logits.is_cuda, f"Expected CUDA logits tensor, got {logits.device}"

    batch_size, vocab_size = logits.shape
    topk_enabled = k is not None
    topp_enabled = p is not None

    if batch_size == 0 or vocab_size == 0 or not (topk_enabled or topp_enabled):
        return logits

    if logits.stride(1) != 1:
        logits = logits.contiguous()

    # Dummy 1D view into logits (zero allocation) when k or p is None.
    dummy_1d = logits[0, :1]

    if k is not None:
        assert k.ndim == 1 and k.shape[0] in (1, batch_size), (
            f"Expected 1D k of length {batch_size} or 1, got {k.shape}"
        )
        assert k.device == logits.device, (
            f"Expected k on {logits.device}, got {k.device}"
        )
        k_arg = k.to(torch.int32)
    else:
        k_arg = dummy_1d.view(torch.int32)

    if p is not None:
        assert p.ndim == 1 and p.shape[0] in (1, batch_size), (
            f"Expected 1D p of length {batch_size} or 1, got {p.shape}"
        )
        assert p.device == logits.device, (
            f"Expected p on {logits.device}, got {p.device}"
        )
        p_arg = p.to(torch.float32)
    else:
        p_arg = dummy_1d

    use_tvm_ffi = _has_usable_tvm_ffi()
    compiled = TopKTopPCoopKernel.compile(
        topk_enabled, topp_enabled, use_tvm_ffi=use_tvm_ffi
    )
    if use_tvm_ffi:
        compiled(logits, k_arg, p_arg, float(mask_value))
    else:
        stream = CUstream(torch.cuda.current_stream(logits.device).cuda_stream)
        compiled(
            make_ptr(Float32, logits.data_ptr(), _GMEM_SPACE, assumed_align=4),
            Int32(batch_size),
            Int32(vocab_size),
            Int64(logits.stride(0)),
            make_ptr(Int32, k_arg.data_ptr(), _GMEM_SPACE, assumed_align=4),
            Int32(k_arg.shape[0]),
            Int64(k_arg.stride(0)),
            make_ptr(Float32, p_arg.data_ptr(), _GMEM_SPACE, assumed_align=4),
            Int32(p_arg.shape[0]),
            Int64(p_arg.stride(0)),
            Float32(float(mask_value)),
            stream,
        )
    return logits


def try_apply_top_k_top_p_cutedsl(
    logits: torch.Tensor,
    k: torch.Tensor | None,
    p: torch.Tensor | None,
) -> torch.Tensor | None:
    """Attempt to dispatch `apply_top_k_top_p_cutedsl`, disabling and returning
    `None` cleanly if JIT compilation fails on an unsupported runtime toolchain.
    """
    global _COMPILE_DISABLED
    if not can_use_topk_topp_cutedsl(logits):
        return None
    use_tvm_ffi = _has_usable_tvm_ffi()
    try:
        TopKTopPCoopKernel.compile(
            k is not None, p is not None, use_tvm_ffi=use_tvm_ffi
        )
    except Exception as exc:
        _COMPILE_DISABLED = True
        logger.warning_once(
            "Disabling cuda.coop.cutlass top-k/top-p kernel after compilation "
            "failure (%s); falling back to Triton/PyTorch.",
            exc,
        )
        return None
    return apply_top_k_top_p_cutedsl(logits, k, p)
