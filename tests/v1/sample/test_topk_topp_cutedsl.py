# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the `cuda.coop.cutlass` CuTe DSL Top-K / Top-P kernel."""

from __future__ import annotations

import pytest
import torch
from torch import Generator

from vllm import envs
from vllm.utils.import_utils import has_cuda_coop_cutlass
from vllm.v1.sample.ops import topk_topp_cutedsl
from vllm.v1.sample.ops.topk_topp_cutedsl import (
    apply_top_k_top_p_cutedsl,
    can_use_topk_topp_cutedsl,
    warmup_topk_topp_cutedsl,
)
from vllm.v1.sample.ops.topk_topp_sampler import (
    apply_top_k_top_p,
    apply_top_k_top_p_pytorch,
    random_sample,
)

COOP_CUTLASS_AVAILABLE = torch.cuda.is_available() and has_cuda_coop_cutlass()


def test_toolchain_and_env_gating(monkeypatch: pytest.MonkeyPatch):
    """Verify optional dependency/env-var gating and graceful fallback."""
    import importlib.metadata

    from vllm.utils import import_utils

    is_avail = has_cuda_coop_cutlass()
    assert isinstance(is_avail, bool)

    # Multi-package metadata guard: an older `nvidia-cuda-nvrtc==13.0.88`
    # entry must not shadow a valid `cuda-toolkit==13.4.1.0` entry.
    orig_version = importlib.metadata.version
    orig_has_module = import_utils._has_module

    def _fake_version(pkg: str) -> str:
        if pkg == "nvidia-cutlass-dsl":
            return "4.9.0"
        if pkg == "nvidia-cuda-nvrtc":
            return "13.0.88"
        if pkg == "cuda-toolkit":
            return "13.4.1.0"
        return orig_version(pkg)

    monkeypatch.setattr(import_utils, "_has_module", lambda _m: True)
    monkeypatch.setattr(importlib.metadata, "version", _fake_version)
    has_cuda_coop_cutlass.cache_clear()
    try:
        assert has_cuda_coop_cutlass() is True
        # Non-13.1+ toolkit metadata without a 13.1+ sibling must return False.
        monkeypatch.setattr(
            importlib.metadata,
            "version",
            lambda pkg: (
                "4.9.0"
                if pkg == "nvidia-cutlass-dsl"
                else (
                    "12.6.0"
                    if pkg == "nvidia-cuda-nvrtc"
                    else (_ for _ in ()).throw(
                        importlib.metadata.PackageNotFoundError(pkg)
                    )
                )
            ),
        )
        has_cuda_coop_cutlass.cache_clear()
        assert has_cuda_coop_cutlass() is False
    finally:
        monkeypatch.setattr(import_utils, "_has_module", orig_has_module)
        monkeypatch.setattr(importlib.metadata, "version", orig_version)
        has_cuda_coop_cutlass.cache_clear()

    # Default policy is opt-in (False) when env var is unset.
    monkeypatch.delenv("VLLM_USE_COOP_CUTLASS_TOPK_TOPP", raising=False)
    assert envs.environment_variables["VLLM_USE_COOP_CUTLASS_TOPK_TOPP"]() is False

    cpu_logits = torch.randn(4, 128, dtype=torch.float32, device="cpu")
    assert not can_use_topk_topp_cutedsl(cpu_logits)

    if not torch.cuda.is_available():
        return

    gpu_bf16 = torch.randn(4, 128, dtype=torch.bfloat16, device="cuda")
    assert not can_use_topk_topp_cutedsl(gpu_bf16)

    gpu_f32 = torch.randn(12, 1024, dtype=torch.float32, device="cuda")
    k = torch.full((12,), 16, dtype=torch.int32, device="cuda")
    p = torch.full((12,), 0.85, dtype=torch.float32, device="cuda")
    ref = apply_top_k_top_p_pytorch(gpu_f32.clone(), k, p)

    # Env toggle disables CuTe DSL path and falls back cleanly.
    monkeypatch.setattr(envs, "VLLM_USE_COOP_CUTLASS_TOPK_TOPP", False)
    assert not can_use_topk_topp_cutedsl(gpu_f32)
    fallback_out = apply_top_k_top_p(gpu_f32.clone(), k, p)
    assert torch.equal(
        (fallback_out > float("-inf")).sum(dim=-1),
        (ref > float("-inf")).sum(dim=-1),
    )

    if COOP_CUTLASS_AVAILABLE:
        # Min-batch occupancy gate defers small batches when Triton is present.
        monkeypatch.setattr(envs, "VLLM_USE_COOP_CUTLASS_TOPK_TOPP", True)
        monkeypatch.setattr(envs, "VLLM_COOP_CUTLASS_TOPK_TOPP_MIN_BATCH", 64)
        if topk_topp_cutedsl.HAS_TRITON:
            assert not can_use_topk_topp_cutedsl(gpu_f32)
        gpu_large = torch.randn(64, 1024, dtype=torch.float32, device="cuda")
        assert can_use_topk_topp_cutedsl(gpu_large)

        # Simulated compile failure disables CuTe DSL once without mutating
        # input logits prior to fallback.
        monkeypatch.setattr(envs, "VLLM_COOP_CUTLASS_TOPK_TOPP_MIN_BATCH", 1)
        monkeypatch.setattr(topk_topp_cutedsl, "_COMPILE_DISABLED", False)

        def _boom(*_args, **_kwargs):
            raise RuntimeError("simulated NVRTC toolchain mismatch")

        monkeypatch.setattr(topk_topp_cutedsl.TopKTopPCoopKernel, "compile", _boom)
        recovered = apply_top_k_top_p(gpu_f32.clone(), k, p)
        assert topk_topp_cutedsl._COMPILE_DISABLED is True
        assert torch.equal(
            (recovered > float("-inf")).sum(dim=-1),
            (ref > float("-inf")).sum(dim=-1),
        )


@pytest.mark.skipif(
    not COOP_CUTLASS_AVAILABLE,
    reason="cuda.coop.cutlass with CUDA 13 CuTe DSL not available",
)
class TestCoopCutlassTopkTopp:
    """Comprehensive tests for `apply_top_k_top_p_cutedsl`."""

    @pytest.fixture(autouse=True)
    def setup(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(envs, "VLLM_USE_COOP_CUTLASS_TOPK_TOPP", True)
        monkeypatch.setattr(envs, "VLLM_COOP_CUTLASS_TOPK_TOPP_MIN_BATCH", 1)
        self.device = torch.device("cuda")
        self.generator = Generator(device=self.device).manual_seed(42)
        warmup_topk_topp_cutedsl()

    def _compare_with_pytorch(
        self,
        logits: torch.Tensor,
        k: torch.Tensor | None,
        p: torch.Tensor | None,
    ) -> None:
        ref = apply_top_k_top_p_pytorch(logits.clone(), k, p)
        out = apply_top_k_top_p_cutedsl(logits.clone(), k, p)
        assert not out.isnan().any(), "Unexpected NaN in output"

        ref_kept = (ref > float("-inf")).sum(dim=-1)
        out_kept = (out > float("-inf")).sum(dim=-1)

        if p is None:
            assert torch.equal(ref, out), (
                f"Top-k mismatch: ref kept {ref_kept.tolist()}, "
                f"cutedsl kept {out_kept.tolist()}"
            )
        else:
            # Allow at most 1-2 boundary tokens on large sums due to float32
            # parallel scan associativity; values kept must match input exactly.
            kept_mask = out > float("-inf")
            assert torch.equal(out[kept_mask], logits[kept_mask])
            max_diff = (ref_kept - out_kept).abs().max().item()
            if max_diff > 2:
                max_kept = max(1, int(ref_kept.max().item()))
                diff_pct = max_diff / max_kept * 100.0
                assert diff_pct < 0.1, (
                    f"Top-p kept count diff too large: max_diff={max_diff} "
                    f"({diff_pct:.4f}%)"
                )

    @pytest.mark.parametrize("batch_size", [1, 2, 4, 8, 32, 128, 256])
    @pytest.mark.parametrize("vocab_size", [32, 1024, 32000, 128256, 128259])
    def test_topk_only(self, batch_size: int, vocab_size: int):
        logits = torch.randn(
            batch_size,
            vocab_size,
            device=self.device,
            generator=self.generator,
            dtype=torch.float32,
        )
        k = torch.randint(
            1,
            min(128, vocab_size),
            (batch_size,),
            device=self.device,
            generator=self.generator,
            dtype=torch.int32,
        )
        disable = (
            torch.randint(
                0, 4, (batch_size,), device=self.device, generator=self.generator
            )
            == 0
        )
        k.masked_fill_(disable, vocab_size)
        self._compare_with_pytorch(logits, k, p=None)

    @pytest.mark.parametrize("batch_size", [1, 2, 4, 8, 32, 128, 256])
    @pytest.mark.parametrize("vocab_size", [32, 1024, 32000, 128256, 128259])
    def test_topp_only(self, batch_size: int, vocab_size: int):
        logits = torch.randn(
            batch_size,
            vocab_size,
            device=self.device,
            generator=self.generator,
            dtype=torch.float32,
        )
        p = (
            torch.rand(
                batch_size,
                device=self.device,
                generator=self.generator,
                dtype=torch.float32,
            )
            * 0.9
            + 0.1
        )
        disable = (
            torch.randint(
                0, 4, (batch_size,), device=self.device, generator=self.generator
            )
            == 0
        )
        p.masked_fill_(disable, 1.0)
        self._compare_with_pytorch(logits, k=None, p=p)

    @pytest.mark.parametrize("batch_size", [1, 2, 4, 8, 32, 128, 256])
    @pytest.mark.parametrize("vocab_size", [32, 1024, 32000, 128256, 128259])
    def test_topk_and_topp(self, batch_size: int, vocab_size: int):
        logits = torch.randn(
            batch_size,
            vocab_size,
            device=self.device,
            generator=self.generator,
            dtype=torch.float32,
        )
        k = torch.randint(
            1,
            min(128, vocab_size),
            (batch_size,),
            device=self.device,
            generator=self.generator,
            dtype=torch.int32,
        )
        p = (
            torch.rand(
                batch_size,
                device=self.device,
                generator=self.generator,
                dtype=torch.float32,
            )
            * 0.9
            + 0.1
        )
        disable_k = (
            torch.randint(
                0, 4, (batch_size,), device=self.device, generator=self.generator
            )
            == 0
        )
        disable_p = (
            torch.randint(
                0, 4, (batch_size,), device=self.device, generator=self.generator
            )
            == 0
        )
        k.masked_fill_(disable_k, vocab_size)
        p.masked_fill_(disable_p, 1.0)
        self._compare_with_pytorch(logits, k, p)

    def test_large_k_over_tile_size(self):
        """Exercise `k > _TILE_ITEMS` across Top-K and joint Top-K + Top-P."""
        batch_size, vocab_size = 16, 32768
        logits = torch.randn(
            batch_size,
            vocab_size,
            device=self.device,
            generator=self.generator,
            dtype=torch.float32,
        )
        k = torch.full((batch_size,), 6000, device=self.device, dtype=torch.int32)
        p = torch.full((batch_size,), 0.85, device=self.device, dtype=torch.float32)

        self._compare_with_pytorch(logits, k, p=None)
        self._compare_with_pytorch(logits, k, p=p)

    def test_multi_stage_radix_and_heavy_ties(self):
        """Force Stage 1 and Stage 2 radix refinement (>2048 values sharing
        11-bit and 22-bit prefixes, plus completely flat all-equal rows).
        """
        batch_size, vocab_size = 8, 128256
        # Row 0..3: all 128,256 tokens in [1.0, 1.0 + 1e-6] (same top-22 bits!)
        logits = 1.0 + (
            torch.rand(
                batch_size,
                vocab_size,
                device=self.device,
                generator=self.generator,
                dtype=torch.float32,
            )
            * 1e-6
        )
        # Row 4..7: completely flat 1.0f everywhere (resolves in Stage 2!)
        logits[4:] = 1.0

        k = torch.tensor(
            [1, 37, 500, 3000, 1, 50, 2048, 5000],
            device=self.device,
            dtype=torch.int32,
        )
        p = torch.full((batch_size,), 0.9, device=self.device, dtype=torch.float32)

        out_k = apply_top_k_top_p_cutedsl(logits.clone(), k, None)
        assert not out_k.isnan().any()
        kept_k = (out_k > float("-inf")).sum(dim=-1)
        assert torch.equal(kept_k, k), f"Expected exact kept={k}, got {kept_k}"

        out_p = apply_top_k_top_p_cutedsl(logits.clone(), None, p)
        assert not out_p.isnan().any()
        # For flat rows 4..7 of 128256 identical tokens at p=0.9:
        # ceil(0.9 * 128256) = 115431 (within <=2 tokens for float32 p*N)
        for row in range(4, 8):
            kept_flat = int((out_p[row] > float("-inf")).sum().item())
            assert abs(kept_flat - 115431) <= 2, f"Flat row kept {kept_flat}"

        out_kp = apply_top_k_top_p_cutedsl(logits.clone(), k, p)
        assert not out_kp.isnan().any()
        kept_kp = (out_kp > float("-inf")).sum(dim=-1)
        assert (kept_kp >= 1).all() and (kept_kp <= k).all()

    def test_broadcast_int64_and_noop(self):
        """Test [1]-shaped broadcast k/p, int64 k, empty batch, and k=p=None."""
        logits = torch.randn(
            16, 4096, device=self.device, generator=self.generator, dtype=torch.float32
        )
        assert torch.equal(
            apply_top_k_top_p_cutedsl(logits.clone(), None, None), logits
        )

        empty = torch.empty((0, 4096), device=self.device, dtype=torch.float32)
        assert apply_top_k_top_p_cutedsl(empty, None, None).shape == (0, 4096)

        k_i64 = torch.randint(
            1, 40, (16,), device=self.device, generator=self.generator, dtype=torch.long
        )
        p_bcast = torch.tensor([1.0], device=self.device, dtype=torch.float32)
        ref = apply_top_k_top_p_pytorch(logits.clone(), k_i64, p_bcast)
        out = apply_top_k_top_p_cutedsl(logits.clone(), k_i64, p_bcast)
        assert torch.equal(ref, out)

    @pytest.mark.parametrize("pad,col_offset", [(8, 0), (1, 1)])
    @pytest.mark.parametrize("mode", ["topk_only", "topp_only", "topk_and_topp"])
    def test_noncontiguous_and_unaligned_logits(
        self, pad: int, col_offset: int, mode: str
    ):
        """Test both 16B-aligned and 4B-unaligned non-contiguous row slices."""
        batch_size, vocab_size = 16, 4096
        backing = torch.full(
            (batch_size, vocab_size + pad + col_offset),
            -1000.0,
            device=self.device,
            dtype=torch.float32,
        )
        base = torch.linspace(
            10.0, -10.0, vocab_size, device=self.device, dtype=torch.float32
        )
        source = base[None, :] + (
            torch.arange(batch_size, device=self.device, dtype=torch.float32)[:, None]
            / 1000.0
        )
        logits = backing[:, col_offset : col_offset + vocab_size]
        logits.copy_(source)
        contig = source.clone()
        ref_in = source.clone()

        k = (
            torch.full((batch_size,), 154, device=self.device, dtype=torch.int32)
            if mode in ("topk_only", "topk_and_topp")
            else None
        )
        p = (
            torch.full((batch_size,), 0.95, device=self.device, dtype=torch.float32)
            if mode in ("topp_only", "topk_and_topp")
            else None
        )

        noncontig_out = apply_top_k_top_p_cutedsl(logits, k, p)
        contig_out = apply_top_k_top_p_cutedsl(contig, k, p)
        ref_out = apply_top_k_top_p_pytorch(ref_in, k, p)

        assert noncontig_out.data_ptr() == logits.data_ptr()
        assert not noncontig_out.is_contiguous()
        assert torch.equal(noncontig_out, contig_out)
        assert torch.equal(torch.isfinite(noncontig_out), torch.isfinite(ref_out))

    @pytest.mark.parametrize("inf_fraction", [0.5, 0.9, 0.99, 1.0])
    @pytest.mark.parametrize("mode", ["topk_only", "topp_only", "topk_and_topp"])
    def test_neginf_grammar_masks(self, inf_fraction: float, mode: str):
        batch_size, vocab_size = 16, 128256
        logits = torch.randn(
            batch_size,
            vocab_size,
            device=self.device,
            generator=self.generator,
            dtype=torch.float32,
        )
        if inf_fraction >= 1.0:
            logits.fill_(float("-inf"))
        else:
            mask = (
                torch.rand(
                    batch_size,
                    vocab_size,
                    device=self.device,
                    generator=self.generator,
                )
                < inf_fraction
            )
            logits[mask] = float("-inf")

        k = (
            torch.randint(
                1,
                50,
                (batch_size,),
                device=self.device,
                generator=self.generator,
                dtype=torch.int32,
            )
            if mode in ("topk_only", "topk_and_topp")
            else None
        )
        p = (
            torch.full((batch_size,), 0.9, device=self.device, dtype=torch.float32)
            if mode in ("topp_only", "topk_and_topp")
            else None
        )

        out = apply_top_k_top_p_cutedsl(logits.clone(), k, p)
        assert not out.isnan().any()
        for i in range(batch_size):
            finite_in = int((logits[i] > float("-inf")).sum().item())
            kept = int((out[i] > float("-inf")).sum().item())
            if finite_in == 0:
                assert kept == 0
            else:
                assert kept >= 1
                if k is not None:
                    assert kept <= int(k[i].item())

    @pytest.mark.parametrize(
        "pattern",
        [
            "nan_one_row",
            "nan_few",
            "nan_at_top",
            "nan_all_rows",
            "pos_inf_one_row",
            "mixed_inf_nan",
            "signed_zeros",
        ],
    )
    @pytest.mark.parametrize("mode", ["topk_only", "topp_only", "topk_and_topp"])
    def test_nan_posinf_and_signed_zero_robustness(self, pattern: str, mode: str):
        """Poisoned rows must never emit NaN or corrupt clean neighbor rows."""
        batch_size, vocab_size = 8, 32768
        logits = (
            torch.randn(
                batch_size,
                vocab_size,
                device=self.device,
                generator=self.generator,
                dtype=torch.float32,
            )
            * 3.0
        )
        clean_rows_ref = logits[3:].clone()

        if pattern == "nan_one_row":
            logits[0, :] = float("nan")
        elif pattern == "nan_few":
            idx = torch.randperm(vocab_size, device=self.device)[:32]
            logits[0, idx] = float("nan")
        elif pattern == "nan_at_top":
            top_idx = logits[0].argsort(descending=True)[:32]
            logits[0, top_idx] = float("nan")
        elif pattern == "nan_all_rows":
            logits.fill_(float("nan"))
        elif pattern == "pos_inf_one_row":
            logits[0, :100] = float("inf")
        elif pattern == "mixed_inf_nan":
            logits[0, :] = float("nan")
            logits[1, :] = float("inf")
            logits[2, :] = float("-inf")
        elif pattern == "signed_zeros":
            logits[0, :1000] = -0.0
            logits[0, 1000:2000] = +0.0
            logits[0, 2000:] = -1.0

        k = (
            torch.full((batch_size,), 50, device=self.device, dtype=torch.int32)
            if mode in ("topk_only", "topk_and_topp")
            else None
        )
        p = (
            torch.full((batch_size,), 0.9, device=self.device, dtype=torch.float32)
            if mode in ("topp_only", "topk_and_topp")
            else None
        )

        out = apply_top_k_top_p_cutedsl(logits.clone(), k, p)
        torch.cuda.synchronize()
        assert not out.isnan().any(), f"NaN survived for pattern={pattern}, mode={mode}"

        if pattern != "nan_all_rows":
            expected_clean = apply_top_k_top_p_cutedsl(
                clean_rows_ref,
                k[3:] if k is not None else None,
                p[3:] if p is not None else None,
            )
            assert torch.equal(out[3:], expected_clean), "Cross-row corruption detected"

    @pytest.mark.parametrize("batch_size", [1, 4, 32])
    @pytest.mark.parametrize("mode", ["topk_only", "topp_only", "topk_and_topp"])
    def test_cudagraph_capture_and_dynamic_replay(self, batch_size: int, mode: str):
        """Verify `torch.cuda.CUDAGraph` capture & multi-replay with zero
        dynamic allocations and dynamic per-row `k`/`p`/logit updates.
        """
        vocab_size = 128256
        static_logits = torch.randn(
            batch_size,
            vocab_size,
            device=self.device,
            generator=self.generator,
            dtype=torch.float32,
        )
        static_k = (
            torch.full((batch_size,), 50, device=self.device, dtype=torch.int32)
            if mode in ("topk_only", "topk_and_topp")
            else None
        )
        static_p = (
            torch.full((batch_size,), 0.9, device=self.device, dtype=torch.float32)
            if mode in ("topp_only", "topk_and_topp")
            else None
        )

        # Warmup on capture stream before recording CUDA Graph.
        capture_stream = torch.cuda.Stream()
        with torch.cuda.stream(capture_stream):
            apply_top_k_top_p(static_logits, static_k, static_p)
        torch.cuda.current_stream().wait_stream(capture_stream)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=capture_stream):
            mem_inside_capture = torch.cuda.memory_allocated()
            graphed_out = apply_top_k_top_p(static_logits, static_k, static_p)
            assert torch.cuda.memory_allocated() == mem_inside_capture, (
                "Unexpected memory allocation by kernel during CUDA Graph capture"
            )
        torch.cuda.synchronize()
        assert graphed_out.data_ptr() == static_logits.data_ptr()

        for step in range(3):
            fresh_logits = torch.randn(
                batch_size,
                vocab_size,
                device=self.device,
                generator=self.generator,
                dtype=torch.float32,
            )
            static_logits.copy_(fresh_logits)

            if static_k is not None:
                new_k = torch.randint(
                    1,
                    120,
                    (batch_size,),
                    device=self.device,
                    generator=self.generator,
                    dtype=torch.int32,
                )
                if step == 1 and batch_size > 1:
                    new_k[0] = vocab_size  # dynamically disable row 0 inside graph
                static_k.copy_(new_k)
            if static_p is not None:
                new_p = (
                    torch.rand(
                        batch_size,
                        device=self.device,
                        generator=self.generator,
                        dtype=torch.float32,
                    )
                    * 0.85
                    + 0.1
                )
                if step == 2 and batch_size > 1:
                    new_p[-1] = 1.0  # dynamically disable last row inside graph
                static_p.copy_(new_p)

            ref = apply_top_k_top_p_pytorch(
                fresh_logits.clone(),
                static_k.clone() if static_k is not None else None,
                static_p.clone() if static_p is not None else None,
            )
            torch.cuda.synchronize()
            mem_before_replay = torch.cuda.memory_allocated()
            graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_allocated() == mem_before_replay, (
                "Unexpected memory allocation during CUDA Graph replay"
            )

            if static_p is None:
                assert torch.equal(static_logits, ref)
            else:
                ref_kept = (ref > float("-inf")).sum(dim=-1)
                out_kept = (static_logits > float("-inf")).sum(dim=-1)
                assert int((ref_kept - out_kept).abs().max().item()) <= 2

    @pytest.mark.parametrize(
        "topk,topp",
        [(8, None), (None, 0.5), (None, 0.9), (8, 0.9), (4, 0.5)],
    )
    def test_chi2_sampling_distribution_match(
        self, topk: int | None, topp: float | None
    ):
        """Chi-square goodness-of-fit verifying `apply_top_k_top_p` (routed to
        `cuda.coop.cutlass`) reproduces the theoretical token distribution.
        """
        import numpy as np
        from scipy.stats import chisquare

        vocab_size = 32
        n_samples = 40_000
        logits_one = (
            torch.randn(
                (1, vocab_size),
                device=self.device,
                generator=self.generator,
                dtype=torch.float32,
            )
            * 2.0
        )
        k_one = (
            torch.tensor([topk], device=self.device, dtype=torch.int32)
            if topk is not None
            else None
        )
        p_one = (
            torch.tensor([topp], device=self.device, dtype=torch.float32)
            if topp is not None
            else None
        )
        expected_probs = (
            apply_top_k_top_p_pytorch(logits_one.clone(), k_one, p_one)
            .softmax(dim=-1)
            .flatten()
            .cpu()
            .numpy()
        )
        expected_counts = expected_probs * n_samples

        batch = logits_one.expand(n_samples, vocab_size).contiguous()
        k_batch = (
            torch.full((n_samples,), topk, device=self.device, dtype=torch.int32)
            if topk is not None
            else None
        )
        p_batch = (
            torch.full((n_samples,), topp, device=self.device, dtype=torch.float32)
            if topp is not None
            else None
        )
        processed = apply_top_k_top_p(batch, k_batch, p_batch)
        tokens = random_sample(processed.softmax(dim=-1, dtype=torch.float32), {})
        empirical = torch.bincount(tokens, minlength=vocab_size).cpu().numpy()

        outside = (expected_counts == 0) & (empirical > 0)
        assert not outside.any()
        in_support = expected_counts > 0
        if int(in_support.sum()) > 1:
            emp = empirical[in_support].astype(np.float64)
            exp = expected_counts[in_support].astype(np.float64)
            exp = exp * (emp.sum() / exp.sum())
            _, p_val = chisquare(emp, exp)
            assert p_val > 1e-6

    def test_without_tvm_ffi_call_ptrs_and_cudagraph(self, monkeypatch):
        """Verify the `call_ptrs` / `CUstream` launch path used when optional
        `apache-tvm-ffi` is absent or ABI-incompatible, including non-contiguous
        row strides and `torch.cuda.CUDAGraph` replay.
        """
        monkeypatch.setattr(topk_topp_cutedsl, "_has_usable_tvm_ffi", lambda: False)
        full = torch.randn(
            12,
            16389,
            device=self.device,
            generator=self.generator,
            dtype=torch.float32,
        )
        src = full[::2, 3:16387]  # [6, 16384], non-contiguous row stride & 4B offset
        k = torch.full((6,), 50, device=self.device, dtype=torch.int32)
        p = torch.full((6,), 0.9, device=self.device, dtype=torch.float32)

        ref = apply_top_k_top_p_pytorch(src.clone(), k, p)
        work_full = full.clone()
        work_view = work_full[::2, 3:16387]
        apply_top_k_top_p_cutedsl(work_view, k, p)
        torch.testing.assert_close(work_view, ref, rtol=1e-5, atol=1e-5)

        s = torch.cuda.Stream()
        with torch.cuda.stream(s):
            work_full.copy_(full)
            apply_top_k_top_p_cutedsl(work_view, k, p)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()

        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg, stream=s):
            apply_top_k_top_p_cutedsl(work_view, k, p)

        k.fill_(25)
        p.fill_(0.8)
        work_full.copy_(full)
        cg.replay()
        torch.cuda.synchronize()
        ref2 = apply_top_k_top_p_pytorch(src.clone(), k, p)
        torch.testing.assert_close(work_view, ref2, rtol=1e-5, atol=1e-5)

    def test_tie_rerun_bitwise_determinism_and_peaked_fast_exit(self):
        """BF16-quantized tied logits must produce bitwise-identical masks
        across reruns (ascending-column tie resolution), and peaked rows where
        `top1_prob >= p` must match reference masking via the 1-pass fast exit.
        """
        batch_size, vocab_size = 32, 151936
        bf16_logits = (
            torch.randn(
                batch_size,
                vocab_size,
                device=self.device,
                generator=self.generator,
                dtype=torch.bfloat16,
            )
            * 2.0
        ).to(torch.float32)

        k = torch.full((batch_size,), 50, device=self.device, dtype=torch.int32)
        p = torch.full((batch_size,), 0.95, device=self.device, dtype=torch.float32)

        for k_arg, p_arg in ((k, None), (None, p), (k, p)):
            first = apply_top_k_top_p_cutedsl(bf16_logits.clone(), k_arg, p_arg)
            for _ in range(16):
                again = apply_top_k_top_p_cutedsl(bf16_logits.clone(), k_arg, p_arg)
                assert torch.equal(first, again), (
                    "Non-deterministic tie selection detected across reruns"
                )

        # Peaked rows: argmax logit +25.0 vs background N(0, 1) -> top1_prob > 0.9999
        peaked = torch.randn(
            16,
            vocab_size,
            device=self.device,
            generator=self.generator,
            dtype=torch.float32,
        )
        argmax_cols = torch.arange(16, device=self.device) * 997 % vocab_size
        peaked[torch.arange(16, device=self.device), argmax_cols] = 28.0
        # Row 0 also tests tied argmax tokens covering p=0.95 (2 tokens -> 0.50 each)
        peaked[0, 50000] = 28.0
        p_peaked = torch.full((16,), 0.95, device=self.device, dtype=torch.float32)
        out_peaked = apply_top_k_top_p_cutedsl(peaked.clone(), None, p_peaked)
        ref_peaked = apply_top_k_top_p_pytorch(peaked.clone(), None, p_peaked)
        assert torch.equal(out_peaked, ref_peaked)
