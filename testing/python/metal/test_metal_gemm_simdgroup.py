"""Test the simdgroup_matrix T.gemm path (pre-M5 fallback).

Forces TILELANG_METAL_GEMM_BACKEND=simdgroup so this test exercises the
Apple-M1-through-M4 path. Mirrors test_metal_gemm_v2.py's assert harness
and shape grid so results are directly comparable.

Note on block sizes: blocks smaller than 32 in either M or N with
threads=128 trip the GemmWarpPolicy check (which assumes a 16x16
micro-tile and therefore cannot partition 4 warps across a 16x16 block,
even though simdgroup's 8x8 micro-tile would allow a 2x2 warp layout).
Smallest working shape here matches test_metal_gemm_v2.py's minimum of
32x32x32.
"""

import os
import tilelang
from tilelang import tvm as tvm
import tilelang.testing
import tilelang.language as T
import torch


@tilelang.jit
def matmul_gemm_simdgroup(M, N, K, block_M, block_N, block_K, dtype=T.float16, accum_dtype=T.float32):
    @T.prim_func
    def gemm_kernel(
        A: T.Tensor((M, K), dtype),
        B: T.Tensor((K, N), dtype),
        C: T.Tensor((M, N), accum_dtype),
    ):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=128) as (bx, by):
            A_shared = T.alloc_shared((block_M, block_K), dtype, scope="shared")
            B_shared = T.alloc_shared((block_K, block_N), dtype, scope="shared")
            C_local = T.alloc_fragment((block_M, block_N), accum_dtype)

            T.clear(C_local)

            for ko in T.Pipelined(T.ceildiv(K, block_K), num_stages=0):
                T.copy(A[by * block_M, ko * block_K], A_shared)
                T.copy(B[ko * block_K, bx * block_N], B_shared)

                T.gemm(A_shared, B_shared, C_local)

            T.copy(C_local, C[by * block_M, bx * block_N])

    return gemm_kernel


def _assert_simdgroup_gemm(
    M, N, K, block_M, block_N, block_K,
    dtype=T.float16, accum_dtype=T.float32, atol=1e-2,
):
    prev = os.environ.get("TILELANG_METAL_GEMM_BACKEND")
    os.environ["TILELANG_METAL_GEMM_BACKEND"] = "simdgroup"
    try:
        from tilelang.jit.adapter.torch.metal import metal_gemm_backend
        metal_gemm_backend.cache_clear()

        jit_kernel = matmul_gemm_simdgroup(M, N, K, block_M, block_N, block_K, dtype=dtype, accum_dtype=accum_dtype)

        # Assert the emitted MSL uses the simdgroup path
        assert "simdgroup_multiply_accumulate" in jit_kernel.kernel_source, (
            "simdgroup backend but no simdgroup_multiply_accumulate in MSL"
        )
        assert "mpp::tensor_ops::matmul2d" not in jit_kernel.kernel_source, (
            "simdgroup backend leaked mpp::tensor_ops::matmul2d in MSL"
        )

        torch_dtype = dtype.as_torch()
        torch_accum_dtype = accum_dtype.as_torch()
        a = torch.randn(M, K, dtype=torch_dtype, device="mps")
        b = torch.randn(K, N, dtype=torch_dtype, device="mps")
        c = torch.zeros(M, N, dtype=torch_accum_dtype, device="mps")

        jit_kernel(a, b, c)

        ref = a.to(torch_accum_dtype) @ b.to(torch_accum_dtype)
        assert torch.allclose(ref, c, atol=atol), (
            f"Result mismatch for M={M}, N={N}, K={K}, "
            f"block=({block_M},{block_N},{block_K}), dtype={dtype}\n"
            f"max diff: {(ref - c).abs().max().item()}"
        )
    finally:
        if prev is None:
            os.environ.pop("TILELANG_METAL_GEMM_BACKEND", None)
        else:
            os.environ["TILELANG_METAL_GEMM_BACKEND"] = prev
        from tilelang.jit.adapter.torch.metal import metal_gemm_backend
        metal_gemm_backend.cache_clear()


@tilelang.testing.requires_metal
def test_simdgroup_gemm_32x32x32():
    _assert_simdgroup_gemm(128, 128, 128, 32, 32, 32)


@tilelang.testing.requires_metal
def test_simdgroup_gemm_64x64x32():
    _assert_simdgroup_gemm(128, 128, 128, 64, 64, 32)


@tilelang.testing.requires_metal
def test_simdgroup_gemm_1024():
    _assert_simdgroup_gemm(1024, 1024, 1024, 64, 64, 32, atol=1.0)


if __name__ == "__main__":
    if torch.mps.is_available():
        tilelang.testing.main()
