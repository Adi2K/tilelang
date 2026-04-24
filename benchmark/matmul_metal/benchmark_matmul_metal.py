import argparse
import logging
import os
import time

import torch

import tilelang
import tilelang.language as T

logging.getLogger("tilelang").setLevel(logging.WARNING)

BACKEND_ENV_VAR = "TILELANG_METAL_GEMM_BACKEND"

BLOCK_CONFIGS = [
    (16, 16, 16),
    (32, 32, 16),
    (32, 32, 32),
    (64, 64, 32),
]


@tilelang.jit
def matmul_simdgroup(M, N, K, block_M=64, block_N=64, block_K=32, dtype=T.float16, accum_dtype=T.float32):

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


def _tflops(M, N, K, seconds):
    return 2.0 * M * N * K / seconds / 1e12


def _bench(fn, warmup, repeats):
    for _ in range(warmup):
        fn()
    torch.mps.synchronize()
    t0 = time.perf_counter()
    for _ in range(repeats):
        fn()
    torch.mps.synchronize()
    return (time.perf_counter() - t0) / repeats


def bench_torch_mps(M, N, K, warmup, repeats):
    a = torch.randn(M, K, dtype=torch.float16, device="mps")
    b = torch.randn(K, N, dtype=torch.float16, device="mps")
    avg_s = _bench(lambda: torch.mm(a, b), warmup, repeats)
    return _tflops(M, N, K, avg_s)


def bench_tilelang(M, N, K, block_M, block_N, block_K, warmup, repeats):
    kernel = matmul_simdgroup(M, N, K, block_M, block_N, block_K)
    a = torch.randn(M, K, dtype=torch.float16, device="mps")
    b = torch.randn(K, N, dtype=torch.float16, device="mps")
    c = torch.zeros(M, N, dtype=torch.float32, device="mps")
    avg_s = _bench(lambda: kernel(a, b, c), warmup, repeats)
    return _tflops(M, N, K, avg_s)


def _run_backend_sweep(backend, M, N, K, ref_tflops, configs, warmup, repeats, sweep):
    """Run the per-config TileLang benchmark loop for a single backend.

    Returns (best_tflops, best_config) for optional downstream reporting.
    Any exception inside the loop (e.g. cooperative_tensor failing to
    compile on M3) is caught and printed so the outer sweep can continue.
    """
    print(f"{'block (M,N,K)':>16s} | {'TileLang':>14s} | {'Ratio':>6s}")
    print("-" * 44)

    best_tflops = 0.0
    best_config = configs[0]
    for bM, bN, bK in configs:
        try:
            tl = bench_tilelang(M, N, K, bM, bN, bK, warmup, repeats)
            ratio = tl / ref_tflops * 100
            if tl > best_tflops:
                best_tflops = tl
                best_config = (bM, bN, bK)
            print(f"{f'({bM},{bN},{bK})':>16s} | {tl:>10.1f} TFLOPS | {ratio:>5.0f}%")
        except Exception as e:
            print(f"{f'({bM},{bN},{bK})':>16s} | {'FAILED':>14s} | "
                  f"compile failed: {type(e).__name__}: {e}")

    if sweep:
        print()
        print(f"Best config: {best_config}")
        print(f"Best TFlops: {best_tflops:.1f}")
        print(f"Reference TFlops (PyTorch MPS): {ref_tflops:.1f}")

    return best_tflops, best_config


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Metal GEMM Benchmark (simdgroup)")
    parser.add_argument("--m", type=int, default=4096)
    parser.add_argument("--n", type=int, default=4096)
    parser.add_argument("--k", type=int, default=4096)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--sweep", action="store_true", help="Sweep all block configs instead of using default (64,64,32)")
    parser.add_argument(
        "--backend",
        choices=("simdgroup", "cooperative_tensor", "auto", "all"),
        default="all",
        help="T.gemm Metal backend. 'all' sweeps simdgroup then cooperative_tensor.",
    )
    args = parser.parse_args()

    M, N, K = args.m, args.n, args.k

    print(f"torch:    {torch.__version__}")
    print(f"tilelang: {tilelang.__version__}")
    print(f"MPS:      {torch.backends.mps.is_available()}")
    print(f"M={M}, N={N}, K={K}, warmup={args.warmup}, repeats={args.repeats}")
    print()

    ref_tflops = bench_torch_mps(M, N, K, args.warmup, args.repeats)
    print(f"PyTorch MPS (torch.mm fp16): {ref_tflops:.1f} TFLOPS")
    print()

    configs = BLOCK_CONFIGS if args.sweep else [(64, 64, 32)]

    backends_to_sweep = (
        ["simdgroup", "cooperative_tensor"] if args.backend == "all" else [args.backend]
    )

    for backend in backends_to_sweep:
        prev = os.environ.get(BACKEND_ENV_VAR)
        prev_disable_cache = os.environ.get("TILELANG_DISABLE_CACHE")
        os.environ[BACKEND_ENV_VAR] = backend
        # Force a full recompile: tilelang's KernelCache._memory_cache key
        # does not include TILELANG_METAL_GEMM_BACKEND, so the second
        # backend of a sweep would otherwise hit the cached kernel from the
        # first backend and report its numbers under the wrong label.
        os.environ["TILELANG_DISABLE_CACHE"] = "1"
        try:
            from tilelang.jit.adapter.torch.metal import metal_gemm_backend
            metal_gemm_backend.cache_clear()
            matmul_simdgroup._kernel_cache.clear()
            matmul_simdgroup._tuner_cache.clear()

            print(f"=== backend={backend} ===")
            _run_backend_sweep(
                backend, M, N, K, ref_tflops, configs,
                args.warmup, args.repeats, args.sweep,
            )
            print()
        finally:
            if prev is None:
                os.environ.pop(BACKEND_ENV_VAR, None)
            else:
                os.environ[BACKEND_ENV_VAR] = prev
            if prev_disable_cache is None:
                os.environ.pop("TILELANG_DISABLE_CACHE", None)
            else:
                os.environ["TILELANG_DISABLE_CACHE"] = prev_disable_cache
            from tilelang.jit.adapter.torch.metal import metal_gemm_backend
            metal_gemm_backend.cache_clear()
