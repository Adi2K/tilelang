from __future__ import annotations
from functools import wraps
from typing import Callable

import torch
from tvm import tir

from tilelang import tvm as tvm

from ..base import BaseKernelAdapter
from tilelang.engine.param import KernelParam


class MetalKernelAdapter(BaseKernelAdapter):
    def __init__(
        self,
        params: list[KernelParam],
        result_idx: list[int],
        #  target: Union[str, Target],
        func_or_mod: tir.PrimFunc | tvm.IRModule,
        #  host_mod: Optional[tvm.IRModule] = None,
        device_mod: tvm.IRModule | None = None,
        kernel_global_source: str | None = None,
        verbose: bool = False,
        #  pass_configs: Optional[Dict[str, Any]] = None,
        #  compile_flags: Optional[List[str]] = None
    ):
        self.kernel_global_source = kernel_global_source
        if isinstance(func_or_mod, tir.PrimFunc):
            func_name = func_or_mod.attrs["global_symbol"]
        else:
            func_name = func_or_mod.__name__
        self.kernel_name = func_name + "_kernel"
        self.verbose = verbose

        self.block_info = [1, 1, 1]
        self.grid_info = [1, 1, 1]

        for var, func in device_mod.functions.items():
            assert var.name_hint == self.kernel_name
            thread_extent = func.attrs["thread_extent"]
            for tag, extent in thread_extent.items():
                if "threadIdx" in tag:
                    self.block_info["xyz".index(tag[-1])] = extent
                elif "blockIdx" in tag:
                    self.grid_info["xyz".index(tag[-1])] = extent
            break
        else:
            raise AssertionError(f"no kernel with name {func_name}")

        # print(self.block_info, self.grid_info)
        super().__init__(func_or_mod, result_idx=result_idx, params=params)

    _kernel = None

    def get_kernel_source(self, kernel_only: bool = True) -> str:
        return self.kernel_global_source

    def _convert_torch_func(self) -> Callable:
        if self._kernel is None:
            _kernel = getattr(torch.mps.compile_shader(self.kernel_global_source), self.kernel_name)
            _threads = [x * y for (x, y) in zip(self.block_info, self.grid_info)]

            @wraps(_kernel)
            def launcher(*args: torch.Tensor):
                return _kernel(
                    *args,
                    threads=_threads,
                    group_size=self.block_info,
                )

            self._kernel = launcher

        return self._kernel


# ---------------------------------------------------------------------------
# Backend selection for T.gemm Metal lowering
# ---------------------------------------------------------------------------

import os as _os
from functools import lru_cache as _lru_cache

_ENV_VAR = "TILELANG_METAL_GEMM_BACKEND"
_VALID_BACKENDS = ("simdgroup", "cooperative_tensor", "auto")


@_lru_cache(maxsize=1)
def metal_gemm_backend() -> str:
    """Return the active Metal T.gemm lowering backend.

    Reads TILELANG_METAL_GEMM_BACKEND env var. Values:
      - "simdgroup"           : use simdgroup_matrix (M1–M5, always works).
      - "cooperative_tensor"  : use MPP matmul2d (M5+ NAX only).
      - "auto" (default)      : probe at first call; pick cooperative_tensor
                                if MPP matmul2d compiles, else simdgroup.

    Cached with lru_cache so the probe runs at most once per process.
    """
    raw = _os.environ.get(_ENV_VAR, "auto").strip().lower()
    if raw not in _VALID_BACKENDS:
        raise ValueError(
            f"{_ENV_VAR}={raw!r} is not one of {_VALID_BACKENDS}"
        )
    if raw != "auto":
        return raw
    return _probe_cooperative_tensor_support()


def _probe_cooperative_tensor_support() -> str:
    """One-shot compile of a trivial MPP matmul2d snippet; fall back to
    simdgroup if it doesn't compile. This is the cheap alternative to
    linking against MTLDevice for family detection from Python."""
    probe_msl = """
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
kernel void __probe() {
    constexpr auto __d = mpp::tensor_ops::matmul2d_descriptor(
        16, 16, 32, false, false, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<__d, metal::execution_simdgroups<1>> __op;
    auto __ct_a = __op.get_left_input_cooperative_tensor<half, half, float>();
    (void)__ct_a;
}
"""
    import subprocess, tempfile, pathlib as _pl
    with tempfile.TemporaryDirectory() as td:
        p = _pl.Path(td)
        (p / "probe.metal").write_text(probe_msl)
        try:
            res = subprocess.run(
                ["xcrun", "metal", "-x", "metal", "-c",
                 "-std=metal4.0",
                 str(p / "probe.metal"),
                 "-o", str(p / "probe.air")],
                capture_output=True, timeout=15,
            )
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return "simdgroup"
        if res.returncode == 0:
            return "cooperative_tensor"
        return "simdgroup"
