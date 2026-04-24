from __future__ import annotations

from .gemm_base import GemmBase
from .inst import GemmInst
from tilelang.utils.language import (
    is_shared,
    is_full_region,
    is_metal_cooperative_tensor,
    is_metal_simdgroup,
    is_fragment,
)
from tilelang import tvm as tvm
from tvm.target import Target
from tvm.ir import Range
from tvm import tir
from tilelang import language as T
from tilelang.transform.simplify import _Simplify


class GemmMetal(GemmBase):
    def is_gemm_ss(self) -> bool:
        return is_shared(self.A) and is_shared(self.B)

    def infer_layout(self, target: Target, thread_nums: int):
        return {}

    def lower(
        self, layout_map: dict, target: Target, thread_bounds: Range, thread_var: tir.Var, mbar_phase_expr: tir.PrimExpr | None = None
    ):
        thread_nums = thread_bounds.extent
        m_warp, n_warp = self.policy.compute_warp_partition(self.M, self.N, thread_nums, target, GemmInst.METAL)
        warp_row_tiles = int(self.M // m_warp)
        warp_col_tiles = int(self.N // n_warp)

        from tilelang.intrinsics.metal_macro_generator import MPSIntrinEmitter, MPSSimdgroupEmitter
        from tilelang.jit.adapter.torch.metal import metal_gemm_backend

        A_region = self.ARegion
        B_region = self.BRegion
        C_region = self.CRegion

        C_buf = C_region.buffer

        # When C is in local.fragment / metal.simdgroup / metal.cooperative_tensor,
        # MetalFragmentTo{Simdgroup,CooperativeTensor} has already remapped the
        # scope and we dispatch on the buffer's own scope. When C is in shared
        # scope the rewrite pass did not touch it, so fall back to the env-var
        # selector — otherwise a shared-C kernel would silently use the MPP
        # path on M3 even with TILELANG_METAL_GEMM_BACKEND=simdgroup.
        c_scope_is_simdgroup = is_metal_simdgroup(C_buf) or (
            is_shared(C_buf) and metal_gemm_backend() == "simdgroup"
        )

        def _build_emitter(emitter_cls):
            return emitter_cls(
                a_dtype=self.in_dtype,
                b_dtype=self.in_dtype,
                accum_dtype=self.accum_dtype,
                a_transposed=self.trans_A,
                b_transposed=self.trans_B,
                block_row_warps=m_warp,
                block_col_warps=n_warp,
                warp_row_tiles=warp_row_tiles,
                warp_col_tiles=warp_col_tiles,
                chunk=self.chunk,
                thread_var=thread_var,
            )

        mps_emitter = (
            _build_emitter(MPSSimdgroupEmitter) if c_scope_is_simdgroup
            else _build_emitter(MPSIntrinEmitter)
        )

        in_dtype = self.in_dtype
        accum_dtype = self.accum_dtype
        warp_rows = mps_emitter.warp_rows
        warp_cols = mps_emitter.warp_cols
        num_simd_c = warp_rows * warp_cols
        block_K = mps_emitter.chunk
        micro_size_k = mps_emitter.micro_size_k

        clear_accum = self.clear_accum
        c_in_register = (
            is_metal_cooperative_tensor(C_buf)
            or is_metal_simdgroup(C_buf)
            or is_fragment(C_buf)
        )

        assert block_K >= micro_size_k, f"block_K ({block_K}) must be >= micro_size_k ({micro_size_k})"
        assert is_full_region(C_region), "Fragment output C must be a full region"
        assert c_in_register or is_shared(C_buf), (
            f"Metal GEMM requires C in local.fragment, metal.cooperative_tensor, "
            f"metal.simdgroup, or shared scope, got {C_buf.scope()}"
        )

        if self.is_gemm_ss():
            if c_in_register:
                if c_scope_is_simdgroup:

                    @T.prim_func
                    def _gemm_ss_register() -> None:
                        A_local = T.alloc_local((warp_rows * 64), in_dtype, scope="metal.simdgroup")
                        B_local = T.alloc_local((warp_cols * 64), in_dtype, scope="metal.simdgroup")
                        if clear_accum:
                            for _i in T.serial(num_simd_c):
                                T.make_filled_simdgroup_matrix(C_buf.data, _i, T.cast(0, accum_dtype), 8, 8)
                        for ki in T.serial(0, (block_K // micro_size_k)):
                            mps_emitter.ldmatrix_a(A_local, A_region, ki)
                            mps_emitter.ldmatrix_b(B_local, B_region, ki)
                            mps_emitter.mma(A_local, B_local, C_buf)

                else:

                    @T.prim_func
                    def _gemm_ss_register() -> None:
                        A_local = T.alloc_local((warp_rows * 512), in_dtype, scope="metal.cooperative_tensor")
                        B_local = T.alloc_local((warp_cols * 512), in_dtype, scope="metal.cooperative_tensor")
                        if clear_accum:
                            for _i in T.serial(num_simd_c):
                                T.cooperative_tensor_fill(C_buf.data, _i, T.cast(0, accum_dtype), 16, 16)
                        for ki in T.serial(0, (block_K // micro_size_k)):
                            mps_emitter.ldmatrix_a(A_local, A_region, ki)
                            mps_emitter.ldmatrix_b(B_local, B_region, ki)
                            mps_emitter.mma(A_local, B_local, C_buf)

                return _Simplify(_gemm_ss_register, inline_let=True)
            else:
                if c_scope_is_simdgroup:

                    @T.prim_func
                    def _gemm_ss_shared() -> None:
                        A_local = T.alloc_local((warp_rows * 64), in_dtype, scope="metal.simdgroup")
                        B_local = T.alloc_local((warp_cols * 64), in_dtype, scope="metal.simdgroup")
                        C_simd = T.alloc_local((num_simd_c * 64), accum_dtype, scope="metal.simdgroup")
                        if clear_accum:
                            for _i in T.serial(num_simd_c):
                                T.make_filled_simdgroup_matrix(C_simd.data, _i, T.cast(0, accum_dtype), 8, 8)
                        else:
                            mps_emitter.simd_load(C_simd, C_buf)
                        for ki in T.serial(0, (block_K // micro_size_k)):
                            mps_emitter.ldmatrix_a(A_local, A_region, ki)
                            mps_emitter.ldmatrix_b(B_local, B_region, ki)
                            mps_emitter.mma(A_local, B_local, C_simd)
                        mps_emitter.simd_store(C_simd, C_buf)

                else:

                    @T.prim_func
                    def _gemm_ss_shared() -> None:
                        A_local = T.alloc_local((warp_rows * 512), in_dtype, scope="metal.cooperative_tensor")
                        B_local = T.alloc_local((warp_cols * 512), in_dtype, scope="metal.cooperative_tensor")
                        C_ct = T.alloc_local((num_simd_c * 256), accum_dtype, scope="metal.cooperative_tensor")
                        if clear_accum:
                            for _i in T.serial(num_simd_c):
                                T.cooperative_tensor_fill(C_ct.data, _i, T.cast(0, accum_dtype), 16, 16)
                        else:
                            mps_emitter.simd_load(C_ct, C_buf)
                        for ki in T.serial(0, (block_K // micro_size_k)):
                            mps_emitter.ldmatrix_a(A_local, A_region, ki)
                            mps_emitter.ldmatrix_b(B_local, B_region, ki)
                            mps_emitter.mma(A_local, B_local, C_ct)
                        mps_emitter.simd_store(C_ct, C_buf)

                return _Simplify(_gemm_ss_shared, inline_let=True)
        else:
            raise ValueError(f"Unsupported gemm combination, A: {self.A.scope()}, B: {self.B.scope()}")
