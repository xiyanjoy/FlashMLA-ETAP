// Adapted from https://github.com/Dao-AILab/flash-attention/blob/main/hopper/utils.h

#pragma once

#include <assert.h>
#include <stdint.h>
#include <stdlib.h>

#include <cuda_fp8.h>
#include <cuda_bf16.h>

#include <cute/tensor.hpp>

#include <cutlass/array.h>
#include <cutlass/cutlass.h>
#include <cutlass/numeric_conversion.h>
#include <cutlass/numeric_types.h>


struct fp8x8 {
    __nv_fp8x4_e4m3 lo;
    __nv_fp8x4_e4m3 hi;
};

struct fp8x16 {
    fp8x8 lo;
    fp8x8 hi;
};

struct bf16x8 {
    __nv_bfloat162 a, b, c, d;
};

__device__ __forceinline__
bf16x8 cvt_fp8x8_bf16x8(const fp8x8 &inputs, const float &scale) {
    __nv_bfloat162 scale_bf162 = __float2bfloat162_rn(scale);

    #define DEQUANT_FP8x4(OUTPUT_BF16_LO, OUTPUT_BF16_HI, FP8x4) \
    { \
        float4 fp32x4 = (float4)(FP8x4); \
        OUTPUT_BF16_LO = __float22bfloat162_rn({fp32x4.x, fp32x4.y})*scale_bf162; \
        OUTPUT_BF16_HI = __float22bfloat162_rn({fp32x4.z, fp32x4.w})*scale_bf162; \
    }

    bf16x8 result;
    DEQUANT_FP8x4(result.a, result.b, inputs.lo);
    DEQUANT_FP8x4(result.c, result.d, inputs.hi);

    return result;
}

enum class L1CacheHint {
    NO_ALLOCATE,
    EVICT_FIRST,
    EVICT_NORMAL,
    EVICT_LAST
};

enum class L2PrefetchHint {
    B64,
    B128,
    B256
};

template<
    typename T,
    L1CacheHint l1_cache_hint,
    L2PrefetchHint l2_prefetch_hint
>
__device__ __forceinline__
T load_128b_from_gmem(const void* addr) {
    static_assert(sizeof(T) == 128/8);
    int4 ret;

    #define EXEC(L1_HINT_STR, L2_HINT_STR) { \
        asm volatile("ld.global.nc.L1::" L1_HINT_STR ".L2::" L2_HINT_STR ".v4.s32 {%0, %1, %2, %3}, [%4];" \
            : "=r"(ret.x), "=r"(ret.y), "=r"(ret.z), "=r"(ret.w) \
            : "l"(addr)); \
    }

    #define DISPATCH_L2(L1_HINT_STR) { \
        if constexpr(l2_prefetch_hint == L2PrefetchHint::B64) \
            EXEC(L1_HINT_STR, "64B") \
        else if constexpr(l2_prefetch_hint == L2PrefetchHint::B128) \
            EXEC(L1_HINT_STR, "128B") \
        else if constexpr(l2_prefetch_hint == L2PrefetchHint::B256) \
            EXEC(L1_HINT_STR, "256B") \
    }

    if constexpr(l1_cache_hint == L1CacheHint::NO_ALLOCATE)
        DISPATCH_L2("no_allocate")
    else if constexpr(l1_cache_hint == L1CacheHint::EVICT_FIRST)
        DISPATCH_L2("evict_first")
    else if constexpr(l1_cache_hint == L1CacheHint::EVICT_NORMAL)
        DISPATCH_L2("evict_normal")
    else if constexpr(l1_cache_hint == L1CacheHint::EVICT_LAST)
        DISPATCH_L2("evict_last")

    #undef EXEC
    #undef DISPATCH_L2
    return *reinterpret_cast<T*>(&ret);
}


////////////////////////////////////////////////////////////////////////////////////////////////////

namespace flash {

////////////////////////////////////////////////////////////////////////////////////////////////////

template<typename T>
struct MaxOp {
__device__ __forceinline__ T operator()(T const & x, T const & y) { return x > y ? x : y; }
};

template <>
struct MaxOp<float> {
// This is slightly faster
__device__ __forceinline__ float operator()(float const &x, float const &y) { return max(x, y); }
};

////////////////////////////////////////////////////////////////////////////////////////////////////

template<typename T>
struct SumOp {
__device__ __forceinline__ T operator()(T const & x, T const & y) { return x + y; }
};

////////////////////////////////////////////////////////////////////////////////////////////////////

template<int THREADS>
struct Allreduce {
    static_assert(THREADS == 32 || THREADS == 16 || THREADS == 8 || THREADS == 4);
    template<typename T, typename Operator>
    static __device__ __forceinline__ T run(T x, Operator &op) {
        constexpr int OFFSET = THREADS / 2;
        x = op(x, __shfl_xor_sync(uint32_t(-1), x, OFFSET));
        return Allreduce<OFFSET>::run(x, op);
    }
};

////////////////////////////////////////////////////////////////////////////////////////////////////

template<>
struct Allreduce<2> {
template<typename T, typename Operator>
static __device__ __forceinline__ T run(T x, Operator &op) {
    x = op(x, __shfl_xor_sync(uint32_t(-1), x, 1));
    return x;
}
};

////////////////////////////////////////////////////////////////////////////////////////////////////

template <bool zero_init=false, int wg_wait=0, bool arrive=true, bool commit=true, typename Tensor0, typename Tensor1, typename Tensor2, typename TiledMma>
__forceinline__ __device__ void gemm(TiledMma &tiled_mma, Tensor0 const &tCrA, Tensor1 const &tCrB, Tensor2 &tCrC) {
    constexpr bool Is_RS = !cute::is_base_of<cute::GMMA::DescriptorIterator, typename TiledMma::FrgTypeA>::value;
    // Need to cast away const on tCrA since warpgroup_fence_operand doesn't take const
    if constexpr (Is_RS) { cute::warpgroup_fence_operand(const_cast<Tensor0 &>(tCrA)); }
    warpgroup_fence_operand(tCrC);
    if constexpr (arrive) {
        warpgroup_arrive();
    }
    if constexpr (zero_init) {
        tiled_mma.accumulate_ = GMMA::ScaleOut::Zero;
        // Unroll the K mode manually to set scale D to 1
        CUTLASS_PRAGMA_UNROLL
        for (int k_block = 0; k_block < size<2>(tCrA); ++k_block) {
            cute::gemm(tiled_mma, tCrA(_,_,k_block), tCrB(_,_,k_block), tCrC);
            tiled_mma.accumulate_ = GMMA::ScaleOut::One;
        }
    } else {
        // cute::gemm(tiled_mma, tCrA, tCrB, tCrC);
        // Unroll the K mode manually to set scale D to 1
        CUTLASS_PRAGMA_UNROLL
        for (int k_block = 0; k_block < size<2>(tCrA); ++k_block) {
            cute::gemm(tiled_mma, tCrA(_,_,k_block), tCrB(_,_,k_block), tCrC);
            tiled_mma.accumulate_ = GMMA::ScaleOut::One;
        }
    }
    if constexpr (commit) {
        warpgroup_commit_batch();
    }
    if constexpr (wg_wait >= 0) { warpgroup_wait<wg_wait>(); }
    warpgroup_fence_operand(tCrC);
    if constexpr (Is_RS) { warpgroup_fence_operand(const_cast<Tensor0 &>(tCrA)); }
}

////////////////////////////////////////////////////////////////////////////////////////////////////

// For SM80, convert acc_layout from (MMA=4, MMA_M, MMA_N) to (nrow=(2, MMA_M), ncol=(2, MMA_N))
// For SM90, convert acc_layout from ((2, 2, V), MMA_M, MMA_N) to (nrow=(2, MMA_M), ncol=(2, V, MMA_N))
template<bool Transposed=false, typename Layout0>
__forceinline__ __device__ auto convert_layout_acc_rowcol(Layout0 acc_layout) {
    if constexpr (decltype(rank<0>(acc_layout))::value == 3) {  // SM90
        static_assert(decltype(size<0, 0>(acc_layout))::value == 2);
        static_assert(decltype(size<0, 1>(acc_layout))::value == 2);
        static_assert(decltype(rank(acc_layout))::value == 3);
        auto l = acc_layout;
        if constexpr (!Transposed) {
            return make_layout(make_layout(get<0, 1>(l), get<1>(l)), make_layout(get<0, 0>(l), get<0, 2>(l), get<2>(l)));
        } else {
             return make_layout(make_layout(get<0, 0>(l), get<0, 2>(l), get<2>(l)), make_layout(get<0, 1>(l), get<1>(l)));
        }

    } else {  // SM80
        static_assert(decltype(size<0>(acc_layout))::value == 4);
        static_assert(decltype(rank(acc_layout))::value == 3);
        auto l = logical_divide(acc_layout, Shape<_2>{});  // ((2, 2), MMA_M, MMA_N)
        if constexpr (!Transposed) {
            return make_layout(make_layout(get<0, 1>(l), get<1>(l)), make_layout(get<0, 0>(l), get<2>(l)));
        } else {
            return make_layout(make_layout(get<0, 0>(l), get<2>(l)), make_layout(get<0, 1>(l), get<1>(l)));
        }
    }
};

////////////////////////////////////////////////////////////////////////////////////////////////////

// For SM80, convert acc_layout from (MMA=4, MMA_M, MMA_N) to ((4, 2), MMA_M, MMA_N / 2)
// if using m16n8k16, or to (4, MMA_M, MMA_N) if using m16n8k8.
// For SM90, FP16/BF16, convert acc_layout from ((2, 2, N / 8), MMA_M, MMA_N) to ((2, 2, 2), MMA_M, (N / 16, MMA_N))
// For SM90, FP8, convert acc_layout from ((2, 2, N / 8), MMA_M, MMA_N) to ((4, 2, 2), MMA_M, (N / 32, MMA_N))
template<typename MMA_Traits, typename Layout0>
__forceinline__ __device__ auto convert_layout_acc_Aregs(Layout0 acc_layout) {
    using X = Underscore;
    if constexpr (decltype(rank<0>(acc_layout))::value == 3) {  // SM90
        static_assert(decltype(size<0, 0>(acc_layout))::value == 2);
        static_assert(decltype(size<0, 1>(acc_layout))::value == 2);
        static_assert(decltype(rank(acc_layout))::value == 3);
        static_assert(decltype(rank(get<0>(acc_layout)))::value == 3);
        if constexpr (sizeof(typename MMA_Traits::ValTypeA) == 2) {
            auto l = logical_divide(get<0, 2>(acc_layout), Tile<_2>{});  // ((2, N / 16))
            return make_layout(make_layout(get<0, 0>(acc_layout), get<0, 1>(acc_layout), get<0, 0>(l)), get<1>(acc_layout), coalesce(make_layout(get<0, 1>(l), get<2>(acc_layout))));
        } else {
            static_assert(sizeof(typename MMA_Traits::ValTypeA) == 1);
            static_assert(decltype(stride<0, 0>(acc_layout))::value == 1);
            static_assert(decltype(stride<0, 1>(acc_layout))::value == 2);
            auto l = logical_divide(get<0, 2>(acc_layout), Tile<Layout<Shape<_2, _2>>>{});  // (((2, 2), N / 32))
            // This combines the first two modes (<0, 0> and <0, 1>) into one mode.
            // Will require register shuffling later to be correct.
            return make_layout(make_layout(Layout<_4>{}, get<0, 0, 0>(l), get<0, 0, 1>(l)),
                               get<1>(acc_layout),
                               coalesce(make_layout(get<0, 1>(l), get<2>(acc_layout))));  // ((4, 2, 2), MMA_M, N / 32 * MMA_N)
            // This combination is right but doesn't work with register shuffling.
            // return make_layout(make_layout(coalesce(make_layout(get<0, 0>(acc_layout), get<0, 0, 0>(l))), get<0, 1>(acc_layout), get<0, 0, 1>(l)),
            //                    get<1>(acc_layout),
            //                    coalesce(make_layout(get<0, 1>(l), get<2>(acc_layout))));
        }
    } else {  // SM80
        static_assert(decltype(size<0>(acc_layout))::value == 4);
        static_assert(decltype(rank(acc_layout))::value == 3);
        constexpr int mma_shape_K = get<2>(typename MMA_Traits::Shape_MNK{});
        static_assert(mma_shape_K == 8 || mma_shape_K == 16);
        if constexpr (mma_shape_K == 8) {
            return acc_layout;
        } else {
            auto l = logical_divide(acc_layout, Shape<X, X, _2>{});  // (4, MMA_M, (2, MMA_N / 2)))
            return make_layout(make_layout(get<0>(l), get<2, 0>(l)), get<1>(l), get<2, 1>(l));
        }
    }
};

////////////////////////////////////////////////////////////////////////////////////////////////////

template <typename To_type, typename Engine, typename Layout>
__forceinline__ __device__ auto convert_type(Tensor<Engine, Layout> const &tensor) {
    using From_type = typename Engine::value_type;
    constexpr int numel = decltype(size(tensor))::value;
    cutlass::NumericArrayConverter<To_type, From_type, numel> convert_op;
    // HACK: this requires tensor to be "contiguous"
    auto frag = convert_op(*reinterpret_cast<const cutlass::Array<From_type, numel> *>(tensor.data()));
    return make_tensor(make_rmem_ptr<To_type>(&frag), tensor.layout());
}

////////////////////////////////////////////////////////////////////////////////////////////////////

// Blocks until all but N previous cp.async.commit_group operations have committed.
// This differs from cute::cp_async_wait in that when N = 0 we don't call cp.async.wait_all
// (which is equivalent to commit_group then wait_group 0).
// Instead we just call cp.async.wait_group 0, which is slightly faster.
// https://github.com/NVIDIA/cutlass/blob/master/include/cute/arch/copy_sm80.hpp#L113
template <int N>
CUTE_HOST_DEVICE
void cp_async_wait() {
#if defined(CUTE_ARCH_CP_ASYNC_SM80_ENABLED)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#endif
}

////////////////////////////////////////////////////////////////////////////////////////////////////

template <bool Is_even_MN=true, bool Is_even_K=true, bool Clear_OOB_MN=false, bool Clear_OOB_K=true,
          typename TiledCopy, typename Engine0, typename Layout0, typename Engine1, typename Layout1,
          typename Engine2, typename Layout2, typename Engine3, typename Layout3>
__forceinline__ __device__ void copy(TiledCopy tiled_copy, Tensor<Engine0, Layout0> const &S,
                            Tensor<Engine1, Layout1> &D, Tensor<Engine2, Layout2> const &identity_MN,
                            Tensor<Engine3, Layout3> const &predicate_K, const int max_MN=0) {
    CUTE_STATIC_ASSERT_V(rank(S) == Int<3>{});
    CUTE_STATIC_ASSERT_V(rank(D) == Int<3>{});
    CUTE_STATIC_ASSERT_V(size<0>(S) == size<0>(D));                     // MMA
    CUTE_STATIC_ASSERT_V(size<1>(S) == size<1>(D));                     // MMA_M
    CUTE_STATIC_ASSERT_V(size<2>(S) == size<2>(D));                     // MMA_K
    // There's no case where !Clear_OOB_K && Clear_OOB_MN
    static_assert(!(Clear_OOB_MN && !Clear_OOB_K));
    #pragma unroll
    for (int m = 0; m < size<1>(S); ++m) {
        if (Is_even_MN || get<0>(identity_MN(0, m, 0)) < max_MN) {
            #pragma unroll
            for (int k = 0; k < size<2>(S); ++k) {
                if (Is_even_K || predicate_K(k)) {
                    cute::copy(tiled_copy, S(_, m, k), D(_, m, k));
                } else if (Clear_OOB_K) {
                    cute::clear(D(_, m, k));
                }
            }
        } else if (Clear_OOB_MN) {
            cute::clear(D(_, m, _));
        }
    }
}

template <bool Is_even_MN=true, bool Clear_OOB_MN=false,
          typename TiledCopy0, typename TiledCopy1,
          typename Engine0, typename Layout0, typename Engine1, typename Layout1,
          typename Engine2, typename Layout2, typename Engine3, typename Layout3,
          typename Engine4, typename Layout4, typename Engine5, typename Layout5,
          typename Engine6, typename Layout6, typename Engine7, typename Layout7>
__forceinline__ __device__ void g2r_dequant_r2s(
                        TiledCopy0 tiled_copy_nope, TiledCopy1 tiled_copy_rope,
                        Tensor<Engine0, Layout0> &tKgK_nope,  // (16, 2, 8)
                        Tensor<Engine1, Layout1> &tKgK_rope,  // (16, 2, 2), in fp8
                        Tensor<Engine2, Layout2> &gK_nope_scale,  // (kBlockN, 4 * kHeadDimV / groupSize)
                        Tensor<Engine3, Layout3> &tKrK_nope,  // (16, 2, 8)
                        Tensor<Engine4, Layout4> &tKrK_rope,  // (16, 2, 2), in fp8
                        float4* scales,  // (2)
                        Tensor<Engine5, Layout5> &sK,  // (kBlockN, kHeadDim)
                        Tensor<Engine6, Layout6> const &identity_MN_nope, Tensor<Engine7, Layout7> const &identity_MN_rope,
                        int64_t offset_k, int tidx_in_wrapgroup, const int max_MN=0) {
    tKgK_nope.data() = tKgK_nope.data() + offset_k;
    tKgK_rope.data() = tKgK_rope.data() + offset_k;
    gK_nope_scale.data() = gK_nope_scale.data() + offset_k;
    int lane_idx = tidx_in_wrapgroup % 32;

    // nope g2r
    #pragma unroll
    for (int m = 0; m < size<1>(tKgK_nope); ++m) {
        if (Is_even_MN || get<0>(identity_MN_nope(0, m, 0)) < max_MN) {
            #pragma unroll
            for (int k = 0; k < size<2>(tKgK_nope); ++k) {
                *(reinterpret_cast<fp8x16*>(tKrK_nope(_, m, k).data())) = load_128b_from_gmem<fp8x16, L1CacheHint::EVICT_LAST, L2PrefetchHint::B128>(
                    reinterpret_cast<void*>(tKgK_nope(_, m, k).data().get())
                );
            }
        } else {
            cute::clear(tKrK_nope(_, m, _));
        }
    }
    // scale g2r
    #pragma unroll
    for (int m = 0; m < size<1>(tKgK_nope); ++m) {
        if (Is_even_MN || get<0>(identity_MN_nope(0, m, 0)) < max_MN) {
            scales[m] = load_128b_from_gmem<float4, L1CacheHint::EVICT_LAST, L2PrefetchHint::B128>(
                &gK_nope_scale(32 * m + tidx_in_wrapgroup / 32 * 8 + tidx_in_wrapgroup % 8, 0));
        } else {
            scales[m] = make_float4(0.0, 0.0, 0.0, 0.0);
        }
    }
    // rope g2r
    #pragma unroll
    for (int m = 0; m < size<1>(tKgK_rope); ++m) {
        if (Is_even_MN || get<0>(identity_MN_rope(0, m, 0)) < max_MN) {
            #pragma unroll
            for (int k = 0; k < size<2>(tKgK_rope); ++k) {
                *(reinterpret_cast<fp8x16*>(tKrK_rope(_, m, k).data())) = load_128b_from_gmem<fp8x16, L1CacheHint::EVICT_LAST, L2PrefetchHint::B128>(
                    reinterpret_cast<void*>(tKgK_rope(_, m, k).data().get())
                );
            }
        } else {
            cute::clear(tKrK_rope(_, m, _));
        }
    }

    // dequant + r2s
    #pragma unroll
    for (int m = 0; m < size<1>(tKrK_nope); ++m) {
        #pragma unroll
        for (int k = 0; k < size<2>(tKrK_nope); ++k) {
            fp8x16 cur_fp8x16 = *(reinterpret_cast<fp8x16*>(tKrK_nope(_, m, k).data()));
            float scale = k < 4 ? (k < 2 ? scales[m].x : scales[m].y) : (k < 6 ? scales[m].z : scales[m].w);
            auto dequant_and_save_bf16x8 = [&](const fp8x8 &data, int offset) {
                bf16x8 cur_bf16x8 = cvt_fp8x8_bf16x8(data, scale);
                int smem_m = 32 * m + tidx_in_wrapgroup / 32 * 8 + tidx_in_wrapgroup % 8;
                int smem_k = k * 64 + lane_idx / 8 * 16 + offset;
                *(reinterpret_cast<__int128_t*>(&sK(smem_m, smem_k))) = *(__int128_t*)&cur_bf16x8;
            };
            dequant_and_save_bf16x8(cur_fp8x16.lo, 0);
            dequant_and_save_bf16x8(cur_fp8x16.hi, 8);
        }
    }
    // r2s
    #pragma unroll
    for (int m = 0; m < size<1>(tKrK_rope); ++m) {
        #pragma unroll
        for (int k = 0; k < size<2>(tKrK_rope); ++k) {
            int smem_m = 32 * m + tidx_in_wrapgroup / 32 * 8 + tidx_in_wrapgroup % 8;
            int smem_k = 512 + k * 32 + lane_idx / 8 * 8;
            uint128_t cur_uint128 = *(reinterpret_cast<uint128_t*>(tKrK_rope(_, m, k).data()));
            *(reinterpret_cast<uint128_t*>(&sK(smem_m, smem_k))) = cur_uint128;
        }
    }

    tKgK_nope.data() = tKgK_nope.data() + -offset_k;
    gK_nope_scale.data() = gK_nope_scale.data() + -offset_k;
    tKgK_rope.data() = tKgK_rope.data() + -offset_k;
}

template <bool Is_even_MN=true, bool Clear_OOB_MN=false,
          typename TiledCopy0, typename TiledCopy1,
          typename Engine0, typename Layout0, typename Engine1, typename Layout1,
          typename Engine2, typename Layout2, typename Engine3, typename Layout3,
          typename Engine4, typename Layout4, typename Engine5, typename Layout5,
          typename Engine6, typename Layout6, typename Engine7, typename Layout7>
__forceinline__ __device__ void g2r(
                        TiledCopy0 tiled_copy_nope, TiledCopy1 tiled_copy_rope,
                        Tensor<Engine0, Layout0> &tKgK_nope,  // (16, 2, 8)
                        Tensor<Engine1, Layout1> &tKgK_rope,  // (16, 2, 2), in fp8
                        Tensor<Engine2, Layout2> &gK_nope_scale,  // (kBlockN, 4 * kHeadDimV / groupSize)
                        Tensor<Engine3, Layout3> &tKrK_nope,  // (16, 2, 8)
                        Tensor<Engine4, Layout4> &tKrK_rope,  // (16, 2, 2), in fp8
                        float4* scales,  // (2)
                        Tensor<Engine5, Layout5> &sK,  // (kBlockN, kHeadDim)
                        Tensor<Engine6, Layout6> const &identity_MN_nope, Tensor<Engine7, Layout7> const &identity_MN_rope,
                        int64_t offset_k, int tidx_in_wrapgroup, const int max_MN=0) {
    tKgK_nope.data() = tKgK_nope.data() + offset_k;
    tKgK_rope.data() = tKgK_rope.data() + offset_k;
    gK_nope_scale.data() = gK_nope_scale.data() + offset_k;
    int lane_idx = tidx_in_wrapgroup % 32;

    // g2r
    #pragma unroll
    for (int m = 0; m < size<1>(tKgK_nope); ++m) {
        if (Is_even_MN || get<0>(identity_MN_nope(0, m, 0)) < max_MN) {
            #pragma unroll
            for (int k = 0; k < size<2>(tKgK_nope); ++k) {
                *(reinterpret_cast<fp8x16*>(tKrK_nope(_, m, k).data())) = load_128b_from_gmem<fp8x16, L1CacheHint::EVICT_LAST, L2PrefetchHint::B128>(
                    reinterpret_cast<void*>(tKgK_nope(_, m, k).data().get())
                );
            }
        } else {
            cute::clear(tKrK_nope(_, m, _));
        }
    }
    #pragma unroll
    for (int m = 0; m < size<1>(tKgK_rope); ++m) {
        if (Is_even_MN || get<0>(identity_MN_rope(0, m, 0)) < max_MN) {
            #pragma unroll
            for (int k = 0; k < size<2>(tKgK_rope); ++k) {
                *(reinterpret_cast<fp8x16*>(tKrK_rope(_, m, k).data())) = load_128b_from_gmem<fp8x16, L1CacheHint::EVICT_LAST, L2PrefetchHint::B128>(
                    reinterpret_cast<void*>(tKgK_rope(_, m, k).data().get())
                );
            }
        } else {
            cute::clear(tKrK_rope(_, m, _));
        }
    }
}

template <bool Is_even_MN=true, bool Clear_OOB_MN=false,
          typename TiledCopy0, typename TiledCopy1,
          typename Engine0, typename Layout0, typename Engine1, typename Layout1,
          typename Engine2, typename Layout2, typename Engine3, typename Layout3,
          typename Engine4, typename Layout4, typename Engine5, typename Layout5,
          typename Engine6, typename Layout6, typename Engine7, typename Layout7>
__forceinline__ __device__ void dequant_r2s(
                        TiledCopy0 tiled_copy_nope, TiledCopy1 tiled_copy_rope,
                        Tensor<Engine0, Layout0> &tKgK_nope,  // (16, 2, 8)
                        Tensor<Engine1, Layout1> &tKgK_rope,  // (16, 2, 2), in fp8
                        Tensor<Engine2, Layout2> &gK_nope_scale,  // (kBlockN, 4 * kHeadDimV / groupSize)
                        Tensor<Engine3, Layout3> &tKrK_nope,  // (16, 2, 8)
                        Tensor<Engine4, Layout4> &tKrK_rope,  // (16, 2, 2), in fp8
                        float4* scales,  // (2)
                        Tensor<Engine5, Layout5> &sK,  // (kBlockN, kHeadDim)
                        Tensor<Engine6, Layout6> const &identity_MN_nope, Tensor<Engine7, Layout7> const &identity_MN_rope,
                        int64_t offset_k, int tidx_in_wrapgroup, const int max_MN=0) {
    int lane_idx = tidx_in_wrapgroup % 32;

    // scale g2r
    // put it here will be faster
    #pragma unroll
    for (int m = 0; m < size<1>(tKgK_nope); ++m) {
        if (Is_even_MN || get<0>(identity_MN_nope(0, m, 0)) < max_MN) {
            scales[m] = load_128b_from_gmem<float4, L1CacheHint::EVICT_LAST, L2PrefetchHint::B128>(
                &gK_nope_scale(32 * m + tidx_in_wrapgroup / 32 * 8 + tidx_in_wrapgroup % 8, 0));
        } else {
            scales[m] = make_float4(0.0, 0.0, 0.0, 0.0);
        }
    }

    // dequant + r2s
    #pragma unroll
    for (int m = 0; m < size<1>(tKrK_nope); ++m) {
        #pragma unroll
        for (int k = 0; k < size<2>(tKrK_nope); ++k) {
            fp8x16 cur_fp8x16 = *(reinterpret_cast<fp8x16*>(tKrK_nope(_, m, k).data()));
            float scale = k < 4 ? (k < 2 ? scales[m].x : scales[m].y) : (k < 6 ? scales[m].z : scales[m].w);
            auto dequant_and_save_bf16x8 = [&](const fp8x8 &data, int offset) {
                bf16x8 cur_bf16x8 = cvt_fp8x8_bf16x8(data, scale);
                int smem_m = 32 * m + tidx_in_wrapgroup / 32 * 8 + tidx_in_wrapgroup % 8;
                int smem_k = k * 64 + lane_idx / 8 * 16 + offset;
                *(reinterpret_cast<__int128_t*>(&sK(smem_m, smem_k))) = *(__int128_t*)&cur_bf16x8;
            };
            dequant_and_save_bf16x8(cur_fp8x16.lo, 0);
            dequant_and_save_bf16x8(cur_fp8x16.hi, 8);
        }
    }
    // r2s
    #pragma unroll
    for (int m = 0; m < size<1>(tKrK_rope); ++m) {
        #pragma unroll
        for (int k = 0; k < size<2>(tKrK_rope); ++k) {
            int smem_m = 32 * m + tidx_in_wrapgroup / 32 * 8 + tidx_in_wrapgroup % 8;
            int smem_k = 512 + k * 32 + lane_idx / 8 * 8;
            uint128_t cur_uint128 = *(reinterpret_cast<uint128_t*>(tKrK_rope(_, m, k).data()));
            *(reinterpret_cast<uint128_t*>(&sK(smem_m, smem_k))) = cur_uint128;
        }
    }

    tKgK_nope.data() = tKgK_nope.data() + -offset_k;
    gK_nope_scale.data() = gK_nope_scale.data() + -offset_k;
    tKgK_rope.data() = tKgK_rope.data() + -offset_k;
}

////////////////////////////////////////////////////////////////////////////////////////////////////

}  // namespace flash
