//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___COOP___WARPSPEED_LOOK_AHEAD_H
#define _CUDA___COOP___WARPSPEED_LOOK_AHEAD_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#if _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS)

#  include <cuda/__coop/__warpspeed/tile_state.h>
#  include <cuda/__coop/__warpspeed/warp_reduce.h>
#  include <cuda/__functional/operator_properties.h>
#  include <cuda/__ptx/instructions/get_sreg.h>
#  include <cuda/std/__bit/popcount.h>
#  include <cuda/std/__type_traits/always_false.h>
#  include <cuda/std/__type_traits/is_same.h>
#  include <cuda/std/cstdint>

#  include <nv/target>

#  include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_COOP

namespace __warpspeed
{
// __warp_load_lookahead loads tmp states:
//   __idx_tile_cur + [0; 32 * _NumTileStatesPerThread[
//
// The states are loaded in lane order and warp-strided:
//
// __out_tile_states[0] contains:
//   Lane 0:  __idx_tile_cur + 0
//   Lane 1:  __idx_tile_cur + 1
//   ...
//   Lane 31: __idx_tile_cur + 31
//
// __out_tile_states[1] contains:
//   Lane 0: __idx_tile_cur + 32
//   ...
//   Lane 31 __idx_tile_cur + 63
//
// If the index __idx_tile_cur + ii of the loaded state is equal to or exceeds __idx_tile_next, i.e., __idx_tile_cur +
// ii >= __idx_tile_next, then the state is not loaded from memory and set to empty.
template <int _NumTileStatesPerThread, class _AccumT>
_CCCL_DEVICE_API void __warp_load_lookahead(
  int __lane,
  __tile_state<_AccumT> (&__out_tile_states)[_NumTileStatesPerThread],
  __tile_state<_AccumT>* __tile_states,
  int __idx_tile_cur,
  int __idx_tile_next,
  int __num_tiles)
{
  for (int __i = 0; __i < _NumTileStatesPerThread; ++__i)
  {
    const int __displacement = 32 * __i + __lane;
    if (__displacement < __idx_tile_next - __idx_tile_cur)
    {
      const int __idx_tile_lookahead = __idx_tile_cur + __displacement;
      __out_tile_states[__i] =
        ::cuda::__coop::__warpspeed::__load_tile_aggregate(__tile_states, __idx_tile_lookahead, __num_tiles);
    }
    else
    { // If we are looking ahead of __idx_tile_next, then set state to empty
      __out_tile_states[__i].__state_ = __scan_state::__empty;
    }
  }
}

// CUB reduces the tile aggregates of a part of a warp with shuffles before SM80, which need the warp reductions of CUB.
// No cooperative algorithm looks ahead there.
//! @brief Whether the lookahead can reduce tile aggregates of type @c _Tp before SM80. Only device code tells for
//! certain.
template <class _Tp>
inline constexpr bool __is_supported_before_sm80_v = !_CCCL_DEVICE_COMPILATION() || ::cuda::std::__always_false_v<_Tp>;

// __warp_incremental_lookahead takes the latest known __aggr_exclusive_cta_prev and its tile index, __idx_tile_prev
// (which's aggregate is NOT included in __aggr_exclusive_cta_prev), and computes the exclusive aggregate for the next
// tile of interest, __idx_tile_next (where the returned value will NOT include the aggregate of __idx_tile_next).
//
// It does so by loading states in chunks of 32 * _NumTileStatesPerThread elements, starting from __idx_tile_prev + 1.
// From the chunk of states, it tries to advance its knowledge of the exclusive aggregate as much as possible. It loops
// until it can calculate the value of the exclusive aggregate from the preceding states.
//
// The tile states hold aggregates of type _TileAggrT, which are accumulated in _AccumT. _AccumT can be a wider type
// than _TileAggrT: the tile aggregates of up to 32 consecutive tiles are reduced in _TileAggrT, and only the result of
// that reduction is accumulated with __scan_op(_AccumT, _TileAggrT).
//
// The function must be called from a single warp, by the thread of its lane __lane. All other passed arguments must be
// warp-uniform.
template <int _NumTileStatesPerThread, bool _HasPrefix = false, class _TileAggrT, class _AccumT, class _ScanOp>
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE _AccumT __warp_incremental_lookahead(
  const int __lane,
  __tile_state<_TileAggrT>* __tile_states,
  const int __idx_tile_prev,
  const _AccumT __aggr_exclusive_cta_prev,
  const int __idx_tile_next,
  _ScanOp& __scan_op,
  const int __num_tiles)
{
  // CUB reduces the tile aggregates of other operators and types with the warp reductions of CUB
  static_assert(::cuda::__is_cuda_std_plus_v<_ScanOp, _TileAggrT>
                  && (::cuda::std::is_same_v<_TileAggrT, ::cuda::std::uint32_t>
                      || ::cuda::std::is_same_v<_TileAggrT, ::cuda::std::uint64_t>),
                "The lookahead only sums tile aggregates of 32-bit and 64-bit unsigned integers");
  [[maybe_unused]] const ::cuda::std::uint32_t __lanemask_eq = ::cuda::ptx::get_sreg_lanemask_eq();

  int __idx_tile_cur               = __idx_tile_prev;
  _AccumT __aggr_exclusive_cta_cur = __aggr_exclusive_cta_prev;

  while (__idx_tile_cur < __idx_tile_next)
  {
    __tile_state<_TileAggrT> __tmp_states[_NumTileStatesPerThread];
    ::cuda::__coop::__warpspeed::__warp_load_lookahead(
      __lane, __tmp_states, __tile_states, __idx_tile_cur, __idx_tile_next, __num_tiles);

    for (int __idx = 0; __idx < _NumTileStatesPerThread; ++__idx)
    {
      // Bitmask with 1 bits indicating which lane has a tile aggregate
      const ::cuda::std::uint32_t __warp_has_aggregate_mask =
        ::__ballot_sync(0xffffffffu, __tmp_states[__idx].__state_ == __scan_state::__tile_aggregate);

      // Bitmask with 1 bits for all rightmost lanes having a tile aggregate
      const ::cuda::std::uint32_t __warp_right_aggregates_mask =
        __warp_has_aggregate_mask & (~__warp_has_aggregate_mask - 1);

      // Cannot reduce if no rightmost tile aggregates
      if (__warp_right_aggregates_mask == 0)
      {
        break;
      }

      const ::cuda::std::uint32_t __warp_right_aggregates_count = ::cuda::std::popcount(__warp_right_aggregates_mask);

      // Accumulate the rightmost tile aggregates
      _TileAggrT __local_aggr{};
      NV_IF_ELSE_TARGET(
        NV_PROVIDES_SM_80,
        ({
          // A full warp reduction over the identity element in the lanes without a tile aggregate is a lot cheaper than
          // a reduction of a runtime number of lanes.
          const bool __use_value = __lanemask_eq & __warp_right_aggregates_mask;
          const _TileAggrT __value =
            __use_value ? __tmp_states[__idx].__value_ : ::cuda::identity_element<_ScanOp, _TileAggrT>();
          __local_aggr = ::cuda::__coop::__warpspeed::__warp_redux_plus(__value, ~0u);
        }),
        ({ static_assert(__is_supported_before_sm80_v<_TileAggrT>, "The lookahead is not supported before SM80"); }))

      // The first batch has no prefix when starting at tile 0. Later batches are seeded by the preceding batch sum.
      __aggr_exclusive_cta_cur =
        !_HasPrefix && __idx_tile_cur == 0 ? __local_aggr : __scan_op(__aggr_exclusive_cta_cur, __local_aggr);
      __idx_tile_cur += __warp_right_aggregates_count;

      // we can only continue on the next 32 tile states, if we consumed all 32 of this iteration
      if (__warp_right_aggregates_count < 32)
      {
        break;
      }
    }
  }

  return __aggr_exclusive_cta_cur; // must only be valid in lane_0
}
} // namespace __warpspeed

_CCCL_END_NAMESPACE_CUDA_COOP

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS)

#endif // _CUDA___COOP___WARPSPEED_LOOK_AHEAD_H
