//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___COOP___SELECT_FIXED_STRIDE_H
#define _CUDA___COOP___SELECT_FIXED_STRIDE_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#if _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS) && __cccl_ptx_isa >= 800

#  include <cuda/__coop/__select/tuning.h>
#  include <cuda/__warp/warp_shuffle.h>
#  include <cuda/std/cstdint>

#  include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_COOP

namespace __select
{
//! @brief Assigns a fixed stride to running blocks so no tile depends on an unscheduled block.
struct __fixed_stride
{
  using __word_t = ::cuda::std::uint32_t;

  // Initially the low half counts entrants. The first loader to finish issuing a tile closes admission
  // with a CAS. It puts the stride in the high half, leaving room below it for one increment per late block.
  // If fewer than half the grid have started, keep the low bits as a live ticket counter instead.
  static constexpr __word_t __counter = 1u << 31;
  static constexpr int __max_blocks   = (1 << 15) - 1;

  [[nodiscard]] _CCCL_API static constexpr __word_t __close(__word_t __entrants, __word_t __blocks) noexcept
  {
    return 2 * __entrants < __blocks ? __counter | __entrants : __entrants << 16;
  }

  [[nodiscard]] _CCCL_API static constexpr int __first_tile(__word_t __ticket, int __tiles) noexcept
  {
    if (__ticket >= __counter)
    {
      __ticket &= ~__counter;
    }
    else if (__ticket > __max_blocks)
    { // The stride is already fixed. All tiles have owners.
      return __tiles;
    }
    return __ticket < static_cast<__word_t>(__tiles) ? static_cast<int>(__ticket) : __tiles;
  }

  // A block starting after the counter fallback may receive a ticket larger than the entire grid.
  // Such a ticket cannot be an admission count, even if its high half looks like a frozen stride.
  [[nodiscard]] _CCCL_API static constexpr __word_t __initial_state(int __block_rank) noexcept
  {
    return __block_rank < __max_blocks ? static_cast<__word_t>(__block_rank + 1) : __counter;
  }

  //! @brief Returns the frozen stride or -1 for continued ticket claims without waiting for arrivals.
  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE static int __decide(__word_t* __state, int __block_rank, int __lane)
  {
    int __stride = 0;
    if (__lane == 0)
    {
      __word_t __observed = __fixed_stride::__initial_state(__block_rank);
      while (__observed <= __max_blocks)
      {
        const __word_t __desired  = __fixed_stride::__close(__observed, gridDim.x);
        const __word_t __previous = ::atomicCAS(__state, __observed, __desired);
        __observed                = __previous == __observed ? __desired : __previous;
      }
      __stride = __observed >= __counter ? -1 : static_cast<int>(__observed >> 16);
    }
    return ::cuda::device::warp_shuffle_idx(__stride, 0);
  }

  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE static int __claim(__word_t* __state, int __tiles, int __lane)
  {
    const __word_t __ticket = ::cuda::device::warp_shuffle_idx(__lane == 0 ? ::atomicAdd(__state, 1u) : 0u, 0);
    return __fixed_stride::__first_tile(__ticket, __tiles);
  }
};
} // namespace __select

_CCCL_END_NAMESPACE_CUDA_COOP

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS) && __cccl_ptx_isa >= 800

#endif // _CUDA___COOP___SELECT_FIXED_STRIDE_H
