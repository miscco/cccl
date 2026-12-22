//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___COOP___SELECT_LAUNCH_H
#define _CUDA___COOP___SELECT_LAUNCH_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#if _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS) && __cccl_ptx_isa >= 800

#  include <cuda/__coop/__select/fixed_stride.h>
#  include <cuda/__coop/__select/layout.h>
#  include <cuda/__coop/__select/tiles.h>
#  include <cuda/__coop/__select/tuning.h>
#  include <cuda/std/__algorithm/min.h>
#  include <cuda/std/__cstddef/types.h>
#  include <cuda/std/cstdint>

#  include <cuda/std/__cccl/prologue.h>

// What the host owes a kernel whose blocks run a cooperative select or partition, from the tuning of the algorithm
// and the size, the alignment and the copyability of its items:
//
// - The kernel has the launch bounds of `__launch_shape_of` and is launched with its threads per block and its
//   dynamic shared memory. The kernel hands the number of stages on to the algorithm, and where they start if it
//   keeps more in its shared memory.
// - The input is handled in batches of at most `__launch_batch_items` items, one launch per batch in the order of
//   the stream.
// - The grid of a launch has `__launch_grid_blocks` blocks.
// - The temporary storage has `__launch_storage_bytes` bytes for the largest batch, and those of a batch are zero when
//   its launch starts. The blocks take it as `__launch_storage` returns it.
//
// The outputs are complete when the kernel has finished, not when a block returns from the algorithm.

_CCCL_BEGIN_NAMESPACE_CUDA_COOP

namespace __select
{
//! @brief How a kernel whose blocks run a cooperative select or partition is launched.
struct __launch_shape
{
  int __block_threads_; // threads of a block, the first launch bound of the kernel
  int __min_blocks_per_sm_; // the second launch bound of the kernel, zero for none
  int __num_stages_; // stages in the shared memory of a block, none if not even one fits
  int __shared_memory_bytes_; // dynamic shared memory of a block
};

//! @brief Returns the launch shape of a tuning for blocks that get at most @c __max_shared_memory_bytes bytes of
//! dynamic shared memory.
[[nodiscard]] _CCCL_API constexpr __launch_shape __launch_shape_of(
  const select_tuning& __tuning,
  int __item_size,
  int __item_alignment,
  bool __trivially_copyable,
  int __max_shared_memory_bytes = __max_smem_per_block) noexcept
{
  const int __stage =
    ::cuda::__coop::__select::__stage_bytes(__tuning, __item_size, __item_alignment, __trivially_copyable);
  const int __stages = __max_shared_memory_bytes < __header_bytes + __stage
                       ? 0
                       : (::cuda::std::min) ((__max_shared_memory_bytes - __header_bytes) / __stage, __tuning.stages);
  return {__tuning.block_threads(),
          __tuning.min_blocks_per_sm,
          __stages,
          __stages == 0 ? 0 : __header_bytes + __stages * __stage};
}

//! @brief Number of items that one launch handles at most.
[[nodiscard]] _CCCL_API constexpr __offset_t
__launch_batch_items(const select_tuning& __tuning, int __item_size) noexcept
{
  return ::cuda::__coop::__select::__batch_capacity(
    __tuning, ::cuda::__coop::__select::__stripe_items(__tuning, __item_size));
}

//! @brief Number of blocks of the grid of a launch on @c __num_items items, where the device runs
//! @c __resident_blocks blocks of the kernel at once. No tile then waits for a block that cannot start.
[[nodiscard]] _CCCL_API constexpr int __launch_grid_blocks(
  const select_tuning& __tuning, int __item_size, __offset_t __num_items, int __resident_blocks) noexcept
{
  const int __stripe = ::cuda::__coop::__select::__stripe_items(__tuning, __item_size);
  const int __tiles  = static_cast<int>(::cuda::__coop::__select::__max_tiles(__tuning, __num_items, __stripe));
  if (__tuning.claim == select_claim::launch_control)
  { // a block per tile, of which the blocks that run cancel the others
    return __tiles;
  }
  if (__tuning.claim == select_claim::fixed_stride)
  {
    __resident_blocks = (::cuda::std::min) (__resident_blocks, int{__fixed_stride::__max_blocks});
  }
  // With locality counters every resident block gets the chance to announce its locality domain
  return __tiles < __resident_blocks && __stripe == 0 ? __tiles : __resident_blocks;
}

//! @brief Bytes of the temporary storage of a launch on @c __num_items items with @c _NumCounts counts per tile. Zero
//! for a number of items that has no tiles.
template <int _NumCounts>
[[nodiscard]] _CCCL_API constexpr ::cuda::std::size_t
__launch_storage_bytes(const select_tuning& __tuning, int __item_size, __offset_t __num_items) noexcept
{
  return ::cuda::__coop::__select::__state_bytes<_NumCounts>(
    __tuning, __num_items, ::cuda::__coop::__select::__stripe_items(__tuning, __item_size));
}

//! @brief Returns the temporary storage at @c __d_temp_storage as the blocks of a launch with @c _NumCounts counts per
//! tile use it.
template <int _NumCounts>
[[nodiscard]] _CCCL_API __temporary_storage
__launch_storage(const select_tuning& __tuning, int __item_size, void* __d_temp_storage) noexcept
{
  auto* const __counters = static_cast<__tile_state_t*>(__d_temp_storage);
  return {__counters
            + ::cuda::__coop::__select::__counter_states<_NumCounts>(
              __tuning, ::cuda::__coop::__select::__stripe_items(__tuning, __item_size)),
          reinterpret_cast<::cuda::std::uint32_t*>(__counters)};
}
} // namespace __select

_CCCL_END_NAMESPACE_CUDA_COOP

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS) && __cccl_ptx_isa >= 800

#endif // _CUDA___COOP___SELECT_LAUNCH_H
