// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include <cuda/__cccl_config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cub/detail/select_lookahead/arguments.cuh>
#include <cub/util_namespace.cuh>

#if _CUB_HAS_SELECT_LOOKAHEAD()
#  include <thrust/detail/config.h>

#  include <cub/detail/arch_constants.cuh>
#  include <cub/detail/sync_stream.cuh>
#  include <cub/util_debug.cuh>
#  include <cub/util_macro.cuh>
#  include <cub/util_temporary_storage.cuh>

#  include <thrust/type_traits/unwrap_contiguous_iterator.h>

#  include <cuda/__coop/__select/launch.h>
#  include <cuda/__device/compute_capability.h>
#  include <cuda/std/__algorithm/max.h>
#  include <cuda/std/__algorithm/min.h>
#  include <cuda/std/__cstddef/types.h>
#  include <cuda/std/cstdint>

#  include <nv/target>
#endif // _CUB_HAS_SELECT_LOOKAHEAD()

CUB_NAMESPACE_BEGIN

#if _CUB_HAS_SELECT_LOOKAHEAD()
namespace detail::select::lookahead
{
template <class It>
using unwrapped_t = THRUST_NS_QUALIFIER::try_unwrap_contiguous_iterator_t<It>;

//! @brief What the launch of a lookahead kernel has to know about the items of its input, of type `T`.
template <class T>
struct kernel_source_base
{
  _CCCL_API static constexpr ::cuda::std::size_t InputSize()
  {
    return sizeof(T);
  }

  _CCCL_API static constexpr ::cuda::std::size_t InputAlign()
  {
    return alignof(T);
  }

  _CCCL_API static constexpr bool InputTriviallyCopyable()
  {
    return can_stage_v<T>;
  }
};

//! @brief Selects or partitions an input of `num_items` items with the kernel `kernel` of `kernel_source`, which
//! `policy` tunes and which counts the items of `NumCounts` outputs, or returns the bytes of temporary storage that
//! this takes. `launch` launches the kernel with the dimensions of its grid and blocks, the bytes of shared memory of a
//! block, the tile states, the counter of the claimed tiles and the number of stages of a block.
template <int NumCounts, class Kernel, class KernelSource, class LauncherFactory, class Launch>
CUB_RUNTIME_FUNCTION _CCCL_FORCEINLINE cudaError_t dispatch(
  const SelectLookaheadPolicy& policy,
  ::cuda::compute_capability cc,
  void* d_temp_storage,
  ::cuda::std::size_t& temp_storage_bytes,
  offset_t num_items,
  cudaStream_t stream,
  Kernel kernel,
  KernelSource kernel_source,
  LauncherFactory launcher_factory,
  Launch launch)
{
  if (!_CUB::detail::select::lookahead_valid_shape(policy))
  {
    return cudaErrorInvalidConfiguration;
  }
  // The states of the tiles of the largest batch, and the counts that a batch hands to the next one
  const int item_size                     = static_cast<int>(kernel_source.InputSize());
  const offset_t capacity                 = ::cuda::__coop::__select::__launch_batch_items(policy, item_size);
  ::cuda::std::size_t allocation_sizes[2] = {
    ::cuda::__coop::__select::__launch_storage_bytes<NumCounts>(policy, item_size, num_items),
    num_items > capacity ? 2 * NumCounts * sizeof(::cuda::std::uint64_t) : 0};
  if (allocation_sizes[0] == 0)
  {
    return cudaErrorInvalidValue;
  }
  void* allocations[2] = {};
  if (const auto error =
        CubDebug(_CUB::detail::alias_temporaries(d_temp_storage, temp_storage_bytes, allocations, allocation_sizes)))
  {
    return error;
  }
  if (d_temp_storage == nullptr)
  {
    return cudaSuccess;
  }

  if (!_CUB::detail::select::lookahead_supported(policy, cc))
  { // the kernel has no body
    return cudaErrorNotSupported;
  }

  // The block gets the stages of the tuning that fit into the shared memory that the device grants the kernel. Only
  // the host can raise what a kernel is granted by default: device launches cannot opt in to additional shared
  // memory, and the device runtime can report zero for maxDynamicSharedSizeBytes. These kernels use only dynamic
  // storage.
  int max_smem_bytes = int{_CUB::detail::max_smem_per_block};
  NV_IF_TARGET(NV_IS_HOST, ({
                 if (const auto error = CubDebug(launcher_factory.max_dynamic_smem_size_for(max_smem_bytes, kernel)))
                 {
                   return error;
                 }
               }));
  const auto shape = ::cuda::__coop::__select::__launch_shape_of(
    policy,
    item_size,
    static_cast<int>(kernel_source.InputAlign()),
    kernel_source.InputTriviallyCopyable(),
    max_smem_bytes);
  if (shape.__num_stages_ == 0)
  {
    return cudaErrorInvalidConfiguration;
  }
  NV_IF_TARGET(NV_IS_HOST, ({
                 if (const auto error =
                       CubDebug(launcher_factory.set_max_dynamic_smem_size_for(kernel, shape.__shared_memory_bytes_)))
                 {
                   return error;
                 }
               }));

  // Number of blocks that the device runs at once. The launch control does not ask for it.
  int resident = 0;
  if (policy.claim != SelectLookaheadClaim::launch_control)
  {
    int occupancy = 0;
    if (const auto error = CubDebug(
          launcher_factory.MaxSmOccupancy(occupancy, kernel, shape.__block_threads_, shape.__shared_memory_bytes_)))
    {
      return error;
    }
    int sm_count = 0;
    if (const auto error = CubDebug(launcher_factory.MultiProcessorCount(sm_count)))
    {
      return error;
    }
    resident = (::cuda::std::max) (occupancy, 1) * sm_count;
  }

  const auto storage = ::cuda::__coop::__select::__launch_storage<NumCounts>(policy, item_size, allocations[0]);
  auto* const carry  = static_cast<::cuda::std::uint64_t*>(allocations[1]);
  tile_batch batch{0, 0, nullptr, nullptr};
  int parity = 0;
  do
  {
    const auto remaining = num_items - batch.first;
    batch.size           = (::cuda::std::min) (remaining, capacity);
    batch.outgoing       = remaining > capacity ? carry + parity * NumCounts : nullptr;
    const auto bytes     = ::cuda::__coop::__select::__launch_storage_bytes<NumCounts>(policy, item_size, batch.size);
    if (const auto error = CubDebug(launcher_factory.MemsetAsync(allocations[0], 0, bytes, stream)))
    {
      return error;
    }
    if (const auto error = CubDebug(launch(
          ::cuda::__coop::__select::__launch_grid_blocks(policy, item_size, batch.size, resident),
          shape.__block_threads_,
          shape.__shared_memory_bytes_,
          reinterpret_cast<tile_state_t*>(storage.__states_),
          storage.__next_tile_,
          shape.__num_stages_,
          batch)))
    {
      return error;
    }
    if (const auto error = CubDebug(_CUB::detail::DebugSyncStream(stream)))
    {
      return error;
    }
    batch.incoming = batch.outgoing;
    batch.first += batch.size;
    parity ^= 1;
  } while (batch.first < num_items);
  return cudaSuccess;
}
} // namespace detail::select::lookahead
#endif // _CUB_HAS_SELECT_LOOKAHEAD()

CUB_NAMESPACE_END
