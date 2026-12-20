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

#include <cub/detail/select_lookahead/tiles.cuh>
#include <cub/util_namespace.cuh>

#if _CUB_HAS_SELECT_LOOKAHEAD()
#  include <thrust/detail/config.h>

#  include <cub/detail/sync_stream.cuh>
#  include <cub/util_debug.cuh>
#  include <cub/util_macro.cuh>
#  include <cub/util_temporary_storage.cuh>

#  include <thrust/type_traits/unwrap_contiguous_iterator.h>

#  include <cuda/__cmath/ceil_div.h>
#  include <cuda/__device/compute_capability.h>
#  include <cuda/__type_traits/is_trivially_copyable.h>
#  include <cuda/std/__algorithm/clamp.h>
#  include <cuda/std/__algorithm/max.h>
#  include <cuda/std/__cstddef/types.h>
#  include <cuda/std/cstdint>
#  include <cuda/std/limits>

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
  CUB_RUNTIME_FUNCTION static constexpr ::cuda::std::size_t InputSize()
  {
    return sizeof(T);
  }

  CUB_RUNTIME_FUNCTION static constexpr ::cuda::std::size_t InputAlign()
  {
    return alignof(T);
  }

  CUB_RUNTIME_FUNCTION static constexpr bool InputTriviallyCopyable()
  {
    return ::cuda::is_trivially_copyable_v<T>;
  }
};

//! @brief Upper bound of the number of tiles of an input: the first tile starts less than one vector in front of it,
//! and every stripe of `stripe_items` items in the memory of one locality domain ends with a tile.
[[nodiscard]] _CCCL_HOST_DEVICE_API constexpr offset_t
max_tiles(const SelectLookaheadPolicy& policy, offset_t num_items, int stripe_items) noexcept
{
  const offset_t tiles = ::cuda::ceil_div(num_items + 15, offset_t{policy.tile_size()});
  return (::cuda::std::max) (offset_t{1}, stripe_items > 0 ? tiles + (num_items + 15) / stripe_items + 1 : tiles);
}

//! @brief Number of tile states that hold the counters of the claimed tiles: one counter per locality domain, and
//! with several of them the mask of those that run a block.
[[nodiscard]] _CCCL_HOST_DEVICE_API constexpr int
counter_states(const SelectLookaheadPolicy& policy, int stripe_items) noexcept
{
  const int words = stripe_items > 0 ? policy.locality_domains + 1 : 1;
  return ::cuda::ceil_div(words * int{sizeof(::cuda::std::uint32_t)}, int{sizeof(tile_state_t)});
}

//! @brief Bytes of the counters of the claimed tiles and of the tile states of an input with `NumCounts` counts per
//! tile. None for an input with more tiles than a grid has blocks.
template <int NumCounts>
[[nodiscard]] _CCCL_HOST_DEVICE_API constexpr ::cuda::std::size_t
state_bytes(const SelectLookaheadPolicy& policy, offset_t num_items, int stripe_items) noexcept
{
  if (num_items < 0)
  {
    return 0;
  }
  const offset_t tiles = __lookahead_detail::max_tiles(policy, num_items, stripe_items);
  if (tiles > offset_t{(::cuda::std::numeric_limits<int>::max)()})
  {
    return 0;
  }
  return (static_cast<::cuda::std::size_t>(tiles) * NumCounts
          + static_cast<::cuda::std::size_t>(__lookahead_detail::counter_states(policy, stripe_items)))
       * sizeof(tile_state_t);
}

//! @brief Selects or partitions an input of `num_items` items with the kernel `kernel` of `kernel_source`, which
//! `policy` tunes and which counts the items of `NumCounts` outputs, or returns the bytes of temporary storage that
//! this takes. `launch` launches the kernel with the dimensions of its grid and blocks, the bytes of shared memory of a
//! block, the tile states, the counter of the claimed tiles and the number of stages of a block.
template <int NumCounts, class Kernel, class KernelSource, class LauncherFactory, class Launch>
CUB_RUNTIME_FUNCTION _CCCL_FORCEINLINE cudaError_t dispatch(
  const SelectLookaheadPolicy& policy,
  void* d_temp_storage,
  ::cuda::std::size_t& temp_storage_bytes,
  offset_t num_items,
  cudaStream_t stream,
  Kernel kernel,
  KernelSource kernel_source,
  LauncherFactory launcher_factory,
  Launch launch)
{
  // The counters of the claimed tiles, then the states of the tiles
  const int stripe_items =
    _CUB::detail::select::lookahead_stripe_items(policy, static_cast<int>(kernel_source.InputSize()));
  ::cuda::std::size_t allocation_sizes[1] = {
    __lookahead_detail::state_bytes<NumCounts>(policy, num_items, stripe_items)};
  if (allocation_sizes[0] == 0)
  {
    return cudaErrorInvalidValue;
  }
  void* allocations[1] = {};
  if (const auto error =
        CubDebug(_CUB::detail::alias_temporaries(d_temp_storage, temp_storage_bytes, allocations, allocation_sizes)))
  {
    return error;
  }
  if (d_temp_storage == nullptr)
  {
    return cudaSuccess;
  }

  ::cuda::compute_capability cc{};
  if (const auto error = CubDebug(launcher_factory.PtxComputeCap(cc)))
  {
    return error;
  }
  if (!_CUB::detail::select::lookahead_supported(policy, cc))
  { // the kernel has no body
    return cudaErrorNotSupported;
  }

  // The block gets the stages of the tuning that fit into the shared memory that the device grants the kernel. Only
  // the host can raise what a kernel is granted by default.
  const int stage_bytes = _CUB::detail::select::lookahead_stage_bytes(
    policy,
    static_cast<int>(kernel_source.InputSize()),
    static_cast<int>(kernel_source.InputAlign()),
    kernel_source.InputTriviallyCopyable());
  int max_smem_bytes = 0;
  if (const auto error = CubDebug(launcher_factory.max_dynamic_smem_size_for(max_smem_bytes, kernel)))
  {
    return error;
  }
  const int num_stages =
    ::cuda::std::clamp((max_smem_bytes - _CUB::detail::select::lookahead_header_bytes) / stage_bytes, 1, policy.stages);
  const int smem_bytes = _CUB::detail::select::lookahead_header_bytes + num_stages * stage_bytes;
  NV_IF_TARGET(NV_IS_HOST, ({
                 if (const auto error = CubDebug(launcher_factory.set_max_dynamic_smem_size_for(kernel, smem_bytes)))
                 {
                   return error;
                 }
               }));

  const int block_threads = policy.block_threads();
  int occupancy           = 0;
  if (const auto error = CubDebug(launcher_factory.MaxSmOccupancy(occupancy, kernel, block_threads, smem_bytes)))
  {
    return error;
  }
  int sm_count = 0;
  if (const auto error = CubDebug(launcher_factory.MultiProcessorCount(sm_count)))
  {
    return error;
  }

  // No tile is claimed and no count is published
  if (const auto error = CubDebug(launcher_factory.MemsetAsync(allocations[0], 0, allocation_sizes[0], stream)))
  {
    return error;
  }

  // The launch control needs a block per tile. With the counter the blocks that are resident at once are enough: the
  // others would find no tile left. The kernel knows the alignment of the input and with it the number of tiles: a
  // block more than tiles finds no tile either. With several locality domains fewer blocks than are resident at once
  // could all run in one of them.
  const offset_t tiles = __lookahead_detail::max_tiles(policy, num_items, stripe_items);
  const int resident   = (::cuda::std::max) (occupancy, 1) * sm_count;
  const int grid       = policy.claim == SelectLookaheadClaim::launch_control || (tiles < resident && stripe_items == 0)
                         ? static_cast<int>(tiles)
                         : resident;
  auto* const states   = static_cast<tile_state_t*>(allocations[0]);
  if (const auto error = CubDebug(launch(
        grid,
        block_threads,
        smem_bytes,
        states + __lookahead_detail::counter_states(policy, stripe_items),
        reinterpret_cast<::cuda::std::uint32_t*>(states),
        num_stages)))
  {
    return error;
  }
  return CubDebug(_CUB::detail::DebugSyncStream(stream));
}
} // namespace detail::select::lookahead
#else // ^^^ _CUB_HAS_SELECT_LOOKAHEAD() ^^^ / vvv !_CUB_HAS_SELECT_LOOKAHEAD() vvv
// The translation unit cannot compile the kernels
#  define _CUB_SELECT_LOOKAHEAD_UNAVAILABLE_MESSAGE                                                           \
    "cub::DeviceSelect and cub::DevicePartition need a CUDA compiler and the cooperative groups of libcu++: " \
    "define _CCCL_ENABLE_GROUPS before the first include of <cuda/hierarchy>"

namespace detail::select::lookahead
{
// Depends on a template parameter of the dispatch function so that only a call fails to compile
template <class>
inline constexpr bool kernel_available = false;
} // namespace detail::select::lookahead
#endif // !_CUB_HAS_SELECT_LOOKAHEAD()

CUB_NAMESPACE_END
