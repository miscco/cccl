// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

//! @file
//! How the threads of the lookahead implementations of device-wide selection and partitioning mark the outputs of
//! their items and count them.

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
#  include <cub/detail/it_traits.cuh>
#  include <cub/detail/null_type.cuh>

#  include <cuda/__coop/load.h>
#  include <cuda/std/__type_traits/is_same.h>
#endif // _CUB_HAS_SELECT_LOOKAHEAD()

CUB_NAMESPACE_BEGIN

#if _CUB_HAS_SELECT_LOOKAHEAD()
namespace detail::select::lookahead
{
namespace coop = ::cuda::__coop;

//! @brief Bit masks of the items of a thread that go to the first and to the second output.
struct marks
{
  unsigned first;
  unsigned second;
};

//! @brief Counts of both masks in one word. A tile holds fewer than 2^16 items, so sums of packed counts do not carry.
_CCCL_DEVICE_API _CCCL_FORCEINLINE unsigned packed_counts(marks found)
{
  return static_cast<unsigned>(__popc(found.first)) | (static_cast<unsigned>(__popc(found.second)) << 16);
}

//! @brief Exclusive prefix of the packed counts over the lanes of a warp, and their total.
_CCCL_DEVICE_API _CCCL_FORCEINLINE unsigned lane_scan(unsigned packed, int lane, unsigned& warp_total)
{
  unsigned inclusive = packed;
  _CCCL_PRAGMA_UNROLL_FULL()
  for (int delta = 1; delta < 32; delta *= 2)
  {
    const unsigned other = __shfl_up_sync(full_mask, inclusive, delta);
    if (lane >= delta)
    {
      inclusive += other;
    }
  }
  warp_total = __shfl_sync(full_mask, inclusive, 31);
  return inclusive - packed;
}

//! @brief Mask of the items of a thread that `op` selects.
template <int Items, class T, class Op>
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE unsigned mark_if(const T (&items)[Items], unsigned valid, Op& op)
{
  unsigned found = 0;
  _CCCL_PRAGMA_UNROLL_FULL()
  for (int i = 0; i < Items; ++i)
  {
    if ((valid >> i) & 1u)
    {
      found |= static_cast<unsigned>(static_cast<bool>(op(items[i]))) << i;
    }
  }
  return found;
}

//! @brief Mask of the items of a thread that their flags select: as they are, or as `op` sees them unless it is a
//! `NullType`. `base` is the index of the item in the first slot of the tile, whose slots all hold an item if `Full`.
template <bool Full, int Items, class Mapping, class FlagsIt, class Op>
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE unsigned mark_flagged(
  [[maybe_unused]] const Mapping& mapping,
  FlagsIt flags,
  offset_t base,
  [[maybe_unused]] int thread,
  unsigned valid,
  [[maybe_unused]] Op& op)
{
  it_value_t<FlagsIt> values[Items];
  if constexpr (Full)
  {
    coop::load(mapping, flags + base, values);
  }
  else
  {
    const offset_t index = base + thread * Items;
    _CCCL_PRAGMA_UNROLL_FULL()
    for (int i = 0; i < Items; ++i)
    {
      if ((valid >> i) & 1u)
      {
        values[i] = flags[index + i];
      }
    }
  }
  unsigned found = 0;
  _CCCL_PRAGMA_UNROLL_FULL()
  for (int i = 0; i < Items; ++i)
  {
    if ((valid >> i) & 1u)
    {
      if constexpr (::cuda::std::is_same_v<Op, NullType>)
      {
        found |= static_cast<unsigned>(static_cast<bool>(values[i])) << i;
      }
      else
      {
        found |= static_cast<unsigned>(static_cast<bool>(op(values[i]))) << i;
      }
    }
  }
  return found;
}
} // namespace detail::select::lookahead
#endif // _CUB_HAS_SELECT_LOOKAHEAD()

CUB_NAMESPACE_END
