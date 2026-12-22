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

#include <cub/util_namespace.cuh>

#include <cuda/__coop/__select/tuning.h>
#include <cuda/__device/compute_capability.h>
#include <cuda/std/__host_stdlib/iosfwd>

//! Whether @ref DeviceSelect and @ref DevicePartition run their lookahead implementation instead of the one based on
//! decoupled look-back. It is built on the cooperative groups of libcu++, which a translation unit enables by defining
//! `_CCCL_ENABLE_GROUPS` before it includes a CCCL header.
#if _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS) && __cccl_ptx_isa >= 800
#  define _CUB_HAS_SELECT_LOOKAHEAD() 1
#else // ^^^ lookahead ^^^ / vvv look-back vvv
#  define _CUB_HAS_SELECT_LOOKAHEAD() 0
#endif // look-back

CUB_NAMESPACE_BEGIN

// The lookahead implementation of @ref DeviceSelect and @ref DevicePartition runs the cooperative select and partition
// of libcu++, whose tuning has these names in CUB.

//! How the lookahead implementation of @ref DeviceSelect and @ref DevicePartition moves the tiles of the input to the
//! output: `direct`, `vectorized` or `bulk`.
using SelectLookaheadCopy = ::cuda::__coop::select_copy;

//! How the blocks of the lookahead implementation of @ref DeviceSelect and @ref DevicePartition claim the tiles of the
//! input: `counter`, `launch_control` or `fixed_stride`.
using SelectLookaheadClaim = ::cuda::__coop::select_claim;

//! The lookahead tuning policy for the predicate based algorithms in @ref DeviceSelect and @ref DevicePartition
using SelectLookaheadPolicy = ::cuda::__coop::select_tuning;

#if _CCCL_HOSTED()
namespace detail
{
[[nodiscard]] _CCCL_HOST_DEVICE_API constexpr const char* to_string(SelectLookaheadCopy copy) noexcept
{
  switch (copy)
  {
    case SelectLookaheadCopy::direct:
      return "SelectLookaheadCopy::direct";
    case SelectLookaheadCopy::vectorized:
      return "SelectLookaheadCopy::vectorized";
    case SelectLookaheadCopy::bulk:
      return "SelectLookaheadCopy::bulk";
  }
  return "<unknown SelectLookaheadCopy>";
}

[[nodiscard]] _CCCL_HOST_DEVICE_API constexpr const char* to_string(SelectLookaheadClaim claim) noexcept
{
  switch (claim)
  {
    case SelectLookaheadClaim::counter:
      return "SelectLookaheadClaim::counter";
    case SelectLookaheadClaim::fixed_stride:
      return "SelectLookaheadClaim::fixed_stride";
    case SelectLookaheadClaim::launch_control:
      return "SelectLookaheadClaim::launch_control";
  }
  return "<unknown SelectLookaheadClaim>";
}
} // namespace detail

// The types belong to libcu++, so only code inside of CUB finds these operators

template <class CharT, class Traits>
_CCCL_HOST_API ::std::basic_ostream<CharT, Traits>&
operator<<(::std::basic_ostream<CharT, Traits>& os, SelectLookaheadCopy copy)
{
  return os << _CUB::detail::to_string(copy);
}

template <class CharT, class Traits>
_CCCL_HOST_API ::std::basic_ostream<CharT, Traits>&
operator<<(::std::basic_ostream<CharT, Traits>& os, SelectLookaheadClaim claim)
{
  return os << _CUB::detail::to_string(claim);
}

template <class CharT, class Traits>
_CCCL_HOST_API ::std::basic_ostream<CharT, Traits>&
operator<<(::std::basic_ostream<CharT, Traits>& os, const SelectLookaheadPolicy& p)
{
  return os
      << "SelectLookaheadPolicy { .compute_warps = " << p.compute_warps
      << ", .items_per_thread = " << p.items_per_thread << ", .rows = " << p.rows << ", .stages = " << p.stages
      << ", .min_blocks_per_sm = " << p.min_blocks_per_sm
      << ", .lookahead_items_per_thread = " << p.lookahead_items_per_thread << ", .copy = " << p.copy
      << ", .l2_prefetch_bytes = " << p.l2_prefetch_bytes << ", .l2_prefetch_claimed = " << p.l2_prefetch_claimed
      << ", .evict_first = " << p.evict_first << ", .claim = " << p.claim
      << ", .locality_domains = " << p.locality_domains << ", .locality_stripe_bytes = " << p.locality_stripe_bytes
      << ", .locality_patience = " << p.locality_patience << " }";
}
#endif // _CCCL_HOSTED()

// The helpers of the tuning that CUB, its tests and its benchmarks use, under their names in CUB
namespace detail::select
{
inline constexpr int lookahead_max_rows      = ::cuda::__coop::__select::__max_rows;
inline constexpr int lookahead_max_row_items = ::cuda::__coop::__select::__max_row_items;

[[nodiscard]] _CCCL_HOST_DEVICE_API constexpr int lookahead_items_per_thread(
  int nominal_4B_items_per_thread, int item_size, int max_items = lookahead_max_row_items) noexcept
{
  return ::cuda::__coop::__select::__items_per_thread(nominal_4B_items_per_thread, item_size, max_items);
}

[[nodiscard]] _CCCL_HOST_DEVICE_API constexpr int lookahead_fewest_rows(int items_per_thread, int item_size) noexcept
{
  return ::cuda::__coop::__select::__fewest_rows(items_per_thread, item_size);
}

[[nodiscard]] _CCCL_HOST_DEVICE_API constexpr SelectLookaheadPolicy
lookahead_policy(::cuda::compute_capability cc, int item_size) noexcept
{
  return ::cuda::__coop::__select::__default_tuning(cc, item_size);
}

[[nodiscard]] _CCCL_HOST_DEVICE_API constexpr SelectLookaheadPolicy
partition_lookahead_policy(::cuda::compute_capability cc, int item_size) noexcept
{
  return ::cuda::__coop::__select::__default_partition_tuning(cc, item_size);
}

template <class T>
inline constexpr bool can_stage_v = ::cuda::__coop::__select::__can_stage_v<T>;

//! @brief Gives the lookahead tuning of `policy` a copy and a tile that items of type `T` allow.
template <class T, class Policy>
[[nodiscard]] _CCCL_HOST_DEVICE_API constexpr Policy adapt_lookahead_to_items(Policy policy) noexcept
{
  policy.lookahead = ::cuda::__coop::__select::__adapt_to_items<T>(policy.lookahead);
  return policy;
}

[[nodiscard]] _CCCL_HOST_DEVICE_API constexpr int lookahead_vector_items(
  const SelectLookaheadPolicy& policy, int item_size, int item_alignment, bool trivially_copyable) noexcept
{
  return ::cuda::__coop::__select::__vector_items(policy, item_size, item_alignment, trivially_copyable);
}

[[nodiscard]] _CCCL_HOST_DEVICE_API constexpr int lookahead_row_items(
  const SelectLookaheadPolicy& policy, int item_size, int item_alignment, bool trivially_copyable) noexcept
{
  return ::cuda::__coop::__select::__row_items(policy, item_size, item_alignment, trivially_copyable);
}

inline constexpr int lookahead_header_bytes = ::cuda::__coop::__select::__header_bytes;

[[nodiscard]] _CCCL_HOST_DEVICE_API constexpr int
lookahead_stripe_items(const SelectLookaheadPolicy& policy, int item_size) noexcept
{
  return ::cuda::__coop::__select::__stripe_items(policy, item_size);
}

[[nodiscard]] _CCCL_HOST_DEVICE_API constexpr int lookahead_stage_bytes(
  const SelectLookaheadPolicy& policy, int item_size, int item_alignment, bool trivially_copyable) noexcept
{
  return ::cuda::__coop::__select::__stage_bytes(policy, item_size, item_alignment, trivially_copyable);
}

[[nodiscard]] _CCCL_HOST_DEVICE_API constexpr bool lookahead_valid_shape(const SelectLookaheadPolicy& policy) noexcept
{
  return ::cuda::__coop::__select::__valid_shape(policy);
}

[[nodiscard]] _CCCL_HOST_DEVICE_API constexpr bool
lookahead_supported(const SelectLookaheadPolicy& policy, ::cuda::compute_capability cc) noexcept
{
  return ::cuda::__coop::__select::__supported(policy, cc);
}
} // namespace detail::select

CUB_NAMESPACE_END
