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

#include <cuda/__cmath/round_up.h>
#include <cuda/__device/compute_capability.h>
#include <cuda/std/__algorithm/clamp.h>
#include <cuda/std/__algorithm/max.h>
#include <cuda/std/__host_stdlib/iosfwd>
#include <cuda/std/__numeric/gcd_lcm.h>

// The lookahead implementation of select and partition is built on the cooperative groups of libcu++. A translation
// unit that included the groups or the hierarchy levels without enabling the groups cannot get them anymore.
#if _CCCL_CUDA_COMPILATION() && __cccl_ptx_isa >= 800 \
  && (defined(_CCCL_ENABLE_GROUPS)                    \
      || (!defined(_CUDA___COOP_GROUP) && !defined(_CUDA___HIERARCHY_HIERARCHY_LEVEL_BASE_H)))
#  define _CUB_HAS_SELECT_LOOKAHEAD() 1
// The cooperative groups of libcu++ are opt-in
#  ifndef _CCCL_ENABLE_GROUPS
#    define _CCCL_ENABLE_GROUPS
#  endif // !_CCCL_ENABLE_GROUPS
#else
#  define _CUB_HAS_SELECT_LOOKAHEAD() 0
#endif

CUB_NAMESPACE_BEGIN

//! How the lookahead implementation of @ref DeviceSelect and @ref DevicePartition moves the tiles of the input to the
//! output. Vector accesses and bulk copies need contiguous sequences of a trivially copyable type that fills 16-byte
//! vectors. The items of the other sequences are accessed one by one.
enum class SelectLookaheadCopy
{
  direct, //!< The threads of the compute warps keep their items and write each to its position of the output. For
          //!< items that are too large for shared memory. Items that are not trivially copyable always take it.
  vectorized, //!< The compute warps load the tiles into shared memory and store them from there with vector accesses
  bulk //!< One warp loads the tiles into shared memory and one warp stores them with bulk copies. Requires SM90+ and a
       //!< CUDA Toolkit with PTX ISA 8.6, for SM120 CUDA 13.4.
};

//! How the blocks of the lookahead implementation of @ref DeviceSelect and @ref DevicePartition claim the tiles of the
//! input.
enum class SelectLookaheadClaim
{
  counter, //!< From an atomic counter: every block gets the tiles that it asks for
  launch_control //!< By cancelling the launch of a block that has not started, without a say in which. Requires SM100+
                 //!< and a CUDA Toolkit with PTX ISA 8.6.
};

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
    case SelectLookaheadClaim::launch_control:
      return "SelectLookaheadClaim::launch_control";
  }
  return "<unknown SelectLookaheadClaim>";
}
} // namespace detail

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
#endif // _CCCL_HOSTED()

//! The lookahead tuning policy for the predicate based algorithms in @ref DeviceSelect and @ref DevicePartition
struct SelectLookaheadPolicy
{
  int compute_warps    = 8; //!< Number of warps that classify and pack the items of a tile
  int items_per_thread = 20; //!< Number of items of each thread of the compute warps: at most 32. Where 16-byte
                             //!< vectors hold whole items, a multiple of the number of items of a vector.
  int stages = 2; //!< Number of tiles that a block keeps in shared memory. A block gets fewer
                  //!< where they do not fit, as in every launch from the device.
  int lookahead_items_per_thread = 4; //!< Number of tile states that each thread of the lookahead warp reads at once
  SelectLookaheadCopy copy       = SelectLookaheadCopy::vectorized; //!< How the tiles are loaded and stored
  int l2_prefetch_bytes          = 0; //!< For bulk loads: a load brings the tile this many bytes behind it into L2
  bool l1_prefetch               = false; //!< For vector loads: the load warp brings a tile into L1 before it is loaded
  bool evict_first               = false; //!< For vector loads from PTX ISA 8.3: L1 evicts the loaded lines first
  SelectLookaheadClaim claim     = SelectLookaheadClaim::counter; //!< How the blocks claim the tiles
  int claim_tiles                = 1; //!< For @p counter: number of consecutive tiles of one claim: 1 or 2
  //! For @p counter: number of locality domains of the device. With more than one, each has a counter that hands the
  //! tiles of its memory to its blocks.
  int locality_domains = 1;
  //! Number of bytes after which the memory of the input changes to the next locality domain: a multiple of 16
  int locality_stripe_bytes = 2 << 20;
  //! Number of times that a block with room for a tile looks at an unclaimed tile of a locality domain that runs no
  //! block before it takes that tile
  int locality_patience = 2048;

  //! The number of items of a tile
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr int tile_size() const noexcept
  {
    return compute_warps * 32 * items_per_thread;
  }

  //! The number of threads of a block: the compute warps, a load warp, a lookahead warp and, for bulk copies, a store
  //! warp
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr int block_threads() const noexcept
  {
    return (compute_warps + (copy == SelectLookaheadCopy::bulk ? 3 : 2)) * 32;
  }

  [[nodiscard]] _CCCL_HOST_DEVICE_API friend constexpr bool
  operator==(const SelectLookaheadPolicy& lhs, const SelectLookaheadPolicy& rhs) noexcept
  {
    return lhs.compute_warps == rhs.compute_warps && lhs.items_per_thread == rhs.items_per_thread
        && lhs.stages == rhs.stages && lhs.lookahead_items_per_thread == rhs.lookahead_items_per_thread
        && lhs.copy == rhs.copy && lhs.l2_prefetch_bytes == rhs.l2_prefetch_bytes && lhs.l1_prefetch == rhs.l1_prefetch
        && lhs.evict_first == rhs.evict_first && lhs.claim == rhs.claim && lhs.claim_tiles == rhs.claim_tiles
        && lhs.locality_domains == rhs.locality_domains && lhs.locality_stripe_bytes == rhs.locality_stripe_bytes
        && lhs.locality_patience == rhs.locality_patience;
  }

  [[nodiscard]] _CCCL_HOST_DEVICE_API friend constexpr bool
  operator!=(const SelectLookaheadPolicy& lhs, const SelectLookaheadPolicy& rhs) noexcept
  {
    return !(lhs == rhs);
  }

#if _CCCL_HOSTED()
  template <class CharT, class Traits>
  _CCCL_HOST_API friend ::std::basic_ostream<CharT, Traits>&
  operator<<(::std::basic_ostream<CharT, Traits>& os, const SelectLookaheadPolicy& p)
  {
    return os
        << "SelectLookaheadPolicy { .compute_warps = " << p.compute_warps
        << ", .items_per_thread = " << p.items_per_thread << ", .stages = " << p.stages
        << ", .lookahead_items_per_thread = " << p.lookahead_items_per_thread << ", .copy = " << p.copy
        << ", .l2_prefetch_bytes = " << p.l2_prefetch_bytes << ", .l1_prefetch = " << p.l1_prefetch
        << ", .evict_first = " << p.evict_first << ", .claim = " << p.claim << ", .claim_tiles = " << p.claim_tiles
        << ", .locality_domains = " << p.locality_domains << ", .locality_stripe_bytes = " << p.locality_stripe_bytes
        << ", .locality_patience = " << p.locality_patience << " }";
  }
#endif // _CCCL_HOSTED()
};

namespace detail::select
{
//! @brief Whether the compiler compiles the bulk copies of the kernels for a compute capability.
[[nodiscard]] _CCCL_HOST_DEVICE_API constexpr bool
lookahead_has_bulk_copies([[maybe_unused]] ::cuda::compute_capability cc) noexcept
{
#if __cccl_ptx_isa >= 860 // bulk copies need PTX ISA 8.6
#  if _CCCL_CUDACC_BELOW(13, 4)
  if (cc == ::cuda::compute_capability{12, 0})
  { // the compiler computes a wrong address for bulk stores on SM120: https://github.com/NVIDIA/cccl/issues/8528
    return false;
  }
#  endif // _CCCL_CUDACC_BELOW(13, 4)
  return cc >= ::cuda::compute_capability{9, 0};
#else // ^^^ __cccl_ptx_isa >= 860 ^^^ / vvv __cccl_ptx_isa < 860 vvv
  return false;
#endif // __cccl_ptx_isa < 860
}

//! @brief Whether the compiler compiles the launch control of the kernels for a compute capability.
[[nodiscard]] _CCCL_HOST_DEVICE_API constexpr bool
lookahead_has_launch_control([[maybe_unused]] ::cuda::compute_capability cc) noexcept
{
#if __cccl_ptx_isa >= 860 // the launch control needs PTX ISA 8.6
  return cc >= ::cuda::compute_capability{10, 0};
#else // ^^^ __cccl_ptx_isa >= 860 ^^^ / vvv __cccl_ptx_isa < 860 vvv
  return false;
#endif // __cccl_ptx_isa < 860
}

//! @brief The items of a thread that take the bytes of `nominal_4B_items_per_thread` 4-byte items, in whole vectors.
[[nodiscard]] _CCCL_HOST_DEVICE_API constexpr int
lookahead_items_per_thread(int nominal_4B_items_per_thread, int item_size) noexcept
{
  const int vector_items     = 16 % item_size == 0 ? 16 / item_size : 1;
  const int items_per_thread = ::cuda::std::clamp(nominal_4B_items_per_thread * 4 / item_size, 1, 32);
  return (::cuda::std::max) (items_per_thread - items_per_thread % vector_items, vector_items);
}

//! @brief The default lookahead tuning of a compute capability for items of `item_size` bytes.
[[nodiscard]] _CCCL_HOST_DEVICE_API constexpr SelectLookaheadPolicy
lookahead_policy(::cuda::compute_capability cc, int item_size)
{
  SelectLookaheadPolicy policy{};
  int nominal_4B_items_per_thread = policy.items_per_thread;
  if (_CUB::detail::select::lookahead_has_bulk_copies(cc))
  {
    nominal_4B_items_per_thread = 28;
    policy.stages               = 3;
    policy.copy                 = SelectLookaheadCopy::bulk;
    policy.claim_tiles          = 2;
  }
  // The blocks of SM107 belong to locality domains. A block cannot ask the launch control for a tile of its domain.
  if (_CUB::detail::select::lookahead_has_launch_control(cc)
      && !(cc >= ::cuda::compute_capability{10, 7} && cc < ::cuda::compute_capability{11, 0}))
  {
    policy.claim = SelectLookaheadClaim::launch_control;
  }
  if (cc >= ::cuda::compute_capability{10, 7} && cc < ::cuda::compute_capability{11, 0})
  {
    policy.locality_domains = 2;
  }
  // The tiles of all item sizes take about the same number of bytes
  policy.items_per_thread = _CUB::detail::select::lookahead_items_per_thread(nominal_4B_items_per_thread, item_size);
  constexpr int max_staged_item_size = 64;
  if (item_size > max_staged_item_size)
  {
    policy.copy = SelectLookaheadCopy::direct;
  }
  return policy;
}

//! @brief Whether 16-byte vectors hold whole items, which vector accesses and bulk copies require.
[[nodiscard]] _CCCL_HOST_DEVICE_API constexpr bool
lookahead_word_like(int item_size, int item_alignment, bool trivially_copyable) noexcept
{
  return trivially_copyable && item_size == item_alignment && 16 % item_size == 0;
}

//! @brief Whether the tiles of a tuning go through the stages of the block. A stage is raw memory, so it only holds
//! items that are trivially copyable.
[[nodiscard]] _CCCL_HOST_DEVICE_API constexpr bool
lookahead_staged(const SelectLookaheadPolicy& policy, int item_alignment, bool trivially_copyable) noexcept
{
  return policy.copy != SelectLookaheadCopy::direct && item_alignment <= 16 && trivially_copyable;
}

//! @brief Number of items of one 16-byte vector, the unit of vector accesses and bulk copies. One for the items that
//! these do not move.
[[nodiscard]] _CCCL_HOST_DEVICE_API constexpr int lookahead_vector_items(
  const SelectLookaheadPolicy& policy, int item_size, int item_alignment, bool trivially_copyable) noexcept
{
  return _CUB::detail::select::lookahead_staged(policy, item_alignment, trivially_copyable)
          && _CUB::detail::select::lookahead_word_like(item_size, item_alignment, trivially_copyable)
         ? 16 / item_size
         : 1;
}

// Bytes of shared memory of a block in front of its stages
inline constexpr int lookahead_header_bytes = 32;

//! @brief Number of items of a stripe of the input that lies in the memory of one locality domain. None for an input
//! whose tiles do not end with such stripes.
[[nodiscard]] _CCCL_HOST_DEVICE_API constexpr int
lookahead_stripe_items(const SelectLookaheadPolicy& policy, int item_size) noexcept
{
  return policy.locality_domains > 1 && policy.claim == SelectLookaheadClaim::counter
          && policy.locality_stripe_bytes % item_size == 0
         ? policy.locality_stripe_bytes / item_size
         : 0;
}

//! @brief Number of items that one stage has room for. None for tiles that are not staged.
[[nodiscard]] _CCCL_HOST_DEVICE_API constexpr int lookahead_stage_slots(
  const SelectLookaheadPolicy& policy, int item_size, int item_alignment, bool trivially_copyable) noexcept
{
  if (!_CUB::detail::select::lookahead_staged(policy, item_alignment, trivially_copyable))
  {
    return 0;
  }
  // Each output segment of a tile is shifted by less than one vector to the alignment of its destination
  const int slots =
    policy.tile_size()
    + 3 * _CUB::detail::select::lookahead_vector_items(policy, item_size, item_alignment, trivially_copyable);
  // The slots fill whole vectors. The ABI puts what follows them into padding behind the items of some types only.
  return ::cuda::round_up(slots, 16 / ::cuda::std::gcd(16, item_size));
}

//! @brief Bytes of one stage in the shared memory of a block.
[[nodiscard]] _CCCL_HOST_DEVICE_API constexpr int lookahead_stage_bytes(
  const SelectLookaheadPolicy& policy, int item_size, int item_alignment, bool trivially_copyable) noexcept
{
  // Two counts per compute warp, two counts and two prefixes of the tile, four barriers
  const int state_bytes = 8 * policy.compute_warps + 56;
  const int slots = _CUB::detail::select::lookahead_stage_slots(policy, item_size, item_alignment, trivially_copyable);
  return ::cuda::round_up(slots * item_size + state_bytes, slots == 0 ? 8 : 16);
}

//! @brief Whether a compute capability and the compiler provide what a lookahead tuning asks for.
[[nodiscard]] _CCCL_HOST_DEVICE_API constexpr bool
lookahead_supported(const SelectLookaheadPolicy& policy, ::cuda::compute_capability cc) noexcept
{
  return (policy.copy != SelectLookaheadCopy::bulk || _CUB::detail::select::lookahead_has_bulk_copies(cc))
      && (policy.claim != SelectLookaheadClaim::launch_control
          || _CUB::detail::select::lookahead_has_launch_control(cc));
}
} // namespace detail::select

CUB_NAMESPACE_END
