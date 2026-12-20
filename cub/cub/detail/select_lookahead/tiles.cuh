// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

//! @file
//! The tiles that the lookahead implementations of device-wide selection and partitioning split their input into.

#pragma once

#include <cuda/__cccl_config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cub/device/dispatch/tuning/tuning_select_lookahead.cuh>
#include <cub/util_namespace.cuh>

#if _CUB_HAS_SELECT_LOOKAHEAD()
#  include <cub/detail/warpspeed/look_ahead.cuh>

#  include <cuda/std/__algorithm/max.h>
#  include <cuda/std/cstdint>
#endif // _CUB_HAS_SELECT_LOOKAHEAD()

CUB_NAMESPACE_BEGIN

#if _CUB_HAS_SELECT_LOOKAHEAD()
namespace detail::select::lookahead
{
namespace __lookahead_detail = _CUB::detail::select::lookahead;

using offset_t = ::cuda::std::int64_t;
// The number of items of a tile that go to one output. The lookahead of the scan accumulates the counts of the tiles in
// 64 bits. With a word as count, every architecture loads and stores a state with one native atomic access.
using tile_state_t = _CUB::detail::warpspeed::tile_state_t<::cuda::std::uint32_t>;

inline constexpr unsigned full_mask = 0xffffffffu;

//! @brief Number of slots between the 16-byte boundary in front of the input and its first item.
template <class T>
[[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE int input_lead(const T* input)
{
  return static_cast<int>((reinterpret_cast<::cuda::std::uintptr_t>(input) % 16) / sizeof(T));
}

//! @brief The tiles of an input, of which the first holds `lead` slots in front of the input and the last can hold
//! slots behind it. An empty input has one tile without items.
template <int TileSize>
struct tiling
{
  offset_t size;
  int lead;
  int tiles;

  _CCCL_HOST_DEVICE_API constexpr tiling(offset_t num_items, int num_lead) noexcept
      : size(num_items)
      , lead(num_lead)
      , tiles(static_cast<int>((::cuda::std::max) (offset_t{1}, (num_items + num_lead + TileSize - 1) / TileSize)))
  {}

  // First slot of the tile that holds an item
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr int first_slot(int tile) const noexcept
  {
    return tile == 0 ? lead : 0;
  }

  // One past the last slot of the tile that holds an item
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr int last_slot(int tile) const noexcept
  {
    const offset_t rest = size + lead - offset_t{tile} * TileSize;
    return rest < TileSize ? static_cast<int>(rest) : TileSize;
  }

  // Index of the item in the first slot of the tile. Negative for a first tile that starts in front of the input.
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr offset_t base(int tile) const noexcept
  {
    return offset_t{tile} * TileSize - lead;
  }

  // Number of items in front of the tile
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr offset_t first_item(int tile) const noexcept
  {
    return base(tile) + first_slot(tile);
  }
};

//! @brief The tiles of an input whose memory changes to the next locality domain after `StripeSlots` slots. Each of
//! these stripes is split into tiles on its own, so that a tile lies in the memory of one locality domain: the last
//! tile of a stripe ends with the stripe. The tiles are numbered in the order of the input, of which the first holds
//! `lead` slots in front of the input.
template <int TileSize, int StripeSlots>
struct striped_tiling
{
  // Number of tiles of a stripe
  static constexpr int stripe_tiles = (StripeSlots + TileSize - 1) / TileSize;

  offset_t size;
  int lead;
  int tiles;

  _CCCL_HOST_DEVICE_API constexpr striped_tiling(offset_t num_items, int num_lead) noexcept
      : size(num_items)
      , lead(num_lead)
      , tiles(static_cast<int>((::cuda::std::max) (offset_t{1}, count(num_items + num_lead))))
  {}

  // Number of tiles that hold the first slots of the input
  [[nodiscard]] _CCCL_HOST_DEVICE_API static constexpr offset_t count(offset_t slots) noexcept
  {
    return (slots / StripeSlots) * stripe_tiles + (slots % StripeSlots + TileSize - 1) / TileSize;
  }

  // Number of slots in front of the tile
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr offset_t slots_before(int tile) const noexcept
  {
    return offset_t{tile / stripe_tiles} * StripeSlots + offset_t{tile % stripe_tiles} * TileSize;
  }

  // First slot of the tile that holds an item
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr int first_slot(int tile) const noexcept
  {
    return tile == 0 ? lead : 0;
  }

  // One past the last slot of the tile that holds an item
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr int last_slot(int tile) const noexcept
  {
    const offset_t rest =
      (::cuda::std::min) (size + lead - slots_before(tile), StripeSlots - offset_t{tile % stripe_tiles} * TileSize);
    return rest < TileSize ? static_cast<int>(rest) : TileSize;
  }

  // Index of the item in the first slot of the tile. Negative for a first tile that starts in front of the input.
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr offset_t base(int tile) const noexcept
  {
    return slots_before(tile) - lead;
  }

  // Number of items in front of the tile
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr offset_t first_item(int tile) const noexcept
  {
    return base(tile) + first_slot(tile);
  }

  // The tile with this index among the tiles of a locality domain, which owns every `domains`-th stripe. The number of
  // tiles once the locality domain has no such tile.
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr int domain_tile(int domains, int domain, offset_t index) const noexcept
  {
    const offset_t stripe = domain + offset_t{domains} * (index / stripe_tiles);
    const offset_t tile   = stripe * stripe_tiles + index % stripe_tiles;
    return tile < tiles ? static_cast<int>(tile) : tiles;
  }

  // The locality domain of the tile
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr int domain_of(int domains, int tile) const noexcept
  {
    return (tile / stripe_tiles) % domains;
  }

  // The index of the tile among the tiles of its locality domain
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr offset_t domain_index(int domains, int tile) const noexcept
  {
    return offset_t{tile / stripe_tiles / domains} * stripe_tiles + tile % stripe_tiles;
  }
};

//! @brief Mask of the slots with an item among the `Items` consecutive slots of a thread.
template <int Items>
_CCCL_DEVICE_API _CCCL_FORCEINLINE unsigned valid_mask(int rank, int first_slot, int last_slot)
{
  const int begin = first_slot - rank * Items > 0 ? first_slot - rank * Items : 0;
  const int end   = last_slot - rank * Items < Items ? last_slot - rank * Items : Items;
  return begin < end ? (full_mask >> (32 - end)) & (full_mask << begin) : 0u;
}

//! @brief Number of items of the tile in front of the slots of a thread.
template <int Items>
_CCCL_DEVICE_API _CCCL_FORCEINLINE int items_before(int rank, int first_slot, int last_slot)
{
  const int before = rank * Items - first_slot;
  return before < 0 ? 0 : before < last_slot - first_slot ? before : last_slot - first_slot;
}
} // namespace detail::select::lookahead
#endif // _CUB_HAS_SELECT_LOOKAHEAD()

CUB_NAMESPACE_END
