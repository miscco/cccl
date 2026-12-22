//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___COOP___SELECT_TILES_H
#define _CUDA___COOP___SELECT_TILES_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#if _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS) && __cccl_ptx_isa >= 800

#  include <cuda/__cmath/ceil_div.h>
#  include <cuda/__cmath/round_up.h>
#  include <cuda/__coop/__select/layout.h>
#  include <cuda/__coop/__select/tuning.h>
#  include <cuda/__coop/__warpspeed/tile_state.h>
#  include <cuda/std/__algorithm/max.h>
#  include <cuda/std/__algorithm/min.h>
#  include <cuda/std/__cstddef/types.h>
#  include <cuda/std/__type_traits/conditional.h>
#  include <cuda/std/cstdint>
#  include <cuda/std/limits>

#  include <cuda/std/__cccl/prologue.h>

// The tiles that the cooperative select and partition split their input into.

_CCCL_BEGIN_NAMESPACE_CUDA_COOP

namespace __select
{
// The number of items of a tile that go to one output. The lookahead of the scan accumulates the counts of the tiles in
// 64 bits. With a word as count, every architecture loads and stores a state with one native atomic access.
using __tile_state_t = ::cuda::__coop::__warpspeed::__tile_state<::cuda::std::uint32_t>;

//! @brief Whether a tile publishes its counts in one word, which the lookahead warps read once per tile with acquiring
//! loads. Without bulk copies the compute warps load the items themselves, and the lookahead of the scan, which loads a
//! window of states again until its tiles have published, competes with them for the memory path of the SM. With bulk
//! copies a block waits for the acquiring loads, which follow one another.
[[nodiscard]] _CCCL_API constexpr bool __uses_packed_counts(const select_tuning& __tuning) noexcept
{
  return __tuning.copy != select_copy::bulk;
}

//! @brief The aggregate of a tile state of the scan that holds the @c _NumCounts counts of a tile. Two counts take a
//! half each, so that one pass over the tile states sums both.
template <int _NumCounts>
using __tile_aggregate_t = ::cuda::std::conditional_t<_NumCounts == 2, ::cuda::std::uint64_t, ::cuda::std::uint32_t>;

//! @brief The part of the input that one launch of a kernel handles. The launches run in the order of the stream. A
//! launch reads the counts of the items in front of its batch from @c __incoming_, and its last tile writes them for
//! the next batch to @c __outgoing_, or without one the counts of the call. The two are different buffers: a block
//! reads
//! @c __incoming_ when it starts, which can be after the last tile has written.
struct __tile_batch
{
  __offset_t __first_;
  __offset_t __size_;
  const ::cuda::std::uint64_t* __incoming_;
  ::cuda::std::uint64_t* __outgoing_;
};

//! @brief The temporary storage of an algorithm as its blocks use it. The host sets it to zero.
struct __temporary_storage
{
  __tile_state_t* __states_; // one state per tile
  ::cuda::std::uint32_t* __next_tile_; // the counters of the claimed tiles, in front of the states
};

//! @brief What the launch hands to a block of an algorithm.
struct __launch_state
{
  __temporary_storage __storage_;
  int __num_stages_;
  __tile_batch __batch_; // by default all items
  void* __shared_memory_; // where the block keeps its header and its stages
};

//! @brief Number of items of a batch, which one launch handles: it bounds the temporary storage, the indices of the
//! tiles and the counts of a batch, which fit into 32 bits. A multiple of 16 items, so that the tiles of every batch
//! have the alignment of the input.
[[nodiscard]] _CCCL_API constexpr __offset_t __batch_capacity(const select_tuning& __tuning, int __stripe_size) noexcept
{
  const int __span =
    __stripe_size > 0 ? (::cuda::std::min) (__tuning.tile_size(), __stripe_size) : __tuning.tile_size();
  return (::cuda::std::min) (__offset_t{__span} * (1 << 18), __offset_t{1} << 31);
}

//! @brief Upper bound of the number of tiles of an input: the first tile starts less than one vector in front of it,
//! and every stripe of @c __stripe_size items in the memory of one locality domain ends with a tile.
[[nodiscard]] _CCCL_API constexpr __offset_t
__max_tiles(const select_tuning& __tuning, __offset_t __num_items, int __stripe_size) noexcept
{
  const __offset_t __padded =
    (::cuda::std::min) (__num_items, ::cuda::__coop::__select::__batch_capacity(__tuning, __stripe_size)) + 15;
  const __offset_t __tiles = ::cuda::ceil_div(__padded, __offset_t{__tuning.tile_size()});
  return (::cuda::std::max) (__offset_t{1}, __stripe_size > 0 ? __tiles + __padded / __stripe_size + 1 : __tiles);
}

//! @brief Bytes of the state of a tile with @c _NumCounts counts: the packed word or the tile state of the scan.
template <int _NumCounts>
[[nodiscard]] _CCCL_API constexpr int __tile_state_bytes(const select_tuning& __tuning) noexcept
{
  return ::cuda::__coop::__select::__uses_packed_counts(__tuning)
         ? int{sizeof(::cuda::std::uint32_t)}
         : int{sizeof(::cuda::__coop::__warpspeed::__tile_state<__tile_aggregate_t<_NumCounts>>)};
}

//! @brief Number of @c __tile_state_t in front of the states of the tiles, which they keep aligned. They hold the
//! counters of the claimed tiles: one counter per locality domain, and with several of them the mask of those that run
//! a block.
template <int _NumCounts>
[[nodiscard]] _CCCL_API constexpr int __counter_states(const select_tuning& __tuning, int __stripe_size) noexcept
{
  const int __words     = __stripe_size > 0 ? __tuning.locality_domains + 1 : 1;
  const int __alignment = (::cuda::std::max) (::cuda::__coop::__select::__tile_state_bytes<_NumCounts>(__tuning),
                                              int{sizeof(__tile_state_t)});
  return ::cuda::round_up(__words * int{sizeof(::cuda::std::uint32_t)}, __alignment) / int{sizeof(__tile_state_t)};
}

//! @brief Bytes of the counters of the claimed tiles and of the tile states of an input with @c _NumCounts counts per
//! tile of a batch.
template <int _NumCounts>
[[nodiscard]] _CCCL_API constexpr ::cuda::std::size_t
__state_bytes(const select_tuning& __tuning, __offset_t __num_items, int __stripe_size) noexcept
{
  if (__num_items < 0)
  {
    return 0;
  }
  const __offset_t __tiles = ::cuda::__coop::__select::__max_tiles(__tuning, __num_items, __stripe_size);
  if (__tiles > __offset_t{(::cuda::std::numeric_limits<int>::max)()})
  {
    return 0;
  }
  return static_cast<::cuda::std::size_t>(__tiles) * ::cuda::__coop::__select::__tile_state_bytes<_NumCounts>(__tuning)
       + ::cuda::__coop::__select::__counter_states<_NumCounts>(__tuning, __stripe_size) * sizeof(__tile_state_t);
}

//! @brief Number of items between the 16-byte boundary in front of an item and the item.
template <class _Tp>
[[nodiscard]] _CCCL_API _CCCL_FORCEINLINE ::cuda::std::uint32_t __vector_phase(const _Tp* __item)
{
  return static_cast<::cuda::std::uint32_t>((reinterpret_cast<::cuda::std::uintptr_t>(__item) % 16) / sizeof(_Tp));
}

//! @brief The tiles of an input, of which the first holds @c __lead_ slots in front of the input and the last can hold
//! slots behind it. An empty input has one tile without items.
template <int _TileSize>
struct __tiling
{
  __offset_t __size_;
  __offset_t __start_;
  ::cuda::std::uint32_t __lead_;
  ::cuda::std::uint32_t __tiles_;

  _CCCL_API constexpr __tiling(__offset_t __num_items, ::cuda::std::uint32_t __num_lead, __offset_t __first = 0) noexcept
      : __size_(__num_items)
      , __start_(__first)
      , __lead_(__num_lead)
      , __tiles_(static_cast<::cuda::std::uint32_t>(
          (::cuda::std::max) (__offset_t{1}, ::cuda::ceil_div(__num_items + __num_lead, _TileSize))))
  {}

  // First slot of the tile that holds an item
  [[nodiscard]] _CCCL_API constexpr ::cuda::std::uint32_t __first_slot(::cuda::std::uint32_t __tile) const noexcept
  {
    return __tile == 0 ? __lead_ : 0;
  }

  // One past the last slot of the tile that holds an item
  [[nodiscard]] _CCCL_API constexpr ::cuda::std::uint32_t __last_slot(::cuda::std::uint32_t __tile) const noexcept
  {
    return static_cast<::cuda::std::uint32_t>(
      (::cuda::std::min) (__size_ + __lead_ - __offset_t{__tile} * _TileSize, __offset_t{_TileSize}));
  }

  // Index of the item in the first slot of the tile. Negative for a first tile that starts in front of the input.
  [[nodiscard]] _CCCL_API constexpr __offset_t __base(::cuda::std::uint32_t __tile) const noexcept
  {
    return __start_ + (__offset_t{__tile} * _TileSize - __lead_);
  }

  // Number of items in front of the tile
  [[nodiscard]] _CCCL_API constexpr __offset_t __first_item(::cuda::std::uint32_t __tile) const noexcept
  {
    return __base(__tile) + __first_slot(__tile);
  }
};

//! @brief The tiles of an input whose memory changes to the next locality domain after @c _StripeSlots slots. Each of
//! these stripes is split into tiles on its own, so that a tile lies in the memory of one locality domain: the last
//! tile of a stripe ends with the stripe. The tiles are numbered in the order of the input, of which the first holds
//! @c __lead_ slots in front of the input.
template <int _TileSize, int _StripeSlots>
struct __striped_tiling
{
  // Number of tiles of a stripe
  static constexpr ::cuda::std::uint32_t __stripe_tiles = ::cuda::ceil_div(_StripeSlots, _TileSize);

  __offset_t __size_;
  __offset_t __start_;
  ::cuda::std::uint32_t __lead_;
  ::cuda::std::uint32_t __tiles_;

  _CCCL_API constexpr __striped_tiling(
    __offset_t __num_items, ::cuda::std::uint32_t __num_lead, __offset_t __first = 0) noexcept
      : __size_(__num_items)
      , __start_(__first)
      , __lead_(__num_lead)
      , __tiles_(
          static_cast<::cuda::std::uint32_t>((::cuda::std::max) (__offset_t{1}, __count(__num_items + __num_lead))))
  {}

  // Number of tiles that hold the first slots of the input
  [[nodiscard]] _CCCL_API static constexpr __offset_t __count(__offset_t __slots) noexcept
  {
    return (__slots / _StripeSlots) * __stripe_tiles + ::cuda::ceil_div(__slots % _StripeSlots, _TileSize);
  }

  // Number of slots in front of the tile
  [[nodiscard]] _CCCL_API constexpr __offset_t __slots_before(::cuda::std::uint32_t __tile) const noexcept
  {
    return __offset_t{__tile / __stripe_tiles} * _StripeSlots + __offset_t{__tile % __stripe_tiles} * _TileSize;
  }

  // First slot of the tile that holds an item
  [[nodiscard]] _CCCL_API constexpr ::cuda::std::uint32_t __first_slot(::cuda::std::uint32_t __tile) const noexcept
  {
    return __tile == 0 ? __lead_ : 0;
  }

  // One past the last slot of the tile that holds an item
  [[nodiscard]] _CCCL_API constexpr ::cuda::std::uint32_t __last_slot(::cuda::std::uint32_t __tile) const noexcept
  {
    const __offset_t __rest = (::cuda::std::min) (__size_ + __lead_ - __slots_before(__tile),
                                                  _StripeSlots - __offset_t{__tile % __stripe_tiles} * _TileSize);
    return static_cast<::cuda::std::uint32_t>((::cuda::std::min) (__rest, __offset_t{_TileSize}));
  }

  // Index of the item in the first slot of the tile. Negative for a first tile that starts in front of the input.
  [[nodiscard]] _CCCL_API constexpr __offset_t __base(::cuda::std::uint32_t __tile) const noexcept
  {
    return __start_ + (__slots_before(__tile) - __lead_);
  }

  // Number of items in front of the tile
  [[nodiscard]] _CCCL_API constexpr __offset_t __first_item(::cuda::std::uint32_t __tile) const noexcept
  {
    return __base(__tile) + __first_slot(__tile);
  }

  // The tile with this index among the tiles of a locality domain, which owns every `__domains`-th stripe. The number
  // of tiles once the locality domain has no such tile.
  [[nodiscard]] _CCCL_API constexpr ::cuda::std::uint32_t __domain_tile(
    ::cuda::std::uint32_t __domains, ::cuda::std::uint32_t __domain, ::cuda::std::uint64_t __index) const noexcept
  {
    const ::cuda::std::uint64_t __stripe = __domain + __domains * (__index / __stripe_tiles);
    const ::cuda::std::uint64_t __tile   = __stripe * __stripe_tiles + __index % __stripe_tiles;
    return __tile < __tiles_ ? static_cast<::cuda::std::uint32_t>(__tile) : __tiles_;
  }

  // The locality domain of the tile
  [[nodiscard]] _CCCL_API constexpr ::cuda::std::uint32_t
  __domain_of(::cuda::std::uint32_t __domains, ::cuda::std::uint32_t __tile) const noexcept
  {
    return (__tile / __stripe_tiles) % __domains;
  }

  // The index of the tile among the tiles of its locality domain
  [[nodiscard]] _CCCL_API constexpr ::cuda::std::uint32_t
  __domain_index(::cuda::std::uint32_t __domains, ::cuda::std::uint32_t __tile) const noexcept
  {
    return __tile / __stripe_tiles / __domains * __stripe_tiles + __tile % __stripe_tiles;
  }
};
} // namespace __select

_CCCL_END_NAMESPACE_CUDA_COOP

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS) && __cccl_ptx_isa >= 800

#endif // _CUDA___COOP___SELECT_TILES_H
