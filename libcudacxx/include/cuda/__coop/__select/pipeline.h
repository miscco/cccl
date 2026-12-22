//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___COOP___SELECT_PIPELINE_H
#define _CUDA___COOP___SELECT_PIPELINE_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#if _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS) && __cccl_ptx_isa >= 800

#  include <cuda/__async_copy>
#  include <cuda/__bit/bitmask.h>
#  include <cuda/__cmath/ceil_div.h>
#  include <cuda/__coop/__select/classification.h>
#  include <cuda/__coop/__select/fixed_stride.h>
#  include <cuda/__coop/__select/layout.h>
#  include <cuda/__coop/__select/ranks.h>
#  include <cuda/__coop/__select/scatter.h>
#  include <cuda/__coop/__select/stage.h>
#  include <cuda/__coop/__select/tiles.h>
#  include <cuda/__coop/__select/tuning.h>
#  include <cuda/__coop/__select/unused.h>
#  include <cuda/__coop/__warpspeed/look_ahead.h>
#  include <cuda/__coop/__warpspeed/tile_state.h>
#  include <cuda/__coop/__warpspeed/warp_reduce.h>
#  include <cuda/__coop/group>
#  include <cuda/__coop/load.h>
#  include <cuda/__coop/store.h>
#  include <cuda/__iterator/counting_iterator.h>
#  include <cuda/__iterator/transform_iterator.h>
#  include <cuda/__memcpy_async/make_warp_uniform.h>
#  include <cuda/__warp/warp_shuffle.h>
#  include <cuda/atomic>
#  include <cuda/hierarchy>
#  include <cuda/ptx>
#  include <cuda/std/__algorithm/min.h>
#  include <cuda/std/__execution/env.h>
#  include <cuda/std/__functional/operations.h>
#  include <cuda/std/__iterator/iterator_traits.h>
#  include <cuda/std/__type_traits/conditional.h>
#  include <cuda/std/__type_traits/integral_constant.h>
#  include <cuda/std/__type_traits/is_same.h>
#  include <cuda/std/__type_traits/is_volatile.h>
#  include <cuda/std/__type_traits/remove_cv.h>
#  include <cuda/std/__utility/integer_sequence.h>
#  include <cuda/std/cstdint>

#  include <nv/target>

#  include <cuda/std/__cccl/prologue.h>

// The tile pipeline that the cooperative select and partition share: the roles of the warps of a block.

_CCCL_BEGIN_NAMESPACE_CUDA_COOP

namespace __select
{
//! @brief The type of the items of a sequence.
template <class _It>
using __value_t = typename ::cuda::std::iterator_traits<_It>::value_type;

template <class _It, class _Tp>
inline constexpr bool __is_pointer_to_v = false;

template <class _Up, class _Tp>
inline constexpr bool __is_pointer_to_v<_Up*, _Tp> =
  !::cuda::std::is_volatile_v<_Up> && ::cuda::std::is_same_v<::cuda::std::remove_cv_t<_Up>, _Tp>;

//! @brief What a vector access of a tile may assume: 16-byte boundaries, or nothing where items are accessed one by
//! one.
template <bool _Vectors>
using __tile_alignment_t =
  ::cuda::std::conditional_t<_Vectors, ::cuda::__coop::overaligned_t<16>, ::cuda::__coop::element_aligned_t>;

//! @brief What the roles of a block share besides the stages, which follow it in shared memory.
struct __block_header
{
  alignas(16)::uint4 __claim_; // response of the launch control to the claim of a tile
  __phase_barrier<1> __claimed_; // the response is there
};

//! @brief What the load warp keeps between its claims from the counters of the locality domains.
struct __locality_state
{
  ::cuda::std::uint32_t __domain_; // the locality domain of the block
  ::cuda::std::uint32_t __patience_; // number of looks at an unclaimed tile of a locality domain without a block
                                     // before the block takes it
  bool __all_alive_ = false; // whether every locality domain runs a block of the grid
};

//! @brief The constants and the types of the tile pipeline of a block that selects or partitions the tiles that it
//! claims, in the layout of the lookahead scan. It holds no state: a role takes the state that it shares with others
//! by its scope, the @c __grid_state of all blocks and the @c __stage_ring of its block, next to what it uses of the
//! arguments of the algorithm. The warps of the block take one role each and hand the tiles on through a ring of
//! stages in shared memory:
//!
//! - The load warp claims the next tiles of the input and loads each into a free stage with a bulk copy. The compute
//!   warps load the tiles that no bulk copy can load, and the load warp can bring those into L1 for them.
//! - The compute warps classify the tile and publish its counts to the other blocks. Then they pack the tile in front
//!   of it, whose prefix is resolved in the meantime, into the output segments.
//! - The lookahead warp sums the counts of all tiles in front of the tile.
//! - The store warp stores the output segments with bulk copies. The compute warps store the segments that no bulk
//!   copy can store.
//!
//! Vector accesses and bulk copies move the items of contiguous sequences of a type that fills 16-byte vectors. The
//! items of all other sequences are accessed one by one. Tiles of items that are too large for the stages stay with
//! the threads of the compute warps, which write each item to its position of the output.
//!
//! The launch gives the block as many stages of the tuning as fit into its shared memory. A block with a single stage
//! packs each tile before it loads the next one.
//!
//! @c _ArgumentsT is what the algorithm works on: the input and the outputs of the @c __num_segments output segments
//! of a tile, of which @c __num_counts are counted. Where the items go is up to the algorithm: it passes a function
//! object to the pipeline that hands the items of the calling thread, and their flags or the item in front of them
//! where the operation takes those, to the tile algorithm of its operation, which ranks the items of the tile in the
//! stage. It gets the items with @c __load_items and hands those that the thread has to write to @c __stage_items.
template <class _TuningGetter, class _ArgumentsT>
struct __pipeline_traits
{
  //---------------------------------------------------------------------
  // Types and constants
  //---------------------------------------------------------------------
  static constexpr select_tuning __tuning = _TuningGetter{}();

  static constexpr int __num_segments = _ArgumentsT::__num_segments;
  static constexpr int __num_counts   = _ArgumentsT::__num_counts;

  using __arguments_t                      = _ArgumentsT;
  using __item_t                           = __value_t<typename _ArgumentsT::__input_t>;
  using __count_t                          = typename _ArgumentsT::__count_t;
  using __layout_t                         = ::cuda::__coop::__select::__layout<__num_segments>;
  static constexpr bool __reverse_rejected = _ArgumentsT::__reverse_rejected;
  static constexpr bool __in_place         = _ArgumentsT::__in_place;

  // The output of a segment
  template <int _Segment>
  using __output_t = typename _ArgumentsT::template __output_t<_Segment>;

  static constexpr int __compute_warps    = __tuning.compute_warps;
  static constexpr int __items_per_thread = __tuning.items_per_thread;
  static constexpr int __tile_size        = __tuning.tile_size();
  static constexpr int __block_threads    = __tuning.block_threads();
  static constexpr bool __launch_control  = __tuning.claim == select_claim::launch_control;

  static constexpr int __item_size           = int{sizeof(__item_t)};
  static constexpr int __item_alignment      = int{alignof(__item_t)};
  static constexpr bool __trivially_copyable = __can_stage_v<__item_t>;
  static constexpr bool __staged = ::cuda::__coop::__select::__staged(__tuning, __item_alignment, __trivially_copyable);
  static constexpr bool __packed_counts = ::cuda::__coop::__select::__uses_packed_counts(__tuning);
  using __aggregate_t                   = __tile_aggregate_t<__num_counts>;
  using __state_t                       = ::cuda::__coop::__warpspeed::__tile_state<__aggregate_t>;
  // The block has a store warp
  static constexpr bool __bulk = __tuning.copy == select_copy::bulk;
  // Vector accesses and bulk copies move the items
  static constexpr bool __vectors =
    __staged && ::cuda::__coop::__select::__word_like(__item_size, __item_alignment, __trivially_copyable);
  static constexpr int __vector_items =
    ::cuda::__coop::__select::__vector_items(__tuning, __item_size, __item_alignment, __trivially_copyable);
  static constexpr int __padding_items = 3 * __vector_items;
  // The compute threads own the vectors of `__row_items` items of a tile in turns: no thread of a warp is more than a
  // few vectors away from its neighbours, which keeps their accesses to a stage on different banks
  static constexpr int __row_items =
    ::cuda::__coop::__select::__row_items(__tuning, __item_size, __item_alignment, __trivially_copyable);
  static constexpr int __num_rows = __items_per_thread / __row_items;
  // Number of flags that a thread loads at once from a partial tile: they lie in one row, their marks in one word.
  // More than 8 at once take the registers of a block of SM86.
  static constexpr int __flag_vector = (::cuda::std::min) (__row_items & -__row_items, 8);
  using __ownership_t                = ::cuda::__coop::striped_t<__row_items>;
  using __result_t = ::cuda::__coop::__select::__result_of<__num_segments, __items_per_thread, __ownership_t>;
  // Number of slots of a stripe of the input in the memory of one locality domain, and the number of these domains
  static constexpr int __stripe_slots = ::cuda::__coop::__select::__stripe_items(__tuning, __item_size);
  static constexpr int __domains      = __stripe_slots > 0 ? __tuning.locality_domains : 1;
  static constexpr int __num_slots =
    ::cuda::__coop::__select::__stage_slots(__tuning, __item_size, __item_alignment, __trivially_copyable);

  static constexpr bool __vector_load = __vectors && __is_pointer_to_v<typename _ArgumentsT::__input_t, __item_t>;
  static constexpr bool __bulk_load   = __bulk && __vector_load;
  template <int _Segment>
  static constexpr bool __vector_store = __vectors && __is_pointer_to_v<__output_t<_Segment>, __item_t>;
  template <int _Segment>
  static constexpr bool __bulk_store = __bulk && __vector_store<_Segment>;
  static constexpr bool __any_bulk_store =
    __bulk_store<0> || (__num_segments > 1 && __bulk_store<1>) || (__num_segments > 2 && __bulk_store<2>);
  static constexpr bool __all_bulk_stores =
    __bulk_store<0> && (__num_segments < 2 || __bulk_store<1>) && (__num_segments < 3 || __bulk_store<2>);
  // A select whose compute threads store the output scatters a tile that keeps at most one item in
  // `__sparse_tile_ratio`: the stores of so few items cost less than packing them in the stage first.
  static constexpr bool __scatters_sparse_tiles = __num_segments == 1 && !__bulk_store<0>;
  static constexpr int __sparse_tile_ratio      = 8;
  // Whether L1 evicts the lines of a vector load of the input first
  using __input_cache_t = ::cuda::std::
    conditional_t<__tuning.evict_first, ::cuda::__coop::load_cache::evict_first_t, ::cuda::__coop::load_cache::normal_t>;

  // The first compute warp scans one count per compute warp
  static_assert(::cuda::__coop::__select::__valid_shape(__tuning));
  // A word holds the bits of the items of a row, and a thread accesses the whole vectors of its rows
  static_assert(__items_per_thread > 0 && __row_items <= ::cuda::__coop::__select::__max_row_items
                && __row_items % __vector_items == 0);
  // Both counts of a tile share one word
  static_assert(__tile_size < (1 << 16));
  // The tiles of a stripe start at 16-byte boundaries like the stripe
  static_assert(__domains == 1 || (__tuning.locality_stripe_bytes > 0 && __tuning.locality_stripe_bytes % 16 == 0));
  static_assert(__domains <= 16);
  static_assert(__tuning.locality_patience >= 0);
  static_assert(__num_segments >= 1 && __num_segments <= 3);
  // The packed counts of a tile hold two counts
  static_assert(__num_counts == 1 || __num_counts == 2);

  using __stage_t  = __stage<__item_t, __num_slots, __compute_warps, __num_rows>;
  using __tiling_t = ::cuda::std::
    conditional_t<(__stripe_slots > 0), __striped_tiling<__tile_size, __stripe_slots>, __tiling<__tile_size>>;

  // The launch sizes the shared memory of the block without the types of the pipeline
  static_assert(!__staged || __num_slots >= __tile_size + __padding_items);
  static_assert(sizeof(__block_header) == ::cuda::__coop::__select::__header_bytes);
  static_assert(
    sizeof(__stage_t)
    == ::cuda::__coop::__select::__stage_bytes(__tuning, __item_size, __item_alignment, __trivially_copyable));
  static_assert(sizeof(__block_header) % alignof(__stage_t) == 0);
  // Every device grants the kernel the shared memory of a block with one stage
  static_assert(sizeof(__block_header) + sizeof(__stage_t) <= ::cuda::__coop::__select::__max_smem_per_block,
                "A tile of the lookahead tuning does not fit into 48 KiB of shared memory");

  struct __kept_items
  {
    __item_t __values_[__items_per_thread];
  };

  struct __no_items
  {};

  //! @brief What a compute thread keeps of a classified tile until it packs the tile.
  struct __thread_state
  {
    __result_t __result_{};
    ::cuda::std::conditional_t<__staged, __no_items, __kept_items> __items_; // the items of a tile that is not staged
  };
};

//! @brief What the blocks of a grid share: the tiles of the batch of the launch and, in the temporary storage, what
//! the blocks tell each other about them.
template <class _Traits>
struct __grid_state
{
  __tile_state_t* __states_; // one state per tile
  // For claims from the counter: per locality domain, the number of its tiles that are claimed. With several locality
  // domains, a mask of those that run a block of the grid follows.
  ::cuda::std::uint32_t* __next_tile_;
  __tile_batch __batch_;
  typename _Traits::__tiling_t __tiles_;
};

//! @brief What the roles of a block share, in the shared memory of the block.
template <class _Traits>
struct __stage_ring
{
  __block_header& __header_;
  typename _Traits::__stage_t* __stages_; // the ring of stages, which follow the header
  ::cuda::std::uint32_t __num_stages_;
};

//! @brief Position of an item of an output within its 16-byte vector. Only vector accesses and bulk copies care.
template <int _Segment, class _Traits>
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE ::cuda::std::uint32_t
__output_phase([[maybe_unused]] const typename _Traits::__arguments_t& __args, [[maybe_unused]] __offset_t __dest)
{
  if constexpr (_Traits::template __vector_store<_Segment>)
  {
    return ::cuda::__coop::__select::__vector_phase(__args.template __output_of<_Segment>() + __dest);
  }
  else
  {
    return 0;
  }
}

//! @brief Where the items of a tile go. The slots of each segment of a staged tile get the alignment of its output,
//! which takes less than one vector of padding per segment.
template <class _Traits>
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE typename _Traits::__layout_t __layout_of(
  const typename _Traits::__arguments_t& __args,
  __offset_t __first_item,
  ::cuda::std::uint32_t __valid,
  ::cuda::std::uint32_t __counts,
  const __offset_t (&__prefix)[2])
{
  auto __where = ::cuda::__coop::__select::__make_layout<_Traits::__num_segments, _Traits::__reverse_rejected>(
    __args.__num_items_, __first_item, __valid, __counts, __prefix);
  if constexpr (_Traits::__staged)
  {
    auto& __first   = __where.__parts_[0];
    __first.__slot_ = ::cuda::__coop::__select::__output_phase<0, _Traits>(__args, __first.__dest_);
    if constexpr (_Traits::__num_segments > 1)
    {
      auto& __second    = __where.__parts_[1];
      const auto __next = __first.__slot_ + __first.__count_;
      __second.__slot_  = __next
                        + ((::cuda::__coop::__select::__output_phase<1, _Traits>(__args, __second.__dest_) - __next)
                           & (_Traits::__vector_items - 1));
    }
    if constexpr (_Traits::__num_segments == 3)
    {
      auto& __third     = __where.__parts_[2];
      const auto __next = __where.__parts_[1].__slot_ + __where.__parts_[1].__count_;
      __third.__slot_   = __next
                        + ((::cuda::__coop::__select::__output_phase<2, _Traits>(__args, __third.__dest_) - __next)
                           & (_Traits::__vector_items - 1));
    }
  }
  return __where;
}

//---------------------------------------------------------------------
// The compute warps
//---------------------------------------------------------------------

//! @brief A partial tile starts at its first real item, including when the input starts inside a vector. Items take
//! a @c __fill: nvcc keeps an item without a value in its register from one tile to the next.
template <bool _Full, class _Tiling, class _Mapping, class _InputIt, class _Tp, int _Items>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void __load_tile(
  const _Tiling& __tiles,
  const _Mapping& __mapping,
  _InputIt __from,
  ::cuda::std::uint32_t __tile,
  ::cuda::std::uint32_t __count,
  _Tp (&__items)[_Items],
  const _Tp& __fill)
{
  if constexpr (_Full)
  {
    ::cuda::__coop::load(__mapping, __from + __tiles.__base(__tile), __items);
  }
  else
  {
    ::cuda::__coop::load(
      __mapping,
      __from + __tiles.__first_item(__tile),
      __items,
      ::cuda::__coop::partial_tile(__count),
      __fill,
      ::cuda::__coop::element_aligned);
  }
}

//! @brief Returns the flag of the item of a tile that is nearest to a slot.
template <class _FlagsIt>
struct __nearest_flag
{
  _FlagsIt __flags_; // the flag of the first item of the tile
  __bounds_t __bounds_;

  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE auto operator()(::cuda::std::uint32_t __slot) const
  {
    const auto __last = __bounds_.last - __bounds_.first - 1;
    return __flags_[(::cuda::std::min) (::cuda::__coop::__select::__items_before(__bounds_, __slot), __last)];
  }
};

//! @brief Loads the flags of a tile with items. Behind a bulk load a slot outside of @c __bounds takes the flag of
//! the nearest item: a flag whose load depends on the bounds keeps its register from one tile to the next.
template <bool _Full, class _Traits, class _Mapping, class _FlagsIt, class _Flag, int _Items>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void __load_flags(
  const __grid_state<_Traits>& __grid,
  const _Mapping& __mapping,
  _FlagsIt __from,
  ::cuda::std::uint32_t __tile,
  [[maybe_unused]] __bounds_t __bounds,
  _Flag (&__flags)[_Items])
{
  if constexpr (_Full)
  {
    ::cuda::__coop::load(__mapping, __from + __grid.__tiles_.__base(__tile), __flags);
  }
  else if constexpr (_Traits::__bulk_load)
  {
    ::cuda::__coop::load(
      __mapping,
      ::cuda::make_transform_iterator(
        ::cuda::make_counting_iterator(::cuda::std::uint32_t{0}),
        __nearest_flag<_FlagsIt>{__from + __grid.__tiles_.__first_item(__tile), __bounds}),
      __flags);
  }
  else
  { // the flags follow the items, which a thread loads inside the bounds as well
    ::cuda::__coop::__select::__load_tile<false>(
      __grid.__tiles_, __mapping, __from, __tile, __bounds.last - __bounds.first, __flags, _Flag{});
  }
}

//! @brief Tells whether a flag selects its item.
template <class _ArgumentsT>
struct __flag_selects
{
  _ArgumentsT& __args_;

  template <class _Flag>
  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE bool operator()(_Flag& __flag) const
  {
    if constexpr (::cuda::std::is_same_v<typename _ArgumentsT::__select_op_t, __unused_t>)
    {
      return static_cast<bool>(__flag);
    }
    else
    {
      return static_cast<bool>(__args_.__select_op_(__flag));
    }
  }
};

//! @brief Marks the items that the flags of the calling thread select.
template <bool _Full, class _Group, class _Traits, class _Mapping>
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE __marks<_Traits::__items_per_thread> __mark_flags(
  const _Group& __group,
  const __grid_state<_Traits>& __grid,
  typename _Traits::__arguments_t& __args,
  const _Mapping& __mapping,
  ::cuda::std::uint32_t __tile,
  __bounds_t __bounds)
{
  using __arguments_t              = typename _Traits::__arguments_t;
  using __flag_t                   = __value_t<typename __arguments_t::__flags_t>;
  constexpr int __items_per_thread = _Traits::__items_per_thread;
  constexpr int __row_items        = _Traits::__row_items;
  constexpr int __num_rows         = _Traits::__num_rows;
  constexpr int __flag_vector      = _Traits::__flag_vector;
  __flag_selects<__arguments_t> __selected{__args};
  const auto __count = __bounds.last - __bounds.first;
  if (!_Full && __count == 0)
  {
    return {};
  }
  // In a partition, even one long row competes with the output positions for registers.
  if constexpr (!_Full
                && (__num_rows > 1 || _Traits::__domains > 1 || (_Traits::__num_segments > 1 && __row_items > 16)))
  { // The compiler can keep the offsets of an unrolled flag load live across tiles.
    // A loop computes them as it visits the flags and keeps just their marks. It takes the flags a vector at a time:
    // a thread waits for every load of a loop over single flags.
    __marks<__items_per_thread> __found{};
    // The flag of the first item of the tile, which lies at the slot `__bounds.first`
    const auto __from =
      ::cuda::__coop::tile_origin(__args.__flags_ + __grid.__tiles_.__first_item(__tile), __bounds.first);
    _CCCL_PRAGMA_NOUNROLL()
    for (int __start = 0; __start < __items_per_thread; __start += __flag_vector)
    {
      const auto __vector = __mapping.template slice<__flag_vector>(static_cast<::cuda::std::size_t>(__start));
      __flag_t __flags[__flag_vector];
      ::cuda::__coop::load(__vector, __from, __flags, __bounds, __flag_t{}, ::cuda::__coop::element_aligned);
      ::cuda::std::uint32_t __bits = 0;
      _CCCL_PRAGMA_UNROLL_FULL()
      for (int __i = 0; __i < __flag_vector; ++__i)
      {
        __bits |= ::cuda::std::uint32_t{__selected(__flags[__i])} << __i;
      }
      __found.__first_.template __set_field_in_word<__flag_vector>(__start, __bits & __vector.valid_mask(__bounds));
    }
    return __found;
  }
  else
  {
    __flag_t __flags[__items_per_thread];
    ::cuda::__coop::__select::__load_flags<_Full>(__grid, __mapping, __args.__flags_, __tile, __bounds, __flags);
    return ::cuda::__coop::__select::__mark<__row_items>(__group, __bounds, __flags, __selected);
  }
}

//! @brief Loads the slots of the calling thread from a stage, those without an item as well: an item whose load
//! depends on the bounds keeps its register from one tile to the next.
template <class _Traits, class _Mapping>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void
__load_stage(const _Mapping& __mapping,
             typename _Traits::__stage_t& __stage,
             typename _Traits::__item_t (&__items)[_Traits::__items_per_thread])
{
  ::cuda::__coop::load(__mapping, __stage.__items_, __items, ::cuda::__coop::overaligned<16>);
}

//! @brief Loads the items of the calling thread: from the stage behind a bulk load, otherwise from the input.
template <bool _Full, class _Traits, class _Mapping>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void __load_items(
  [[maybe_unused]] const __grid_state<_Traits>& __grid,
  const _Mapping& __mapping,
  [[maybe_unused]] typename _Traits::__arguments_t::__input_t __d_in,
  typename _Traits::__stage_t& __stage,
  ::cuda::std::uint32_t __tile,
  ::cuda::std::uint32_t __count,
  typename _Traits::__item_t (&__items)[_Traits::__items_per_thread])
{
  if constexpr (_Traits::__bulk_load)
  {
    ::cuda::__coop::__select::__load_stage<_Traits>(__mapping, __stage, __items);
  }
  else
  {
    if constexpr (_Full && _Traits::__vector_load)
    {
      ::cuda::__coop::load(
        __mapping,
        __d_in + __grid.__tiles_.__base(__tile),
        __items,
        ::cuda::std::execution::env{::cuda::__coop::overaligned<16>, typename _Traits::__input_cache_t{}});
    }
    else
    {
      ::cuda::__coop::__select::__load_tile<_Full>(
        __grid.__tiles_, __mapping, __d_in, __tile, __count, __items, typename _Traits::__item_t{});
    }
  }
}

//! @brief Stages the items of the calling thread unless a bulk load did. A thread that writes none of its items
//! need not stage them.
template <bool _Full, class _Traits, class _Mapping>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void __stage_items(
  [[maybe_unused]] const _Mapping& __mapping,
  [[maybe_unused]] typename _Traits::__stage_t& __stage,
  [[maybe_unused]] ::cuda::std::uint32_t __count,
  [[maybe_unused]] const typename _Traits::__item_t (&__items)[_Traits::__items_per_thread])
{
  if constexpr (_Traits::__staged && !_Traits::__bulk_load)
  {
    if constexpr (_Full || _Traits::__num_rows > 1)
    { // The load filled unused slots and the stage holds a whole tile. Guarding each store can spill across rows.
      ::cuda::__coop::store(__mapping, __stage.__items_, __items, ::cuda::__coop::overaligned<16>);
    }
    else
    {
      ::cuda::__coop::store(
        __mapping, __stage.__items_, __items, ::cuda::__coop::partial_tile(__count), ::cuda::__coop::element_aligned);
    }
  }
}

//! @brief The slot of the first item of a tile in the stage. Only a bulk copy keeps the slots in front of the first
//! item, which match the alignment of the input.
template <bool _Full = false, class _Traits>
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE ::cuda::std::uint32_t
__first_stage_slot([[maybe_unused]] const __grid_state<_Traits>& __grid, [[maybe_unused]] ::cuda::std::uint32_t __tile)
{
  if constexpr (_Traits::__bulk_load && !_Full)
  {
    return __grid.__tiles_.__first_slot(__tile);
  }
  else
  {
    return 0;
  }
}

//! @brief Marks where the items of the calling thread go and scans the counts of the tile.
template <bool _Full, class _Group, class _Traits, class _Classify>
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE typename _Traits::__thread_state __classify_tile(
  _Group __group,
  const __grid_state<_Traits>& __grid,
  typename _Traits::__arguments_t& __args,
  const _Classify& __classify,
  typename _Traits::__stage_t& __stage,
  ::cuda::std::uint32_t __tile)
{
  const auto __mapping =
    ::cuda::__coop::make_tile_mapping<_Traits::__items_per_thread>(__group, typename _Traits::__ownership_t{});
  const auto __count =
    _Full ? _Traits::__tile_size : __grid.__tiles_.__last_slot(__tile) - __grid.__tiles_.__first_slot(__tile);
  const auto __first  = ::cuda::__coop::__select::__first_stage_slot<_Full>(__grid, __tile);
  const auto __bounds = ::cuda::__coop::partial_tile(__first, __first + __count);
  typename _Traits::__thread_state __state;
  if constexpr (_Traits::__staged)
  {
    typename _Traits::__item_t __items[_Traits::__items_per_thread];
    __state.__result_ = __classify(
      ::cuda::std::bool_constant<_Full>{}, __group, __grid, __args, __mapping, __stage, __tile, __bounds, __items);
  }
  else
  {
    __state.__result_ = __classify(
      ::cuda::std::bool_constant<_Full>{},
      __group,
      __grid,
      __args,
      __mapping,
      __stage,
      __tile,
      __bounds,
      __state.__items_.__values_);
  }
  return __state;
}

//! @brief The packed counts of the first and of the second part of a ranked tile.
template <class _Traits>
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE ::cuda::std::uint32_t
__tile_counts(const typename _Traits::__stage_t& __stage)
{
  return ::cuda::__coop::__select::__total<_Traits::__num_segments, _Traits::__items_per_thread, _Traits::__row_items>(
    __stage.__ranks_);
}

//! @brief Whether an in-place tile keeps all of its items where they are. Such a tile is not written: the tile
//! behind it may still read its last item, as the predecessor of the first item of a @c unique.
template <class _Traits>
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE bool __unchanged(
  const __grid_state<_Traits>& __grid, ::cuda::std::uint32_t __tile, const typename _Traits::__layout_t& __where)
{
  return _Traits::__in_place && __where.__parts_[0].__dest_ == __grid.__tiles_.__first_item(__tile)
      && __where.__parts_[0].__count_ == __grid.__tiles_.__last_slot(__tile) - __grid.__tiles_.__first_slot(__tile);
}

//! @brief Publishes the counts of a tile to the lookahead warps of all blocks.
template <class _Traits>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void
__publish(const __grid_state<_Traits>& __grid, ::cuda::std::uint32_t __tile, ::cuda::std::uint32_t __counts)
{
  // All compute threads have finished reading items and flags at the classify barrier. Pair this
  // release fence with the acquiring lookahead lanes before another block overwrites the input.
  if constexpr (_Traits::__in_place)
  {
    ::cuda::atomic_thread_fence(::cuda::std::memory_order_release, ::cuda::thread_scope_device);
  }
  if constexpr (_Traits::__packed_counts)
  { // Zero is a tile without counts. The counts of a tile sum to at most `__tile_size`, so adding one cannot wrap.
    ::cuda::__coop::__warpspeed::__atomic_store_relaxed(
      reinterpret_cast<::cuda::std::uint32_t*>(__grid.__states_) + __tile, __counts + 1u);
  }
  else
  {
    typename _Traits::__aggregate_t __aggregate = __counts & 0xffffu;
    if constexpr (_Traits::__num_counts == 2)
    {
      __aggregate |= typename _Traits::__aggregate_t{__counts >> 16} << 32;
    }
    ::cuda::__coop::__warpspeed::__store_tile_aggregate(
      reinterpret_cast<typename _Traits::__state_t*>(__grid.__states_),
      ::cuda::__coop::__warpspeed::__scan_state::__tile_aggregate,
      __aggregate,
      static_cast<int>(__tile),
      static_cast<int>(__grid.__tiles_.__tiles_));
  }
}

//! @brief Packs the items of a classified tile into the output segments, in place.
template <class _Traits, class _Group>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void __pack(
  _Group __group,
  typename _Traits::__stage_t& __stage,
  const typename _Traits::__layout_t& __where,
  ::cuda::std::uint32_t __first,
  ::cuda::std::uint32_t __count,
  const typename _Traits::__thread_state& __kept)
{
  typename _Traits::__item_t __items[_Traits::__items_per_thread];
  ::cuda::__coop::__select::__load_stage<_Traits>(
    ::cuda::__coop::make_tile_mapping<_Traits::__items_per_thread>(__group, typename _Traits::__ownership_t{}),
    __stage,
    __items);
  // Every thread reads its items before any of them writes: a segment can cover the items of any other thread
  __group.sync();
  ::cuda::__coop::__select::__scatter<true, _Traits::__reverse_rejected, _Traits::__row_items>(
    __group,
    __stage.__ranks_,
    ::cuda::__coop::partial_tile(__first, __first + __count),
    __items,
    __kept.__result_,
    __where,
    __stage.__items_);
}

//! @brief Writes the items of a classified tile from the threads that hold them to the outputs.
template <class _Traits, class _Group, int... _Segments>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void __scatter_tile(
  _Group __group,
  const typename _Traits::__arguments_t& __args,
  typename _Traits::__stage_t& __stage,
  __bounds_t __bounds,
  const typename _Traits::__thread_state& __kept,
  const typename _Traits::__layout_t& __where,
  ::cuda::std::integer_sequence<int, _Segments...>)
{
  ::cuda::__coop::__select::__scatter<false, _Traits::__reverse_rejected, _Traits::__row_items>(
    __group,
    __stage.__ranks_,
    __bounds,
    __kept.__items_.__values_,
    __kept.__result_,
    __where,
    __args.template __output_of<_Segments>()...);
}

//! @brief Stores the kept items of a staged tile of a select from the threads that own them, without packing them.
template <class _Traits, class _Group>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void __scatter_stage(
  _Group __group,
  const typename _Traits::__arguments_t& __args,
  typename _Traits::__stage_t& __stage,
  ::cuda::std::uint32_t __first,
  ::cuda::std::uint32_t __count,
  const typename _Traits::__thread_state& __kept,
  const typename _Traits::__layout_t& __where)
{
  typename _Traits::__item_t __items[_Traits::__items_per_thread];
  ::cuda::__coop::__select::__load_stage<_Traits>(
    ::cuda::__coop::make_tile_mapping<_Traits::__items_per_thread>(__group, typename _Traits::__ownership_t{}),
    __stage,
    __items);
  ::cuda::__coop::__select::__scatter<false, _Traits::__reverse_rejected, _Traits::__row_items>(
    __group,
    __stage.__ranks_,
    ::cuda::__coop::partial_tile(__first, __first + __count),
    __items,
    __kept.__result_,
    __where,
    __args.template __output_of<0>());
}

//! @brief Stores a packed segment of the stage unless a bulk copy does. The slots of a segment whose output takes
//! vector accesses are aligned like that output.
template <int _Segment, class _Traits, class _Group>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void __store_segment(
  [[maybe_unused]] _Group __group,
  [[maybe_unused]] const typename _Traits::__arguments_t& __args,
  [[maybe_unused]] typename _Traits::__stage_t& __stage,
  [[maybe_unused]] const typename _Traits::__layout_t& __where)
{
  if constexpr (!_Traits::template __bulk_store<_Segment>)
  {
    using __item_t                = typename _Traits::__item_t;
    constexpr int __vector_items  = _Traits::__vector_items;
    constexpr bool __vector_store = _Traits::template __vector_store<_Segment>;
    const auto __part             = __where.__parts_[_Segment];
    if (__part.__count_ == 0)
    {
      return;
    }
    const __item_t* const __slots = __stage.__items_ + __part.__slot_;
    const auto __dest             = __args.template __output_of<_Segment>() + __part.__dest_;
    ::cuda::std::uint32_t __head  = 0; // number of items in front of the first 16-byte boundary of such an output
    if constexpr (__vector_store && __vector_items > 1)
    { // thread `__i` stores item `__i` of them
      __head =
        (::cuda::std::min) ((__vector_items - __part.__slot_ % __vector_items) % __vector_items, __part.__count_);
      const auto __mapping = ::cuda::__coop::make_tile_mapping<1>(__group);
      const auto __bounds  = ::cuda::__coop::partial_tile(__head);
      __item_t __item[1];
      ::cuda::__coop::load(__mapping, __slots, __item, __bounds, ::cuda::__coop::element_aligned);
      ::cuda::__coop::store(__mapping, __dest, __item, __bounds, ::cuda::__coop::element_aligned);
      if (__head == __part.__count_)
      {
        return;
      }
    }
    const auto __mapping = ::cuda::__coop::make_tile_mapping<_Traits::__items_per_thread>(
      __group, ::cuda::__coop::striped_vectors<__vector_items>);
    const auto __bounds = ::cuda::__coop::partial_tile(__part.__count_ - __head);
    __item_t __items[_Traits::__items_per_thread];
    ::cuda::__coop::load(__mapping, __slots + __head, __items, __bounds, __tile_alignment_t<_Traits::__vectors>{});
    ::cuda::__coop::store(__mapping, __dest + __head, __items, __bounds, __tile_alignment_t<__vector_store>{});
  }
}

//! @brief Writes a classified tile to the outputs once its prefix is known, except for what the store warp stores.
template <class _Group, class _Traits>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void __emit_tile(
  _Group __group,
  const __grid_state<_Traits>& __grid,
  const typename _Traits::__arguments_t& __args,
  typename _Traits::__stage_t& __stage,
  ::cuda::std::uint32_t __parity,
  ::cuda::std::uint32_t __tile,
  const typename _Traits::__thread_state& __kept)
{
  const auto& __tiles = __grid.__tiles_;
  __stage.__prefixed_.__wait(__parity);
  const auto __first = __tiles.__first_slot(__tile);
  const auto __count = __tiles.__last_slot(__tile) - __first;
  const auto __where = ::cuda::__coop::__select::__layout_of<_Traits>(
    __args,
    __tiles.__first_item(__tile),
    __count,
    ::cuda::__coop::__select::__tile_counts<_Traits>(__stage),
    __stage.__prefix_);
  if (!::cuda::__coop::__select::__unchanged(__grid, __tile, __where))
  {
    if constexpr (_Traits::__staged)
    {
      const auto& __selected   = __where.__parts_[0];
      const auto __stage_first = ::cuda::__coop::__select::__first_stage_slot(__grid, __tile);
      const bool __packs =
        _Traits::__num_segments != 1
        || (__selected.__count_ != 0 && (__selected.__count_ != __count || __selected.__slot_ != __stage_first));
      bool __stored = false;
      if constexpr (_Traits::__scatters_sparse_tiles)
      {
        if (__packs && __selected.__count_ * _Traits::__sparse_tile_ratio <= __count)
        {
          ::cuda::__coop::__select::__scatter_stage<_Traits>(
            __group, __args, __stage, __stage_first, __count, __kept, __where);
          __stored = true;
        }
      }
      if (!__stored)
      {
        if (__packs)
        {
          ::cuda::__coop::__select::__pack<_Traits>(__group, __stage, __where, __stage_first, __count, __kept);
        }
        if constexpr (!_Traits::__all_bulk_stores)
        {
          if (__packs)
          { // the segments hold the items of all threads
            __group.sync();
          }
          // Computed again from the stage, the layout does not hold registers during the pack
          const auto __packed = ::cuda::__coop::__select::__layout_of<_Traits>(
            __args,
            __tiles.__first_item(__tile),
            __count,
            ::cuda::__coop::__select::__tile_counts<_Traits>(__stage),
            __stage.__prefix_);
          ::cuda::__coop::__select::__store_segment<0, _Traits>(__group, __args, __stage, __packed);
          if constexpr (_Traits::__num_segments > 1)
          {
            ::cuda::__coop::__select::__store_segment<1, _Traits>(__group, __args, __stage, __packed);
          }
          if constexpr (_Traits::__num_segments > 2)
          {
            ::cuda::__coop::__select::__store_segment<2, _Traits>(__group, __args, __stage, __packed);
          }
        }
      }
    }
    else
    {
      ::cuda::__coop::__select::__scatter_tile<_Traits>(
        __group,
        __args,
        __stage,
        ::cuda::__coop::partial_tile(::cuda::std::uint32_t{0}, __count),
        __kept,
        __where,
        ::cuda::std::make_integer_sequence<int, _Traits::__num_segments>{});
    }
  }
  if constexpr (_Traits::__bulk)
  {
    __stage.__packed_.__arrive(__group);
  }
  else
  { // No thread reads the stage anymore when the next tile is loaded into it
    __group.sync();
    __stage.__empty_.__arrive(__group);
  }
}

//! @brief Classifies the tiles of the block with @c __classify. The tile in front of the one that is classified is
//! packed afterwards: the lookahead warp resolves its prefix in the meantime, so the compute warps never wait for
//! other blocks while there is a tile to classify. Only a block with a single stage has to pack a tile before it gets
//! the next one.
template <class _Group, class _Traits, class _Classify>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void __compute_role(
  _Group __group,
  const __stage_ring<_Traits>& __ring,
  const __grid_state<_Traits>& __grid,
  typename _Traits::__arguments_t& __args,
  const _Classify& __classify)
{
  using __stage_t      = typename _Traits::__stage_t;
  using __thread_state = typename _Traits::__thread_state;
  const auto& __tiles  = __grid.__tiles_;
  __thread_state __kept;
  __ring_cursor __before;
  ::cuda::std::uint32_t __pending = __tiles.__tiles_; // the classified tile that is not packed yet, if there is one
  for (__ring_cursor __at;; __at.__advance(__ring.__num_stages_))
  {
    __stage_t& __stage = __ring.__stages_[__at.__stage_];
    __stage.__loaded_.__wait(__at.__parity_);
    const auto __tile      = __stage.__tile_;
    const bool __exhausted = __tile >= __tiles.__tiles_;
    const bool __packs_own = !__exhausted && __ring.__num_stages_ == 1;
    __thread_state __next;
    if (!__exhausted)
    {
      __next = __tiles.__first_slot(__tile) == 0 && __tiles.__last_slot(__tile) == _Traits::__tile_size
               ? ::cuda::__coop::__select::__classify_tile<true>(__group, __grid, __args, __classify, __stage, __tile)
               : ::cuda::__coop::__select::__classify_tile<false>(__group, __grid, __args, __classify, __stage, __tile);
      if (::cuda::gpu_thread.rank(__group) == 0)
      {
        ::cuda::__coop::__select::__publish(__grid, __tile, ::cuda::__coop::__select::__tile_counts<_Traits>(__stage));
      }
    }
    if (__packs_own)
    {
      __kept    = __next;
      __pending = __tile;
      __before  = __at;
    }
    if (__exhausted || __packs_own)
    { // the offsets of the tile to pack become visible without the classification of another tile
      __group.sync();
    }
    if (__pending < __tiles.__tiles_)
    {
      ::cuda::__coop::__select::__emit_tile(
        __group, __grid, __args, __ring.__stages_[__before.__stage_], __before.__parity_, __pending, __kept);
    }
    if (__exhausted)
    {
      return;
    }
    __kept    = __next;
    __pending = __packs_own ? __tiles.__tiles_ : __tile;
    __before  = __at;
  }
}

//---------------------------------------------------------------------
// The roles of one warp
//---------------------------------------------------------------------

//! @brief The lane of the calling thread in @c __group, which is one warp.
template <class _Group>
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE ::cuda::std::uint32_t __lane_of(_Group __group)
{
  static_assert(::cuda::warp.static_count(__group) == 1,
                "The load, lookahead and store roles take a group of one warp");
  return ::cuda::gpu_thread.rank_as<::cuda::std::uint32_t>(__group);
}

//---------------------------------------------------------------------
// The load warp
//---------------------------------------------------------------------

//! @brief Claims the next tile from the counter and returns it: the number of tiles if none is left. The launch
//! control claims its tiles from the counter as well, since it guarantees no order of the blocks that start and of
//! those that are cancelled.
template <class _Traits>
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE ::cuda::std::uint32_t
__claim_tile(const __grid_state<_Traits>& __grid, ::cuda::std::uint32_t __lane)
{
  ::cuda::std::uint32_t __tile = __grid.__tiles_.__tiles_;
  if (__lane == 0)
  {
    __tile = (::cuda::std::min) (::atomicAdd(__grid.__next_tile_, ::cuda::std::uint32_t{1}), __grid.__tiles_.__tiles_);
  }
  return ::cuda::device::warp_shuffle_idx(__tile, 0);
}

//! @brief Cancels for the load warp @c __group the launch of a block of the grid that has not started and returns
//! whether there was one. The block then claims a tile in its place.
template <class _Group>
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE bool __cancel_block(
  [[maybe_unused]] _Group __group,
  [[maybe_unused]] __block_header& __header,
  [[maybe_unused]] ::cuda::std::uint32_t __parity)
{
  int __canceled = 0;
#  if __cccl_ptx_isa >= 860
  NV_IF_TARGET(NV_PROVIDES_SM_100, ({
                 // the response is read from the first lane
                 const bool __issuer = ::cuda::__coop::__select::__lane_of(__group) == 0;
                 __header.__claimed_.__arrive_expect_tx(__issuer, sizeof(::uint4));
                 if (__issuer)
                 {
                   ::cuda::ptx::clusterlaunchcontrol_try_cancel(&__header.__claim_, __header.__claimed_.__handle());
                   __header.__claimed_.__wait(__parity);
                   ::cuda::ptx::fence_proxy_async(::cuda::ptx::space_shared);
                   const ::uint4 __response = __header.__claim_;
                   // The next async write must follow the sole generic-proxy reader of this response.
                   ::cuda::ptx::fence_proxy_async(::cuda::ptx::space_shared);
                   __canceled = ::cuda::ptx::clusterlaunchcontrol_query_cancel_is_canceled(__response);
                 }
               }));
#  endif // __cccl_ptx_isa >= 860
  return ::cuda::device::warp_shuffle_idx(__canceled, 0) != 0;
}

//! @brief The locality domain of @c _Domains that the block runs in.
template <int _Domains>
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE ::cuda::std::uint32_t __locality_domain()
{
  // Where the device does not tell, the index spreads the blocks over the locality domains: their tiles are not
  // local then, but every locality domain has blocks.
  [[maybe_unused]] ::cuda::std::uint32_t __domain = blockIdx.x % _Domains;
#  if __cccl_ptx_isa >= 950
  if constexpr (_Domains > 1)
  {
    NV_IF_TARGET(NV_IS_EXACTLY_SM_107, ({
                   ::cuda::std::uint32_t __id = 0;
                   asm("mov.u32 %0, %%locality_domain_id;" : "=r"(__id));
                   __domain = __id % _Domains;
                 }));
  }
#  endif // __cccl_ptx_isa >= 950
  return __domain;
}

//! @brief Claims a tile for a block and returns it: the number of tiles if none is left for the block.
//!
//! Every locality domain has a counter that hands its tiles to its blocks in the order of the input. A tile waits
//! for the tiles in front of it, and a block cannot go back to one of them. So a block claims no tile behind an
//! unclaimed tile of a locality domain that runs no block of the grid, which no other block might claim. It takes
//! that tile instead, once it has looked at it @c __patience_ times with room for a tile in @c __next, and loses half
//! of its patience. The blocks announce their locality domain when they start.
template <class _Traits>
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE ::cuda::std::uint32_t __claim_localized(
  const __stage_ring<_Traits>& __ring,
  const __grid_state<_Traits>& __grid,
  ::cuda::std::uint32_t __lane,
  __ring_cursor __next,
  __locality_state& __locality)
{
  constexpr int __domains      = _Traits::__domains;
  const auto& __tiles          = __grid.__tiles_;
  ::cuda::std::uint32_t __tile = __tiles.__tiles_;
  if (__lane == 0)
  {
    constexpr auto __all_domains            = ::cuda::bitmask(0, __domains);
    ::cuda::std::uint32_t* const __counters = __grid.__next_tile_;
    for (::cuda::std::uint32_t __waited = 0;;)
    {
      const ::cuda::std::uint32_t __alive =
        __locality.__all_alive_
          ? __all_domains
          : ::cuda::__coop::__warpspeed::__atomic_load_acquire(__counters + __domains);
      __locality.__all_alive_ = __alive == __all_domains;
      if (__locality.__all_alive_)
      { // the blocks of the other locality domains claim the tiles in front of the claim
        __tile = __tiles.__domain_tile(
          __domains, __locality.__domain_, ::atomicAdd(__counters + __locality.__domain_, ::cuda::std::uint32_t{1}));
        break;
      }

      // The counters only grow: a tile in front of the ones that are read here is claimed for certain
      ::cuda::std::uint32_t __own       = __tiles.__tiles_;
      ::cuda::std::uint32_t __own_index = 0;
      ::cuda::std::uint32_t __dead      = __tiles.__tiles_; // first unclaimed tile of a locality domain without a block
      ::cuda::std::uint32_t __dead_domain = 0;
      ::cuda::std::uint32_t __dead_index  = 0;
      _CCCL_PRAGMA_UNROLL_FULL()
      for (::cuda::std::uint32_t __d = 0; __d < __domains; ++__d)
      {
        const ::cuda::std::uint32_t __index = ::cuda::__coop::__warpspeed::__atomic_load_acquire(__counters + __d);
        const auto __first                  = __tiles.__domain_tile(__domains, __d, __index);
        if (__d == __locality.__domain_)
        {
          __own       = __first;
          __own_index = __index;
        }
        else if (((__alive >> __d) & 1u) == 0 && __first < __dead)
        {
          __dead        = __first;
          __dead_domain = __d;
          __dead_index  = __index;
        }
      }
      if (__own >= __tiles.__tiles_ && __dead >= __tiles.__tiles_)
      { // the blocks of the other locality domains claim what is left
        break;
      }
      if (__own < __dead)
      { // the tile lies in front of the tiles of the locality domains without a block
        if (::atomicCAS(__counters + __locality.__domain_, __own_index, __own_index + 1) == __own_index)
        {
          __tile = __own;
          break;
        }
      }
      else
      {
        __waited += !__next.__reused_ || __ring.__stages_[__next.__stage_].__empty_.__test(__next.__parity_ ^ 1u);
        if (__waited > __locality.__patience_
            && ::atomicCAS(__counters + __dead_domain, __dead_index, __dead_index + 1) == __dead_index)
        {
          __tile = __dead;
          __locality.__patience_ /= 2;
          break;
        }
      }
    }
  }
  return ::cuda::device::warp_shuffle_idx(__tile, 0);
}

//! @brief Hands the tiles that the block claims to the stages as they become free, until the input is exhausted, and
//! loads those that a bulk copy can load. @c __group is one warp of the block.
template <class _Group, class _Traits>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void __load_role(
  _Group __group,
  const __stage_ring<_Traits>& __ring,
  const __grid_state<_Traits>& __grid,
  [[maybe_unused]] typename _Traits::__arguments_t::__input_t __d_in)
{
  const auto __lane                               = ::cuda::__coop::__select::__lane_of(__group);
  using __item_t                                  = typename _Traits::__item_t;
  using __stage_t                                 = typename _Traits::__stage_t;
  constexpr auto __tuning                         = _Traits::__tuning;
  constexpr bool __launch_control                 = _Traits::__launch_control;
  constexpr bool __bulk_load                      = _Traits::__bulk_load;
  const auto& __tiles                             = __grid.__tiles_;
  [[maybe_unused]] ::cuda::std::uint32_t __claims = 0;
  [[maybe_unused]] int __stride                   = 0;
  [[maybe_unused]] __locality_state __locality{::cuda::__coop::__select::__locality_domain<_Traits::__domains>(),
                                               static_cast<::cuda::std::uint32_t>(__tuning.locality_patience)};
  // The thread that publishes the tile of a stage. Where the role loads the tiles, it issues their bulk copies and
  // only it knows their bytes.
  const bool __issuer          = __bulk_load ? ::cuda::__coop::elect_one(::cuda::gpu_thread, __group) : __lane == 0;
  ::cuda::std::uint32_t __tile = 0;
  if constexpr (__launch_control)
  {
    __tile = ::cuda::__coop::__select::__claim_tile(__grid, __lane);
  }
  else if constexpr (__tuning.claim == select_claim::fixed_stride)
  {
    __tile = __fixed_stride::__claim(__grid.__next_tile_, __tiles.__tiles_, __lane);
  }
  else if constexpr (_Traits::__domains > 1)
  {
    if (__lane == 0)
    { // the counters are followed by the locality domains that run a block of the grid
      ::atomicOr(__grid.__next_tile_ + _Traits::__domains, ::cuda::std::uint32_t{1} << __locality.__domain_);
    }
    __tile = ::cuda::__coop::__select::__claim_localized(__ring, __grid, __lane, __ring_cursor{}, __locality);
  }
  else
  {
    __tile = ::cuda::__coop::__select::__claim_tile(__grid, __lane);
  }
  for (__ring_cursor __at;; __at.__advance(__ring.__num_stages_))
  {
    __stage_t& __stage = __ring.__stages_[__at.__stage_];
    if constexpr (__tuning.l2_prefetch_claimed && _Traits::__vector_load && !__bulk_load && !_Traits::__in_place)
    { // The compute warps load the tile once a stage is free. Until then its lines come into L2.
      if (__tile < __tiles.__tiles_)
      {
        constexpr int __line      = 128;
        const char* const __bytes = reinterpret_cast<const char*>(__d_in + __tiles.__first_item(__tile));
        const auto __size         = (__tiles.__last_slot(__tile) - __tiles.__first_slot(__tile))
                                  * static_cast<::cuda::std::uint32_t>(sizeof(__item_t));
        _CCCL_PRAGMA_NOUNROLL()
        for (::cuda::std::uint32_t __offset = __lane * __line; __offset < __size; __offset += __warp_size * __line)
        {
          ::cuda::ptx::prefetch_L2(__bytes + __offset);
        }
      }
    }
    if (__at.__reused_)
    {
      __stage.__empty_.__wait(__at.__parity_ ^ 1u);
    }
    if (__issuer)
    { // the thread that arrives at the barrier of the stage writes its tile
      __stage.__tile_ = __tile;
    }

    [[maybe_unused]] ::cuda::std::uint32_t __pending = 0;
    if (__tile < __tiles.__tiles_)
    {
      [[maybe_unused]] const auto __first = __tiles.__first_slot(__tile);
      [[maybe_unused]] const auto __last  = __tiles.__last_slot(__tile);
      if constexpr (__bulk_load)
      {
        constexpr int __tile_bytes = _Traits::__tile_size * int{sizeof(__item_t)};
        constexpr int __copy_unit  = (::cuda::std::min) (int{sizeof(__item_t)}, 8);
        if constexpr (__tuning.l2_prefetch_bytes > 0 && !_Traits::__in_place)
        { // every tile is brought into L2 once: by the block that loads the tile this far in front of it
          constexpr int __distance = ::cuda::ceil_div(__tuning.l2_prefetch_bytes, __tile_bytes);
          if constexpr (_Traits::__domains > 1)
          { // among the tiles of the locality domain of the tile, which end with their stripes
            const auto __ahead = __tiles.__domain_tile(
              _Traits::__domains,
              __tiles.__domain_of(_Traits::__domains, __tile),
              __tiles.__domain_index(_Traits::__domains, __tile) + __distance);
            if (__issuer && __ahead < __tiles.__tiles_ - 1)
            {
              ::cuda::ptx::cp_async_bulk_prefetch(
                __d_in + __tiles.__base(__ahead), __tiles.__last_slot(__ahead) * int{sizeof(__item_t)});
            }
          }
          else
          {
            const __offset_t __ahead = __tile + __offset_t{__distance};
            if (__issuer && __ahead < __tiles.__tiles_ - 1)
            {
              ::cuda::ptx::cp_async_bulk_prefetch(
                __d_in + __tiles.__base(static_cast<::cuda::std::uint32_t>(__ahead)), __tile_bytes);
            }
          }
        }
        if (__first != __last)
        { // the tile of an empty input has no items, and such an input need not have an address
          ::cuda::device::__bulk_load_unaligned_precise<16, __copy_unit>(
            __stage.__items_ + __first,
            __d_in + (__tiles.__base(__tile) + __first),
            static_cast<::cuda::std::uint32_t>((__last - __first) * sizeof(__item_t)),
            __stage.__loaded_.__handle(),
            __lane,
            __issuer,
            __pending);
          // the items in front of the first and behind the last 16-byte boundary are in the stage
          __group.sync();
        }
      }
    }
    if constexpr (__bulk_load)
    {
      __stage.__loaded_.__arrive_expect_tx(__issuer, __pending);
    }
    else
    {
      __stage.__loaded_.__arrive(__group);
    }
    if (__tile >= __tiles.__tiles_)
    {
      return;
    }
    if constexpr (__launch_control)
    {
      __tile = ::cuda::__coop::__select::__cancel_block(__group, __ring.__header_, __claims++ & 1u)
               ? ::cuda::__coop::__select::__claim_tile(__grid, __lane)
               : __tiles.__tiles_;
    }
    else if constexpr (__tuning.claim == select_claim::fixed_stride)
    {
      if (__stride == 0)
      {
        __stride = __fixed_stride::__decide(__grid.__next_tile_, __tile, __lane);
      }
      __tile =
        __stride > 0 ? __tile + __stride : __fixed_stride::__claim(__grid.__next_tile_, __tiles.__tiles_, __lane);
    }
    else if constexpr (_Traits::__domains > 1)
    {
      __ring_cursor __next = __at;
      __next.__advance(__ring.__num_stages_);
      __tile = ::cuda::__coop::__select::__claim_localized(__ring, __grid, __lane, __next, __locality);
    }
    else
    {
      __tile = ::cuda::__coop::__select::__claim_tile(__grid, __lane);
    }
  }
}

//---------------------------------------------------------------------
// The lookahead warp
//---------------------------------------------------------------------

//! @brief Adds the packed counts of the tiles in [first, last) to the running totals in lane zero. Every lane reads
//! its tiles of a window once and then only waits for those without counts.
template <class _Traits>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void __resolve_packed(
  const __grid_state<_Traits>& __grid, int __lane, int __first, int __last, ::cuda::std::uint64_t (&__prefix)[2])
{
  using __word_t = ::cuda::std::uint32_t;
  // The sums of a window stay within a word. The running totals span many windows and batches.
  constexpr int __window = (::cuda::std::min) (_Traits::__tuning.lookahead_items_per_thread, 32);
  auto* __words          = reinterpret_cast<__word_t*>(__grid.__states_);
  for (int __base = __first; __base < __last; __base += __warp_size * __window)
  {
    __word_t __pending[__window];
    _CCCL_PRAGMA_UNROLL_FULL()
    for (int __i = 0; __i < __window; ++__i)
    {
      const int __tile = __base + __warp_size * __i + __lane;
      __pending[__i]   = __tile < __last ? ::cuda::__coop::__warpspeed::__atomic_load_acquire(__words + __tile) : 1u;
    }

    __word_t __counts[2] = {0, 0};
    _CCCL_PRAGMA_UNROLL_FULL()
    for (int __i = 0; __i < __window; ++__i)
    {
      while (__pending[__i] == 0)
      {
        __pending[__i] =
          ::cuda::__coop::__warpspeed::__atomic_load_acquire(__words + __base + __warp_size * __i + __lane);
      }
      __counts[0] += (__pending[__i] - 1u) & 0xffffu;
      __counts[1] += (__pending[__i] - 1u) >> 16;
    }
    _CCCL_PRAGMA_UNROLL_FULL()
    for (int __i = 0; __i < _Traits::__num_counts; ++__i)
    {
      __prefix[__i] += ::cuda::__coop::__warpspeed::__warp_sum(__counts[__i]);
    }
  }
}

//! @brief Adds the tile counts in [first, last) to the running totals in lane zero.
template <class _Traits>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void __resolve(
  const __grid_state<_Traits>& __grid, int __lane, int __first, int __last, ::cuda::std::uint64_t (&__prefix)[2])
{
  if constexpr (_Traits::__packed_counts)
  {
    ::cuda::__coop::__select::__resolve_packed(__grid, __lane, __first, __last, __prefix);
  }
  else
  {
    using __aggregate_t = typename _Traits::__aggregate_t;
    ::cuda::std::plus<> __add;
    auto* const __states = reinterpret_cast<typename _Traits::__state_t*>(__grid.__states_);
    if constexpr (_Traits::__num_counts == 2)
    { // the counts of a batch stay within the halves of the aggregate
      const __aggregate_t __counts =
        ::cuda::__coop::__warpspeed::__warp_incremental_lookahead<_Traits::__tuning.lookahead_items_per_thread, true>(
          __lane, __states, __first, __aggregate_t{0}, __last, __add, static_cast<int>(__grid.__tiles_.__tiles_));
      __prefix[0] += __counts & 0xffffffffu;
      __prefix[1] += __counts >> 32;
    }
    else
    {
      __prefix[0] =
        ::cuda::__coop::__warpspeed::__warp_incremental_lookahead<_Traits::__tuning.lookahead_items_per_thread, true>(
          __lane, __states, __first, __prefix[0], __last, __add, static_cast<int>(__grid.__tiles_.__tiles_));
    }
  }
}

//! @brief Writes the number of items of each counted output of the algorithm to @c __num_selected.
template <class _Traits>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void __write_num_selected(
  typename _Traits::__arguments_t::__num_selected_t __num_selected, const ::cuda::std::uint64_t (&__totals)[2])
{
  using __count_t = typename _Traits::__count_t;
  if constexpr (_Traits::__num_counts == 1)
  {
    *__num_selected = static_cast<__count_t>(__totals[0]);
  }
  else
  {
    __num_selected[0] = static_cast<__count_t>(__totals[0]);
    __num_selected[1] = static_cast<__count_t>(__totals[1]);
  }
}

//! @brief Resolves the prefix of each tile of the block from the counts that the blocks publish. The block of the
//! last tile writes the number of selected items. @c __group is one warp of the block.
template <class _Group, class _Traits>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void __lookahead_role(
  _Group __group,
  const __stage_ring<_Traits>& __ring,
  const __grid_state<_Traits>& __grid,
  typename _Traits::__arguments_t::__num_selected_t __num_selected)
{
  const auto __lane                 = ::cuda::__coop::__select::__lane_of(__group);
  const auto& __batch               = __grid.__batch_;
  ::cuda::std::uint64_t __prefix[2] = {0, 0}; // only valid in the first lane
  if (__batch.__incoming_ != nullptr && __lane == 0)
  {
    _CCCL_PRAGMA_UNROLL_FULL()
    for (int __i = 0; __i < _Traits::__num_counts; ++__i)
    {
      __prefix[__i] = __batch.__incoming_[__i];
    }
  }
  // The scan's lookahead helper takes signed tile indices.
  const int __num_tiles = static_cast<int>(__grid.__tiles_.__tiles_);
  int __resolved        = 0;
  for (__ring_cursor __at;; __at.__advance(__ring.__num_stages_))
  {
    typename _Traits::__stage_t& __stage = __ring.__stages_[__at.__stage_];
    __stage.__loaded_.__wait(__at.__parity_);
    const int __tile = static_cast<int>(__stage.__tile_);
    if (__tile >= __num_tiles)
    { // the input is exhausted
      return;
    }
    ::cuda::__coop::__select::__resolve(__grid, __lane, __resolved, __tile, __prefix);
    if constexpr (_Traits::__in_place)
    { // Each lane consumes a different subset of the relaxed aggregate publications.
      ::cuda::atomic_thread_fence(::cuda::std::memory_order_acquire, ::cuda::thread_scope_device);
      __group.sync();
    }
    __resolved = __tile;
    if (__lane == 0)
    {
      __stage.__prefix_[0] = static_cast<__offset_t>(__prefix[0]);
      __stage.__prefix_[1] = static_cast<__offset_t>(__prefix[1]);
    }
    __stage.__prefixed_.__arrive(__group);
    if (__tile == __num_tiles - 1)
    { // the block of the last tile counts the items of each output
      ::cuda::__coop::__select::__resolve(__grid, __lane, __resolved, __num_tiles, __prefix);
      if (__lane == 0)
      {
        if (__batch.__outgoing_ == nullptr)
        {
          ::cuda::__coop::__select::__write_num_selected<_Traits>(__num_selected, __prefix);
        }
        else
        {
          _CCCL_PRAGMA_UNROLL_FULL()
          for (int __i = 0; __i < _Traits::__num_counts; ++__i)
          {
            __batch.__outgoing_[__i] = __prefix[__i];
          }
        }
      }
      return;
    }
  }
}

//---------------------------------------------------------------------
// The store warp
//---------------------------------------------------------------------

//! @brief Stores a packed segment of the stage with a bulk copy that the thread with @c __issuer set issues, if its
//! output takes one.
template <int _Segment, class _Traits>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void __bulk_store_segment(
  [[maybe_unused]] const typename _Traits::__arguments_t& __args,
  [[maybe_unused]] ::cuda::std::uint32_t __lane,
  [[maybe_unused]] bool __issuer,
  [[maybe_unused]] typename _Traits::__stage_t& __stage,
  [[maybe_unused]] const typename _Traits::__layout_t& __where)
{
#  if __cccl_ptx_isa >= 860
  if constexpr (_Traits::template __bulk_store<_Segment>)
  {
    const auto __part = __where.__parts_[_Segment];
    if (__part.__count_ != 0)
    {
      ::cuda::device::__bulk_store_unaligned(
        __args.template __output_of<_Segment>() + __part.__dest_,
        __stage.__items_ + __part.__slot_,
        static_cast<::cuda::std::uint32_t>(__part.__count_ * sizeof(typename _Traits::__item_t)),
        __lane,
        __issuer);
    }
  }
#  endif // __cccl_ptx_isa >= 860
}

//! @brief Stores the output segments of the packed tiles with bulk copies and frees their stages. @c __group is one
//! warp of the block.
template <class _Group, class _Traits>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void __store_role(
  _Group __group,
  const __stage_ring<_Traits>& __ring,
  const __grid_state<_Traits>& __grid,
  [[maybe_unused]] const typename _Traits::__arguments_t& __args)
{
  const auto __lane = ::cuda::__coop::__select::__lane_of(__group);
  // The thread that issues the bulk copies of the role
  [[maybe_unused]] const bool __issuer =
    _Traits::__any_bulk_store && ::cuda::__coop::elect_one(::cuda::gpu_thread, __group);
  const auto& __tiles = __grid.__tiles_;
  for (__ring_cursor __at;; __at.__advance(__ring.__num_stages_))
  {
    typename _Traits::__stage_t& __stage = __ring.__stages_[__at.__stage_];
    __stage.__loaded_.__wait(__at.__parity_);
    const auto __tile = __stage.__tile_;
    if (__tile >= __tiles.__tiles_)
    {
      return;
    }
    __stage.__packed_.__wait(__at.__parity_);
    if constexpr (_Traits::__any_bulk_store)
    {
      const auto __where = ::cuda::__coop::__select::__layout_of<_Traits>(
        __args,
        __tiles.__first_item(__tile),
        __tiles.__last_slot(__tile) - __tiles.__first_slot(__tile),
        ::cuda::__coop::__select::__tile_counts<_Traits>(__stage),
        __stage.__prefix_);
      if (!::cuda::__coop::__select::__unchanged(__grid, __tile, __where))
      { // the compute warps wrote the segments
        ::cuda::ptx::fence_proxy_async(::cuda::ptx::space_shared);
        ::cuda::__coop::__select::__bulk_store_segment<0, _Traits>(__args, __lane, __issuer, __stage, __where);
        if constexpr (_Traits::__num_segments > 1)
        {
          ::cuda::__coop::__select::__bulk_store_segment<1, _Traits>(__args, __lane, __issuer, __stage, __where);
        }
        if constexpr (_Traits::__num_segments > 2)
        {
          ::cuda::__coop::__select::__bulk_store_segment<2, _Traits>(__args, __lane, __issuer, __stage, __where);
        }
        ::cuda::ptx::cp_async_bulk_commit_group();
        ::cuda::ptx::cp_async_bulk_wait_group_read(::cuda::ptx::n32_t<0>{});
      }
      // the stores of every lane have read the stage
      __group.sync();
    }
    __stage.__empty_.__arrive(__group);
  }
}

//---------------------------------------------------------------------
// The block
//---------------------------------------------------------------------

//! @brief Runs the role of a group of warps. Not a generic lambda, which NVRTC 13.0 takes for a host function.
template <class _Traits, class _Classify>
struct __role_fn
{
  const __stage_ring<_Traits>& __ring_;
  const __grid_state<_Traits>& __grid_;
  typename _Traits::__arguments_t& __args_;
  const _Classify& __classify_;

  template <class _Group>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void operator()(_Group __group) const
  {
    if constexpr (__group.static_rank(::cuda::__coop::parent_group) == 0)
    {
      ::cuda::__coop::__select::__compute_role(__group, __ring_, __grid_, __args_, __classify_);
    }
    else if constexpr (__group.static_rank(::cuda::__coop::parent_group) == 1)
    {
      ::cuda::__coop::__select::__load_role(__group, __ring_, __grid_, __args_.__input_);
    }
    else if constexpr (__group.static_rank(::cuda::__coop::parent_group) == 2)
    {
      ::cuda::__coop::__select::__lookahead_role(__group, __ring_, __grid_, __args_.__num_selected_);
    }
    else
    {
      ::cuda::__coop::__select::__store_role(__group, __ring_, __grid_, __args_);
    }
  }
};

//! @brief Splits the warps of a block into groups of @c _Sizes warps like @c group_as, with a rank of the warp that
//! the compiler knows to be the same in all of its threads.
template <int... _Sizes>
struct __role_mapping
{
  template <class _Block, class _PrevMappingResult>
  _CCCL_DEVICE_NODISCARD _CCCL_DEVICE_API _CCCL_FORCEINLINE auto
  map(const ::cuda::warp_level& __unit, const _Block& __blk, const _PrevMappingResult& __prev) const
  {
    using __sizes_t = ::cuda::std::index_sequence<_Sizes...>;
    const _PrevMappingResult __uniform{
      __prev.group_count(),
      __prev.group_rank(),
      __prev.unit_count(),
      ::cuda::device::__make_warp_uniform(__prev.unit_rank()),
      __prev.lane_mask()};
    return ::cuda::__coop::group_as<__sizes_t>{__sizes_t{}}.map(__unit, __blk, __uniform);
  }
};

//! @brief Splits the warps of the block into the roles: @c _Sizes are their numbers of warps. Their groups
//! synchronize with @c __synchronizer.
template <class _Block, class _Traits, class _Classify, class _Synchronizer, int... _Sizes>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void __run_roles(
  const _Block& __blk,
  const __stage_ring<_Traits>& __ring,
  const __grid_state<_Traits>& __grid,
  typename _Traits::__arguments_t& __args,
  const _Classify& __classify,
  _Synchronizer __synchronizer,
  ::cuda::std::integer_sequence<int, _Sizes...>)
{
  const ::cuda::__coop::generic_group __role{::cuda::warp, __blk, __role_mapping<_Sizes...>{}, __synchronizer};
  __role.dispatch(::cuda::__coop::by_group_rank, __role_fn<_Traits, _Classify>{__ring, __grid, __args, __classify});
}

//! @brief Selects or partitions tiles of the input of @c __args in the calling block of the grid @c __group until all
//! of them are claimed, with the tuning of @c _TuningGetter. Every block of the grid calls it, with room for the
//! header and the stages of @c __launch in its shared memory. The groups of its roles synchronize with
//! @c __synchronizer. @c __classify marks where the items of a compute thread go.
template <class _TuningGetter, class _Group, class _ArgumentsT, class _Synchronizer, class _Classify>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void __run_pipeline(
  const _Group& __group,
  _ArgumentsT& __args,
  const __launch_state& __launch,
  _Synchronizer __synchronizer,
  const _Classify& __classify)
{
  using __traits_t = __pipeline_traits<_TuningGetter, _ArgumentsT>;
  using __stage_t  = typename __traits_t::__stage_t;
  static_assert(::cuda::std::is_same_v<typename _Group::unit_level, ::cuda::grid_level>,
                "Only the blocks of a grid can run the cooperative select and partition");
  auto& __header               = *static_cast<__block_header*>(__launch.__shared_memory_);
  ::cuda::std::uint32_t __lead = 0; // number of slots of the first tile in front of the input
  if constexpr (__traits_t::__vector_load)
  { // the tiles start at 16-byte boundaries
    __lead = ::cuda::__coop::__select::__vector_phase(__args.__input_);
  }
  const __stage_ring<__traits_t> __ring{
    __header, reinterpret_cast<__stage_t*>(&__header + 1), static_cast<::cuda::std::uint32_t>(__launch.__num_stages_)};
  const __grid_state<__traits_t> __grid{
    __launch.__storage_.__states_,
    __launch.__storage_.__next_tile_,
    __launch.__batch_,
    typename __traits_t::__tiling_t{__launch.__batch_.__size_, __lead, __launch.__batch_.__first_}};

  const ::cuda::__coop::this_block __blk{__group.hierarchy()};
  static_assert(static_cast<int>(::cuda::gpu_thread.static_count(__blk)) == __traits_t::__block_threads,
                "The blocks of the grid do not have the threads of the tuning");
  for (auto __i = threadIdx.x; __i < __ring.__num_stages_; __i += __traits_t::__block_threads)
  {
    __stage_t& __stage = __ring.__stages_[__i];
    __stage.__loaded_.__init();
    __stage.__prefixed_.__init();
    __stage.__packed_.__init();
    __stage.__empty_.__init();
  }
  if (threadIdx.x == 0)
  {
    __header.__claimed_.__init();
  }
  __blk.sync(::cuda::__coop::aligned);
  // The block synchronizer owns barrier zero
  if constexpr (__traits_t::__bulk)
  {
    ::cuda::__coop::__select::__run_roles(
      __blk,
      __ring,
      __grid,
      __args,
      __classify,
      __synchronizer,
      ::cuda::std::integer_sequence<int, __traits_t::__compute_warps, 1, 1, 1>{});
  }
  else
  {
    ::cuda::__coop::__select::__run_roles(
      __blk,
      __ring,
      __grid,
      __args,
      __classify,
      __synchronizer,
      ::cuda::std::integer_sequence<int, __traits_t::__compute_warps, 1, 1>{});
  }
}
} // namespace __select

_CCCL_END_NAMESPACE_CUDA_COOP

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS) && __cccl_ptx_isa >= 800

#endif // _CUDA___COOP___SELECT_PIPELINE_H
