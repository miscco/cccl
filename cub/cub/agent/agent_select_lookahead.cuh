// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

//! @file
//! cub::detail::select::lookahead::agent_select_lookahead implements a stateful abstraction of CUDA thread blocks for
//! participating in device-wide selection with a decoupled lookahead.

#pragma once

#include <cuda/__cccl_config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cub/detail/select_lookahead/agent_base.cuh>
#include <cub/util_namespace.cuh>

#if _CUB_HAS_SELECT_LOOKAHEAD()
#  include <cub/detail/it_traits.cuh>
#  include <cub/detail/null_type.cuh>

#  include <cuda/std/__type_traits/is_same.h>
#  include <cuda/std/cstdint>
#endif // _CUB_HAS_SELECT_LOOKAHEAD()

CUB_NAMESPACE_BEGIN

#if _CUB_HAS_SELECT_LOOKAHEAD()
namespace detail::select::lookahead
{
//! @brief What the select kernel works on. Contiguous sequences are passed as pointers, and `NullType` stands for the
//! flags and the operators that a call does not use.
template <class InputIt, class FlagsIt, class OutputIt, class NumSelectedIt, class SelectOp, class EqualityOp, class OffsetT>
struct select_arguments
{
  // The selected items of a tile are its only output segment
  static constexpr int num_segments = 1;
  static constexpr int num_counts   = 1;

  using input_t        = InputIt;
  using flags_t        = FlagsIt;
  using selected_t     = OutputIt;
  using num_selected_t = NumSelectedIt;
  using select_op_t    = SelectOp;
  using equality_op_t  = EqualityOp;
  using count_t        = OffsetT;
  template <int>
  using output_t = OutputIt;

  InputIt input;
  FlagsIt flags;
  OutputIt selected;
  NumSelectedIt num_selected;
  SelectOp select_op;
  EqualityOp equality_op;
  OffsetT num_items;
  tile_state_t* states; // one state per tile
  // For claims from the counter: per locality domain, the number of its tiles that are claimed. With several locality
  // domains, a mask of those that run a block of the grid follows.
  ::cuda::std::uint32_t* next_tile;

  template <int Segment>
  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE OutputIt output() const
  {
    return selected;
  }
};

//! @brief Copies the selected items of the tiles that its block claims to the output: the items that their flags or
//! the selection operator select, or without both the items that differ from the item in front of them.
template <class PolicyGetter, class ArgumentsT>
struct agent_select_lookahead : agent_base<agent_select_lookahead<PolicyGetter, ArgumentsT>, PolicyGetter, ArgumentsT>
{
  using base_t = agent_base<agent_select_lookahead, PolicyGetter, ArgumentsT>;
  using base_t::args;
  using base_t::bulk_load;
  using base_t::items_per_thread;
  using base_t::tiles;
  using typename base_t::count_t;
  using typename base_t::item_t;
  using typename base_t::layout_t;
  using typename base_t::stage_t;
  using typename base_t::TempStorage;

  static constexpr bool flagged = !::cuda::std::is_same_v<it_value_t<typename ArgumentsT::flags_t>, NullType>;
  static constexpr bool unique  = !flagged && ::cuda::std::is_same_v<typename ArgumentsT::select_op_t, NullType>;

  _CCCL_DEVICE_API _CCCL_FORCEINLINE
  agent_select_lookahead(TempStorage& temp_storage, int num_stages, ArgumentsT& arguments)
      : base_t(temp_storage, num_stages, arguments)
  {}

  template <bool Full, class Mapping>
  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE marks mark_items(
    [[maybe_unused]] const Mapping& mapping,
    [[maybe_unused]] stage_t& stage,
    [[maybe_unused]] int thread,
    [[maybe_unused]] int tile,
    unsigned valid,
    const item_t (&items)[items_per_thread])
  {
    marks found{};
    if constexpr (flagged)
    {
      found.first = __lookahead_detail::mark_flagged<Full, items_per_thread>(
        mapping, args.flags, tiles.base(tile), thread, valid, args.select_op);
    }
    else if constexpr (unique)
    {
      const int slot       = thread * items_per_thread;
      const offset_t index = tiles.base(tile) + slot;
      if (valid & 1u)
      { // the first item of the input has no item in front of it, and the first item of the thread has it elsewhere
        bool differs = index == 0;
        if (!differs)
        {
          if constexpr (bulk_load)
          {
            const item_t previous = slot == 0 ? item_t(args.input[index - 1]) : stage.items[slot - 1];
            differs               = !static_cast<bool>(args.equality_op(previous, items[0]));
          }
          else
          {
            const item_t previous = args.input[index - 1];
            differs               = !static_cast<bool>(args.equality_op(previous, items[0]));
          }
        }
        found.first |= static_cast<unsigned>(differs);
      }
      _CCCL_PRAGMA_UNROLL_FULL()
      for (int i = 1; i < items_per_thread; ++i)
      {
        if ((valid >> i) & 1u)
        {
          const bool differs = index + i == 0 || !static_cast<bool>(args.equality_op(items[i - 1], items[i]));
          found.first |= static_cast<unsigned>(differs) << i;
        }
      }
    }
    else
    {
      found.first = __lookahead_detail::mark_if(items, valid, args.select_op);
    }
    return found;
  }

  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE layout_t
  layout_of(offset_t, int, unsigned counts, const offset_t (&prefix)[2]) const
  {
    layout_t result;
    result.parts[0] = {prefix[0], this->template phase<0>(prefix[0]), static_cast<int>(counts & 0xffffu)};
    return result;
  }

  //! @brief An empty selection needs no payload. When every item is selected, the tile is already packed if its first
  //! slot has the alignment of the destination.
  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE bool packs(const layout_t& where, int first, int last) const
  {
    const auto& selected = where.parts[0];
    const bool in_place  = selected.count == last - first && selected.slot == first;
    return selected.count != 0 && !in_place;
  }

  _CCCL_DEVICE_API _CCCL_FORCEINLINE void place(
    item_t* slots,
    const layout_t& where,
    const item_t (&items)[items_per_thread],
    marks found,
    unsigned,
    unsigned thread_first,
    int) const
  {
    int first = where.parts[0].slot + static_cast<int>(thread_first & 0xffffu);
    _CCCL_PRAGMA_UNROLL_FULL()
    for (int i = 0; i < items_per_thread; ++i)
    {
      if ((found.first >> i) & 1u)
      {
        slots[first++] = items[i];
      }
    }
  }

  _CCCL_DEVICE_API _CCCL_FORCEINLINE void scatter(
    const layout_t& where, const item_t (&items)[items_per_thread], marks found, unsigned, unsigned thread_first, int)
  {
    offset_t first = where.parts[0].dest + static_cast<int>(thread_first & 0xffffu);
    _CCCL_PRAGMA_UNROLL_FULL()
    for (int i = 0; i < items_per_thread; ++i)
    {
      if ((found.first >> i) & 1u)
      {
        args.selected[first++] = items[i];
      }
    }
  }

  _CCCL_DEVICE_API _CCCL_FORCEINLINE void write_num_selected(const ::cuda::std::uint64_t (&totals)[2])
  {
    *args.num_selected = static_cast<count_t>(totals[0]);
  }
};
} // namespace detail::select::lookahead
#endif // _CUB_HAS_SELECT_LOOKAHEAD()

CUB_NAMESPACE_END
