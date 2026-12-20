// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

//! @file
//! cub::detail::select::lookahead::agent_partition_lookahead implements a stateful abstraction of CUDA thread blocks
//! for participating in device-wide partitioning with a decoupled lookahead.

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

#  include <cuda/std/__type_traits/conditional.h>
#  include <cuda/std/__type_traits/is_same.h>
#  include <cuda/std/cstdint>
#endif // _CUB_HAS_SELECT_LOOKAHEAD()

CUB_NAMESPACE_BEGIN

#if _CUB_HAS_SELECT_LOOKAHEAD()
namespace detail::select::lookahead
{
//! @brief What the partition kernel works on. Contiguous sequences are passed as pointers, and `NullType` stands for
//! the flags, the operator and the output of the rejected items that a call does not use.
template <class InputIt,
          class FlagsIt,
          class SelectedOutputIt,
          class RejectedOutputIt,
          class NumSelectedIt,
          class SelectOp,
          class OffsetT>
struct partition_arguments
{
  // Without an output of their own, the rejected items go to the end of the output of the selected items, in reverse
  // order
  static constexpr bool distinct = !::cuda::std::is_same_v<RejectedOutputIt, NullType>;
  // The selected and the rejected items of a tile are its output segments. Only the selected items are counted.
  static constexpr int num_segments = 2;
  static constexpr int num_counts   = 1;

  using input_t        = InputIt;
  using flags_t        = FlagsIt;
  using selected_t     = SelectedOutputIt;
  using rejected_t     = RejectedOutputIt;
  using num_selected_t = NumSelectedIt;
  using select_op_t    = SelectOp;
  using count_t        = OffsetT;
  template <int Segment>
  using output_t = ::cuda::std::conditional_t<Segment == 0 || !distinct, SelectedOutputIt, RejectedOutputIt>;

  InputIt input;
  FlagsIt flags;
  SelectedOutputIt selected;
  RejectedOutputIt rejected;
  NumSelectedIt num_selected;
  SelectOp select_op;
  OffsetT num_items;
  tile_state_t* states; // one state per tile
  // For claims from the counter: per locality domain, the number of its tiles that are claimed. With several locality
  // domains, a mask of those that run a block of the grid follows.
  ::cuda::std::uint32_t* next_tile;

  template <int Segment>
  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE output_t<Segment> output() const
  {
    if constexpr (Segment == 0 || !distinct)
    {
      return selected;
    }
    else
    {
      return rejected;
    }
  }
};

//! @brief Partitions the items of the tiles that its block claims into the items that their flags or the selection
//! operator select and the others.
template <class PolicyGetter, class ArgumentsT>
struct agent_partition_lookahead
    : agent_base<agent_partition_lookahead<PolicyGetter, ArgumentsT>, PolicyGetter, ArgumentsT>
{
  using base_t = agent_base<agent_partition_lookahead, PolicyGetter, ArgumentsT>;
  using base_t::args;
  using base_t::items_per_thread;
  using base_t::padding_items;
  using base_t::tile_size;
  using base_t::tiles;
  using base_t::vector_items;
  using typename base_t::count_t;
  using typename base_t::item_t;
  using typename base_t::layout_t;
  using typename base_t::stage_t;
  using typename base_t::TempStorage;

  static constexpr bool distinct = ArgumentsT::distinct;
  static constexpr bool flagged  = !::cuda::std::is_same_v<it_value_t<typename ArgumentsT::flags_t>, NullType>;

  _CCCL_DEVICE_API _CCCL_FORCEINLINE
  agent_partition_lookahead(TempStorage& temp_storage, int num_stages, ArgumentsT& arguments)
      : base_t(temp_storage, num_stages, arguments)
  {}

  template <bool Full, class Mapping>
  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE marks mark_items(
    [[maybe_unused]] const Mapping& mapping,
    stage_t&,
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
    else
    {
      found.first = __lookahead_detail::mark_if(items, valid, args.select_op);
    }
    return found;
  }

  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE layout_t
  layout_of(offset_t first_item, int valid, unsigned counts, const offset_t (&prefix)[2]) const
  {
    const int num_selected = static_cast<int>(counts & 0xffffu);
    layout_t result;
    result.parts[0] = {prefix[0], this->template phase<0>(prefix[0]), num_selected};
    if constexpr (distinct)
    {
      const offset_t rejected = first_item - prefix[0];
      int slot                = result.parts[0].slot + num_selected;
      slot += (this->template phase<1>(rejected) - slot) & (vector_items - 1);
      result.parts[1] = {rejected, slot, valid - num_selected};
    }
    else
    { // the segment of the rejected items ends at the end of the slots
      const int num_rejected  = valid - num_selected;
      const offset_t rejected = tiles.size - (first_item - prefix[0]) - num_rejected;
      constexpr int top       = tile_size + padding_items;
      const int end           = top - ((top - this->template phase<1>(rejected + num_rejected)) % vector_items);
      result.parts[1]         = {rejected, end - num_rejected, num_rejected};
    }
    return result;
  }

  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE bool packs(const layout_t&, int, int) const noexcept
  {
    return true;
  }

  _CCCL_DEVICE_API _CCCL_FORCEINLINE void place(
    item_t* slots,
    const layout_t& where,
    const item_t (&items)[items_per_thread],
    marks found,
    unsigned valid,
    unsigned thread_first,
    int before) const
  {
    int first = where.parts[0].slot + static_cast<int>(thread_first & 0xffffu);
    // Without an output of their own, the segment holds the rejected items in reverse order
    constexpr int step        = distinct ? 1 : -1;
    const int rejected_before = before - static_cast<int>(thread_first & 0xffffu);
    int rejected              = distinct ? where.parts[1].slot + rejected_before
                                         : where.parts[1].slot + where.parts[1].count - 1 - rejected_before;
    _CCCL_PRAGMA_UNROLL_FULL()
    for (int i = 0; i < items_per_thread; ++i)
    {
      if ((valid >> i) & 1u)
      {
        const bool is_first                = (found.first >> i) & 1u;
        slots[is_first ? first : rejected] = items[i];
        first += is_first;
        rejected += is_first ? 0 : step;
      }
    }
  }

  _CCCL_DEVICE_API _CCCL_FORCEINLINE void scatter(
    const layout_t& where,
    const item_t (&items)[items_per_thread],
    marks found,
    unsigned valid,
    unsigned thread_first,
    int before)
  {
    offset_t first = where.parts[0].dest + static_cast<int>(thread_first & 0xffffu);
    if constexpr (distinct)
    {
      offset_t rejected = where.parts[1].dest + before - static_cast<int>(thread_first & 0xffffu);
      _CCCL_PRAGMA_UNROLL_FULL()
      for (int i = 0; i < items_per_thread; ++i)
      {
        if ((valid >> i) & 1u)
        {
          if ((found.first >> i) & 1u)
          {
            args.selected[first++] = items[i];
          }
          else
          {
            args.rejected[rejected++] = items[i];
          }
        }
      }
    }
    else
    {
      const int rejected_before = before - static_cast<int>(thread_first & 0xffffu);
      offset_t rejected         = where.parts[1].dest + where.parts[1].count - 1 - rejected_before;
      _CCCL_PRAGMA_UNROLL_FULL()
      for (int i = 0; i < items_per_thread; ++i)
      {
        if ((valid >> i) & 1u)
        {
          const bool is_first                        = (found.first >> i) & 1u;
          args.selected[is_first ? first : rejected] = items[i];
          first += is_first;
          rejected -= !is_first;
        }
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
