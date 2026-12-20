// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

//! @file
//! cub::detail::select::lookahead::agent_three_way_partition_lookahead implements a stateful abstraction of CUDA thread
//! blocks for participating in device-wide three-way partitioning with a decoupled lookahead.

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
#  include <cuda/std/__type_traits/conditional.h>
#  include <cuda/std/cstdint>
#endif // _CUB_HAS_SELECT_LOOKAHEAD()

CUB_NAMESPACE_BEGIN

#if _CUB_HAS_SELECT_LOOKAHEAD()
namespace detail::select::lookahead
{
//! @brief What the three-way partition kernel works on. Contiguous sequences are passed as pointers.
template <class InputIt,
          class FirstOutputIt,
          class SecondOutputIt,
          class UnselectedOutputIt,
          class NumSelectedIt,
          class SelectFirstPartOp,
          class SelectSecondPartOp,
          class OffsetT>
struct three_way_partition_arguments
{
  // The items of each part of a tile are an output segment. The items of the first and of the second part are counted.
  static constexpr int num_segments = 3;
  static constexpr int num_counts   = 2;

  using input_t                 = InputIt;
  using first_part_t            = FirstOutputIt;
  using second_part_t           = SecondOutputIt;
  using unselected_t            = UnselectedOutputIt;
  using num_selected_t          = NumSelectedIt;
  using select_first_part_op_t  = SelectFirstPartOp;
  using select_second_part_op_t = SelectSecondPartOp;
  using count_t                 = OffsetT;
  template <int Segment>
  using output_t =
    ::cuda::std::conditional_t<Segment == 0,
                               FirstOutputIt,
                               ::cuda::std::conditional_t<Segment == 1, SecondOutputIt, UnselectedOutputIt>>;

  InputIt input;
  FirstOutputIt first_part;
  SecondOutputIt second_part;
  UnselectedOutputIt unselected;
  NumSelectedIt num_selected;
  SelectFirstPartOp select_first_part_op;
  SelectSecondPartOp select_second_part_op;
  OffsetT num_items;
  tile_state_t* states; // per count: one state per tile
  // For claims from the counter: per locality domain, the number of its tiles that are claimed. With several locality
  // domains, a mask of those that run a block of the grid follows.
  ::cuda::std::uint32_t* next_tile;

  template <int Segment>
  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE output_t<Segment> output() const
  {
    if constexpr (Segment == 0)
    {
      return first_part;
    }
    else if constexpr (Segment == 1)
    {
      return second_part;
    }
    else
    {
      return unselected;
    }
  }
};

//! @brief Partitions the items of the tiles that its block claims into the items that the first selection operator
//! selects, those of the others that the second one selects, and the rest.
template <class PolicyGetter, class ArgumentsT>
struct agent_three_way_partition_lookahead
    : agent_base<agent_three_way_partition_lookahead<PolicyGetter, ArgumentsT>, PolicyGetter, ArgumentsT>
{
  using base_t = agent_base<agent_three_way_partition_lookahead, PolicyGetter, ArgumentsT>;
  using base_t::args;
  using base_t::items_per_thread;
  using base_t::vector_items;
  using typename base_t::count_t;
  using typename base_t::item_t;
  using typename base_t::layout_t;
  using typename base_t::stage_t;
  using typename base_t::TempStorage;

  _CCCL_DEVICE_API _CCCL_FORCEINLINE
  agent_three_way_partition_lookahead(TempStorage& temp_storage, int num_stages, ArgumentsT& arguments)
      : base_t(temp_storage, num_stages, arguments)
  {}

  template <bool Full, class Mapping>
  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE marks
  mark_items(const Mapping&, stage_t&, int, int, unsigned valid, const item_t (&items)[items_per_thread])
  {
    marks found{};
    _CCCL_PRAGMA_UNROLL_FULL()
    for (int i = 0; i < items_per_thread; ++i)
    {
      if ((valid >> i) & 1u)
      {
        const bool is_first = static_cast<bool>(args.select_first_part_op(items[i]));
        found.first |= static_cast<unsigned>(is_first) << i;
        found.second |= static_cast<unsigned>(!is_first && static_cast<bool>(args.select_second_part_op(items[i])))
                     << i;
      }
    }
    return found;
  }

  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE layout_t
  layout_of(offset_t first_item, int valid, unsigned counts, const offset_t (&prefix)[2]) const
  {
    const int num_first  = static_cast<int>(counts & 0xffffu);
    const int num_second = static_cast<int>(counts >> 16);
    const offset_t third = first_item - prefix[0] - prefix[1];
    layout_t result;
    result.parts[0] = {prefix[0], this->template phase<0>(prefix[0]), num_first};
    int slot        = result.parts[0].slot + num_first;
    slot += (this->template phase<1>(prefix[1]) - slot) & (vector_items - 1);
    result.parts[1] = {prefix[1], slot, num_second};
    slot += num_second;
    slot += (this->template phase<2>(third) - slot) & (vector_items - 1);
    result.parts[2] = {third, slot, valid - num_first - num_second};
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
    int first  = where.parts[0].slot + static_cast<int>(thread_first & 0xffffu);
    int second = where.parts[1].slot + static_cast<int>(thread_first >> 16);
    int third  = where.parts[2].slot + before - static_cast<int>(thread_first & 0xffffu)
               - static_cast<int>(thread_first >> 16);
    _CCCL_PRAGMA_UNROLL_FULL()
    for (int i = 0; i < items_per_thread; ++i)
    {
      if ((valid >> i) & 1u)
      {
        const bool is_first                                  = (found.first >> i) & 1u;
        const bool is_second                                 = (found.second >> i) & 1u;
        slots[is_first ? first : is_second ? second : third] = items[i];
        first += is_first;
        second += is_second;
        third += !is_first && !is_second;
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
    offset_t first  = where.parts[0].dest + static_cast<int>(thread_first & 0xffffu);
    offset_t second = where.parts[1].dest + static_cast<int>(thread_first >> 16);
    offset_t third =
      where.parts[2].dest + before - static_cast<int>(thread_first & 0xffffu) - static_cast<int>(thread_first >> 16);
    _CCCL_PRAGMA_UNROLL_FULL()
    for (int i = 0; i < items_per_thread; ++i)
    {
      if ((valid >> i) & 1u)
      {
        if ((found.first >> i) & 1u)
        {
          args.first_part[first++] = items[i];
        }
        else if ((found.second >> i) & 1u)
        {
          args.second_part[second++] = items[i];
        }
        else
        {
          args.unselected[third++] = items[i];
        }
      }
    }
  }

  _CCCL_DEVICE_API _CCCL_FORCEINLINE void write_num_selected(const ::cuda::std::uint64_t (&totals)[2])
  {
    args.num_selected[0] = static_cast<count_t>(totals[0]);
    args.num_selected[1] = static_cast<count_t>(totals[1]);
  }
};
} // namespace detail::select::lookahead
#endif // _CUB_HAS_SELECT_LOOKAHEAD()

CUB_NAMESPACE_END
