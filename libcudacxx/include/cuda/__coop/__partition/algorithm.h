//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___COOP___PARTITION_ALGORITHM_H
#define _CUDA___COOP___PARTITION_ALGORITHM_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#if _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS) && __cccl_ptx_isa >= 800

#  include <cuda/__coop/__select/classification.h>
#  include <cuda/__coop/__select/environment.h>
#  include <cuda/__coop/__select/layout.h>
#  include <cuda/__coop/__select/pipeline.h>
#  include <cuda/__coop/__select/ranks.h>
#  include <cuda/__coop/__select/tile.h>
#  include <cuda/__coop/__select/unused.h>
#  include <cuda/std/__type_traits/conditional.h>
#  include <cuda/std/__type_traits/integral_constant.h>
#  include <cuda/std/__type_traits/is_same.h>
#  include <cuda/std/cstdint>

#  include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_COOP

namespace __select
{
//! @brief What a partition works on. Contiguous sequences are passed as pointers, and @c __unused_t stands for
//! the flags, the operator and the output of the rejected items that a call does not use.
template <class _InputIt,
          class _FlagsIt,
          class _SelectedOutputIt,
          class _RejectedOutputIt,
          class _NumSelectedIt,
          class _SelectOp,
          class _OffsetT>
struct __partition_arguments
{
  // Without an output of their own, the rejected items go to the end of the output of the selected items, in reverse
  // order
  static constexpr bool __distinct = !::cuda::std::is_same_v<_RejectedOutputIt, __unused_t>;
  // The selected and the rejected items of a tile are its output segments. Only the selected items are counted.
  static constexpr bool __reverse_rejected = !__distinct;
  static constexpr bool __in_place         = false;
  static constexpr int __num_segments      = 2;
  static constexpr int __num_counts        = 1;

  using __input_t        = _InputIt;
  using __flags_t        = _FlagsIt;
  using __selected_t     = _SelectedOutputIt;
  using __rejected_t     = _RejectedOutputIt;
  using __num_selected_t = _NumSelectedIt;
  using __select_op_t    = _SelectOp;
  using __count_t        = _OffsetT;
  template <int _Segment>
  using __output_t = ::cuda::std::conditional_t<_Segment == 0 || !__distinct, _SelectedOutputIt, _RejectedOutputIt>;

  _InputIt __input_;
  _FlagsIt __flags_;
  _SelectedOutputIt __selected_;
  _RejectedOutputIt __rejected_;
  _NumSelectedIt __num_selected_;
  _SelectOp __select_op_;
  _OffsetT __num_items_;

  template <int _Segment>
  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE __output_t<_Segment> __output_of() const
  {
    if constexpr (_Segment == 0 || !__distinct)
    {
      return __selected_;
    }
    else
    {
      return __rejected_;
    }
  }
};

//! @brief Marks the items of the calling thread that their flags or the selection operator of a partition select and
//! ranks both parts within the tile.
struct __classify_partition_fn
{
  template <bool _Full, class _Group, class _Traits, class _Mapping>
  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE typename _Traits::__result_t operator()(
    ::cuda::std::bool_constant<_Full>,
    const _Group& __group,
    const __grid_state<_Traits>& __grid,
    typename _Traits::__arguments_t& __args,
    const _Mapping& __mapping,
    typename _Traits::__stage_t& __stage,
    ::cuda::std::uint32_t __tile,
    __bounds_t __bounds,
    typename _Traits::__item_t (&__items)[_Traits::__items_per_thread]) const
  {
    using __arguments_t = typename _Traits::__arguments_t;
    using __flag_t      = __value_t<typename __arguments_t::__flags_t>;
    const auto __count  = __bounds.last - __bounds.first;
    ::cuda::__coop::__select::__load_items<_Full>(__grid, __mapping, __args.__input_, __stage, __tile, __count, __items);
    ::cuda::__coop::__select::__stage_items<_Full, _Traits>(__mapping, __stage, __count, __items);
    if constexpr (!::cuda::std::is_same_v<__flag_t, __unused_t>)
    {
      constexpr int __items_per_thread = _Traits::__items_per_thread;
      constexpr int __row_items        = _Traits::__row_items;
      const auto __found =
        ::cuda::__coop::__select::__mark_flags<_Full>(__group, __grid, __args, __mapping, __tile, __bounds);
      return ::cuda::__coop::__select::__rank<_Traits::__num_segments, __items_per_thread, __row_items>(
        __group, __stage.__ranks_, __found);
    }
    else
    {
      return ::cuda::__coop::__select::__classify<__algorithm::__partition>(
        __group, __stage.__ranks_, __bounds, __items, __args.__select_op_, typename _Traits::__ownership_t{});
    }
  }
};

//! @brief Copies the items of @c __d_in that @c __d_flags or @c __select_op select to @c __d_selected_out and writes
//! their number to @c __d_num_selected_out. The other items go to @c __d_rejected_out, or without one, for which
//! @c __unused_t stands, in reverse order to the end of @c __d_selected_out. @c __unused_t also stands for the flags or
//! the operator that a call does not use.
template <class _Group,
          class _InputIt,
          class _FlagsIt,
          class _SelectedOutputIt,
          class _RejectedOutputIt,
          class _NumSelectedIt,
          class _OffsetT,
          class _SelectOp,
          class _Env>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void __run_partition(
  const _Group& __group,
  _InputIt __d_in,
  _FlagsIt __d_flags,
  _SelectedOutputIt __d_selected_out,
  _RejectedOutputIt __d_rejected_out,
  _NumSelectedIt __d_num_selected_out,
  _OffsetT __num_items,
  _SelectOp __select_op,
  const _Env& __env)
{
  using __getter_t = __partition_tuning_getter_t<_Env, _InputIt>;
  const auto __launch =
    ::cuda::__coop::__select::__launch_of(__getter_t{}(), static_cast<__offset_t>(__num_items), __env);
  __partition_arguments<_InputIt, _FlagsIt, _SelectedOutputIt, _RejectedOutputIt, _NumSelectedIt, _SelectOp, _OffsetT>
    __args{__d_in, __d_flags, __d_selected_out, __d_rejected_out, __d_num_selected_out, __select_op, __num_items};
  ::cuda::__coop::__select::__run_pipeline<__getter_t>(
    __group, __args, __launch, ::cuda::__coop::__select::__role_synchronizer_of(__env), __classify_partition_fn{});
}

//! @brief What a three-way partition works on. Contiguous sequences are passed as pointers.
template <class _InputIt,
          class _FirstOutputIt,
          class _SecondOutputIt,
          class _UnselectedOutputIt,
          class _NumSelectedIt,
          class _SelectFirstPartOp,
          class _SelectSecondPartOp,
          class _OffsetT>
struct __three_way_partition_arguments
{
  // The items of each part of a tile are an output segment. The items of the first and of the second part are counted.
  static constexpr bool __reverse_rejected = false;
  static constexpr bool __in_place         = false;
  static constexpr int __num_segments      = 3;
  static constexpr int __num_counts        = 2;

  using __input_t                 = _InputIt;
  using __first_part_t            = _FirstOutputIt;
  using __second_part_t           = _SecondOutputIt;
  using __unselected_t            = _UnselectedOutputIt;
  using __num_selected_t          = _NumSelectedIt;
  using __select_first_part_op_t  = _SelectFirstPartOp;
  using __select_second_part_op_t = _SelectSecondPartOp;
  using __count_t                 = _OffsetT;
  template <int _Segment>
  using __output_t =
    ::cuda::std::conditional_t<_Segment == 0,
                               _FirstOutputIt,
                               ::cuda::std::conditional_t<_Segment == 1, _SecondOutputIt, _UnselectedOutputIt>>;

  _InputIt __input_;
  _FirstOutputIt __first_part_;
  _SecondOutputIt __second_part_;
  _UnselectedOutputIt __unselected_;
  _NumSelectedIt __num_selected_;
  _SelectFirstPartOp __select_first_part_op_;
  _SelectSecondPartOp __select_second_part_op_;
  _OffsetT __num_items_;

  template <int _Segment>
  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE __output_t<_Segment> __output_of() const
  {
    if constexpr (_Segment == 0)
    {
      return __first_part_;
    }
    else if constexpr (_Segment == 1)
    {
      return __second_part_;
    }
    else
    {
      return __unselected_;
    }
  }
};

//! @brief Marks the items of the calling thread that the first selection operator of a three-way partition selects and
//! those of the others that the second one selects, and ranks the three parts within the tile.
struct __classify_three_way_partition_fn
{
  template <bool _Full, class _Group, class _Traits, class _Mapping>
  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE typename _Traits::__result_t operator()(
    ::cuda::std::bool_constant<_Full>,
    const _Group& __group,
    const __grid_state<_Traits>& __grid,
    typename _Traits::__arguments_t& __args,
    const _Mapping& __mapping,
    typename _Traits::__stage_t& __stage,
    ::cuda::std::uint32_t __tile,
    __bounds_t __bounds,
    typename _Traits::__item_t (&__items)[_Traits::__items_per_thread]) const
  {
    const auto __count = __bounds.last - __bounds.first;
    ::cuda::__coop::__select::__load_items<_Full>(__grid, __mapping, __args.__input_, __stage, __tile, __count, __items);
    ::cuda::__coop::__select::__stage_items<_Full, _Traits>(__mapping, __stage, __count, __items);
    return ::cuda::__coop::__select::__three_way_partition_if(
      __group,
      __stage.__ranks_,
      __bounds,
      __items,
      __args.__select_first_part_op_,
      __args.__select_second_part_op_,
      typename _Traits::__ownership_t{});
  }
};

//! @brief Copies the items of @c __d_in for which @c __select_first_part_op returns true to @c __d_first_part_out,
//! those of the others for which @c __select_second_part_op returns true to @c __d_second_part_out and the rest to
//! @c __d_unselected_out, and writes the numbers of items of the first and of the second part to
//! @c __d_num_selected_out.
template <class _Group,
          class _InputIt,
          class _FirstOutputIt,
          class _SecondOutputIt,
          class _UnselectedOutputIt,
          class _NumSelectedIt,
          class _OffsetT,
          class _SelectFirstPartOp,
          class _SelectSecondPartOp,
          class _Env>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void __run_three_way_partition(
  const _Group& __group,
  _InputIt __d_in,
  _FirstOutputIt __d_first_part_out,
  _SecondOutputIt __d_second_part_out,
  _UnselectedOutputIt __d_unselected_out,
  _NumSelectedIt __d_num_selected_out,
  _OffsetT __num_items,
  _SelectFirstPartOp __select_first_part_op,
  _SelectSecondPartOp __select_second_part_op,
  const _Env& __env)
{
  using __getter_t = __three_way_tuning_getter_t<_Env, _InputIt>;
  const auto __launch =
    ::cuda::__coop::__select::__launch_of(__getter_t{}(), static_cast<__offset_t>(__num_items), __env);
  __three_way_partition_arguments<
    _InputIt,
    _FirstOutputIt,
    _SecondOutputIt,
    _UnselectedOutputIt,
    _NumSelectedIt,
    _SelectFirstPartOp,
    _SelectSecondPartOp,
    _OffsetT>
    __args{__d_in,
           __d_first_part_out,
           __d_second_part_out,
           __d_unselected_out,
           __d_num_selected_out,
           __select_first_part_op,
           __select_second_part_op,
           __num_items};
  ::cuda::__coop::__select::__run_pipeline<__getter_t>(
    __group,
    __args,
    __launch,
    ::cuda::__coop::__select::__role_synchronizer_of(__env),
    __classify_three_way_partition_fn{});
}
} // namespace __select

_CCCL_END_NAMESPACE_CUDA_COOP

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS) && __cccl_ptx_isa >= 800

#endif // _CUDA___COOP___PARTITION_ALGORITHM_H
