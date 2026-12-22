//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___COOP___SELECT_ALGORITHM_H
#define _CUDA___COOP___SELECT_ALGORITHM_H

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
#  include <cuda/__coop/__select/unused.h>
#  include <cuda/std/__algorithm/max.h>
#  include <cuda/std/__type_traits/integral_constant.h>
#  include <cuda/std/__type_traits/is_same.h>
#  include <cuda/std/cstdint>

#  include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_COOP

namespace __select
{
//! @brief What a select works on. Contiguous sequences are passed as pointers, and @c __unused_t stands for the
//! flags and the operators that a call does not use.
template <bool _InPlace,
          class _InputIt,
          class _FlagsIt,
          class _OutputIt,
          class _NumSelectedIt,
          class _SelectOp,
          class _EqualityOp,
          class _OffsetT>
struct __select_arguments
{
  // The selected items of a tile are its only output segment
  static constexpr bool __reverse_rejected = false;
  static constexpr bool __in_place         = _InPlace;
  static constexpr int __num_segments      = 1;
  static constexpr int __num_counts        = 1;

  using __input_t        = _InputIt;
  using __flags_t        = _FlagsIt;
  using __selected_t     = _OutputIt;
  using __num_selected_t = _NumSelectedIt;
  using __select_op_t    = _SelectOp;
  using __equality_op_t  = _EqualityOp;
  using __count_t        = _OffsetT;
  template <int>
  using __output_t = _OutputIt;

  _InputIt __input_;
  _FlagsIt __flags_;
  _OutputIt __selected_;
  _NumSelectedIt __num_selected_;
  _SelectOp __select_op_;
  _EqualityOp __equality_op_;
  _OffsetT __num_items_;

  template <int _Segment>
  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE _OutputIt __output_of() const
  {
    return __selected_;
  }
};

//! @brief Marks the items of the calling thread that a select keeps and ranks them within the tile: the items that
//! their flags or the selection operator select, or without both the items that differ from the item in front of them.
struct __classify_select_fn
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
    using __arguments_t              = typename _Traits::__arguments_t;
    using __item_t                   = typename _Traits::__item_t;
    using __flag_t                   = __value_t<typename __arguments_t::__flags_t>;
    constexpr int __items_per_thread = _Traits::__items_per_thread;
    constexpr int __row_items        = _Traits::__row_items;
    // A thread that selects none of its items writes none: it need not stage them, nor load them for their flags
    constexpr bool __stages_selected = _Traits::__staged && !_Traits::__bulk_load;
    const auto __count               = __bounds.last - __bounds.first;
    ::cuda::__coop::__select::__marks<__items_per_thread> __found{};
    if constexpr (!::cuda::std::is_same_v<__flag_t, __unused_t>)
    {
      if constexpr (!_Traits::__staged)
      { // the thread keeps the items of the tile
        ::cuda::__coop::__select::__load_items<_Full>(
          __grid, __mapping, __args.__input_, __stage, __tile, __count, __items);
      }
      __found = ::cuda::__coop::__select::__mark_flags<_Full>(__group, __grid, __args, __mapping, __tile, __bounds);
      if constexpr (__stages_selected)
      {
        if (__found.__first_.__any())
        {
          ::cuda::__coop::__select::__load_items<_Full>(
            __grid, __mapping, __args.__input_, __stage, __tile, __count, __items);
          ::cuda::__coop::__select::__stage_items<_Full, _Traits>(__mapping, __stage, __count, __items);
        }
      }
      return ::cuda::__coop::__select::__rank<_Traits::__num_segments, __items_per_thread, __row_items>(
        __group, __stage.__ranks_, __found);
    }
    else
    {
      ::cuda::__coop::__select::__load_items<_Full>(
        __grid, __mapping, __args.__input_, __stage, __tile, __count, __items);
      if constexpr (::cuda::std::is_same_v<typename __arguments_t::__select_op_t, __unused_t>)
      {
        // The item in front of each vector of the thread belongs to another thread. Only a tile boundary needs a
        // global predecessor when the bulk load populated the stage. A predecessor is read where it is: a copy of it
        // takes a stack frame.
        const auto __first = __grid.__tiles_.__first_item(__tile);
        [[maybe_unused]] __item_t __previous[_Traits::__num_rows];
        const __item_t* __predecessors[_Traits::__num_rows];
        _CCCL_PRAGMA_UNROLL_FULL()
        for (int __row = 0; __row < _Traits::__num_rows; ++__row)
        {
          // The first slot of the vector that can hold an item: the tile can start inside the vector
          const auto __slot =
            (::cuda::std::max) (static_cast<::cuda::std::uint32_t>(__mapping.index(__row * __row_items)),
                                __bounds.first);
          __predecessors[__row] = nullptr;
          if (__slot < __bounds.last && (__slot != __bounds.first || __first != 0))
          {
            const auto __index = __first + (__slot - __bounds.first);
            if constexpr (_Traits::__bulk_load)
            {
              __predecessors[__row] =
                __slot == __bounds.first ? __args.__input_ + (__index - 1) : __stage.__items_ + (__slot - 1);
            }
            else if constexpr (__is_pointer_to_v<typename __arguments_t::__input_t, __item_t>)
            {
              __predecessors[__row] = __args.__input_ + (__index - 1);
            }
            else
            { // an iterator returns the item by value
              __previous[__row]     = __args.__input_[__index - 1];
              __predecessors[__row] = &__previous[__row];
            }
          }
        }
        const __item_t* const(&__before)[_Traits::__num_rows] = __predecessors;
        __found                                               = ::cuda::__coop::__select::__mark_unique<__row_items>(
          __group, __bounds, __items, __before, __args.__equality_op_);
      }
      else
      {
        __found = ::cuda::__coop::__select::__mark<__row_items>(__group, __bounds, __items, __args.__select_op_);
      }
      if constexpr (__stages_selected)
      {
        if ((!_Full && _Traits::__num_rows > 1) || __found.__first_.__any())
        { // The items are already loaded. Staging all rows of a partial tile avoids keeping them live for the test.
          ::cuda::__coop::__select::__stage_items<_Full, _Traits>(__mapping, __stage, __count, __items);
        }
      }
      return ::cuda::__coop::__select::__rank<_Traits::__num_segments, __items_per_thread, __row_items>(
        __group, __stage.__ranks_, __found);
    }
  }
};

//! @brief Copies the items of @c __d_in that @c __d_flags or @c __select_op select, or that @c __equality_op tells from
//! the item in front of them, to @c __d_out and writes their number to @c __d_num_selected_out. @c __unused_t stands
//! for the flags and the operators that a call does not use. With @c _InPlace, @c __d_out may be @c __d_in.
template <bool _InPlace,
          class _Group,
          class _InputIt,
          class _FlagsIt,
          class _OutputIt,
          class _NumSelectedIt,
          class _OffsetT,
          class _SelectOp,
          class _EqualityOp,
          class _Env>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void __run_select(
  const _Group& __group,
  _InputIt __d_in,
  _FlagsIt __d_flags,
  _OutputIt __d_out,
  _NumSelectedIt __d_num_selected_out,
  _OffsetT __num_items,
  _SelectOp __select_op,
  _EqualityOp __equality_op,
  const _Env& __env)
{
  using __getter_t = __select_tuning_getter_t<_Env, _InputIt>;
  const auto __launch =
    ::cuda::__coop::__select::__launch_of(__getter_t{}(), static_cast<__offset_t>(__num_items), __env);
  __select_arguments<_InPlace, _InputIt, _FlagsIt, _OutputIt, _NumSelectedIt, _SelectOp, _EqualityOp, _OffsetT> __args{
    __d_in, __d_flags, __d_out, __d_num_selected_out, __select_op, __equality_op, __num_items};
  ::cuda::__coop::__select::__run_pipeline<__getter_t>(
    __group, __args, __launch, ::cuda::__coop::__select::__role_synchronizer_of(__env), __classify_select_fn{});
}
} // namespace __select

_CCCL_END_NAMESPACE_CUDA_COOP

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS) && __cccl_ptx_isa >= 800

#endif // _CUDA___COOP___SELECT_ALGORITHM_H
