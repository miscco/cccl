//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___COOP_PARTITION_H
#define _CUDA___COOP_PARTITION_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#if _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS) && __cccl_ptx_isa >= 800

#  include <cuda/__coop/__partition/algorithm.h>
#  include <cuda/__coop/__select/environment.h>
#  include <cuda/__coop/__select/unused.h>
#  include <cuda/__coop/group>
#  include <cuda/std/__cstddef/types.h>
#  include <cuda/std/__execution/env.h>
#  include <cuda/std/__type_traits/is_same.h>
#  include <cuda/std/cstdint>

#  include <cuda/std/__cccl/prologue.h>

// The cooperative partition. The threads of a group call it like the cooperative select of <cuda/__coop/select.h>.

_CCCL_BEGIN_NAMESPACE_CUDA_COOP

//! @brief Copies the items of @c __d_in for which @c __select_op returns true to the front of @c __d_out and the others
//! in reverse order to its end, and writes the number of the former to @c __d_num_selected_out.
_CCCL_TEMPLATE(class _Group,
               class _InputIt,
               class _OutputIt,
               class _NumSelectedIt,
               class _SelectOp,
               class _Env = ::cuda::std::execution::env<>)
_CCCL_REQUIRES(::cuda::__coop::group<_Group>)
_CCCL_DEVICE_API _CCCL_FORCEINLINE void partition_if(
  const _Group& __group,
  _InputIt __d_in,
  _OutputIt __d_out,
  _NumSelectedIt __d_num_selected_out,
  ::cuda::std::int64_t __num_items,
  _SelectOp __select_op,
  const _Env& __env = {})
{
  ::cuda::__coop::__select::__run_partition(
    __group,
    __d_in,
    static_cast<::cuda::__coop::__select::__unused_t*>(nullptr),
    __d_out,
    ::cuda::__coop::__select::__unused_t{},
    __d_num_selected_out,
    __num_items,
    __select_op,
    __env);
}

_CCCL_TEMPLATE(class _Group,
               class _InputIt,
               class _OutputIt,
               class _NumSelectedIt,
               class _SelectOp,
               class _Env = ::cuda::std::execution::env<>)
_CCCL_REQUIRES(::cuda::__coop::group<_Group>)
_CCCL_DEVICE_API _CCCL_FORCEINLINE void partition_if(
  const _Group& __group,
  void* __d_temp_storage,
  ::cuda::std::size_t& __temp_storage_bytes,
  _InputIt __d_in,
  _OutputIt __d_out,
  _NumSelectedIt __d_num_selected_out,
  ::cuda::std::int64_t __num_items,
  _SelectOp __select_op,
  const _Env& __env = {})
{
  __select::__temporary_storage __storage{};
  if (::cuda::__coop::__select::__carve_temporary_storage<1, __select::__value_t<_InputIt>>(
        __select::__partition_tuning_getter_t<_Env, _InputIt>{}(),
        __d_temp_storage,
        __temp_storage_bytes,
        __num_items,
        __storage))
  {
    ::cuda::__coop::partition_if(
      __group,
      __d_in,
      __d_out,
      __d_num_selected_out,
      __num_items,
      __select_op,
      ::cuda::std::execution::env{::cuda::__coop::__select::__with(__storage), __env});
  }
}

//! @brief Copies the items of @c __d_in whose flag in @c __d_flags converts to true to the front of @c __d_out and the
//! others in reverse order to its end, and writes the number of the former to @c __d_num_selected_out.
_CCCL_TEMPLATE(class _Group,
               class _InputIt,
               class _FlagsIt,
               class _OutputIt,
               class _NumSelectedIt,
               class _Env = ::cuda::std::execution::env<>)
_CCCL_REQUIRES(::cuda::__coop::group<_Group>)
_CCCL_DEVICE_API _CCCL_FORCEINLINE void partition_flagged(
  const _Group& __group,
  _InputIt __d_in,
  _FlagsIt __d_flags,
  _OutputIt __d_out,
  _NumSelectedIt __d_num_selected_out,
  ::cuda::std::int64_t __num_items,
  const _Env& __env = {})
{
  ::cuda::__coop::__select::__run_partition(
    __group,
    __d_in,
    __d_flags,
    __d_out,
    ::cuda::__coop::__select::__unused_t{},
    __d_num_selected_out,
    __num_items,
    ::cuda::__coop::__select::__unused_t{},
    __env);
}

_CCCL_TEMPLATE(class _Group,
               class _InputIt,
               class _FlagsIt,
               class _OutputIt,
               class _NumSelectedIt,
               class _Env = ::cuda::std::execution::env<>)
_CCCL_REQUIRES(::cuda::__coop::group<_Group>)
_CCCL_DEVICE_API _CCCL_FORCEINLINE void partition_flagged(
  const _Group& __group,
  void* __d_temp_storage,
  ::cuda::std::size_t& __temp_storage_bytes,
  _InputIt __d_in,
  _FlagsIt __d_flags,
  _OutputIt __d_out,
  _NumSelectedIt __d_num_selected_out,
  ::cuda::std::int64_t __num_items,
  const _Env& __env = {})
{
  __select::__temporary_storage __storage{};
  if (::cuda::__coop::__select::__carve_temporary_storage<1, __select::__value_t<_InputIt>>(
        __select::__partition_tuning_getter_t<_Env, _InputIt>{}(),
        __d_temp_storage,
        __temp_storage_bytes,
        __num_items,
        __storage))
  {
    ::cuda::__coop::partition_flagged(
      __group,
      __d_in,
      __d_flags,
      __d_out,
      __d_num_selected_out,
      __num_items,
      ::cuda::std::execution::env{::cuda::__coop::__select::__with(__storage), __env});
  }
}

//! @brief Copies the items of @c __d_in for which @c __select_first_part_op returns true to @c __d_first_part_out,
//! those of the others for which @c __select_second_part_op returns true to @c __d_second_part_out and the rest to
//! @c __d_unselected_out, and writes the numbers of items of the first and of the second part to
//! @c __d_num_selected_out.
_CCCL_TEMPLATE(
  class _Group,
  class _InputIt,
  class _FirstOutputIt,
  class _SecondOutputIt,
  class _UnselectedOutputIt,
  class _NumSelectedIt,
  class _SelectFirstPartOp,
  class _SelectSecondPartOp,
  class _Env = ::cuda::std::execution::env<>)
// A call with @c __temp_storage_bytes in the place of the first output takes the overload with temporary storage
_CCCL_REQUIRES(::cuda::__coop::group<_Group> _CCCL_AND(!::cuda::std::is_same_v<_FirstOutputIt, ::cuda::std::size_t>))
_CCCL_DEVICE_API _CCCL_FORCEINLINE void partition_if(
  const _Group& __group,
  _InputIt __d_in,
  _FirstOutputIt __d_first_part_out,
  _SecondOutputIt __d_second_part_out,
  _UnselectedOutputIt __d_unselected_out,
  _NumSelectedIt __d_num_selected_out,
  ::cuda::std::int64_t __num_items,
  _SelectFirstPartOp __select_first_part_op,
  _SelectSecondPartOp __select_second_part_op,
  const _Env& __env = {})
{
  ::cuda::__coop::__select::__run_three_way_partition(
    __group,
    __d_in,
    __d_first_part_out,
    __d_second_part_out,
    __d_unselected_out,
    __d_num_selected_out,
    __num_items,
    __select_first_part_op,
    __select_second_part_op,
    __env);
}

_CCCL_TEMPLATE(
  class _Group,
  class _InputIt,
  class _FirstOutputIt,
  class _SecondOutputIt,
  class _UnselectedOutputIt,
  class _NumSelectedIt,
  class _SelectFirstPartOp,
  class _SelectSecondPartOp,
  class _Env = ::cuda::std::execution::env<>)
_CCCL_REQUIRES(::cuda::__coop::group<_Group>)
_CCCL_DEVICE_API _CCCL_FORCEINLINE void partition_if(
  const _Group& __group,
  void* __d_temp_storage,
  ::cuda::std::size_t& __temp_storage_bytes,
  _InputIt __d_in,
  _FirstOutputIt __d_first_part_out,
  _SecondOutputIt __d_second_part_out,
  _UnselectedOutputIt __d_unselected_out,
  _NumSelectedIt __d_num_selected_out,
  ::cuda::std::int64_t __num_items,
  _SelectFirstPartOp __select_first_part_op,
  _SelectSecondPartOp __select_second_part_op,
  const _Env& __env = {})
{
  __select::__temporary_storage __storage{};
  if (::cuda::__coop::__select::__carve_temporary_storage<2, __select::__value_t<_InputIt>>(
        __select::__three_way_tuning_getter_t<_Env, _InputIt>{}(),
        __d_temp_storage,
        __temp_storage_bytes,
        __num_items,
        __storage))
  {
    ::cuda::__coop::partition_if(
      __group,
      __d_in,
      __d_first_part_out,
      __d_second_part_out,
      __d_unselected_out,
      __d_num_selected_out,
      __num_items,
      __select_first_part_op,
      __select_second_part_op,
      ::cuda::std::execution::env{::cuda::__coop::__select::__with(__storage), __env});
  }
}

_CCCL_END_NAMESPACE_CUDA_COOP

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS) && __cccl_ptx_isa >= 800

#endif // _CUDA___COOP_PARTITION_H
