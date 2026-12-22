//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___COOP_SELECT_H
#define _CUDA___COOP_SELECT_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#if _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS) && __cccl_ptx_isa >= 800

#  include <cuda/__coop/__select/algorithm.h>
#  include <cuda/__coop/__select/environment.h>
#  include <cuda/__coop/__select/unused.h>
#  include <cuda/__coop/group>
#  include <cuda/std/__cstddef/types.h>
#  include <cuda/std/__execution/env.h>
#  include <cuda/std/cstdint>

#  include <cuda/std/__cccl/prologue.h>

// The cooperative select. The threads of a group call an algorithm with the input sequences, the output sequences, the
// number of items, the operators and an environment. The algorithm loads the items itself. An overload that takes
// __d_temp_storage and __temp_storage_bytes in front of the sequences uses that storage, and returns its size if
// __d_temp_storage is null. The other overloads take the storage from the environment.
//
// Only the blocks of a grid can run the algorithms. <cuda/__coop/__select/launch.h> describes to the host how to
// launch them: the launch bounds and the shared memory of a block, the blocks of the grid, the batches of the input
// and the temporary storage, which is zero when a launch starts.
//
// A call returns when the calling block has written its tiles or handed them to bulk copies. The outputs and the
// number of selected items are complete when the kernel has finished: nothing in the kernel can rely on them. Next to
// the temporary storage a block borrows the start of its dynamic shared memory, or the part that the environment
// names, the barrier 0 of the block and for its compute warps the named barrier 1, or what the synchronizer of the
// environment takes.

_CCCL_BEGIN_NAMESPACE_CUDA_COOP

//! @brief Copies the items of @c __d_in for which @c __select_op returns true to @c __d_out and writes their number to
//! @c __d_num_selected_out.
_CCCL_TEMPLATE(class _Group,
               class _InputIt,
               class _OutputIt,
               class _NumSelectedIt,
               class _SelectOp,
               class _Env = ::cuda::std::execution::env<>)
_CCCL_REQUIRES(::cuda::__coop::group<_Group>)
_CCCL_DEVICE_API _CCCL_FORCEINLINE void select_if(
  const _Group& __group,
  _InputIt __d_in,
  _OutputIt __d_out,
  _NumSelectedIt __d_num_selected_out,
  ::cuda::std::int64_t __num_items,
  _SelectOp __select_op,
  const _Env& __env = {})
{
  ::cuda::__coop::__select::__run_select<false>(
    __group,
    __d_in,
    static_cast<::cuda::__coop::__select::__unused_t*>(nullptr),
    __d_out,
    __d_num_selected_out,
    __num_items,
    __select_op,
    ::cuda::__coop::__select::__unused_t{},
    __env);
}

_CCCL_TEMPLATE(class _Group,
               class _InputIt,
               class _OutputIt,
               class _NumSelectedIt,
               class _SelectOp,
               class _Env = ::cuda::std::execution::env<>)
_CCCL_REQUIRES(::cuda::__coop::group<_Group>)
_CCCL_DEVICE_API _CCCL_FORCEINLINE void select_if(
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
        __select::__select_tuning_getter_t<_Env, _InputIt>{}(),
        __d_temp_storage,
        __temp_storage_bytes,
        __num_items,
        __storage))
  {
    ::cuda::__coop::select_if(
      __group,
      __d_in,
      __d_out,
      __d_num_selected_out,
      __num_items,
      __select_op,
      ::cuda::std::execution::env{::cuda::__coop::__select::__with(__storage), __env});
  }
}

//! @brief Keeps the items of @c __d_data for which @c __select_op returns true at its front and writes their number to
//! @c __d_num_selected_out.
_CCCL_TEMPLATE(
  class _Group, class _It, class _NumSelectedIt, class _SelectOp, class _Env = ::cuda::std::execution::env<>)
_CCCL_REQUIRES(::cuda::__coop::group<_Group>)
_CCCL_DEVICE_API _CCCL_FORCEINLINE void select_if(
  const _Group& __group,
  _It __d_data,
  _NumSelectedIt __d_num_selected_out,
  ::cuda::std::int64_t __num_items,
  _SelectOp __select_op,
  const _Env& __env = {})
{
  ::cuda::__coop::__select::__run_select<true>(
    __group,
    __d_data,
    static_cast<::cuda::__coop::__select::__unused_t*>(nullptr),
    __d_data,
    __d_num_selected_out,
    __num_items,
    __select_op,
    ::cuda::__coop::__select::__unused_t{},
    __env);
}

_CCCL_TEMPLATE(
  class _Group, class _It, class _NumSelectedIt, class _SelectOp, class _Env = ::cuda::std::execution::env<>)
_CCCL_REQUIRES(::cuda::__coop::group<_Group>)
_CCCL_DEVICE_API _CCCL_FORCEINLINE void select_if(
  const _Group& __group,
  void* __d_temp_storage,
  ::cuda::std::size_t& __temp_storage_bytes,
  _It __d_data,
  _NumSelectedIt __d_num_selected_out,
  ::cuda::std::int64_t __num_items,
  _SelectOp __select_op,
  const _Env& __env = {})
{
  __select::__temporary_storage __storage{};
  if (::cuda::__coop::__select::__carve_temporary_storage<1, __select::__value_t<_It>>(
        __select::__select_tuning_getter_t<_Env, _It>{}(),
        __d_temp_storage,
        __temp_storage_bytes,
        __num_items,
        __storage))
  {
    ::cuda::__coop::select_if(
      __group,
      __d_data,
      __d_num_selected_out,
      __num_items,
      __select_op,
      ::cuda::std::execution::env{::cuda::__coop::__select::__with(__storage), __env});
  }
}

//! @brief Copies the items of @c __d_in whose flag in @c __d_flags converts to true to @c __d_out and writes their
//! number to @c __d_num_selected_out.
_CCCL_TEMPLATE(class _Group,
               class _InputIt,
               class _FlagsIt,
               class _OutputIt,
               class _NumSelectedIt,
               class _Env = ::cuda::std::execution::env<>)
_CCCL_REQUIRES(::cuda::__coop::group<_Group>)
_CCCL_DEVICE_API _CCCL_FORCEINLINE void select_flagged(
  const _Group& __group,
  _InputIt __d_in,
  _FlagsIt __d_flags,
  _OutputIt __d_out,
  _NumSelectedIt __d_num_selected_out,
  ::cuda::std::int64_t __num_items,
  const _Env& __env = {})
{
  ::cuda::__coop::__select::__run_select<false>(
    __group,
    __d_in,
    __d_flags,
    __d_out,
    __d_num_selected_out,
    __num_items,
    ::cuda::__coop::__select::__unused_t{},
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
_CCCL_DEVICE_API _CCCL_FORCEINLINE void select_flagged(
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
        __select::__select_tuning_getter_t<_Env, _InputIt>{}(),
        __d_temp_storage,
        __temp_storage_bytes,
        __num_items,
        __storage))
  {
    ::cuda::__coop::select_flagged(
      __group,
      __d_in,
      __d_flags,
      __d_out,
      __d_num_selected_out,
      __num_items,
      ::cuda::std::execution::env{::cuda::__coop::__select::__with(__storage), __env});
  }
}

//! @brief Keeps the items of @c __d_data whose flag in @c __d_flags converts to true at its front and writes their
//! number to @c __d_num_selected_out.
_CCCL_TEMPLATE(class _Group, class _It, class _FlagsIt, class _NumSelectedIt, class _Env = ::cuda::std::execution::env<>)
_CCCL_REQUIRES(::cuda::__coop::group<_Group>)
_CCCL_DEVICE_API _CCCL_FORCEINLINE void select_flagged(
  const _Group& __group,
  _It __d_data,
  _FlagsIt __d_flags,
  _NumSelectedIt __d_num_selected_out,
  ::cuda::std::int64_t __num_items,
  const _Env& __env = {})
{
  ::cuda::__coop::__select::__run_select<true>(
    __group,
    __d_data,
    __d_flags,
    __d_data,
    __d_num_selected_out,
    __num_items,
    ::cuda::__coop::__select::__unused_t{},
    ::cuda::__coop::__select::__unused_t{},
    __env);
}

_CCCL_TEMPLATE(class _Group, class _It, class _FlagsIt, class _NumSelectedIt, class _Env = ::cuda::std::execution::env<>)
_CCCL_REQUIRES(::cuda::__coop::group<_Group>)
_CCCL_DEVICE_API _CCCL_FORCEINLINE void select_flagged(
  const _Group& __group,
  void* __d_temp_storage,
  ::cuda::std::size_t& __temp_storage_bytes,
  _It __d_data,
  _FlagsIt __d_flags,
  _NumSelectedIt __d_num_selected_out,
  ::cuda::std::int64_t __num_items,
  const _Env& __env = {})
{
  __select::__temporary_storage __storage{};
  if (::cuda::__coop::__select::__carve_temporary_storage<1, __select::__value_t<_It>>(
        __select::__select_tuning_getter_t<_Env, _It>{}(),
        __d_temp_storage,
        __temp_storage_bytes,
        __num_items,
        __storage))
  {
    ::cuda::__coop::select_flagged(
      __group,
      __d_data,
      __d_flags,
      __d_num_selected_out,
      __num_items,
      ::cuda::std::execution::env{::cuda::__coop::__select::__with(__storage), __env});
  }
}

//! @brief Copies the items of @c __d_in for whose flag in @c __d_flags @c __select_op returns true to @c __d_out and
//! writes their number to @c __d_num_selected_out.
_CCCL_TEMPLATE(class _Group,
               class _InputIt,
               class _FlagsIt,
               class _OutputIt,
               class _NumSelectedIt,
               class _SelectOp,
               class _Env = ::cuda::std::execution::env<>)
_CCCL_REQUIRES(::cuda::__coop::group<_Group>)
_CCCL_DEVICE_API _CCCL_FORCEINLINE void select_flagged_if(
  const _Group& __group,
  _InputIt __d_in,
  _FlagsIt __d_flags,
  _OutputIt __d_out,
  _NumSelectedIt __d_num_selected_out,
  ::cuda::std::int64_t __num_items,
  _SelectOp __select_op,
  const _Env& __env = {})
{
  ::cuda::__coop::__select::__run_select<false>(
    __group,
    __d_in,
    __d_flags,
    __d_out,
    __d_num_selected_out,
    __num_items,
    __select_op,
    ::cuda::__coop::__select::__unused_t{},
    __env);
}

_CCCL_TEMPLATE(class _Group,
               class _InputIt,
               class _FlagsIt,
               class _OutputIt,
               class _NumSelectedIt,
               class _SelectOp,
               class _Env = ::cuda::std::execution::env<>)
_CCCL_REQUIRES(::cuda::__coop::group<_Group>)
_CCCL_DEVICE_API _CCCL_FORCEINLINE void select_flagged_if(
  const _Group& __group,
  void* __d_temp_storage,
  ::cuda::std::size_t& __temp_storage_bytes,
  _InputIt __d_in,
  _FlagsIt __d_flags,
  _OutputIt __d_out,
  _NumSelectedIt __d_num_selected_out,
  ::cuda::std::int64_t __num_items,
  _SelectOp __select_op,
  const _Env& __env = {})
{
  __select::__temporary_storage __storage{};
  if (::cuda::__coop::__select::__carve_temporary_storage<1, __select::__value_t<_InputIt>>(
        __select::__select_tuning_getter_t<_Env, _InputIt>{}(),
        __d_temp_storage,
        __temp_storage_bytes,
        __num_items,
        __storage))
  {
    ::cuda::__coop::select_flagged_if(
      __group,
      __d_in,
      __d_flags,
      __d_out,
      __d_num_selected_out,
      __num_items,
      __select_op,
      ::cuda::std::execution::env{::cuda::__coop::__select::__with(__storage), __env});
  }
}

//! @brief Keeps the items of @c __d_data for whose flag in @c __d_flags @c __select_op returns true at its front and
//! writes their number to @c __d_num_selected_out.
_CCCL_TEMPLATE(class _Group,
               class _It,
               class _FlagsIt,
               class _NumSelectedIt,
               class _SelectOp,
               class _Env = ::cuda::std::execution::env<>)
_CCCL_REQUIRES(::cuda::__coop::group<_Group>)
_CCCL_DEVICE_API _CCCL_FORCEINLINE void select_flagged_if(
  const _Group& __group,
  _It __d_data,
  _FlagsIt __d_flags,
  _NumSelectedIt __d_num_selected_out,
  ::cuda::std::int64_t __num_items,
  _SelectOp __select_op,
  const _Env& __env = {})
{
  ::cuda::__coop::__select::__run_select<true>(
    __group,
    __d_data,
    __d_flags,
    __d_data,
    __d_num_selected_out,
    __num_items,
    __select_op,
    ::cuda::__coop::__select::__unused_t{},
    __env);
}

_CCCL_TEMPLATE(class _Group,
               class _It,
               class _FlagsIt,
               class _NumSelectedIt,
               class _SelectOp,
               class _Env = ::cuda::std::execution::env<>)
_CCCL_REQUIRES(::cuda::__coop::group<_Group>)
_CCCL_DEVICE_API _CCCL_FORCEINLINE void select_flagged_if(
  const _Group& __group,
  void* __d_temp_storage,
  ::cuda::std::size_t& __temp_storage_bytes,
  _It __d_data,
  _FlagsIt __d_flags,
  _NumSelectedIt __d_num_selected_out,
  ::cuda::std::int64_t __num_items,
  _SelectOp __select_op,
  const _Env& __env = {})
{
  __select::__temporary_storage __storage{};
  if (::cuda::__coop::__select::__carve_temporary_storage<1, __select::__value_t<_It>>(
        __select::__select_tuning_getter_t<_Env, _It>{}(),
        __d_temp_storage,
        __temp_storage_bytes,
        __num_items,
        __storage))
  {
    ::cuda::__coop::select_flagged_if(
      __group,
      __d_data,
      __d_flags,
      __d_num_selected_out,
      __num_items,
      __select_op,
      ::cuda::std::execution::env{::cuda::__coop::__select::__with(__storage), __env});
  }
}

//! @brief Copies the first item of each run of items of @c __d_in that @c __equality_op takes for equal to @c __d_out
//! and writes their number to @c __d_num_selected_out.
_CCCL_TEMPLATE(class _Group,
               class _InputIt,
               class _OutputIt,
               class _NumSelectedIt,
               class _EqualityOp,
               class _Env = ::cuda::std::execution::env<>)
_CCCL_REQUIRES(::cuda::__coop::group<_Group>)
_CCCL_DEVICE_API _CCCL_FORCEINLINE void unique(
  const _Group& __group,
  _InputIt __d_in,
  _OutputIt __d_out,
  _NumSelectedIt __d_num_selected_out,
  ::cuda::std::int64_t __num_items,
  _EqualityOp __equality_op,
  const _Env& __env = {})
{
  ::cuda::__coop::__select::__run_select<false>(
    __group,
    __d_in,
    static_cast<::cuda::__coop::__select::__unused_t*>(nullptr),
    __d_out,
    __d_num_selected_out,
    __num_items,
    ::cuda::__coop::__select::__unused_t{},
    __equality_op,
    __env);
}

_CCCL_TEMPLATE(class _Group,
               class _InputIt,
               class _OutputIt,
               class _NumSelectedIt,
               class _EqualityOp,
               class _Env = ::cuda::std::execution::env<>)
_CCCL_REQUIRES(::cuda::__coop::group<_Group>)
_CCCL_DEVICE_API _CCCL_FORCEINLINE void unique(
  const _Group& __group,
  void* __d_temp_storage,
  ::cuda::std::size_t& __temp_storage_bytes,
  _InputIt __d_in,
  _OutputIt __d_out,
  _NumSelectedIt __d_num_selected_out,
  ::cuda::std::int64_t __num_items,
  _EqualityOp __equality_op,
  const _Env& __env = {})
{
  __select::__temporary_storage __storage{};
  if (::cuda::__coop::__select::__carve_temporary_storage<1, __select::__value_t<_InputIt>>(
        __select::__select_tuning_getter_t<_Env, _InputIt>{}(),
        __d_temp_storage,
        __temp_storage_bytes,
        __num_items,
        __storage))
  {
    ::cuda::__coop::unique(
      __group,
      __d_in,
      __d_out,
      __d_num_selected_out,
      __num_items,
      __equality_op,
      ::cuda::std::execution::env{::cuda::__coop::__select::__with(__storage), __env});
  }
}

//! @brief Keeps the first item of each run of items of @c __d_data that @c __equality_op takes for equal at its front
//! and writes their number to @c __d_num_selected_out.
_CCCL_TEMPLATE(
  class _Group, class _It, class _NumSelectedIt, class _EqualityOp, class _Env = ::cuda::std::execution::env<>)
_CCCL_REQUIRES(::cuda::__coop::group<_Group>)
_CCCL_DEVICE_API _CCCL_FORCEINLINE void unique(
  const _Group& __group,
  _It __d_data,
  _NumSelectedIt __d_num_selected_out,
  ::cuda::std::int64_t __num_items,
  _EqualityOp __equality_op,
  const _Env& __env = {})
{
  ::cuda::__coop::__select::__run_select<true>(
    __group,
    __d_data,
    static_cast<::cuda::__coop::__select::__unused_t*>(nullptr),
    __d_data,
    __d_num_selected_out,
    __num_items,
    ::cuda::__coop::__select::__unused_t{},
    __equality_op,
    __env);
}

_CCCL_TEMPLATE(
  class _Group, class _It, class _NumSelectedIt, class _EqualityOp, class _Env = ::cuda::std::execution::env<>)
_CCCL_REQUIRES(::cuda::__coop::group<_Group>)
_CCCL_DEVICE_API _CCCL_FORCEINLINE void unique(
  const _Group& __group,
  void* __d_temp_storage,
  ::cuda::std::size_t& __temp_storage_bytes,
  _It __d_data,
  _NumSelectedIt __d_num_selected_out,
  ::cuda::std::int64_t __num_items,
  _EqualityOp __equality_op,
  const _Env& __env = {})
{
  __select::__temporary_storage __storage{};
  if (::cuda::__coop::__select::__carve_temporary_storage<1, __select::__value_t<_It>>(
        __select::__select_tuning_getter_t<_Env, _It>{}(),
        __d_temp_storage,
        __temp_storage_bytes,
        __num_items,
        __storage))
  {
    ::cuda::__coop::unique(
      __group,
      __d_data,
      __d_num_selected_out,
      __num_items,
      __equality_op,
      ::cuda::std::execution::env{::cuda::__coop::__select::__with(__storage), __env});
  }
}

_CCCL_END_NAMESPACE_CUDA_COOP

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS) && __cccl_ptx_isa >= 800

#endif // _CUDA___COOP_SELECT_H
