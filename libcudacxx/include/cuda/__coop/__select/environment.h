//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___COOP___SELECT_ENVIRONMENT_H
#define _CUDA___COOP___SELECT_ENVIRONMENT_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#if _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS) && __cccl_ptx_isa >= 800

#  include <cuda/__coop/__select/launch.h>
#  include <cuda/__coop/__select/pipeline.h>
#  include <cuda/__coop/__select/role_synchronizer.h>
#  include <cuda/__coop/__select/tiles.h>
#  include <cuda/__coop/__select/tuning.h>
#  include <cuda/__device/compute_capability.h>
#  include <cuda/__execution/tune.h>
#  include <cuda/__functional/call_or.h>
#  include <cuda/std/__cstddef/types.h>
#  include <cuda/std/__execution/env.h>
#  include <cuda/std/__functional/invoke.h>
#  include <cuda/std/__type_traits/conditional.h>
#  include <cuda/std/__type_traits/remove_cvref.h>
#  include <cuda/std/cstdint>

#  include <nv/target>

#  include <cuda/std/__cccl/prologue.h>

// What the environment of a cooperative select or partition hands to its blocks: the tuning, the temporary storage,
// the number of stages of a block, where the block keeps them, the synchronizer of its role groups and the batch of
// the input.

_CCCL_BEGIN_NAMESPACE_CUDA_COOP

namespace __select
{
//! @brief The query of an environment for the @c _Value that the host hands to the blocks of an algorithm.
template <class _Value>
struct __get_t
{
  _CCCL_TEMPLATE(class _Env)
  _CCCL_REQUIRES(::cuda::std::execution::__queryable_with<_Env, __get_t>)
  [[nodiscard]] _CCCL_NODEBUG_API constexpr auto operator()(const _Env& __env) const noexcept
  {
    return __env.query(*this);
  }

  [[nodiscard]] _CCCL_NODEBUG_API static constexpr bool query(::cuda::std::execution::forwarding_query_t) noexcept
  {
    return true;
  }
};

//! @brief Returns the property of an environment that holds @c __value.
template <class _Value>
[[nodiscard]] _CCCL_NODEBUG_API constexpr auto __with(const _Value& __value) noexcept
{
  return ::cuda::std::execution::prop{__get_t<_Value>{}, __value};
}

//! @brief Number of stages that the dynamic shared memory of each block holds, by default those of the tuning.
struct __stage_count
{
  int __value_;
};

//! @brief Where a block keeps its header and its stages in its shared memory, at a 16-byte boundary: by default at the
//! start of its dynamic shared memory. A kernel that uses shared memory itself names the part behind its own.
struct __shared_memory
{
  void* __begin_;
};

//! @brief The key of the synchronizer of the groups that the warps of a block are split into by their role, by
//! default @c __default_role_synchronizer.
struct __role_synchronizer
{};

//! @brief Returns the property of an environment that holds @c __synchronizer for the role groups of a block.
template <class _Synchronizer>
[[nodiscard]] _CCCL_NODEBUG_API constexpr ::cuda::std::execution::prop<__get_t<__role_synchronizer>, _Synchronizer>
__with_role_synchronizer(const _Synchronizer& __synchronizer) noexcept
{
  return {__get_t<__role_synchronizer>{}, __synchronizer};
}

//! @brief The synchronizer of the role groups of a block that @c _Env holds.
template <class _Env>
using __role_synchronizer_t _CCCL_NODEBUG = ::cuda::std::remove_cvref_t<
  ::cuda::__call_result_or_t<__get_t<__role_synchronizer>, __default_role_synchronizer, const _Env&>>;

//! @brief Returns the synchronizer of the role groups of a block that @c __env holds.
template <class _Env>
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE __role_synchronizer_t<_Env> __role_synchronizer_of(const _Env& __env)
{
  return ::cuda::__call_or(__get_t<__role_synchronizer>{}, __default_role_synchronizer{}, __env);
}

//! @brief Returns what @c __env holds of the launch of an algorithm on @c __num_items items.
template <class _Env>
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE __launch_state
__launch_of(const select_tuning& __tuning, __offset_t __num_items, const _Env& __env)
{
  static_assert(::cuda::std::execution::__queryable_with<const _Env&, __get_t<__temporary_storage>>,
                "The environment holds no temporary storage: call the overload that takes d_temp_storage");
  extern __shared__ __align__(16) unsigned char __memory[];
  return {__get_t<__temporary_storage>{}(__env),
          ::cuda::__call_or(__get_t<__stage_count>{}, __stage_count{__tuning.stages}, __env).__value_,
          ::cuda::__call_or(__get_t<__tile_batch>{}, __tile_batch{0, __num_items, nullptr, nullptr}, __env),
          ::cuda::__call_or(__get_t<__shared_memory>{}, __shared_memory{__memory}, __env).__begin_};
}

//! @brief The compute capability that the tuning of the calling kernel is selected for.
[[nodiscard]] _CCCL_API constexpr ::cuda::compute_capability __tuning_cc() noexcept
{
#  if _CCCL_CUDA_COMPILER(NVHPC)
  return ::cuda::compute_capability(NV_TARGET_MINIMUM_SM_INTEGER);
#  elif _CCCL_DEVICE_COMPILATION()
  return ::cuda::device::current_compute_capability();
#  elif _CCCL_CUDA_COMPILER(CLANG)
  // clang instantiates the tunings inside kernels during the host pass as well, where it takes the oldest compute
  // capability that it compiles for
  return ::cuda::__target_compute_capabilities().front();
#  else // ^^^ _CCCL_CUDA_COMPILER(CLANG) ^^^ / vvv other host passes vvv
  return {};
#  endif // other host passes
}

//! @brief Selects the tuning that @c _Transformer makes of the tuning of @c _DefaultSelector.
template <class _Transformer, class _DefaultSelector>
struct __tuning_selector_from_transformer
{
  [[nodiscard]] _CCCL_API constexpr select_tuning operator()(::cuda::compute_capability __cc) const
  {
    return _Transformer{}(__cc, _DefaultSelector{}(__cc));
  }
};

//! @brief The selector or the transformer of a @c select_tuning that the tuning of @c _Env holds, by default
//! @c _DefaultSelector.
template <class _Env, class _DefaultSelector>
using __tuning_of_t _CCCL_NODEBUG = ::cuda::std::remove_cvref_t<::cuda::std::execution::__query_result_or_t<
  ::cuda::std::remove_cvref_t<
    ::cuda::__call_result_or_t<::cuda::execution::__get_tuning_t, ::cuda::std::execution::env<>, const _Env&>>,
  select_tuning,
  _DefaultSelector>>;

template <class _Env, class _DefaultSelector>
using __tuning_selector_t _CCCL_NODEBUG = ::cuda::std::conditional_t<
  ::cuda::std::is_invocable_v<__tuning_of_t<_Env, _DefaultSelector>, ::cuda::compute_capability>,
  __tuning_of_t<_Env, _DefaultSelector>,
  __tuning_selector_from_transformer<__tuning_of_t<_Env, _DefaultSelector>, _DefaultSelector>>;

//! @brief Returns the tuning that @c _Selector selects for the compute capability @c _CC.
template <class _Selector, int _CC>
struct __tuning_getter : _Selector
{
  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE constexpr select_tuning operator()() const
  {
    return _Selector::operator()(::cuda::compute_capability{_CC});
  }
};

//! @brief Returns the tuning that the tuning of @c _Env selects for the target of the kernel, by default the one of
//! @c _DefaultSelector.
template <class _Env, class _DefaultSelector>
using __tuning_getter_t _CCCL_NODEBUG =
  __tuning_getter<__tuning_selector_t<_Env, _DefaultSelector>, ::cuda::__coop::__select::__tuning_cc().get()>;

//! @brief The tuning getter of a select of the items of @c _InputIt.
template <class _Env, class _InputIt>
using __select_tuning_getter_t _CCCL_NODEBUG = __tuning_getter_t<_Env, __default_tuning_selector<__value_t<_InputIt>>>;

//! @brief The tuning getter of a partition of the items of @c _InputIt.
template <class _Env, class _InputIt>
using __partition_tuning_getter_t _CCCL_NODEBUG =
  __tuning_getter_t<_Env, __default_partition_tuning_selector<__value_t<_InputIt>>>;

//! @brief The tuning getter of a three-way partition of the items of @c _InputIt.
template <class _Env, class _InputIt>
using __three_way_tuning_getter_t _CCCL_NODEBUG =
  __tuning_getter_t<_Env, __default_three_way_tuning_selector<__value_t<_InputIt>>>;

//! @brief Returns in @c __storage the temporary storage of an algorithm with @c _NumCounts counts per tile on
//! @c __num_items items of @c _ItemT: the @c __temp_storage_bytes bytes at @c __d_temp_storage, which the host has set
//! to zero. Without storage it returns false and the bytes that the storage takes.
template <int _NumCounts, class _ItemT>
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE bool __carve_temporary_storage(
  const select_tuning& __tuning,
  void* __d_temp_storage,
  ::cuda::std::size_t& __temp_storage_bytes,
  __offset_t __num_items,
  __temporary_storage& __storage)
{
  constexpr int __item_size = int{sizeof(_ItemT)};
  const auto __bytes = ::cuda::__coop::__select::__launch_storage_bytes<_NumCounts>(__tuning, __item_size, __num_items);
  if (__d_temp_storage == nullptr)
  {
    __temp_storage_bytes = __bytes;
    return false;
  }
  _CCCL_ASSERT(__bytes != 0 && __bytes <= __temp_storage_bytes, "The temporary storage is too small");
  _CCCL_ASSERT(__num_items <= ::cuda::__coop::__select::__launch_batch_items(__tuning, __item_size),
               "One launch handles the items of one batch");
  __storage = ::cuda::__coop::__select::__launch_storage<_NumCounts>(__tuning, __item_size, __d_temp_storage);
  return true;
}
} // namespace __select

_CCCL_END_NAMESPACE_CUDA_COOP

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS) && __cccl_ptx_isa >= 800

#endif // _CUDA___COOP___SELECT_ENVIRONMENT_H
