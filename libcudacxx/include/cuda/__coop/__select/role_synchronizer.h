//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___COOP___SELECT_ROLE_SYNCHRONIZER_H
#define _CUDA___COOP___SELECT_ROLE_SYNCHRONIZER_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#if _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS) && __cccl_ptx_isa >= 800

#  include <cuda/__coop/__group/synchronizer/arrival_token.h>
#  include <cuda/__coop/__select/tuning.h>
#  include <cuda/__fwd/hierarchy.h>
#  include <cuda/std/__cstddef/types.h>
#  include <cuda/std/__fwd/span.h>
#  include <cuda/std/__type_traits/is_same.h>
#  include <cuda/std/__type_traits/type_identity.h>
#  include <cuda/std/cstdint>

#  include <cuda/std/__cccl/prologue.h>

// The synchronizer of the groups that the roles of a block of the cooperative select and partition are.

_CCCL_BEGIN_NAMESPACE_CUDA_COOP

namespace __select
{
//! @brief Synchronizes the group of a role with @c _ThreadCount threads: a single warp as a warp, more warps through
//! the named barrier @c _BarrierId of the block.
template <int _BarrierId, ::cuda::std::size_t _ThreadCount>
struct __role_group_synchronizer_instance
{
  using arrival_token _CCCL_NODEBUG = ::cuda::__coop::disabled_arrival_token;

  ::cuda::std::uint32_t __thread_count_;

  [[nodiscard]] _CCCL_DEVICE_API static constexpr bool provides_arrive_wait()
  {
    return false;
  }

  [[nodiscard]] _CCCL_DEVICE_API static constexpr bool provides_specialization()
  {
    return _ThreadCount == ::cuda::std::dynamic_extent;
  }

  //! @brief The instance of a group whose number of warps @c _MappingResult knows.
  template <class _MappingResult>
  [[nodiscard]] _CCCL_DEVICE_API constexpr auto specialize(::cuda::std::type_identity<_MappingResult>) const
  {
    constexpr auto __warps = _MappingResult::static_unit_count();
    if constexpr (_ThreadCount == ::cuda::std::dynamic_extent && __warps != ::cuda::std::dynamic_extent)
    {
      return __role_group_synchronizer_instance<_BarrierId, __warps * __warp_size>{__thread_count_};
    }
    else
    {
      return *this;
    }
  }

  template <class _Hierarchy>
  _CCCL_DEVICE_API void do_sync(const _Hierarchy&) const
  {
    if constexpr (_ThreadCount == __warp_size)
    {
      ::__syncwarp();
    }
    else if constexpr (_ThreadCount != ::cuda::std::dynamic_extent)
    {
      ::__barrier_sync_count(_BarrierId, static_cast<unsigned int>(_ThreadCount));
    }
    else if (__thread_count_ == __warp_size)
    {
      ::__syncwarp();
    }
    else
    {
      ::__barrier_sync_count(_BarrierId, __thread_count_);
    }
  }

  //! @brief The aligned barrier instruction needs the whole block, so a group cannot use it.
  template <class _Hierarchy>
  _CCCL_DEVICE_API void do_sync_aligned(const _Hierarchy& __hier) const
  {
    do_sync(__hier);
  }

  template <class _MappingResult, class _Hierarchy>
  _CCCL_DEVICE_API void deinit(const _MappingResult&, const _Hierarchy&)
  {}
};

//! @brief Whether at most one group of @c _MappingResult can have more than one warp.
template <class _MappingResult>
[[nodiscard]] _CCCL_DEVICE_API _CCCL_CONSTEVAL bool __has_one_group_of_warps()
{
  constexpr auto __group_count = _MappingResult::static_group_count();
  if constexpr (__group_count == ::cuda::std::dynamic_extent)
  {
    return false;
  }
  else
  {
    ::cuda::std::size_t __groups = 0;
    for (::cuda::std::size_t __i = 0; __i < __group_count; ++__i)
    {
      __groups += _MappingResult::static_unit_count(__i) > 1;
    }
    return __groups <= 1;
  }
}

//! @brief The synchronizer of the groups of the roles of a block. A role of one warp synchronizes as a warp. The role
//! of more warps, of which there is at most one, takes the named barrier @c _BarrierId of the block.
template <int _BarrierId>
struct __role_group_synchronizer
{
  static_assert(_BarrierId > 0 && _BarrierId < 16, "A block has the named barriers 1 to 15, barrier 0 is its own");

  template <class _Unit, class _ParentGroup, class _MappingResult>
  [[nodiscard]] _CCCL_DEVICE_API auto
  make_instance(const _Unit&, const _ParentGroup&, const _MappingResult& __mapping_result) const
  {
    static_assert(::cuda::std::is_same_v<_Unit, ::cuda::warp_level>
                    && ::cuda::std::is_same_v<typename _ParentGroup::boundary_level, ::cuda::block_level>,
                  "The roles are groups of warps of a block");
    static_assert(::cuda::__coop::__select::__has_one_group_of_warps<_MappingResult>(),
                  "The roles share one named barrier, so only one of them can have more than one warp");

    constexpr auto __warps = _MappingResult::static_unit_count();
    constexpr auto __threads =
      __warps == ::cuda::std::dynamic_extent ? ::cuda::std::dynamic_extent : __warps * __warp_size;
    return __role_group_synchronizer_instance<_BarrierId, __threads>{
      __mapping_result.is_valid() ? __mapping_result.unit_count() * __warp_size : 0u};
  }
};

//! @brief The synchronizer of the role groups unless the environment has another: the compute warps take the named
//! barrier 1 of the block.
using __default_role_synchronizer _CCCL_NODEBUG = __role_group_synchronizer<1>;
} // namespace __select

_CCCL_END_NAMESPACE_CUDA_COOP

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS) && __cccl_ptx_isa >= 800

#endif // _CUDA___COOP___SELECT_ROLE_SYNCHRONIZER_H
