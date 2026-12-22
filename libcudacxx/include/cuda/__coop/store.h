//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___COOP_STORE_H
#define _CUDA___COOP_STORE_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#if _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS)

#  include <cuda/__coop/__group/concepts.h>
#  include <cuda/__coop/tile_common.h> // IWYU pragma: export
#  include <cuda/__coop/tile_mapping.h> // IWYU pragma: export
#  include <cuda/std/__concepts/concept_macros.h>
#  include <cuda/std/__cstddef/types.h>
#  include <cuda/std/__cstring/memcpy.h>
#  include <cuda/std/__execution/env.h>
#  include <cuda/std/__iterator/concepts.h>
#  include <cuda/std/__iterator/iterator_traits.h>
#  include <cuda/std/__memory/assume_aligned.h>
#  include <cuda/std/__type_traits/is_assignable.h>
#  include <cuda/std/__type_traits/is_same.h>
#  include <cuda/std/__utility/forward.h>

#  include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_COOP

template <class _Tp, ::cuda::std::size_t _Np>
struct __tile_store
{
  const _Tp (&__src_)[_Np];

  template <class _Output>
  static constexpr bool __can_copy = __tile_can_copy_v<_Output, const _Tp>;

  template <class...>
  static constexpr bool __keeps_invalid_items = true;

  template <class _Options, class _OutputIt>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void
  __item(_OutputIt& __dst, ::cuda::std::size_t __i, ::cuda::std::size_t __offset, bool __valid) const
  {
    if (__valid)
    {
      ::cuda::__coop::__tile_subscript(__dst, __offset) = __src_[__i];
    }
  }

  template <class _Options, ::cuda::std::size_t _VecSize, ::cuda::std::size_t _Width, class _Output>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void
  __vector(_Output* __dst, ::cuda::std::size_t __i, ::cuda::std::size_t __offset) const
  {
    constexpr auto __bytes = _VecSize * sizeof(_Output);
    auto* const __ptr      = ::cuda::std::assume_aligned<_Width>(__dst + __offset);

    if constexpr (::cuda::std::is_same_v<_Output, _Tp>)
    {
      alignas(_Width) unsigned __buffer[__bytes / sizeof(unsigned)];

      if constexpr (!__tile_copy_as_words_v<_Tp>)
      {
        ::cuda::std::memcpy(__buffer, __src_ + __i, __bytes);
      }
      else
      {
        _CCCL_PRAGMA_UNROLL_FULL()
        for (::cuda::std::size_t __j = 0; __j < __bytes / sizeof(unsigned); ++__j)
        {
          unsigned __word;

          ::cuda::std::memcpy(
            &__word, reinterpret_cast<const unsigned char*>(__src_ + __i) + (__j * sizeof(unsigned)), sizeof(unsigned));
          __buffer[__j] = __word;
        }
      }

      ::cuda::std::memcpy(__ptr, __buffer, __bytes);
    }
    else
    { // Only arithmetic items reach this path.
      alignas(_Width) _Output __items[_VecSize];
      _CCCL_PRAGMA_UNROLL_FULL()
      for (::cuda::std::size_t __j = 0; __j < _VecSize; ++__j)
      {
        __items[__j] = __src_[__i + __j];
      }

      ::cuda::std::memcpy(__ptr, __items, __bytes);
    }
  }
};

template <class _OutputIt, class _Tp>
_CCCL_CONCEPT __tile_storable = _CCCL_REQUIRES_EXPR((_OutputIt, _Tp))(
  requires(::cuda::std::__iter_can_subscript<__tile_iterator_t<_OutputIt>>),
  requires(::cuda::std::is_assignable_v<::cuda::std::iter_reference_t<__tile_iterator_t<_OutputIt>>, const _Tp&>));

//! @brief Stores the items owned by the calling thread under @c __mapping that lie within @c __bounds, which is
//! @c full_tile, @c partial_tile(n), or @c partial_tile(first, last).
//! The alignment guarantee and access width of an optional environment control the memory accesses. The default
//! tests alignment at runtime.
//! The items of @c __src must be assignable to @c __dst[position].
_CCCL_TEMPLATE(class _Index,
               ::cuda::std::size_t _Np,
               ::cuda::std::size_t _VecSize,
               class _OutputIt,
               class _Tp,
               class _Bounds,
               class _Env = ::cuda::std::execution::env<>)
_CCCL_REQUIRES(__is_tile_bounds_v<_Bounds> _CCCL_AND __is_transfer_env_v<_Env> _CCCL_AND __tile_storable<_OutputIt, _Tp>)
_CCCL_DEVICE_API _CCCL_FORCEINLINE void
store(const __tile_mapping<_Index, _Np, _VecSize>& __mapping,
      _OutputIt __dst,
      const _Tp (&__src)[_Np],
      _Bounds __bounds,
      const _Env& = {})
{
  ::cuda::__coop::__tile_dispatch<__transfer_options<_Env>>(__dst, __mapping, __bounds, __tile_store<_Tp, _Np>{__src});
}

//! @brief Stores a full tile.
_CCCL_TEMPLATE(class _Index,
               ::cuda::std::size_t _Np,
               ::cuda::std::size_t _VecSize,
               class _OutputIt,
               class _Tp,
               class _Env = ::cuda::std::execution::env<>)
_CCCL_REQUIRES(__is_transfer_env_v<_Env> _CCCL_AND __tile_storable<_OutputIt, _Tp>)
_CCCL_DEVICE_API _CCCL_FORCEINLINE void store(
  const __tile_mapping<_Index, _Np, _VecSize>& __mapping, _OutputIt __dst, const _Tp (&__src)[_Np], const _Env& = {})
{
  ::cuda::__coop::__tile_dispatch<__transfer_options<_Env>>(__dst, __mapping, full_tile, __tile_store<_Tp, _Np>{__src});
}

//! @brief Stores a tile in the given arrangement, deducing the mapping from the group and the local array.
//! The arrangement follows the group, source and destination. Each thread assigns its items to @c __dst without
//! synchronizing. Bounds and environment are the same as for the overloads taking a mapping.
_CCCL_TEMPLATE(class _Group, class _OutputIt, class _Tp, ::cuda::std::size_t _Np, class _Arrangement, class... _Args)
_CCCL_REQUIRES(group<_Group> _CCCL_AND __is_tile_arrangement_v<_Arrangement>)
_CCCL_DEVICE_API _CCCL_FORCEINLINE auto
store(const _Group& __group, _OutputIt&& __dst, const _Tp (&__src)[_Np], _Arrangement __arrangement, _Args&&... __args)
  -> decltype(::cuda::__coop::store(
    ::cuda::__coop::make_tile_mapping<_Np>(__group, __arrangement),
    ::cuda::std::forward<_OutputIt>(__dst),
    __src,
    ::cuda::std::forward<_Args>(__args)...))
{
  ::cuda::__coop::store(
    ::cuda::__coop::make_tile_mapping<_Np>(__group, __arrangement),
    ::cuda::std::forward<_OutputIt>(__dst),
    __src,
    ::cuda::std::forward<_Args>(__args)...);
}

//! @brief Stores a blocked tile, deducing the items per thread from the local array.
//! Bounds and environment are the same as for the overloads taking an explicit arrangement.
_CCCL_TEMPLATE(class _Group, class _OutputIt, class _Tp, ::cuda::std::size_t _Np, class... _Args)
_CCCL_REQUIRES(group<_Group>)
_CCCL_DEVICE_API _CCCL_FORCEINLINE auto
store(const _Group& __group, _OutputIt&& __dst, const _Tp (&__src)[_Np], _Args&&... __args)
  -> decltype(::cuda::__coop::store(
    ::cuda::__coop::make_tile_mapping<_Np>(__group),
    ::cuda::std::forward<_OutputIt>(__dst),
    __src,
    ::cuda::std::forward<_Args>(__args)...))
{
  ::cuda::__coop::store(
    ::cuda::__coop::make_tile_mapping<_Np>(__group),
    ::cuda::std::forward<_OutputIt>(__dst),
    __src,
    ::cuda::std::forward<_Args>(__args)...);
}

_CCCL_END_NAMESPACE_CUDA_COOP

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS)

#endif // _CUDA___COOP_STORE_H
