//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___COOP_LOAD_H
#define _CUDA___COOP_LOAD_H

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
#  include <cuda/__memory/__vectorized_storage.h>
#  include <cuda/std/__concepts/concept_macros.h>
#  include <cuda/std/__cstddef/types.h>
#  include <cuda/std/__cstring/memcpy.h>
#  include <cuda/std/__execution/env.h>
#  include <cuda/std/__iterator/concepts.h>
#  include <cuda/std/__iterator/iterator_traits.h>
#  include <cuda/std/__memory/assume_aligned.h>
#  include <cuda/std/__type_traits/conditional.h>
#  include <cuda/std/__type_traits/is_arithmetic.h>
#  include <cuda/std/__type_traits/is_assignable.h>
#  include <cuda/std/__type_traits/is_same.h>
#  include <cuda/std/__type_traits/remove_cv.h>
#  include <cuda/std/__utility/forward.h>

#  include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_COOP

struct __keep_item
{};

// An environment in place of a fill value selects the overload that preserves invalid items.
template <class _Fill, class _Tp>
inline constexpr bool __is_tile_fill_v =
  !__is_transfer_env_v<_Fill> && ::cuda::std::is_assignable_v<_Tp&, const _Fill&>;

template <class _Tp>
inline constexpr bool __is_tile_fill_v<__keep_item, _Tp> = true;

// Words as wide as the alignment of the items, at least 4 and at most 8 bytes, keep the padding of an item within the
// words of its members.
template <class _Tp>
using __tile_word_t _CCCL_NODEBUG =
  ::cuda::std::conditional_t<(alignof(_Tp) < alignof(unsigned long long)), unsigned, unsigned long long>;

// NVCC can narrow the vector loads of class types that span several words to loads of their members, unless the vector
// is loaded and copied as whole words and its items are assigned one by one. That reads items through the type of the
// words, which a compiler with type-based alias analysis does not allow.
template <class _Tp>
inline constexpr bool __tile_copy_as_items_v =
  !_CCCL_CUDA_COMPILER(CLANG) && !::cuda::std::is_arithmetic_v<_Tp> && sizeof(__tile_word_t<_Tp>) < sizeof(_Tp);

template <class _Tp, ::cuda::std::size_t _Np>
struct __tile_load
{
  _Tp (&__dst_)[_Np];

  template <class _Input>
  static constexpr bool __can_copy = __tile_can_copy_v<_Tp, _Input>;

  // An item outside the bounds takes no assignment
  template <class... _Fill>
  static constexpr bool __keeps_invalid_items = (::cuda::std::is_same_v<_Fill, __keep_item> && ...);

  template <class _InputIt, class _Fill>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void __item(
    _InputIt& __src, ::cuda::std::size_t __i, ::cuda::std::size_t __offset, bool __valid, const _Fill& __fill) const
  {
    if (__valid)
    {
      __dst_[__i] = ::cuda::__coop::__tile_subscript(__src, __offset);
    }
    else if constexpr (!::cuda::std::is_same_v<_Fill, __keep_item>)
    {
      __dst_[__i] = __fill;
    }
  }

  template <::cuda::std::size_t _VecSize, ::cuda::std::size_t _Width, class _Element>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void
  __vector(_Element* __src, ::cuda::std::size_t __i, ::cuda::std::size_t __offset) const
  {
    using _Input _CCCL_NODEBUG = ::cuda::std::remove_cv_t<_Element>;
    constexpr auto __bytes     = _VecSize * sizeof(_Input);
    const auto* __ptr          = ::cuda::std::assume_aligned<_Width>(__src + __offset);

    if constexpr (::cuda::std::is_same_v<_Input, _Tp> && __tile_copy_as_items_v<_Tp>)
    { // Load whole words: a memcpy of the vector is narrowed as well.
      constexpr auto __num_words = __bytes / sizeof(__tile_word_t<_Tp>);
      using _Words _CCCL_NODEBUG = ::cuda::__as_vectorized_storage_t<__tile_word_t<_Tp>, __num_words, _Width>;

      const _Words __loaded = *reinterpret_cast<const _Words*>(__ptr);

      _Words __words;
      _CCCL_PRAGMA_UNROLL_FULL()
      for (::cuda::std::size_t __j = 0; __j < __num_words; ++__j)
      {
        __words.data()[__j] = __loaded.data()[__j];
      }

      _CCCL_PRAGMA_UNROLL_FULL()
      for (::cuda::std::size_t __j = 0; __j < _VecSize; ++__j)
      {
        __dst_[__i + __j] = __words.template __alias<_Element>(__j);
      }
    }
    else if constexpr (::cuda::std::is_same_v<_Input, _Tp>)
    { // Copy the representation directly, including for types without a default constructor.
      // Use a single word for an eight-byte arithmetic load. Otherwise NVCC can merge the vector and
      // scalar paths into scalar loads when the kernel also handles a partial tile.
      using _Word _CCCL_NODEBUG =
        ::cuda::std::conditional_t<(_Width == sizeof(unsigned long long) && !__tile_copy_as_words_v<_Tp>),
                                   unsigned long long,
                                   unsigned>;

      alignas(_Width) _Word __buffer[__bytes / sizeof(_Word)];
      ::cuda::std::memcpy(__buffer, __ptr, __bytes);

      if constexpr (!__tile_copy_as_words_v<_Tp>)
      {
        ::cuda::std::memcpy(__dst_ + __i, __buffer, __bytes);
      }
      else
      {
        _CCCL_PRAGMA_UNROLL_FULL()
        for (::cuda::std::size_t __j = 0; __j < __bytes / sizeof(_Word); ++__j)
        {
          const _Word __word = __buffer[__j];
          ::cuda::std::memcpy(
            reinterpret_cast<unsigned char*>(__dst_ + __i) + (__j * sizeof(_Word)), &__word, sizeof(_Word));
        }
      }
    }
    else
    { // Only arithmetic items reach this path.
      alignas(_Width) _Input __items[_VecSize];
      ::cuda::std::memcpy(__items, __ptr, __bytes);

      _CCCL_PRAGMA_UNROLL_FULL()
      for (::cuda::std::size_t __j = 0; __j < _VecSize; ++__j)
      {
        __dst_[__i + __j] = __items[__j];
      }
    }
  }
};

template <class _InputIt, class _Tp>
_CCCL_CONCEPT __tile_loadable = _CCCL_REQUIRES_EXPR((_InputIt, _Tp))(
  requires(::cuda::std::__iter_can_subscript<__tile_iterator_t<_InputIt>>),
  requires(::cuda::std::is_assignable_v<_Tp&, ::cuda::std::iter_reference_t<__tile_iterator_t<_InputIt>>>));

//! @brief Loads the items owned by the calling thread under @c __mapping that lie within @c __bounds, and assigns
//! @c __fill to its other items. @c __bounds is @c full_tile, @c partial_tile(n), or @c partial_tile(first, last).
//! The alignment guarantee and access width of an optional environment control the memory accesses. The default
//! tests alignment at runtime.
//! The items are read as @c __src[position] and must be assignable to the items of @c __dst.
_CCCL_TEMPLATE(
  class _Index,
  ::cuda::std::size_t _Np,
  ::cuda::std::size_t _VecSize,
  class _InputIt,
  class _Tp,
  class _Bounds,
  class _Fill,
  class _Env = ::cuda::std::execution::env<>)
_CCCL_REQUIRES(__is_tile_bounds_v<_Bounds> _CCCL_AND __is_tile_fill_v<_Fill, _Tp> _CCCL_AND
                 __is_transfer_env_v<_Env> _CCCL_AND __tile_loadable<_InputIt, _Tp>)
_CCCL_DEVICE_API _CCCL_FORCEINLINE void
load(const __tile_mapping<_Index, _Np, _VecSize>& __mapping,
     _InputIt __src,
     _Tp (&__dst)[_Np],
     _Bounds __bounds,
     const _Fill& __fill,
     const _Env& = {})
{
  ::cuda::__coop::__tile_dispatch<__transfer_options<_Env>>(
    __src, __mapping, __bounds, __tile_load<_Tp, _Np>{__dst}, __fill);
}

//! @brief Loads the items within @c __bounds. The other items of the calling thread keep their values.
_CCCL_TEMPLATE(class _Index,
               ::cuda::std::size_t _Np,
               ::cuda::std::size_t _VecSize,
               class _InputIt,
               class _Tp,
               class _Bounds,
               class _Env = ::cuda::std::execution::env<>)
_CCCL_REQUIRES(__is_tile_bounds_v<_Bounds> _CCCL_AND __is_transfer_env_v<_Env> _CCCL_AND __tile_loadable<_InputIt, _Tp>)
_CCCL_DEVICE_API _CCCL_FORCEINLINE void
load(const __tile_mapping<_Index, _Np, _VecSize>& __mapping,
     _InputIt __src,
     _Tp (&__dst)[_Np],
     _Bounds __bounds,
     const _Env& = {})
{
  ::cuda::__coop::__tile_dispatch<__transfer_options<_Env>>(
    __src, __mapping, __bounds, __tile_load<_Tp, _Np>{__dst}, __keep_item{});
}

//! @brief Loads a full tile.
_CCCL_TEMPLATE(class _Index,
               ::cuda::std::size_t _Np,
               ::cuda::std::size_t _VecSize,
               class _InputIt,
               class _Tp,
               class _Env = ::cuda::std::execution::env<>)
_CCCL_REQUIRES(__is_transfer_env_v<_Env> _CCCL_AND __tile_loadable<_InputIt, _Tp>)
_CCCL_DEVICE_API _CCCL_FORCEINLINE void
load(const __tile_mapping<_Index, _Np, _VecSize>& __mapping, _InputIt __src, _Tp (&__dst)[_Np], const _Env& = {})
{
  ::cuda::__coop::__tile_dispatch<__transfer_options<_Env>>(
    __src, __mapping, full_tile, __tile_load<_Tp, _Np>{__dst}, __keep_item{});
}

//! @brief Loads a tile in the given arrangement, deducing the mapping from the group and the local array.
//! The arrangement follows the group, source and destination. Each thread assigns its items from @c __src without
//! synchronizing. Bounds, fill and environment are the same as for the overloads taking a mapping.
_CCCL_TEMPLATE(class _Group, class _InputIt, class _Tp, ::cuda::std::size_t _Np, class _Arrangement, class... _Args)
_CCCL_REQUIRES(group<_Group> _CCCL_AND __is_tile_arrangement_v<_Arrangement>)
_CCCL_DEVICE_API _CCCL_FORCEINLINE auto
load(const _Group& __group, _InputIt&& __src, _Tp (&__dst)[_Np], _Arrangement __arrangement, _Args&&... __args)
  -> decltype(::cuda::__coop::load(
    ::cuda::__coop::make_tile_mapping<_Np>(__group, __arrangement),
    ::cuda::std::forward<_InputIt>(__src),
    __dst,
    ::cuda::std::forward<_Args>(__args)...))
{
  ::cuda::__coop::load(
    ::cuda::__coop::make_tile_mapping<_Np>(__group, __arrangement),
    ::cuda::std::forward<_InputIt>(__src),
    __dst,
    ::cuda::std::forward<_Args>(__args)...);
}

//! @brief Loads a blocked tile, deducing the items per thread from the local array.
//! Bounds, fill and environment are the same as for the overloads taking an explicit arrangement.
_CCCL_TEMPLATE(class _Group, class _InputIt, class _Tp, ::cuda::std::size_t _Np, class... _Args)
_CCCL_REQUIRES(group<_Group>)
_CCCL_DEVICE_API _CCCL_FORCEINLINE auto
load(const _Group& __group, _InputIt&& __src, _Tp (&__dst)[_Np], _Args&&... __args) -> decltype(::cuda::__coop::load(
  ::cuda::__coop::make_tile_mapping<_Np>(__group),
  ::cuda::std::forward<_InputIt>(__src),
  __dst,
  ::cuda::std::forward<_Args>(__args)...))
{
  ::cuda::__coop::load(
    ::cuda::__coop::make_tile_mapping<_Np>(__group),
    ::cuda::std::forward<_InputIt>(__src),
    __dst,
    ::cuda::std::forward<_Args>(__args)...);
}

_CCCL_END_NAMESPACE_CUDA_COOP

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS)

#endif // _CUDA___COOP_LOAD_H
