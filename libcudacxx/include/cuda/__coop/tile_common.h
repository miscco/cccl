//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___COOP_TILE_COMMON_H
#define _CUDA___COOP_TILE_COMMON_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#if _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS)

#  include <cuda/__coop/tile_mapping.h>
#  include <cuda/__coop/tile_origin.h> // IWYU pragma: export
#  include <cuda/__coop/transfer_env.h> // IWYU pragma: export
#  include <cuda/__memory/__max_memory_access_width.h>
#  include <cuda/__memory/__vectorized_storage.h>
#  include <cuda/__type_traits/is_trivially_copyable.h>
#  include <cuda/__type_traits/is_vector_type.h>
#  include <cuda/std/__algorithm/min.h>
#  include <cuda/std/__cstddef/types.h>
#  include <cuda/std/__iterator/concepts.h>
#  include <cuda/std/__iterator/incrementable_traits.h>
#  include <cuda/std/__iterator/iterator_traits.h>
#  include <cuda/std/__memory/pointer_traits.h>
#  include <cuda/std/__type_traits/is_arithmetic.h>
#  include <cuda/std/__type_traits/is_same.h>
#  include <cuda/std/__type_traits/is_trivially_assignable.h>
#  include <cuda/std/__type_traits/is_volatile.h>
#  include <cuda/std/__type_traits/remove_cv.h>
#  include <cuda/std/__type_traits/remove_reference.h>
#  include <cuda/std/cstdint>

#  include <nv/target>

#  include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_COOP

//! @brief Selects the same subscript overload as @c __iter_can_subscript.
template <class _It>
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE ::cuda::std::iter_reference_t<_It>
__tile_subscript(const _It& __first, ::cuda::std::size_t __offset)
{
  const auto __index = static_cast<::cuda::std::iter_difference_t<_It>>(__offset);
  return __first[__index];
}

// A mutable source can select a user-defined assignment even for a trivially copyable type.
// CUDA extended floating-point vectors support representation copies despite their nontrivial assignment.
template <class _To, class _From>
inline constexpr bool __tile_can_copy_v =
  !::cuda::std::is_volatile_v<_To> && !::cuda::std::is_volatile_v<_From> && ::cuda::is_trivially_copyable_v<_To>
  && ::cuda::is_trivially_copyable_v<_From>
  && (::cuda::is_extended_fp_vector_type_v<_To> || ::cuda::std::is_trivially_assignable_v<_To&, _From&>)
  && (::cuda::std::is_same_v<_To, ::cuda::std::remove_cv_t<_From>>
      || (::cuda::std::is_arithmetic_v<_To> && ::cuda::std::is_arithmetic_v<_From>) );

// A single memcpy of unaligned items or padded structures can be split into byte or member accesses.
template <class _Tp>
inline constexpr bool __tile_copy_as_words_v = alignof(_Tp) < alignof(unsigned) || !::cuda::std::is_arithmetic_v<_Tp>;

//! @brief Only sm_100 and newer can use 32-byte accesses.
[[nodiscard]] _CCCL_DEVICE_API _CCCL_CONSTEVAL ::cuda::std::size_t __tile_max_width() noexcept
{
  NV_IF_ELSE_TARGET(NV_PROVIDES_SM_100, (return ::cuda::__max_memory_access_width;), (return 16;))
}

// A vector must be at least one word wide and wider than a naturally aligned item access.
template <class _Tp, ::cuda::std::size_t _Width>
inline constexpr bool __tile_vector_width_v = _Width >= sizeof(unsigned) && _Width > alignof(_Tp);

template <class _It, ::cuda::std::size_t _VecSize, ::cuda::std::size_t _MaxWidth = ::cuda::__max_memory_access_width>
[[nodiscard]] _CCCL_DEVICE_API constexpr ::cuda::std::size_t __tile_width() noexcept
{
  if constexpr (::cuda::std::contiguous_iterator<_It>)
  {
    using _Element _CCCL_NODEBUG = ::cuda::std::remove_reference_t<::cuda::std::iter_reference_t<_It>>;
    using _Tp _CCCL_NODEBUG      = ::cuda::std::remove_cv_t<_Element>;
    if constexpr (!::cuda::std::is_volatile_v<_Element> && ::cuda::is_trivially_copyable_v<_Tp>)
    {
      // The storage alignment divides the run size, so it holds for every thread.
      using _Storage _CCCL_NODEBUG =
        ::cuda::__as_vectorized_storage_t<_Tp, _VecSize, ::cuda::__coop::__tile_max_width()>;
      constexpr auto __width = (::cuda::std::min) (_MaxWidth, _Storage::__alignment);
      return __tile_vector_width_v<_Tp, __width> ? __width : 0;
    }
  }
  return 0;
}

//! @brief Whether the vectors of a tile are aligned to @c _Width bytes, where @c __ptr holds the item at
//! @c __position. Unsigned arithmetic keeps the low bits of a tile start in front of @c __ptr. The guaranteed
//! alignment of @c __ptr is not tested.
template <::cuda::std::size_t _Width, ::cuda::std::size_t _Guaranteed, class _Tp>
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE bool
__tile_is_aligned(_Tp* __ptr, ::cuda::std::size_t __position) noexcept
{
  const auto __address =
    _Width <= _Guaranteed ? ::cuda::std::uintptr_t{0} : reinterpret_cast<::cuda::std::uintptr_t>(__ptr);
  return (__address - (__position * sizeof(_Tp))) % _Width == 0;
}

// Widths above the guaranteed alignment fall back to narrower vectors at runtime. All widths share the scalar tail.
template <class _Options, ::cuda::std::size_t _Width, class _Tp, class _Mapping, class _Valid, class _Op>
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE bool
__tile_vectors(_Tp* __ptr, ::cuda::std::size_t __position, const _Mapping& __mapping, _Valid __valid, const _Op& __op)
{
  if (!::cuda::__coop::__tile_is_aligned<_Width, _Options::__alignment>(__ptr, __position))
  {
    if constexpr (__tile_vector_width_v<_Tp, _Width / 2>)
    {
      return ::cuda::__coop::__tile_vectors<_Options, _Width / 2>(__ptr, __position, __mapping, __valid, __op);
    }
    return false;
  }

  constexpr auto __vec_size = _Mapping::vector_size;
  _CCCL_PRAGMA_UNROLL_FULL()
  for (::cuda::std::size_t __i = 0; __i < _Mapping::items_per_thread; __i += __vec_size)
  {
    if (__mapping.__has_items(__i, __i + __vec_size - 1, __valid))
    {
      __op.template __vector<_Options, __vec_size, _Width>(__ptr, __i, __mapping.__vector_offset(__i) - __position);
    }
  }
  return true;
}

// Visit complete vectors at the selected width, then handle the remaining items once for all widths. The members of
// @c __op take the options of the transfer as their first template argument. @c __first holds the item at
// @c __position. The offset of an invalid item may wrap, but it is never used. A load passes its fill value on to
// @c __item.
template <class _Options, class _It, class _Mapping, class _Valid, class _Op, class... _Fill>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void __tile_transfer(
  _It& __first,
  ::cuda::std::size_t __position,
  const _Mapping& __mapping,
  _Valid __valid,
  const _Op& __op,
  const _Fill&... __fill)
{
  constexpr auto _Np      = _Mapping::items_per_thread;
  constexpr auto _VecSize = _Mapping::vector_size;
  constexpr auto __width  = ::cuda::__coop::__tile_width<_It, _VecSize, _Options::__max_width>();

  bool __used_vectors = false; // NOLINT(misc-const-correctness)

  if constexpr (__width != 0)
  {
    using _Element _CCCL_NODEBUG = ::cuda::std::remove_reference_t<::cuda::std::iter_reference_t<_It>>;
    if constexpr (_Op::template __can_copy<_Element>)
    {
      __used_vectors = ::cuda::__coop::__tile_vectors<_Options, __width>(
        ::cuda::std::to_address(__first), __position, __mapping, __valid, __op);
    }

    // Local items are ordered, so the endpoints tell us whether the thread is done.
    if (__used_vectors && __mapping.__has_items(0, _Np - 1, __valid))
    {
      return;
    }

    if constexpr (_VecSize < _Np && ::cuda::std::is_same_v<_Valid, decltype(__mapping.size())>
                  && _Op::template __keeps_invalid_items<_Fill...>)
    {
      if (__used_vectors)
      { // The valid prefix ends within at most one vector of the tile: only its thread has items left.
        constexpr auto __v   = static_cast<_Valid>(_VecSize);
        const _Valid __tail  = __valid % __v;
        const _Valid __start = __valid - __tail;

        _CCCL_PRAGMA_UNROLL_FULL()
        for (::cuda::std::size_t __j = 0; __j + 1 < _VecSize; ++__j)
        {
          if (__tail <= static_cast<_Valid>(__j))
          {
            return;
          }

          _CCCL_PRAGMA_UNROLL_FULL()
          for (::cuda::std::size_t __i = 0; __i < _Np; __i += _VecSize)
          {
            __op.template __item<_Options>(
              __first,
              __i + __j,
              __mapping.__vector_offset(__i) - __position + __j,
              __mapping.index(__i) == __start,
              __fill...);
          }
        }
        return;
      }
    }
  }

  _CCCL_PRAGMA_UNROLL_FULL()
  for (::cuda::std::size_t __i = 0; __i < _Np; __i += _VecSize)
  {
    if (__used_vectors && __mapping.__has_items(__i, __i + _VecSize - 1, __valid))
    {
      continue;
    }

    const auto __offset = __mapping.__vector_offset(__i) - __position;
    _CCCL_PRAGMA_UNROLL_FULL()
    for (::cuda::std::size_t __j = 0; __j < _VecSize; ++__j)
    {
      __op.template __item<_Options>(
        __first, __i + __j, __offset + __j, __mapping.__has_item(__i + __j, __valid), __fill...);
    }
  }
}

//! @brief Transfers the items of the calling thread within @c __bounds with the settings of @c _Options.
template <class _Options, class _It, class _Mapping, class _Bounds, class _Op, class... _Fill>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void
__tile_dispatch(_It& __first, const _Mapping& __mapping, _Bounds __bounds, const _Op& __op, const _Fill&... __fill)
{
  ::cuda::__coop::__tile_transfer<_Options>(__first, 0, __mapping, __mapping.__valid_part(__bounds), __op, __fill...);
}

template <class _Options, class _It, class _Mapping, class _Bounds, class _Op, class... _Fill>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void __tile_dispatch(
  tile_origin_t<_It>& __origin, const _Mapping& __mapping, _Bounds __bounds, const _Op& __op, const _Fill&... __fill)
{
  using _Valid _CCCL_NODEBUG = decltype(__mapping.__valid_part(__bounds));
  const __tile_from<_Valid> __valid{__origin.__position_, __mapping.__valid_part(__bounds)};
  ::cuda::__coop::__tile_transfer<_Options>(
    __origin.__first_, __origin.__position_, __mapping, __valid, __op, __fill...);
}

template <::cuda::std::size_t _VecSize, class _It>
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE bool
__is_vector_aligned(_It& __first, ::cuda::std::size_t __position) noexcept
{
  constexpr auto __width = ::cuda::__coop::__tile_width<_It, _VecSize>();
  if constexpr (__width != 0)
  {
    return ::cuda::__coop::__tile_is_aligned<__width, 1>(::cuda::std::to_address(__first), __position);
  }
  else
  {
    return false;
  }
}

//! @brief Whether the tile is aligned to its widest eligible access. False for item-by-item access.
template <class _Index, ::cuda::std::size_t _Np, ::cuda::std::size_t _VecSize, class _It>
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE bool
is_vector_aligned(const __tile_mapping<_Index, _Np, _VecSize>&, _It __first) noexcept
{
  return ::cuda::__coop::__is_vector_aligned<_VecSize>(__first, 0);
}

//! @brief Whether the vectors of a tile with a shifted origin are aligned to its widest eligible access.
template <class _Index, ::cuda::std::size_t _Np, ::cuda::std::size_t _VecSize, class _It>
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE bool
is_vector_aligned(const __tile_mapping<_Index, _Np, _VecSize>&, tile_origin_t<_It> __origin) noexcept
{
  return ::cuda::__coop::__is_vector_aligned<_VecSize>(__origin.__first_, __origin.__position_);
}

_CCCL_END_NAMESPACE_CUDA_COOP

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS)

#endif // _CUDA___COOP_TILE_COMMON_H
