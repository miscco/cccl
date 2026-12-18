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
#  include <cuda/__memory/__max_memory_access_width.h>
#  include <cuda/__memory/__vectorized_storage.h>
#  include <cuda/__memory/is_aligned.h>
#  include <cuda/__memory/is_valid_alignment.h>
#  include <cuda/__type_traits/is_trivially_copyable.h>
#  include <cuda/std/__algorithm/max.h>
#  include <cuda/std/__algorithm/min.h>
#  include <cuda/std/__cstddef/types.h>
#  include <cuda/std/__iterator/concepts.h>
#  include <cuda/std/__iterator/iterator_traits.h>
#  include <cuda/std/__memory/pointer_traits.h>
#  include <cuda/std/__type_traits/is_arithmetic.h>
#  include <cuda/std/__type_traits/is_one_of.h>
#  include <cuda/std/__type_traits/is_same.h>
#  include <cuda/std/__type_traits/is_volatile.h>
#  include <cuda/std/__type_traits/remove_cv.h>
#  include <cuda/std/__type_traits/remove_reference.h>

#  include <nv/target>

#  include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_COOP

//! @brief The tile is only known to be aligned to its items: the access reads or writes items and tests no alignment.
struct element_aligned_t
{
  static constexpr ::cuda::std::size_t __alignment = 0;
};

//! @brief The tile is aligned to the widest vectors of the access, see ``is_vector_aligned``: the access uses these
//! vectors and tests no alignment.
struct vector_aligned_t
{
  static constexpr ::cuda::std::size_t __alignment = ::cuda::__max_memory_access_width;
};

//! @brief The tile is aligned to ``_Alignment`` bytes: the access uses the widest vectors that this alignment allows
//! and tests no alignment.
template <::cuda::std::size_t _Alignment>
struct overaligned_t
{
  static constexpr ::cuda::std::size_t __alignment = _Alignment;
  static_assert(::cuda::__is_valid_alignment(_Alignment), "the alignment must be a power of two");
};

_CCCL_GLOBAL_CONSTANT element_aligned_t element_aligned{};
_CCCL_GLOBAL_CONSTANT vector_aligned_t vector_aligned{};
template <::cuda::std::size_t _Alignment>
_CCCL_GLOBAL_CONSTANT overaligned_t<_Alignment> overaligned{};

struct __automatic_alignment
{
  static constexpr ::cuda::std::size_t __alignment = vector_aligned_t::__alignment;
};

template <class _Tp>
inline constexpr bool __is_tile_alignment_v =
  ::cuda::std::__is_one_of_v<_Tp, __automatic_alignment, element_aligned_t, vector_aligned_t>;

template <::cuda::std::size_t _Alignment>
inline constexpr bool __is_tile_alignment_v<overaligned_t<_Alignment>> = true;

// Representation copies and built-in conversions can be batched. User-defined conversions must operate on the
// original objects: trivial copyability does not make an assignment between different types trivial.
template <class _To, class _From>
inline constexpr bool __tile_can_copy_v =
  !::cuda::std::is_volatile_v<_To> && !::cuda::std::is_volatile_v<_From> && ::cuda::is_trivially_copyable_v<_To>
  && ::cuda::is_trivially_copyable_v<_From>
  && (::cuda::std::is_same_v<_To, ::cuda::std::remove_cv_t<_From>>
      || (::cuda::std::is_arithmetic_v<_To> && ::cuda::std::is_arithmetic_v<_From>) );

// A single memcpy of unaligned items or padded structures can be split into byte or member accesses.
template <class _Tp>
inline constexpr bool __tile_copy_as_words_v = alignof(_Tp) < alignof(unsigned) || !::cuda::std::is_arithmetic_v<_Tp>;

// A width must divide a logical vector so that aligning the tile aligns every thread's accesses.
template <class _Tp,
          ::cuda::std::size_t _VecSize,
          ::cuda::std::size_t _Alignment,
          ::cuda::std::size_t _MaxMemoryAccessWidth>
[[nodiscard]] _CCCL_DEVICE_API _CCCL_CONSTEVAL ::cuda::std::size_t __tile_width_impl() noexcept
{
  using _Storage _CCCL_NODEBUG = ::cuda::__as_vectorized_storage_t<_Tp, _VecSize, _MaxMemoryAccessWidth>;
  constexpr auto __width       = (::cuda::std::min) (_Alignment, _Storage::__alignment);
  constexpr auto __min_width   = (::cuda::std::max) (::cuda::std::size_t{4}, 2 * alignof(_Tp));
  return __width >= __min_width ? __width : 0;
}

template <class _It, ::cuda::std::size_t _VecSize, ::cuda::std::size_t _Alignment = vector_aligned_t::__alignment>
[[nodiscard]] _CCCL_DEVICE_API constexpr ::cuda::std::size_t __tile_width() noexcept
{
  if constexpr (::cuda::std::contiguous_iterator<_It>)
  {
    using _Element _CCCL_NODEBUG = ::cuda::std::remove_reference_t<::cuda::std::iter_reference_t<_It>>;
    using _Tp _CCCL_NODEBUG      = ::cuda::std::remove_cv_t<_Element>;
    if constexpr (!::cuda::std::is_volatile_v<_Element> && ::cuda::is_trivially_copyable_v<_Tp>)
    {
      NV_IF_ELSE_TARGET(
        NV_PROVIDES_SM_100,
        (return ::cuda::__coop::__tile_width_impl<_Tp, _VecSize, _Alignment, ::cuda::__max_memory_access_width>();),
        (return ::cuda::__coop::__tile_width_impl<_Tp, _VecSize, _Alignment, 16>();))
    }
  }
  return 0;
}

//! @brief Whether @c __first is aligned to the widest vectors that the current target accesses in a tile of
//! @c __mapping. False if the tile is accessed item by item.
template <class _Index, ::cuda::std::size_t _Np, ::cuda::std::size_t _VecSize, class _It>
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE bool
is_vector_aligned(const __tile_mapping<_Index, _Np, _VecSize>&, _It __first) noexcept
{
  constexpr auto __width = ::cuda::__coop::__tile_width<_It, _VecSize>();

  if constexpr (__width != 0)
  {
    return ::cuda::is_aligned(::cuda::std::to_address(__first), __width);
  }
  else
  {
    return false;
  }
}

// Only automatic alignment may fall back to narrower vectors. All widths share the scalar tail.
template <::cuda::std::size_t _Width, class _Tp, class _Flag, class _Mapping, class _Prefix, class _Op>
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE bool
__tile_vectors(_Tp* __ptr, const _Mapping& __mapping, _Prefix __prefix, _Flag __flag, const _Op& __op)
{
  if constexpr (!_Op::template __can_copy<_Tp>)
  {
    return false;
  }
  else
  {
    if constexpr (::cuda::std::is_same_v<_Flag, __automatic_alignment>)
    {
      if (!::cuda::is_aligned(__ptr, _Width))
      {
        if constexpr (_Width / 2 >= 4 && _Width / 2 > alignof(_Tp))
        {
          return ::cuda::__coop::__tile_vectors<_Width / 2>(__ptr, __mapping, __prefix, __flag, __op);
        }
        return false;
      }
    }

    constexpr auto __vec_size = _Mapping::vector_size;
    _CCCL_PRAGMA_UNROLL_FULL()
    for (::cuda::std::size_t __i = 0; __i < _Mapping::items_per_thread; __i += __vec_size)
    {
      if (__mapping.__has_item(__i + __vec_size - 1, __prefix))
      {
        __op.template __vector<__vec_size>(__ptr, overaligned<_Width>, __i, __mapping.__vector_offset(__i));
      }
    }
    return true;
  }
}

// Visit complete vectors at the selected width, then handle the remaining items once for all widths.
template <class _It,
          class _Index,
          ::cuda::std::size_t _Np,
          ::cuda::std::size_t _VecSize,
          class _Prefix,
          class _Flag,
          class _Op>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void __tile_dispatch(
  _It& __first, const __tile_mapping<_Index, _Np, _VecSize>& __mapping, _Prefix __prefix, _Flag __flag, const _Op& __op)
{
  constexpr auto __width = ::cuda::__coop::__tile_width<_It, _VecSize, _Flag::__alignment>();

  bool __used_vectors = false; // NOLINT(misc-const-correctness)

  if constexpr (__width != 0)
  {
    __used_vectors =
      ::cuda::__coop::__tile_vectors<__width>(::cuda::std::to_address(__first), __mapping, __prefix, __flag, __op);

    // Local items are ordered, so the last item tells us whether the thread is done.
    if (__used_vectors && __mapping.__has_item(_Np - 1, __prefix))
    {
      return;
    }
  }

  _CCCL_PRAGMA_UNROLL_FULL()
  for (::cuda::std::size_t __i = 0; __i < _Np; __i += _VecSize)
  {
    if (__used_vectors && __mapping.__has_item(__i + _VecSize - 1, __prefix))
    {
      continue;
    }

    const auto __offset = __mapping.__vector_offset(__i);
    _CCCL_PRAGMA_UNROLL_FULL()
    for (::cuda::std::size_t __j = 0; __j < _VecSize; ++__j)
    {
      __op.__item(__first, __i + __j, __offset + __j, __mapping.__has_item(__i + __j, __prefix));
    }
  }
}

_CCCL_END_NAMESPACE_CUDA_COOP

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS)

#endif // _CUDA___COOP_TILE_COMMON_H
