//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___COOP___SELECT_CLASSIFICATION_H
#define _CUDA___COOP___SELECT_CLASSIFICATION_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#if _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS)

#  include <cuda/__coop/__select/item_bits.h>
#  include <cuda/__coop/__select/scatter.h>
#  include <cuda/__coop/tile_mapping.h>
#  include <cuda/__warp/warp_shuffle.h>
#  include <cuda/std/cstdint>

#  include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_COOP

namespace __select
{
//! @brief Marks the values of the calling thread within @c __bounds that @c __pred selects, in a tile whose threads
//! own vectors of @c _VecSize items in turns.
template <int _VecSize, class _Group, class _Tp, int _Items, class _Pred>
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE __marks<_Items>
__mark(const _Group& __group, __bounds_t __bounds, _Tp (&__values)[_Items], _Pred& __pred)
{
  const auto __valid = ::cuda::__coop::__select::__valid_items(
    ::cuda::__coop::make_tile_mapping<_Items>(__group, striped_t<_VecSize>{}), __bounds);
  __marks<_Items> __found{};
  _CCCL_PRAGMA_UNROLL_FULL()
  for (int __i = 0; __i < _Items; ++__i)
  {
    if (__valid.__test(__i))
    {
      __found.__first_.__set(__i, static_cast<bool>(__pred(__values[__i])));
    }
  }
  return __found;
}

//! @brief Marks the items of the calling thread within @c __bounds that @c __pred tells from the item in front of
//! them. @c __previous points to the item in front of the first item of each vector of the thread, and is null for the
//! first item of the whole input.
template <int _VecSize, class _Group, class _Tp, int _Items, int _Rows, class _Pred>
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE __marks<_Items> __mark_unique(
  const _Group& __group,
  __bounds_t __bounds,
  _Tp (&__items)[_Items],
  const _Tp* const (&__previous)[_Rows],
  _Pred& __pred)
{
  static_assert(_Rows * _VecSize == _Items, "every vector of the thread has an item in front");
  const auto __valid = ::cuda::__coop::__select::__valid_items(
    ::cuda::__coop::make_tile_mapping<_Items>(__group, striped_t<_VecSize>{}), __bounds);
  __marks<_Items> __found{};
  _Tp __fronts[_Rows];
  if constexpr (_Items <= 32)
  { // Load the predecessors early so the comparisons within the vectors cover their latency.
    _CCCL_PRAGMA_UNROLL_FULL()
    for (int __row = 0; __row < _Rows; ++__row)
    {
      if (__valid.template __field<_VecSize>(__row * _VecSize) != 0 && __previous[__row] != nullptr)
      {
        __fronts[__row] = *__previous[__row];
      }
    }
    _CCCL_PRAGMA_UNROLL_FULL()
    for (int __i = 0; __i < _Items; ++__i)
    {
      if (__i % _VecSize != 0 && __valid.template __field<2>(__i - 1) == 3u)
      {
        __found.__first_.__set(__i, !static_cast<bool>(__pred(__items[__i - 1], __items[__i])));
      }
    }
  }
  _CCCL_PRAGMA_UNROLL_FULL()
  for (int __row = 0; __row < _Rows; ++__row)
  {
    const int __vec_start  = __row * _VecSize;
    const auto __vec_valid = __valid.template __field<_VecSize>(__vec_start);
    if constexpr (_Items > 32)
    { // With several words of marks, finish each row before loading the next predecessor.
      if (__vec_valid != 0 && __previous[__row] != nullptr)
      {
        __fronts[__row] = *__previous[__row];
      }
      _CCCL_PRAGMA_UNROLL_FULL()
      for (int __j = 1; __j < _VecSize; ++__j)
      {
        if (((__vec_valid >> (__j - 1)) & 3u) == 3u)
        {
          const int __i = __vec_start + __j;
          __found.__first_.__set(__i, !static_cast<bool>(__pred(__items[__i - 1], __items[__i])));
        }
      }
    }
    const bool __is_first = __previous[__row] == nullptr; // nothing is in front of the first item of the input
    if (__vec_valid & 1u)
    {
      const bool __different = __is_first || !static_cast<bool>(__pred(__fronts[__row], __items[__vec_start]));
      __found.__first_.__set(__vec_start, __different);
    }
    else if (__bounds.first != 0 && __vec_valid != 0)
    { // The tile starts inside the vector, so not at its first slot.
      const auto __head = __vec_valid & ~(__vec_valid << 1);
      _CCCL_PRAGMA_UNROLL_FULL()
      for (int __i = 1; __i < _VecSize; ++__i)
      {
        if ((__head >> __i) & 1u)
        {
          const bool __different =
            __is_first || !static_cast<bool>(__pred(__fronts[__row], __items[__vec_start + __i]));
          __found.__first_.__set(__vec_start + __i, __different);
        }
      }
    }
  }
  return __found;
}

//! @brief Marks the values of the calling thread within @c __bounds that @c __pred selects and ranks them within the
//! tile, whose threads own vectors of @c _VecSize items in turns.
template <int _Parts, int _VecSize, class _Group, int _Warps, int _Words, class _Tp, int _Items, class _Pred>
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE __result<_Parts, _Items, _VecSize> __classify(
  const _Group& __group,
  __storage<_Warps, _Words>& __scratch,
  __bounds_t __bounds,
  _Tp (&__values)[_Items],
  _Pred& __pred)
{
  return ::cuda::__coop::__select::__rank<_Parts, _Items, _VecSize>(
    __group, __scratch, ::cuda::__coop::__select::__mark<_VecSize>(__group, __bounds, __values, __pred));
}
} // namespace __select

_CCCL_END_NAMESPACE_CUDA_COOP

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS)

#endif // _CUDA___COOP___SELECT_CLASSIFICATION_H
