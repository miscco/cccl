//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___COOP___SELECT_TILE_H
#define _CUDA___COOP___SELECT_TILE_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#if _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS)

#  include <cuda/__coop/__select/classification.h>
#  include <cuda/__coop/__select/item_bits.h>
#  include <cuda/__coop/tile_mapping.h>
#  include <cuda/__hierarchy/hierarchy_levels.h>
#  include <cuda/__warp/warp_shuffle.h>
#  include <cuda/std/__concepts/concept_macros.h>
#  include <cuda/std/cstdint>

#  include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_COOP

namespace __select
{
// The building blocks of a cooperative select or partition, which loads the items of a tile, classifies them and
// writes its parts. They work on a tile whose items the threads of a group hold in the order of the arrangement that
// the last argument names, blocked by default. Threads that own the items of the tile in turns take a `striped_t`. The
// slots of the tile within `__bounds` hold an item. Each of them has two overloads:
//
// - Without an output it classifies the items of the calling thread and ranks them within the tile. The caller
//   synchronizes the group, lays the parts out with `__make_layout`, for which it may supply the number of items in
//   front of the tile, and writes the items with `__scatter`.
// - With the output `__out` it completes the tile in the call: it packs the parts into `__out` one after the other,
//   the second of two parts in reverse order, and returns their packed counts, the count of the first part in the
//   lower half.

//! @brief What the classification of a tile by one predicate does with its items.
enum class __algorithm
{
  __select, // keeps the items that the predicate selects
  __partition // splits the items into those that the predicate selects and the others
};

//! @brief Number of parts that an algorithm splits the items of a tile into.
[[nodiscard]] _CCCL_API constexpr int __num_parts(__algorithm __alg) noexcept
{
  return __alg == __algorithm::__select ? 1 : 2;
}

//! @brief Selects or partitions the items by @c __values, the items themselves or their flags: the first part holds
//! those for whose value @c __pred returns @c true.
_CCCL_TEMPLATE(
  __algorithm _Algorithm,
  class _Group,
  int _Warps,
  int _Words,
  class _Value,
  int _Items,
  class _Pred,
  class _Arrangement = blocked_t)
_CCCL_REQUIRES(__is_tile_arrangement_v<_Arrangement>)
[[nodiscard]] _CCCL_DEVICE_API
_CCCL_FORCEINLINE __result_of<::cuda::__coop::__select::__num_parts(_Algorithm), _Items, _Arrangement>
__classify(const _Group& __group,
           __storage<_Warps, _Words>& __scratch,
           __bounds_t __bounds,
           _Value (&__values)[_Items],
           _Pred&& __pred,
           _Arrangement = {})
{
  return ::cuda::__coop::__select::__classify<::cuda::__coop::__select::__num_parts(_Algorithm),
                                              __vec_size_v<_Arrangement, _Items>>(
    __group, __scratch, __bounds, __values, __pred);
}

_CCCL_TEMPLATE(
  __algorithm _Algorithm,
  class _Group,
  int _Warps,
  int _Words,
  class _Tp,
  class _Value,
  int _Items,
  class _Pred,
  class _Arrangement = blocked_t)
_CCCL_REQUIRES(__is_tile_arrangement_v<_Arrangement>)
_CCCL_DEVICE_API _CCCL_FORCEINLINE ::cuda::std::uint32_t __classify(
  const _Group& __group,
  __storage<_Warps, _Words>& __scratch,
  __bounds_t __bounds,
  _Tp (&__items)[_Items],
  _Value (&__values)[_Items],
  _Pred&& __pred,
  _Tp* __out,
  _Arrangement __arrangement = {})
{
  const auto __kept =
    ::cuda::__coop::__select::__classify<_Algorithm>(__group, __scratch, __bounds, __values, __pred, __arrangement);
  return ::cuda::__coop::__select::__emit<__vec_size_v<_Arrangement, _Items>>(
    __group, __scratch, __bounds, __items, __kept, __out);
}

//! @brief Selects the items that @c __pred tells from the item in front of them. @c __previous points to the item
//! in front of the first item of each vector of the calling thread, and is null for the first item of the whole input.
_CCCL_TEMPLATE(
  class _Group, int _Warps, int _Words, class _Tp, int _Items, int _Rows, class _Pred, class _Arrangement = blocked_t)
_CCCL_REQUIRES(__is_tile_arrangement_v<_Arrangement>)
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE __result_of<1, _Items, _Arrangement> __unique(
  const _Group& __group,
  __storage<_Warps, _Words>& __scratch,
  __bounds_t __bounds,
  _Tp (&__items)[_Items],
  const _Tp* const (&__previous)[_Rows],
  _Pred&& __pred,
  _Arrangement = {})
{
  constexpr int __vec_size = __vec_size_v<_Arrangement, _Items>;
  return ::cuda::__coop::__select::__rank<1, _Items, __vec_size>(
    __group,
    __scratch,
    ::cuda::__coop::__select::__mark_unique<__vec_size>(__group, __bounds, __items, __previous, __pred));
}

_CCCL_TEMPLATE(
  class _Group, int _Warps, int _Words, class _Tp, int _Items, int _Rows, class _Pred, class _Arrangement = blocked_t)
_CCCL_REQUIRES(__is_tile_arrangement_v<_Arrangement>)
_CCCL_DEVICE_API _CCCL_FORCEINLINE ::cuda::std::uint32_t __unique(
  const _Group& __group,
  __storage<_Warps, _Words>& __scratch,
  __bounds_t __bounds,
  _Tp (&__items)[_Items],
  const _Tp* const (&__previous)[_Rows],
  _Pred&& __pred,
  _Tp* __out,
  _Arrangement __arrangement = {})
{
  const auto __kept =
    ::cuda::__coop::__select::__unique(__group, __scratch, __bounds, __items, __previous, __pred, __arrangement);
  return ::cuda::__coop::__select::__emit<__vec_size_v<_Arrangement, _Items>>(
    __group, __scratch, __bounds, __items, __kept, __out);
}

template <class _Group, int _Warps, int _Words, class _Tp, int _Items, class _Pred>
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE __result<1, _Items> __unique(
  const _Group& __group,
  __storage<_Warps, _Words>& __scratch,
  __bounds_t __bounds,
  _Tp (&__items)[_Items],
  const _Tp* __previous,
  _Pred&& __pred)
{
  const _Tp* const __before[1] = {__previous};
  return ::cuda::__coop::__select::__unique(__group, __scratch, __bounds, __items, __before, __pred);
}

template <class _Group, int _Warps, int _Words, class _Tp, int _Items, class _Pred>
_CCCL_DEVICE_API _CCCL_FORCEINLINE ::cuda::std::uint32_t __unique(
  const _Group& __group,
  __storage<_Warps, _Words>& __scratch,
  __bounds_t __bounds,
  _Tp (&__items)[_Items],
  const _Tp* __previous,
  _Pred&& __pred,
  _Tp* __out)
{
  const _Tp* const __before[1] = {__previous};
  return ::cuda::__coop::__select::__unique(__group, __scratch, __bounds, __items, __before, __pred, __out);
}

//! @brief Splits the items into those for which @c __pred returns @c true, those of the others for which @c __second
//! returns @c true, and the rest.
_CCCL_TEMPLATE(
  class _Group, int _Warps, int _Words, class _Tp, int _Items, class _Pred, class _Second, class _Arrangement = blocked_t)
_CCCL_REQUIRES(__is_tile_arrangement_v<_Arrangement>)
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE __result_of<3, _Items, _Arrangement> __three_way_partition_if(
  const _Group& __group,
  __storage<_Warps, _Words>& __scratch,
  __bounds_t __bounds,
  _Tp (&__items)[_Items],
  _Pred&& __pred,
  _Second&& __second,
  _Arrangement = {})
{
  constexpr int __vec_size = __vec_size_v<_Arrangement, _Items>;
  const auto __valid       = ::cuda::__coop::__select::__valid_items(
    ::cuda::__coop::make_tile_mapping<_Items>(__group, _Arrangement{}), __bounds);
  __marks<_Items> __found{};
  _CCCL_PRAGMA_UNROLL_FULL()
  for (int __i = 0; __i < _Items; ++__i)
  {
    if (__valid.__test(__i))
    {
      const bool __first = static_cast<bool>(__pred(__items[__i]));
      __found.__first_.__set(__i, __first);
      __found.__second_.__set(__i, !__first && static_cast<bool>(__second(__items[__i])));
    }
  }
  return ::cuda::__coop::__select::__rank<3, _Items, __vec_size>(__group, __scratch, __found);
}

_CCCL_TEMPLATE(
  class _Group, int _Warps, int _Words, class _Tp, int _Items, class _Pred, class _Second, class _Arrangement = blocked_t)
_CCCL_REQUIRES(__is_tile_arrangement_v<_Arrangement>)
_CCCL_DEVICE_API _CCCL_FORCEINLINE ::cuda::std::uint32_t __three_way_partition_if(
  const _Group& __group,
  __storage<_Warps, _Words>& __scratch,
  __bounds_t __bounds,
  _Tp (&__items)[_Items],
  _Pred&& __pred,
  _Second&& __second,
  _Tp* __out,
  _Arrangement __arrangement = {})
{
  const auto __kept = ::cuda::__coop::__select::__three_way_partition_if(
    __group, __scratch, __bounds, __items, __pred, __second, __arrangement);
  return ::cuda::__coop::__select::__emit<__vec_size_v<_Arrangement, _Items>>(
    __group, __scratch, __bounds, __items, __kept, __out);
}
} // namespace __select

_CCCL_END_NAMESPACE_CUDA_COOP

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS)

#endif // _CUDA___COOP___SELECT_TILE_H
