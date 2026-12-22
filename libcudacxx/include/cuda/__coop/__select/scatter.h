//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___COOP___SELECT_SCATTER_H
#define _CUDA___COOP___SELECT_SCATTER_H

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
#  include <cuda/__coop/__select/ranks.h>
#  include <cuda/__coop/tile_mapping.h>
#  include <cuda/__hierarchy/hierarchy_levels.h>
#  include <cuda/__warp/warp_shuffle.h>
#  include <cuda/std/__tuple_dir/get.h>
#  include <cuda/std/__tuple_dir/tie.h>

#  include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_COOP

namespace __select
{
//! @brief Assigns @c __item to position @c __pos of the part @c _Part: of its slots of the staged tile, which is the
//! only output, or of its output.
template <bool _Staged, int _Part, int _Parts, class _Tp, class... _Outs>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void
__place(const __layout<_Parts>& __where, ::cuda::std::uint32_t __pos, const _Tp& __item, _Outs&... __outs)
{
  if constexpr (_Staged)
  {
    ::cuda::std::get<0>(::cuda::std::tie(__outs...))[__where.__parts_[_Part].__slot_ + __pos] = __item;
  }
  else
  {
    ::cuda::std::get<_Part>(::cuda::std::tie(__outs...))[__where.__parts_[_Part].__dest_ + __pos] = __item;
  }
}

//! @brief Writes the classified items of the calling thread to the positions of @c __where: with @c _Staged to the
//! slots of a staged tile, otherwise to the output of each part. With @c _Reverse the second part is written back to
//! front. The threads own vectors of @c _VecSize items in turns: all items of a thread with @c _VecSize of
//! @c _Items.
template <bool _Staged,
          bool _Reverse,
          int _VecSize,
          int _Parts,
          class _Group,
          int _Warps,
          int _Words,
          class _Tp,
          int _Items,
          class... _Outs>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void __scatter(
  const _Group& __group,
  const __storage<_Warps, _Words>& __scratch,
  __bounds_t __bounds,
  const _Tp (&__items)[_Items],
  __result<_Parts, _Items, _VecSize> __kept,
  const __layout<_Parts>& __where,
  _Outs... __outs)
{
  using __rows_t _CCCL_NODEBUG = __rows<_Parts, _Items, _VecSize>;
  static_assert(sizeof...(_Outs) == (_Staged ? 1 : _Parts));
  const auto __mapping = ::cuda::__coop::make_tile_mapping<_Items>(__group, striped_t<_VecSize>{});
  const auto __warp    = ::cuda::gpu_thread.rank_as<::cuda::std::uint32_t>(__group) / ::cuda::device::__warp_threads;
  const auto __valid   = ::cuda::__coop::__select::__valid_items(__mapping, __bounds);
  // When the warp offsets include the earlier rows, the rank is already the position in the part.
  ::cuda::std::uint32_t __ranked[__rows_t::__words];
  ::cuda::std::uint32_t __totals[__rows_t::__words];
  _CCCL_PRAGMA_UNROLL_FULL()
  for (int __word = 0; __word < __rows_t::__words; ++__word)
  {
    __ranked[__word] = __scratch.__offsets_[__word * _Warps + __warp] + __kept.__before_[__word];
    __totals[__word] = !__rows_t::__scan_rows && __rows_t::__count > 1 ? __scratch.__totals_[__word] : 0;
  }
  _CCCL_PRAGMA_UNROLL_FULL()
  for (int __row = 0; __row < __rows_t::__count; ++__row)
  {
    // The items of the part in the rows in front, and those of the threads in front in this row
    auto __first = __rows_t::__get(__ranked, 0, __row);
    // Only three parts count the items of a second part
    auto __second = _Parts == 3 ? __rows_t::__get(__ranked, 1, __row) : ::cuda::std::uint32_t{0};
    if (!__rows_t::__scan_rows && __row > 0)
    {
      __first += __rows_t::__get(__totals, 0, __row - 1) - __rows_t::__get(__ranked, 0, __row - 1);
      if constexpr (_Parts == 3)
      {
        __second += __rows_t::__get(__totals, 1, __row - 1) - __rows_t::__get(__ranked, 1, __row - 1);
      }
    }
    const auto __slot   = __mapping.index(__row * _VecSize);
    const auto __before = ::cuda::__coop::__select::__items_before(__bounds, __slot);
    // A row at a time also needs only one row of valid bits.
    const auto __mask = __rows_t::__scan_rows ? __mapping.__vector_mask(__bounds, __slot) : 0u;
    auto __pos0       = __first;
    auto __pos1       = _Parts == 3 ? __second : __before - __first;
    if constexpr (_Reverse)
    { // one below zero for a vector behind the last item of the part, which writes none
      __pos1 = __where.__parts_[1].__count_ - 1 - __pos1;
    }
    auto __pos2 = __before - __first - __second;
    _CCCL_PRAGMA_UNROLL_FULL()
    for (int __i = __row * _VecSize; __i < (__row + 1) * _VecSize; ++__i)
    {
      if (__rows_t::__scan_rows ? ((__mask >> (__i - __row * _VecSize)) & 1u) != 0 : __valid.__test(__i))
      {
        if (__kept.__found_.__first_.__test(__i))
        {
          ::cuda::__coop::__select::__place<_Staged, 0>(__where, __pos0, __items[__i], __outs...);
          ++__pos0;
        }
        else if constexpr (_Parts > 1)
        {
          if (_Parts == 2 || __kept.__found_.__second_.__test(__i))
          {
            ::cuda::__coop::__select::__place<_Staged, 1>(__where, __pos1, __items[__i], __outs...);
            __pos1 = _Reverse ? __pos1 - 1 : __pos1 + 1;
          }
          else if constexpr (_Parts == 3)
          {
            ::cuda::__coop::__select::__place<_Staged, 2>(__where, __pos2, __items[__i], __outs...);
            ++__pos2;
          }
        }
      }
    }
  }
}

//! @brief Completes a tile whose items the threads hold: packs the parts into @c __out one after the other, the second
//! of two parts in reverse order, and returns their packed counts.
template <int _VecSize, class _Group, int _Warps, int _Words, class _Tp, int _Items, int _Parts>
_CCCL_DEVICE_API _CCCL_FORCEINLINE ::cuda::std::uint32_t __emit(
  const _Group& __group,
  const __storage<_Warps, _Words>& __scratch,
  __bounds_t __bounds,
  const _Tp (&__items)[_Items],
  __result<_Parts, _Items, _VecSize> __kept,
  _Tp* __out)
{
  __group.sync();
  const auto __total           = ::cuda::__coop::__select::__total<_Parts, _Items, _VecSize>(__scratch);
  const auto __valid           = __bounds.last - __bounds.first;
  const __offset_t __prefix[2] = {};
  const auto __where =
    ::cuda::__coop::__select::__make_layout<_Parts, _Parts == 2>(__valid, 0, __valid, __total, __prefix);
  ::cuda::__coop::__select::__scatter<true, _Parts == 2, _VecSize>(
    __group, __scratch, __bounds, __items, __kept, __where, __out);
  __group.sync();
  return __total;
}
} // namespace __select

_CCCL_END_NAMESPACE_CUDA_COOP

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS)

#endif // _CUDA___COOP___SELECT_SCATTER_H
