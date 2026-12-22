//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___COOP___SELECT_RANKS_H
#define _CUDA___COOP___SELECT_RANKS_H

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
#  include <cuda/__coop/__select/layout.h>
#  include <cuda/__coop/tile_mapping.h>
#  include <cuda/__hierarchy/hierarchy_levels.h>
#  include <cuda/__warp/warp_shuffle.h>
#  include <cuda/std/__bit/popcount.h>
#  include <cuda/std/cstdint>

#  include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_COOP

namespace __select
{
//! @brief The items of a thread with @c _Items items that belong to the first and to the second part.
template <int _Items>
struct __marks
{
  __item_bits<_Items> __first_;
  __item_bits<_Items> __second_;
};

//! @brief Where the packed words hold the counts of a tile whose threads own vectors of @c _VecSize items in turns. A
//! 16-bit field counts the items of one part in one row or up to and including that row. No carry
//! crosses between the fields. With three parts a word holds both counts of a row, otherwise the counts of two rows.
template <int _Parts, int _Items, int _VecSize>
struct __rows
{
  static_assert(_Parts >= 1 && _Parts <= 3);
  static_assert(_VecSize > 0 && _Items % _VecSize == 0, "a thread owns whole vectors");

  static constexpr int __count = _Items / _VecSize;
  static constexpr int __words = _Parts == 3 ? __count : (__count + 1) / 2;

  // With two counts per row and several words of marks, keeping the preceding ranks and totals until scatter spills.
  // Count each row separately and let the first warp include all earlier rows in the warp offsets.
  static constexpr bool __scan_rows = _Parts == 3 && _Items > 32;

  //! @brief The count to scan for a row, including earlier rows unless the first warp adds them.
  [[nodiscard]] _CCCL_API static constexpr ::cuda::std::uint32_t
  __row_count(const __item_bits<_Items>& __marks, int __row) noexcept
  {
    if constexpr (__scan_rows)
    {
      return static_cast<::cuda::std::uint32_t>(
        ::cuda::std::popcount(__marks.template __field<_VecSize>(__row * _VecSize)));
    }
    else
    {
      return __marks.__count((__row + 1) * _VecSize);
    }
  }

  [[nodiscard]] _CCCL_API static constexpr int __word([[maybe_unused]] int __part, int __row) noexcept
  {
    return _Parts == 3 ? __row : __row / 2;
  }

  [[nodiscard]] _CCCL_API static constexpr int __shift([[maybe_unused]] int __part, int __row) noexcept
  {
    return 16 * (_Parts == 3 ? __part : __row % 2);
  }

  //! @brief The count of the part @c __part stored for row @c __row. Only three parts count a second part.
  [[nodiscard]] _CCCL_API static constexpr ::cuda::std::uint32_t
  __get(const ::cuda::std::uint32_t (&__packed)[__words], int __part, int __row) noexcept
  {
    return (__packed[__word(__part, __row)] >> __shift(__part, __row)) & 0xffffu;
  }
};

//! @brief What the @c _Warps warps of a group share to rank the items of a tile: packed counts of each warp, of the
//! warps in front of each warp and of the tile, with room for @c _Words words each.
template <int _Warps, int _Words = 1>
struct __storage
{
  static_assert(_Warps > 0 && _Warps <= 32 && _Words > 0);
  ::cuda::std::uint32_t __counts_[_Words * _Warps];
  ::cuda::std::uint32_t __offsets_[_Words * _Warps];
  ::cuda::std::uint32_t __totals_[_Words];
};

//! @brief The classified items of a thread and the packed counts of the items of its warp in front of them, in a tile
//! whose threads own vectors of @c _VecSize of their @c _Items items in turns.
template <int _Parts, int _Items, int _VecSize = _Items>
struct __result
{
  __marks<_Items> __found_;
  ::cuda::std::uint32_t __before_[__rows<_Parts, _Items, _VecSize>::__words];
};

//! @brief The number of items of a vector that the threads of a tile with the arrangement @c _Arrangement own in
//! turns.
template <class _Arrangement, int _Items>
inline constexpr int __vec_size_v = static_cast<int>(__tile_vec_size_v<_Arrangement, _Items>);

//! @brief What the classification of a tile with @c _Parts parts returns to a thread.
template <int _Parts, int _Items, class _Arrangement>
using __result_of _CCCL_NODEBUG = __result<_Parts, _Items, __vec_size_v<_Arrangement, _Items>>;

//! @brief Returns the packed counts of the first and of the second part of a ranked tile.
template <int _Parts, int _Items, int _VecSize, int _Warps, int _Words>
[[nodiscard]] _CCCL_API constexpr ::cuda::std::uint32_t __total(const __storage<_Warps, _Words>& __scratch) noexcept
{
  using __rows_t _CCCL_NODEBUG = __rows<_Parts, _Items, _VecSize>;
  if constexpr (__rows_t::__count == 1)
  {
    return __scratch.__totals_[0];
  }
  else
  {
    constexpr int __last = __rows_t::__count - 1;
    ::cuda::std::uint32_t __packed[__rows_t::__words]{};
    for (int __word = 0; __word < __rows_t::__words; ++__word)
    {
      __packed[__word] = __scratch.__totals_[__word];
    }
    return __rows_t::__get(__packed, 0, __last) | (_Parts == 3 ? __rows_t::__get(__packed, 1, __last) << 16 : 0u);
  }
}

//! @brief Returns the exclusive prefix sum of @c __packed over the lanes of the warp and stores their sum in
//! @c __total.
_CCCL_DEVICE_API _CCCL_FORCEINLINE ::cuda::std::uint32_t
__lane_scan(::cuda::std::uint32_t __packed, ::cuda::std::uint32_t& __total) noexcept
{
  auto __sum = __packed;
  _CCCL_PRAGMA_UNROLL_FULL()
  for (int __delta = 1; __delta < 32; __delta *= 2)
  {
    const auto __other = ::cuda::device::warp_shuffle_up(__sum, __delta);
    if (__other.pred)
    {
      __sum += __other.data;
    }
  }
  __total = ::cuda::device::warp_shuffle_idx(__sum, 31);
  return __sum - __packed;
}

//! @brief Ranks the items that @c __found marks within the tile of the group, whose warps all take part with every
//! lane. The first warp publishes the offsets of the warps and the totals without a synchronization: the other warps
//! synchronize before they read them, which lets the ranking overlap with the next tile.
template <int _Parts, int _Items, int _VecSize, class _Group, int _Warps, int _Words>
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE __result<_Parts, _Items, _VecSize>
__rank(const _Group& __group, __storage<_Warps, _Words>& __scratch, __marks<_Items> __found)
{
  using __rows_t _CCCL_NODEBUG = __rows<_Parts, _Items, _VecSize>;
  static_assert(__rows_t::__words <= _Words, "the storage lacks words for the rows of the tile");
  // The counts of all threads up to a row fit into a field
  static_assert(_Warps * ::cuda::device::__warp_threads * _Items < (1u << 16));
  const auto __thread_rank = ::cuda::gpu_thread.rank_as<::cuda::std::uint32_t>(__group);
  const auto __warp        = __thread_rank / ::cuda::device::__warp_threads;
  const auto __lane        = __thread_rank % ::cuda::device::__warp_threads;
  _CCCL_ASSERT(::cuda::gpu_thread.count(__group) == ::cuda::device::__warp_threads * _Warps,
               "selection needs complete warps");
  ::cuda::std::uint32_t __packed[__rows_t::__words]{};
  _CCCL_PRAGMA_UNROLL_FULL()
  for (int __row = 0; __row < __rows_t::__count; ++__row)
  {
    __packed[__rows_t::__word(0, __row)] |=
      __rows_t::__row_count(__found.__first_, __row) << __rows_t::__shift(0, __row);
    if constexpr (_Parts == 3)
    {
      __packed[__rows_t::__word(1, __row)] |=
        __rows_t::__row_count(__found.__second_, __row) << __rows_t::__shift(1, __row);
    }
  }
  __result<_Parts, _Items, _VecSize> __ranked{__found, {}};
  _CCCL_PRAGMA_UNROLL_FULL()
  for (int __word = 0; __word < __rows_t::__words; ++__word)
  {
    ::cuda::std::uint32_t __warp_count;
    __ranked.__before_[__word] = ::cuda::__coop::__select::__lane_scan(__packed[__word], __warp_count);
    if (__lane == 0)
    {
      __scratch.__counts_[__word * _Warps + __warp] = __warp_count;
    }
  }
  __group.sync();
  if (__warp == 0)
  {
    [[maybe_unused]] ::cuda::std::uint32_t __previous = 0;
    _CCCL_PRAGMA_UNROLL_FULL()
    for (int __word = 0; __word < __rows_t::__words; ++__word)
    {
      ::cuda::std::uint32_t __total;
      auto __offset = ::cuda::__coop::__select::__lane_scan(
        __lane < _Warps ? __scratch.__counts_[__word * _Warps + __lane] : 0u, __total);
      if constexpr (__rows_t::__scan_rows)
      { // One word holds both counts. Neither half can overflow even at the last row.
        __offset += __previous;
        __total += __previous;
        __previous = __total;
      }
      if (__lane < _Warps)
      {
        __scratch.__offsets_[__word * _Warps + __lane] = __offset;
      }
      if (__lane == 0)
      {
        __scratch.__totals_[__word] = __total;
      }
    }
  }
  return __ranked;
}
} // namespace __select

_CCCL_END_NAMESPACE_CUDA_COOP

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS)

#endif // _CUDA___COOP___SELECT_RANKS_H
