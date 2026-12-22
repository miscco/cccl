//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___COOP_TILE_MAPPING_H
#define _CUDA___COOP_TILE_MAPPING_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#if _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS)

#  include <cuda/__bit/bitmask.h>
#  include <cuda/__coop/__group/concepts.h>
#  include <cuda/__coop/__group/queries.h>
#  include <cuda/__hierarchy/hierarchy_levels.h>
#  include <cuda/__type_traits/is_specialization_of.h>
#  include <cuda/std/__algorithm/max.h>
#  include <cuda/std/__algorithm/min.h>
#  include <cuda/std/__bit/countr.h>
#  include <cuda/std/__bit/popcount.h>
#  include <cuda/std/__concepts/concept_macros.h>
#  include <cuda/std/__cstddef/types.h>
#  include <cuda/std/__type_traits/common_type.h>
#  include <cuda/std/__type_traits/conditional.h>
#  include <cuda/std/__type_traits/is_integer.h>
#  include <cuda/std/__type_traits/is_same.h>
#  include <cuda/std/__type_traits/is_unsigned_integer.h>
#  include <cuda/std/__type_traits/make_unsigned.h>
#  include <cuda/std/__utility/cmp.h>
#  include <cuda/std/cstdint>

#  include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_COOP

//! @brief The blocked arrangement: thread ``r`` of a group owns the ``N`` consecutive items from item ``r * N`` on.
struct blocked_t
{};

//! @brief The striped arrangement of vectors of ``_VecSize`` consecutive items: vector ``i`` of thread ``r`` of a group
//! of ``P`` threads holds the items from item ``(i * P + r) * _VecSize`` on.
template <::cuda::std::size_t _VecSize>
struct striped_t
{
  static_assert(_VecSize > 0, "a vector holds at least one item");
};

//! @brief The blocked arrangement: every thread owns one run of consecutive items.
_CCCL_GLOBAL_CONSTANT blocked_t blocked{};

//! @brief The striped arrangement of single items: item ``i`` of thread ``r`` of a group of ``P`` threads is item
//! ``i * P + r``.
_CCCL_GLOBAL_CONSTANT striped_t<1> striped{};

//! @brief The striped arrangement of vectors of ``_VecSize`` consecutive items.
template <::cuda::std::size_t _VecSize>
_CCCL_GLOBAL_CONSTANT striped_t<_VecSize> striped_vectors{};

//! @brief Every position of the tile can be accessed without checking bounds.
struct full_tile_t
{};

_CCCL_GLOBAL_CONSTANT full_tile_t full_tile{};

//! @brief Only the first @c count items of the tile can be accessed.
template <class _Size>
struct partial_tile_t
{
  static_assert(::cuda::std::__cccl_is_unsigned_integer_v<_Size>,
                "the valid item count must be unsigned, as partial_tile returns it");

  _Size count;
};

//! @brief Only the items from position @c first up to, not including, position @c last of the tile can be accessed.
template <class _Size>
struct partial_tile_range_t
{
  static_assert(::cuda::std::__cccl_is_unsigned_integer_v<_Size>,
                "the positions must be unsigned, as partial_tile returns them");

  _Size first;
  _Size last;
};

//! @brief Returns the bounds of a tile whose first @c __count items can be accessed. A negative count is the count 0.
_CCCL_TEMPLATE(class _Size)
_CCCL_REQUIRES(::cuda::std::__cccl_is_integer_v<_Size>)
[[nodiscard]] _CCCL_API constexpr partial_tile_t<::cuda::std::make_unsigned_t<_Size>>
partial_tile(_Size __count) noexcept
{
  return {static_cast<::cuda::std::make_unsigned_t<_Size>>((::cuda::std::max) (__count, _Size{0}))};
}

//! @brief Returns the bounds of a tile whose items from position @c __first up to, not including, position @c __last
//! can be accessed. A negative position is the position 0. No item can be accessed unless @c __first is less than
//! @c __last.
_CCCL_TEMPLATE(class _First, class _Last)
_CCCL_REQUIRES(::cuda::std::__cccl_is_integer_v<_First> _CCCL_AND ::cuda::std::__cccl_is_integer_v<_Last>)
[[nodiscard]]
_CCCL_API constexpr partial_tile_range_t<::cuda::std::make_unsigned_t<::cuda::std::common_type_t<_First, _Last>>>
partial_tile(_First __first, _Last __last) noexcept
{
  using _Size _CCCL_NODEBUG = ::cuda::std::make_unsigned_t<::cuda::std::common_type_t<_First, _Last>>;

  return {static_cast<_Size>((::cuda::std::max) (__first, _First{0})),
          static_cast<_Size>((::cuda::std::max) (__last, _Last{0}))};
}

// A count is no bounds: it could not be told apart from a fill value.
template <class _Tp>
inline constexpr bool __is_tile_bounds_v =
  ::cuda::std::is_same_v<_Tp, full_tile_t> || ::cuda::__is_specialization_of_v<_Tp, partial_tile_t>
  || ::cuda::__is_specialization_of_v<_Tp, partial_tile_range_t>;

// The positions of a tile that can be accessed, where they are not a prefix of the tile
template <class _Index>
struct __tile_range
{
  _Index __first_;
  _Index __size_;
};

// The items of a thread that can be accessed, one bit per local item
struct __tile_mask
{
  ::cuda::std::uint32_t __bits_;
};

// The valid part of a tile whose positions in front of a first position cannot be accessed
template <class _Valid>
struct __tile_from
{
  ::cuda::std::size_t __first_;
  _Valid __valid_;
};

template <class _Tp>
inline constexpr bool __is_tile_arrangement_v = ::cuda::std::is_same_v<_Tp, blocked_t>;

template <::cuda::std::size_t _VecSize>
inline constexpr bool __is_tile_arrangement_v<striped_t<_VecSize>> = true;

// The number of consecutive items of a vector of the arrangement, when a thread owns _Np items
template <class _Arrangement, ::cuda::std::size_t _Np>
inline constexpr ::cuda::std::size_t __tile_vec_size_v = _Np;

template <::cuda::std::size_t _VecSize, ::cuda::std::size_t _Np>
inline constexpr ::cuda::std::size_t __tile_vec_size_v<striped_t<_VecSize>, _Np> = _VecSize;

// The same group of threads can be represented as a grid or a group of blocks within that grid. Select the
// arithmetic from the boundary, since a unit's rank type need not hold a tile offset. Reserve at least 16 bits for
// the thread count even within a block or cluster.
template <class _Group, ::cuda::std::size_t _Np>
using __tile_index_t _CCCL_NODEBUG =
  ::cuda::std::conditional_t<(_Np < (1u << 16)), typename _Group::boundary_level::__product_type, ::cuda::std::uint64_t>;

template <class _Index, ::cuda::std::size_t _Np, ::cuda::std::size_t _VecSize>
struct __tile_mapping
{
  static_assert(_Np > 0, "a thread must own at least one item");
  static_assert(_VecSize > 0 && _Np % _VecSize == 0, "the vector size must divide the number of items per thread");

  static constexpr ::cuda::std::size_t items_per_thread = _Np;
  static constexpr ::cuda::std::size_t vector_size      = _VecSize;

  _Index __rank_;
  _Index __count_;

  //! @brief Returns the number of items in the tile.
  [[nodiscard]] _CCCL_API constexpr _Index size() const noexcept
  {
    return __count_ * static_cast<_Index>(_Np);
  }

  //! @brief Whether all threads can access all of their items.
  _CCCL_TEMPLATE(class _Size)
  _CCCL_REQUIRES(::cuda::std::__cccl_is_integer_v<_Size>)
  [[nodiscard]] _CCCL_API constexpr bool is_full(_Size __remaining) const noexcept
  {
    return ::cuda::std::cmp_less_equal(size(), __remaining);
  }

  //! @brief Returns the valid part of the tile: the tag of a full tile, the length of a valid prefix, at most
  //! @c size(), a range of positions within the tile, or the valid items of the calling thread.
  [[nodiscard]] _CCCL_API static constexpr full_tile_t __valid_part(full_tile_t) noexcept
  {
    return {};
  }

  template <class _Size>
  [[nodiscard]] _CCCL_API constexpr _Index __valid_part(partial_tile_t<_Size> __tile) const noexcept
  {
    using _Up _CCCL_NODEBUG = ::cuda::std::common_type_t<_Size, _Index>;

    return static_cast<_Index>((::cuda::std::min<_Up>) (__tile.count, size()));
  }

  //! @brief Returns the items of the vector at tile position @c __start that lie within @c __tile, one bit per item.
  template <class _Size>
  [[nodiscard]] _CCCL_API _CCCL_FORCEINLINE static constexpr ::cuda::std::uint32_t
  __vector_mask(partial_tile_range_t<_Size> __tile, _Index __start) noexcept
  {
    using _Up _CCCL_NODEBUG = ::cuda::std::common_type_t<_Size, _Index>;
    constexpr auto __v      = static_cast<_Up>(_VecSize);
    const auto __s          = static_cast<_Up>(__start);
    const auto __lo         = (::cuda::std::min) (static_cast<_Up>(__tile.first > __s ? __tile.first - __s : 0), __v);
    const auto __hi         = (::cuda::std::min) (static_cast<_Up>(__tile.last > __s ? __tile.last - __s : 0), __v);

    return ::cuda::bitmask(static_cast<int>(__lo), static_cast<int>(__lo < __hi ? __hi - __lo : 0));
  }

  template <class _Size>
  [[nodiscard]] _CCCL_API constexpr auto __valid_part(partial_tile_range_t<_Size> __tile) const noexcept
  {
    if constexpr (_VecSize == _Np && _Np <= 32)
    { // The items of the thread are consecutive: a bit per item is cheaper to test than the position of each item.
      return __tile_mask{__vector_mask(__tile, __rank_ * static_cast<_Index>(_Np))};
    }
    else
    {
      using _Up _CCCL_NODEBUG = ::cuda::std::common_type_t<_Size, _Index>;

      const auto __last  = static_cast<_Index>((::cuda::std::min<_Up>) (__tile.last, size()));
      const auto __first = static_cast<_Index>((::cuda::std::min<_Up>) (__tile.first, __last));

      return __tile_range<_Index>{__first, static_cast<_Index>(__last - __first)};
    }
  }

  //! @brief Whether the local item @c __i lies in the valid part of the tile.
  [[nodiscard]] _CCCL_API static constexpr bool __has_item(::cuda::std::size_t, full_tile_t) noexcept
  {
    return true;
  }

  [[nodiscard]] _CCCL_API constexpr bool __has_item(::cuda::std::size_t __i, _Index __valid_items) const noexcept
  {
    return index(__i) < __valid_items;
  }

  [[nodiscard]] _CCCL_API constexpr bool
  __has_item(::cuda::std::size_t __i, __tile_range<_Index> __valid_range) const noexcept
  {
    return static_cast<_Index>(index(__i) - __valid_range.__first_) < __valid_range.__size_;
  }

  [[nodiscard]] _CCCL_API static constexpr bool __has_item(::cuda::std::size_t __i, __tile_mask __valid_mask) noexcept
  {
    return ((__valid_mask.__bits_ >> __i) & 1u) != 0;
  }

  template <class _Valid>
  [[nodiscard]] _CCCL_API constexpr bool __has_item(::cuda::std::size_t __i, __tile_from<_Valid> __from) const noexcept
  {
    return index(__i) >= __from.__first_ && __has_item(__i, __from.__valid_);
  }

  //! @brief Whether the local items from @c __i to @c __j lie in the valid part of the tile. Local items are in
  //! increasing order of their positions.
  [[nodiscard]] _CCCL_API static constexpr bool
  __has_items(::cuda::std::size_t, ::cuda::std::size_t, full_tile_t) noexcept
  {
    return true;
  }

  [[nodiscard]] _CCCL_API constexpr bool
  __has_items(::cuda::std::size_t, ::cuda::std::size_t __j, _Index __valid_items) const noexcept
  {
    return __has_item(__j, __valid_items);
  }

  template <class _Valid>
  [[nodiscard]] _CCCL_API constexpr bool
  __has_items(::cuda::std::size_t __i, ::cuda::std::size_t __j, _Valid __valid) const noexcept
  {
    return __has_item(__i, __valid) && __has_item(__j, __valid);
  }

  template <class _Valid>
  [[nodiscard]] _CCCL_API constexpr bool
  __has_items(::cuda::std::size_t __i, ::cuda::std::size_t __j, __tile_from<_Valid> __from) const noexcept
  {
    return index(__i) >= __from.__first_ && __has_items(__i, __j, __from.__valid_);
  }

  // Local vector starts are multiples of _VecSize. Widen before scaling for pointer arithmetic.
  [[nodiscard]] _CCCL_API constexpr ::cuda::std::size_t __vector_offset(::cuda::std::size_t __i) const noexcept
  {
    return (static_cast<::cuda::std::size_t>(__rank_) * _VecSize) + (__i * __count_);
  }

  //! @brief Returns the tile index of the calling thread's local item @c __i.
  [[nodiscard]] _CCCL_API constexpr _Index index(::cuda::std::size_t __i) const noexcept
  {
    _CCCL_ASSERT(__i < _Np, "local item index out of bounds");

    constexpr auto __v = static_cast<_Index>(_VecSize);
    const auto __local = static_cast<_Index>(__i);

    if constexpr (_VecSize == _Np)
    { // The items of the thread are consecutive, which the compiler cannot derive for a dynamic __i.
      return (__rank_ * __v) + __local;
    }
    else
    {
      return ((((__local / __v) * __count_) + __rank_) * __v) + (__local % __v);
    }
  }

  //! @brief Returns the mapping of the @c _Count consecutive items of the calling thread from its local item
  //! @c __first on, as the only items of the thread. @c _Count divides the vector size and @c __first is a multiple of
  //! @c _Count.
  template <::cuda::std::size_t _Count>
  [[nodiscard]] _CCCL_API constexpr __tile_mapping<_Index, _Count, _Count>
  slice(::cuda::std::size_t __first) const noexcept
  {
    static_assert(_Count > 0 && _VecSize % _Count == 0, "the length of a slice must divide the vector size");
    _CCCL_ASSERT(__first % _Count == 0, "a slice must start at a multiple of its length");

    constexpr auto __c = static_cast<_Index>(_Count);

    // The tile as vectors of _Count items: the thread owns the one at the position of its item.
    return {static_cast<_Index>(index(__first) / __c), static_cast<_Index>(size() / __c)};
  }

  //! @brief Whether local item @c __i lies within @c __bounds.
  _CCCL_TEMPLATE(class _Bounds)
  _CCCL_REQUIRES(__is_tile_bounds_v<_Bounds>)
  [[nodiscard]] _CCCL_API constexpr bool is_valid(::cuda::std::size_t __i, _Bounds __bounds) const noexcept
  {
    _CCCL_ASSERT(__i < _Np, "local item index out of bounds");
    return __has_item(__i, __valid_part(__bounds));
  }

  //! @brief Returns the calling thread's items that lie within @c __bounds, as one bit per local item.
  _CCCL_TEMPLATE(class _Bounds)
  _CCCL_REQUIRES(__is_tile_bounds_v<_Bounds>)
  [[nodiscard]] _CCCL_API constexpr ::cuda::std::uint32_t valid_mask([[maybe_unused]] _Bounds __bounds) const noexcept
  {
    static_assert(_Np <= 32, "the mask holds one bit per item of the thread");

    if constexpr (::cuda::std::is_same_v<_Bounds, full_tile_t>)
    {
      return ::cuda::bitmask(0, static_cast<int>(_Np));
    }
    else if constexpr (::cuda::__is_specialization_of_v<_Bounds, partial_tile_t>)
    {
      return valid_mask(partial_tile_range_t<decltype(__bounds.count)>{0, __bounds.count});
    }
    else
    { // The items of a vector are consecutive: its valid items take two comparisons, however many items it holds.
      ::cuda::std::uint32_t __mask = 0;
      _CCCL_PRAGMA_UNROLL_FULL()
      for (::cuda::std::size_t __i = 0; __i < _Np; __i += _VecSize)
      {
        // The position of the first item of the vector. From SM100 on NVCC generates less code for this form than
        // for index().
        const auto __start = (static_cast<_Index>(__i / _VecSize) * __count_ + __rank_) * static_cast<_Index>(_VecSize);
        __mask |= __vector_mask(__bounds, static_cast<_Index>(__start)) << __i;
      }

      return __mask;
    }
  }

  //! @brief Returns the first valid local item, or @c items_per_thread if none is valid.
  _CCCL_TEMPLATE(class _Bounds)
  _CCCL_REQUIRES(__is_tile_bounds_v<_Bounds>)
  [[nodiscard]] _CCCL_API constexpr ::cuda::std::size_t first_valid(_Bounds __bounds) const noexcept
  {
    const auto __valid = __valid_part(__bounds);

    if constexpr (::cuda::std::is_same_v<decltype(__valid), const __tile_mask>)
    {
      return (::cuda::std::min) (static_cast<::cuda::std::size_t>(::cuda::std::countr_zero(__valid.__bits_)), _Np);
    }
    else if constexpr (!::cuda::__is_specialization_of_v<_Bounds, partial_tile_range_t>)
    { // Local items are in increasing tile order: the first one of a prefix is valid, or none is.
      return __has_item(0, __valid) ? 0 : _Np;
    }
    else
    {
      _CCCL_PRAGMA_UNROLL_FULL()
      for (::cuda::std::size_t __i = 0; __i < _Np; ++__i)
      {
        if (__has_item(__i, __valid))
        {
          return __i;
        }
      }
      return _Np;
    }
  }

  //! @brief Returns the number of the calling thread's items that lie within @c __bounds.
  _CCCL_TEMPLATE(class _Bounds)
  _CCCL_REQUIRES(__is_tile_bounds_v<_Bounds>)
  [[nodiscard]] _CCCL_API constexpr ::cuda::std::size_t valid_count(_Bounds __bounds) const noexcept
  {
    const auto __valid = __valid_part(__bounds);

    if constexpr (::cuda::std::is_same_v<decltype(__valid), const __tile_mask>)
    {
      return static_cast<::cuda::std::size_t>(::cuda::std::popcount(__valid.__bits_));
    }
    else if constexpr (_VecSize == _Np && ::cuda::__is_specialization_of_v<_Bounds, partial_tile_t>)
    { // The items of the thread are consecutive. The minimum comes last: it bounds the result for the compiler.
      const auto __first = static_cast<_Index>(__rank_ * static_cast<_Index>(_Np));

      return static_cast<::cuda::std::size_t>(
        (::cuda::std::min) (static_cast<_Index>((::cuda::std::max) (__valid, __first) - __first),
                            static_cast<_Index>(_Np)));
    }
    else
    { // Local items are in increasing tile order. Unrolling avoids division by a dynamic group size.
      ::cuda::std::size_t __result = 0;
      _CCCL_PRAGMA_UNROLL_FULL()
      for (::cuda::std::size_t __i = 0; __i < _Np; ++__i)
      {
        __result += __has_item(__i, __valid);
      }

      return __result;
    }
  }
};

//! @brief Maps the calling thread's @c _Np items to positions in a tile shared by @c __group.
//! The default arrangement is @c blocked. The returned mapping is independent of the memory location, element type
//! and access width.
_CCCL_TEMPLATE(::cuda::std::size_t _Np, class _Group, class _Arrangement = blocked_t)
_CCCL_REQUIRES(group<_Group> _CCCL_AND __is_tile_arrangement_v<_Arrangement>)
[[nodiscard]] _CCCL_DEVICE_API
_CCCL_FORCEINLINE __tile_mapping<__tile_index_t<_Group, _Np>, _Np, __tile_vec_size_v<_Arrangement, _Np>>
make_tile_mapping(const _Group& __group, _Arrangement = {}) noexcept
{
  using _Index _CCCL_NODEBUG = __tile_index_t<_Group, _Np>;

  return {::cuda::gpu_thread.rank_as<_Index>(__group), ::cuda::gpu_thread.count_as<_Index>(__group)};
}

_CCCL_END_NAMESPACE_CUDA_COOP

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS)

#endif // _CUDA___COOP_TILE_MAPPING_H
