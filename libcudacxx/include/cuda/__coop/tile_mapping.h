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

#  include <cuda/__coop/__group/concepts.h>
#  include <cuda/__coop/__group/queries.h>
#  include <cuda/__hierarchy/hierarchy_levels.h>
#  include <cuda/__type_traits/is_specialization_of.h>
#  include <cuda/std/__algorithm/max.h>
#  include <cuda/std/__algorithm/min.h>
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

//! @brief Returns the bounds of a tile whose first @c __count items can be accessed. A negative count is the count 0.
_CCCL_TEMPLATE(class _Size)
_CCCL_REQUIRES(::cuda::std::__cccl_is_integer_v<_Size>)
[[nodiscard]] _CCCL_API constexpr partial_tile_t<::cuda::std::make_unsigned_t<_Size>>
partial_tile(_Size __count) noexcept
{
  return {static_cast<::cuda::std::make_unsigned_t<_Size>>((::cuda::std::max) (__count, _Size{0}))};
}

// A count is no bounds: it could not be told apart from a fill value.
template <class _Tp>
inline constexpr bool __is_tile_bounds_v =
  ::cuda::std::is_same_v<_Tp, full_tile_t> || ::cuda::__is_specialization_of_v<_Tp, partial_tile_t>;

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

  //! @brief Returns the valid prefix of the tile: the tag of a full tile, otherwise its length, at most @c size().
  [[nodiscard]] _CCCL_API static constexpr full_tile_t __prefix(full_tile_t) noexcept
  {
    return {};
  }

  template <class _Size>
  [[nodiscard]] _CCCL_API constexpr _Index __prefix(partial_tile_t<_Size> __tile) const noexcept
  {
    using _Up _CCCL_NODEBUG = ::cuda::std::common_type_t<_Size, _Index>;

    return static_cast<_Index>((::cuda::std::min<_Up>) (__tile.count, size()));
  }

  //! @brief Whether the local item @c __i lies in the valid prefix of the tile.
  [[nodiscard]] _CCCL_API static constexpr bool __has_item(::cuda::std::size_t, full_tile_t) noexcept
  {
    return true;
  }

  [[nodiscard]] _CCCL_API constexpr bool __has_item(::cuda::std::size_t __i, _Index __valid_items) const noexcept
  {
    return index(__i) < __valid_items;
  }

  // Local vector starts are multiples of _VecSize. Widen before scaling for pointer arithmetic.
  [[nodiscard]] _CCCL_API constexpr ::cuda::std::size_t __vector_offset(::cuda::std::size_t __i) const noexcept
  {
    return static_cast<::cuda::std::size_t>(__rank_) * _VecSize + __i * __count_;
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

  //! @brief Returns the number of the calling thread's items that lie within @c __bounds.
  _CCCL_TEMPLATE(class _Bounds)
  _CCCL_REQUIRES(__is_tile_bounds_v<_Bounds>)
  [[nodiscard]] _CCCL_API constexpr ::cuda::std::size_t valid_count(_Bounds __bounds) const noexcept
  {
    const auto __valid = __prefix(__bounds);

    if constexpr (_VecSize == _Np && !::cuda::std::is_same_v<_Bounds, full_tile_t>)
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
