//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___COOP___SELECT_LAYOUT_H
#define _CUDA___COOP___SELECT_LAYOUT_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#if _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS)

#  include <cuda/__cmath/clamp.h>
#  include <cuda/__coop/tile_mapping.h>
#  include <cuda/std/cstdint>

#  include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_COOP

namespace __select
{
using __offset_t _CCCL_NODEBUG = ::cuda::std::int64_t;

//! @brief The bounds of a tile of a selection, as @c partial_tile(first, last) returns them: a tile can lack items at
//! both ends.
using __bounds_t _CCCL_NODEBUG = partial_tile_range_t<::cuda::std::uint32_t>;

//! @brief The number of items of a tile with the bounds @c __bounds in front of the slot @c __slot.
[[nodiscard]] _CCCL_API constexpr ::cuda::std::uint32_t
__items_before(__bounds_t __bounds, ::cuda::std::uint32_t __slot) noexcept
{
  return ::cuda::clamp(__slot, __bounds.first, __bounds.last) - __bounds.first;
}

//! @brief Where the items of one part of a tile go: their position in the output and their slots in a staged tile.
struct __segment
{
  __offset_t __dest_;
  ::cuda::std::uint32_t __slot_;
  ::cuda::std::uint32_t __count_;
};

//! @brief Where the items of the @c _Parts parts of a tile go.
template <int _Parts>
struct __layout
{
  static_assert(_Parts >= 1 && _Parts <= 3);
  __segment __parts_[_Parts];
};

//! @brief Lays out a tile with @c __valid items and the packed @c __counts of its parts that follows @c __base items,
//! @c __prefix of them in the first two parts. With @c _Reverse the second part fills an output of @c __size items
//! from its end. The caller may move the slots of a part to match the alignment of its output.
template <int _Parts, bool _Reverse>
[[nodiscard]] _CCCL_API constexpr __layout<_Parts> __make_layout(
  [[maybe_unused]] __offset_t __size,
  [[maybe_unused]] __offset_t __base,
  [[maybe_unused]] ::cuda::std::uint32_t __valid,
  ::cuda::std::uint32_t __counts,
  const __offset_t (&__prefix)[2]) noexcept
{
  static_assert(!_Reverse || _Parts == 2);
  __layout<_Parts> __where{};
  const auto __first  = __counts & 0xffffu;
  __where.__parts_[0] = {__prefix[0], 0, __first};
  if constexpr (_Parts == 2)
  {
    const auto __rest         = __valid - __first;
    const __offset_t __before = __base - __prefix[0];
    __where.__parts_[1]       = {_Reverse ? __size - __before - __rest : __before, __first, __rest};
  }
  if constexpr (_Parts == 3)
  {
    const auto __second = __counts >> 16;
    __where.__parts_[1] = {__prefix[1], __first, __second};
    __where.__parts_[2] = {__base - __prefix[0] - __prefix[1], __first + __second, __valid - __first - __second};
  }
  return __where;
}
} // namespace __select

_CCCL_END_NAMESPACE_CUDA_COOP

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS)

#endif // _CUDA___COOP___SELECT_LAYOUT_H
