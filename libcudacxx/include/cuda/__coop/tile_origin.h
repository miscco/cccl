//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___COOP_TILE_ORIGIN_H
#define _CUDA___COOP_TILE_ORIGIN_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#if _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS)

#  include <cuda/std/__cstddef/types.h>
#  include <cuda/std/__type_traits/is_nothrow_move_constructible.h>

#  include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_COOP

//! @brief Associates an iterator with a logical tile position without forming an earlier iterator.
template <class _It>
struct tile_origin_t
{
  _It __first_;
  ::cuda::std::size_t __position_;
};

//! @brief Places @c __first at @c __position; preceding tile positions are invalid.
//! Bounds still supply the upper limit. Alignment options describe @c __first.
template <class _It>
[[nodiscard]] _CCCL_API constexpr tile_origin_t<_It>
tile_origin(_It __first, ::cuda::std::size_t __position) noexcept(::cuda::std::is_nothrow_move_constructible_v<_It>)
{
  return {static_cast<_It&&>(__first), __position};
}

template <class _It>
struct __tile_iterator
{
  using type _CCCL_NODEBUG = _It;
};

template <class _It>
struct __tile_iterator<tile_origin_t<_It>>
{
  using type _CCCL_NODEBUG = _It;
};

template <class _It>
using __tile_iterator_t _CCCL_NODEBUG = typename __tile_iterator<_It>::type;

_CCCL_END_NAMESPACE_CUDA_COOP

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS)
#endif // _CUDA___COOP_TILE_ORIGIN_H
