//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___COOP___WARPSPEED_WARP_REDUCE_H
#define _CUDA___COOP___WARPSPEED_WARP_REDUCE_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#if _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS)

#  include <cuda/__utility/static_for.h>
#  include <cuda/__warp/warp_shuffle.h>
#  include <cuda/std/__cstddef/types.h>
#  include <cuda/std/array>
#  include <cuda/std/cstdint>

#  include <nv/target>

#  include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_COOP

namespace __warpspeed
{
// The sums over the lanes of a warp that the lookahead takes, as cub::WarpReduce and cub::detail::warp_redux compute
// them.

//! @brief Returns the 32-bit words of @c __value, the lowest first.
template <::cuda::std::size_t _NumWords>
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE ::cuda::std::array<unsigned, _NumWords>
__to_words(const ::cuda::std::uint64_t __value) noexcept
{
  constexpr auto __word_bits = 32;
  ::cuda::std::array<unsigned, _NumWords> __result{};
  for (::cuda::std::size_t __word = 0; __word < _NumWords; ++__word)
  {
    __result[__word] = static_cast<unsigned>(__value >> (__word * __word_bits));
  }
  return __result;
}

//! @brief Returns the integer that the 32-bit words of @c __words make, the lowest first.
template <::cuda::std::size_t _Size>
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE ::cuda::std::uint64_t
__from_words(const ::cuda::std::array<unsigned, _Size>& __words) noexcept
{
  constexpr auto __word_bits = 32;
  ::cuda::std::uint64_t __result{};
  for (::cuda::std::size_t __word = 0; __word < _Size; ++__word)
  {
    __result |= static_cast<::cuda::std::uint64_t>(__words[__word]) << (__word * __word_bits);
  }
  return __result;
}

#  if _CCCL_HOST_COMPILATION() || (_CCCL_PTX_ARCH() >= 800)
//! @brief Returns the sum of the values of the lanes of the calling warp in @c __mask. Requires SM80.
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE ::cuda::std::uint32_t
__warp_redux_plus(const ::cuda::std::uint32_t __value, const ::cuda::std::uint32_t __mask) noexcept
{
  return ::__reduce_add_sync(__mask, __value);
}

//! @brief Returns the sum of the values of the lanes of the calling warp in @c __mask. Requires SM80.
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE ::cuda::std::uint64_t
__warp_redux_plus(const ::cuda::std::uint64_t __value, const ::cuda::std::uint32_t __mask) noexcept
{
  const auto [__low, __high] = ::cuda::__coop::__warpspeed::__to_words<2>(__value);
  // The following algorithms implements (multi-precision) column addition with deferred carry propagation, see
  // https://eprint.iacr.org/2019/794.pdf#page=10 for more details.
  // the core idea is to split the inputs in columns (bit ranges) where the overflow is not possible.
  // Base 10 example:
  //    78
  // +  67
  // +  59
  // -----
  //   204
  //
  // For the binary case, we split each value in three:
  //  - 32-bit high: 32-63 bits
  //  - 8-bit  low1: 24-31 bits
  //  - 24-bit low0: 0-24 bits
  // we can compute the reduction of each column independently, avoiding overflows, and then combine the results.

  const auto __low1 = __low >> 24; // high 8 bits
  const auto __low0 = __low & 0x00FFFFFFu; // low 24 bits

  // the following reductions cannot overflow
  const auto __low0_sum = ::__reduce_add_sync(__mask, __low0);
  const auto __low1_sum = ::__reduce_add_sync(__mask, __low1);
  const auto __low_sum  = __low1_sum + (__low0_sum >> 24); // the carry of low0_sum is added to low1_sum (24-31 bits)

  // concatenate the first 24 bits of low0_sum (0x210) with the last 8 bits of carry (0x4000)
  const auto __ret_lo = ::__byte_perm(__low0_sum, __low_sum, 0x4210);
  const auto __ret_hi = ::__reduce_add_sync(__mask, __high) + (__low_sum >> 8); // low_sum >> 8 is the carry of the low
                                                                                // bits

  return ::cuda::__coop::__warpspeed::__from_words<2>(::cuda::std::array<::cuda::std::uint32_t, 2>{__ret_lo, __ret_hi});
}
#  endif // _CCCL_HOST_COMPILATION() || (_CCCL_PTX_ARCH() >= 800)

//! @brief Returns the sum of the values of all lanes of the calling warp.
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE ::cuda::std::uint32_t __warp_sum(::cuda::std::uint32_t __value) noexcept
{
  NV_IF_TARGET(NV_PROVIDES_SM_80, (return ::cuda::__coop::__warpspeed::__warp_redux_plus(__value, 0xffffffffu);))
  // Before SM80 the lanes reduce their values with shuffles
  ::cuda::static_for<5>([&](const int __step) {
    const ::cuda::std::uint32_t __peer = ::cuda::device::warp_shuffle_down<32>(__value, 1u << __step, 0xffffffffu).data;
    __value                            = __value + __peer;
  });
  return __value;
}
} // namespace __warpspeed

_CCCL_END_NAMESPACE_CUDA_COOP

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS)

#endif // _CUDA___COOP___WARPSPEED_WARP_REDUCE_H
