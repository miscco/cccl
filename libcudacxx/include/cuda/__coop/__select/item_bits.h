//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___COOP___SELECT_ITEM_BITS_H
#define _CUDA___COOP___SELECT_ITEM_BITS_H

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
#  include <cuda/__coop/__select/layout.h>
#  include <cuda/__coop/tile_mapping.h>
#  include <cuda/std/__bit/popcount.h>
#  include <cuda/std/__cstddef/types.h>
#  include <cuda/std/cstdint>

#  include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_COOP

namespace __select
{
//! @brief One bit per item of a thread with @c _Items items. A word holds the bits of 32 items.
template <int _Items>
struct __item_bits
{
  static_assert(_Items > 0);
  static constexpr int __num_words = (_Items + 31) / 32;

  ::cuda::std::uint32_t __words_[__num_words];

  //! @brief The word that holds the bit of the item @c __i. The compiler does not derive that one word holds the bits
  //! of up to 32 items.
  [[nodiscard]] _CCCL_API static constexpr int __word_of([[maybe_unused]] int __i) noexcept
  {
    if constexpr (__num_words == 1)
    {
      return 0;
    }
    else
    {
      return __i / 32;
    }
  }

  //! @brief Whether the bit of the item @c __i is set.
  [[nodiscard]] _CCCL_API constexpr bool __test(int __i) const noexcept
  {
    return ((__words_[__word_of(__i)] >> (__i % 32)) & 1u) != 0;
  }

  //! @brief Whether the bit of any item is set.
  [[nodiscard]] _CCCL_API constexpr bool __any() const noexcept
  {
    ::cuda::std::uint32_t __bits = 0;
    _CCCL_PRAGMA_UNROLL_FULL()
    for (int __word = 0; __word < __num_words; ++__word)
    {
      __bits |= __words_[__word];
    }
    return __bits != 0;
  }

  //! @brief The number of set bits of the first @c __num_items items.
  [[nodiscard]] _CCCL_API constexpr ::cuda::std::uint32_t __count(int __num_items) const noexcept
  {
    ::cuda::std::uint32_t __sum = 0;
    _CCCL_PRAGMA_UNROLL_FULL()
    for (int __word = 0; __word < __num_words; ++__word)
    {
      if (32 * __word < __num_items)
      {
        // No bit is set behind the last item
        const auto __mask = __num_items >= 32 * (__word + 1) || __num_items >= _Items
                            ? ~::cuda::std::uint32_t{0}
                            : ::cuda::bitmask(0, __num_items - 32 * __word);
        __sum += static_cast<::cuda::std::uint32_t>(::cuda::std::popcount(__words_[__word] & __mask));
      }
    }
    return __sum;
  }

  //! @brief The bits of the @c _Count items from the item @c __start on.
  template <int _Count>
  [[nodiscard]] _CCCL_API constexpr ::cuda::std::uint32_t __field(int __start) const noexcept
  {
    static_assert(_Count > 0 && _Count <= 32);
    auto __bits = __words_[__word_of(__start)] >> (__start % 32);
    if constexpr (__num_words > 1)
    {
      if (__start % 32 + _Count > 32)
      { // the field ends in the next word
        __bits |= __words_[__word_of(__start) + 1] << (32 - __start % 32);
      }
    }
    constexpr auto __mask = ::cuda::bitmask(0, _Count);
    return __bits & __mask;
  }

  //! @brief Sets the bits of the @c _Count items from the item @c __start on that @c __field holds.
  template <int _Count>
  _CCCL_API constexpr void __set_field(int __start, ::cuda::std::uint32_t __field) noexcept
  {
    static_assert(_Count > 0 && _Count <= 32);
    __words_[__word_of(__start)] |= __field << (__start % 32);
    if constexpr (__num_words > 1)
    {
      if (__start % 32 + _Count > 32)
      { // the field ends in the next word
        __words_[__word_of(__start) + 1] |= __field >> (32 - __start % 32);
      }
    }
  }

  //! @brief Sets a field that lies within one word without indexing the words by @c __start: they stay in registers
  //! for a position that the compiler does not know.
  template <int _Count>
  _CCCL_API constexpr void __set_field_in_word(int __start, ::cuda::std::uint32_t __field) noexcept
  {
    static_assert(_Count > 0 && 32 % _Count == 0);
    _CCCL_PRAGMA_UNROLL_FULL()
    for (int __word = 0; __word < __num_words; ++__word)
    {
      __words_[__word] |= __word_of(__start) == __word ? __field << (__start % 32) : ::cuda::std::uint32_t{0};
    }
  }

  //! @brief Sets the bit of the item @c __i if @c __bit.
  _CCCL_API constexpr void __set(int __i, bool __bit) noexcept
  {
    __words_[__word_of(__i)] |= ::cuda::std::uint32_t{__bit} << (__i % 32);
  }
};

//! @brief Returns the items of the calling thread that lie within @c __bounds.
template <class _Index, ::cuda::std::size_t _Np, ::cuda::std::size_t _VecSize>
[[nodiscard]] _CCCL_API constexpr __item_bits<static_cast<int>(_Np)>
__valid_items(const __tile_mapping<_Index, _Np, _VecSize>& __mapping, __bounds_t __bounds) noexcept
{
  if constexpr (_Np <= 32)
  {
    return {{__mapping.valid_mask(__bounds)}};
  }
  else
  { // valid_mask() returns one word. The items of a vector fit into a word, so the vectors fill the words.
    static_assert(_VecSize <= 32, "a word holds the bits of the items of a vector");
    __item_bits<static_cast<int>(_Np)> __valid{};
    _CCCL_PRAGMA_UNROLL_FULL()
    for (int __i = 0; __i < static_cast<int>(_Np); __i += static_cast<int>(_VecSize))
    {
      __valid.template __set_field<static_cast<int>(_VecSize)>(
        __i, __mapping.__vector_mask(__bounds, __mapping.index(static_cast<::cuda::std::size_t>(__i))));
    }
    return __valid;
  }
}
} // namespace __select

_CCCL_END_NAMESPACE_CUDA_COOP

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS)

#endif // _CUDA___COOP___SELECT_ITEM_BITS_H
