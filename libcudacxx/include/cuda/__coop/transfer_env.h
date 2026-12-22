//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___COOP_TRANSFER_ENV_H
#define _CUDA___COOP_TRANSFER_ENV_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#if _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS)

#  include <cuda/__execution/guarantee.h>
#  include <cuda/__execution/property_query.h>
#  include <cuda/__memory/__max_memory_access_width.h>
#  include <cuda/__memory/is_valid_alignment.h>
#  include <cuda/std/__concepts/concept_macros.h>
#  include <cuda/std/__cstddef/types.h>
#  include <cuda/std/__execution/env.h>
#  include <cuda/std/__numeric/gcd_lcm.h>
#  include <cuda/std/__type_traits/remove_cvref.h>

#  include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_COOP

//! @brief A query of a transfer. It follows the memory operand through forwarding environments.
template <class _Query>
struct __transfer_query : ::cuda::std::execution::__basic_query<_Query>
{
  [[nodiscard]] _CCCL_API static constexpr bool query(::cuda::std::execution::forwarding_query_t) noexcept
  {
    return true;
  }
};

//! @brief Queries the alignment of the memory operand. The guarantees of an environment answer it.
struct get_alignment_t : __transfer_query<get_alignment_t>
{};

//! @brief Queries the widest access of a transfer in bytes.
struct get_access_width_t : __transfer_query<get_access_width_t>
{};

//! @brief Queries the cache preference for loads from the memory operand.
struct get_load_cache_t : __transfer_query<get_load_cache_t>
{};

_CCCL_GLOBAL_CONSTANT get_alignment_t get_alignment{};
_CCCL_GLOBAL_CONSTANT get_access_width_t get_access_width{};
_CCCL_GLOBAL_CONSTANT get_load_cache_t get_load_cache{};

//! @brief Promises that the memory operand is aligned to at least @c _Alignment bytes, so that accesses up to that
//! width test no alignment. Pass it inside @c cuda::execution::guarantee.
template <::cuda::std::size_t _Alignment>
struct alignment_t : ::cuda::execution::__guarantee
{
  static_assert(::cuda::__is_valid_alignment(_Alignment), "the alignment must be a power of two");
  using property_keys                        = ::cuda::execution::property_key_list<get_alignment_t>;
  static constexpr ::cuda::std::size_t value = _Alignment;

  [[nodiscard]] _CCCL_API constexpr alignment_t query(get_alignment_t) const noexcept
  {
    return {};
  }
};

//! @brief Limits the accesses of a transfer to @c _Width bytes. A width of one byte accesses item by item.
template <::cuda::std::size_t _Width>
struct access_width_t
{
  static_assert(::cuda::__is_valid_alignment(_Width), "the access width must be a power of two");
  using property_keys                        = ::cuda::execution::property_key_list<get_access_width_t>;
  static constexpr ::cuda::std::size_t value = _Width;

  [[nodiscard]] _CCCL_API constexpr access_width_t query(get_access_width_t) const noexcept
  {
    return {};
  }
};

template <bool _EvictFirst>
struct __load_cache_t
{
  using property_keys         = ::cuda::execution::property_key_list<get_load_cache_t>;
  static constexpr bool value = _EvictFirst;

  [[nodiscard]] _CCCL_API constexpr __load_cache_t query(get_load_cache_t) const noexcept
  {
    return {};
  }
};

//! @brief Promises @c _Alignment bytes of alignment and limits the accesses to that width.
template <::cuda::std::size_t _Alignment>
struct overaligned_t
{
  static_assert(::cuda::__is_valid_alignment(_Alignment), "the alignment must be a power of two");
  using property_keys = ::cuda::execution::property_key_list<::cuda::execution::__get_guarantees_t, get_access_width_t>;

  [[nodiscard]] _CCCL_API constexpr alignment_t<_Alignment> query(::cuda::execution::__get_guarantees_t) const noexcept
  {
    return {};
  }

  [[nodiscard]] _CCCL_API constexpr access_width_t<_Alignment> query(get_access_width_t) const noexcept
  {
    return {};
  }
};

//! @brief Accesses individual items without testing alignment.
struct element_aligned_t : access_width_t<1>
{};

//! @brief Promises alignment to the widest eligible access, as tested by @c is_vector_aligned.
struct vector_aligned_t : overaligned_t<::cuda::__max_memory_access_width>
{};

template <::cuda::std::size_t _Alignment>
_CCCL_GLOBAL_CONSTANT alignment_t<_Alignment> alignment{};
template <::cuda::std::size_t _Width>
_CCCL_GLOBAL_CONSTANT access_width_t<_Width> access_width{};
template <::cuda::std::size_t _Alignment>
_CCCL_GLOBAL_CONSTANT overaligned_t<_Alignment> overaligned{};
_CCCL_GLOBAL_CONSTANT element_aligned_t element_aligned{};
_CCCL_GLOBAL_CONSTANT vector_aligned_t vector_aligned{};

namespace load_cache
{
//! @brief Uses the ordinary cache behavior of a load.
using normal_t = __load_cache_t<false>;
//! @brief Prefers global loads that evict their L1 cache lines first, where the target supports them.
using evict_first_t = __load_cache_t<true>;
_CCCL_GLOBAL_CONSTANT normal_t normal{};
_CCCL_GLOBAL_CONSTANT evict_first_t evict_first{};
} // namespace load_cache

//! @brief Whether @c _Env is an environment. Anything else in its place is the fill value of a load.
template <class _Env>
inline constexpr bool __is_transfer_env_v =
  ::cuda::std::execution::__detail::__has_property_keys<_Env>
  || ::cuda::std::execution::__queryable_with<const _Env&, ::cuda::execution::__get_guarantees_t>
  || ::cuda::std::execution::__queryable_with<const _Env&, get_access_width_t>
  || ::cuda::std::execution::__queryable_with<const _Env&, get_load_cache_t>;

//! @brief The settings that @c _Env selects for a transfer. They follow from the types of its answers alone, so no
//! query is evaluated.
template <class _Env>
struct __transfer_options
{
  static_assert(!::cuda::std::execution::__queryable_with<const _Env&, get_alignment_t>,
                "alignment must be passed inside cuda::execution::guarantee");

  template <class _Queryable, class _Query, class _Default>
  using __answer_t _CCCL_NODEBUG =
    ::cuda::std::remove_cvref_t<::cuda::std::execution::__query_result_or_t<const _Queryable&, _Query, _Default>>;

  using __guarantees_t _CCCL_NODEBUG =
    __answer_t<_Env, ::cuda::execution::__get_guarantees_t, ::cuda::std::execution::env<>>;

  //! Accesses up to this width test no alignment.
  static constexpr ::cuda::std::size_t __alignment = __answer_t<__guarantees_t, get_alignment_t, alignment_t<1>>::value;

  //! No access is wider.
  static constexpr ::cuda::std::size_t __max_width =
    __answer_t<_Env, get_access_width_t, access_width_t<::cuda::__max_memory_access_width>>::value;

  //! Loads from global memory evict their L1 cache lines first.
  static constexpr bool __evict_first = __answer_t<_Env, get_load_cache_t, load_cache::normal_t>::value;
};

//! @brief The transfer settings of @c _Env for an operand that lies @c _ByteOffset bytes behind the one it describes.
template <class _Env, ::cuda::std::size_t _ByteOffset>
struct __offset_env
{
  using __options _CCCL_NODEBUG = __transfer_options<_Env>;
  using property_keys =
    ::cuda::execution::property_key_list<::cuda::execution::__get_guarantees_t, get_access_width_t, get_load_cache_t>;

  [[nodiscard]] _CCCL_API constexpr alignment_t<::cuda::std::gcd(__options::__alignment, _ByteOffset)>
    query(::cuda::execution::__get_guarantees_t) const noexcept
  {
    return {};
  }

  [[nodiscard]] _CCCL_API constexpr access_width_t<__options::__max_width> query(get_access_width_t) const noexcept
  {
    return {};
  }

  [[nodiscard]] _CCCL_API constexpr __load_cache_t<__options::__evict_first> query(get_load_cache_t) const noexcept
  {
    return {};
  }
};

//! @brief Returns the transfer settings of @c __env for an operand at a byte offset, where the guaranteed alignment
//! is gcd(alignment, @c _ByteOffset). A divisor of a dynamic offset is a safe choice.
_CCCL_TEMPLATE(::cuda::std::size_t _ByteOffset, class _Env)
_CCCL_REQUIRES(__is_transfer_env_v<_Env>)
[[nodiscard]] _CCCL_API constexpr __offset_env<_Env, _ByteOffset> offset_alignment(const _Env&) noexcept
{
  return {};
}

_CCCL_END_NAMESPACE_CUDA_COOP

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS)
#endif // _CUDA___COOP_TRANSFER_ENV_H
