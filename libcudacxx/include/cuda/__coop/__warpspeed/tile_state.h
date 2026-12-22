//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___COOP___WARPSPEED_TILE_STATE_H
#define _CUDA___COOP___WARPSPEED_TILE_STATE_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#if _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS)

#  include <cuda/__cmath/pow2.h>
#  include <cuda/__memory/is_aligned.h>
#  include <cuda/__type_traits/is_trivially_copyable.h>
#  include <cuda/std/__cstddef/types.h>
#  include <cuda/std/__type_traits/always_false.h>
#  include <cuda/std/cstdint>

#  include <nv/target>
#  if !_CCCL_HAS_NV_ATOMIC_BUILTINS()
#    include <cuda/atomic>
#  endif // !_CCCL_HAS_NV_ATOMIC_BUILTINS()

#  include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_COOP

namespace __warpspeed
{
// The tile states of the lookahead, as the lookahead scan of CUB has them in cub/detail/warpspeed/look_ahead.cuh. The
// blocks of a grid publish the aggregate of each tile in its state, and their lookahead warps accumulate the
// aggregates of the tiles in front of a tile.

//! @brief Bytes of the largest object that one atomic access loads or stores.
[[nodiscard]] _CCCL_API _CCCL_CONSTEVAL ::cuda::std::size_t __max_native_atomic_size() noexcept
{
#  if _CCCL_CUDA_COMPILER(NVHPC)
  return 8;
#  else // ^^^ _CCCL_CUDA_COMPILER(NVHPC) ^^^ / vvv !_CCCL_CUDA_COMPILER(NVHPC)  vvv
  NV_IF_ELSE_TARGET(NV_PROVIDES_SM_90, (return 16;), (return 8;))
#  endif // !_CCCL_CUDA_COMPILER(NVHPC)
}

//! @brief Whether a tile has published its aggregate.
enum class __scan_state : ::cuda::std::uint32_t
{
  __empty          = 0,
  __tile_aggregate = 1,
};

template <class _AccumT>
struct __tile_state_unaligned
{
  __scan_state __state_;
  _AccumT __value_;
};

// some older nvcc versions do not evaluate next_power_of_two() at compile time when called inside an attribute, so we
// have to force constant evaluation by assigning the result to a template parameter
//! @brief The state of a tile: whether it has published its aggregate, and the aggregate.
template <class _AccumT,
          ::cuda::std::size_t _Alignment = ::cuda::next_power_of_two(sizeof(__tile_state_unaligned<_AccumT>))>
struct alignas(_Alignment) __tile_state : __tile_state_unaligned<_AccumT>
{};

//! @brief Whether one atomic access loads or stores an object of type @c _Tp.
template <class _Tp>
inline constexpr bool __is_native_atomic_v =
  sizeof(_Tp) <= ::cuda::__coop::__warpspeed::__max_native_atomic_size() && ::cuda::is_trivially_copyable_v<_Tp>;

// CUB publishes a tile state that is not a native atomic with a store of its aggregate and a release store of its
// state, which need the cache modifiers and the strong accesses of CUB. No cooperative algorithm has such tile states.
//! @brief Whether tile states of type @c _Tp can be published. Only device code tells for certain.
template <class _Tp>
inline constexpr bool __is_supported_tile_state_v = !_CCCL_DEVICE_COMPILATION() || ::cuda::std::__always_false_v<_Tp>;

// Device-scope atomic operations on plain integers in global memory. They use the compiler built-ins where available,
// because those compile a lot faster than <cuda/atomic>.
template <class _Tp>
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE _Tp __atomic_load_acquire(_Tp* __ptr) noexcept
{
#  if _CCCL_HAS_NV_ATOMIC_BUILTINS()
  _Tp __res;
  __nv_atomic_load(__ptr, &__res, __NV_ATOMIC_ACQUIRE, __NV_THREAD_SCOPE_DEVICE);
  return __res;
#  else // ^^^ _CCCL_HAS_NV_ATOMIC_BUILTINS() ^^^ / vvv !_CCCL_HAS_NV_ATOMIC_BUILTINS() vvv
  return ::cuda::atomic_ref<_Tp, ::cuda::std::thread_scope_device>{*__ptr}.load(::cuda::std::memory_order_acquire);
#  endif // !_CCCL_HAS_NV_ATOMIC_BUILTINS()
}

template <class _Tp>
_CCCL_DEVICE_API _CCCL_FORCEINLINE void __atomic_store_relaxed(_Tp* __ptr, _Tp __val) noexcept
{
#  if _CCCL_HAS_NV_ATOMIC_BUILTINS()
  __nv_atomic_store(__ptr, &__val, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
#  else // ^^^ _CCCL_HAS_NV_ATOMIC_BUILTINS() ^^^ / vvv !_CCCL_HAS_NV_ATOMIC_BUILTINS() vvv
  ::cuda::atomic_ref<_Tp, ::cuda::std::thread_scope_device>{*__ptr}.store(__val, ::cuda::std::memory_order_relaxed);
#  endif // !_CCCL_HAS_NV_ATOMIC_BUILTINS()
}

//! @brief Publishes the aggregate @c __aggr of the tile @c __index of @c __num_tiles tiles in its state.
template <class _AccumT>
_CCCL_DEVICE_API void __store_tile_aggregate(
  __tile_state<_AccumT>* __tile_states, __scan_state __state, _AccumT __aggr, int __index, int __num_tiles)
{
  _CCCL_ASSERT(::cuda::is_aligned(__tile_states, alignof(__tile_state<_AccumT>)), "");
  _CCCL_ASSERT(__index >= 0 && __index < __num_tiles, "Reading out of bounds tile state");

  if constexpr (__is_native_atomic_v<__tile_state<_AccumT>>)
  {
    static_assert(::cuda::is_power_of_two(sizeof(__tile_state<_AccumT>)));
    __tile_state<_AccumT> __tmp{__state, __aggr};

#  if _CCCL_HAS_NV_ATOMIC_BUILTINS()
    __nv_atomic_store(__tile_states + __index, &__tmp, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
#  else // ^^^ _CCCL_HAS_NV_ATOMIC_BUILTINS() ^^^ / vvv !_CCCL_HAS_NV_ATOMIC_BUILTINS() vvv
    ::cuda::atomic_ref<__tile_state<_AccumT>, ::cuda::std::thread_scope_device>{__tile_states[__index]}.store(
      __tmp, ::cuda::std::memory_order_relaxed);
#  endif // !_CCCL_HAS_NV_ATOMIC_BUILTINS()
  }
  else
  {
    static_assert(__is_supported_tile_state_v<_AccumT>,
                  "Tile states that take more than one native atomic access are not supported");
  }
}

//! @brief Returns the state of the tile @c __index of @c __num_tiles tiles.
template <class _AccumT>
_CCCL_DEVICE_API __tile_state<_AccumT>
__load_tile_aggregate(__tile_state<_AccumT>* __tile_states, int __index, int __num_tiles)
{
  _CCCL_ASSERT(::cuda::is_aligned(__tile_states, alignof(__tile_state<_AccumT>)), "");
  _CCCL_ASSERT(__index >= 0 && __index < __num_tiles, "Reading out of bounds tile state");

  __tile_state<_AccumT> __res;
  if constexpr (__is_native_atomic_v<__tile_state<_AccumT>>)
  {
    static_assert(::cuda::is_power_of_two(sizeof(__tile_state<_AccumT>)));
#  if _CCCL_HAS_NV_ATOMIC_BUILTINS()
    __nv_atomic_load(__tile_states + __index, &__res, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
#  else // ^^^ _CCCL_HAS_NV_ATOMIC_BUILTINS() ^^^ / vvv !_CCCL_HAS_NV_ATOMIC_BUILTINS() vvv
    __res = ::cuda::atomic_ref<__tile_state<_AccumT>, ::cuda::std::thread_scope_device>{__tile_states[__index]}.load(
      ::cuda::std::memory_order_relaxed);
#  endif // !_CCCL_HAS_NV_ATOMIC_BUILTINS()
  }
  else
  {
    static_assert(__is_supported_tile_state_v<_AccumT>,
                  "Tile states that take more than one native atomic access are not supported");
  }
  return __res;
}
} // namespace __warpspeed

_CCCL_END_NAMESPACE_CUDA_COOP

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS)

#endif // _CUDA___COOP___WARPSPEED_TILE_STATE_H
