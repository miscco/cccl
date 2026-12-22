//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___COOP___SELECT_STAGE_H
#define _CUDA___COOP___SELECT_STAGE_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#if _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS) && __cccl_ptx_isa >= 800

#  include <cuda/__barrier/barrier_arrive_tx.h>
#  include <cuda/__barrier/barrier_block_scope.h>
#  include <cuda/__coop/__select/ranks.h>
#  include <cuda/__coop/__select/tiles.h>
#  include <cuda/__coop/__select/tuning.h>
#  include <cuda/hierarchy>
#  include <cuda/ptx>
#  include <cuda/std/__atomic/scopes.h>
#  include <cuda/std/__chrono/duration.h>
#  include <cuda/std/cstdint>

#  include <nv/target>

#  include <cuda/std/__cccl/prologue.h>

// The stages in the shared memory of a block that the tiles of the cooperative select and partition go through.

_CCCL_BEGIN_NAMESPACE_CUDA_COOP

namespace __select
{
//! @brief Nanoseconds that a thread sleeps on a phase barrier before it tests the phase again.
inline constexpr ::cuda::std::uint32_t __phase_wait_ns = 1000;

//! @brief Signals from the group of one role of a block to the other roles that the tile of a stage has finished a
//! step. A phase completes once per tile of the stage when @c _Arrivals threads of the group have arrived: with one
//! arrival its first thread or the thread that issued the asynchronous operations of the phase, otherwise each of
//! its threads. A waiter names the phase by its parity.
template <int _Arrivals>
struct __phase_barrier
{
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void __init() noexcept
  {
    // a hidden friend of the barrier
    init(&__barrier_, _Arrivals);
    // The asynchronous operations that complete a phase see the barrier through their own proxy
    NV_IF_TARGET(NV_PROVIDES_SM_90, (::cuda::ptx::fence_proxy_async(::cuda::ptx::space_shared);));
  }

  //! @brief Arrives for @c __group, whose threads all call it.
  template <class _Group>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void __arrive(_Group __group) noexcept
  {
    if (__arrives(__group))
    {
      (void) __barrier_.arrive();
    }
  }

  //! @brief Arrives in the thread with @c __issuer set, which issued the asynchronous operations that name the
  //! barrier, and lets the phase complete once they have written @c __bytes bytes.
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void
  __arrive_expect_tx([[maybe_unused]] bool __issuer, [[maybe_unused]] ::cuda::std::uint32_t __bytes) noexcept
  {
    static_assert(_Arrivals == 1, "One thread issues the asynchronous operations of a phase");
#  if __cccl_ptx_isa >= 860
    NV_IF_TARGET(NV_PROVIDES_SM_90, ({
                   if (__issuer)
                   {
                     (void) ::cuda::device::barrier_arrive_tx(__barrier_, 1, __bytes);
                   }
                 }));
#  endif // __cccl_ptx_isa >= 860
  }

  _CCCL_DEVICE_API _CCCL_FORCEINLINE void __wait(::cuda::std::uint32_t __parity) noexcept
  {
    // On SM90 and newer the thread sleeps on the barrier between two tests. A test without a time limit returns at
    // once, and a warp that the compiler knows to be uniform repeats it without yielding to the other warps of the SM.
    // Before SM90 the wait of the barrier backs off: it reads a clock between the tests and sleeps
    NV_IF_ELSE_TARGET(
      NV_PROVIDES_SM_90,
      ({
        while (!::cuda::ptx::mbarrier_try_wait_parity(__handle(), __parity, ::cuda::std::uint32_t{__phase_wait_ns}))
        {
        }
      }),
      ({
        while (!__test(__parity))
        {
        }
      }));
  }

  //! @brief Whether the phase is complete, without waiting for it. The barrier has no test that never waits on SM90.
  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE bool __test(::cuda::std::uint32_t __parity) noexcept
  {
    NV_IF_ELSE_TARGET(NV_PROVIDES_SM_90, ({ return ::cuda::ptx::mbarrier_test_wait_parity(__handle(), __parity); }), ({
                        return __barrier_.try_wait_parity_for(__parity != 0, ::cuda::std::chrono::nanoseconds{0});
                      }));
  }

  //! @brief The mbarrier, for the asynchronous operations that complete its phase.
  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE ::cuda::std::uint64_t* __handle() noexcept
  {
    return ::cuda::device::barrier_native_handle(__barrier_);
  }

private:
  ::cuda::barrier<::cuda::thread_scope_block> __barrier_;

  //! @brief Whether the calling thread of @c __group arrives.
  template <class _Group>
  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE static bool __arrives(_Group __group) noexcept
  {
    if constexpr (_Arrivals == 1)
    {
      return ::cuda::gpu_thread.rank(__group) == 0;
    }
    else
    {
      static_assert(static_cast<int>(::cuda::gpu_thread.static_count(__group)) == _Arrivals,
                    "Every thread of the group arrives at the phase barrier");
      return true;
    }
  }
};

//! @brief The stage that a role works on and the parity of the current phase of its barriers.
struct __ring_cursor
{
  ::cuda::std::uint32_t __stage_  = 0;
  ::cuda::std::uint32_t __parity_ = 0;
  bool __reused_                  = false;

  _CCCL_DEVICE_API _CCCL_FORCEINLINE void __advance(::cuda::std::uint32_t __num_stages) noexcept
  {
    if (++__stage_ == __num_stages)
    {
      __stage_ = 0;
      __parity_ ^= 1u;
      __reused_ = true;
    }
  }
};

//! @brief The slots of a stage: the items of a tile, then its output segments. None for tiles that are not staged.
template <class _Tp, int _Slots>
struct __stage_slot_array
{
  alignas(16) _Tp __items_[_Slots];
};

template <class _Tp>
struct __stage_slot_array<_Tp, 0>
{};

//! @brief A tile on its way through the block, whose @c _ComputeWarps compute warps classify and pack it. Each of their
//! threads owns a vector of the tile in each of its @c _Rows rows.
template <class _Tp, int _Slots, int _ComputeWarps, int _Rows>
struct __stage : __stage_slot_array<_Tp, _Slots>
{
  ::cuda::__coop::__select::__storage<_ComputeWarps, _Rows> __ranks_;
  ::cuda::std::uint32_t __tile_; // index of the tile, not below the number of tiles once the input is exhausted
  __offset_t __prefix_[2]; // number of items in front of the tile that go to the first and second output
  __phase_barrier<1> __loaded_; // the stage has a tile and, with a bulk copy, holds its items
  __phase_barrier<1> __prefixed_; // the prefix of the tile is known
  __phase_barrier<_ComputeWarps * __warp_size> __packed_; // with a store warp: the compute warps are done with the tile
  __phase_barrier<1> __empty_; // the output of the tile is stored
};
} // namespace __select

_CCCL_END_NAMESPACE_CUDA_COOP

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS) && __cccl_ptx_isa >= 800

#endif // _CUDA___COOP___SELECT_STAGE_H
