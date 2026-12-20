// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

//! @file
//! The stages in the shared memory of a block that the tiles of the lookahead implementations of device-wide selection
//! and partitioning go through.

#pragma once

#include <cuda/__cccl_config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cub/detail/select_lookahead/tiles.cuh>
#include <cub/util_namespace.cuh>

#if _CUB_HAS_SELECT_LOOKAHEAD()
#  include <cuda/ptx>
#  include <cuda/std/cstdint>

#  include <nv/target>
#  if !_CCCL_HAS_NV_ATOMIC_BUILTINS()
#    include <cuda/__atomic/atomic.h>
#  endif // !_CCCL_HAS_NV_ATOMIC_BUILTINS()
#endif // _CUB_HAS_SELECT_LOOKAHEAD()

CUB_NAMESPACE_BEGIN

#if _CUB_HAS_SELECT_LOOKAHEAD()
namespace detail::select::lookahead
{
namespace ptx = ::cuda::ptx;

//! @brief Signals from one role of a block to the others that the tile of a stage has finished a step. A phase
//! completes once per tile of the stage, and a waiter names the phase by its parity. It is an mbarrier where they
//! exist. Before SM90 a phase completes with a single arrival.
struct phase_barrier
{
  ::cuda::std::uint64_t state;

  _CCCL_DEVICE_API _CCCL_FORCEINLINE void init([[maybe_unused]] ::cuda::std::uint32_t arrivals) noexcept
  {
    NV_IF_ELSE_TARGET(NV_PROVIDES_SM_90,
                      ({
                        ptx::mbarrier_init(&state, arrivals);
                        ptx::fence_proxy_async(ptx::space_shared);
                      }),
                      ({ state = 0; }));
  }

  _CCCL_DEVICE_API _CCCL_FORCEINLINE void arrive() noexcept
  {
    // Before SM90 the low bit is the parity of the current phase, which its only arrival completes
    NV_IF_ELSE_TARGET(NV_PROVIDES_SM_90, ({ (void) ptx::mbarrier_arrive(&state); }), ({ store(load() + 1); }));
  }

  //! @brief Arrives and lets the phase complete once the bulk copies that name the barrier have copied `bytes` bytes.
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void arrive_expect_tx([[maybe_unused]] ::cuda::std::uint32_t bytes) noexcept
  {
#  if __cccl_ptx_isa >= 860
    NV_IF_TARGET(NV_PROVIDES_SM_90,
                 (ptx::mbarrier_arrive_expect_tx(ptx::sem_release, ptx::scope_cta, ptx::space_shared, &state, bytes);));
#  endif // __cccl_ptx_isa >= 860
  }

  _CCCL_DEVICE_API _CCCL_FORCEINLINE void wait(unsigned parity) noexcept
  {
    NV_IF_ELSE_TARGET(
      NV_PROVIDES_SM_90,
      ({
        while (!ptx::mbarrier_try_wait_parity(&state, parity))
        {
        }
      }),
      ({
        while ((load() & 1u) == parity)
        {
        }
      }));
  }

  //! @brief Whether the phase is complete, without waiting for it.
  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE bool test(unsigned parity) noexcept
  {
    NV_IF_ELSE_TARGET(NV_PROVIDES_SM_90, ({ return ptx::mbarrier_test_wait_parity(&state, parity); }), ({
                        return (load() & 1u) != parity;
                      }));
  }

private:
  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE ::cuda::std::uint64_t load() noexcept
  {
#  if _CCCL_HAS_NV_ATOMIC_BUILTINS()
    ::cuda::std::uint64_t result;
    __nv_atomic_load(&state, &result, __NV_ATOMIC_ACQUIRE, __NV_THREAD_SCOPE_BLOCK);
    return result;
#  else // ^^^ _CCCL_HAS_NV_ATOMIC_BUILTINS() ^^^ / vvv !_CCCL_HAS_NV_ATOMIC_BUILTINS() vvv
    return ::cuda::atomic_ref<::cuda::std::uint64_t, ::cuda::thread_scope_block>{state}.load(
      ::cuda::std::memory_order_acquire);
#  endif // !_CCCL_HAS_NV_ATOMIC_BUILTINS()
  }

  _CCCL_DEVICE_API _CCCL_FORCEINLINE void store(::cuda::std::uint64_t value) noexcept
  {
#  if _CCCL_HAS_NV_ATOMIC_BUILTINS()
    __nv_atomic_store(&state, &value, __NV_ATOMIC_RELEASE, __NV_THREAD_SCOPE_BLOCK);
#  else // ^^^ _CCCL_HAS_NV_ATOMIC_BUILTINS() ^^^ / vvv !_CCCL_HAS_NV_ATOMIC_BUILTINS() vvv
    ::cuda::atomic_ref<::cuda::std::uint64_t, ::cuda::thread_scope_block>{state}.store(
      value, ::cuda::std::memory_order_release);
#  endif // !_CCCL_HAS_NV_ATOMIC_BUILTINS()
  }
};

//! @brief The stage that a role works on and the parity of the current phase of its barriers.
struct ring_cursor
{
  int stage       = 0;
  unsigned parity = 0;
  bool reused     = false;

  _CCCL_DEVICE_API _CCCL_FORCEINLINE void advance(int num_stages) noexcept
  {
    if (++stage == num_stages)
    {
      stage = 0;
      parity ^= 1u;
      reused = true;
    }
  }
};

//! @brief The slots of a stage: the items of a tile, then its output segments. None for tiles that are not staged.
template <class T, int Slots>
struct stage_slots
{
  alignas(16) T items[Slots];
};

template <class T>
struct stage_slots<T, 0>
{};

//! @brief A tile on its way through the block, whose `ComputeWarps` compute warps classify and pack it.
template <class T, int Slots, int ComputeWarps>
struct stage : stage_slots<T, Slots>
{
  unsigned counts[ComputeWarps]; // packed counts of the items of each compute warp
  unsigned offsets[ComputeWarps]; // packed counts of the tile in front of each compute warp
  unsigned total; // packed counts of the tile
  int tile; // index of the tile, not below the number of tiles once the input is exhausted
  offset_t prefix[2]; // number of items in front of the tile that go to the first and second output
  phase_barrier loaded; // the stage has a tile and, with a bulk copy, holds its items
  phase_barrier prefixed; // the prefix of the tile is known
  phase_barrier packed; // with a store warp: the compute warps are done with the tile
  phase_barrier empty; // the output of the tile is stored
};

//! @brief One output segment of a tile: `count` items that go to the position `dest` of their output. A stage holds
//! them from the slot `slot` on.
struct segment
{
  offset_t dest;
  int slot;
  int count;
};

//! @brief The output segments of a tile.
template <int NumSegments>
struct layout
{
  segment parts[NumSegments];
};
} // namespace detail::select::lookahead
#endif // _CUB_HAS_SELECT_LOOKAHEAD()

CUB_NAMESPACE_END
