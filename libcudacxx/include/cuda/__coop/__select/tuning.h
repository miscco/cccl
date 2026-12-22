//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA___COOP___SELECT_TUNING_H
#define _CUDA___COOP___SELECT_TUNING_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/__cmath/clamp.h>
#include <cuda/__cmath/round_up.h>
#include <cuda/__device/compute_capability.h>
#include <cuda/std/__algorithm/max.h>
#include <cuda/std/__algorithm/min.h>
#include <cuda/std/__numeric/gcd_lcm.h>
#include <cuda/std/__type_traits/is_trivially_assignable.h>
#include <cuda/std/__type_traits/is_trivially_copyable.h>

#include <cuda/std/__cccl/prologue.h>

// The tuning of the cooperative select and partition. The host computes the launch of their kernels from it, so that
// it does not depend on the cooperative groups.

_CCCL_BEGIN_NAMESPACE_CUDA_COOP

//! How the cooperative select and partition move the tiles of the input to the output. Vector accesses and bulk copies
//! need contiguous sequences of a trivially copyable type that fills 16-byte vectors. The items of the other sequences
//! are accessed one by one.
enum class select_copy
{
  direct, //!< The threads of the compute warps keep their items and write each to its position of the output. For
          //!< items that are too large for shared memory. Items that are not trivially copyable always take it.
  vectorized, //!< The compute warps load the tiles into shared memory and store them from there with vector accesses
  bulk //!< One warp loads the tiles into shared memory and one warp stores them with bulk copies. Requires SM90+ and a
       //!< CUDA Toolkit with PTX ISA 8.6, for SM120 CUDA 13.4.
};

//! How the blocks of the cooperative select and partition claim the tiles of the input.
enum class select_claim
{
  counter, //!< From an atomic counter: every block gets the tiles that it asks for
  launch_control, //!< Cancel physical blocks and assign logical tickets to running workers. Requires SM100+ and PTX
                  //!< ISA 8.6.
  fixed_stride //!< Running blocks take a rank and process tiles at a common stride. Single locality domain only.
};

namespace __select
{
//! @brief Number of threads of a warp, as the @c int that the tunings compute with.
inline constexpr int __warp_size = 32;

//! @brief The most rows of a tile, and the most items of a thread in a row: a word holds one bit for each of them.
inline constexpr int __max_rows      = 8;
inline constexpr int __max_row_items = 32;
} // namespace __select

//! The tuning of the cooperative select and partition
struct select_tuning
{
  int compute_warps    = 8; //!< Number of warps that classify and pack the items of a tile
  int items_per_thread = 20; //!< Number of items of each thread of the compute warps: at most 32 in each row. Where
                             //!< 16-byte vectors hold whole items, a multiple of the number of items of a vector.
  //! Number of rows of a tile that goes through a stage in 16-byte vectors: at most 8. The compute threads own the
  //! items of a row in turns, `items_per_thread / rows` consecutive items each, which are whole vectors and at most 32
  //! items. More rows put neighbouring lanes closer together in a stage, and every row is ranked on its own. Other
  //! tiles have one row.
  int rows   = 1;
  int stages = 2; //!< Number of tiles that a block keeps in shared memory. A block gets fewer
                  //!< where they do not fit, as in every launch from the device.
  //! Number of blocks that must fit on an SM. The registers of a thread decide how many blocks an SM holds: the
  //! compiler keeps them low enough for this number and spills what does not fit. Zero leaves the registers to the
  //! compiler.
  int min_blocks_per_sm          = 0;
  int lookahead_items_per_thread = 4; //!< Number of tile states that each thread of the lookahead warp reads at once
  select_copy copy               = select_copy::vectorized; //!< How the tiles are loaded and stored
  int l2_prefetch_bytes          = 0; //!< Out of place, a bulk load brings the tile this many bytes behind it into L2
  bool l2_prefetch_claimed       = false; //!< Out of place, the load warp brings a tile into L2 before vector loads
  bool evict_first               = false; //!< For vector loads from PTX ISA 8.3: L1 evicts the loaded lines first
  select_claim claim             = select_claim::counter; //!< How the blocks claim the tiles
  //! For @p counter: number of locality domains of the device. With more than one, each has a counter that hands the
  //! tiles of its memory to its blocks.
  int locality_domains = 1;
  //! Number of bytes after which the memory of the input changes to the next locality domain: a multiple of 16
  int locality_stripe_bytes = 2 << 20;
  //! Number of times that a block with room for a tile looks at an unclaimed tile of a locality domain that runs no
  //! block before it takes that tile
  int locality_patience = 2048;

  //! The number of items of a tile
  [[nodiscard]] _CCCL_API constexpr int tile_size() const noexcept
  {
    return compute_warps * __select::__warp_size * items_per_thread;
  }

  //! The number of threads of a block: the compute warps, a load warp, a lookahead warp and, for bulk copies, a store
  //! warp
  [[nodiscard]] _CCCL_API constexpr int block_threads() const noexcept
  {
    return (compute_warps + (copy == select_copy::bulk ? 3 : 2)) * __select::__warp_size;
  }

  [[nodiscard]] _CCCL_API friend constexpr bool
  operator==(const select_tuning& __lhs, const select_tuning& __rhs) noexcept
  {
    return __lhs.compute_warps == __rhs.compute_warps && __lhs.items_per_thread == __rhs.items_per_thread
        && __lhs.rows == __rhs.rows && __lhs.stages == __rhs.stages
        && __lhs.min_blocks_per_sm == __rhs.min_blocks_per_sm
        && __lhs.lookahead_items_per_thread == __rhs.lookahead_items_per_thread && __lhs.copy == __rhs.copy
        && __lhs.l2_prefetch_bytes == __rhs.l2_prefetch_bytes && __lhs.l2_prefetch_claimed == __rhs.l2_prefetch_claimed
        && __lhs.evict_first == __rhs.evict_first && __lhs.claim == __rhs.claim
        && __lhs.locality_domains == __rhs.locality_domains
        && __lhs.locality_stripe_bytes == __rhs.locality_stripe_bytes
        && __lhs.locality_patience == __rhs.locality_patience;
  }

  [[nodiscard]] _CCCL_API friend constexpr bool
  operator!=(const select_tuning& __lhs, const select_tuning& __rhs) noexcept
  {
    return !(__lhs == __rhs);
  }
};

namespace __select
{
//! @brief Whether the compiler compiles the bulk copies of the algorithms for a compute capability.
[[nodiscard]] _CCCL_API constexpr bool __has_bulk_copies([[maybe_unused]] ::cuda::compute_capability __cc) noexcept
{
#if __cccl_ptx_isa >= 860 // bulk copies need PTX ISA 8.6
#  if _CCCL_CUDACC_BELOW(13, 4)
  if (__cc == ::cuda::compute_capability{12, 0})
  { // the compiler computes a wrong address for bulk stores on SM120: https://github.com/NVIDIA/cccl/issues/8528
    return false;
  }
#  endif // _CCCL_CUDACC_BELOW(13, 4)
  return __cc >= ::cuda::compute_capability{9, 0};
#else // ^^^ __cccl_ptx_isa >= 860 ^^^ / vvv __cccl_ptx_isa < 860 vvv
  return false;
#endif // __cccl_ptx_isa < 860
}

//! @brief Whether the compiler compiles the launch control of the algorithms for a compute capability.
[[nodiscard]] _CCCL_API constexpr bool __has_launch_control([[maybe_unused]] ::cuda::compute_capability __cc) noexcept
{
#if __cccl_ptx_isa >= 860 // the launch control needs PTX ISA 8.6
  return __cc >= ::cuda::compute_capability{10, 0};
#else // ^^^ __cccl_ptx_isa >= 860 ^^^ / vvv __cccl_ptx_isa < 860 vvv
  return false;
#endif // __cccl_ptx_isa < 860
}

//! @brief The items of a thread that take the bytes of @c __nominal_4B_items_per_thread 4-byte items, in whole
//! vectors and at most @c __max_items. Only items that fill 16-byte vectors have rows, so the others are at most the
//! items of one row.
[[nodiscard]] _CCCL_API constexpr int
__items_per_thread(int __nominal_4B_items_per_thread, int __item_size, int __max_items = __max_row_items) noexcept
{
  const int __vec_items = 16 % __item_size == 0 ? 16 / __item_size : 1;
  const int __limit     = 16 % __item_size == 0 ? __max_items : (::cuda::std::min) (__max_items, int{__max_row_items});
  const int __items     = ::cuda::clamp(__nominal_4B_items_per_thread * 4 / __item_size, 1, __limit);
  return (::cuda::std::max) (__items - __items % __vec_items, __vec_items);
}

//! @brief The fewest rows of at most 32 items for which the lanes of a warp share a bank of a stage with the fewest
//! other lanes: with three for a row of an odd number of 16-byte vectors, and with twice as many lanes for every
//! factor of two in that number.
[[nodiscard]] _CCCL_API constexpr int __fewest_rows(int __thread_items, int __item_size) noexcept
{
  if (16 % __item_size != 0)
  { // the items of a thread are not whole vectors
    return 1;
  }
  const int __num_vectors = __thread_items / (16 / __item_size);
  int __fewest            = 1;
  int __fewest_factor     = 0; // the largest power of two that divides the vectors of a row
  for (int __num_rows = 1; __num_rows <= __max_rows; ++__num_rows)
  {
    if (__num_vectors % __num_rows != 0 || __thread_items / __num_rows > __max_row_items)
    {
      continue;
    }
    const int __row_vectors = __num_vectors / __num_rows;
    const int __factor      = __row_vectors & -__row_vectors;
    if (__fewest_factor == 0 || __factor < __fewest_factor)
    {
      __fewest        = __num_rows;
      __fewest_factor = __factor;
    }
  }
  return __fewest;
}

//! @brief Whether a compute capability is SM107: an SM runs 1024 threads, and the blocks belong to locality domains.
[[nodiscard]] _CCCL_API constexpr bool __is_sm107(::cuda::compute_capability __cc) noexcept
{
  return __cc >= ::cuda::compute_capability{10, 7} && __cc < ::cuda::compute_capability{11, 0};
}

//! @brief The default tuning of a compute capability for a select of items of @c __item_size bytes.
[[nodiscard]] _CCCL_API constexpr select_tuning
__default_tuning(::cuda::compute_capability __cc, int __item_size) noexcept
{
  select_tuning __tuning{};
  int __nominal_4B_items_per_thread = __tuning.items_per_thread;
  // Compute warps that load and store their tile gain nothing from more than 32 items of a thread
  int __max_items       = __max_row_items;
  const bool __is_sm107 = ::cuda::__coop::__select::__is_sm107(__cc);
  if (::cuda::__coop::__select::__has_bulk_copies(__cc))
  { // The tiles of 1- and 2-byte items have the bytes of the tiles of 4-byte items: 112 and 56 items of a thread
    __nominal_4B_items_per_thread = 28;
    __max_items                   = __max_rows * __max_row_items;
    __tuning.stages               = 3;
    __tuning.copy                 = select_copy::bulk;
    if (__cc < ::cuda::compute_capability{10, 0})
    { // SM90 gains from the prefetch for every item size
      __tuning.l2_prefetch_bytes = 16 << 10;
    }
    if ((__item_size <= 2 && __cc < ::cuda::compute_capability{12, 0}) || __is_sm107)
    { // Two blocks fit into an SM. Unbound, larger tiles and some SM107 kernels take the registers of the second.
      __tuning.min_blocks_per_sm = 2;
    }
  }
  else if (__cc == ::cuda::compute_capability{8, 0})
  { // Two blocks fill an SM. The classification bounds 1-byte items, so they get more compute warps.
    __tuning.compute_warps       = __item_size == 1 ? 16 : 12;
    __tuning.min_blocks_per_sm   = 2;
    __tuning.l2_prefetch_claimed = true;
  }
  // The blocks of SM107 belong to locality domains. A block cannot ask the launch control for a tile of its domain.
  if (::cuda::__coop::__select::__has_launch_control(__cc) && !__is_sm107)
  {
    __tuning.claim = select_claim::launch_control;
  }
  if (__is_sm107)
  {
    __tuning.locality_domains = 2;
  }
  __tuning.items_per_thread =
    ::cuda::__coop::__select::__items_per_thread(__nominal_4B_items_per_thread, __item_size, __max_items);
  __tuning.rows = ::cuda::__coop::__select::__fewest_rows(__tuning.items_per_thread, __item_size);
  constexpr int __max_staged_item_size = 64;
  if (__item_size > __max_staged_item_size)
  {
    __tuning.copy = select_copy::direct;
  }
  if (__cc == ::cuda::compute_capability{12, 0} && __tuning.copy == select_copy::bulk)
  { // Avoid a dependent global claim between consecutive bulk copies.
    __tuning.claim = select_claim::fixed_stride;
  }
  return __tuning;
}

//! @brief Gives the threads of @c __tuning at most @c __max_items items, which are whole 16-byte vectors.
[[nodiscard]] _CCCL_API constexpr select_tuning
__limit_items_per_thread(select_tuning __tuning, int __item_size, int __max_items) noexcept
{
  __tuning.items_per_thread = (::cuda::std::min) (__tuning.items_per_thread, __max_items);
  __tuning.rows             = ::cuda::__coop::__select::__fewest_rows(__tuning.items_per_thread, __item_size);
  return __tuning;
}

//! @brief The default tuning of a compute capability for a partition of items of @c __item_size bytes.
[[nodiscard]] _CCCL_API constexpr select_tuning
__default_partition_tuning(::cuda::compute_capability __cc, int __item_size) noexcept
{
  select_tuning __tuning = ::cuda::__coop::__select::__default_tuning(__cc, __item_size);
  if (__item_size > 2 || !::cuda::__coop::__select::__has_bulk_copies(__cc))
  { // only 1- and 2-byte items have larger tiles in a select
    return __tuning;
  }
  // An SM of SM120 holds one block of the larger tiles, and a partition gains nothing from them at any input size
  int __max_items = __max_row_items;
  if (::cuda::__coop::__select::__is_sm107(__cc))
  { // An SM holds two blocks. More than 64 1-byte items of a thread are slower.
    __max_items = 2 * __max_row_items;
  }
  else if (__cc < ::cuda::compute_capability{12, 0})
  { // Three blocks of tiles with 64 bytes of a thread keep up with two blocks of the larger tiles and start faster
    __max_items                = 64 / __item_size;
    __tuning.min_blocks_per_sm = 3;
  }
  return ::cuda::__coop::__select::__limit_items_per_thread(__tuning, __item_size, __max_items);
}

//! @brief The default tuning of a compute capability for a three-way partition of items of @c __item_size bytes.
[[nodiscard]] _CCCL_API constexpr select_tuning
__default_three_way_tuning(::cuda::compute_capability __cc, int __item_size) noexcept
{
  select_tuning __tuning = ::cuda::__coop::__select::__default_partition_tuning(__cc, __item_size);
  if (__cc == ::cuda::compute_capability{8, 6} && __item_size == 4)
  { // Smaller tiles let more blocks classify a second tile while the first prefix is pending.
    __tuning.compute_warps    = 11;
    __tuning.items_per_thread = 12;
    __tuning.rows             = ::cuda::__coop::__select::__fewest_rows(12, __item_size);
  }
  if (::cuda::__coop::__select::__is_sm107(__cc))
  { // With three classes, more than 32 items of a thread are slower at every input size
    __tuning = ::cuda::__coop::__select::__limit_items_per_thread(__tuning, __item_size, __max_row_items);
  }
  return __tuning;
}

//! @brief Whether 16-byte vectors hold whole items, which vector accesses and bulk copies require.
[[nodiscard]] _CCCL_API constexpr bool
__word_like(int __item_size, int __item_alignment, bool __trivially_copyable) noexcept
{
  return __trivially_copyable && __item_size == __item_alignment && 16 % __item_size == 0;
}

//! @brief Whether items of type @c _Tp can go through a stage. A stage is raw memory, so an assignment to it must not
//! run code of the user, which @c is_trivially_copyable alone does not rule out.
template <class _Tp>
inline constexpr bool __can_stage_v =
  ::cuda::std::is_trivially_copyable_v<_Tp> && ::cuda::std::is_trivially_assignable_v<_Tp&, _Tp&>
  && ::cuda::std::is_trivially_assignable_v<_Tp&, const _Tp&>;

//! @brief Gives @c __tuning a copy and a tile that items of type @c _Tp allow, so that no block has a store warp
//! without bulk copies and no thread more items than its rows hold.
template <class _Tp>
[[nodiscard]] _CCCL_API constexpr select_tuning __adapt_to_items(select_tuning __tuning) noexcept
{
  if constexpr (!__can_stage_v<_Tp> || alignof(_Tp) > 16)
  {
    __tuning.copy = select_copy::direct;
  }
  else if (__tuning.copy == select_copy::bulk
           && !::cuda::__coop::__select::__word_like(sizeof(_Tp), alignof(_Tp), __can_stage_v<_Tp>))
  {
    __tuning.copy = select_copy::vectorized;
  }
  if (__tuning.copy == select_copy::direct
      || !::cuda::__coop::__select::__word_like(sizeof(_Tp), alignof(_Tp), __can_stage_v<_Tp>))
  { // the items of a thread are not whole vectors of a stage, so they are one row
    __tuning.items_per_thread = (::cuda::std::min) (__tuning.items_per_thread, int{__max_row_items});
    __tuning.rows             = 1;
  }
  return __tuning;
}

//! @brief Selects the default tuning of a select of items of type @c _Tp.
template <class _Tp>
struct __default_tuning_selector
{
  [[nodiscard]] _CCCL_API constexpr select_tuning operator()(::cuda::compute_capability __cc) const noexcept
  {
    return ::cuda::__coop::__select::__adapt_to_items<_Tp>(
      ::cuda::__coop::__select::__default_tuning(__cc, int{sizeof(_Tp)}));
  }
};

//! @brief Selects the default tuning of a partition of items of type @c _Tp.
template <class _Tp>
struct __default_partition_tuning_selector
{
  [[nodiscard]] _CCCL_API constexpr select_tuning operator()(::cuda::compute_capability __cc) const noexcept
  {
    return ::cuda::__coop::__select::__adapt_to_items<_Tp>(
      ::cuda::__coop::__select::__default_partition_tuning(__cc, int{sizeof(_Tp)}));
  }
};

//! @brief Selects the default tuning of a three-way partition of items of type @c _Tp.
template <class _Tp>
struct __default_three_way_tuning_selector
{
  [[nodiscard]] _CCCL_API constexpr select_tuning operator()(::cuda::compute_capability __cc) const noexcept
  {
    return ::cuda::__coop::__select::__adapt_to_items<_Tp>(
      ::cuda::__coop::__select::__default_three_way_tuning(__cc, int{sizeof(_Tp)}));
  }
};

//! @brief Whether the tiles of a tuning go through the stages of the block. A stage is raw memory, so it only holds
//! items that are trivially copyable.
[[nodiscard]] _CCCL_API constexpr bool
__staged(const select_tuning& __tuning, int __item_alignment, bool __trivially_copyable) noexcept
{
  return __tuning.copy != select_copy::direct && __item_alignment <= 16 && __trivially_copyable;
}

//! @brief Number of items of one 16-byte vector, the unit of vector accesses and bulk copies. One for the items that
//! these do not move.
[[nodiscard]] _CCCL_API constexpr int
__vector_items(const select_tuning& __tuning, int __item_size, int __item_alignment, bool __trivially_copyable) noexcept
{
  return ::cuda::__coop::__select::__staged(__tuning, __item_alignment, __trivially_copyable)
          && ::cuda::__coop::__select::__word_like(__item_size, __item_alignment, __trivially_copyable)
         ? 16 / __item_size
         : 1;
}

//! @brief Number of consecutive items that a compute thread owns in each row of a tile.
[[nodiscard]] _CCCL_API constexpr int
__row_items(const select_tuning& __tuning, int __item_size, int __item_alignment, bool __trivially_copyable) noexcept
{
  if (!::cuda::__coop::__select::__staged(__tuning, __item_alignment, __trivially_copyable)
      || !::cuda::__coop::__select::__word_like(__item_size, __item_alignment, __trivially_copyable))
  { // the items of a thread are not whole vectors of a stage
    return __tuning.items_per_thread;
  }
  return __tuning.items_per_thread / __tuning.rows;
}

// Bytes of shared memory of a block in front of its stages
inline constexpr int __header_bytes = 32;

// Bytes of shared memory that every device grants a block
inline constexpr int __max_smem_per_block = 48 * 1024;

//! @brief Number of items of a stripe of the input that lies in the memory of one locality domain. None for an input
//! whose tiles do not end with such stripes.
[[nodiscard]] _CCCL_API constexpr int __stripe_items(const select_tuning& __tuning, int __item_size) noexcept
{
  return __tuning.locality_domains > 1 && __tuning.claim == select_claim::counter
          && __tuning.locality_stripe_bytes % __item_size == 0
         ? __tuning.locality_stripe_bytes / __item_size
         : 0;
}

//! @brief Number of items that one stage has room for. None for tiles that are not staged.
[[nodiscard]] _CCCL_API constexpr int
__stage_slots(const select_tuning& __tuning, int __item_size, int __item_alignment, bool __trivially_copyable) noexcept
{
  if (!::cuda::__coop::__select::__staged(__tuning, __item_alignment, __trivially_copyable))
  {
    return 0;
  }
  // Each output segment of a tile is shifted by less than one vector to the alignment of its destination
  const int __slots =
    __tuning.tile_size()
    + 3 * ::cuda::__coop::__select::__vector_items(__tuning, __item_size, __item_alignment, __trivially_copyable);
  // The slots fill whole vectors. The ABI puts what follows them into padding behind the items of some types only.
  return ::cuda::round_up(__slots, 16 / ::cuda::std::gcd(16, __item_size));
}

//! @brief Bytes of one stage in the shared memory of a block.
[[nodiscard]] _CCCL_API constexpr int
__stage_bytes(const select_tuning& __tuning, int __item_size, int __item_alignment, bool __trivially_copyable) noexcept
{
  // For each row of a tile: two packed counts per compute warp and one of the tile. The index and two prefixes of the
  // tile, four barriers.
  const int __num_rows =
    __tuning.items_per_thread
    / ::cuda::__coop::__select::__row_items(__tuning, __item_size, __item_alignment, __trivially_copyable);
  const int __ranks_bytes = ::cuda::round_up((8 * __tuning.compute_warps + 4) * __num_rows + 4, 8) + 48;
  const int __slots =
    ::cuda::__coop::__select::__stage_slots(__tuning, __item_size, __item_alignment, __trivially_copyable);
  return ::cuda::round_up(__slots * __item_size + __ranks_bytes, __slots == 0 ? 8 : 16);
}

//! @brief Whether the members of a tuning are within their ranges. Only such a tuning has tiles and a temporary
//! storage to compute.
[[nodiscard]] _CCCL_API constexpr bool __valid_shape(const select_tuning& __tuning) noexcept
{
  return __tuning.compute_warps > 0 && __tuning.compute_warps <= 32 && __tuning.block_threads() <= 1024
      && __tuning.items_per_thread > 0 && __tuning.rows > 0 && __tuning.rows <= __max_rows
      && __tuning.items_per_thread % __tuning.rows == 0 && __tuning.items_per_thread <= __max_row_items * __tuning.rows
      && __tuning.stages > 0 && __tuning.min_blocks_per_sm >= 0 && __tuning.lookahead_items_per_thread > 0
      && (__tuning.claim != select_claim::fixed_stride || __tuning.locality_domains == 1)
      && __tuning.locality_domains > 0 && __tuning.locality_domains <= 16 && __tuning.locality_patience >= 0
      && (__tuning.locality_domains == 1
          || (__tuning.locality_stripe_bytes > 0 && __tuning.locality_stripe_bytes % 16 == 0));
}

//! @brief Whether a compute capability and the compiler provide what a tuning asks for.
[[nodiscard]] _CCCL_API constexpr bool
__supported(const select_tuning& __tuning, ::cuda::compute_capability __cc) noexcept
{
  return (__tuning.copy != select_copy::bulk || ::cuda::__coop::__select::__has_bulk_copies(__cc))
      && (__tuning.claim != select_claim::launch_control || ::cuda::__coop::__select::__has_launch_control(__cc));
}
} // namespace __select

_CCCL_END_NAMESPACE_CUDA_COOP

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA___COOP___SELECT_TUNING_H
