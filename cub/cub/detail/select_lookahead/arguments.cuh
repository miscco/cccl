// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

//! @file
//! What the lookahead kernels of device-wide selection and partitioning take, and how they hand it to the cooperative
//! algorithms of libcu++ that they run.

#pragma once

#include <cuda/__cccl_config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cub/device/dispatch/tuning/tuning_select_lookahead.cuh>
#include <cub/util_namespace.cuh>

#if _CUB_HAS_SELECT_LOOKAHEAD()
#  include <cub/detail/null_type.cuh>
#  include <cub/detail/warpspeed/look_ahead.cuh>

#  include <cuda/__coop/__select/environment.h>
#  include <cuda/__coop/__select/tiles.h>
#  include <cuda/__coop/__select/unused.h>
#  include <cuda/__device/compute_capability.h>
#  include <cuda/std/__type_traits/is_same.h>
#  include <cuda/std/cstdint>
#endif // _CUB_HAS_SELECT_LOOKAHEAD()

CUB_NAMESPACE_BEGIN

#if _CUB_HAS_SELECT_LOOKAHEAD()
namespace detail::select::lookahead
{
using offset_t = ::cuda::std::int64_t;
// The number of items of a tile that go to one output. The lookahead of the scan accumulates the counts of the tiles in
// 64 bits. With a word as count, every architecture loads and stores a state with one native atomic access.
using tile_state_t = _CUB::detail::warpspeed::tile_state_t<::cuda::std::uint32_t>;

//! @brief The part of the input that one launch of a kernel handles. The launches run in the order of the stream. A
//! launch reads the counts of the items in front of its batch from `incoming`, and its last tile writes them for the
//! next batch to `outgoing`, or without one the counts of the call. The two are different buffers: a block reads
//! `incoming` when it starts, which can be after the last tile has written.
struct tile_batch
{
  offset_t first;
  offset_t size;
  const ::cuda::std::uint64_t* incoming;
  ::cuda::std::uint64_t* outgoing;
};

//! @brief The parameters of the select kernel. Contiguous sequences are passed as pointers, and `NullType` stands for
//! the flags and the operators that a call does not use.
template <bool InPlace,
          class InputIt,
          class FlagsIt,
          class OutputIt,
          class NumSelectedIt,
          class SelectOp,
          class EqualityOp,
          class OffsetT>
struct select_arguments
{
  static constexpr bool in_place = InPlace;

  using input_t        = InputIt;
  using flags_t        = FlagsIt;
  using selected_t     = OutputIt;
  using num_selected_t = NumSelectedIt;
  using select_op_t    = SelectOp;
  using equality_op_t  = EqualityOp;
  using count_t        = OffsetT;
};

//! @brief The parameters of the partition kernel. Contiguous sequences are passed as pointers, and `NullType` stands
//! for the flags, the operator and the output of the rejected items that a call does not use.
template <class InputIt,
          class FlagsIt,
          class SelectedOutputIt,
          class RejectedOutputIt,
          class NumSelectedIt,
          class SelectOp,
          class OffsetT>
struct partition_arguments
{
  using input_t        = InputIt;
  using flags_t        = FlagsIt;
  using selected_t     = SelectedOutputIt;
  using rejected_t     = RejectedOutputIt;
  using num_selected_t = NumSelectedIt;
  using select_op_t    = SelectOp;
  using count_t        = OffsetT;
};

//! @brief The parameters of the three-way partition kernel. Contiguous sequences are passed as pointers.
template <class InputIt,
          class FirstOutputIt,
          class SecondOutputIt,
          class UnselectedOutputIt,
          class NumSelectedIt,
          class SelectFirstPartOp,
          class SelectSecondPartOp,
          class OffsetT>
struct three_way_partition_arguments
{
  using input_t                 = InputIt;
  using first_part_t            = FirstOutputIt;
  using second_part_t           = SecondOutputIt;
  using unselected_t            = UnselectedOutputIt;
  using num_selected_t          = NumSelectedIt;
  using select_first_part_op_t  = SelectFirstPartOp;
  using select_second_part_op_t = SelectSecondPartOp;
  using count_t                 = OffsetT;
};

//! @brief Selects the tuning of the cooperative algorithm that a kernel runs: the `lookahead` member of the policy that
//! `PolicySelector` selects.
template <class PolicySelector>
struct lookahead_tuning_selector
{
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr auto operator()(::cuda::compute_capability cc) const
    -> SelectLookaheadPolicy
  {
    return PolicySelector{}(cc).lookahead;
  }
};

//! @brief Returns `value` as a cooperative algorithm takes it: its marker for what a call does not use in the place of
//! `NullType`.
template <class T>
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE constexpr decltype(auto) unused_or([[maybe_unused]] T& value) noexcept
{
  if constexpr (::cuda::std::is_same_v<T, NullType>)
  {
    return ::cuda::__coop::__select::__unused_t{};
  }
  else if constexpr (::cuda::std::is_same_v<T, NullType*>)
  {
    return static_cast<::cuda::__coop::__select::__unused_t*>(nullptr);
  }
  else
  {
    return (value);
  }
}

//! @brief Returns the temporary storage of a launch as a cooperative algorithm takes it.
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE ::cuda::__coop::__select::__temporary_storage
temporary_storage(tile_state_t* states, ::cuda::std::uint32_t* next_tile) noexcept
{
  return {reinterpret_cast<::cuda::__coop::__select::__tile_state_t*>(states), next_tile};
}

//! @brief Returns the batch of a launch as a cooperative algorithm takes it.
[[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE ::cuda::__coop::__select::__tile_batch
batch_of(const tile_batch& batch) noexcept
{
  return {batch.first, batch.size, batch.incoming, batch.outgoing};
}
} // namespace detail::select::lookahead
#endif // _CUB_HAS_SELECT_LOOKAHEAD()

CUB_NAMESPACE_END
