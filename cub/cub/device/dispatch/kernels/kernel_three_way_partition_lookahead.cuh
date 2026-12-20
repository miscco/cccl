// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include <cuda/__cccl_config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cub/agent/agent_three_way_partition_lookahead.cuh>
#include <cub/util_namespace.cuh>

#if _CUB_HAS_SELECT_LOOKAHEAD()
#  include <cub/detail/cc_dispatch.cuh>
#  include <cub/util_arch.cuh>

#  include <cuda/__device/compute_capability.h>
#  include <cuda/std/cstdint>
#endif // _CUB_HAS_SELECT_LOOKAHEAD()

CUB_NAMESPACE_BEGIN

#if _CUB_HAS_SELECT_LOOKAHEAD()
namespace detail::select::lookahead
{
//! @brief Partitions the items of the tiles of the input that the blocks claim when they run into three parts.
//! `PolicySelector` returns the policy of three-way partition, whose `lookahead` member tunes the kernel.
//! `ArgumentsT` is the specialization of `three_way_partition_arguments` that the parameters fill. The shared memory
//! of a block holds `num_stages` stages.
template <class PolicySelector, class ArgumentsT>
__launch_bounds__(int(_CUB::detail::device_policy_getter<PolicySelector, _CUB::detail::current_tuning_cc().get()>{}()
                        .lookahead.block_threads()))
  _CCCL_KERNEL_ATTRIBUTES void DeviceThreeWayPartitionLookaheadKernel(
    typename ArgumentsT::input_t d_in,
    typename ArgumentsT::first_part_t d_first_part_out,
    typename ArgumentsT::second_part_t d_second_part_out,
    typename ArgumentsT::unselected_t d_unselected_out,
    typename ArgumentsT::num_selected_t d_num_selected_out,
    typename ArgumentsT::select_first_part_op_t select_first_part_op,
    typename ArgumentsT::select_second_part_op_t select_second_part_op,
    typename ArgumentsT::count_t num_items,
    tile_state_t* states,
    ::cuda::std::uint32_t* next_tile,
    int num_stages)
{
  using policy_getter_t = _CUB::detail::device_policy_getter<PolicySelector, _CUB::detail::current_tuning_cc().get()>;
  if constexpr (!_CUB::detail::select::lookahead_supported(
                  policy_getter_t{}().lookahead, _CUB::detail::current_tuning_cc()))
  { // the dispatch launches no kernel without a body
    return;
  }
  else
  {
    using agent_t = agent_three_way_partition_lookahead<policy_getter_t, ArgumentsT>;
    extern __shared__ __align__(16) unsigned char memory[];
    ArgumentsT args{
      d_in,
      d_first_part_out,
      d_second_part_out,
      d_unselected_out,
      d_num_selected_out,
      select_first_part_op,
      select_second_part_op,
      num_items,
      states,
      next_tile};
    agent_t(*reinterpret_cast<typename agent_t::TempStorage*>(memory), num_stages, args).process();
  }
}
} // namespace detail::select::lookahead
#endif // _CUB_HAS_SELECT_LOOKAHEAD()

CUB_NAMESPACE_END
