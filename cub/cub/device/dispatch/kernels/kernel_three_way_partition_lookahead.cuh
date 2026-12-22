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

#include <cub/detail/select_lookahead/arguments.cuh>
#include <cub/util_namespace.cuh>

#if _CUB_HAS_SELECT_LOOKAHEAD()
#  include <cub/detail/cc_dispatch.cuh>
#  include <cub/util_arch.cuh>

#  include <cuda/__coop/group>
#  include <cuda/__coop/partition.h>
#  include <cuda/__device/compute_capability.h>
#  include <cuda/__execution/tune.h>
#  include <cuda/hierarchy>
#  include <cuda/std/__execution/env.h>
#  include <cuda/std/cstdint>
#endif // _CUB_HAS_SELECT_LOOKAHEAD()

CUB_NAMESPACE_BEGIN

#if _CUB_HAS_SELECT_LOOKAHEAD()
namespace detail::select::lookahead
{
//! @brief Runs the cooperative three-way partition on the grid of the launch: its blocks partition the items of the
//! tiles of the input that they claim when they run into three parts. `PolicySelector` returns the policy of three-way
//! partition, whose `lookahead` member tunes the kernel. `ArgumentsT` is the specialization of
//! `three_way_partition_arguments` for the parameters. The shared memory of a block holds `num_stages` stages.
template <class PolicySelector, class ArgumentsT>
__launch_bounds__(int(_CUB::detail::device_policy_getter<PolicySelector, _CUB::detail::current_tuning_cc().get()>{}()
                        .lookahead.block_threads()),
                  int(_CUB::detail::device_policy_getter<PolicySelector, _CUB::detail::current_tuning_cc().get()>{}()
                        .lookahead.min_blocks_per_sm))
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
    int num_stages,
    tile_batch batch)
{
  using policy_getter_t = _CUB::detail::device_policy_getter<PolicySelector, _CUB::detail::current_tuning_cc().get()>;
  if constexpr (!_CUB::detail::select::lookahead_supported(
                  policy_getter_t{}().lookahead, _CUB::detail::current_tuning_cc()))
  { // the dispatch launches no kernel without a body
    return;
  }
  else
  {
    namespace coop = ::cuda::__coop;
    const coop::this_grid grid{::cuda::hierarchy{
      ::cuda::gpu_thread,
      ::cuda::grid_dims(gridDim.x),
      ::cuda::block_dims<policy_getter_t{}().lookahead.block_threads()>()}};
    coop::__select::__run_three_way_partition(
      grid,
      d_in,
      d_first_part_out,
      d_second_part_out,
      d_unselected_out,
      d_num_selected_out,
      num_items,
      select_first_part_op,
      select_second_part_op,
      ::cuda::std::execution::env{
        ::cuda::execution::tune(lookahead_tuning_selector<PolicySelector>{}),
        coop::__select::__with(_CUB::detail::select::lookahead::temporary_storage(states, next_tile)),
        coop::__select::__with(coop::__select::__stage_count{num_stages}),
        coop::__select::__with(_CUB::detail::select::lookahead::batch_of(batch))});
  }
}
} // namespace detail::select::lookahead
#endif // _CUB_HAS_SELECT_LOOKAHEAD()

CUB_NAMESPACE_END
