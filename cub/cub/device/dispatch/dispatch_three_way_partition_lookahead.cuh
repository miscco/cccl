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

#include <cub/detail/it_traits.cuh>
#include <cub/detail/launcher/cuda_runtime.cuh>
#include <cub/detail/logging.cuh>
#include <cub/detail/select_lookahead/dispatch.cuh>
#include <cub/device/dispatch/kernels/kernel_three_way_partition_lookahead.cuh>
#include <cub/device/dispatch/tuning/tuning_three_way_partition.cuh>
#include <cub/util_debug.cuh>
#include <cub/util_macro.cuh>
#include <cub/util_namespace.cuh>

#include <thrust/type_traits/unwrap_contiguous_iterator.h>

#include <cuda/__device/compute_capability.h>
#include <cuda/std/__cstddef/types.h>
#include <cuda/std/cstdint>

CUB_NAMESPACE_BEGIN

namespace detail::select::lookahead
{
#if _CUB_HAS_SELECT_LOOKAHEAD()
//! @brief The three-way partition kernel of a call and what its launch has to know about the items.
template <class PolicySelector, class ArgumentsT>
struct DeviceThreeWayPartitionLookaheadKernelSource : kernel_source_base<it_value_t<typename ArgumentsT::input_t>>
{
  CUB_DEFINE_KERNEL_GETTER(ThreeWayPartitionLookaheadKernel,
                           DeviceThreeWayPartitionLookaheadKernel<PolicySelector, ArgumentsT>);
};

//! @brief The kernel source of a call of the three-way partition dispatch.
template <class PolicySelector,
          class InputIteratorT,
          class FirstOutputIteratorT,
          class SecondOutputIteratorT,
          class UnselectedOutputIteratorT,
          class NumSelectedIteratorT,
          class SelectFirstPartOp,
          class SelectSecondPartOp,
          class OffsetT>
using three_way_partition_kernel_source_t = DeviceThreeWayPartitionLookaheadKernelSource<
  PolicySelector,
  three_way_partition_arguments<unwrapped_t<InputIteratorT>,
                                unwrapped_t<FirstOutputIteratorT>,
                                unwrapped_t<SecondOutputIteratorT>,
                                unwrapped_t<UnselectedOutputIteratorT>,
                                NumSelectedIteratorT,
                                SelectFirstPartOp,
                                SelectSecondPartOp,
                                OffsetT>>;
#else // ^^^ _CUB_HAS_SELECT_LOOKAHEAD() ^^^ / vvv !_CUB_HAS_SELECT_LOOKAHEAD() vvv
template <class...>
struct three_way_partition_kernel_source_t
{};
#endif // !_CUB_HAS_SELECT_LOOKAHEAD()

//! @brief Copies the items of `d_in` that `select_first_part_op` selects to `d_first_part_out`, of the others those
//! that `select_second_part_op` selects to `d_second_part_out` and the rest to `d_unselected_out`, and writes the
//! numbers of items of the first two parts to `d_num_selected_out`, or returns the bytes of temporary storage that this
//! takes.
template <typename InputIteratorT,
          typename FirstOutputIteratorT,
          typename SecondOutputIteratorT,
          typename UnselectedOutputIteratorT,
          typename NumSelectedIteratorT,
          typename SelectFirstPartOp,
          typename SelectSecondPartOp,
          typename OffsetT,
          typename PolicySelector =
            _CUB::detail::three_way_partition::lookahead_policy_selector_from_types<it_value_t<InputIteratorT>>,
          typename KernelSource = three_way_partition_kernel_source_t<
            PolicySelector,
            InputIteratorT,
            FirstOutputIteratorT,
            SecondOutputIteratorT,
            UnselectedOutputIteratorT,
            NumSelectedIteratorT,
            SelectFirstPartOp,
            SelectSecondPartOp,
            OffsetT>,
          typename KernelLauncherFactory = CUB_DETAIL_DEFAULT_KERNEL_LAUNCHER_FACTORY>
#if _CCCL_HAS_CONCEPTS()
  requires _CUB::detail::three_way_partition::three_way_partition_policy_selector<PolicySelector>
#endif // _CCCL_HAS_CONCEPTS()
CUB_RUNTIME_FUNCTION _CCCL_FORCEINLINE cudaError_t dispatch_three_way_partition(
  void* d_temp_storage,
  size_t& temp_storage_bytes,
  InputIteratorT d_in,
  FirstOutputIteratorT d_first_part_out,
  SecondOutputIteratorT d_second_part_out,
  UnselectedOutputIteratorT d_unselected_out,
  NumSelectedIteratorT d_num_selected_out,
  SelectFirstPartOp select_first_part_op,
  SelectSecondPartOp select_second_part_op,
  OffsetT num_items,
  cudaStream_t stream,
  PolicySelector policy_selector         = {},
  KernelSource kernel_source             = {},
  KernelLauncherFactory launcher_factory = {})
{
  ::cuda::compute_capability cc{};
  if (const auto error = CubDebug(launcher_factory.PtxComputeCap(cc)))
  {
    return error;
  }

  const ThreeWayPartitionPolicy active_policy = policy_selector(cc);

  _CUB::detail::log_dispatch("DevicePartition (three way)", cc, active_policy);

#if _CUB_HAS_SELECT_LOOKAHEAD()
  const auto kernel = kernel_source.ThreeWayPartitionLookaheadKernel();
  return _CUB::detail::select::lookahead::dispatch<2>(
    active_policy.lookahead,
    d_temp_storage,
    temp_storage_bytes,
    static_cast<offset_t>(num_items),
    stream,
    kernel,
    kernel_source,
    launcher_factory,
    [&](int grid,
        int block_threads,
        int smem_bytes,
        tile_state_t* states,
        ::cuda::std::uint32_t* next_tile,
        int num_stages) {
      _CUB_LOG_KERNEL_LAUNCH(
        "DeviceThreeWayPartitionLookaheadKernel", grid, 1, 1, block_threads, smem_bytes, stream, "");
      return launcher_factory(grid, block_threads, smem_bytes, stream)
        .doit(kernel,
              THRUST_NS_QUALIFIER::try_unwrap_contiguous_iterator(d_in),
              THRUST_NS_QUALIFIER::try_unwrap_contiguous_iterator(d_first_part_out),
              THRUST_NS_QUALIFIER::try_unwrap_contiguous_iterator(d_second_part_out),
              THRUST_NS_QUALIFIER::try_unwrap_contiguous_iterator(d_unselected_out),
              d_num_selected_out,
              select_first_part_op,
              select_second_part_op,
              num_items,
              states,
              next_tile,
              num_stages);
    });
#else // ^^^ _CUB_HAS_SELECT_LOOKAHEAD() ^^^ / vvv !_CUB_HAS_SELECT_LOOKAHEAD() vvv
  static_assert(kernel_available<InputIteratorT>, _CUB_SELECT_LOOKAHEAD_UNAVAILABLE_MESSAGE);
  return cudaErrorNotSupported;
#endif // !_CUB_HAS_SELECT_LOOKAHEAD()
}
} // namespace detail::select::lookahead

CUB_NAMESPACE_END
