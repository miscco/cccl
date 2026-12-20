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
#include <cub/detail/null_type.cuh>
#include <cub/detail/select_lookahead/dispatch.cuh>
#include <cub/device/dispatch/dispatch_common.cuh>
#include <cub/device/dispatch/kernels/kernel_partition_lookahead.cuh>
#include <cub/device/dispatch/tuning/tuning_select_if.cuh>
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
//! @brief The outputs of a call of the partition dispatch: one sequence that holds the rejected items in reverse order
//! behind the selected ones, or a `partition_distinct_output_t` with a sequence for each.
template <class OutputIt>
struct partition_outputs
{
  using selected_t = unwrapped_t<OutputIt>;
  using rejected_t = NullType;

  [[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE static selected_t selected(OutputIt out)
  {
    return THRUST_NS_QUALIFIER::try_unwrap_contiguous_iterator(out);
  }

  [[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE static rejected_t rejected(OutputIt)
  {
    return {};
  }
};

template <class SelectedOutputIt, class RejectedOutputIt>
struct partition_outputs<partition_distinct_output_t<SelectedOutputIt, RejectedOutputIt>>
{
  using selected_t = unwrapped_t<SelectedOutputIt>;
  using rejected_t = unwrapped_t<RejectedOutputIt>;

  [[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE static selected_t
  selected(partition_distinct_output_t<SelectedOutputIt, RejectedOutputIt> out)
  {
    return THRUST_NS_QUALIFIER::try_unwrap_contiguous_iterator(out.selected_it);
  }

  [[nodiscard]] _CCCL_HOST_DEVICE_API _CCCL_FORCEINLINE static rejected_t
  rejected(partition_distinct_output_t<SelectedOutputIt, RejectedOutputIt> out)
  {
    return THRUST_NS_QUALIFIER::try_unwrap_contiguous_iterator(out.rejected_it);
  }
};

//! @brief The partition kernel of a call and what its launch has to know about the items.
template <class PolicySelector, class ArgumentsT>
struct DevicePartitionLookaheadKernelSource : kernel_source_base<it_value_t<typename ArgumentsT::input_t>>
{
  CUB_DEFINE_KERNEL_GETTER(PartitionLookaheadKernel, DevicePartitionLookaheadKernel<PolicySelector, ArgumentsT>);
};

//! @brief The kernel source of a call of the partition dispatch.
template <class PolicySelector,
          class InputIteratorT,
          class FlagsInputIteratorT,
          class OutputIteratorT,
          class NumSelectedIteratorT,
          class SelectOpT,
          class OffsetT>
using partition_kernel_source_t = DevicePartitionLookaheadKernelSource<
  PolicySelector,
  partition_arguments<unwrapped_t<InputIteratorT>,
                      unwrapped_t<FlagsInputIteratorT>,
                      typename partition_outputs<OutputIteratorT>::selected_t,
                      typename partition_outputs<OutputIteratorT>::rejected_t,
                      NumSelectedIteratorT,
                      SelectOpT,
                      OffsetT>>;
#else // ^^^ _CUB_HAS_SELECT_LOOKAHEAD() ^^^ / vvv !_CUB_HAS_SELECT_LOOKAHEAD() vvv
template <class...>
struct partition_kernel_source_t
{};
#endif // !_CUB_HAS_SELECT_LOOKAHEAD()

//! @brief Copies the items of `d_in` that `d_flags` or `select_op` select and the rejected items to the outputs of
//! `d_out` and writes the number of selected items to `d_num_selected_out`, or returns the bytes of temporary storage
//! that this takes.
template <typename InputIteratorT,
          typename FlagsInputIteratorT,
          typename OutputIteratorT,
          typename NumSelectedIteratorT,
          typename SelectOpT,
          typename OffsetT,
          typename PolicySelector        = partition_lookahead_policy_selector_from_types<it_value_t<InputIteratorT>>,
          typename KernelSource          = partition_kernel_source_t<PolicySelector,
                                                                     InputIteratorT,
                                                                     FlagsInputIteratorT,
                                                                     OutputIteratorT,
                                                                     NumSelectedIteratorT,
                                                                     SelectOpT,
                                                                     OffsetT>,
          typename KernelLauncherFactory = CUB_DETAIL_DEFAULT_KERNEL_LAUNCHER_FACTORY>
#if _CCCL_HAS_CONCEPTS()
  requires partition_policy_selector<PolicySelector>
#endif // _CCCL_HAS_CONCEPTS()
CUB_RUNTIME_FUNCTION _CCCL_FORCEINLINE cudaError_t dispatch_partition(
  void* d_temp_storage,
  size_t& temp_storage_bytes,
  InputIteratorT d_in,
  FlagsInputIteratorT d_flags,
  OutputIteratorT d_out,
  NumSelectedIteratorT d_num_selected_out,
  SelectOpT select_op,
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

  const PartitionPolicy active_policy = policy_selector(cc);

  _CUB::detail::log_dispatch("DevicePartition", cc, active_policy);

#if _CUB_HAS_SELECT_LOOKAHEAD()
  using outputs_t   = partition_outputs<OutputIteratorT>;
  const auto kernel = kernel_source.PartitionLookaheadKernel();
  return _CUB::detail::select::lookahead::dispatch<1>(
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
      _CUB_LOG_KERNEL_LAUNCH("DevicePartitionLookaheadKernel", grid, 1, 1, block_threads, smem_bytes, stream, "");
      return launcher_factory(grid, block_threads, smem_bytes, stream)
        .doit(kernel,
              THRUST_NS_QUALIFIER::try_unwrap_contiguous_iterator(d_in),
              THRUST_NS_QUALIFIER::try_unwrap_contiguous_iterator(d_flags),
              outputs_t::selected(d_out),
              outputs_t::rejected(d_out),
              d_num_selected_out,
              select_op,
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
