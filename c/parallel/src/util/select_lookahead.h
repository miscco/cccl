//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA Core Compute Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#pragma once

#include <cub/device/dispatch/tuning/tuning_three_way_partition.cuh>

#include <cuda/__type_traits/is_trivially_copyable.h>

#include <algorithm>
#include <cstddef>
#include <format>
#include <sstream>
#include <string>
#include <string_view>

#include <cuda.h>
#include <nvrtc.h>

#include <cccl/c/types.h>

namespace cccl::detail
{
static_assert(::cuda::is_trivially_copyable_v<cub::ThreeWayPartitionPolicy>);

//! @brief Whether the NVRTC in use compiles the bulk copies and the launch control of the three-way partition kernel
//! for a compute capability. They need PTX ISA 8.6 (CUDA 12.8), and NVRTC below 13.4 computes a wrong address for bulk
//! stores on SM120 (NVIDIA/cccl#8528).
inline bool jit_can_compile_bulk_copies(cuda::compute_capability cc)
{
  int major = 0;
  int minor = 0;
  if (nvrtcVersion(&major, &minor) != NVRTC_SUCCESS)
  {
    return false;
  }
  const int version = major * 100 + minor;
  return version >= 1208 && (cc != cuda::compute_capability{12, 0} || version >= 1304);
}

//! @brief Selects the tuning of the three-way partition kernel that NVRTC compiles for items of `item_size` bytes.
//! CUB selects the tuning for the CUDA compiler that evaluates it, which in this library is the compiler it was built
//! with, not the NVRTC that compiles the kernel.
inline cub::ThreeWayPartitionPolicy three_way_partition_policy_for_jit(cuda::compute_capability cc, int item_size)
{
  if (!jit_can_compile_bulk_copies(cc))
  { // the tuning of an architecture without them
    cc = (std::min) (cc, cuda::compute_capability{8, 9});
  }
  cub::ThreeWayPartitionPolicy policy{};
  policy.algorithm = cub::ThreeWayPartitionAlgorithm::lookahead;
  policy.lookahead = cub::detail::select::lookahead_policy(cc, item_size);
  return policy;
}

//! @brief The source of a policy selector named `name` that returns `policy` for every compute capability. The
//! translation unit has to make the names of the namespace `cub` visible.
inline std::string
three_way_partition_policy_selector_source(std::string_view name, const cub::ThreeWayPartitionPolicy& jit_policy)
{
  // TODO(bgruber): drop this if tuning policies become formattable
  std::stringstream policy;
  policy << jit_policy;
  return std::format(
    R"XXX(
struct {0} {{
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr auto operator()(::cuda::compute_capability) const
    -> cub::ThreeWayPartitionPolicy
  {{
    return {1};
  }}
}};
)XXX",
    name,
    policy.view());
}

//! @brief The name of the three-way partition kernel for a policy selector, iterators, operators and an offset type.
inline std::string three_way_partition_kernel_name(
  std::string_view policy_selector_t,
  std::string_view input_it_t,
  std::string_view first_out_it_t,
  std::string_view second_out_it_t,
  std::string_view unselected_out_it_t,
  std::string_view num_selected_it_t,
  std::string_view select_first_part_op_t,
  std::string_view select_second_part_op_t,
  std::string_view offset_t)
{
  return std::format(
    "cub::detail::select::lookahead::DeviceThreeWayPartitionLookaheadKernel<{0}, "
    "cub::detail::select::lookahead::three_way_partition_arguments<{1}, {2}, {3}, {4}, {5}, {6}, {7}, {8}>>",
    policy_selector_t, // 0
    input_it_t, // 1
    first_out_it_t, // 2
    second_out_it_t, // 3
    unselected_out_it_t, // 4
    num_selected_it_t, // 5
    select_first_part_op_t, // 6
    select_second_part_op_t, // 7
    offset_t); // 8
}

//! @brief Returns the tuning that the kernel was compiled for, for every compute capability.
struct three_way_partition_fixed_policy_selector
{
  cub::ThreeWayPartitionPolicy policy;

  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr auto operator()(cuda::compute_capability) const
    -> cub::ThreeWayPartitionPolicy
  {
    return policy;
  }
};

//! @brief The kernel source of a three-way partition kernel that NVRTC compiled.
struct three_way_partition_kernel_source
{
  CUkernel kernel;
  std::size_t item_size;
  std::size_t item_alignment;

  CUkernel ThreeWayPartitionLookaheadKernel() const
  {
    return kernel;
  }

  std::size_t InputSize() const
  {
    return item_size;
  }

  std::size_t InputAlign() const
  {
    return item_alignment;
  }

  // The kernel sees the items as builtin types or as plain storage
  bool InputTriviallyCopyable() const
  {
    return true;
  }
};
} // namespace cccl::detail
