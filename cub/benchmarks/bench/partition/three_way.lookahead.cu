// SPDX-FileCopyrightText: Copyright (c) 2011-2023, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3

// This tunes the lookahead implementation of DevicePartition, which has entirely different tuning parameters than the
// implementation based on decoupled look-back and replaces it where the cooperative groups of libcu++ are enabled.
#define _CCCL_ENABLE_GROUPS 1

#include <cub/device/device_partition.cuh>

#include <thrust/device_vector.h>

#include <cuda/__runtime/api_wrapper.h>
#include <cuda/std/__limits/numeric_limits.h>

#include <cstddef>

#include <nvbench_helper.cuh>

#if !TUNE_BASE
#  include <cub/device/dispatch/tuning/tuning_three_way_partition.cuh>

#  include <cuda/__device/compute_capability.h>
#endif // !TUNE_BASE

// %RANGE% TUNE_COMPUTE_WARPS cw 2:16:1
// %RANGE% TUNE_NOMINAL_ITEMS_PER_THREAD nipt 4:32:4
// 0 takes the fewest rows that spread the lanes of a warp over the banks of a stage
// %RANGE% TUNE_ROWS rows 0:8:1
// %RANGE% TUNE_STAGES stg 1:4:1
// 0 leaves the registers of the kernel to the compiler
// %RANGE% TUNE_MIN_BLOCKS_PER_SM bps 0:4:1
// %RANGE% TUNE_LOOKAHEAD_ITEMS_PER_THREAD lipt 1:8:1
// 0 direct, 1..4 vector (plain, L1, evict-first, both), 5..7 bulk (plain, 16 KiB, 64 KiB ahead)
// %RANGE% TUNE_TRANSPORT tx 0:7:1
// 0 counter, 1 launch control, 2 fixed stride
// %RANGE% TUNE_SCHEDULE sched 0:2:1

#if !TUNE_BASE
#  include "../select/lookahead.cuh"

template <typename InputT>
using policy_selector =
  lookahead_bench_selector<InputT, cub::detail::three_way_partition::lookahead_policy_selector_from_types<InputT>>;
#endif // !TUNE_BASE

template <typename T, typename OffsetT>
void partition(nvbench::state& state, nvbench::type_list<T, OffsetT>)
{
#if !TUNE_BASE
  if (policy_selector<T>::skip(state))
  {
    return;
  }
#endif // !TUNE_BASE
  using select_op_t = less_then_t<T>;
  using offset_t    = OffsetT;

  // Retrieve axis parameters
  const auto elements       = static_cast<std::size_t>(state.get_int64("Elements{io}"));
  const bit_entropy entropy = str_to_entropy(state.get_string("Entropy"));

  T min_val{};
  T max_val = ::cuda::std::numeric_limits<T>::max();

  T left_border  = max_val / 3;
  T right_border = left_border * 2;

  select_op_t select_op_1{left_border};
  select_op_t select_op_2{right_border};

  thrust::device_vector<T> in = generate(elements, entropy, min_val, max_val);
  thrust::device_vector<offset_t> num_selected(2);
  thrust::device_vector<T> out_1(elements);
  thrust::device_vector<T> out_2(elements);
  thrust::device_vector<T> out_3(elements);

  const T* d_in            = thrust::raw_pointer_cast(in.data());
  T* d_out_1               = thrust::raw_pointer_cast(out_1.data());
  T* d_out_2               = thrust::raw_pointer_cast(out_2.data());
  T* d_out_3               = thrust::raw_pointer_cast(out_3.data());
  offset_t* d_num_selected = thrust::raw_pointer_cast(num_selected.data());

  state.add_element_count(elements);
  state.add_global_memory_reads<T>(elements);
  state.add_global_memory_writes<T>(elements);
  state.add_global_memory_writes<offset_t>(2);

  caching_allocator_t alloc;
  state.exec(nvbench::exec_tag::gpu | nvbench::exec_tag::no_batch, [&](nvbench::launch& launch) {
    auto env = cub_bench_env(
      alloc,
      launch
#if !TUNE_BASE
      ,
      cuda::execution::tune(policy_selector<T>{})
#endif // !TUNE_BASE
    );
    _CCCL_TRY_RUNTIME_API(
      cub::DevicePartition::If,
      "If three-way failed",
      d_in,
      d_out_1,
      d_out_2,
      d_out_3,
      d_num_selected,
      static_cast<offset_t>(elements),
      select_op_1,
      select_op_2,
      env);
  });
}

NVBENCH_BENCH_TYPES(partition, NVBENCH_TYPE_AXES(fundamental_types, offset_types))
  .set_name("base")
  .set_type_axes_names({"T{ct}", "OffsetT{ct}"})
  .add_int64_power_of_two_axis("Elements{io}", nvbench::range(16, 28, 4))
  .add_string_axis("Entropy", {"1.000", "0.544", "0.000"});
