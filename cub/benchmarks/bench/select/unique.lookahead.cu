// SPDX-FileCopyrightText: Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

// This tunes the lookahead implementation of DeviceSelect, which has entirely different tuning parameters than the
// implementation based on decoupled look-back and replaces it where the cooperative groups of libcu++ are enabled.
#define _CCCL_ENABLE_GROUPS 1

#include <cub/device/device_select.cuh>

#include <thrust/device_vector.h>
#include <thrust/memory.h>

#include <cuda/__runtime/api_wrapper.h>
#include <cuda/std/__functional/operations.h>
#include <cuda/std/__type_traits/integral_constant.h>
#include <cuda/std/algorithm> // IWYU pragma: keep

#include <cstdint>

#include <nvbench_helper.cuh>

#if !TUNE_BASE
#  include <cub/device/dispatch/tuning/tuning_select_if.cuh>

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
#  include "lookahead.cuh"

template <typename InputT>
using bench_policy_selector =
  lookahead_bench_selector<InputT, cub::detail::select::lookahead_policy_selector_from_types<InputT>>;
#endif // !TUNE_BASE

template <typename T, typename InPlace>
static void unique(nvbench::state& state, nvbench::type_list<T, InPlace>)
{
#if !TUNE_BASE
  if (bench_policy_selector<T>::skip(state))
  {
    return;
  }
#endif // !TUNE_BASE
  using offset_t = int64_t;

  // Retrieve axis parameters
  const auto elements         = state.get_int64("Elements{io}");
  const auto max_segment_size = state.get_int64("MaxSegSize");

  thrust::device_vector<T> in = generate.uniform.key_segments(elements, /* min_segmented_size */ 1, max_segment_size);
  thrust::device_vector<T> out(elements, thrust::no_init);
  thrust::device_vector<offset_t> num_unique_out(1);

  T* d_in                = thrust::raw_pointer_cast(in.data());
  T* d_out               = thrust::raw_pointer_cast(out.data());
  offset_t* d_num_unique = thrust::raw_pointer_cast(num_unique_out.data());

  // Get number of unique elements for metrics
  _CCCL_TRY_RUNTIME_API(
    cub::DeviceSelect::Unique,
    "select_unique failed",
    d_in,
    d_out,
    d_num_unique,
    static_cast<offset_t>(elements),
    ::cuda::std::equal_to<>{});
  _CCCL_TRY_RUNTIME_API(cudaDeviceSynchronize, "Sync failed");
  const offset_t num_unique = num_unique_out[0];

  state.add_element_count(elements);
  state.add_global_memory_reads<T>(elements);
  state.add_global_memory_writes<T>(num_unique);
  state.add_global_memory_writes<offset_t>(1);

  caching_allocator_t alloc;
  state.exec(nvbench::exec_tag::gpu | nvbench::exec_tag::timer, [&](nvbench::launch& launch, auto& timer) {
    // Restore the original distribution for every invocation without timing the device copy.
    if constexpr (InPlace::value)
    {
      _CCCL_TRY_RUNTIME_API(
        cudaMemcpyAsync,
        "Restoring input failed",
        d_out,
        d_in,
        in.size() * sizeof(T),
        cudaMemcpyDeviceToDevice,
        launch.get_stream().get_stream());
    }
    timer.start();
    auto env = cub_bench_env(
      alloc,
      launch
#if !TUNE_BASE
      ,
      cuda::execution::tune(bench_policy_selector<T>{})
#endif // !TUNE_BASE
    );
    if constexpr (InPlace::value)
    {
      _CCCL_TRY_RUNTIME_API(
        cub::DeviceSelect::Unique,
        "select_unique failed",
        d_out,
        d_num_unique,
        static_cast<offset_t>(elements),
        ::cuda::std::equal_to<>{},
        env);
    }
    else
    {
      _CCCL_TRY_RUNTIME_API(
        cub::DeviceSelect::Unique,
        "select_unique failed",
        d_in,
        d_out,
        d_num_unique,
        static_cast<offset_t>(elements),
        ::cuda::std::equal_to<>{},
        env);
    }
    timer.stop();
  });
  if (num_unique_out[0] != num_unique)
  {
    state.skip("Unexpected selected count");
  }
}

using ::cuda::std::false_type;
using ::cuda::std::true_type;
#ifdef TUNE_InPlace
using is_in_place = nvbench::type_list<TUNE_InPlace>; // expands to "false_type" or "true_type"
#else // !defined(TUNE_InPlace)
using is_in_place = nvbench::type_list<false_type, true_type>;
#endif // TUNE_InPlace

NVBENCH_BENCH_TYPES(unique, NVBENCH_TYPE_AXES(fundamental_types, is_in_place))
  .set_name("base")
  .set_type_axes_names({"T{ct}", "InPlace{ct}"})
  .add_int64_power_of_two_axis("Elements{io}", nvbench::range(16, 28, 4))
  .add_int64_power_of_two_axis("MaxSegSize", {1, 4, 8});
