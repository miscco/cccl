// SPDX-FileCopyrightText: Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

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
// in 4-byte items: the items of a thread take the same bytes for every item type
// %RANGE% TUNE_NOMINAL_ITEMS_PER_THREAD nipt 4:32:4
// %RANGE% TUNE_STAGES stg 1:4:1
// %RANGE% TUNE_LOOKAHEAD_ITEMS_PER_THREAD lipt 1:8:1
// 0: direct, 1: vectorized, 2: bulk
// %RANGE% TUNE_COPY cpy 0:2:1
// %RANGE% TUNE_L2_PREFETCH_KB l2p 0:64:4
// %RANGE% TUNE_L1_PREFETCH l1p 0:1:1
// %RANGE% TUNE_EVICT_FIRST ef 0:1:1
// 0: counter, 1: launch control
// %RANGE% TUNE_CLAIM clm 0:1:1
// %RANGE% TUNE_CLAIM_TILES ct 1:2:1

#if !TUNE_BASE
template <typename InputT>
struct bench_policy_selector
{
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr auto operator()(cuda::compute_capability cc) const -> cub::SelectPolicy
  {
    // The parameters replace the tuning of the library, which stays in charge of the claims per locality domain
    auto policy                    = cub::detail::select::lookahead_policy_selector_from_types<InputT>{}(cc);
    policy.lookahead.compute_warps = TUNE_COMPUTE_WARPS;
    policy.lookahead.items_per_thread =
      cub::detail::select::lookahead_items_per_thread(TUNE_NOMINAL_ITEMS_PER_THREAD, int{sizeof(InputT)});
    policy.lookahead.stages                     = TUNE_STAGES;
    policy.lookahead.lookahead_items_per_thread = TUNE_LOOKAHEAD_ITEMS_PER_THREAD;
    policy.lookahead.copy                       = static_cast<cub::SelectLookaheadCopy>(TUNE_COPY);
    policy.lookahead.l2_prefetch_bytes          = TUNE_L2_PREFETCH_KB * 1024;
    policy.lookahead.l1_prefetch                = TUNE_L1_PREFETCH != 0;
    policy.lookahead.evict_first                = TUNE_EVICT_FIRST != 0;
    policy.lookahead.claim                      = static_cast<cub::SelectLookaheadClaim>(TUNE_CLAIM);
    policy.lookahead.claim_tiles                = TUNE_CLAIM_TILES;
    return policy;
  }
};
#endif // !TUNE_BASE

template <typename T, typename InPlace>
static void unique(nvbench::state& state, nvbench::type_list<T, InPlace>)
{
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
  state.exec(nvbench::exec_tag::gpu | nvbench::exec_tag::no_batch, [&](nvbench::launch& launch) {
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
        d_in,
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
  });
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
