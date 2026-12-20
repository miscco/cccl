// SPDX-FileCopyrightText: Copyright (c) 2011-2023, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3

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
struct policy_selector
{
  [[nodiscard]] _CCCL_HOST_DEVICE constexpr auto operator()(cuda::compute_capability cc) const
    -> cub::ThreeWayPartitionPolicy
  {
    // The parameters replace the tuning of the library, which stays in charge of the claims per locality domain
    auto policy = cub::detail::three_way_partition::lookahead_policy_selector_from_types<InputT>{}(cc);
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

template <typename T, typename OffsetT>
void partition(nvbench::state& state, nvbench::type_list<T, OffsetT>)
{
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
