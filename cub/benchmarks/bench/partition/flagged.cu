// SPDX-FileCopyrightText: Copyright (c) 2011-2023, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3

#include <cub/device/device_partition.cuh>
#include <cub/device/dispatch/dispatch_common.cuh>

#include <thrust/count.h>
#include <thrust/device_vector.h>
#include <thrust/memory.h>

#include <cuda/__runtime/api_wrapper.h>
#include <cuda/std/algorithm> // IWYU pragma: keep
#include <cuda/std/type_traits>

#include <cstddef>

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
struct policy_selector
{
  [[nodiscard]] _CCCL_HOST_DEVICE constexpr auto operator()(cuda::compute_capability cc) const -> cub::PartitionPolicy
  {
    // The parameters replace the tuning of the library, which stays in charge of the claims per locality domain
    auto policy                    = cub::detail::select::partition_lookahead_policy_selector_from_types<InputT>{}(cc);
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

template <typename FlagsItT, typename T, typename OffsetT>
void init_output_partition_buffer(
  FlagsItT d_flags,
  OffsetT num_items,
  T* d_out,
  cub::detail::select::partition_distinct_output_t<T*, T*>& d_partition_out_buffer)
{
  const auto selected_elements = thrust::count(d_flags, d_flags + num_items, true);
  d_partition_out_buffer = cub::detail::select::partition_distinct_output_t<T*, T*>{d_out, d_out + selected_elements};
}

template <typename FlagsItT, typename T, typename OffsetT>
void init_output_partition_buffer(FlagsItT, OffsetT, T* d_out, T*& d_partition_out_buffer)
{
  d_partition_out_buffer = d_out;
}

template <typename T, typename OffsetT, typename UseDistinctPartitionT>
void flagged(nvbench::state& state, nvbench::type_list<T, OffsetT, UseDistinctPartitionT>)
{
  using offset_t                             = OffsetT;
  constexpr bool use_distinct_out_partitions = UseDistinctPartitionT::value;
  using output_it_t =
    ::cuda::std::conditional_t<use_distinct_out_partitions, cub::detail::select::partition_distinct_output_t<T*, T*>, T*>;

  // Retrieve axis parameters
  const auto elements       = static_cast<std::size_t>(state.get_int64("Elements{io}"));
  const bit_entropy entropy = str_to_entropy(state.get_string("Entropy"));

  auto generator = generate(elements, entropy);

  thrust::device_vector<T> in       = generator;
  thrust::device_vector<bool> flags = generator;
  thrust::device_vector<offset_t> num_selected(1);
  thrust::device_vector<T> out(elements);

  const T* d_in            = thrust::raw_pointer_cast(in.data());
  const bool* d_flags      = thrust::raw_pointer_cast(flags.data());
  offset_t* d_num_selected = thrust::raw_pointer_cast(num_selected.data());
  output_it_t d_out{};
  init_output_partition_buffer(flags.cbegin(), elements, thrust::raw_pointer_cast(out.data()), d_out);

  state.add_element_count(elements);
  state.add_global_memory_reads<T>(elements);
  state.add_global_memory_reads<bool>(elements);
  state.add_global_memory_writes<T>(elements);
  state.add_global_memory_writes<offset_t>(1);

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
      cub::DevicePartition::Flagged,
      "Flagged failed",
      d_in,
      d_flags,
      d_out,
      d_num_selected,
      static_cast<offset_t>(elements),
      env);
  });
}

using ::cuda::std::false_type;
using ::cuda::std::true_type;
#ifdef TUNE_DistinctPartitions
using distinct_partitions = nvbench::type_list<TUNE_DistinctPartitions>; // expands to "false_type" or "true_type"
#else // !defined(TUNE_DistinctPartitions)
using distinct_partitions = nvbench::type_list<false_type, true_type>;
#endif // TUNE_DistinctPartitions

NVBENCH_BENCH_TYPES(flagged, NVBENCH_TYPE_AXES(fundamental_types, offset_types, distinct_partitions))
  .set_name("base")
  .set_type_axes_names({"T{ct}", "OffsetT{ct}", "DistinctPartitions{ct}"})
  .add_int64_power_of_two_axis("Elements{io}", nvbench::range(16, 28, 4))
  .add_string_axis("Entropy", {"1.000", "0.544", "0.000"});
