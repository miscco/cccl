// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// The cooperative select and partition algorithms are built on the groups of libcu++
#define _CCCL_ENABLE_GROUPS 1

#include "insert_nested_NVTX_range_guard.h"

#include <cub/detail/launcher/cuda_runtime.cuh>
#include <cub/device/dispatch/tuning/tuning_select_lookahead.cuh>

#include <thrust/memory.h>

#include <cuda/__coop/__select/launch.h>
#include <cuda/__coop/__select/role_synchronizer.h>
#include <cuda/__coop/partition.h>
#include <cuda/__coop/select.h>
#include <cuda/execution.tune.h>
#include <cuda/std/algorithm>
#include <cuda/std/cstddef>
#include <cuda/std/cstdint>
#include <cuda/std/type_traits>

#include "cub_test_macros.h"
#include <c2h/catch2_test_helper.h>

#if _CUB_HAS_SELECT_LOOKAHEAD()
namespace coop = cuda::__coop;

using default_tuning           = coop::__select::__default_tuning_selector<int>;
using default_three_way_tuning = coop::__select::__default_three_way_tuning_selector<int>;

// Without a tuning in its environment an algorithm takes the default tuning of the type of its items.
static_assert(cuda::std::is_same_v<
              coop::__select::__select_tuning_getter_t<cuda::std::execution::env<>, const int*>,
              coop::__select::__select_tuning_getter_t<decltype(cuda::execution::tune(default_tuning{})), const int*>>);
static_assert(cuda::std::is_same_v<
              coop::__select::__three_way_tuning_getter_t<cuda::std::execution::env<>, const int*>,
              coop::__select::__three_way_tuning_getter_t<decltype(cuda::execution::tune(default_three_way_tuning{})),
                                                          const int*>>);

//! A tuning with tiles of 32 items, of which small inputs have many.
struct small_tiles
{
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr coop::select_tuning operator()(cuda::compute_capability) const
  {
    coop::select_tuning tuning{};
    tuning.compute_warps    = 1;
    tuning.items_per_thread = 1;
    tuning.copy             = coop::select_copy::direct;
    return tuning;
  }
};

using tunings           = c2h::type_list<default_tuning, small_tiles>;
using three_way_tunings = c2h::type_list<default_three_way_tuning, small_tiles>;

//! Bytes at the start of the shared memory of a block that the kernel keeps for itself
inline constexpr int kept_shared_bytes = 64;

//! The named barrier of a block that the kernel hands to the compute warps of an algorithm
inline constexpr int compute_barrier = 5;

//! The launch shape of a kernel that runs an algorithm of `tuning` on items of type int in the shared memory that it
//! does not keep.
[[nodiscard]] constexpr coop::__select::__launch_shape shape_of(const coop::select_tuning& tuning)
{
  return coop::__select::__launch_shape_of(
    tuning, int{sizeof(int)}, int{alignof(int)}, true, coop::__select::__max_smem_per_block - kept_shared_bytes);
}

//! The launch shape of the kernel of `TuningSelector`, for the target that the kernel is compiled for.
template <class TuningSelector>
inline constexpr coop::__select::__launch_shape kernel_shape =
  shape_of(TuningSelector{}(cuda::compute_capability{coop::__select::__tuning_cc().get()}));

//! Runs `Algorithm` on `args` in the blocks of its grid, as the kernel of a user does: first without temporary
//! storage for the bytes that it takes, which go to `d_queried_bytes`, then with the storage at `d_temp_storage`.
//! `TuningSelector` tunes the algorithm. The launch gives each block shared memory for the bytes that the kernel keeps
//! and `num_stages` stages behind them. A block that finds its own bytes changed sets `d_kept_bytes_changed`. The
//! compute warps of the algorithm synchronize with the named barrier `compute_barrier`.
template <class TuningSelector, class Algorithm, class... Args>
__launch_bounds__(kernel_shape<TuningSelector>.__block_threads_,
                  kernel_shape<TuningSelector>.__min_blocks_per_sm_) __global__
  void group_kernel(
    void* d_temp_storage, std::size_t* d_queried_bytes, int* d_kept_bytes_changed, int num_stages, Args... args)
{
  extern __shared__ __align__(16) unsigned char block_memory[];
  if (threadIdx.x == 0)
  {
    for (int i = 0; i < kept_shared_bytes; ++i)
    {
      block_memory[i] = static_cast<unsigned char>(i + 1);
    }
  }

  const coop::this_grid grid{cuda::hierarchy{
    cuda::gpu_thread, cuda::grid_dims(gridDim.x), cuda::block_dims<kernel_shape<TuningSelector>.__block_threads_>()}};
  const cuda::std::execution::env env{
    cuda::execution::tune(TuningSelector{}),
    coop::__select::__with(coop::__select::__stage_count{num_stages}),
    coop::__select::__with(coop::__select::__shared_memory{block_memory + kept_shared_bytes}),
    coop::__select::__with_role_synchronizer(coop::__select::__role_group_synchronizer<compute_barrier>{})};
  static_assert(cuda::std::is_same_v<coop::__select::__role_synchronizer_t<decltype(env)>,
                                     coop::__select::__role_group_synchronizer<compute_barrier>>);

  std::size_t temp_storage_bytes = 0;
  Algorithm{}(grid, nullptr, temp_storage_bytes, args..., env);
  if (blockIdx.x == 0 && threadIdx.x == 0)
  {
    *d_queried_bytes = temp_storage_bytes;
  }
  Algorithm{}(grid, d_temp_storage, temp_storage_bytes, args..., env);

  // Every thread of the block has left the algorithm
  __syncthreads();
  if (threadIdx.x == 0)
  {
    for (int i = 0; i < kept_shared_bytes; ++i)
    {
      if (block_memory[i] != static_cast<unsigned char>(i + 1))
      {
        atomicExch(d_kept_bytes_changed, 1);
      }
    }
  }
}

//! Launches `Algorithm` on `args` as <cuda/__coop/__select/launch.h> describes it to the host of any kernel, without
//! the dispatch of CUB: for `num_items` items of type int and `NumCounts` counts per tile.
template <int NumCounts, class TuningSelector, class Algorithm, class... Args>
void launch(int num_items, Args... args)
{
  CUB_DETAIL_DEFAULT_KERNEL_LAUNCHER_FACTORY launcher_factory{};
  cuda::compute_capability cc{};
  REQUIRE(cudaSuccess == launcher_factory.PtxComputeCap(cc));
  const coop::select_tuning tuning = TuningSelector{}(cc);
  const auto kernel                = &group_kernel<TuningSelector, Algorithm, Args...>;
  constexpr int item_size          = int{sizeof(int)};

  // The kernel is compiled with the launch bounds of this shape
  const auto shape = shape_of(tuning);
  REQUIRE(shape.__num_stages_ > 0);
  const int shared_memory_bytes = kept_shared_bytes + shape.__shared_memory_bytes_;
  // One launch handles a batch
  REQUIRE(num_items <= coop::__select::__launch_batch_items(tuning, item_size));

  // The blocks that the device runs at once
  int occupancy = 0;
  int sm_count  = 0;
  REQUIRE(
    cudaSuccess == launcher_factory.MaxSmOccupancy(occupancy, kernel, shape.__block_threads_, shared_memory_bytes));
  REQUIRE(cudaSuccess == launcher_factory.MultiProcessorCount(sm_count));
  const int grid =
    coop::__select::__launch_grid_blocks(tuning, item_size, num_items, (cuda::std::max) (occupancy, 1) * sm_count);

  const auto bytes = coop::__select::__launch_storage_bytes<NumCounts>(tuning, item_size, num_items);
  c2h::device_vector<unsigned char> temp_storage(bytes, 0);
  c2h::device_vector<std::size_t> queried_bytes(1, 0);
  c2h::device_vector<int> kept_bytes_changed(1, 0);
  REQUIRE(
    cudaSuccess
    == launcher_factory(grid, shape.__block_threads_, shared_memory_bytes, cudaStream_t{})
         .doit(kernel,
               static_cast<void*>(thrust::raw_pointer_cast(temp_storage.data())),
               thrust::raw_pointer_cast(queried_bytes.data()),
               thrust::raw_pointer_cast(kept_bytes_changed.data()),
               shape.__num_stages_,
               args...));
  REQUIRE(cudaSuccess == cudaDeviceSynchronize());
  REQUIRE(queried_bytes[0] == bytes);
  REQUIRE(kept_bytes_changed[0] == 0);
}

// The overloads of each cooperative algorithm
struct select_if_fn
{
  template <class... Args>
  __device__ void operator()(Args&&... args) const
  {
    coop::select_if(args...);
  }
};

struct select_flagged_fn
{
  template <class... Args>
  __device__ void operator()(Args&&... args) const
  {
    coop::select_flagged(args...);
  }
};

struct select_flagged_if_fn
{
  template <class... Args>
  __device__ void operator()(Args&&... args) const
  {
    coop::select_flagged_if(args...);
  }
};

struct unique_fn
{
  template <class... Args>
  __device__ void operator()(Args&&... args) const
  {
    coop::unique(args...);
  }
};

struct partition_if_fn
{
  template <class... Args>
  __device__ void operator()(Args&&... args) const
  {
    coop::partition_if(args...);
  }
};

struct partition_flagged_fn
{
  template <class... Args>
  __device__ void operator()(Args&&... args) const
  {
    coop::partition_flagged(args...);
  }
};

struct is_odd
{
  __device__ bool operator()(int value) const
  {
    return (value & 1) != 0;
  }
};

struct is_multiple_of_four
{
  __device__ bool operator()(int value) const
  {
    return (value & 3) == 0;
  }
};

struct has_same_parity
{
  __device__ bool operator()(int lhs, int rhs) const
  {
    return ((lhs ^ rhs) & 1) == 0;
  }
};

//! The items of `items` whose flag in `flags` is set
template <class Flags>
c2h::host_vector<int> selected(const c2h::host_vector<int>& items, const Flags& flags)
{
  c2h::host_vector<int> result;
  for (std::size_t i = 0; i < items.size(); ++i)
  {
    if (flags[i])
    {
      result.push_back(items[i]);
    }
  }
  return result;
}

//! The items of `items` whose flag in `flags` is set, then the others in reverse order
template <class Flags>
c2h::host_vector<int> partitioned(const c2h::host_vector<int>& items, const Flags& flags)
{
  c2h::host_vector<int> result = selected(items, flags);
  for (std::size_t i = items.size(); i-- > 0;)
  {
    if (!flags[i])
    {
      result.push_back(items[i]);
    }
  }
  return result;
}

CUB_TEST("The blocks of a grid select with the cooperative algorithms", "[device][select]", CUB_SMALL, tunings)
{
  using tuning        = c2h::get<0, TestType>;
  const int num_items = GENERATE(1, 4099, 100003);
  const bool in_place = GENERATE(false, true);

  c2h::device_vector<int> in(num_items);
  c2h::gen(C2H_SEED(1), in);
  c2h::device_vector<int> flags(num_items);
  c2h::gen(C2H_SEED(1), flags, 0, 3);
  const c2h::host_vector<int> h_in    = in;
  const c2h::host_vector<int> h_flags = flags;

  c2h::device_vector<int> out(in_place ? 0 : num_items);
  c2h::device_vector<int> num_selected_out(1, -1);
  int* const d_in               = thrust::raw_pointer_cast(in.data());
  int* const d_flags            = thrust::raw_pointer_cast(flags.data());
  int* const d_out              = thrust::raw_pointer_cast(out.data());
  int* const d_num_selected_out = thrust::raw_pointer_cast(num_selected_out.data());
  const std::int64_t size       = num_items;

  c2h::host_vector<bool> reference_flags(num_items);
  SECTION("select_if")
  {
    for (int i = 0; i < num_items; ++i)
    {
      reference_flags[i] = (h_in[i] & 1) != 0;
    }
    if (in_place)
    {
      launch<1, tuning, select_if_fn>(num_items, d_in, d_num_selected_out, size, is_odd{});
    }
    else
    {
      launch<1, tuning, select_if_fn>(num_items, d_in, d_out, d_num_selected_out, size, is_odd{});
    }
  }
  SECTION("select_flagged")
  {
    for (int i = 0; i < num_items; ++i)
    {
      reference_flags[i] = h_flags[i] != 0;
    }
    if (in_place)
    {
      launch<1, tuning, select_flagged_fn>(num_items, d_in, d_flags, d_num_selected_out, size);
    }
    else
    {
      launch<1, tuning, select_flagged_fn>(num_items, d_in, d_flags, d_out, d_num_selected_out, size);
    }
  }
  SECTION("select_flagged_if")
  {
    for (int i = 0; i < num_items; ++i)
    {
      reference_flags[i] = (h_flags[i] & 1) != 0;
    }
    if (in_place)
    {
      launch<1, tuning, select_flagged_if_fn>(num_items, d_in, d_flags, d_num_selected_out, size, is_odd{});
    }
    else
    {
      launch<1, tuning, select_flagged_if_fn>(num_items, d_in, d_flags, d_out, d_num_selected_out, size, is_odd{});
    }
  }
  SECTION("unique")
  {
    for (int i = 0; i < num_items; ++i)
    {
      reference_flags[i] = i == 0 || ((h_in[i] ^ h_in[i - 1]) & 1) != 0;
    }
    if (in_place)
    {
      launch<1, tuning, unique_fn>(num_items, d_in, d_num_selected_out, size, has_same_parity{});
    }
    else
    {
      launch<1, tuning, unique_fn>(num_items, d_in, d_out, d_num_selected_out, size, has_same_parity{});
    }
  }

  const c2h::host_vector<int> reference = selected(h_in, reference_flags);
  auto& result                          = in_place ? in : out;
  REQUIRE(static_cast<int>(reference.size()) == num_selected_out[0]);
  result.resize(num_selected_out[0]);
  REQUIRE(reference == result);
}

CUB_TEST("The blocks of a grid partition with the cooperative algorithms", "[device][partition]", CUB_SMALL, tunings)
{
  using tuning        = c2h::get<0, TestType>;
  const int num_items = GENERATE(1, 4099, 100003);

  c2h::device_vector<int> in(num_items);
  c2h::gen(C2H_SEED(1), in);
  c2h::device_vector<int> flags(num_items);
  c2h::gen(C2H_SEED(1), flags, 0, 1);
  const c2h::host_vector<int> h_in    = in;
  const c2h::host_vector<int> h_flags = flags;

  c2h::device_vector<int> out(num_items);
  c2h::device_vector<int> num_selected_out(1, -1);
  int* const d_in               = thrust::raw_pointer_cast(in.data());
  int* const d_flags            = thrust::raw_pointer_cast(flags.data());
  int* const d_out              = thrust::raw_pointer_cast(out.data());
  int* const d_num_selected_out = thrust::raw_pointer_cast(num_selected_out.data());
  const std::int64_t size       = num_items;

  c2h::host_vector<bool> reference_flags(num_items);
  SECTION("partition_if")
  {
    for (int i = 0; i < num_items; ++i)
    {
      reference_flags[i] = (h_in[i] & 1) != 0;
    }
    launch<1, tuning, partition_if_fn>(num_items, d_in, d_out, d_num_selected_out, size, is_odd{});
  }
  SECTION("partition_flagged")
  {
    for (int i = 0; i < num_items; ++i)
    {
      reference_flags[i] = h_flags[i] != 0;
    }
    launch<1, tuning, partition_flagged_fn>(num_items, d_in, d_flags, d_out, d_num_selected_out, size);
  }

  const c2h::host_vector<int> reference = partitioned(h_in, reference_flags);
  REQUIRE(static_cast<int>(selected(h_in, reference_flags).size()) == num_selected_out[0]);
  REQUIRE(reference == out);
}

CUB_TEST("The blocks of a grid partition into three parts with the cooperative algorithm",
         "[device][partition]",
         CUB_SMALL,
         three_way_tunings)
{
  using tuning        = c2h::get<0, TestType>;
  const int num_items = GENERATE(1, 4099, 100003);

  c2h::device_vector<int> in(num_items);
  c2h::gen(C2H_SEED(1), in);
  const c2h::host_vector<int> h_in = in;
  c2h::host_vector<int> reference_first;
  c2h::host_vector<int> reference_second;
  c2h::host_vector<int> reference_unselected;
  for (const int value : h_in)
  {
    ((value & 1) != 0 ? reference_first : (value & 3) == 0 ? reference_second : reference_unselected).push_back(value);
  }

  c2h::device_vector<int> first(num_items);
  c2h::device_vector<int> second(num_items);
  c2h::device_vector<int> unselected(num_items);
  c2h::device_vector<int> num_selected_out(2, -1);
  launch<2, tuning, partition_if_fn>(
    num_items,
    thrust::raw_pointer_cast(in.data()),
    thrust::raw_pointer_cast(first.data()),
    thrust::raw_pointer_cast(second.data()),
    thrust::raw_pointer_cast(unselected.data()),
    thrust::raw_pointer_cast(num_selected_out.data()),
    std::int64_t{num_items},
    is_odd{},
    is_multiple_of_four{});

  REQUIRE(static_cast<int>(reference_first.size()) == num_selected_out[0]);
  REQUIRE(static_cast<int>(reference_second.size()) == num_selected_out[1]);
  first.resize(reference_first.size());
  second.resize(reference_second.size());
  unselected.resize(reference_unselected.size());
  REQUIRE(reference_first == first);
  REQUIRE(reference_second == second);
  REQUIRE(reference_unselected == unselected);
}
#endif // _CUB_HAS_SELECT_LOOKAHEAD()
