// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// DeviceSelect and DevicePartition run their lookahead implementation, which the tests here are specific to
#define _CCCL_ENABLE_GROUPS 1

#include "insert_nested_NVTX_range_guard.h"

#include <cub/device/device_partition.cuh>
#include <cub/device/device_select.cuh>
#include <cub/device/dispatch/tuning/tuning_select_if.cuh>

#include <thrust/count.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/memory.h>

#include <cuda/execution.tune.h>
#include <cuda/std/cstdint>
#include <cuda/std/limits>

#include "cub_test_macros.h"
#include <c2h/catch2_test_helper.h>

#if _CUB_HAS_SELECT_LOOKAHEAD()
struct odd_reference
{
  __device__ bool operator()(int& value) const
  {
    return (value & 1) != 0;
  }
};

CUB_TEST("Select and partition pass the items to their predicate as lvalues", "[device][select][partition]", CUB_SMALL)
{
  c2h::device_vector<int> input{0, 1, 2, 3};
  c2h::device_vector<int> output(4);
  c2h::device_vector<int> count(1);
  auto* in  = thrust::raw_pointer_cast(input.data());
  auto* out = thrust::raw_pointer_cast(output.data());
  auto* n   = thrust::raw_pointer_cast(count.data());
  REQUIRE(cudaSuccess == cub::DeviceSelect::If(in, out, n, 4, odd_reference{}));
  REQUIRE(count[0] == 2);
  REQUIRE(output[0] == 1);
  REQUIRE(output[1] == 3);
  REQUIRE(cudaSuccess == cub::DevicePartition::If(in, out, n, 4, odd_reference{}));
  REQUIRE(count[0] == 2);
  const c2h::host_vector<int> expected{1, 3, 2, 0};
  REQUIRE(expected == output);
}

// The first tile can have both leading padding and a short tail. The flags have their own alignment.
CUB_TEST("Flagged and Unique agree on the first items of runs at unaligned tile boundaries",
         "[device][select]",
         CUB_SMALL)
{
  const int offset = GENERATE(1, 2, 3);
  const int size   = GENERATE(1, 5, 37, 16391);
  const int start  = 4 - offset;
  const int runs   = (size + 2) / 3;
  c2h::host_vector<int> values(offset + size, -1);
  c2h::host_vector<unsigned char> flags(size, 0);
  c2h::host_vector<int> expected(start + runs + 1, -1);
  for (int i = 0; i < size; ++i)
  {
    values[offset + i]      = i / 3;
    flags[i]                = static_cast<unsigned char>(i % 3 == 0);
    expected[start + i / 3] = i / 3;
  }

  c2h::device_vector<int> input          = values;
  c2h::device_vector<unsigned char> keep = flags;
  c2h::device_vector<int> count(1);
  const auto* in = thrust::raw_pointer_cast(input.data()) + offset;
  auto* n        = thrust::raw_pointer_cast(count.data());
  c2h::device_vector<int> selected(expected.size(), -1);
  REQUIRE(cudaSuccess
          == cub::DeviceSelect::Flagged(
            in, thrust::raw_pointer_cast(keep.data()), thrust::raw_pointer_cast(selected.data()) + start, n, size));
  REQUIRE(count[0] == runs);
  REQUIRE(expected == selected);

  count[0] = -1;
  c2h::device_vector<int> unique(expected.size(), -1);
  REQUIRE(cudaSuccess == cub::DeviceSelect::Unique(in, thrust::raw_pointer_cast(unique.data()) + start, n, size));
  REQUIRE(count[0] == runs);
  REQUIRE(expected == unique);
}

struct keep_all
{
  template <class T>
  __device__ bool operator()(const T&) const
  {
    return true;
  }
};

CUB_TEST("Select preserves volatile pointer access and bounds storage for large ranges", "[device][select]", CUB_SMALL)
{
  c2h::device_vector<int> input(8193, 42);
  c2h::device_vector<int> output(input.size());
  c2h::device_vector<int> count(1);
  auto* in  = thrust::raw_pointer_cast(input.data());
  auto* out = thrust::raw_pointer_cast(output.data());
  auto* n   = thrust::raw_pointer_cast(count.data());
  REQUIRE(cudaSuccess == cub::DeviceSelect::If(static_cast<volatile int*>(in), out, n, input.size(), keep_all{}));
  REQUIRE(input == output);
  REQUIRE(cudaSuccess == cub::DeviceSelect::If(out, static_cast<volatile int*>(in), n, input.size(), keep_all{}));
  REQUIRE(count[0] == static_cast<int>(input.size()));
  REQUIRE(input == output);
  size_t bytes{};
  auto* wide_count = static_cast<cuda::std::int64_t*>(nullptr);
  REQUIRE(
    cudaSuccess == cub::DeviceSelect::If(nullptr, bytes, in, out, wide_count, cuda::std::int64_t{1} << 44, keep_all{}));
  const size_t bounded = bytes;
  REQUIRE(bounded > 0);
  REQUIRE(cudaSuccess
          == cub::DeviceSelect::If(
            nullptr, bytes, in, out, wide_count, (cuda::std::numeric_limits<cuda::std::int64_t>::max)(), keep_all{}));
  REQUIRE(bytes == bounded);
}

// This aggregate has trivial members but assignment requires a live destination.
struct checked_item
{
  int cookie = 923390;
  int value  = 0;
  template <class T>
  __host__ __device__ checked_item& operator=(T& other)
  {
    value = cookie == 923390 ? other.value : -123;
    return *this;
  }
};

static_assert(cuda::is_trivially_copyable_v<checked_item>);
static_assert(!cub::detail::select::can_stage_v<checked_item>);

CUB_TEST("Selection into live aggregates preserves the payload", "[device][select]", CUB_SMALL)
{
  const int num_items = GENERATE(10, 8193);
  c2h::host_vector<checked_item> values(num_items);
  for (int i = 0; i < num_items; ++i)
  {
    values[i].value = i + 100;
  }
  c2h::device_vector<checked_item> input = values;
  c2h::device_vector<checked_item> output(num_items);
  c2h::device_vector<int> count(1);
  REQUIRE(cudaSuccess
          == cub::DeviceSelect::If(
            thrust::raw_pointer_cast(input.data()),
            thrust::raw_pointer_cast(output.data()),
            thrust::raw_pointer_cast(count.data()),
            num_items,
            keep_all{}));
  REQUIRE(count[0] == num_items);
  c2h::host_vector<checked_item> result = output;
  for (int i = 0; i < num_items; ++i)
  {
    REQUIRE(result[i].value == i + 100);
  }
}

template <int Stages>
struct direct_selector
{
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr cub::SelectPolicy operator()(cuda::compute_capability) const
  {
    cub::SelectPolicy p{};
    p.lookahead.compute_warps    = 1;
    p.lookahead.items_per_thread = 1;
    p.lookahead.copy             = cub::SelectLookaheadCopy::direct;
    p.lookahead.stages           = Stages;
    return p;
  }
};

using stride_schedule = cuda::__coop::__select::__fixed_stride;

// A late increment may change only the low half. Closing before half the grid has started
// instead leaves a live counter, including when that counter crosses the 16-bit boundary.
static_assert(stride_schedule::__initial_state(stride_schedule::__max_blocks - 1) == stride_schedule::__max_blocks);
static_assert(stride_schedule::__initial_state(stride_schedule::__max_blocks) == stride_schedule::__counter);
static_assert(stride_schedule::__initial_state(65536) == stride_schedule::__counter);
static_assert(stride_schedule::__first_tile(0, 7) == 0);
static_assert(stride_schedule::__first_tile(7, 7) == 7);
static_assert(stride_schedule::__first_tile(stride_schedule::__close(4, 8) + 3, 500000) == 500000);
static_assert(stride_schedule::__first_tile(stride_schedule::__close(1, 8), 500000) == 1);
static_assert(stride_schedule::__first_tile(stride_schedule::__close(1, 8) + 65535, 500000) == 65536);
static_assert(stride_schedule::__close(stride_schedule::__max_blocks, stride_schedule::__max_blocks)
              < stride_schedule::__counter);

template <class Policy>
struct fixed_stride_selector
{
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr Policy operator()(cuda::compute_capability cc) const
  {
    Policy p{};
    p.lookahead       = direct_selector<2>{}(cc).lookahead;
    p.lookahead.claim = cub::SelectLookaheadClaim::fixed_stride;
    return p;
  }
};

struct is_odd
{
  __device__ bool operator()(int value) const
  {
    return (value & 1) != 0;
  }
};

CUB_TEST("Fixed stride select preserves order across stage wraps and batches", "[device][select]", CUB_SMALL)
{
  constexpr auto policy  = fixed_stride_selector<cub::SelectPolicy>{}(cuda::compute_capability{8, 0});
  constexpr int capacity = static_cast<int>(cuda::__coop::__select::__batch_capacity(policy.lookahead, 0));
  const int size         = GENERATE(0, 1, 31, 32, 33, 65537, capacity + 9);
  c2h::device_vector<int> output(size / 2 + 2, -1);
  c2h::device_vector<int> count(1, -1);
  REQUIRE(
    cudaSuccess
    == cub::DeviceSelect::If(
      thrust::counting_iterator<int>(0),
      thrust::raw_pointer_cast(output.data()) + 1,
      thrust::raw_pointer_cast(count.data()),
      size,
      is_odd{},
      cuda::execution::tune(fixed_stride_selector<cub::SelectPolicy>{})));
  REQUIRE(count[0] == size / 2);
  c2h::host_vector<int> expected(output.size(), -1);
  for (int i = 0; i < size / 2; ++i)
  {
    expected[1 + i] = 2 * i + 1;
  }
  REQUIRE(expected == output);
}

CUB_TEST("In-place Unique carries its predecessor and prefix across batches", "[device][select]", CUB_SMALL)
{
  constexpr auto policy  = direct_selector<1>{}(cuda::compute_capability{8, 0});
  constexpr int boundary = static_cast<int>(cuda::__coop::__select::__batch_capacity(policy.lookahead, 0));
  c2h::device_vector<int> input(boundary + 2, 1);
  input[boundary + 1] = 2;
  c2h::device_vector<int> count(1);
  REQUIRE(cudaSuccess
          == cub::DeviceSelect::Unique(
            thrust::raw_pointer_cast(input.data()),
            thrust::raw_pointer_cast(count.data()),
            boundary + 2,
            cuda::execution::tune(direct_selector<1>{})));
  REQUIRE(count[0] == 2);
  REQUIRE(input[0] == 1);
  REQUIRE(input[1] == 2);
}

// Observing whether the boundary was written avoids depending on CTA scheduling to trigger a race.
struct tracked_key
{
  int value       = 0;
  int assignments = 0;

  tracked_key()                   = default;
  tracked_key(const tracked_key&) = default;

  __host__ __device__ tracked_key& operator=(const tracked_key& rhs)
  {
    value = rhs.value;
    ++assignments;
    return *this;
  }

  __host__ __device__ bool operator==(const tracked_key& rhs) const
  {
    return value == rhs.value;
  }
};

CUB_TEST("In-place Unique leaves the predecessor of a duplicate untouched", "[device][select]", CUB_SMALL)
{
  constexpr int tile = 32;
  c2h::host_vector<tracked_key> keys(tile + 1);
  for (int i = 0; i < tile; ++i)
  {
    keys[i].value = i;
  }
  keys[tile].value                      = tile - 1;
  c2h::device_vector<tracked_key> input = keys;
  c2h::device_vector<int> count(1);
  auto* data = thrust::raw_pointer_cast(input.data());
  int before{};
  int after{};
  REQUIRE(cudaSuccess == cudaMemcpy(&before, &data[tile - 1].assignments, sizeof(int), cudaMemcpyDeviceToHost));
  REQUIRE(cudaSuccess
          == cub::DeviceSelect::Unique(
            data, thrust::raw_pointer_cast(count.data()), tile + 1, cuda::execution::tune(direct_selector<1>{})));
  REQUIRE(count[0] == tile);
  REQUIRE(cudaSuccess == cudaMemcpy(&after, &data[tile - 1].assignments, sizeof(int), cudaMemcpyDeviceToHost));
  REQUIRE(after == before);
}

CUB_TEST("A stage ring may be deeper than the number of threads", "[device][select]", CUB_SMALL)
{
  constexpr int size = 1 << 22;
  c2h::device_vector<int> data(size, 1);
  c2h::device_vector<int> count(1);
  REQUIRE(cudaSuccess
          == cub::DeviceSelect::If(
            thrust::raw_pointer_cast(data.data()),
            thrust::raw_pointer_cast(count.data()),
            size,
            keep_all{},
            cuda::execution::tune(direct_selector<97>{})));
  REQUIRE(count[0] == size);
}

// Short stripes force multiple batches with very little memory.
template <class Policy>
struct striped_selector
{
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr Policy operator()(cuda::compute_capability cc) const
  {
    Policy p{};
    p.lookahead                       = direct_selector<2>{}(cc).lookahead;
    p.lookahead.locality_domains      = 2;
    p.lookahead.locality_stripe_bytes = 16;
    return p;
  }
};

struct has_remainder
{
  int expected;
  __device__ bool operator()(int value) const
  {
    return value % 3 == expected;
  }
};

// A storage query must use the same count layout as the compiled kernel.
constexpr cub::SelectLookaheadPolicy vector_policy{};
static_assert(cuda::__coop::__select::__state_bytes<2>(vector_policy, 1, 0)
              == sizeof(cub::detail::select::lookahead::tile_state_t) + sizeof(cuda::std::uint32_t));
constexpr cub::SelectLookaheadPolicy with_bulk_copies(cub::SelectLookaheadPolicy policy)
{
  policy.copy = cub::SelectLookaheadCopy::bulk;
  return policy;
}
static_assert(cuda::__coop::__select::__uses_packed_counts(vector_policy));
static_assert(!cuda::__coop::__select::__uses_packed_counts(with_bulk_copies(vector_policy)));
// With bulk copies both counts take one tile state of the scan, behind the counter at its alignment.
static_assert(cuda::__coop::__select::__state_bytes<2>(with_bulk_copies(vector_policy), 1, 0)
              == 2 * sizeof(cub::detail::warpspeed::tile_state_t<cuda::std::uint64_t>));
static_assert(cuda::__coop::__select::__state_bytes<1>(with_bulk_copies(vector_policy), 1, 0)
              == 2 * sizeof(cub::detail::select::lookahead::tile_state_t));

struct belongs_to_tile
{
  int part;
  __device__ bool operator()(int index) const
  {
    return (index / 32) % 3 == part;
  }
};

CUB_TEST("Three-way partition distinguishes an empty count pair from an unpublished tile",
         "[device][partition]",
         CUB_SMALL)
{
  using selector         = fixed_stride_selector<cub::ThreeWayPartitionPolicy>;
  constexpr auto policy  = selector{}(cuda::compute_capability{8, 0}).lookahead;
  constexpr int capacity = static_cast<int>(cuda::__coop::__select::__batch_capacity(policy, 0));
  static_assert(cuda::__coop::__select::__state_bytes<2>(policy, 81, 0)
                == sizeof(cub::detail::select::lookahead::tile_state_t) + 3 * sizeof(cuda::std::uint32_t));
  const int size = GENERATE(0, 96, 97, capacity + 37);
  c2h::host_vector<int> expected(size + 4, -1);
  int counts[3]{};
  int pos = 1;
  for (int part = 0; part < 3; ++part)
  {
    for (int i = 32 * part; i < size; i += 96)
    {
      for (int j = i; j < i + 32 && j < size; ++j)
      {
        expected[pos++] = j;
        ++counts[part];
      }
    }
    ++pos;
  }
  c2h::device_vector<int> output(size + 4, -1);
  c2h::device_vector<int> count(2, -1);
  auto* first  = thrust::raw_pointer_cast(output.data()) + 1;
  auto* second = first + counts[0] + 1;
  auto* last   = second + counts[1] + 1;
  REQUIRE(
    cudaSuccess
    == cub::DevicePartition::If(
      thrust::counting_iterator<int>(0),
      first,
      second,
      last,
      thrust::raw_pointer_cast(count.data()),
      size,
      belongs_to_tile{0},
      belongs_to_tile{1},
      cuda::execution::tune(selector{})));
  REQUIRE(count[0] == counts[0]);
  REQUIRE(count[1] == counts[1]);
  const bool matches = expected == output;
  REQUIRE(matches);
}

CUB_TEST("Partition carries both counts and preserves output order across batches", "[device][partition]", CUB_SMALL)
{
  constexpr auto policy  = striped_selector<cub::PartitionPolicy>{}(cuda::compute_capability{8, 0});
  constexpr int stripe   = cub::detail::select::lookahead_stripe_items(policy.lookahead, sizeof(int));
  constexpr int capacity = static_cast<int>(cuda::__coop::__select::__batch_capacity(policy.lookahead, stripe));
  constexpr int size     = 2 * capacity + 7;
  constexpr int first    = (size + 2) / 3;
  constexpr int second   = (size + 1) / 3;
  c2h::device_vector<int> output(size + 2, -1);
  c2h::device_vector<int> count(2);
  auto* out = thrust::raw_pointer_cast(output.data()) + 1;
  auto* n   = thrust::raw_pointer_cast(count.data());
  const thrust::counting_iterator<int> in(0);
  const bool three_way = GENERATE(false, true);
  if (three_way)
  {
    REQUIRE(
      cudaSuccess
      == cub::DevicePartition::If(
        in,
        out,
        out + first,
        out + first + second,
        n,
        size,
        has_remainder{0},
        has_remainder{1},
        cuda::execution::tune(striped_selector<cub::ThreeWayPartitionPolicy>{})));
    REQUIRE(count[1] == second);
  }
  else
  {
    REQUIRE(cudaSuccess
            == cub::DevicePartition::If(
              in, out, n, size, has_remainder{0}, cuda::execution::tune(striped_selector<cub::PartitionPolicy>{})));
  }
  REQUIRE(count[0] == first);
  c2h::host_vector<int> expected(size + 2, -1);
  int back = size;
  for (int i = 0; i < size; ++i)
  {
    if (i % 3 == 0)
    {
      expected[1 + i / 3] = i;
    }
    else if (three_way)
    {
      expected[1 + first + (i % 3 == 1 ? 0 : second) + i / 3] = i;
    }
    else
    {
      expected[back--] = i;
    }
  }
  const bool matches = expected == output;
  REQUIRE(matches);
}

template <cub::SelectLookaheadCopy Copy>
struct copy_policy_selector
{
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr auto operator()(cuda::compute_capability cc) const -> cub::SelectPolicy
  {
    auto policy           = cub::detail::select::lookahead_policy_selector_from_types<int>{}(cc);
    policy.lookahead.copy = Copy;
    return policy;
  }
};

// Every compute capability supports these two. The default tuning covers bulk copies where they are available.
using copy_policies =
  c2h::enum_type_list<cub::SelectLookaheadCopy, cub::SelectLookaheadCopy::direct, cub::SelectLookaheadCopy::vectorized>;

struct is_set
{
  __device__ bool operator()(int flag) const
  {
    return flag != 0;
  }
};

CUB_TEST(
  "DeviceSelect::Flagged and FlaggedIf work with explicit copy policies", "[device][select]", CUB_SMALL, copy_policies)
{
  constexpr int num_items = 100003;
  const bool flagged_if   = GENERATE(false, true);
  const bool in_place     = GENERATE(false, true);

  c2h::device_vector<int> in(num_items);
  c2h::gen(C2H_SEED(2), in);
  c2h::device_vector<int> flags(num_items);
  c2h::gen(C2H_SEED(1), flags, 0, 1);

  const c2h::host_vector<int> h_in    = in;
  const c2h::host_vector<int> h_flags = flags;
  c2h::host_vector<int> reference;
  for (int i = 0; i < num_items; ++i)
  {
    if (h_flags[i] != 0)
    {
      reference.push_back(h_in[i]);
    }
  }

  c2h::device_vector<int> out(in_place ? 0 : num_items);
  c2h::device_vector<int> num_selected_out(1, 0);
  int* const d_in               = thrust::raw_pointer_cast(in.data());
  int* const d_flags            = thrust::raw_pointer_cast(flags.data());
  int* const d_out              = thrust::raw_pointer_cast(out.data());
  int* const d_num_selected_out = thrust::raw_pointer_cast(num_selected_out.data());
  const auto tuned_execution    = cuda::execution::tune(copy_policy_selector<c2h::get<0, TestType>::value>{});

  if (flagged_if)
  {
    REQUIRE(
      cudaSuccess
      == (in_place
            ? cub::DeviceSelect::FlaggedIf(d_in, d_flags, d_num_selected_out, num_items, is_set{}, tuned_execution)
            : cub::DeviceSelect::FlaggedIf(
                d_in, d_flags, d_out, d_num_selected_out, num_items, is_set{}, tuned_execution)));
  }
  else
  {
    REQUIRE(
      cudaSuccess
      == (in_place ? cub::DeviceSelect::Flagged(d_in, d_flags, d_num_selected_out, num_items, tuned_execution)
                   : cub::DeviceSelect::Flagged(d_in, d_flags, d_out, d_num_selected_out, num_items, tuned_execution)));
  }

  auto& result = in_place ? in : out;
  REQUIRE(static_cast<int>(reference.size()) == num_selected_out[0]);
  result.resize(num_selected_out[0]);
  REQUIRE(reference == result);
}

// The tiles that the targets with bulk copies give 1- and 2-byte items, with the copies of every compute capability
template <class Policy, int ItemsPerThread, int Rows>
struct large_tile_selector
{
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr Policy operator()(cuda::compute_capability) const
  {
    Policy p{};
    p.lookahead.items_per_thread = ItemsPerThread;
    p.lookahead.rows             = Rows;
    return p;
  }
};

template <class T, int ItemsPerThread, int Rows>
struct large_tile
{
  using item_t = T;
  template <class Policy>
  using selector = large_tile_selector<Policy, ItemsPerThread, Rows>;
};

// A thread keeps the marks of its items in several words. The rows of the last tile end inside a word.
using large_tiles =
  c2h::type_list<large_tile<cuda::std::uint8_t, 112, 7>,
                 large_tile<cuda::std::uint16_t, 56, 7>,
                 large_tile<cuda::std::uint16_t, 48, 2>>;

CUB_TEST(
  "Select and partition classify more than 32 items per thread", "[device][select][partition]", CUB_SMALL, large_tiles)
{
  using tile_t = c2h::get<0, TestType>;
  using item_t = typename tile_t::item_t;
  // An unaligned input starts its first tile inside a vector
  const int offset = GENERATE(0, 1);
  const int size   = GENERATE(1, 77, 28677, 100003);

  c2h::host_vector<item_t> values(offset + size);
  c2h::host_vector<item_t> first;
  c2h::host_vector<item_t> second;
  c2h::host_vector<item_t> rest;
  c2h::host_vector<item_t> rejected;
  c2h::host_vector<item_t> heads;
  for (int i = 0; i < size; ++i)
  { // runs of three equal items
    const auto value   = static_cast<item_t>(i / 3);
    values[offset + i] = value;
    (value % 3 == 0 ? first : value % 3 == 1 ? second : rest).push_back(value);
    if (value % 3 != 0)
    {
      rejected.push_back(value);
    }
    if (i % 3 == 0)
    {
      heads.push_back(value);
    }
  }
  const int num_first  = static_cast<int>(first.size());
  const int num_second = static_cast<int>(second.size());

  c2h::device_vector<item_t> input = values;
  c2h::device_vector<int> count(2, -1);
  const auto* in = thrust::raw_pointer_cast(input.data()) + offset;
  auto* n        = thrust::raw_pointer_cast(count.data());

  SECTION("DeviceSelect::If")
  {
    c2h::device_vector<item_t> output(size);
    REQUIRE(
      cudaSuccess
      == cub::DeviceSelect::If(
        in,
        thrust::raw_pointer_cast(output.data()),
        n,
        size,
        has_remainder{0},
        cuda::execution::tune(typename tile_t::template selector<cub::SelectPolicy>{})));
    REQUIRE(count[0] == num_first);
    output.resize(num_first);
    REQUIRE(first == output);
  }

  SECTION("DeviceSelect::Unique")
  {
    c2h::device_vector<item_t> output(size);
    REQUIRE(cudaSuccess
            == cub::DeviceSelect::Unique(
              in,
              thrust::raw_pointer_cast(output.data()),
              n,
              size,
              cuda::execution::tune(typename tile_t::template selector<cub::SelectPolicy>{})));
    REQUIRE(count[0] == static_cast<int>(heads.size()));
    output.resize(heads.size());
    REQUIRE(heads == output);
  }

  SECTION("DevicePartition::If")
  {
    c2h::device_vector<item_t> output(size);
    REQUIRE(
      cudaSuccess
      == cub::DevicePartition::If(
        in,
        thrust::raw_pointer_cast(output.data()),
        n,
        size,
        has_remainder{0},
        cuda::execution::tune(typename tile_t::template selector<cub::PartitionPolicy>{})));
    REQUIRE(count[0] == num_first);
    // The rejected items follow the selected ones in reverse order
    c2h::host_vector<item_t> expected = first;
    expected.insert(expected.end(), rejected.rbegin(), rejected.rend());
    REQUIRE(expected == output);
  }

  SECTION("Three-way DevicePartition::If")
  {
    c2h::device_vector<item_t> output(size);
    auto* out = thrust::raw_pointer_cast(output.data());
    REQUIRE(
      cudaSuccess
      == cub::DevicePartition::If(
        in,
        out,
        out + num_first,
        out + num_first + num_second,
        n,
        size,
        has_remainder{0},
        has_remainder{1},
        cuda::execution::tune(typename tile_t::template selector<cub::ThreeWayPartitionPolicy>{})));
    REQUIRE(count[0] == num_first);
    REQUIRE(count[1] == num_second);
    c2h::host_vector<item_t> expected = first;
    expected.insert(expected.end(), second.begin(), second.end());
    expected.insert(expected.end(), rest.begin(), rest.end());
    REQUIRE(expected == output);
  }
}
#endif // _CUB_HAS_SELECT_LOOKAHEAD()
