//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// The groups operate on individual CUDA threads.
// UNSUPPORTED: force-tile

#define _CCCL_ENABLE_GROUPS 1

#include <cuda/__coop/group>
#include <cuda/__coop/store.h>
#include <cuda/hierarchy>
#include <cuda/std/cassert>
#include <cuda/std/type_traits>
#include <cuda/std/utility>
#include <cuda/type_traits>

#include <nv/target>

#include "test_iterators.h"
#include "test_macros.h"

namespace coop = cuda::__coop;

inline constexpr int block_size       = 128;
inline constexpr int items_per_thread = 8;
inline constexpr int tile_size        = block_size * items_per_thread;

// Bounds are tags, as for load
template <class Bounds, class = void>
inline constexpr bool is_storable_with = false;

template <class Bounds>
inline constexpr bool is_storable_with<
  Bounds,
  cuda::std::void_t<decltype(coop::store(
    cuda::std::declval<const coop::__tile_mapping<unsigned, items_per_thread, items_per_thread>&>(),
    cuda::std::declval<int*>(),
    cuda::std::declval<const int (&)[items_per_thread]>(),
    cuda::std::declval<Bounds>()))>> = true;

static_assert(is_storable_with<coop::full_tile_t>);
static_assert(is_storable_with<coop::partial_tile_t<unsigned>>);
static_assert(!is_storable_with<int>);

// The items of the thread are assigned to the items of the destination through its subscript
template <class OutputIt, class = void>
inline constexpr bool is_storable_to = false;

template <class OutputIt>
inline constexpr bool
  is_storable_to<OutputIt,
                 cuda::std::void_t<decltype(coop::store(
                   cuda::std::declval<const coop::__tile_mapping<unsigned, items_per_thread, items_per_thread>&>(),
                   cuda::std::declval<OutputIt>(),
                   cuda::std::declval<const int (&)[items_per_thread]>()))>> = true;

static_assert(is_storable_to<int*>);
static_assert(is_storable_to<short*>);
static_assert(!is_storable_to<const int*>);
static_assert(!is_storable_to<int>);
static_assert(!is_storable_to<forward_iterator<int*>>);
static_assert(!is_storable_to<cuda::std::pair<int, int>*>);

// Stores the position of each item of the calling thread within the bounds
template <class Mapping, class Bounds>
TEST_DEVICE_FUNC void store_positions(const Mapping& mapping, int* output, Bounds bounds)
{
  int items[items_per_thread];
  for (int i = 0; i < items_per_thread; ++i)
  {
    items[i] = static_cast<int>(mapping.index(i));
  }
  coop::store(mapping, output, items, bounds);
}

// Stores the position of each item of the calling thread with the alignment flag that is_vector_aligned selects
template <class Mapping>
TEST_DEVICE_FUNC void store_aligned_positions(const Mapping& mapping, int* output)
{
  int items[items_per_thread];
  for (int i = 0; i < items_per_thread; ++i)
  {
    items[i] = static_cast<int>(mapping.index(i));
  }
  if (coop::is_vector_aligned(mapping, output))
  {
    coop::store(mapping, output, items, coop::vector_aligned);
  }
  else
  {
    coop::store(mapping, output, items, coop::element_aligned);
  }
}

// Expects the first valid_items items of the tile to hold their position and the others -1, then resets the tile
TEST_DEVICE_FUNC void check_and_reset(int* output, int valid_items)
{
  __syncthreads();
  const int rank = static_cast<int>(threadIdx.x);
  for (int i = 0; i < items_per_thread; ++i)
  {
    const int pos = (rank * items_per_thread) + i;
    assert(output[pos] == (pos < valid_items ? pos : -1));
    output[pos] = -1;
  }
  __syncthreads();
}

template <class Group, class Arrangement>
TEST_DEVICE_FUNC void test_arrangement(const Group& group, Arrangement arrangement, int* output)
{
  int items[items_per_thread];
  auto mapping = coop::make_tile_mapping<items_per_thread>(group, arrangement);
  for (int i = 0; i < items_per_thread; ++i)
  {
    items[i] = static_cast<int>(mapping.index(i));
  }
  coop::store(group, output, items, arrangement);
  check_and_reset(output, tile_size);

  constexpr int counts[] = {-1, 0, tile_size - 5, tile_size, tile_size + 1};
  for (int count : counts)
  {
    coop::store(group, output, items, arrangement, coop::partial_tile(count));
    check_and_reset(output, count);
    coop::store(group, output, items, arrangement, coop::partial_tile(count), coop::element_aligned);
    check_and_reset(output, count);
  }
  coop::store(group, output, items, arrangement, coop::element_aligned);
  check_and_reset(output, tile_size);

  // A full tile, a partial tile, and a tile that is only aligned to its items
  store_positions(mapping, output, coop::full_tile);
  check_and_reset(output, tile_size);
  store_positions(mapping, output, coop::partial_tile(tile_size - 5));
  check_and_reset(output, tile_size - 5);
  store_aligned_positions(mapping, output);
  check_and_reset(output, tile_size);
  store_aligned_positions(mapping, output + 1);
  check_and_reset(output + 1, tile_size);

  // A contiguous iterator is accessed like the pointer that it wraps
  contiguous_iterator<int*> it{output};
  assert(coop::is_vector_aligned(mapping, it) == coop::is_vector_aligned(mapping, output));
  coop::store(mapping, it, items);
  check_and_reset(output, tile_size);
}

template <class Group>
TEST_DEVICE_FUNC void test_default_arrangement(const Group& group, int* output)
{
  int items[items_per_thread];
  auto mapping = coop::make_tile_mapping<items_per_thread>(group);
  for (int i = 0; i < items_per_thread; ++i)
  {
    items[i] = static_cast<int>(mapping.index(i));
  }
  const int (&source)[items_per_thread] = items;
  coop::store(group, output, source);
  check_and_reset(output, tile_size);
  coop::store(group, output, source, coop::element_aligned);
  check_and_reset(output, tile_size);
  constexpr int counts[] = {-1, 0, tile_size - 5, tile_size, tile_size + 1};
  for (int count : counts)
  {
    coop::store(group, output, source, coop::partial_tile(count));
    check_and_reset(output, count);
    coop::store(group, output, source, coop::partial_tile(count), coop::element_aligned);
    check_and_reset(output, count);
  }
}

struct converting_output
{
  int value;
  converting_output* assigned_to;

  converting_output() = delete;
  TEST_FUNC explicit converting_output(int x)
      : value(x)
      , assigned_to(nullptr)
  {}
  TEST_FUNC converting_output& operator=(int x)
  {
    value       = x + 2;
    assigned_to = this;
    return *this;
  }
};

static_assert(cuda::is_trivially_copyable_v<converting_output>);

template <class Group>
TEST_DEVICE_FUNC void test_conversion(const Group& thread)
{
  alignas(32) converting_output output[] = {
    converting_output{-1}, converting_output{-1}, converting_output{-1}, converting_output{-1}};
  const int items[] = {0, 1, 2, 3};
  coop::store(thread, output, items, coop::vector_aligned);
  for (int i = 0; i < 4; ++i)
  {
    assert(output[i].value == i + 2);
    assert(output[i].assigned_to == &output[i]);
  }

  using pair_type = cuda::std::pair<int, int>;
  static_assert(cuda::is_trivially_copyable_v<pair_type>);
  const pair_type pairs[] = {{0, 1}, {2, 3}, {4, 5}, {6, 7}};
  alignas(32) pair_type destination[4];
  coop::store(thread, destination, pairs, coop::vector_aligned);
  for (int i = 0; i < 4; ++i)
  {
    assert(destination[i].first == i * 2);
    assert(destination[i].second == i * 2 + 1);
  }
}

TEST_DEVICE_FUNC void test()
{
  assert(blockDim.x == block_size);
  const cuda::hierarchy hierarchy{cuda::grid_dims(gridDim.x), cuda::block_dims<block_size>()};
  const coop::this_block block{hierarchy};

  // lit launches the test without arguments, so the tile lives in shared memory.
  __shared__ int output[tile_size + 1];
  const int rank = static_cast<int>(threadIdx.x);
  for (int i = 0; i < items_per_thread; ++i)
  {
    output[(rank * items_per_thread) + i] = -1;
  }
  if (rank == 0)
  {
    output[tile_size] = -1;
  }
  __syncthreads();

  test_conversion(coop::this_thread{hierarchy});
  test_default_arrangement(block, output);
  test_arrangement(block, coop::blocked, output);
  test_arrangement(block, coop::striped, output);
  test_arrangement(block, coop::striped_vectors<4>, output);
}

int main(int, char**)
{
  NV_IF_TARGET(NV_IS_HOST, (cuda_thread_count = 128;), (test();))
  return 0;
}
