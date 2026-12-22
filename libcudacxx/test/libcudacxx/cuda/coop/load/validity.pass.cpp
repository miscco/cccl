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
#include <cuda/__coop/load.h>
#include <cuda/__coop/store.h>
#include <cuda/hierarchy>
#include <cuda/std/cassert>
#include <cuda/std/cstdint>

#include <nv/target>

#include "test_macros.h"

namespace coop = cuda::__coop;

// The slices of the items of a thread map them to the positions of the mapping.
template <unsigned K, class Mapping, class Bounds>
TEST_FUNC constexpr bool check_slices(const Mapping& mapping, Bounds bounds)
{
  for (unsigned first = 0; first < Mapping::items_per_thread; first += K)
  {
    const auto slice = mapping.template slice<K>(first);
    if (slice.size() != mapping.size())
    {
      return false;
    }
    for (unsigned i = 0; i < K; ++i)
    {
      if (slice.index(i) != mapping.index(first + i)
          || slice.is_valid(i, bounds) != mapping.is_valid(first + i, bounds))
      {
        return false;
      }
    }
  }
  return true;
}

template <unsigned N, unsigned V, class Bounds>
TEST_FUNC constexpr bool check_validity(unsigned rank, Bounds bounds, unsigned first, unsigned last)
{
  coop::__tile_mapping<unsigned, N, V> mapping{rank, 3};
  unsigned count           = 0;
  unsigned begin           = N;
  cuda::std::uint64_t mask = 0;
  for (unsigned i = 0; i < N; ++i)
  {
    auto index = mapping.index(i);
    bool valid = first <= index && index < last;
    if (mapping.is_valid(i, bounds) != valid)
    {
      return false;
    }
    if (valid)
    {
      if (begin == N)
      {
        begin = i;
      }
      ++count;
      mask |= cuda::std::uint64_t{1} << i;
    }
  }
  if constexpr (N <= 32)
  {
    if (mapping.valid_mask(bounds) != mask)
    {
      return false;
    }
  }
  if (!check_slices<1>(mapping, bounds) || !check_slices<V>(mapping, bounds))
  {
    return false;
  }
  if constexpr (V % 2 == 0)
  {
    if (!check_slices<2>(mapping, bounds))
    {
      return false;
    }
  }
  return mapping.first_valid(bounds) == begin && mapping.valid_count(bounds) == count;
}

static_assert(check_validity<8, 8>(0, coop::full_tile, 0, 24));
static_assert(check_validity<8, 2>(1, coop::partial_tile(9), 0, 9));
static_assert(check_validity<8, 8>(0, coop::partial_tile(3, 7), 3, 7));
static_assert(check_validity<8, 8>(0, coop::partial_tile(cuda::std::int8_t{-1}, cuda::std::uint16_t{7}), 0, 7));
static_assert(check_validity<8, 2>(1, coop::partial_tile(cuda::std::uint16_t{3}, cuda::std::uint8_t{9}), 3, 9));
static_assert(check_validity<40, 40>(1, coop::partial_tile(41, 79), 41, 79));
static_assert(check_validity<40, 2>(2, coop::partial_tile(-1, 200), 0, 200));
static_assert(check_validity<8, 1>(0, coop::partial_tile(8, 3), 8, 3));
static_assert(check_validity<8, 8>(1, coop::partial_tile(cuda::std::uint64_t{1} << 40, 24), 24, 24));

// A prefix holds the first item of a thread or none of its items. Thread 1 of 3 owns the positions 8 to 15 of a
// blocked tile, the positions 1, 4, 7, ... of a striped tile and the positions 2, 3, 8, 9, ... of a tile striped in
// vectors of two items.
constexpr coop::__tile_mapping<unsigned, 8, 8> blocked_tile{1, 3};
static_assert(blocked_tile.first_valid(coop::partial_tile(-1)) == 8);
static_assert(blocked_tile.first_valid(coop::partial_tile(0)) == 8);
static_assert(blocked_tile.first_valid(coop::partial_tile(8)) == 8);
static_assert(blocked_tile.first_valid(coop::partial_tile(9)) == 0);
static_assert(blocked_tile.first_valid(coop::partial_tile(24)) == 0);
static_assert(blocked_tile.first_valid(coop::partial_tile(25)) == 0);
static_assert(blocked_tile.first_valid(coop::partial_tile(cuda::std::uint64_t{1} << 32)) == 0);

constexpr coop::__tile_mapping<unsigned, 8, 1> striped_tile{1, 3};
static_assert(striped_tile.first_valid(coop::partial_tile(1)) == 8);
static_assert(striped_tile.first_valid(coop::partial_tile(2)) == 0);

constexpr coop::__tile_mapping<unsigned, 8, 2> striped_vector_tile{1, 3};
static_assert(striped_vector_tile.first_valid(coop::partial_tile(2)) == 8);
static_assert(striped_vector_tile.first_valid(coop::partial_tile(3)) == 0);

template <unsigned N, unsigned V>
TEST_HOST_DEVICE_FUNC void test_validity()
{
  for (unsigned rank = 0; rank < 3; ++rank)
  {
    for (unsigned first = 0; first <= 3 * N + 1; ++first)
    {
      for (unsigned last = 0; last <= 3 * N + 1; ++last)
      {
        assert((check_validity<N, V>(rank, coop::partial_tile(first, last), first, last)));
      }
    }
  }
}

template <unsigned N, unsigned V>
TEST_HOST_DEVICE_FUNC void test_prefix_validity()
{
  for (unsigned rank = 0; rank < 3; ++rank)
  {
    for (unsigned count = 0; count <= 3 * N + 1; ++count)
    {
      assert((check_validity<N, V>(rank, coop::partial_tile(count), 0, count)));
    }
  }
}

template <unsigned N, class Group, class Arrangement>
TEST_DEVICE_FUNC void test_interval_copy(const Group& block, Arrangement arrangement, int* input, int* output)
{
  auto mapping = coop::make_tile_mapping<N>(block, arrangement);
  int size     = static_cast<int>(mapping.size());
  int rank     = static_cast<int>(threadIdx.x);
  int firsts[] = {-1, 1, 7, 9, size - 1, size, size + 1};
  int lasts[]  = {0, 1, 7, size - 1, size, size + 1};
  for (int first : firsts)
  {
    for (int last : lasts)
    {
      for (int i = rank; i < size + 2; i += 128)
      {
        output[i] = -3;
      }
      block.sync();
      int items[N];
      auto bounds = coop::partial_tile(first, last);
      coop::load(mapping, input, items, bounds, -2);
      for (unsigned i = 0; i < N; ++i)
      {
        int index = static_cast<int>(mapping.index(i));
        assert(items[i] == (first <= index && index < last ? index : -2));
      }
      // the slices of the mapping transfer the same items
      constexpr unsigned V = decltype(mapping)::vector_size;
      for (unsigned start = 0; start < N; start += V)
      {
        int vector[V];
        coop::load(mapping.template slice<V>(start), input, vector, bounds, -2);
        for (unsigned i = 0; i < V; ++i)
        {
          assert(vector[i] == items[start + i]);
        }
      }
      coop::store(mapping, output + 1, items, bounds);
      block.sync();
      for (int i = rank; i < size + 2; i += 128)
      {
        int index  = i - 1;
        bool valid = 0 <= index && index < size && first <= index && index < last;
        assert(output[i] == (valid ? index : -3));
      }
      block.sync();
    }
  }
}

TEST_DEVICE_FUNC void test()
{
  const cuda::hierarchy hierarchy{cuda::grid_dims(gridDim.x), cuda::block_dims<128>()};
  const coop::this_block block{hierarchy};
  __shared__ int input[128 * 40];
  __shared__ int output[128 * 40 + 2];
  for (unsigned i = threadIdx.x; i < 128 * 40; i += 128)
  {
    input[i] = static_cast<int>(i);
  }
  block.sync();
  test_interval_copy<8>(block, coop::blocked, input, output);
  test_interval_copy<8>(block, coop::striped, input, output);
  test_interval_copy<8>(block, coop::striped_vectors<2>, input, output);
  test_interval_copy<40>(block, coop::blocked, input, output);
}

int main(int, char**)
{
  NV_IF_ELSE_TARGET(
    NV_IS_HOST,
    (cuda_thread_count = 128; test_validity<8, 8>(); test_validity<8, 1>(); test_validity<8, 2>();
     test_validity<40, 40>();
     test_validity<40, 2>();),
    (test();))
  test_prefix_validity<8, 8>();
  test_prefix_validity<8, 1>();
  test_prefix_validity<8, 2>();
  test_prefix_validity<40, 40>();
  test_prefix_validity<40, 2>();
  return 0;
}
