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
#include <cuda/hierarchy>
#include <cuda/std/cassert>
#include <cuda/std/cstddef>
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

// Bounds are tags: a count without partial_tile could also be a fill value
template <class Bounds, class = void>
inline constexpr bool is_loadable_with = false;

template <class Bounds>
inline constexpr bool is_loadable_with<
  Bounds,
  cuda::std::void_t<decltype(coop::load(
    cuda::std::declval<const coop::__tile_mapping<unsigned, items_per_thread, items_per_thread>&>(),
    cuda::std::declval<const int*>(),
    cuda::std::declval<int (&)[items_per_thread]>(),
    cuda::std::declval<Bounds>()))>> = true;

static_assert(is_loadable_with<coop::full_tile_t>);
static_assert(is_loadable_with<coop::partial_tile_t<unsigned>>);
static_assert(!is_loadable_with<int>);

// The items of the source are read through its subscript and assigned to the items of the thread
template <class InputIt, class = void>
inline constexpr bool is_loadable_from = false;

template <class InputIt>
inline constexpr bool
  is_loadable_from<InputIt,
                   cuda::std::void_t<decltype(coop::load(
                     cuda::std::declval<const coop::__tile_mapping<unsigned, items_per_thread, items_per_thread>&>(),
                     cuda::std::declval<InputIt>(),
                     cuda::std::declval<int (&)[items_per_thread]>()))>> = true;

static_assert(is_loadable_from<const int*>);
static_assert(is_loadable_from<const short*>);
static_assert(!is_loadable_from<int>);
static_assert(!is_loadable_from<forward_iterator<int*>>);
static_assert(!is_loadable_from<const void*>);
static_assert(!is_loadable_from<const cuda::std::pair<int, int>*>);

// A fill value is assignable to the items: a tag in its place is rejected
template <class Fill, class = void>
inline constexpr bool is_loadable_with_fill = false;

template <class Fill>
inline constexpr bool is_loadable_with_fill<
  Fill,
  cuda::std::void_t<decltype(coop::load(
    cuda::std::declval<const coop::__tile_mapping<unsigned, items_per_thread, items_per_thread>&>(),
    cuda::std::declval<const int*>(),
    cuda::std::declval<int (&)[items_per_thread]>(),
    coop::full_tile,
    cuda::std::declval<Fill>()))>> = true;

static_assert(is_loadable_with_fill<int>);
static_assert(is_loadable_with_fill<short>);
static_assert(!is_loadable_with_fill<coop::striped_t<1>>);
static_assert(!is_loadable_with_fill<coop::partial_tile_t<unsigned>>);

// Loads the tile at input, whose item at position pos has the value first + pos, and expects the fill value in the
// items of the calling thread that lie behind the bounds
template <class Mapping, class Bounds>
TEST_DEVICE_FUNC void check_bounds(const Mapping& mapping, const int* input, int first, int valid_items, Bounds bounds)
{
  int items[items_per_thread];
  coop::load(mapping, input, items, bounds, -1);
  cuda::std::size_t valid = 0;
  for (int i = 0; i < items_per_thread; ++i)
  {
    const int pos = static_cast<int>(mapping.index(i));
    assert(items[i] == (pos < valid_items ? first + pos : -1));
    valid += pos < valid_items;
  }
  assert(mapping.valid_count(bounds) == valid);
}

// Loads the full tile at input with the alignment flag that is_vector_aligned selects
template <class Mapping>
TEST_DEVICE_FUNC void check_alignment(const Mapping& mapping, const int* input, int first)
{
  int items[items_per_thread];
  if (coop::is_vector_aligned(mapping, input))
  {
    coop::load(mapping, input, items, coop::vector_aligned);
  }
  else
  {
    coop::load(mapping, input, items, coop::element_aligned);
  }
  for (int i = 0; i < items_per_thread; ++i)
  {
    assert(items[i] == first + static_cast<int>(mapping.index(i)));
  }
}

template <class Group, class Arrangement>
TEST_DEVICE_FUNC void test_arrangement(const Group& group, Arrangement arrangement, const int* input)
{
  int items[items_per_thread];
  auto mapping = coop::make_tile_mapping<items_per_thread>(group, arrangement);
  assert(static_cast<int>(mapping.size()) == tile_size);

  coop::load(group, input, items, arrangement);
  for (int i = 0; i < items_per_thread; ++i)
  {
    assert(items[i] == static_cast<int>(mapping.index(i)));
  }

  constexpr int counts[] = {-1, 0, tile_size - 5, tile_size, tile_size + 1};
  for (int count : counts)
  {
    for (int& item : items)
    {
      item = -2;
    }
    coop::load(group, input, items, arrangement, coop::partial_tile(count));
    for (int i = 0; i < items_per_thread; ++i)
    {
      const auto pos = static_cast<int>(mapping.index(i));
      assert(items[i] == (pos < count ? pos : -2));
    }
    coop::load(group, input, items, arrangement, coop::partial_tile(count), -1, coop::element_aligned);
    for (int i = 0; i < items_per_thread; ++i)
    {
      const auto pos = static_cast<int>(mapping.index(i));
      assert(items[i] == (pos < count ? pos : -1));
    }
    check_bounds(mapping, input, 0, count, coop::partial_tile(count));
  }
  coop::load(group, input, items, arrangement, coop::vector_aligned);

  // A full tile, and tiles that are only aligned to their items
  check_bounds(mapping, input, 0, tile_size, coop::full_tile);
  check_bounds(mapping, input + 1, 1, tile_size - 5, coop::partial_tile(tile_size - 5));
  check_alignment(mapping, input, 0);
  check_alignment(mapping, input + 1, 1);

  // A contiguous iterator is accessed like the pointer that it wraps
  contiguous_iterator<const int*> it{input};
  assert(coop::is_vector_aligned(mapping, it) == coop::is_vector_aligned(mapping, input));
  coop::load(mapping, it, items);
  for (int i = 0; i < items_per_thread; ++i)
  {
    assert(items[i] == static_cast<int>(mapping.index(i)));
  }
}

template <class Group>
TEST_DEVICE_FUNC void test_default_arrangement(const Group& group, const int* input)
{
  int items[items_per_thread];
  auto mapping = coop::make_tile_mapping<items_per_thread>(group);
  static_assert(
    cuda::std::is_same_v<decltype(mapping), decltype(coop::make_tile_mapping<items_per_thread>(group, coop::blocked))>);

  coop::load(group, input, items);
  for (int i = 0; i < items_per_thread; ++i)
  {
    assert(items[i] == static_cast<int>(mapping.index(i)));
  }
  coop::load(group, input, items, coop::element_aligned);
  for (int i = 0; i < items_per_thread; ++i)
  {
    assert(items[i] == static_cast<int>(mapping.index(i)));
  }
  constexpr int counts[] = {-1, 0, tile_size - 5, tile_size, tile_size + 1};
  for (int count : counts)
  {
    // Omitted fill keeps the values assigned by the previous full load.
    coop::load(group, input + 1, items, coop::partial_tile(count));
    for (int i = 0; i < items_per_thread; ++i)
    {
      const auto pos = static_cast<int>(mapping.index(i));
      assert(items[i] == pos + (pos < count ? 1 : 0));
    }
    coop::load(group, input, items, coop::partial_tile(count), -1, coop::element_aligned);
    for (int i = 0; i < items_per_thread; ++i)
    {
      const auto pos = static_cast<int>(mapping.index(i));
      assert(items[i] == (pos < count ? pos : -1));
    }
    coop::load(group, input, items, coop::full_tile, coop::vector_aligned);
  }
}

struct converting_input
{
  int value;

  converting_input() = delete;
  TEST_FUNC explicit converting_input(int x)
      : value(x)
  {}
  TEST_FUNC operator int()
  {
    return ++value;
  }
};

static_assert(cuda::is_trivially_copyable_v<converting_input>);

template <class Group>
TEST_DEVICE_FUNC void test_conversion(const Group& thread)
{
  alignas(32)
    converting_input input[] = {converting_input{0}, converting_input{1}, converting_input{2}, converting_input{3}};
  int items[4];
  coop::load(thread, input, items, coop::vector_aligned);
  for (int i = 0; i < 4; ++i)
  {
    assert(items[i] == i + 1);
    assert(input[i].value == i + 1);
  }

  using pair_type = cuda::std::pair<int, int>;
  static_assert(cuda::is_trivially_copyable_v<pair_type>);
  alignas(32) pair_type source[] = {{0, 1}, {2, 3}, {4, 5}, {6, 7}};
  pair_type pairs[4];
  coop::load(thread, source, pairs, coop::vector_aligned);
  for (int i = 0; i < 4; ++i)
  {
    assert(pairs[i].first == i * 2);
    assert(pairs[i].second == i * 2 + 1);
  }
}

// The vector load of a class type reads the words of items that the same thread has stored through their members
template <class Group>
TEST_DEVICE_FUNC void test_load_after_store(const Group& thread, float first)
{
  using pair_type = cuda::std::pair<float, float>;
  static_assert(cuda::is_trivially_copyable_v<pair_type>);
  alignas(32) pair_type source[4];
  for (int i = 0; i < 4; ++i)
  {
    source[i].first  = first + static_cast<float>(i);
    source[i].second = first - static_cast<float>(i);
  }
  pair_type pairs[4];
  coop::load(thread, source, pairs, coop::vector_aligned);
  for (int i = 0; i < 4; ++i)
  {
    assert(pairs[i].first == first + static_cast<float>(i));
    assert(pairs[i].second == first - static_cast<float>(i));
  }
}

TEST_DEVICE_FUNC void test_widths()
{
  static_assert(coop::__tile_width<int*, 8, 8>() == 8);
  static_assert(coop::__tile_width<const int*, 8>() == coop::__tile_width<contiguous_iterator<int*>, 8>());
  static_assert(coop::__tile_width<int*, 8, 2>() == 0);
  static_assert(coop::__tile_width<int*, 3>() == 0);
  static_assert(coop::__tile_width<volatile int*, 8>() == 0);
  static_assert(coop::__tile_width<random_access_iterator<int*>, 8>() == 0);
  NV_IF_ELSE_TARGET(NV_PROVIDES_SM_100,
                    (static_assert(coop::__tile_width<int*, 8>() == cuda::__max_memory_access_width);),
                    (static_assert(coop::__tile_width<int*, 8>() == 16);))
}

TEST_DEVICE_FUNC void test()
{
  assert(blockDim.x == block_size);
  const cuda::hierarchy hierarchy{cuda::grid_dims(gridDim.x), cuda::block_dims<block_size>()};
  const coop::this_block block{hierarchy};

  // lit launches the test without arguments, so the tile lives in shared memory.
  alignas(32) __shared__ int input[tile_size + 1];
  const int rank = static_cast<int>(threadIdx.x);
  for (int i = 0; i < items_per_thread; ++i)
  {
    input[(rank * items_per_thread) + i] = (rank * items_per_thread) + i;
  }
  if (rank == 0)
  {
    input[tile_size] = tile_size;
  }
  __syncthreads();

  test_widths();
  test_conversion(coop::this_thread{hierarchy});
  test_load_after_store(coop::this_thread{hierarchy}, static_cast<float>(rank));
  test_default_arrangement(block, input);
  test_arrangement(block, coop::blocked, input);
  test_arrangement(block, coop::striped, input);
  test_arrangement(block, coop::striped_vectors<4>, input);
}

int main(int, char**)
{
  NV_IF_TARGET(NV_IS_HOST, (cuda_thread_count = 128;), (test();))
  return 0;
}
