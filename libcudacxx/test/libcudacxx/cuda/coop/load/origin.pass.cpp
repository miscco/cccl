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
#include <cuda/execution>
#include <cuda/hierarchy>
#include <cuda/std/cassert>
#include <cuda/std/cstddef>
#include <cuda/std/execution>
#include <cuda/std/limits>

#include <nv/target>

#include "test_iterators.h"
#include "test_macros.h"

namespace coop                      = cuda::__coop;
inline constexpr unsigned tile_size = 128 * 8;

template <class T>
alignas(32) TEST_GLOBAL_VARIABLE T inputs[tile_size + 4];
template <class T>
alignas(32) TEST_GLOBAL_VARIABLE T outputs[tile_size + 2];

// A move-only iterator with just the subscript required by the transfer constraints.
struct subscript_iterator
{
  using difference_type = int;
  int* data;

  TEST_DEVICE_FUNC explicit subscript_iterator(int* ptr)
      : data(ptr)
  {}

  subscript_iterator(subscript_iterator&&) = default;

  TEST_DEVICE_FUNC int& operator*() const
  {
    return *data;
  }

  TEST_DEVICE_FUNC int& operator[](difference_type i) const
  {
    return data[i];
  }

  int& operator[](difference_type)         = delete;
  int& operator[](cuda::std::size_t) const = delete;
};

template <class Group>
TEST_DEVICE_FUNC void test_subscript(const Group& thread)
{
  int input[]  = {1, 2, 3};
  int output[] = {-1, -1, -1};
  int items[4] = {-1, -1, -1, -1};
  coop::load(thread, coop::tile_origin(subscript_iterator{input}, 1), items);
  assert(items[0] == -1 && items[1] == input[0]);
  coop::load(thread, coop::tile_origin(subscript_iterator{input}, 1), items, coop::blocked, coop::full_tile, 0);
  coop::store(thread, coop::tile_origin(subscript_iterator{output}, 1), items);
  assert(items[0] == 0);
  for (int i = 0; i < 3; ++i)
  {
    assert(items[i + 1] == input[i]);
    assert(output[i] == input[i]);
  }
}

template <class T, class Group, class Arrangement, class Env>
TEST_DEVICE_FUNC void test_origin(const Group& block, Arrangement arrangement, Env env)
{
  auto mapping                = coop::make_tile_mapping<8>(block, arrangement);
  cuda::std::size_t origins[] = {
    0, 1, 3, 8, tile_size - 1, tile_size, (cuda::std::numeric_limits<cuda::std::size_t>::max)()};
  unsigned lasts[]   = {0, 7, tile_size - 1, tile_size, tile_size + 1};
  unsigned offsets[] = {0, 1, 2};
  for (unsigned offset : offsets)
  {
    auto* input = inputs<T> + offset;
    for (auto origin : origins)
    {
      for (auto last : lasts)
      {
        for (unsigned i = threadIdx.x; i < tile_size + 2; i += 128)
        {
          outputs<T>[i] = T{-3};
        }
        block.sync();
        T items[8];
        for (auto& item : items)
        {
          item = T{-1};
        }
        auto bounds = coop::partial_tile(1, last);
        coop::load(mapping, coop::tile_origin(input, origin), items, bounds, T{-2}, env);
        for (unsigned i = 0; i < 8; ++i)
        {
          auto index = mapping.index(i);
          bool valid = index >= origin && index >= 1 && index < last;
          assert(items[i] == (valid ? input[index - origin] : T{-2}));
        }
        coop::store(block, coop::tile_origin(outputs<T> + 1, origin), items, arrangement, bounds, env);
        block.sync();
        for (unsigned i = threadIdx.x; i < tile_size + 2; i += 128)
        {
          bool valid = origin < tile_size && i > 0 && i <= tile_size - origin && i - 1 + origin >= 1
                    && i - 1 + origin < last;
          assert(outputs<T>[i] == (valid ? input[i - 1] : T{-3}));
        }
        block.sync();
        coop::load(mapping,
                   coop::tile_origin(random_access_iterator<const T*>{input}, origin),
                   items,
                   coop::partial_tile(last),
                   env);
        coop::load(mapping,
                   coop::tile_origin(static_cast<const volatile T*>(input), origin),
                   items,
                   coop::partial_tile(last),
                   env);
        coop::load(
          mapping, coop::tile_origin(static_cast<const T*>(nullptr), origin), items, coop::partial_tile(0), env);
        coop::store(mapping, coop::tile_origin(static_cast<T*>(nullptr), origin), items, coop::partial_tile(0), env);
        for (unsigned i = 0; i < 8; ++i)
        {
          auto index = mapping.index(i);
          assert(items[i] == (index >= origin && index < last ? input[index - origin] : T{-2}));
        }
      }
    }
  }
}

template <class T, class Group>
TEST_DEVICE_FUNC void test_type(const Group& block)
{
  for (unsigned i = threadIdx.x; i < tile_size + 4; i += 128)
  {
    inputs<T>[i] = static_cast<T>(i % 100);
  }
  block.sync();
  auto automatic = cuda::std::execution::env{coop::access_width<16>, coop::load_cache::evict_first};
  auto scalar    = cuda::std::execution::env{coop::access_width<1>, coop::load_cache::evict_first};
  test_origin<T>(block, coop::blocked, automatic);
  test_origin<T>(block, coop::striped, automatic);
  test_origin<T>(block, coop::striped_vectors<2>, automatic);
  test_origin<T>(block, coop::blocked, scalar);
  test_origin<T>(block, coop::striped, scalar);
  test_origin<T>(block, coop::striped_vectors<2>, scalar);
}

TEST_DEVICE_FUNC void test()
{
  const cuda::hierarchy hierarchy{cuda::grid_dims(gridDim.x), cuda::block_dims<128>()};
  const coop::this_block block{hierarchy};
  test_subscript(coop::this_thread{hierarchy});
  test_type<int>(block);
  test_type<double>(block);

  auto mapping = coop::make_tile_mapping<8>(block);
  // Shifting both the iterator and its logical position preserves vector alignment.
  assert(coop::is_vector_aligned(mapping, coop::tile_origin(inputs<int> + 1, 1)));
  assert(!coop::is_vector_aligned(mapping, coop::tile_origin(inputs<int>, 1)));
  auto env = cuda::std::execution::env{cuda::execution::guarantee(coop::alignment<16>)};
  int items[8];
  coop::load(mapping, coop::tile_origin(inputs<int>, 1), items, coop::full_tile, -1, env);
  coop::store(mapping, coop::tile_origin(outputs<int>, 1), items, env);
  block.sync();
  for (unsigned i = threadIdx.x; i < tile_size - 1; i += 128)
  {
    assert(outputs<int>[i] == inputs<int>[i]);
  }

  alignas(32) __shared__ int stage[tile_size];
  for (unsigned i = threadIdx.x; i < tile_size; i += 128)
  {
    stage[i] = static_cast<int>(i);
  }
  block.sync();
  coop::load(mapping,
             coop::tile_origin(stage, 3),
             items,
             coop::full_tile,
             -1,
             cuda::std::execution::env{coop::load_cache::evict_first});
  for (unsigned i = 0; i < 8; ++i)
  {
    auto index = mapping.index(i);
    assert(items[i] == (index >= 3 ? static_cast<int>(index - 3) : -1));
  }
}

int main(int, char**)
{
  NV_IF_ELSE_TARGET(NV_IS_HOST, (cuda_thread_count = 128;), (test();))
  return 0;
}
