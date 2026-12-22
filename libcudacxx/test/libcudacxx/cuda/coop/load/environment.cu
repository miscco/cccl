//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#define _CCCL_ENABLE_GROUPS 1

#include <cuda/__coop/store.h>
#include <cuda/execution>
#include <cuda/std/algorithm>
#include <cuda/std/cassert>
#include <cuda/std/execution>

#include "load_testing.cuh"

struct automatic_env
{
  static auto make()
  {
    return cuda::std::execution::env{};
  }
  static constexpr int alignment = 1;
};

struct wide_env
{
  static auto make()
  {
    return coop::load_cache::evict_first;
  }
  static constexpr int alignment = 1;
};

struct aligned_env
{
  static auto make()
  {
    return cuda::std::execution::env{
      cuda::execution::guarantee(coop::alignment<32>), coop::access_width<8>, coop::load_cache::evict_first};
  }
  static constexpr int alignment = 32;
};

struct scalar_env
{
  static auto make()
  {
    return cuda::std::execution::env{coop::access_width<1>, coop::load_cache::evict_first};
  }
  static constexpr int alignment = 1;
};

template <class Arrangement, bool Fill, bool Mapping>
struct environment_copy
{
  template <class Config, class T, class Env>
  __device__ void operator()(Config config, const T* src, T* observed, T* dst, unsigned valid, Env env) const
  {
    const coop::this_block block{config};
    const auto mapping = coop::make_tile_mapping<8>(block, Arrangement{});
    T items[8];
    for (auto& item : items)
    {
      item = T{-1};
    }
    if constexpr (Mapping)
    {
      if constexpr (Fill)
      {
        coop::load(mapping, src, items, coop::partial_tile(valid), T{-2}, env);
      }
      else
      {
        coop::load(mapping, src, items, coop::partial_tile(valid), env);
      }
      coop::store(mapping, dst, items, coop::partial_tile(valid), env);
    }
    else
    {
      if constexpr (Fill)
      {
        coop::load(block, src, items, Arrangement{}, coop::partial_tile(valid), T{-2}, env);
      }
      else
      {
        coop::load(block, src, items, Arrangement{}, coop::partial_tile(valid), env);
      }
      coop::store(block, dst, items, Arrangement{}, coop::partial_tile(valid), env);
    }
    coop::store(block, observed, items, env);
  }
};

using environment_list = c2h::type_list<automatic_env, wide_env, aligned_env, scalar_env>;
using arrangement_list = c2h::type_list<coop::blocked_t, coop::striped_t<1>, coop::striped_t<2>>;
using value_list       = c2h::type_list<cuda::std::int8_t, int, double>;

C2H_TEST("load and store compose transfer environments",
         "[load][store][environment]",
         environment_list,
         arrangement_list,
         value_list)
{
  using env_t         = c2h::get<0, TestType>;
  using arrangement_t = c2h::get<1, TestType>;
  using T             = c2h::get<2, TestType>;
  constexpr int size  = block_threads * 8;
  const cuda::stream stream{cuda::devices[0]};
  for (int offset = 0; offset <= 32; offset += static_cast<int>(alignof(T)))
  {
    const offset_input<T> input(size, offset);
    if (reinterpret_cast<cuda::std::uintptr_t>(input.ptr) % env_t::alignment != 0)
    {
      continue;
    }
    for (const int valid : {0, 1, 7, size - 1, size, size + 3})
    {
      CAPTURE(offset, valid);
      c2h::device_vector<T> observed(size, T{-3});
      c2h::device_vector<T> output(size + 1, T{-3});
      auto* out    = thrust::raw_pointer_cast(output.data());
      auto* values = thrust::raw_pointer_cast(observed.data());
      cuda::launch(
        stream,
        make_load_config(),
        environment_copy<arrangement_t, true, true>{},
        input.ptr,
        values,
        out,
        static_cast<unsigned>(valid),
        env_t::make());
      stream.sync();
      verify_load<this_block_group, arrangement_t, 8>(input.items, observed, valid, T{-2});
      c2h::host_vector<T> expected(size + 1, T{-3});
      for (int i = 0; i < (cuda::std::min) (valid, size); ++i)
      {
        expected[i] = input.items[i];
      }
      CHECK(output == expected);
      cuda::launch(
        stream,
        make_load_config(),
        environment_copy<arrangement_t, false, false>{},
        input.ptr,
        values,
        out,
        static_cast<unsigned>(valid),
        env_t::make());
      stream.sync();
      verify_load<this_block_group, arrangement_t, 8>(input.items, observed, valid, T{-1});
      CHECK(output == expected);
    }
  }
}

// Providers without advertised metadata answer the queries with the property types.
struct custom_width
{
  __device__ coop::access_width_t<8> query(coop::get_access_width_t) const noexcept
  {
    return {};
  }
};

struct custom_cache
{
  __device__ coop::load_cache::evict_first_t query(coop::get_load_cache_t) const noexcept
  {
    return {};
  }
};

struct special_environment_copy
{
  template <class Config>
  __device__ void operator()(Config config, const int* input, int* output) const
  {
    const coop::this_block block{config};
    const auto rank = cuda::gpu_thread.rank_as<unsigned>(block);
    auto env        = cuda::std::execution::env{custom_width{}, custom_cache{}};
    int items[4];
    coop::load(block, input, items, env);
    coop::store(block, output, items, env);

    alignas(32) __shared__ int stage[block_threads * 4];
    coop::store(block, stage, items, coop::vector_aligned);
    block.sync();
    coop::load(block, stage, items, env);
    for (int i = 0; i < 4; ++i)
    {
      assert(items[i] == input[rank * 4 + i]);
    }
    // Empty operations must neither form offsets from null nor change preserved items.
    coop::load(block, static_cast<const int*>(nullptr), items, coop::partial_tile(0), env);
    coop::store(block, static_cast<int*>(nullptr), items, coop::partial_tile(0), env);
    for (int i = 0; i < 4; ++i)
    {
      assert(items[i] == input[rank * 4 + i]);
    }
    // Volatile and noncontiguous iterators keep their ordinary access semantics.
    coop::load(block, static_cast<const volatile int*>(input), items, env);
    coop::load(block, random_access_iterator<const int*>{input}, items, env);
    coop::store(block, output, items, env);
  }
};

C2H_TEST("transfer environments keep the access semantics of address spaces and iterators",
         "[load][store][environment]")
{
  const offset_input<int> input(block_threads * 4, 0);
  c2h::device_vector<int> output(block_threads * 4, -1);
  const cuda::stream stream{cuda::devices[0]};
  cuda::launch(
    stream, make_load_config(), special_environment_copy{}, input.ptr, thrust::raw_pointer_cast(output.data()));
  stream.sync();
  const c2h::host_vector<int> expected(input.items.begin(), input.items.end());
  CHECK(output == expected);
}
