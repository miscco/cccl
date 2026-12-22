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
#include <cuda/__coop/load.h>
#include <cuda/__coop/store.h>
#include <cuda/execution>
#include <cuda/std/execution>
#include <cuda/std/type_traits>

#include "test_macros.h"

namespace coop = cuda::__coop;
namespace ex   = cuda::std::execution;

template <class Env>
TEST_HOST_DEVICE_FUNC constexpr coop::__transfer_options<Env> options_of(const Env&) noexcept
{
  return {};
}

// The defaults guarantee no alignment, allow the widest access and use ordinary loads.
constexpr auto defaults = options_of(ex::env{});
static_assert(decltype(defaults)::__alignment == 1);
static_assert(decltype(defaults)::__max_width == cuda::__max_memory_access_width);
static_assert(!decltype(defaults)::__evict_first);

// A provider without advertised metadata answers a query with the property type.
struct custom_width
{
  TEST_HOST_DEVICE_FUNC constexpr coop::access_width_t<8> query(coop::get_access_width_t) const noexcept
  {
    return {};
  }
};

// The first provider of a composition answers a query.
constexpr auto properties = ex::env{
  custom_width{},
  coop::access_width<16>,
  coop::load_cache::evict_first,
  cuda::execution::guarantee(coop::alignment<32>)};
constexpr auto composed = options_of(properties);
static_assert(decltype(composed)::__alignment == 32);
static_assert(decltype(composed)::__max_width == 8);
static_assert(decltype(composed)::__evict_first);
static_assert(ex::forwarding_query(coop::get_alignment));
static_assert(ex::forwarding_query(coop::get_access_width));
static_assert(ex::forwarding_query(coop::get_load_cache));

// Independent guarantee bundles use the same first-provider rule as other CUB environments.
constexpr auto guarantees =
  options_of(ex::env{cuda::execution::guarantee(coop::alignment<8>), cuda::execution::guarantee(coop::alignment<32>)});
static_assert(decltype(guarantees)::__alignment == 8);

// The alignment flags are environments and compose with other properties.
constexpr auto element = options_of(coop::element_aligned);
static_assert(decltype(element)::__alignment == 1);
static_assert(decltype(element)::__max_width == 1);
constexpr auto vector = options_of(coop::vector_aligned);
static_assert(decltype(vector)::__alignment == cuda::__max_memory_access_width);
static_assert(decltype(vector)::__max_width == cuda::__max_memory_access_width);
constexpr auto overaligned =
  options_of(ex::env{coop::access_width<4>, coop::overaligned<8>, coop::load_cache::evict_first});
static_assert(decltype(overaligned)::__alignment == 8);
static_assert(decltype(overaligned)::__max_width == 4);
static_assert(decltype(overaligned)::__evict_first);

// An environment that holds only unrelated properties, as a CUB algorithm may pass on, selects the defaults.
struct unrelated_query : ex::__basic_query<unrelated_query>
{};
constexpr auto unrelated = ex::env{ex::prop{unrelated_query{}, 42}};
static_assert(decltype(options_of(unrelated))::__alignment == 1);
static_assert(decltype(options_of(unrelated))::__max_width == cuda::__max_memory_access_width);

// A byte offset reduces the guaranteed alignment and keeps the other settings.
constexpr auto offset_zero  = options_of(coop::offset_alignment<0>(properties));
constexpr auto offset_four  = options_of(coop::offset_alignment<4>(properties));
constexpr auto offset_large = options_of(coop::offset_alignment<64>(properties));
constexpr auto offset_again = options_of(coop::offset_alignment<8>(coop::offset_alignment<12>(properties)));
constexpr auto offset_empty = options_of(coop::offset_alignment<16>(ex::env{}));
constexpr auto offset_flag  = options_of(coop::offset_alignment<4>(coop::overaligned<16>));
static_assert(decltype(offset_zero)::__alignment == 32);
static_assert(decltype(offset_four)::__alignment == 4);
static_assert(decltype(offset_large)::__alignment == 32);
static_assert(decltype(offset_again)::__alignment == 4);
static_assert(decltype(offset_empty)::__alignment == 1);
static_assert(decltype(offset_flag)::__alignment == 4);
static_assert(decltype(offset_flag)::__max_width == 16);
static_assert(decltype(offset_four)::__max_width == 8);
static_assert(decltype(offset_four)::__evict_first);

TEST_DEVICE_FUNC void overloads()
{
  coop::__tile_mapping<unsigned, 4, 4> mapping{0, 1};
  alignas(32) int input[4] = {0, 1, 2, 3};
  int items[4];
  auto env = ex::env{coop::access_width<8>};
  coop::load(mapping, input, items, env);
  coop::load(mapping, input, items, coop::full_tile, env);
  coop::load(mapping, input, items, coop::partial_tile(3), 0, env);
  coop::store(mapping, input, items, env);
  coop::store(mapping, input, items, coop::partial_tile(3), env);
  coop::load(mapping, input, items, coop::overaligned<16>);
  coop::load(mapping, input, items, coop::partial_tile(3), 0, coop::overaligned<16>);
  coop::store(mapping, input, items, coop::element_aligned);
  coop::load(mapping, input, items, custom_width{});
  coop::store(mapping, input, items, custom_width{});
  auto forwarded = ex::env{ex::prop{unrelated_query{}, 42}};
  coop::load(mapping, input, items, coop::partial_tile(3), 0, forwarded);
  coop::store(mapping, input, items, forwarded);
  auto origin = coop::tile_origin(input, 1);
  coop::load(mapping, origin, items, coop::partial_tile(1, 4), -1, env);
  coop::store(mapping, origin, items, env);
  (void) coop::is_vector_aligned(mapping, origin);
  coop::load(mapping, input + 1, items, coop::partial_tile(3), coop::offset_alignment<sizeof(int)>(properties));
  coop::store(mapping, input, items, coop::offset_alignment<4>(env));
}

int main(int, char**)
{
  return 0;
}
