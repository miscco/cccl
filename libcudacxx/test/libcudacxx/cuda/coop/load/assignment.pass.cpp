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

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cuda/__coop/group>
#include <cuda/__coop/load.h>
#include <cuda/__coop/store.h>
#include <cuda/hierarchy>
#include <cuda/std/cassert>
#include <cuda/std/execution>
#include <cuda/std/type_traits>
#include <cuda/type_traits>

#include <nv/target>

#include "test_macros.h"

namespace coop = cuda::__coop;

struct mutable_assignment
{
  int value;

  template <class T>
  TEST_DEVICE_FUNC mutable_assignment& operator=(T& other)
  {
    value = ++other.value;
    return *this;
  }
};

struct const_assignment
{
  int value;

  const_assignment& operator=(const_assignment&) = default;

  template <class T>
  TEST_DEVICE_FUNC const_assignment& operator=(const T& other)
  {
    value = other.value + 100;
    return *this;
  }
};

struct mutable_only_assignment
{
  int value;
  long long padding;
  mutable_only_assignment& operator=(mutable_only_assignment&) = default;
};

static_assert(cuda::is_trivially_copyable_v<mutable_assignment>);
static_assert(cuda::is_trivially_copyable_v<const_assignment>);
static_assert(cuda::is_trivially_copyable_v<mutable_only_assignment>);
static_assert(!cuda::std::is_trivially_assignable_v<mutable_assignment&, mutable_assignment&>);
static_assert(!cuda::std::is_trivially_assignable_v<const_assignment&, const const_assignment&>);
static_assert(cuda::std::is_trivially_assignable_v<mutable_only_assignment&, mutable_only_assignment&>);

static_assert(coop::__tile_can_copy_v<__half2, const __half2>);
static_assert(coop::__tile_can_copy_v<__nv_bfloat162, const __nv_bfloat162>);
static_assert(!coop::__tile_can_copy_v<mutable_assignment, mutable_assignment>);
static_assert(coop::__tile_can_copy_v<mutable_assignment, const mutable_assignment>);
static_assert(!coop::__tile_can_copy_v<const_assignment, const const_assignment>);
static_assert(coop::__tile_can_copy_v<mutable_only_assignment, mutable_only_assignment>);

struct assignment_copy
{
  template <class Group, class Options>
  TEST_DEVICE_FUNC void check(const Group& thread, Options options) const
  {
    alignas(32) __half2 packed[8];
    __half2 packed_items[8];
    alignas(32) __nv_bfloat162 bfpacked[8];
    __nv_bfloat162 bfitems[8];
    for (int i = 0; i < 8; ++i)
    {
      packed[i]   = __floats2half2_rn(static_cast<float>(i), static_cast<float>(i + 1));
      bfpacked[i] = __floats2bfloat162_rn(static_cast<float>(i), static_cast<float>(i + 1));
    }
    coop::load(thread, packed, packed_items, options);
    coop::store(thread, packed, packed_items, options);
    coop::load(thread, bfpacked, bfitems, options);
    coop::store(thread, bfpacked, bfitems, options);
    for (int i = 0; i < 8; ++i)
    {
      assert(__low2float(packed[i]) == static_cast<float>(i));
      assert(__high2float(packed[i]) == static_cast<float>(i + 1));
      assert(__low2float(bfpacked[i]) == static_cast<float>(i));
      assert(__high2float(bfpacked[i]) == static_cast<float>(i + 1));
    }
    alignas(32) mutable_assignment input[8];
    mutable_assignment items[8];
    for (int i = 0; i < 8; ++i)
    {
      input[i].value = i;
    }
    coop::load(thread, input, items, options);
    for (int i = 0; i < 8; ++i)
    {
      assert(input[i].value == i + 1);
      assert(items[i].value == i + 1);
    }
    alignas(32) mutable_only_assignment nonconst_input[8];
    mutable_only_assignment nonconst_items[8];
    for (int i = 0; i < 8; ++i)
    {
      nonconst_input[i].value   = i;
      nonconst_input[i].padding = 2 * i;
    }
    coop::load(thread, nonconst_input, nonconst_items, options);
    for (int i = 0; i < 8; ++i)
    {
      assert(nonconst_items[i].value == i);
      assert(nonconst_items[i].padding == 2 * i);
    }
    // Const input selects the ordinary trivial assignment instead.
    coop::load(thread, static_cast<const mutable_assignment*>(input), items, options);
    for (int i = 0; i < 8; ++i)
    {
      assert(input[i].value == i + 1 && items[i].value == i + 1);
    }

    alignas(32) const_assignment output[8];
    const_assignment values[8];
    for (int i = 0; i < 8; ++i)
    {
      values[i].value = i;
      output[i].value = -1;
    }
    coop::store(thread, output, values, options);
    for (int i = 0; i < 8; ++i)
    {
      assert(output[i].value == i + 100);
      assert(values[i].value == i);
    }
  }
};

TEST_DEVICE_FUNC void test()
{
  const cuda::hierarchy hierarchy{cuda::grid_dims(gridDim.x), cuda::block_dims<1>()};
  const coop::this_thread thread{hierarchy};
  assignment_copy{}.check(thread, coop::element_aligned);
  assignment_copy{}.check(thread, coop::vector_aligned);
  assignment_copy{}.check(thread, cuda::std::execution::env{});
  assignment_copy{}.check(thread, cuda::std::execution::env{coop::load_cache::evict_first});
}

int main(int, char**)
{
  NV_IF_TARGET(NV_IS_DEVICE, (test();))
  return 0;
}
