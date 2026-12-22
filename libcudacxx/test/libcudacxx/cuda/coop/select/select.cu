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

#include <thrust/memory.h>

#include <cuda/__coop/__select/tile.h>
#include <cuda/__coop/group>
#include <cuda/hierarchy>
#include <cuda/std/functional>

#include <c2h/catch2_test_helper.h>

namespace coop = cuda::__coop;

struct odd
{
  __device__ bool operator()(int& value) const
  {
    return (value & 1) != 0;
  }
};

struct lower_half
{
  __device__ bool operator()(int value) const
  {
    return value < 64;
  }
};

struct same_pair
{
  __device__ bool operator()(int a, int b) const
  {
    return a / 2 == b / 2;
  }
};

// The threads own vectors of `VecSize` of their four items in turns: all four keep the items of a thread consecutive.
template <int VecSize>
__global__ void select_tile(int* output, unsigned* counts, int first, int last)
{
  constexpr int rows = 4 / VecSize;
  const coop::this_block group{cuda::hierarchy{cuda::gpu_thread, cuda::grid_dims(1), cuda::block_dims<64>()}};
  __shared__ coop::__select::__storage<2, rows> storage;
  const auto bounds = coop::partial_tile(static_cast<unsigned>(first), static_cast<unsigned>(last));
  constexpr coop::striped_t<VecSize> arrangement{};
  int items[4];
  int flags[4];
  int before[rows];
  const int* previous[rows];
  for (int i = 0; i < 4; ++i)
  {
    const int index = ((i / VecSize) * 64 + static_cast<int>(threadIdx.x)) * VecSize + i % VecSize;
    items[i]        = index;
    flags[i]        = index & 1;
    if (i % VecSize == 0)
    {
      before[i / VecSize]   = index - 1;
      previous[i / VecSize] = index > first ? &before[i / VecSize] : nullptr;
    }
  }
  const int* const(&in_front)[rows] = previous;
  unsigned result[8];
  using coop::__select::__algorithm;
  // by the items, by the flags and by a predicate over the flags
  result[0] =
    coop::__select::__classify<__algorithm::__select>(group, storage, bounds, items, items, odd{}, output, arrangement);
  result[1] = coop::__select::__classify<__algorithm::__select>(
    group, storage, bounds, items, flags, cuda::std::identity{}, output + 256, arrangement);
  result[2] = coop::__select::__classify<__algorithm::__select>(
    group, storage, bounds, items, flags, odd{}, output + 512, arrangement);
  result[3] = coop::__select::__classify<__algorithm::__partition>(
    group, storage, bounds, items, items, odd{}, output + 768, arrangement);
  result[4] = coop::__select::__classify<__algorithm::__partition>(
    group, storage, bounds, items, flags, cuda::std::identity{}, output + 1024, arrangement);
  result[5] = coop::__select::__classify<__algorithm::__partition>(
    group, storage, bounds, items, flags, odd{}, output + 1280, arrangement);
  result[6] = coop::__select::__three_way_partition_if(
    group, storage, bounds, items, odd{}, lower_half{}, output + 1536, arrangement);
  result[7] =
    coop::__select::__unique(group, storage, bounds, items, in_front, same_pair{}, output + 1792, arrangement);
  if (threadIdx.x == 0)
  {
    for (int i = 0; i < 8; ++i)
    {
      counts[i] = result[i];
    }
  }
}

template <int VecSize>
void launch_select_tile(int* output, unsigned* counts, int first, int last)
{
  select_tile<VecSize><<<1, 64>>>(output, counts, first, last);
}

// Not a template: the front end of CUDA 13.5 fails on a `REQUIRE` in a function template that launches a kernel.
void test_select_tile(int vec_size, int first, int last)
{
  c2h::device_vector<int> out(8 * 256, -1);
  c2h::device_vector<unsigned> counts(8, 0);
  int* const out_ptr         = thrust::raw_pointer_cast(out.data());
  unsigned* const counts_ptr = thrust::raw_pointer_cast(counts.data());
  switch (vec_size)
  {
    case 4:
      launch_select_tile<4>(out_ptr, counts_ptr, first, last);
      break;
    case 2:
      launch_select_tile<2>(out_ptr, counts_ptr, first, last);
      break;
    default:
      launch_select_tile<1>(out_ptr, counts_ptr, first, last);
      break;
  }
  REQUIRE(cudaSuccess == cudaDeviceSynchronize());
  c2h::host_vector<int> expected(8 * 256, -1);
  for (int op = 0; op < 8; ++op)
  {
    int pos    = op * 256;
    unsigned n = 0;
    for (int i = first; i < last; ++i)
    {
      if (op == 7 ? (i == first || i % 2 == 0) : i % 2 != 0)
      {
        expected[pos++] = i;
        ++n;
      }
    }
    if (op >= 3 && op < 6)
    {
      for (int i = last - 1; i >= first; --i)
      {
        if (i % 2 == 0)
        {
          expected[pos++] = i;
        }
      }
    }
    if (op == 6)
    {
      for (int i = first; i < last; ++i)
      {
        if (i % 2 == 0 && i < 64)
        {
          expected[pos++] = i;
          n += 1u << 16;
        }
      }
      for (int i = first; i < last; ++i)
      {
        if (i % 2 == 0 && i >= 64)
        {
          expected[pos++] = i;
        }
      }
    }
    CAPTURE(vec_size, first, last, op);
    REQUIRE(counts[op] == n);
  }
  REQUIRE(expected == out);
}

C2H_TEST("cooperative selection and partition on a blocked and on a striped tile", "[coop][select]")
{
  const int vec_size = GENERATE(4, 2, 1);
  const int first    = GENERATE(0, 1, 7, 131);
  const int last     = GENERATE_COPY(first, 63, 128, 251, 256);
  if (last >= first)
  {
    test_select_tile(vec_size, first, last);
  }
}
