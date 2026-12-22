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
#include <cuda/std/execution>

#include <nv/target>

#include "test_macros.h"

namespace coop = cuda::__coop;

alignas(32) TEST_GLOBAL_VARIABLE int inputs[128 * 8];
alignas(32) TEST_GLOBAL_VARIABLE int outputs[128 * 8 + 1];

TEST_DEVICE_FUNC void test()
{
  const cuda::hierarchy hierarchy{cuda::grid_dims(gridDim.x), cuda::block_dims<128>()};
  const coop::this_block block{hierarchy};
  auto mapping = coop::make_tile_mapping<8>(block);
  for (unsigned i = threadIdx.x; i < 128 * 8; i += 128)
  {
    inputs[i]  = static_cast<int>(i);
    outputs[i] = -3;
  }
  if (threadIdx.x == 0)
  {
    outputs[128 * 8] = -3;
  }
  block.sync();
  // The inputs are aligned to 32 bytes, so every offset of whole items is aligned to an item.
  auto base = cuda::std::execution::env{
    cuda::execution::guarantee(coop::alignment<32>), coop::access_width<8>, coop::load_cache::evict_first};
  auto env = coop::offset_alignment<sizeof(int)>(base);
  for (unsigned offset = 0; offset < 8; ++offset)
  {
    int items[8];
    auto bounds = coop::partial_tile(mapping.size() - offset);
    coop::load(mapping, inputs + offset, items, bounds, 0, env);
    coop::store(mapping, outputs + offset, items, bounds, env);
    block.sync();
  }
  for (unsigned i = threadIdx.x; i < 128 * 8; i += 128)
  {
    assert(outputs[i] == inputs[i]);
  }
  assert(outputs[128 * 8] == -3);
}

int main(int, char**)
{
  NV_IF_ELSE_TARGET(NV_IS_HOST, (cuda_thread_count = 128;), (test();))
  return 0;
}
