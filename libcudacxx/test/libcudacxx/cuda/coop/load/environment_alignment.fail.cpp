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
#include <cuda/std/execution>

#include "test_macros.h"

namespace coop = cuda::__coop;

TEST_DEVICE_FUNC void test()
{
  coop::__tile_mapping<unsigned, 4, 4> mapping{0, 1};
  int input[4] = {0, 1, 2, 3};
  int items[4];
  auto env = cuda::std::execution::env{coop::alignment<16>};
  // expected-error@* {{alignment must be passed inside cuda::execution::guarantee}}
  coop::load(mapping, input, items, env);
}

int main(int, char**)
{
  return 0;
}
