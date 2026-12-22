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

#include "load_testing.cuh"

// Groups of one thread, of threads within a warp with static and dynamic unit counts, of threads whose lanes are not
// contiguous, of warps within a block, and the warp, the block and the grid themselves
using group_list =
  c2h::type_list<this_thread_group,
                 this_warp_group,
                 threads_in_warp_group<8, true>,
                 threads_in_warp_group<8, false>,
                 even_odd_lanes_group,
                 warps_in_block_group<2>,
                 this_block_group,
                 this_grid_group>;

using arrangement_list = c2h::type_list<coop::blocked_t, coop::striped_t<1>, coop::striped_t<2>>;

using item_type_list = c2h::type_list<cuda::std::int8_t, cuda::std::int32_t>;

C2H_TEST(
  "load loads the tile of every group into its threads", "[load][groups]", group_list, arrangement_list, item_type_list)
{
  using group_t       = c2h::get<0, TestType>;
  using arrangement_t = c2h::get<1, TestType>;
  using T             = c2h::get<2, TestType>;
  CAPTURE(c2h::type_name<group_t>(), c2h::type_name<arrangement_t>(), c2h::type_name<T>());
  test_load_offsets<group_t, arrangement_t, 4, T, T>(pointer_input{});
}

C2H_TEST("load loads the tile of every group into its threads of a dynamically sized block",
         "[load][groups]",
         group_list,
         arrangement_list)
{
  using group_t       = c2h::get<0, TestType>;
  using arrangement_t = c2h::get<1, TestType>;
  CAPTURE(c2h::type_name<group_t>(), c2h::type_name<arrangement_t>());
  test_load_offsets<group_t, arrangement_t, 4, cuda::std::int16_t, cuda::std::int16_t, false>(pointer_input{});
}

// A tile of a grid can exceed 32 bits even when every thread rank fits in 32 bits.
constexpr coop::__tile_mapping<cuda::std::uint64_t, 4, 2> large_tile{(1ull << 31) - 1, 1ull << 31};
static_assert(large_tile.size() == (1ull << 33));
static_assert(large_tile.index(3) == (1ull << 33) - 1);
static_assert(!large_tile.is_full(-1));
static_assert(!large_tile.is_full((1ull << 33) - 1));
static_assert(large_tile.is_full(1ull << 33));
static_assert(large_tile.valid_mask(coop::partial_tile((1ull << 33) - 1)) == 0x7);
static_assert(large_tile.valid_mask(coop::full_tile) == 0xf);

// Thread 2 of 4 owns the items 8 to 11 of a blocked tile. Its valid items are bounded on both sides.
constexpr coop::__tile_mapping<cuda::std::uint32_t, 4, 4> blocked_tile{2, 4};
static_assert(blocked_tile.size() == 16);
static_assert(blocked_tile.index(0) == 8);
static_assert(blocked_tile.valid_mask(coop::partial_tile(-1)) == 0x0);
static_assert(blocked_tile.valid_mask(coop::partial_tile(0)) == 0x0);
static_assert(blocked_tile.valid_mask(coop::partial_tile(3)) == 0x0);
static_assert(blocked_tile.valid_mask(coop::partial_tile(8)) == 0x0);
static_assert(blocked_tile.valid_mask(coop::partial_tile(9)) == 0x1);
static_assert(blocked_tile.valid_mask(coop::partial_tile(11)) == 0x7);
static_assert(blocked_tile.valid_mask(coop::partial_tile(12)) == 0xf);
static_assert(blocked_tile.valid_mask(coop::partial_tile(16)) == 0xf);
static_assert(blocked_tile.valid_mask(coop::partial_tile(17)) == 0xf);
static_assert(blocked_tile.valid_mask(coop::full_tile) == 0xf);

// The last thread of a blocked tile that exceeds 32 bits
constexpr coop::__tile_mapping<cuda::std::uint64_t, 4, 4> large_blocked_tile{(1ull << 31) - 1, 1ull << 31};
static_assert(large_blocked_tile.valid_mask(coop::partial_tile(1ull << 32)) == 0x0);
static_assert(large_blocked_tile.valid_mask(coop::partial_tile((1ull << 33) - 1)) == 0x7);
static_assert(large_blocked_tile.valid_mask(coop::partial_tile(1ull << 33)) == 0xf);
