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

#include <thrust/device_ptr.h>

#include "store_testing.cuh"

using item_type_list =
  c2h::type_list<cuda::std::int8_t,
                 cuda::std::int16_t,
                 cuda::std::int32_t,
                 cuda::std::int64_t,
                 double,
                 padded_i16_i8,
                 padded_i32_i8,
                 padded_i64_i8,
                 i32x4,
                 int4>;

// 3 and 7 items allow only narrow or no vectors, 16 items of 2 bytes or more allow 32 byte vectors
using items_per_thread_list = c2h::enum_type_list<int, 1, 3, 4, 7, 16>;

C2H_TEST("store/blocked stores the items of a thread to every alignment",
         "[store][blocked]",
         item_type_list,
         items_per_thread_list)
{
  using T             = c2h::get<0, TestType>;
  constexpr int items = c2h::get<1, TestType>::value;
  CAPTURE(c2h::type_name<T>(), items);
  test_store_offsets<this_block_group, coop::blocked_t, items, T, T>(pointer_output{});
}

using striped_list = c2h::type_list<coop::striped_t<1>, coop::striped_t<2>, coop::striped_t<4>>;

C2H_TEST("store/striped stores the items of a thread to every alignment",
         "[store][striped]",
         c2h::type_list<cuda::std::int8_t, cuda::std::int16_t, float, padded_i32_i8>,
         striped_list)
{
  using T             = c2h::get<0, TestType>;
  using arrangement_t = c2h::get<1, TestType>;
  CAPTURE(c2h::type_name<T>(), c2h::type_name<arrangement_t>());
  test_store_offsets<this_block_group, arrangement_t, 8, T, T>(pointer_output{});
  test_store_offsets<this_block_group, arrangement_t, 8, T, T, false>(pointer_output{});
}

using group_list =
  c2h::type_list<this_warp_group,
                 this_thread_group,
                 threads_in_warp_group<8, true>,
                 threads_in_warp_group<8, false>,
                 even_odd_lanes_group,
                 warps_in_block_group<2>,
                 this_grid_group>;

C2H_TEST("store stores the tile of every group", "[store][groups]", group_list)
{
  using group_t = c2h::get<0, TestType>;
  CAPTURE(c2h::type_name<group_t>());
  test_store_offsets<group_t, coop::blocked_t, 4, cuda::std::int32_t, cuda::std::int32_t>(pointer_output{});
  test_store_offsets<group_t, coop::striped_t<2>, 4, cuda::std::int16_t, cuda::std::int16_t>(pointer_output{});
}

C2H_TEST("store converts the items to the value type of the destination", "[store][conversion]")
{
  test_store_offsets<this_block_group, coop::blocked_t, 4, float, double>(pointer_output{});
  test_store_offsets<this_block_group, coop::blocked_t, 4, cuda::std::int32_t, cuda::std::int8_t>(pointer_output{});
  test_store_offsets<this_warp_group, coop::striped_t<2>, 4, cuda::std::int64_t, cuda::std::int16_t>(pointer_output{});
}

template <class Arrangement, int ItemsPerThread>
struct store_config
{
  using arrangement_t                   = Arrangement;
  static constexpr int items_per_thread = ItemsPerThread;
};

// A single vector of 8 items and two vectors of 2 items per thread
using config_list = c2h::type_list<store_config<coop::blocked_t, 8>, store_config<coop::striped_t<2>, 4>>;

// Random access iterators that are not contiguous, and contiguous iterators
using contiguous_list = c2h::enum_type_list<bool, false, true>;

using wrapped_type_list =
  c2h::type_list<cuda::std::int8_t, cuda::std::int32_t, cuda::std::int64_t, padded_i16_i8, padded_i64_i8, i32x4>;

C2H_TEST("store stores through wrapped outputs to every alignment",
         "[store][iterator]",
         contiguous_list,
         wrapped_type_list,
         config_list)
{
  constexpr bool contiguous = c2h::get<0, TestType>::value;
  using T                   = c2h::get<1, TestType>;
  using config_t            = c2h::get<2, TestType>;
  CAPTURE(contiguous, c2h::type_name<T>(), c2h::type_name<config_t>());
  test_store_offsets<this_block_group, typename config_t::arrangement_t, config_t::items_per_thread, T, T>(
    wrapped_output<contiguous>{});
}

C2H_TEST(
  "store converts the items through wrapped outputs", "[store][conversion][iterator]", contiguous_list, config_list)
{
  constexpr bool contiguous = c2h::get<0, TestType>::value;
  using config_t            = c2h::get<1, TestType>;
  using arrangement_t       = typename config_t::arrangement_t;
  constexpr int items       = config_t::items_per_thread;
  CAPTURE(contiguous, c2h::type_name<config_t>());
  test_store_offsets<this_block_group, arrangement_t, items, cuda::std::int32_t, cuda::std::int8_t>(
    wrapped_output<contiguous>{});
  test_store_offsets<this_block_group, arrangement_t, items, float, double>(wrapped_output<contiguous>{});
  // A conversion between items of the same size must not copy the words of the source
  test_store_offsets<this_block_group, arrangement_t, items, cuda::std::int32_t, float>(wrapped_output<contiguous>{});
}

struct volatile_output
{
  template <class T>
  volatile T* operator()(T* ptr) const
  {
    return ptr;
  }
};

struct device_ptr_output
{
  template <class T>
  thrust::device_ptr<T> operator()(T* ptr) const
  {
    return thrust::device_pointer_cast(ptr);
  }
};

C2H_TEST("store stores volatile items and through other iterators to every alignment", "[store][iterator]", config_list)
{
  using config_t      = c2h::get<0, TestType>;
  using arrangement_t = typename config_t::arrangement_t;
  constexpr int items = config_t::items_per_thread;
  CAPTURE(c2h::type_name<config_t>());
  test_store_offsets<this_block_group, arrangement_t, items, cuda::std::int16_t, cuda::std::int16_t>(volatile_output{});
  test_store_offsets<this_block_group, arrangement_t, items, cuda::std::int16_t, cuda::std::int16_t>(
    device_ptr_output{});
}

// Stores a full tile at a byte offset with the alignment that a flag states
template <class Alignment>
void test_store_alignment(int byte_offset, Alignment alignment)
{
  constexpr int items     = 8;
  constexpr int num_items = block_threads * items;
  const cuda::stream stream{cuda::devices[0]};
  std::vector<cuda::std::int16_t> input(num_items);
  for (int k = 0; k < num_items; ++k)
  {
    input[static_cast<std::size_t>(k)] = make_item<cuda::std::int16_t>(k);
  }
  const c2h::device_vector<cuda::std::int16_t> d_input(input.begin(), input.end());
  CAPTURE(byte_offset);
  offset_output<cuda::std::int16_t> output(num_items, byte_offset, -1);
  cuda::launch(
    stream,
    make_load_config(),
    store_kernel<this_block_group, coop::blocked_t, items, Alignment>{},
    thrust::raw_pointer_cast(d_input.data()),
    output.ptr(),
    alignment);
  stream.sync();
  verify_store<this_block_group, coop::blocked_t, items>(input, output.items(), num_items, cuda::std::int16_t{-1});
}

C2H_TEST("store relies on a stated alignment", "[store][alignment]")
{
  test_store_alignment(0, coop::vector_aligned);
  test_store_alignment(0, coop::overaligned<8>);
  test_store_alignment(8, coop::overaligned<8>);
  test_store_alignment(4, coop::overaligned<4>);
  test_store_alignment(2, coop::element_aligned);
}
