// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

//! @file
//! cub::detail::select::lookahead::agent_base implements the roles of the warps of a CUDA thread block that the agents
//! of device-wide selection and partitioning with a decoupled lookahead share.

#pragma once

#include <cuda/__cccl_config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cub/detail/select_lookahead/marks.cuh>
#include <cub/detail/select_lookahead/stage.cuh>
#include <cub/detail/select_lookahead/tiles.cuh>
#include <cub/util_namespace.cuh>

#if _CUB_HAS_SELECT_LOOKAHEAD()
#  include <cub/detail/arch_constants.cuh>
#  include <cub/detail/it_traits.cuh>
#  include <cub/detail/warpspeed/look_ahead.cuh>
#  include <cub/detail/warpspeed/special_registers.cuh>
#  include <cub/util_type.cuh>

#  include <cuda/__async_copy>
#  include <cuda/__coop/group>
#  include <cuda/__coop/load.h>
#  include <cuda/__coop/store.h>
#  include <cuda/__type_traits/is_trivially_copyable.h>
#  include <cuda/hierarchy>
#  include <cuda/ptx>
#  include <cuda/std/__cstring/memcpy.h>
#  include <cuda/std/__functional/operations.h>
#  include <cuda/std/__type_traits/conditional.h>
#  include <cuda/std/__type_traits/is_same.h>
#  include <cuda/std/__type_traits/remove_cv.h>
#  include <cuda/std/__utility/integer_sequence.h>
#  include <cuda/std/cstdint>

#  include <nv/target>
#endif // _CUB_HAS_SELECT_LOOKAHEAD()

CUB_NAMESPACE_BEGIN

#if _CUB_HAS_SELECT_LOOKAHEAD()
namespace detail::select::lookahead
{
namespace coop = ::cuda::__coop;
namespace ptx  = ::cuda::ptx;

template <class It, class T>
inline constexpr bool is_pointer_to_v = false;

template <class U, class T>
inline constexpr bool is_pointer_to_v<U*, T> = ::cuda::std::is_same_v<::cuda::std::remove_cv_t<U>, T>;

//! @brief Selects or partitions the tiles that its block claims, in the layout of the lookahead scan. The warps of the
//! block take one role each and hand the tiles on through a ring of stages in shared memory:
//!
//! - The load warp claims the next tiles of the input and loads each into a free stage with a bulk copy. The compute
//!   warps load the tiles that no bulk copy can load, and the load warp can bring those into L1 for them.
//! - The compute warps classify the tile and publish its counts to the other blocks. Then they pack the tile in front
//!   of it, whose prefix is resolved in the meantime, into the output segments.
//! - The lookahead warp sums the counts of all tiles in front of the tile.
//! - The store warp stores the output segments with bulk copies. The compute warps store the segments that no bulk
//!   copy can store.
//!
//! Vector accesses and bulk copies move the items of contiguous sequences of a type that fills 16-byte vectors. The
//! items of all other sequences are accessed one by one. Tiles of items that are too large for the stages stay with
//! the threads of the compute warps, which write each item to its position of the output.
//!
//! The launch gives the block as many stages of the tuning as fit into its shared memory. A block with a single stage
//! packs each tile before it loads the next one.
//!
//! `ArgumentsT` is what the kernel works on: the input, the states of the tiles and the outputs of the
//! `num_segments` output segments of a tile, of which `num_counts` are counted. `Derived` is the agent of the
//! algorithm, which decides where the items go:
//!
//! - `mark_items<Full>(mapping, stage, thread, tile, valid, items)` returns the `marks` of the `valid` items of a
//!   thread: one bit per item for each of the counted outputs.
//! - `layout_of(first_item, valid, counts, prefix)` returns the output segments of a tile of `valid` items, of which
//!   the packed `counts` go to the counted outputs. `first_item` items of the input and `prefix` items of the counted
//!   outputs are in front of the tile. Each segment starts at a slot whose shared memory address has the alignment of
//!   its destination, which lets bulk copies and vector stores take the segment as it is.
//! - `packs(where, first, last)` tells whether the segments of a staged tile, whose items are in the slots from
//!   `first` to `last`, differ from the tile as it was loaded.
//! - `place(slots, where, items, found, valid, thread_first, before)` writes the items of a thread into the segments
//!   of a staged tile. The packed counts `thread_first` and `before` items of the tile are in front of the thread.
//! - `scatter(where, items, found, valid, thread_first, before)` writes the items of a thread of a tile that is not
//!   staged to the outputs.
//! - `write_num_selected(totals)` writes the numbers of items of the counted outputs.
template <class Derived, class PolicyGetter, class ArgumentsT>
struct agent_base
{
  //---------------------------------------------------------------------
  // Types and constants
  //---------------------------------------------------------------------
  static constexpr SelectLookaheadPolicy policy = PolicyGetter{}().lookahead;

  static constexpr int num_segments = ArgumentsT::num_segments;
  static constexpr int num_counts   = ArgumentsT::num_counts;

  using arguments_t = ArgumentsT;
  using item_t      = it_value_t<typename ArgumentsT::input_t>;
  using count_t     = typename ArgumentsT::count_t;
  using layout_t    = layout<num_segments>;

  // The output of a segment
  template <int Segment>
  using output_t = typename ArgumentsT::template output_t<Segment>;

  static constexpr int compute_warps    = policy.compute_warps;
  static constexpr int items_per_thread = policy.items_per_thread;
  static constexpr int tile_size        = policy.tile_size();
  static constexpr int block_threads    = policy.block_threads();
  static constexpr bool launch_control  = policy.claim == SelectLookaheadClaim::launch_control;
  static constexpr unsigned all_items   = full_mask >> (32 - items_per_thread);

  static constexpr int item_size           = int{sizeof(item_t)};
  static constexpr int item_alignment      = int{alignof(item_t)};
  static constexpr bool trivially_copyable = ::cuda::is_trivially_copyable_v<item_t>;
  static constexpr bool staged = _CUB::detail::select::lookahead_staged(policy, item_alignment, trivially_copyable);
  // The block has a store warp
  static constexpr bool bulk = policy.copy == SelectLookaheadCopy::bulk;
  // Vector accesses and bulk copies move the items
  static constexpr bool vectors =
    staged && _CUB::detail::select::lookahead_word_like(item_size, item_alignment, trivially_copyable);
  static constexpr int vector_items =
    _CUB::detail::select::lookahead_vector_items(policy, item_size, item_alignment, trivially_copyable);
  static constexpr int padding_items = 3 * vector_items;
  // Number of slots of a stripe of the input in the memory of one locality domain, and the number of these domains
  static constexpr int stripe_slots = _CUB::detail::select::lookahead_stripe_items(policy, item_size);
  static constexpr int domains      = stripe_slots > 0 ? policy.locality_domains : 1;
  static constexpr int num_slots =
    _CUB::detail::select::lookahead_stage_slots(policy, item_size, item_alignment, trivially_copyable);

  static constexpr bool vector_load = vectors && is_pointer_to_v<typename ArgumentsT::input_t, item_t>;
  static constexpr bool bulk_load   = bulk && vector_load;
  template <int Segment>
  static constexpr bool vector_store = vectors && is_pointer_to_v<output_t<Segment>, item_t>;
  template <int Segment>
  static constexpr bool bulk_store = bulk && vector_store<Segment>;
  static constexpr bool any_bulk_store =
    bulk_store<0> || (num_segments > 1 && bulk_store<1>) || (num_segments > 2 && bulk_store<2>);
  static constexpr bool all_bulk_stores =
    bulk_store<0> && (num_segments < 2 || bulk_store<1>) && (num_segments < 3 || bulk_store<2>);

  // The first compute warp scans one count per compute warp
  static_assert(compute_warps > 0 && compute_warps <= 32);
  // A thread keeps one bit per item and accesses whole vectors
  static_assert(items_per_thread > 0 && items_per_thread <= 32 && items_per_thread % vector_items == 0);
  // Both counts of a tile share one word
  static_assert(tile_size < (1 << 16));
  static_assert(policy.stages > 0);
  static_assert(policy.lookahead_items_per_thread > 0);
  // A block publishes the counts of a tile once it has packed the tile two in front of it. The counts of the third
  // tile of a claim would wait for the tiles in front of the claim, and with them the blocks behind the claim.
  static_assert(policy.claim_tiles == 1 || policy.claim_tiles == 2);
  // The tiles of a stripe start at 16-byte boundaries like the stripe
  static_assert(domains == 1 || (policy.locality_stripe_bytes > 0 && policy.locality_stripe_bytes % 16 == 0));
  static_assert(domains <= 16);
  static_assert(policy.locality_patience >= 0);
  static_assert(num_segments >= 1 && num_segments <= 3);
  // The packed counts of a tile hold two counts
  static_assert(num_counts == 1 || num_counts == 2);

  using stage_t = stage<item_t, num_slots, compute_warps>;

  //! @brief What the roles of the block share besides the stages, which follow it in shared memory.
  struct _TempStorage
  {
    alignas(16) uint4 claim; // response of the launch control to the claim of a tile
    phase_barrier claimed; // the response is there
  };

  // Alias wrapper allowing storage to be unioned
  using TempStorage = Uninitialized<_TempStorage>;

  // The dispatch sizes the shared memory of the block without the types of the agent
  static_assert(!staged || num_slots >= tile_size + padding_items);
  static_assert(sizeof(_TempStorage) == _CUB::detail::select::lookahead_header_bytes);
  static_assert(sizeof(stage_t)
                == _CUB::detail::select::lookahead_stage_bytes(policy, item_size, item_alignment, trivially_copyable));
  static_assert(sizeof(_TempStorage) % alignof(stage_t) == 0);
  // Every device grants the kernel the shared memory of a block with one stage
  static_assert(sizeof(_TempStorage) + sizeof(stage_t) <= max_smem_per_block,
                "A tile of the lookahead tuning does not fit into 48 KiB of shared memory");

  struct kept_items
  {
    item_t values[items_per_thread];
  };

  struct no_items
  {};

  //! @brief What a compute thread keeps of a classified tile until it packs the tile.
  struct thread_state
  {
    marks found{}; // one bit per item of the thread
    unsigned before = 0; // packed counts of the warp in front of the thread
    ::cuda::std::conditional_t<staged, no_items, kept_items> items; // the items of a tile that is not staged
  };

  //---------------------------------------------------------------------
  // Per-thread fields
  //---------------------------------------------------------------------
  _TempStorage& storage;
  stage_t* const stages;
  const int num_stages;
  arguments_t& args;
  const ::cuda::std::conditional_t<(stripe_slots > 0), striped_tiling<tile_size, stripe_slots>, tiling<tile_size>> tiles;

  //---------------------------------------------------------------------
  // Constructor
  //---------------------------------------------------------------------
  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE static int lead_of([[maybe_unused]] const arguments_t& args)
  {
    if constexpr (vector_load)
    { // the tiles start at 16-byte boundaries
      return __lookahead_detail::input_lead(args.input);
    }
    else
    {
      return 0;
    }
  }

  _CCCL_DEVICE_API _CCCL_FORCEINLINE agent_base(TempStorage& temp_storage, int num_stages, arguments_t& args)
      : storage(temp_storage.Alias())
      , stages(reinterpret_cast<stage_t*>(&storage + 1))
      , num_stages(num_stages)
      , args(args)
      , tiles(static_cast<offset_t>(args.num_items), lead_of(args))
  {}

  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE Derived& derived() noexcept
  {
    return static_cast<Derived&>(*this);
  }

  template <int Segment>
  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE output_t<Segment> output() const
  {
    return args.template output<Segment>();
  }

  //! @brief Position of an item of an output within its 16-byte vector. Only vector accesses and bulk copies care.
  template <int Segment>
  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE int phase([[maybe_unused]] offset_t dest) const
  {
    if constexpr (vector_store<Segment>)
    {
      return static_cast<int>(
        (reinterpret_cast<::cuda::std::uintptr_t>(output<Segment>() + dest) / sizeof(item_t)) % vector_items);
    }
    else
    {
      return 0;
    }
  }

  //---------------------------------------------------------------------
  // The compute warps
  //---------------------------------------------------------------------

  //! @brief Loads the items of the calling thread: from the stage if a bulk copy brought them there, else from the
  //! input. Afterwards the stage holds the items of a staged tile. `Full` tiles have an item in every slot.
  template <bool Full, class Mapping>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void load_items(
    const Mapping& mapping,
    [[maybe_unused]] stage_t& stage,
    [[maybe_unused]] int thread,
    int tile,
    [[maybe_unused]] unsigned valid,
    item_t (&items)[items_per_thread])
  {
    if constexpr (bulk_load)
    {
      coop::load(mapping, stage.items, items, coop::overaligned<16>);
    }
    else if constexpr (!Full)
    { // no load touches a slot without an item
      const int slot       = thread * items_per_thread;
      const offset_t index = tiles.base(tile) + slot;
      _CCCL_PRAGMA_UNROLL_FULL()
      for (int i = 0; i < items_per_thread; ++i)
      {
        if ((valid >> i) & 1u)
        {
          items[i] = args.input[index + i];
          if constexpr (staged)
          {
            stage.items[slot + i] = items[i];
          }
        }
      }
    }
    else
    {
#  if __cccl_ptx_isa >= 830
      if constexpr (vector_load && policy.evict_first)
      {
        const auto* const source =
          reinterpret_cast<const uint4*>(args.input + (tiles.base(tile) + thread * items_per_thread));
        _CCCL_PRAGMA_UNROLL_FULL()
        for (int v = 0; v < items_per_thread / vector_items; ++v)
        {
          const uint4 vector = ptx::ld_L1_evict_first(ptx::space_global, source + v);
          ::cuda::std::memcpy(items + v * vector_items, &vector, sizeof(uint4));
        }
      }
      else
#  endif // __cccl_ptx_isa >= 830
        if constexpr (vector_load)
        {
          coop::load(mapping, args.input + tiles.base(tile), items, coop::overaligned<16>);
        }
        else
        {
          coop::load(mapping, args.input + tiles.base(tile), items);
        }
      if constexpr (staged)
      {
        coop::store(mapping, stage.items, items, coop::overaligned<16>);
      }
    }
  }

  //! @brief Loads the items of the calling thread, marks where they go and scans the counts of the tile.
  template <bool Full, class Group>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE thread_state classify(Group group, stage_t& stage, int tile)
  {
    const int thread   = ::cuda::gpu_thread.rank(group);
    const int warp     = ::cuda::warp.rank(group);
    const int lane     = thread % 32;
    const auto mapping = coop::make_tile_mapping<items_per_thread>(group);
    const unsigned valid =
      Full ? all_items
           : __lookahead_detail::valid_mask<items_per_thread>(thread, tiles.first_slot(tile), tiles.last_slot(tile));

    thread_state state;
    if constexpr (staged)
    {
      item_t items[items_per_thread];
      load_items<Full>(mapping, stage, thread, tile, valid, items);
      state.found = derived().template mark_items<Full>(mapping, stage, thread, tile, valid, items);
    }
    else
    {
      load_items<Full>(mapping, stage, thread, tile, valid, state.items.values);
      state.found = derived().template mark_items<Full>(mapping, stage, thread, tile, valid, state.items.values);
    }
    unsigned warp_counts;
    state.before = __lookahead_detail::lane_scan(__lookahead_detail::packed_counts(state.found), lane, warp_counts);
    if (lane == 0)
    {
      stage.counts[warp] = warp_counts;
    }
    group.sync();
    if (warp == 0)
    { // The other warps read their offset and the total after the next synchronization of the group
      unsigned total;
      const unsigned offset =
        __lookahead_detail::lane_scan(lane < compute_warps ? stage.counts[lane] : 0u, lane, total);
      if (lane < compute_warps)
      {
        stage.offsets[lane] = offset;
      }
      if (lane == 0)
      {
        stage.total = total;
      }
    }
    return state;
  }

  //! @brief Publishes the counts of a tile to the lookahead warps of all blocks.
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void publish(int tile, unsigned counts)
  {
    _CCCL_PRAGMA_UNROLL_FULL()
    for (int i = 0; i < num_counts; ++i)
    {
      _CUB::detail::warpspeed::storeTileAggregate(
        args.states + i * tiles.tiles,
        _CUB::detail::warpspeed::scan_state::tile_aggregate,
        ::cuda::std::uint32_t{(counts >> (16 * i)) & 0xffffu},
        tile,
        tiles.tiles);
    }
  }

  //! @brief Packs the items of a classified tile into the output segments, in place.
  template <class Group>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void
  pack(Group group, stage_t& stage, const layout_t& where, int first, int last, const thread_state& kept)
  {
    const int thread     = ::cuda::gpu_thread.rank(group);
    const unsigned valid = __lookahead_detail::valid_mask<items_per_thread>(thread, first, last);
    const unsigned ranks = stage.offsets[::cuda::warp.rank(group)] + kept.before;
    const int before     = __lookahead_detail::items_before<items_per_thread>(thread, first, last);
    item_t items[items_per_thread];
    // The slots without an item hold anything
    coop::load(coop::make_tile_mapping<items_per_thread>(group), stage.items, items, coop::overaligned<16>);
    // Every thread reads its items before any of them writes: a segment can cover the items of any other thread
    group.sync();
    derived().place(stage.items, where, items, kept.found, valid, ranks, before);
  }

  //! @brief Copies a packed segment, whose slots have the alignment of the output, to the output with vector accesses.
  //! The items in front of the first and behind the last 16-byte boundary of the output are copied one by one.
  template <class Group>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void copy_segment(Group group, item_t* dest, const item_t* slots, int count)
  {
    const int thread = ::cuda::gpu_thread.rank(group);
    const int aligned =
      static_cast<int>((reinterpret_cast<::cuda::std::uintptr_t>(dest) / sizeof(item_t)) % vector_items);
    const int offset = (vector_items - aligned) % vector_items;
    const int head   = offset < count ? offset : count;
    if (thread < head)
    {
      dest[thread] = slots[thread];
    }
    const int num_vectors = (count - head) / vector_items;
    _CCCL_PRAGMA_UNROLL_FULL()
    for (int v = 0; v < items_per_thread / vector_items; ++v)
    {
      const int vector = thread + v * compute_warps * 32;
      if (vector < num_vectors)
      {
        const int i                         = head + vector * vector_items;
        *reinterpret_cast<uint4*>(dest + i) = *reinterpret_cast<const uint4*>(slots + i);
      }
    }
    const int end = head + num_vectors * vector_items;
    if (end + thread < count)
    {
      dest[end + thread] = slots[end + thread];
    }
  }

  //! @brief Stores a packed segment of the stage whose output takes no vector accesses.
  template <int Segment, class Group>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void store_segment(Group group, stage_t& stage, const layout_t& where)
  {
    if constexpr (!bulk_store<Segment>)
    {
      const segment part = where.parts[Segment];
      if constexpr (vector_store<Segment>)
      {
        copy_segment(group, output<Segment>() + part.dest, stage.items + part.slot, part.count);
      }
      else
      {
        const int thread = ::cuda::gpu_thread.rank(group);
        auto dest        = output<Segment>() + part.dest;
        _CCCL_PRAGMA_UNROLL_FULL()
        for (int v = 0; v < items_per_thread; ++v)
        {
          const int i = thread + v * compute_warps * 32;
          if (i < part.count)
          {
            dest[i] = stage.items[part.slot + i];
          }
        }
      }
    }
  }

  //! @brief Writes a classified tile to the outputs once its prefix is known, except for what the store warp stores.
  template <class Group>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void
  emit(Group group, stage_t& stage, unsigned parity, int tile, const thread_state& kept)
  {
    stage.prefixed.wait(parity);
    const int first  = tiles.first_slot(tile);
    const int last   = tiles.last_slot(tile);
    const auto where = derived().layout_of(tiles.first_item(tile), last - first, stage.total, stage.prefix);
    if constexpr (staged)
    {
      const bool packs = derived().packs(where, first, last);
      if (packs)
      {
        pack(group, stage, where, first, last, kept);
      }
      if constexpr (!all_bulk_stores)
      {
        if (packs)
        { // the segments hold the items of all threads
          group.sync();
        }
        store_segment<0>(group, stage, where);
        if constexpr (num_segments > 1)
        {
          store_segment<1>(group, stage, where);
        }
        if constexpr (num_segments > 2)
        {
          store_segment<2>(group, stage, where);
        }
      }
    }
    else
    {
      const int thread = ::cuda::gpu_thread.rank(group);
      derived().scatter(
        where,
        kept.items.values,
        kept.found,
        __lookahead_detail::valid_mask<items_per_thread>(thread, first, last),
        stage.offsets[::cuda::warp.rank(group)] + kept.before,
        __lookahead_detail::items_before<items_per_thread>(thread, first, last));
    }
    if constexpr (bulk)
    {
      stage.packed.arrive();
    }
    else
    {
      // No thread reads the stage anymore when the next tile is loaded into it
      group.sync();
      if (::cuda::gpu_thread.rank(group) == 0)
      {
        stage.empty.arrive();
      }
    }
  }

  //! @brief Classifies the tiles of the block. The tile in front of the one that is classified is packed afterwards:
  //! the lookahead warp resolves its prefix in the meantime, so the compute warps never wait for other blocks while
  //! there is a tile to classify. Only a block with a single stage has to pack a tile before it gets the next one.
  template <class Group>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void compute(Group group)
  {
    thread_state kept;
    ring_cursor before;
    int pending = -1; // the classified tile that is not packed yet
    for (ring_cursor at;; at.advance(num_stages))
    {
      stage_t& stage = stages[at.stage];
      stage.loaded.wait(at.parity);
      const int tile       = stage.tile;
      const bool exhausted = tile >= tiles.tiles;
      const bool packs_own = !exhausted && num_stages == 1;
      thread_state next;
      if (!exhausted)
      {
        next = tiles.first_slot(tile) == 0 && tiles.last_slot(tile) == tile_size
               ? classify<true>(group, stage, tile)
               : classify<false>(group, stage, tile);
        if (::cuda::gpu_thread.rank(group) == 0)
        {
          publish(tile, stage.total);
        }
      }
      if (packs_own)
      {
        kept    = next;
        pending = tile;
        before  = at;
      }
      if (exhausted || packs_own)
      { // the offsets of the tile to pack become visible without the classification of another tile
        group.sync();
      }
      if (pending >= 0)
      {
        emit(group, stages[before.stage], before.parity, pending, kept);
      }
      if (exhausted)
      {
        return;
      }
      kept    = next;
      pending = packs_own ? -1 : tile;
      before  = at;
    }
  }

  //---------------------------------------------------------------------
  // The load warp
  //---------------------------------------------------------------------

  //! @brief Claims the next tiles of the input for the block and returns the first: the number of tiles or more if
  //! none is left. The counter hands out `count` consecutive tiles, the launch control one.
  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE int
  claim(int lane, [[maybe_unused]] unsigned parity, [[maybe_unused]] int count)
  {
    // Only blocks that run claim tiles, so no tile waits for a block that has yet to start
    int tile = 0;
    if constexpr (launch_control)
    { // the block cancels the launch of the next block of the grid and takes over its tile
#  if __cccl_ptx_isa >= 860
      NV_IF_TARGET(NV_PROVIDES_SM_100, ({
                     if (lane == 0)
                     {
                       storage.claimed.arrive_expect_tx(sizeof(uint4));
                       ptx::clusterlaunchcontrol_try_cancel(&storage.claim, &storage.claimed.state);
                     }
                     storage.claimed.wait(parity);
                     const uint4 response = storage.claim;
                     tile                 = ptx::clusterlaunchcontrol_query_cancel_is_canceled(response)
                                            ? ptx::clusterlaunchcontrol_query_cancel_get_first_ctaid_x<int>(response)
                                            : tiles.tiles;
                   }));
#  endif // __cccl_ptx_isa >= 860
    }
    else
    {
      if (lane == 0)
      {
        tile = static_cast<int>(atomicAdd(args.next_tile, static_cast<::cuda::std::uint32_t>(count)));
      }
      tile = __shfl_sync(full_mask, tile, 0);
    }
    return tile;
  }

  //! @brief The locality domain that the block runs in.
  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE int locality_domain()
  {
    // Where the device does not tell, the index spreads the blocks over the locality domains: their tiles are not
    // local then, but every locality domain has blocks.
    [[maybe_unused]] int domain = static_cast<int>(blockIdx.x % static_cast<unsigned>(domains));
#  if __cccl_ptx_isa >= 950
    if constexpr (domains > 1)
    {
      NV_IF_TARGET(NV_IS_EXACTLY_SM_107, ({
                     ::cuda::std::uint32_t id = 0;
                     asm("mov.u32 %0, %%locality_domain_id;" : "=r"(id));
                     domain = static_cast<int>(id % static_cast<unsigned>(domains));
                   }));
    }
#  endif // __cccl_ptx_isa >= 950
    return domain;
  }

  //! @brief What the load warp keeps between its claims from the counters of the locality domains.
  struct locality_state
  {
    int domain; // the locality domain of the block
    int patience; // number of looks at an unclaimed tile of a locality domain without a block before the block takes it
    bool all_alive = false; // whether every locality domain runs a block of the grid
  };

  //! @brief Claims tiles for a block and returns the first: the number of tiles if none is left for the block.
  //! `claimed` is the number of tiles of the claim: up to `count` of its locality domain, or one of another.
  //!
  //! Every locality domain has a counter that hands its tiles to its blocks in the order of the input. A tile waits
  //! for the tiles in front of it, and a block cannot go back to one of them. So a block claims no tile behind an
  //! unclaimed tile of a locality domain that runs no block of the grid, which no other block might claim. It takes
  //! that tile instead, once it has looked at it `patience` times with room for a tile in `next`, and loses half of
  //! its patience. The blocks announce their locality domain when they start.
  [[nodiscard]] _CCCL_DEVICE_API _CCCL_FORCEINLINE int
  claim_localized(int lane, int count, ring_cursor next, locality_state& locality, int& claimed)
  {
    int tile = tiles.tiles;
    int num  = 1;
    if (lane == 0)
    {
      constexpr ::cuda::std::uint32_t all_domains = (::cuda::std::uint32_t{1} << domains) - 1;
      ::cuda::std::uint32_t* const counters       = args.next_tile;
      for (int waited = 0;;)
      {
        const ::cuda::std::uint32_t alive =
          locality.all_alive ? all_domains : _CUB::detail::warpspeed::atomic_load_acquire(counters + domains);
        locality.all_alive = alive == all_domains;
        if (locality.all_alive)
        { // the blocks of the other locality domains claim the tiles in front of the claim
          const ::cuda::std::uint32_t index =
            atomicAdd(counters + locality.domain, static_cast<::cuda::std::uint32_t>(count));
          tile = tiles.domain_tile(domains, locality.domain, offset_t{index});
          num  = count;
          break;
        }

        // The counters only grow: a tile in front of the ones that are read here is claimed for certain
        int own                          = tiles.tiles;
        ::cuda::std::uint32_t own_index  = 0;
        int dead                         = tiles.tiles; // first unclaimed tile of a locality domain without a block
        int dead_domain                  = 0;
        ::cuda::std::uint32_t dead_index = 0;
        _CCCL_PRAGMA_UNROLL_FULL()
        for (int d = 0; d < domains; ++d)
        {
          const ::cuda::std::uint32_t index = _CUB::detail::warpspeed::atomic_load_acquire(counters + d);
          const int first                   = tiles.domain_tile(domains, d, offset_t{index});
          if (d == locality.domain)
          {
            own       = first;
            own_index = index;
          }
          else if (((alive >> d) & 1u) == 0 && first < dead)
          {
            dead        = first;
            dead_domain = d;
            dead_index  = index;
          }
        }
        if (own >= tiles.tiles && dead >= tiles.tiles)
        { // the blocks of the other locality domains claim what is left
          break;
        }
        if (own < dead)
        { // the tiles of a claim lie in one stripe, in front of the tiles of the locality domains without a block
          const int stripe_rest = tiles.stripe_tiles - static_cast<int>(own_index % tiles.stripe_tiles);
          const int wanted      = (::cuda::std::min) (count, stripe_rest);
          if (atomicCAS(counters + locality.domain, own_index, own_index + static_cast<::cuda::std::uint32_t>(wanted))
              == own_index)
          {
            tile = own;
            num  = wanted;
            break;
          }
        }
        else
        {
          waited += !next.reused || stages[next.stage].empty.test(next.parity ^ 1u);
          if (waited > locality.patience && atomicCAS(counters + dead_domain, dead_index, dead_index + 1) == dead_index)
          {
            tile = dead;
            locality.patience /= 2;
            break;
          }
        }
      }
    }
    tile    = __shfl_sync(full_mask, tile, 0);
    claimed = __shfl_sync(full_mask, num, 0);
    return tile;
  }

  //! @brief Hands the tiles that the block claims to the stages as they become free, until the input is exhausted, and
  //! loads those that a bulk copy can load.
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void load(int lane)
  {
    [[maybe_unused]] unsigned claims = 0;
    // A grid with a block per tile leaves every block one tile
    [[maybe_unused]] const int claim_tiles = tiles.tiles > static_cast<int>(gridDim.x) ? policy.claim_tiles : 1;
    [[maybe_unused]] int claimed           = 0; // tiles of the claim that are not loaded yet
    [[maybe_unused]] locality_state locality{locality_domain(), policy.locality_patience};
    int tile = 0;
    if constexpr (launch_control)
    { // the grid has a block per tile, and a block that starts owns the tile of its index
      tile = static_cast<int>(blockIdx.x);
    }
    else if constexpr (domains > 1)
    {
      if (lane == 0)
      { // the counters are followed by the locality domains that run a block of the grid
        atomicOr(args.next_tile + domains, ::cuda::std::uint32_t{1} << locality.domain);
      }
      tile = claim_localized(lane, claim_tiles, ring_cursor{}, locality, claimed);
    }
    else
    {
      tile    = claim(lane, 0, claim_tiles);
      claimed = claim_tiles;
    }
    for (ring_cursor at;; at.advance(num_stages))
    {
      stage_t& stage = stages[at.stage];
      if (at.reused)
      {
        stage.empty.wait(at.parity ^ 1u);
      }
      if (lane == 0)
      {
        stage.tile = tile;
      }

      [[maybe_unused]] ::cuda::std::uint32_t pending = 0;
      if (tile < tiles.tiles)
      {
        [[maybe_unused]] const int first = tiles.first_slot(tile);
        [[maybe_unused]] const int last  = tiles.last_slot(tile);
        if constexpr (bulk_load)
        {
          constexpr int tile_bytes = tile_size * int{sizeof(item_t)};
          constexpr int copy_unit  = sizeof(item_t) < 8 ? int{sizeof(item_t)} : 8;
          if constexpr (policy.l2_prefetch_bytes > 0)
          { // every tile is brought into L2 once: by the block that loads the tile this far in front of it
            constexpr int distance = (policy.l2_prefetch_bytes + tile_bytes - 1) / tile_bytes;
            if constexpr (domains > 1)
            { // among the tiles of the locality domain of the tile, which end with their stripes
              const int ahead = tiles.domain_tile(
                domains, tiles.domain_of(domains, tile), tiles.domain_index(domains, tile) + distance);
              if (lane == 0 && ahead < tiles.tiles - 1)
              {
                ptx::cp_async_bulk_prefetch(
                  args.input + tiles.base(ahead), tiles.last_slot(ahead) * int{sizeof(item_t)});
              }
            }
            else
            {
              const offset_t ahead = tile + offset_t{distance};
              if (lane == 0 && ahead < tiles.tiles - 1)
              {
                ptx::cp_async_bulk_prefetch(args.input + tiles.base(static_cast<int>(ahead)), tile_bytes);
              }
            }
          }
          if (first != last)
          { // the tile of an empty input has no items, and such an input need not have an address
            ::cuda::device::__bulk_load_unaligned_precise<16, copy_unit>(
              stage.items + first,
              args.input + (tiles.base(tile) + first),
              static_cast<::cuda::std::uint32_t>((last - first) * sizeof(item_t)),
              &stage.loaded.state,
              lane,
              lane == 0,
              pending);
            // the items in front of the first and behind the last 16-byte boundary are in the stage
            __syncwarp();
          }
        }
        else if constexpr (policy.l1_prefetch && vector_load)
        {
          constexpr int line      = 128;
          const char* const bytes = reinterpret_cast<const char*>(args.input + tiles.base(tile));
          _CCCL_PRAGMA_NOUNROLL()
          for (int offset = lane * line; offset < last * int{sizeof(item_t)}; offset += 32 * line)
          {
            ptx::prefetch_L1(bytes + offset);
          }
        }
      }
      if (lane == 0)
      {
        if constexpr (bulk_load)
        {
          stage.loaded.arrive_expect_tx(pending);
        }
        else
        {
          stage.loaded.arrive();
        }
      }
      if (tile >= tiles.tiles)
      {
        return;
      }
      if constexpr (launch_control)
      { // the launch control answers at once, so the claim does not hold back the load of the next tile
        tile = claim(lane, claims++ & 1u, 1);
      }
      else if (--claimed > 0)
      {
        if constexpr (domains > 1)
        { // the next tile of the locality domain of the block
          tile = tiles.domain_tile(domains, locality.domain, tiles.domain_index(domains, tile) + 1);
        }
        else
        {
          ++tile;
        }
      }
      else if constexpr (domains > 1)
      {
        ring_cursor next = at;
        next.advance(num_stages);
        tile = claim_localized(lane, claim_tiles, next, locality, claimed);
      }
      else
      { // The counter only answers once the bulk copies of the block are done: the loads of the claim are on their way
        tile    = claim(lane, 0, claim_tiles);
        claimed = claim_tiles;
      }
    }
  }

  //---------------------------------------------------------------------
  // The lookahead warp
  //---------------------------------------------------------------------

  //! @brief Resolves the prefix of each tile of the block from the counts that the blocks publish. The block of the
  //! last tile writes the number of selected items.
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void lookahead(int lane)
  {
    const _CUB::detail::warpspeed::SpecialRegisters registers{
      0u, blockIdx.x, threadIdx.x, threadIdx.x / 32, static_cast<::cuda::std::uint32_t>(lane)};
    ::cuda::std::plus<> add;
    ::cuda::std::uint64_t prefix[2] = {0, 0}; // only valid in the first lane
    int resolved                    = 0;
    for (ring_cursor at;; at.advance(num_stages))
    {
      stage_t& stage = stages[at.stage];
      stage.loaded.wait(at.parity);
      const int tile = stage.tile;
      if (tile >= tiles.tiles)
      { // the input is exhausted
        return;
      }
      _CCCL_PRAGMA_UNROLL_FULL()
      for (int i = 0; i < num_counts; ++i)
      {
        prefix[i] = _CUB::detail::warpspeed::warpIncrementalLookahead<policy.lookahead_items_per_thread, true>(
          registers, args.states + i * tiles.tiles, resolved, prefix[i], tile, add, tiles.tiles);
      }
      resolved = tile;
      if (lane == 0)
      {
        stage.prefix[0] = static_cast<offset_t>(prefix[0]);
        stage.prefix[1] = static_cast<offset_t>(prefix[1]);
        stage.prefixed.arrive();
      }
      if (tile == tiles.tiles - 1)
      { // the block of the last tile counts the items of each output
        _CCCL_PRAGMA_UNROLL_FULL()
        for (int i = 0; i < num_counts; ++i)
        {
          prefix[i] = _CUB::detail::warpspeed::warpIncrementalLookahead<policy.lookahead_items_per_thread, true>(
            registers, args.states + i * tiles.tiles, resolved, prefix[i], tiles.tiles, add, tiles.tiles);
        }
        if (lane == 0)
        {
          derived().write_num_selected(prefix);
        }
        return;
      }
    }
  }

  //---------------------------------------------------------------------
  // The store warp
  //---------------------------------------------------------------------

  //! @brief Stores a packed segment of the stage with a bulk copy, if its output takes one.
  template <int Segment>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void
  bulk_store_segment([[maybe_unused]] int lane, [[maybe_unused]] stage_t& stage, [[maybe_unused]] const layout_t& where)
  {
#  if __cccl_ptx_isa >= 860
    if constexpr (bulk_store<Segment>)
    {
      const segment part = where.parts[Segment];
      if (part.count != 0)
      {
        ::cuda::device::__bulk_store_unaligned(
          output<Segment>() + part.dest,
          stage.items + part.slot,
          static_cast<::cuda::std::uint32_t>(part.count * sizeof(item_t)),
          lane,
          lane == 0);
      }
    }
#  endif // __cccl_ptx_isa >= 860
  }

  //! @brief Stores the output segments of the packed tiles with bulk copies and frees their stages.
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void store(int lane)
  {
    for (ring_cursor at;; at.advance(num_stages))
    {
      stage_t& stage = stages[at.stage];
      stage.loaded.wait(at.parity);
      const int tile = stage.tile;
      if (tile >= tiles.tiles)
      {
        return;
      }
      stage.packed.wait(at.parity);
      if constexpr (any_bulk_store)
      {
        const auto where = derived().layout_of(
          tiles.first_item(tile), tiles.last_slot(tile) - tiles.first_slot(tile), stage.total, stage.prefix);
        // the compute warps wrote the segments
        ptx::fence_proxy_async(ptx::space_shared);
        bulk_store_segment<0>(lane, stage, where);
        if constexpr (num_segments > 1)
        {
          bulk_store_segment<1>(lane, stage, where);
        }
        if constexpr (num_segments > 2)
        {
          bulk_store_segment<2>(lane, stage, where);
        }
        ptx::cp_async_bulk_commit_group();
        ptx::cp_async_bulk_wait_group_read(ptx::n32_t<0>{});
        // the stores of every lane have read the stage
        __syncwarp();
      }
      if (lane == 0)
      {
        stage.empty.arrive();
      }
    }
  }

  //---------------------------------------------------------------------
  // The block
  //---------------------------------------------------------------------

  //! @brief Runs the role of a group of warps. Not a generic lambda, which NVRTC 13.0 takes for a host function.
  struct role_fn
  {
    agent_base& agent;

    template <class Group>
    _CCCL_DEVICE_API _CCCL_FORCEINLINE void operator()(Group group) const
    {
      if constexpr (group.static_rank(coop::parent_group) == 0)
      {
        agent.compute(group);
      }
      else if constexpr (group.static_rank(coop::parent_group) == 1)
      {
        agent.load(::cuda::gpu_thread.rank(group) % 32);
      }
      else if constexpr (group.static_rank(coop::parent_group) == 2)
      {
        agent.lookahead(::cuda::gpu_thread.rank(group) % 32);
      }
      else
      {
        agent.store(::cuda::gpu_thread.rank(group) % 32);
      }
    }
  };

  //! @brief Splits the warps of the block into the roles: `Sizes` are their numbers of warps.
  template <class Block, int... Sizes, int... Barriers>
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void
  run(const Block& block,
      ::cuda::std::integer_sequence<int, Sizes...> sizes,
      ::cuda::std::integer_sequence<int, Barriers...> barriers)
  {
    const coop::generic_group role{::cuda::warp, block, coop::group_as{sizes}, coop::interwarp_synchronizer{barriers}};
    role.dispatch(coop::by_group_rank, role_fn{*this});
  }

  //! @brief Processes tiles of the input until all of them are claimed.
  _CCCL_DEVICE_API _CCCL_FORCEINLINE void process()
  {
    const coop::this_block block{
      ::cuda::hierarchy{::cuda::gpu_thread, ::cuda::grid_dims(gridDim.x), ::cuda::block_dims<block_threads>()}};
    if (threadIdx.x < num_stages)
    {
      stage_t& stage = stages[threadIdx.x];
      stage.loaded.init(1);
      stage.prefixed.init(1);
      stage.packed.init(compute_warps * 32);
      stage.empty.init(1);
    }
    if (threadIdx.x == 0)
    {
      storage.claimed.init(1);
    }
    block.sync(coop::aligned);
    // The block synchronizer owns barrier zero
    if constexpr (bulk)
    {
      run(block,
          ::cuda::std::integer_sequence<int, compute_warps, 1, 1, 1>{},
          ::cuda::std::integer_sequence<int, 1, 2, 3, 4>{});
    }
    else
    {
      run(block,
          ::cuda::std::integer_sequence<int, compute_warps, 1, 1>{},
          ::cuda::std::integer_sequence<int, 1, 2, 3>{});
    }
  }
};
} // namespace detail::select::lookahead
#endif // _CUB_HAS_SELECT_LOOKAHEAD()

CUB_NAMESPACE_END
