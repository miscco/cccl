// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include <cub/device/dispatch/tuning/tuning_select_lookahead.cuh>

#include <cuda/__device/compute_capability.h>

#include <nvbench_helper.cuh>

// Combine dependent settings so the tuner never explores prefetch for direct copies. Keep the architecture's
// locality settings for counter claims.
template <class T, class DefaultSelector>
struct lookahead_bench_selector
{
  [[nodiscard]] _CCCL_HOST_DEVICE_API static constexpr auto candidate(cuda::compute_capability cc)
  {
    auto policy     = DefaultSelector{}(cc);
    auto& p         = policy.lookahead;
    p.compute_warps = TUNE_COMPUTE_WARPS;
    // As in the default tuning, only tiles that bulk copies move have more than the items of one row per thread
    p.items_per_thread = cub::detail::select::lookahead_items_per_thread(
      TUNE_NOMINAL_ITEMS_PER_THREAD,
      sizeof(T),
      TUNE_TRANSPORT > 4 ? cub::detail::select::lookahead_max_rows * cub::detail::select::lookahead_max_row_items
                         : cub::detail::select::lookahead_max_row_items);
    p.rows              = TUNE_ROWS;
    p.stages            = TUNE_STAGES;
    p.min_blocks_per_sm = TUNE_MIN_BLOCKS_PER_SM;
    if (p.rows == 0)
    {
      p.rows = cub::detail::select::lookahead_fewest_rows(p.items_per_thread, sizeof(T));
    }
    p.lookahead_items_per_thread = TUNE_LOOKAHEAD_ITEMS_PER_THREAD;
    p.copy                       = TUNE_TRANSPORT == 0 ? cub::SelectLookaheadCopy::direct
                                 : TUNE_TRANSPORT <= 4 ? cub::SelectLookaheadCopy::vectorized
                                                       : cub::SelectLookaheadCopy::bulk;
    p.l2_prefetch_claimed        = TUNE_TRANSPORT == 2 || TUNE_TRANSPORT == 4;
    p.evict_first                = TUNE_TRANSPORT == 3 || TUNE_TRANSPORT == 4;
    p.l2_prefetch_bytes          = TUNE_TRANSPORT == 6 ? 16 * 1024 : TUNE_TRANSPORT == 7 ? 64 * 1024 : 0;
    p.claim                      = TUNE_SCHEDULE == 2 ? cub::SelectLookaheadClaim::fixed_stride
                                 : TUNE_SCHEDULE == 1 ? cub::SelectLookaheadClaim::launch_control
                                                      : cub::SelectLookaheadClaim::counter;
    return policy;
  }

  [[nodiscard]] _CCCL_HOST_DEVICE_API static constexpr bool fits(cub::SelectLookaheadPolicy p)
  {
    constexpr bool stageable = cub::detail::select::can_stage_v<T>;
    return cub::detail::select::lookahead_valid_shape(p)
        && cub::detail::select::lookahead_row_items(p, sizeof(T), alignof(T), stageable)
               % cub::detail::select::lookahead_vector_items(p, sizeof(T), alignof(T), stageable)
             == 0
        && cub::detail::select::lookahead_header_bytes
               + cub::detail::select::lookahead_stage_bytes(p, sizeof(T), alignof(T), stageable)
             <= 48 * 1024;
  }

  // An unsupported candidate must still compile in every pass of a multi-architecture build.
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr auto operator()(cuda::compute_capability cc) const
  {
    auto policy = candidate(cc);
    return fits(policy.lookahead) ? policy : DefaultSelector{}(cc);
  }

  static bool skip(nvbench::state& state)
  {
    const cuda::compute_capability cc{state.get_device().value().get_sm_version() / 10};
    const auto p = candidate(cc).lookahead;
    if (!fits(p) || !cub::detail::select::lookahead_supported(p, cc))
    {
      state.skip("Unsupported copy, scheduler, vector width or stage size");
      return true;
    }
    return false;
  }
};
