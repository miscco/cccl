// SPDX-FileCopyrightText: Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3

#pragma once

#include <cuda/__cccl_config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cub/detail/policy_selector_concept.cuh>
#include <cub/device/dispatch/tuning/tuning_select_lookahead.cuh>
#include <cub/util_namespace.cuh>

#include <cuda/__device/compute_capability.h>
#include <cuda/std/__host_stdlib/iosfwd>

CUB_NAMESPACE_BEGIN

//! The algorithm used by the three-way partition policy.
enum class ThreeWayPartitionAlgorithm
{
  lookahead
};

#if _CCCL_HOSTED()
namespace detail
{
[[nodiscard]] _CCCL_HOST_DEVICE_API constexpr const char* to_string(ThreeWayPartitionAlgorithm algo) noexcept
{
  switch (algo)
  {
    case ThreeWayPartitionAlgorithm::lookahead:
      return "ThreeWayPartitionAlgorithm::lookahead";
  }
  return "<unknown ThreeWayPartitionAlgorithm>";
}
} // namespace detail

template <class CharT, class Traits>
_CCCL_HOST_API ::std::basic_ostream<CharT, Traits>&
operator<<(::std::basic_ostream<CharT, Traits>& os, ThreeWayPartitionAlgorithm algo)
{
  return os << _CUB::detail::to_string(algo);
}
#endif // _CCCL_HOSTED()

//! The tuning policy for the three-way partition algorithms in @ref DevicePartition.
struct ThreeWayPartitionPolicy
{
  ThreeWayPartitionAlgorithm algorithm; //!< The three-way partition algorithm to use
  SelectLookaheadPolicy lookahead; //!< The policy for the lookahead algorithm

  [[nodiscard]] _CCCL_HOST_DEVICE_API friend constexpr bool
  operator==(const ThreeWayPartitionPolicy& lhs, const ThreeWayPartitionPolicy& rhs) noexcept
  {
    return lhs.algorithm == rhs.algorithm && lhs.lookahead == rhs.lookahead;
  }

  [[nodiscard]] _CCCL_HOST_DEVICE_API friend constexpr bool
  operator!=(const ThreeWayPartitionPolicy& lhs, const ThreeWayPartitionPolicy& rhs) noexcept
  {
    return !(lhs == rhs);
  }

#if _CCCL_HOSTED()
  template <class CharT, class Traits>
  _CCCL_HOST_API friend ::std::basic_ostream<CharT, Traits>&
  operator<<(::std::basic_ostream<CharT, Traits>& os, const ThreeWayPartitionPolicy& p)
  {
    return os << "ThreeWayPartitionPolicy { .algorithm = " << p.algorithm << ", .lookahead = " << p.lookahead << " }";
  }
#endif // _CCCL_HOSTED()
};

namespace detail::three_way_partition
{
#if _CCCL_HAS_CONCEPTS()
template <typename T>
concept three_way_partition_policy_selector = policy_selector<T, ThreeWayPartitionPolicy>;
#endif // _CCCL_HAS_CONCEPTS()

//! @brief Selects the lookahead tuning of a three-way partition of items of `input_size` bytes.
struct lookahead_policy_selector
{
  int input_size;

  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr auto operator()(::cuda::compute_capability cc) const
    -> ThreeWayPartitionPolicy
  {
    ThreeWayPartitionPolicy policy{};
    policy.algorithm = ThreeWayPartitionAlgorithm::lookahead;
    policy.lookahead = _CUB::detail::select::lookahead_policy(cc, input_size);
    return policy;
  }
};

#if _CCCL_HAS_CONCEPTS()
static_assert(three_way_partition_policy_selector<lookahead_policy_selector>);
#endif // _CCCL_HAS_CONCEPTS()

//! @brief Selects the lookahead tuning of a three-way partition of items of type `InputT`.
template <typename InputT>
struct lookahead_policy_selector_from_types
{
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr auto operator()(::cuda::compute_capability cc) const
    -> ThreeWayPartitionPolicy
  {
    return lookahead_policy_selector{int{sizeof(InputT)}}(cc);
  }
};
} // namespace detail::three_way_partition

CUB_NAMESPACE_END
