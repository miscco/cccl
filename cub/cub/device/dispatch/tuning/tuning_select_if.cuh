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

//! The selection algorithm used by @ref cub::DeviceSelect "DeviceSelect"
enum class SelectAlgorithm
{
  lookahead
};

#if _CCCL_HOSTED()
namespace detail
{
[[nodiscard]] _CCCL_HOST_DEVICE_API constexpr const char* to_string(SelectAlgorithm algo) noexcept
{
  switch (algo)
  {
    case SelectAlgorithm::lookahead:
      return "SelectAlgorithm::lookahead";
  }
  return "<unknown SelectAlgorithm>";
}
} // namespace detail

template <class CharT, class Traits>
_CCCL_HOST_API ::std::basic_ostream<CharT, Traits>&
operator<<(::std::basic_ostream<CharT, Traits>& os, SelectAlgorithm algo)
{
  return os << _CUB::detail::to_string(algo);
}
#endif // _CCCL_HOSTED()

//! The tuning policy for all non-ByKey algorithms in @ref DeviceSelect
struct SelectPolicy
{
  SelectAlgorithm algorithm; //!< The select algorithm to use
  SelectLookaheadPolicy lookahead; //!< The policy for the lookahead algorithm

  [[nodiscard]] _CCCL_HOST_DEVICE_API friend constexpr bool
  operator==(const SelectPolicy& lhs, const SelectPolicy& rhs) noexcept
  {
    return lhs.algorithm == rhs.algorithm && lhs.lookahead == rhs.lookahead;
  }

  [[nodiscard]] _CCCL_HOST_DEVICE_API friend constexpr bool
  operator!=(const SelectPolicy& lhs, const SelectPolicy& rhs) noexcept
  {
    return !(lhs == rhs);
  }

#if _CCCL_HOSTED()
  template <class CharT, class Traits>
  _CCCL_HOST_API friend ::std::basic_ostream<CharT, Traits>&
  operator<<(::std::basic_ostream<CharT, Traits>& os, const SelectPolicy& p)
  {
    return os << "SelectPolicy { .algorithm = " << p.algorithm << ", .lookahead = " << p.lookahead << " }";
  }
#endif // _CCCL_HOSTED()
};

//! The algorithm used by the partition policy.
enum class PartitionAlgorithm
{
  lookahead
};

#if _CCCL_HOSTED()
namespace detail
{
[[nodiscard]] _CCCL_HOST_DEVICE_API constexpr const char* to_string(PartitionAlgorithm algo) noexcept
{
  switch (algo)
  {
    case PartitionAlgorithm::lookahead:
      return "PartitionAlgorithm::lookahead";
  }
  return "<unknown PartitionAlgorithm>";
}
} // namespace detail

template <class CharT, class Traits>
_CCCL_HOST_API ::std::basic_ostream<CharT, Traits>&
operator<<(::std::basic_ostream<CharT, Traits>& os, PartitionAlgorithm algo)
{
  return os << _CUB::detail::to_string(algo);
}
#endif // _CCCL_HOSTED()

//! The tuning policy for all non-three-way algorithms of @ref DevicePartition
struct PartitionPolicy
{
  PartitionAlgorithm algorithm; //!< The partition algorithm to use
  SelectLookaheadPolicy lookahead; //!< The policy for the lookahead algorithm

  [[nodiscard]] _CCCL_HOST_DEVICE_API friend constexpr bool
  operator==(const PartitionPolicy& lhs, const PartitionPolicy& rhs) noexcept
  {
    return lhs.algorithm == rhs.algorithm && lhs.lookahead == rhs.lookahead;
  }

  [[nodiscard]] _CCCL_HOST_DEVICE_API friend constexpr bool
  operator!=(const PartitionPolicy& lhs, const PartitionPolicy& rhs) noexcept
  {
    return !(lhs == rhs);
  }

#if _CCCL_HOSTED()
  template <class CharT, class Traits>
  _CCCL_HOST_API friend ::std::basic_ostream<CharT, Traits>&
  operator<<(::std::basic_ostream<CharT, Traits>& os, const PartitionPolicy& p)
  {
    return os << "PartitionPolicy { .algorithm = " << p.algorithm << ", .lookahead = " << p.lookahead << " }";
  }
#endif // _CCCL_HOSTED()
};

namespace detail::select
{
#if _CCCL_HAS_CONCEPTS()
template <typename T>
concept select_if_policy_selector = policy_selector<T, SelectPolicy>;

template <typename T>
concept partition_policy_selector = policy_selector<T, PartitionPolicy>;
#endif // _CCCL_HAS_CONCEPTS()

//! @brief Selects the lookahead tuning of a select of items of `input_size` bytes.
struct lookahead_policy_selector
{
  int input_size;

  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr auto operator()(::cuda::compute_capability cc) const -> SelectPolicy
  {
    SelectPolicy policy{};
    policy.algorithm = SelectAlgorithm::lookahead;
    policy.lookahead = _CUB::detail::select::lookahead_policy(cc, input_size);
    return policy;
  }
};

#if _CCCL_HAS_CONCEPTS()
static_assert(select_if_policy_selector<lookahead_policy_selector>);
#endif // _CCCL_HAS_CONCEPTS()

//! @brief Selects the lookahead tuning of a select of items of type `InputT`.
template <typename InputT>
struct lookahead_policy_selector_from_types
{
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr auto operator()(::cuda::compute_capability cc) const -> SelectPolicy
  {
    return lookahead_policy_selector{int{sizeof(InputT)}}(cc);
  }
};

//! @brief Selects the lookahead tuning of a partition of items of `input_size` bytes.
struct partition_lookahead_policy_selector
{
  int input_size;

  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr auto operator()(::cuda::compute_capability cc) const -> PartitionPolicy
  {
    PartitionPolicy policy{};
    policy.algorithm = PartitionAlgorithm::lookahead;
    policy.lookahead = _CUB::detail::select::lookahead_policy(cc, input_size);
    return policy;
  }
};

#if _CCCL_HAS_CONCEPTS()
static_assert(partition_policy_selector<partition_lookahead_policy_selector>);
#endif // _CCCL_HAS_CONCEPTS()

//! @brief Selects the lookahead tuning of a partition of items of type `InputT`.
template <typename InputT>
struct partition_lookahead_policy_selector_from_types
{
  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr auto operator()(::cuda::compute_capability cc) const -> PartitionPolicy
  {
    return partition_lookahead_policy_selector{int{sizeof(InputT)}}(cc);
  }
};
} // namespace detail::select

CUB_NAMESPACE_END
