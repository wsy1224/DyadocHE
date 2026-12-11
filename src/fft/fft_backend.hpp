#pragma once

#include "core/types.hpp"

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <span>
#include <vector>

namespace dyadoche::fft {

struct FftProductPolicy {
  enum class Kind {
    Split,
    Single64Round,
  };

  Kind kind = Kind::Single64Round;
  std::uint32_t low_limb_bits = 0;

  [[nodiscard]] static constexpr FftProductPolicy split(
      std::uint32_t low_bits = 40) {
    return FftProductPolicy{Kind::Split, low_bits};
  }

  [[nodiscard]] static constexpr FftProductPolicy single64_round() {
    return FftProductPolicy{Kind::Single64Round, 0};
  }

  [[nodiscard]] static constexpr FftProductPolicy from_low_bits(
      std::uint32_t low_bits) {
    return low_bits == 0 ? single64_round() : split(low_bits);
  }

  [[nodiscard]] constexpr bool is_split() const { return kind == Kind::Split; }
  [[nodiscard]] constexpr bool is_single64_round() const {
    return kind == Kind::Single64Round;
  }

  [[nodiscard]] constexpr bool valid() const {
    if (is_single64_round()) return low_limb_bits == 0;
    if (is_split()) return low_limb_bits >= 11 && low_limb_bits <= 53;
    return false;
  }

  [[nodiscard]] constexpr std::uint32_t limb_count() const {
    return is_split() ? 2 : 1;
  }

  [[nodiscard]] constexpr std::uint32_t high_limb_bits() const {
    return 64 - low_limb_bits;
  }

  friend constexpr bool operator==(const FftProductPolicy&,
                                   const FftProductPolicy&) = default;
};

struct SplitLimb {
  std::uint32_t offset = 0;
  std::uint32_t bits = 0;
};

class SplitPlan {
 public:
  [[nodiscard]] static SplitPlan from_widths(
      std::initializer_list<std::uint32_t> widths);
  [[nodiscard]] std::span<const SplitLimb> limbs() const { return limbs_; }

 private:
  std::vector<SplitLimb> limbs_;
};

namespace detail {

// Round-to-nearest-even and exact IEEE-754 modulo-2^64 decode.
void recover_torus_from_doubles(std::span<Torus64> coefficients,
                                std::span<const double> values,
                                std::uint32_t output_shift, bool add);

}  // namespace detail

class SpqliosBackend {
 public:
  explicit SpqliosBackend(std::size_t degree);
  ~SpqliosBackend();

  SpqliosBackend(const SpqliosBackend&) = delete;
  SpqliosBackend& operator=(const SpqliosBackend&) = delete;
  SpqliosBackend(SpqliosBackend&&) = delete;
  SpqliosBackend& operator=(SpqliosBackend&&) = delete;

  [[nodiscard]] std::size_t degree() const { return degree_; }
  [[nodiscard]] std::size_t spectrum_size() const { return degree_; }

  void forward_signed(std::span<double> spectrum,
                      std::span<const SignedDigit64> coefficients);
  [[nodiscard]] std::span<const double> forward_signed_view(
      std::span<const SignedDigit64> coefficients);
  [[nodiscard]] std::span<double> inverse_workspace();

  void multiply(std::span<double> output, std::span<const double> lhs,
                std::span<const double> rhs) const;
  void multiply_add(std::span<double> accumulator, std::span<const double> lhs,
                    std::span<const double> rhs) const;

  void inverse_add(std::span<Torus64> coefficients,
                   std::span<const double> spectrum,
                   std::uint32_t output_shift);
  void inverse_overwrite(std::span<Torus64> coefficients,
                         std::span<const double> spectrum,
                         std::uint32_t output_shift);
  void inverse_add_prescaled(std::span<Torus64> coefficients,
                             std::span<const double> spectrum,
                             std::uint32_t output_shift);
  void inverse_workspace_overwrite(std::span<Torus64> coefficients,
                                   std::uint32_t output_shift);
  void inverse_workspace_overwrite_prescaled(std::span<Torus64> coefficients,
                                             std::uint32_t output_shift);

 private:
  std::size_t degree_ = 0;
  void* forward_table_ = nullptr;
  void* inverse_table_ = nullptr;
  double* forward_buffer_ = nullptr;
  double* inverse_buffer_ = nullptr;

  template <bool Add>
  void multiply_impl(std::span<double> accumulator, std::span<const double> lhs,
                     std::span<const double> rhs) const;
  void inverse_recover(std::span<Torus64> coefficients,
                       std::span<const double> spectrum,
                       std::uint32_t output_shift, bool add);
  void transform_inverse_buffer(std::span<Torus64> coefficients,
                                std::uint32_t output_shift, bool add);
};

}  // namespace dyadoche::fft
