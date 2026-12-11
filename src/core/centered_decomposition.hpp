#pragma once

#include "core/types.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace dyadoche::math {

struct CenteredDecompositionParameters {
  std::uint32_t modulus_bits = 64;
  std::uint32_t levels = 0;
  std::uint32_t base_bits = 0;

  [[nodiscard]] std::uint32_t ignored_bits() const;
  void validate() const;
};

// GSW gadget decomposition (digit-major, most-significant first, weights
// 2^(modulus_bits - (j+1)*base_bits), digits in [-B/2, B/2)).
void decompose_centered_gadget_64(
    std::span<SignedDigit64> out, std::span<const Torus64> in,
    CenteredDecompositionParameters parameters);

[[nodiscard]] std::vector<SignedDigit64> decompose_centered_gadget_64(
    std::span<const Torus64> in, CenteredDecompositionParameters parameters);

}  // namespace dyadoche::math
