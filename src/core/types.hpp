#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace dyadoche {

// Native 64-bit torus coefficients (unsigned wrap-around mod 2^64).
using Torus64 = std::uint64_t;

// Centered decomposition digits stored in two's-complement bit pattern.
using SignedDigit64 = std::uint64_t;

using Polynomial = std::vector<std::uint64_t>;

// Reusable scratch storage that grows on demand.
template <typename T>
class ScratchBuffer {
 public:
  [[nodiscard]] std::span<T> acquire(std::size_t count) {
    if (storage_.size() < count) storage_.resize(count);
    return std::span<T>(storage_.data(), count);
  }

 private:
  std::vector<T> storage_;
};

}  // namespace dyadoche
