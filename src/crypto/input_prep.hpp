#pragma once

#include "crypto/fast_kernels.hpp"
#include "crypto/lwe.hpp"

#include <cstddef>
#include <cstdint>
#include <random>
#include <span>
#include <vector>

namespace dyadoche::crypto {

struct PackedMaskBody {
  Polynomial mask;
  Polynomial body;
};

struct UnifiedInputKeys {
  std::size_t source_degree = 0;
  std::size_t packing_degree = 0;
  std::size_t input_degree = 0;
  Gadget ring_switch_gadget;
  Gadget packing_gadget;
  Gadget subring_ks_gadget;
  std::vector<FastRlevCache> ring_switch_blocks;
  std::vector<FastRlevCache> revtrace_atk;
  std::vector<FastRlevCache> subring_ks_blocks;

  [[nodiscard]] std::size_t ring_switch_bytes() const noexcept {
    std::size_t total = 0;
    for (const auto& k : ring_switch_blocks) total += k.byte_size();
    return total;
  }
  [[nodiscard]] std::size_t revtrace_bytes() const noexcept {
    std::size_t total = 0;
    for (const auto& k : revtrace_atk) total += k.byte_size();
    return total;
  }
  [[nodiscard]] std::size_t subring_ks_bytes() const noexcept {
    std::size_t total = 0;
    for (const auto& k : subring_ks_blocks) total += k.byte_size();
    return total;
  }
  [[nodiscard]] std::size_t total_bytes() const noexcept {
    return ring_switch_bytes() + revtrace_bytes() + subring_ks_bytes();
  }
};

struct UnifiedInputTimings {
  double ring_switch_seconds = 0.0;
  double packing_seconds = 0.0;
  double subring_ks_seconds = 0.0;
  double modswitch_seconds = 0.0;

  [[nodiscard]] double total_seconds() const noexcept {
    return ring_switch_seconds + packing_seconds + subring_ks_seconds +
           modswitch_seconds;
  }
};

// Unified three-ring Q=2^64 input preparation keys:
//   LWE(input_secret, dim=N) --RingSwitch--> LWE(packing_key, dim=n_pack)
//   --RevTrace--> RLWE(packing_key, deg=n_pack)
//   --SubringKS--> RLWE(first_key, deg=n)
[[nodiscard]] UnifiedInputKeys unified_input_keygen(
    std::span<const std::uint64_t> input_secret,
    const RlweSecretKey& packing_key, const RlweSecretKey& first_key,
    Gadget rs_gadget, Gadget pack_gadget, Gadget subks_gadget,
    double pack_sigma, double subks_sigma, RlweContext& pack_context,
    RlweContext& first_context, std::mt19937_64& random);

[[nodiscard]] RlweCiphertext prepare_unified_input(
    std::span<const LweCiphertext> inputs, const UnifiedInputKeys& keys,
    const RlweContext& pack_context, const RlweContext& first_context,
    UnifiedInputTimings* timings = nullptr);

// Modulus switch from Q = 2^source_bits to 2N = 2^phase_bits with binary mean
// compensation:
//   mean_numerator = h    for fixed-weight binary key of weight h
//   mean_numerator = n/2  for uniform binary key U({0,1}^n) (mu = 1/2)
//   mean_numerator = 0    for zero-mean (e.g. uniform ternary) key
[[nodiscard]] PackedMaskBody modulus_switch_packed(
    const RlweCiphertext& packed, std::uint32_t source_bits,
    std::uint32_t phase_bits, std::size_t mean_numerator);

// Helper to build centered LUT windows on X^N + 1.
void set_lut_window(std::span<std::uint64_t> polynomial, std::uint64_t message,
                    std::int64_t step, std::uint64_t value);

}  // namespace dyadoche::crypto
