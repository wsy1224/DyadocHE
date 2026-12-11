#pragma once

#include "crypto/rlwe.hpp"

#include <cstdint>
#include <random>
#include <span>
#include <vector>

namespace dyadoche::crypto {

struct Gadget {
  std::uint32_t levels = 0;
  std::uint32_t base_bits = 0;

  // Paper convention: (log2_B, L) -> Gadget{.levels = L, .base_bits = log2_B}.
  [[nodiscard]] static constexpr Gadget from_base_levels(
      std::uint32_t log2_B, std::uint32_t L) noexcept {
    return Gadget{L, log2_B};
  }

  friend constexpr bool operator==(const Gadget&, const Gadget&) = default;
};

struct RlevCiphertext {
  Gadget gadget;
  std::vector<RlweCiphertext> samples;
};

struct RgswCiphertext {
  Gadget gadget;
  RlevCiphertext negative_secret_message;
  RlevCiphertext message;
};

struct BlindRotationGroup {
  std::uint64_t odd_weight = 1;
  std::vector<std::size_t> control_indices;
  std::uint64_t automorphism = 1;
};

struct BlindRotationPlan {
  std::uint64_t exponent_modulus = 0;
  std::uint64_t initial_automorphism = 1;
  std::vector<BlindRotationGroup> groups;
};

[[nodiscard]] BlindRotationPlan make_blind_rotation_plan(
    std::span<const std::uint64_t> weights, std::size_t ring_degree);

[[nodiscard]] RlevCiphertext rlev_encrypt(
    std::span<const std::uint64_t> message, Gadget gadget,
    const RlweSecretKey& key, RlweContext& context, std::mt19937_64& random,
    double sigma);

[[nodiscard]] RgswCiphertext rgsw_encrypt(
    std::span<const std::uint64_t> message, Gadget gadget,
    const RlweSecretKey& key, RlweContext& context, std::mt19937_64& random,
    double sigma);

[[nodiscard]] RlevCiphertext trivial_rlev(Gadget gadget,
                                          const RlweContext& context);

[[nodiscard]] RlevCiphertext automorphism_keygen(
    std::uint64_t exponent, const RlweSecretKey& key, Gadget gadget,
    RlweContext& context, std::mt19937_64& random, double sigma);

[[nodiscard]] RlweCiphertext polynomial_gadget_product(
    std::span<const std::uint64_t> polynomial, const RlevCiphertext& rlev,
    RlweContext& context);

[[nodiscard]] RlweCiphertext external_product(
    const RlweCiphertext& ciphertext, const RgswCiphertext& rgsw,
    RlweContext& context);

[[nodiscard]] RgswCiphertext rlev_scheme_switch(
    const RlevCiphertext& input, const RlevCiphertext& relinearization_key,
    RlweContext& context);

}  // namespace dyadoche::crypto
