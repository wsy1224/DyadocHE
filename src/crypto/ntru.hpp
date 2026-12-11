#pragma once

#include "crypto/rgsw.hpp"

#include <random>
#include <span>
#include <vector>

namespace dyadoche::crypto {

// C = (e + m) / f in Z_q[X]/(X^N+1).
struct NtruCiphertext {
  Polynomial coefficients;
};

struct NtruSecretKey {
  Polynomial coefficients;
  Polynomial inverse;
};

struct NlevCiphertext {
  Gadget gadget;
  std::vector<NtruCiphertext> samples;
};

using NgswCiphertext = NlevCiphertext;

// Samples f coefficient-wise from the rounded discrete Gaussian with parity
// rejection sampling until f(1) == 1 mod 2 (exact invertibility over
// Z_{2^q}[X]/(X^N+1) for power-of-two N), then Hensel-lifts f^{-1} mod 2^q.
[[nodiscard]] NtruSecretKey ntru_gaussian_keygen(const RlweContext& context,
                                                 double sigma,
                                                 std::mt19937_64& random);

[[nodiscard]] NtruSecretKey ntru_balanced_ternary_keygen(
    const RlweContext& context, std::size_t positive_weight,
    std::size_t negative_weight, std::mt19937_64& random);

[[nodiscard]] NtruCiphertext ntru_encrypt(
    std::span<const std::uint64_t> message, const NtruSecretKey& key,
    RlweContext& context, std::mt19937_64& random, double sigma);

[[nodiscard]] Polynomial ntru_decrypt(const NtruCiphertext& ciphertext,
                                      const NtruSecretKey& key,
                                      RlweContext& context);

// NLEV_f(mu) = (NTRU_f(v_l * mu))_l and NGSW_f(mu) = NLEV_f(f * mu).
[[nodiscard]] NlevCiphertext nlev_encrypt(
    std::span<const std::uint64_t> message, Gadget gadget,
    const NtruSecretKey& key, RlweContext& context, std::mt19937_64& random,
    double sigma);

[[nodiscard]] NgswCiphertext ngsw_encrypt(
    std::span<const std::uint64_t> message, Gadget gadget,
    const NtruSecretKey& key, RlweContext& context, std::mt19937_64& random,
    double sigma);

[[nodiscard]] NlevCiphertext ntru_automorphism_keygen(
    std::uint64_t exponent, const NtruSecretKey& key, Gadget gadget,
    RlweContext& context, std::mt19937_64& random, double sigma);

// Reference (un-cached) NTRU gadget / external products for testing.
[[nodiscard]] NtruCiphertext ntru_gadget_product(
    std::span<const std::uint64_t> polynomial, const NlevCiphertext& nlev,
    RlweContext& context);

[[nodiscard]] NtruCiphertext ntru_external_product(
    const NtruCiphertext& ciphertext, const NgswCiphertext& ngsw,
    RlweContext& context);

}  // namespace dyadoche::crypto
