#pragma once

#include "crypto/rlwe.hpp"

#include <cstdint>
#include <random>
#include <span>
#include <vector>

namespace dyadoche::crypto {

struct NtruCiphertext;

struct LweCiphertext {
  Polynomial a;
  std::uint64_t b = 0;
};

[[nodiscard]] LweCiphertext lwe_encrypt(std::uint64_t message,
                                        std::span<const std::uint64_t> secret,
                                        const RlweContext& context,
                                        std::mt19937_64& random, double sigma);

[[nodiscard]] std::uint64_t lwe_decrypt(const LweCiphertext& ciphertext,
                                        std::span<const std::uint64_t> secret,
                                        const RlweContext& context);

[[nodiscard]] LweCiphertext extract_lwe_from_rlwe(
    const RlweCiphertext& ciphertext, const RlweContext& context);

[[nodiscard]] std::vector<LweCiphertext> extract_lwe_batch_from_rlwe(
    std::span<const RlweCiphertext> ciphertexts, const RlweContext& context);

// Extracts an LWE ciphertext (a, b) under secret f such that
// b - <a, f> == (c * f)_0 mod Q.
[[nodiscard]] LweCiphertext extract_lwe_from_ntru(
    const NtruCiphertext& ciphertext, const RlweContext& context);

[[nodiscard]] std::vector<LweCiphertext> extract_lwe_batch_from_ntru(
    std::span<const NtruCiphertext> ciphertexts, const RlweContext& context);

}  // namespace dyadoche::crypto
