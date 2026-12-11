#include "crypto/lwe.hpp"

#include "crypto/noise.hpp"
#include "crypto/ntru.hpp"

#include <stdexcept>

namespace dyadoche::crypto {

LweCiphertext lwe_encrypt(std::uint64_t message,
                          std::span<const std::uint64_t> secret,
                          const RlweContext& context, std::mt19937_64& random,
                          double sigma) {
  if (secret.empty()) throw std::invalid_argument("LWE secret is empty");
  const auto mask = context.modulus_mask();
  LweCiphertext out;
  out.a.resize(secret.size());
  out.b = message & mask;
  for (std::size_t i = 0; i < secret.size(); ++i) {
    out.a[i] = random() & mask;
    out.b = (out.b + out.a[i] * secret[i]) & mask;
  }
  out.b = (out.b +
           static_cast<std::uint64_t>(sample_discrete_gaussian(sigma, random))) &
          mask;
  return out;
}

std::uint64_t lwe_decrypt(const LweCiphertext& ciphertext,
                          std::span<const std::uint64_t> secret,
                          const RlweContext& context) {
  if (ciphertext.a.size() != secret.size()) {
    throw std::invalid_argument("LWE ciphertext has wrong dimension");
  }
  std::uint64_t phase = ciphertext.b;
  for (std::size_t i = 0; i < secret.size(); ++i) {
    phase -= ciphertext.a[i] * secret[i];
  }
  return phase & context.modulus_mask();
}

LweCiphertext extract_lwe_from_rlwe(const RlweCiphertext& ciphertext,
                                    const RlweContext& context) {
  const auto n = ciphertext.a.size();
  const auto mask = context.modulus_mask();
  LweCiphertext sample{Polynomial(n), ciphertext.b.front() & mask};
  sample.a.front() = ciphertext.a.front() & mask;
  for (std::size_t j = 1; j < n; ++j) {
    sample.a[j] = (0 - ciphertext.a[n - j]) & mask;
  }
  return sample;
}

std::vector<LweCiphertext> extract_lwe_batch_from_rlwe(
    std::span<const RlweCiphertext> ciphertexts, const RlweContext& context) {
  std::vector<LweCiphertext> out;
  out.reserve(ciphertexts.size());
  for (const auto& ct : ciphertexts) {
    out.push_back(extract_lwe_from_rlwe(ct, context));
  }
  return out;
}

LweCiphertext extract_lwe_from_ntru(const NtruCiphertext& ciphertext,
                                    const RlweContext& context) {
  const auto n = ciphertext.coefficients.size();
  const auto mask = context.modulus_mask();
  LweCiphertext sample{Polynomial(n), 0};
  sample.a[0] = (0 - ciphertext.coefficients[0]) & mask;
  for (std::size_t j = 1; j < n; ++j) {
    sample.a[j] = ciphertext.coefficients[n - j] & mask;
  }
  return sample;
}

std::vector<LweCiphertext> extract_lwe_batch_from_ntru(
    std::span<const NtruCiphertext> ciphertexts, const RlweContext& context) {
  std::vector<LweCiphertext> out;
  out.reserve(ciphertexts.size());
  for (const auto& ct : ciphertexts) {
    out.push_back(extract_lwe_from_ntru(ct, context));
  }
  return out;
}

}  // namespace dyadoche::crypto
