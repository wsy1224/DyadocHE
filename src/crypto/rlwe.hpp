#pragma once

#include "core/types.hpp"
#include "fft/fft_backend.hpp"

#include <cstddef>
#include <cstdint>
#include <random>
#include <span>
#include <string_view>

namespace dyadoche::crypto {

enum class SecretDistKind {
  FixedBinary,
  UniformBinary,
  UniformTernary,
  Gaussian,
};

[[nodiscard]] std::string_view secret_dist_name(SecretDistKind kind);
[[nodiscard]] SecretDistKind parse_secret_dist(std::string_view name);

struct RlweCiphertext {
  Polynomial a;
  Polynomial b;
};

struct RlweSecretKey {
  Polynomial coefficients;
};

class RlweContext {
 public:
  RlweContext(std::size_t degree, std::uint32_t modulus_bits);

  [[nodiscard]] std::size_t degree() const { return degree_; }
  [[nodiscard]] std::uint32_t modulus_bits() const { return modulus_bits_; }
  [[nodiscard]] std::uint64_t modulus_mask() const { return modulus_mask_; }

  [[nodiscard]] Polynomial multiply(std::span<const std::uint64_t> lhs,
                                    std::span<const std::uint64_t> rhs);
  [[nodiscard]] Polynomial multiply_split_unsigned(
      std::span<const std::uint64_t> full,
      std::span<const std::uint64_t> small,
      const fft::SplitPlan& plan = fft::SplitPlan::from_widths({38, 26}));

  void add_inplace(Polynomial& lhs, std::span<const std::uint64_t> rhs) const;
  void sub_inplace(Polynomial& lhs, std::span<const std::uint64_t> rhs) const;
  [[nodiscard]] Polynomial scale(std::span<const std::uint64_t> value,
                                 std::uint64_t scalar) const;

  void forward_signed_fft(std::span<double> spectrum,
                          std::span<const std::uint64_t> coefficients);
  [[nodiscard]] std::span<const double> forward_signed_fft_view(
      std::span<const std::uint64_t> coefficients);
  void forward_centered_fft(std::span<double> spectrum,
                            std::span<const std::uint64_t> coefficients);
  void forward_unsigned_limb_fft(std::span<double> spectrum,
                                 std::span<const std::uint64_t> coefficients,
                                 std::uint32_t offset, std::uint32_t bits);
  void spectrum_multiply(std::span<double> output, std::span<const double> lhs,
                         std::span<const double> rhs) const;
  void spectrum_multiply_add(std::span<double> accumulator,
                             std::span<const double> lhs,
                             std::span<const double> rhs) const;
  void inverse_fft_add(std::span<std::uint64_t> coefficients,
                       std::span<const double> spectrum,
                       std::uint32_t output_shift);
  void inverse_fft_overwrite(std::span<std::uint64_t> coefficients,
                             std::span<const double> spectrum,
                             std::uint32_t output_shift);
  [[nodiscard]] std::span<double> inverse_fft_workspace();
  void inverse_fft_add_prescaled(std::span<std::uint64_t> coefficients,
                                 std::span<const double> spectrum,
                                 std::uint32_t output_shift);
  void inverse_fft_workspace_overwrite_prescaled(
      std::span<std::uint64_t> coefficients, std::uint32_t output_shift);

 private:
  [[nodiscard]] std::int64_t centered(std::uint64_t value) const;

  std::size_t degree_ = 0;
  std::uint32_t modulus_bits_ = 0;
  std::uint64_t modulus_mask_ = 0;
  fft::SpqliosBackend fft_;
};

// Secret key samplers
[[nodiscard]] RlweSecretKey rlwe_uniform_binary_keygen(
    const RlweContext& context, std::mt19937_64& random);
[[nodiscard]] RlweSecretKey rlwe_fixed_binary_keygen(
    const RlweContext& context, std::size_t hamming_weight,
    std::mt19937_64& random);
[[nodiscard]] RlweSecretKey rlwe_uniform_ternary_keygen(
    const RlweContext& context, std::mt19937_64& random);
[[nodiscard]] RlweSecretKey rlwe_balanced_ternary_keygen(
    const RlweContext& context, std::size_t positive_weight,
    std::size_t negative_weight, std::mt19937_64& random);

[[nodiscard]] RlweSecretKey sample_rlwe_secret(
    SecretDistKind kind, std::size_t hamming_weight,
    const RlweContext& context, std::mt19937_64& random);

// Encryption / decryption / addition
[[nodiscard]] RlweCiphertext rlwe_encrypt(
    std::span<const std::uint64_t> message, const RlweSecretKey& key,
    RlweContext& context, std::mt19937_64& random, double sigma);
[[nodiscard]] Polynomial rlwe_decrypt(const RlweCiphertext& ciphertext,
                                      const RlweSecretKey& key,
                                      RlweContext& context);
void rlwe_add_inplace(RlweCiphertext& lhs, const RlweCiphertext& rhs,
                      const RlweContext& context);

// Negacyclic monomial multiplication X^shift * poly mod (X^N+1)
void rotate_polynomial_to(std::span<std::uint64_t> output,
                          std::span<const std::uint64_t> input,
                          std::uint64_t shift, const RlweContext& context);
[[nodiscard]] Polynomial rotate_polynomial(
    std::span<const std::uint64_t> input, std::uint64_t shift,
    const RlweContext& context);

// Negacyclic automorphism X -> X^exponent mod (X^N+1)
void automorphism_negacyclic_to(std::span<std::uint64_t> output,
                                std::span<const std::uint64_t> polynomial,
                                std::uint64_t exponent,
                                const RlweContext& context);
[[nodiscard]] Polynomial automorphism_negacyclic(
    std::span<const std::uint64_t> polynomial, std::uint64_t exponent,
    const RlweContext& context);

}  // namespace dyadoche::crypto
