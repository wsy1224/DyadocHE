#include "crypto/rlwe.hpp"

#include "crypto/noise.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <stdexcept>
#include <string>

namespace dyadoche::crypto {
namespace {

std::uint64_t modulus_mask_for_bits(std::uint32_t modulus_bits) {
  if (modulus_bits == 0 || modulus_bits > 64) {
    throw std::invalid_argument("RLWE modulus bits must be in [1,64]");
  }
  return modulus_bits == 64 ? ~std::uint64_t{0}
                            : (std::uint64_t{1} << modulus_bits) - 1;
}

}  // namespace

std::string_view secret_dist_name(SecretDistKind kind) {
  switch (kind) {
    case SecretDistKind::FixedBinary:
      return "fixed_binary";
    case SecretDistKind::UniformBinary:
      return "uniform_binary";
    case SecretDistKind::UniformTernary:
      return "uniform_ternary";
    case SecretDistKind::Gaussian:
      return "gaussian";
  }
  return "unknown";
}

SecretDistKind parse_secret_dist(std::string_view name) {
  if (name == "fixed" || name == "fixed_binary" || name == "fixed_bin128" ||
      name == "binary") {
    return SecretDistKind::FixedBinary;
  }
  if (name == "uniform_binary" || name == "dense" ||
      name == "dense_uniform_binary") {
    return SecretDistKind::UniformBinary;
  }
  if (name == "uniform_ternary" || name == "ternary") {
    return SecretDistKind::UniformTernary;
  }
  if (name == "gaussian") {
    return SecretDistKind::Gaussian;
  }
  throw std::invalid_argument("unknown secret distribution: " +
                              std::string(name));
}

RlweContext::RlweContext(std::size_t degree, std::uint32_t modulus_bits)
    : degree_(degree),
      modulus_bits_(modulus_bits),
      modulus_mask_(modulus_mask_for_bits(modulus_bits)),
      fft_(degree) {}

std::int64_t RlweContext::centered(std::uint64_t value) const {
  value &= modulus_mask_;
  if (modulus_bits_ == 64) return static_cast<std::int64_t>(value);
  const std::uint64_t sign = std::uint64_t{1} << (modulus_bits_ - 1);
  return static_cast<std::int64_t>((value ^ sign) - sign);
}

Polynomial RlweContext::multiply(std::span<const std::uint64_t> lhs,
                                 std::span<const std::uint64_t> rhs) {
  if (lhs.size() != degree_ || rhs.size() != degree_) {
    throw std::invalid_argument("RLWE polynomial has wrong degree");
  }
  Polynomial lhs_signed(degree_), rhs_signed(degree_);
  long double lhs_max = 0;
  long double rhs_max = 0;
  for (std::size_t i = 0; i < degree_; ++i) {
    const std::int64_t a = centered(lhs[i]);
    const std::int64_t b = centered(rhs[i]);
    lhs_signed[i] = static_cast<std::uint64_t>(a);
    rhs_signed[i] = static_cast<std::uint64_t>(b);
    lhs_max = std::max(lhs_max, std::fabs(static_cast<long double>(a)));
    rhs_max = std::max(rhs_max, std::fabs(static_cast<long double>(b)));
  }
  if (modulus_bits_ == 64 ||
      static_cast<long double>(degree_) * lhs_max * rhs_max >=
          std::ldexp(1.0L, 50)) {
    if (lhs_max <= rhs_max) return multiply_split_unsigned(rhs, lhs);
    return multiply_split_unsigned(lhs, rhs);
  }
  std::vector<double> lhs_fft(degree_), rhs_fft(degree_);
  std::vector<double> product_fft(degree_, 0.0);
  fft_.forward_signed(lhs_fft, lhs_signed);
  fft_.forward_signed(rhs_fft, rhs_signed);
  fft_.multiply_add(product_fft, lhs_fft, rhs_fft);
  Polynomial result(degree_, 0);
  fft_.inverse_add(result, product_fft, 0);
  for (auto& coefficient : result) coefficient &= modulus_mask_;
  return result;
}

Polynomial RlweContext::multiply_split_unsigned(
    std::span<const std::uint64_t> full, std::span<const std::uint64_t> small,
    const fft::SplitPlan& plan) {
  if (full.size() != degree_ || small.size() != degree_) {
    throw std::invalid_argument("RLWE polynomial has wrong degree");
  }
  Polynomial result(degree_, 0);
  std::vector<std::uint64_t> limb(degree_), small_signed(degree_);
  std::vector<double> limb_fft(degree_), small_fft(degree_);
  std::vector<double> product_fft(degree_);
  for (std::size_t i = 0; i < degree_; ++i) {
    small_signed[i] = static_cast<std::uint64_t>(centered(small[i]));
  }
  fft_.forward_signed(small_fft, small_signed);
  for (const auto split : plan.limbs()) {
    const std::uint64_t mask = split.bits == 64
                                   ? ~std::uint64_t{0}
                                   : (std::uint64_t{1} << split.bits) - 1;
    for (std::size_t i = 0; i < degree_; ++i) {
      limb[i] = (full[i] >> split.offset) & mask;
    }
    fft_.forward_signed(limb_fft, limb);
    std::fill(product_fft.begin(), product_fft.end(), 0.0);
    fft_.multiply_add(product_fft, limb_fft, small_fft);
    fft_.inverse_add(result, product_fft, split.offset);
  }
  for (auto& coefficient : result) coefficient &= modulus_mask_;
  return result;
}

void RlweContext::forward_signed_fft(
    std::span<double> spectrum, std::span<const std::uint64_t> coefficients) {
  fft_.forward_signed(spectrum, coefficients);
}

std::span<const double> RlweContext::forward_signed_fft_view(
    std::span<const std::uint64_t> coefficients) {
  return fft_.forward_signed_view(coefficients);
}

void RlweContext::forward_centered_fft(
    std::span<double> spectrum, std::span<const std::uint64_t> coefficients) {
  if (coefficients.size() != degree_ || spectrum.size() != degree_) {
    throw std::invalid_argument("centered FFT polynomial has wrong degree");
  }
  thread_local Polynomial signed_coefficients;
  signed_coefficients.resize(degree_);
  for (std::size_t i = 0; i < degree_; ++i) {
    signed_coefficients[i] =
        static_cast<std::uint64_t>(centered(coefficients[i]));
  }
  fft_.forward_signed(spectrum, signed_coefficients);
}

void RlweContext::forward_unsigned_limb_fft(
    std::span<double> spectrum, std::span<const std::uint64_t> coefficients,
    std::uint32_t offset, std::uint32_t bits) {
  if (coefficients.size() != degree_ || bits == 0 || bits > 53 ||
      offset + bits > 64) {
    throw std::invalid_argument("invalid cached FFT limb");
  }
  const std::uint64_t mask =
      bits == 64 ? ~std::uint64_t{0} : (std::uint64_t{1} << bits) - 1;
  thread_local Polynomial limb;
  limb.resize(degree_);
  for (std::size_t i = 0; i < degree_; ++i) {
    limb[i] = (coefficients[i] >> offset) & mask;
  }
  fft_.forward_signed(spectrum, limb);
}

void RlweContext::spectrum_multiply(std::span<double> output,
                                    std::span<const double> lhs,
                                    std::span<const double> rhs) const {
  fft_.multiply(output, lhs, rhs);
}

void RlweContext::spectrum_multiply_add(std::span<double> accumulator,
                                        std::span<const double> lhs,
                                        std::span<const double> rhs) const {
  fft_.multiply_add(accumulator, lhs, rhs);
}

void RlweContext::inverse_fft_add(std::span<std::uint64_t> coefficients,
                                  std::span<const double> spectrum,
                                  std::uint32_t output_shift) {
  fft_.inverse_add(coefficients, spectrum, output_shift);
}

void RlweContext::inverse_fft_overwrite(std::span<std::uint64_t> coefficients,
                                        std::span<const double> spectrum,
                                        std::uint32_t output_shift) {
  fft_.inverse_overwrite(coefficients, spectrum, output_shift);
}

std::span<double> RlweContext::inverse_fft_workspace() {
  return fft_.inverse_workspace();
}

void RlweContext::inverse_fft_add_prescaled(
    std::span<std::uint64_t> coefficients, std::span<const double> spectrum,
    std::uint32_t output_shift) {
  fft_.inverse_add_prescaled(coefficients, spectrum, output_shift);
}

void RlweContext::inverse_fft_workspace_overwrite_prescaled(
    std::span<std::uint64_t> coefficients, std::uint32_t output_shift) {
  fft_.inverse_workspace_overwrite_prescaled(coefficients, output_shift);
}

void RlweContext::add_inplace(Polynomial& lhs,
                              std::span<const std::uint64_t> rhs) const {
  if (lhs.size() != degree_ || rhs.size() != degree_) {
    throw std::invalid_argument("RLWE polynomial has wrong degree");
  }
  for (std::size_t i = 0; i < degree_; ++i) {
    lhs[i] = (lhs[i] + rhs[i]) & modulus_mask_;
  }
}

void RlweContext::sub_inplace(Polynomial& lhs,
                              std::span<const std::uint64_t> rhs) const {
  if (lhs.size() != degree_ || rhs.size() != degree_) {
    throw std::invalid_argument("RLWE polynomial has wrong degree");
  }
  for (std::size_t i = 0; i < degree_; ++i) {
    lhs[i] = (lhs[i] - rhs[i]) & modulus_mask_;
  }
}

Polynomial RlweContext::scale(std::span<const std::uint64_t> value,
                              std::uint64_t scalar) const {
  if (value.size() != degree_) {
    throw std::invalid_argument("polynomial has wrong degree");
  }
  Polynomial result(degree_);
  for (std::size_t i = 0; i < degree_; ++i) {
    result[i] = (value[i] * scalar) & modulus_mask_;
  }
  return result;
}

RlweSecretKey rlwe_uniform_binary_keygen(const RlweContext& context,
                                         std::mt19937_64& random) {
  RlweSecretKey key{Polynomial(context.degree())};
  for (auto& c : key.coefficients) c = random() & 1;
  return key;
}

RlweSecretKey rlwe_fixed_binary_keygen(const RlweContext& context,
                                       std::size_t hamming_weight,
                                       std::mt19937_64& random) {
  if (hamming_weight > context.degree()) {
    throw std::invalid_argument("RLWE Hamming weight exceeds ring degree");
  }
  RlweSecretKey key{Polynomial(context.degree(), 0)};
  std::vector<std::size_t> positions(context.degree());
  for (std::size_t i = 0; i < positions.size(); ++i) positions[i] = i;
  std::shuffle(positions.begin(), positions.end(), random);
  for (std::size_t i = 0; i < hamming_weight; ++i) {
    key.coefficients[positions[i]] = 1;
  }
  return key;
}

RlweSecretKey rlwe_uniform_ternary_keygen(const RlweContext& context,
                                          std::mt19937_64& random) {
  RlweSecretKey key{Polynomial(context.degree())};
  std::uniform_int_distribution<int> sample(-1, 1);
  for (auto& c : key.coefficients) {
    c = static_cast<std::uint64_t>(sample(random)) & context.modulus_mask();
  }
  return key;
}

RlweSecretKey rlwe_balanced_ternary_keygen(const RlweContext& context,
                                           std::size_t positive_weight,
                                           std::size_t negative_weight,
                                           std::mt19937_64& random) {
  if (positive_weight + negative_weight > context.degree()) {
    throw std::invalid_argument("ternary Hamming weight exceeds ring degree");
  }
  RlweSecretKey key{Polynomial(context.degree(), 0)};
  std::vector<std::size_t> positions(context.degree());
  for (std::size_t i = 0; i < positions.size(); ++i) positions[i] = i;
  std::shuffle(positions.begin(), positions.end(), random);
  for (std::size_t i = 0; i < positive_weight; ++i) {
    key.coefficients[positions[i]] = 1;
  }
  for (std::size_t i = positive_weight; i < positive_weight + negative_weight;
       ++i) {
    key.coefficients[positions[i]] = context.modulus_mask();
  }
  return key;
}

RlweSecretKey sample_rlwe_secret(SecretDistKind kind,
                                 std::size_t hamming_weight,
                                 const RlweContext& context,
                                 std::mt19937_64& random) {
  switch (kind) {
    case SecretDistKind::FixedBinary:
      return rlwe_fixed_binary_keygen(context, hamming_weight, random);
    case SecretDistKind::UniformBinary:
      return rlwe_uniform_binary_keygen(context, random);
    case SecretDistKind::UniformTernary:
      return rlwe_uniform_ternary_keygen(context, random);
    case SecretDistKind::Gaussian:
      throw std::invalid_argument(
          "Gaussian secret requires NTRU keygen, not RLWE");
  }
  throw std::invalid_argument("invalid secret distribution kind");
}

RlweCiphertext rlwe_encrypt(std::span<const std::uint64_t> message,
                            const RlweSecretKey& key, RlweContext& context,
                            std::mt19937_64& random, double sigma) {
  if (message.size() != context.degree() ||
      key.coefficients.size() != context.degree()) {
    throw std::invalid_argument("RLWE encryption shape mismatch");
  }
  RlweCiphertext out;
  out.a.resize(context.degree());
  for (auto& c : out.a) c = random() & context.modulus_mask();
  out.b = context.multiply(out.a, key.coefficients);
  for (std::size_t i = 0; i < context.degree(); ++i) {
    const std::uint64_t error =
        static_cast<std::uint64_t>(sample_discrete_gaussian(sigma, random));
    out.b[i] = (out.b[i] + message[i] + error) & context.modulus_mask();
  }
  return out;
}

Polynomial rlwe_decrypt(const RlweCiphertext& ciphertext,
                        const RlweSecretKey& key, RlweContext& context) {
  Polynomial phase = ciphertext.b;
  const Polynomial product = context.multiply(ciphertext.a, key.coefficients);
  context.sub_inplace(phase, product);
  return phase;
}

void rlwe_add_inplace(RlweCiphertext& lhs, const RlweCiphertext& rhs,
                      const RlweContext& context) {
  context.add_inplace(lhs.a, rhs.a);
  context.add_inplace(lhs.b, rhs.b);
}

void rotate_polynomial_to(std::span<std::uint64_t> output,
                          std::span<const std::uint64_t> input,
                          std::uint64_t shift, const RlweContext& context) {
  const auto degree = context.degree();
  if (input.size() != degree || output.size() != degree) {
    throw std::invalid_argument("rotation polynomial has wrong degree");
  }
  shift &= 2 * degree - 1;
  const auto mask = context.modulus_mask();
  for (std::size_t i = 0; i < degree; ++i) {
    const auto target = i + shift;
    const auto value = (target & degree) ? (0 - input[i]) : input[i];
    output[target & (degree - 1)] = value & mask;
  }
}

Polynomial rotate_polynomial(std::span<const std::uint64_t> input,
                             std::uint64_t shift, const RlweContext& context) {
  Polynomial out(context.degree());
  rotate_polynomial_to(out, input, shift, context);
  return out;
}

void automorphism_negacyclic_to(std::span<std::uint64_t> output,
                                std::span<const std::uint64_t> polynomial,
                                std::uint64_t exponent,
                                const RlweContext& context) {
  if (output.size() != context.degree() ||
      polynomial.size() != context.degree() || (exponent & 1) == 0) {
    throw std::invalid_argument("invalid negacyclic automorphism");
  }
  const auto output_begin = reinterpret_cast<std::uintptr_t>(output.data());
  const auto output_end = output_begin + output.size_bytes();
  const auto input_begin = reinterpret_cast<std::uintptr_t>(polynomial.data());
  const auto input_end = input_begin + polynomial.size_bytes();
  if (output_begin < input_end && input_begin < output_end) {
    throw std::invalid_argument("negacyclic automorphism spans overlap");
  }
  const std::size_t degree = context.degree();
  const std::uint64_t modulus = 2 * degree;
  const std::uint64_t exponent_mask = modulus - 1;
  const std::uint64_t index_mask = degree - 1;
  const std::uint64_t coefficient_mask = context.modulus_mask();
  exponent &= exponent_mask;
  std::uint64_t target = 0;
  for (std::size_t i = 0; i < degree; ++i, target += exponent) {
    const std::uint64_t reduced = target & exponent_mask;
    const std::uint64_t sign_mask =
        0 - static_cast<std::uint64_t>(reduced >= degree);
    const std::uint64_t value = polynomial[i] & coefficient_mask;
    output[reduced & index_mask] =
        ((value ^ sign_mask) - sign_mask) & coefficient_mask;
  }
}

Polynomial automorphism_negacyclic(std::span<const std::uint64_t> polynomial,
                                   std::uint64_t exponent,
                                   const RlweContext& context) {
  Polynomial out(context.degree(), 0);
  automorphism_negacyclic_to(out, polynomial, exponent, context);
  return out;
}

}  // namespace dyadoche::crypto
