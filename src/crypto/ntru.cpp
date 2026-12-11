#include "crypto/ntru.hpp"

#include "core/centered_decomposition.hpp"
#include "crypto/noise.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace dyadoche::crypto {
namespace {

void validate_gadget(Gadget gadget, const RlweContext& context) {
  if (gadget.levels == 0 || gadget.base_bits == 0 || gadget.base_bits >= 64 ||
      gadget.levels > context.modulus_bits() / gadget.base_bits) {
    throw std::invalid_argument("invalid NTRU gadget");
  }
}

// Fast exact polynomial multiplication over Z / 2^64 Z using Karatsuba.
void poly_mul_karatsuba(std::uint64_t* out, const std::uint64_t* a,
                        const std::uint64_t* b, std::size_t n,
                        std::uint64_t* scratch) {
  if (n <= 64) {
    std::fill_n(out, 2 * n, std::uint64_t{0});
    for (std::size_t i = 0; i < n; ++i) {
      const std::uint64_t ai = a[i];
      if (!ai) continue;
      for (std::size_t j = 0; j < n; ++j) {
        out[i + j] += ai * b[j];
      }
    }
    return;
  }
  const std::size_t h = n / 2;
  std::uint64_t* z0 = out;
  std::uint64_t* z2 = out + n;
  std::uint64_t* a_sum = scratch;
  std::uint64_t* b_sum = scratch + h;
  std::uint64_t* z1 = scratch + n;
  std::uint64_t* next_scratch = scratch + 2 * n;

  poly_mul_karatsuba(z0, a, b, h, next_scratch);
  poly_mul_karatsuba(z2, a + h, b + h, h, next_scratch);
  for (std::size_t i = 0; i < h; ++i) {
    a_sum[i] = a[i] + a[h + i];
    b_sum[i] = b[i] + b[h + i];
  }
  poly_mul_karatsuba(z1, a_sum, b_sum, h, next_scratch);
  for (std::size_t i = 0; i < n; ++i) {
    z1[i] -= z0[i] + z2[i];
  }
  for (std::size_t i = 0; i < n; ++i) {
    out[h + i] += z1[i];
  }
}

Polynomial negacyclic_exact(std::span<const std::uint64_t> lhs,
                            std::span<const std::uint64_t> rhs,
                            std::uint64_t mask) {
  const std::size_t n = lhs.size();
  if (rhs.size() != n || !std::has_single_bit(n)) {
    throw std::invalid_argument("NTRU exact multiply requires power-of-two n");
  }
  std::vector<std::uint64_t> prod(2 * n, 0);
  std::vector<std::uint64_t> scratch(4 * n, 0);
  poly_mul_karatsuba(prod.data(), lhs.data(), rhs.data(), n, scratch.data());
  Polynomial out(n);
  for (std::size_t i = 0; i < n; ++i) {
    out[i] = (prod[i] - prod[i + n]) & mask;
  }
  return out;
}

// Bit-packed cyclic multiplication in F2[X]/(X^N + 1) for power-of-two N.
std::vector<std::uint8_t> cyclic_binary_multiply(
    std::span<const std::uint8_t> lhs, std::span<const std::uint8_t> rhs) {
  const std::size_t n = lhs.size();
  if (n < 64) {
    std::vector<std::uint8_t> out(n, 0);
    for (std::size_t i = 0; i < n; ++i) {
      if (!lhs[i]) continue;
      for (std::size_t j = 0; j < n; ++j) {
        if (rhs[j]) out[(i + j) & (n - 1)] ^= 1;
      }
    }
    return out;
  }
  const std::size_t words = n / 64;
  std::vector<std::uint64_t> b_words(words, 0);
  for (std::size_t j = 0; j < n; ++j) {
    if (rhs[j]) b_words[j >> 6] |= std::uint64_t{1} << (j & 63);
  }
  // Precompute all 64 bit-shifts of b_words cyclically mod N.
  std::vector<std::uint64_t> acc(words, 0);
  for (std::size_t i = 0; i < n; ++i) {
    if (!lhs[i]) continue;
    const std::size_t wshift = i >> 6;
    const unsigned bshift = static_cast<unsigned>(i & 63);
    if (bshift == 0) {
      for (std::size_t w = 0; w < words; ++w) {
        acc[(w + wshift) & (words - 1)] ^= b_words[w];
      }
    } else {
      const unsigned rshift = 64 - bshift;
      for (std::size_t w = 0; w < words; ++w) {
        const std::uint64_t cur = b_words[w];
        const std::size_t dst0 = (w + wshift) & (words - 1);
        const std::size_t dst1 = (dst0 + 1) & (words - 1);
        acc[dst0] ^= cur << bshift;
        acc[dst1] ^= cur >> rshift;
      }
    }
  }
  std::vector<std::uint8_t> out(n, 0);
  for (std::size_t j = 0; j < n; ++j) {
    out[j] = static_cast<std::uint8_t>((acc[j >> 6] >> (j & 63)) & 1);
  }
  return out;
}

Polynomial inverse_power_of_two(std::span<const std::uint64_t> f,
                                std::uint32_t modulus_bits) {
  const std::size_t n = f.size();
  if (!std::has_single_bit(n)) {
    throw std::invalid_argument("NTRU inversion requires power-of-two degree");
  }
  std::vector<std::uint8_t> f2(n), inverse2(n, 0), frobenius(n);
  for (std::size_t i = 0; i < n; ++i) f2[i] = static_cast<std::uint8_t>(f[i] & 1);
  if ((std::accumulate(f2.begin(), f2.end(), 0u) & 1u) == 0) {
    throw std::invalid_argument("NTRU secret is not invertible modulo two");
  }
  // In F2[X]/(X^N+1), f^N = f(1) = 1 => f^{-1} = f^(N-1) = prod_{k=0}^{logN-1} f^(2^k).
  inverse2[0] = 1;
  frobenius = f2;
  for (std::size_t power = 1; power < n; power <<= 1) {
    inverse2 = cyclic_binary_multiply(inverse2, frobenius);
    std::vector<std::uint8_t> squared(n, 0);
    for (std::size_t i = 0; i < n; ++i) {
      if (frobenius[i]) squared[(2 * i) & (n - 1)] ^= 1;
    }
    frobenius = std::move(squared);
  }

  Polynomial inverse(n);
  for (std::size_t i = 0; i < n; ++i) inverse[i] = inverse2[i];
  std::uint32_t bits = 1;
  while (bits < modulus_bits) {
    const std::uint32_t next = std::min<std::uint32_t>(2 * bits, modulus_bits);
    const std::uint64_t mask =
        next == 64 ? ~std::uint64_t{0} : (std::uint64_t{1} << next) - 1;
    Polynomial product = negacyclic_exact(f, inverse, mask);
    product[0] = (2 - product[0]) & mask;
    for (std::size_t i = 1; i < n; ++i) product[i] = (0 - product[i]) & mask;
    inverse = negacyclic_exact(inverse, product, mask);
    bits = next;
  }
  return inverse;
}

const fft::SplitPlan& exact_ntru_split_plan() {
  // 22 + 21 + 21 = 64 bits: N * max(|f|) * 2^22 <= 2^45 << 2^53 even for
  // N = 16384 and sigma = 23.0, guaranteeing bit-exact products mod 2^64.
  static const fft::SplitPlan kPlan = fft::SplitPlan::from_widths({22, 21, 21});
  return kPlan;
}

Polynomial sample_noise_over_f(const NtruSecretKey& key, RlweContext& context,
                               std::mt19937_64& random, double sigma) {
  Polynomial noise(context.degree());
  for (auto& c : noise) {
    c = static_cast<std::uint64_t>(sample_discrete_gaussian(sigma, random)) &
        context.modulus_mask();
  }
  return context.multiply_split_unsigned(key.inverse, noise,
                                         exact_ntru_split_plan());
}

NlevCiphertext nlev_from_quotient(std::span<const std::uint64_t> quotient,
                                  Gadget gadget, const NtruSecretKey& key,
                                  RlweContext& context, std::mt19937_64& random,
                                  double sigma) {
  NlevCiphertext out;
  out.gadget = gadget;
  out.samples.reserve(gadget.levels);
  for (std::uint32_t level = 0; level < gadget.levels; ++level) {
    const std::uint32_t shift =
        context.modulus_bits() - (level + 1) * gadget.base_bits;
    Polynomial sample = context.scale(quotient, std::uint64_t{1} << shift);
    if (sigma != 0.0) {
      context.add_inplace(sample,
                          sample_noise_over_f(key, context, random, sigma));
    }
    out.samples.push_back(NtruCiphertext{std::move(sample)});
  }
  return out;
}

}  // namespace

NtruSecretKey ntru_gaussian_keygen(const RlweContext& context, double sigma,
                                   std::mt19937_64& random) {
  if (!std::isfinite(sigma) || sigma <= 0.0) {
    throw std::invalid_argument("NTRU secret sigma must be positive");
  }
  for (;;) {
    Polynomial f(context.degree());
    std::uint64_t parity = 0;
    for (auto& c : f) {
      const std::int64_t sampled = sample_discrete_gaussian(sigma, random);
      c = static_cast<std::uint64_t>(sampled) & context.modulus_mask();
      parity ^= static_cast<std::uint64_t>(sampled) & 1;
    }
    if (parity == 0) continue;  // Parity rejection sampling: f(1) == 1 mod 2.
    Polynomial inverse = inverse_power_of_two(f, context.modulus_bits());
    const Polynomial check = negacyclic_exact(f, inverse, context.modulus_mask());
    if (check[0] == 1 &&
        std::all_of(check.begin() + 1, check.end(),
                    [](std::uint64_t v) { return v == 0; })) {
      return NtruSecretKey{std::move(f), std::move(inverse)};
    }
  }
}

NtruSecretKey ntru_balanced_ternary_keygen(const RlweContext& context,
                                           std::size_t positive_weight,
                                           std::size_t negative_weight,
                                           std::mt19937_64& random) {
  if (positive_weight + negative_weight > context.degree() ||
      ((positive_weight + negative_weight) & 1) == 0) {
    throw std::invalid_argument(
        "NTRU ternary key needs an odd nonzero Hamming weight");
  }
  std::vector<std::size_t> indices(context.degree());
  std::iota(indices.begin(), indices.end(), 0);
  std::shuffle(indices.begin(), indices.end(), random);
  Polynomial f(context.degree(), 0);
  for (std::size_t i = 0; i < positive_weight; ++i) f[indices[i]] = 1;
  for (std::size_t i = positive_weight; i < positive_weight + negative_weight;
       ++i) {
    f[indices[i]] = context.modulus_mask();
  }
  Polynomial inverse = inverse_power_of_two(f, context.modulus_bits());
  const Polynomial check = negacyclic_exact(f, inverse, context.modulus_mask());
  if (check[0] != 1 ||
      std::any_of(check.begin() + 1, check.end(),
                  [](std::uint64_t v) { return v != 0; })) {
    throw std::runtime_error("failed to lift NTRU secret inverse");
  }
  return NtruSecretKey{std::move(f), std::move(inverse)};
}

NtruCiphertext ntru_encrypt(std::span<const std::uint64_t> message,
                            const NtruSecretKey& key, RlweContext& context,
                            std::mt19937_64& random, double sigma) {
  if (message.size() != context.degree()) {
    throw std::invalid_argument("NTRU message has wrong degree");
  }
  Polynomial quotient =
      negacyclic_exact(key.inverse, message, context.modulus_mask());
  if (sigma != 0.0) {
    context.add_inplace(quotient,
                        sample_noise_over_f(key, context, random, sigma));
  }
  return NtruCiphertext{std::move(quotient)};
}

Polynomial ntru_decrypt(const NtruCiphertext& ciphertext,
                        const NtruSecretKey& key, RlweContext& context) {
  return context.multiply_split_unsigned(ciphertext.coefficients,
                                         key.coefficients,
                                         exact_ntru_split_plan());
}

NlevCiphertext nlev_encrypt(std::span<const std::uint64_t> message,
                            Gadget gadget, const NtruSecretKey& key,
                            RlweContext& context, std::mt19937_64& random,
                            double sigma) {
  validate_gadget(gadget, context);
  const Polynomial quotient = context.multiply_split_unsigned(
      key.inverse, message, exact_ntru_split_plan());
  return nlev_from_quotient(quotient, gadget, key, context, random, sigma);
}

NgswCiphertext ngsw_encrypt(std::span<const std::uint64_t> message,
                            Gadget gadget, const NtruSecretKey& key,
                            RlweContext& context, std::mt19937_64& random,
                            double sigma) {
  validate_gadget(gadget, context);
  return nlev_from_quotient(message, gadget, key, context, random, sigma);
}

NlevCiphertext ntru_automorphism_keygen(std::uint64_t exponent,
                                        const NtruSecretKey& key, Gadget gadget,
                                        RlweContext& context,
                                        std::mt19937_64& random, double sigma) {
  const Polynomial permuted =
      automorphism_negacyclic(key.coefficients, exponent, context);
  return nlev_encrypt(permuted, gadget, key, context, random, sigma);
}

NtruCiphertext ntru_gadget_product(std::span<const std::uint64_t> polynomial,
                                   const NlevCiphertext& nlev,
                                   RlweContext& context) {
  validate_gadget(nlev.gadget, context);
  if (polynomial.size() != context.degree() ||
      nlev.samples.size() != nlev.gadget.levels) {
    throw std::invalid_argument("NTRU gadget product shape mismatch");
  }
  const auto digits = math::decompose_centered_gadget_64(
      polynomial,
      {context.modulus_bits(), nlev.gadget.levels, nlev.gadget.base_bits});
  Polynomial out(context.degree(), 0);
  for (std::uint32_t level = 0; level < nlev.gadget.levels; ++level) {
    const std::span<const std::uint64_t> digit(
        digits.data() + static_cast<std::size_t>(level) * context.degree(),
        context.degree());
    context.add_inplace(
        out, context.multiply(digit, nlev.samples[level].coefficients));
  }
  return NtruCiphertext{std::move(out)};
}

NtruCiphertext ntru_external_product(const NtruCiphertext& ciphertext,
                                     const NgswCiphertext& ngsw,
                                     RlweContext& context) {
  return ntru_gadget_product(ciphertext.coefficients, ngsw, context);
}

}  // namespace dyadoche::crypto
