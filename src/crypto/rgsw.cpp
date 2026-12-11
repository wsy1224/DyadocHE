#include "crypto/rgsw.hpp"

#include "core/centered_decomposition.hpp"

#include <bit>
#include <map>
#include <stdexcept>

namespace dyadoche::crypto {
namespace {

void validate_gadget(Gadget gadget, const RlweContext& context) {
  if (gadget.levels == 0 || gadget.base_bits == 0 || gadget.base_bits >= 64 ||
      gadget.levels > context.modulus_bits() / gadget.base_bits) {
    throw std::invalid_argument("invalid RLEV/RGSW gadget");
  }
}

std::uint64_t inverse_odd_power_of_two(std::uint64_t value,
                                       std::uint64_t modulus) {
  if ((value & 1) == 0 || !std::has_single_bit(modulus)) {
    throw std::invalid_argument("automorphism weight is not invertible");
  }
  std::uint64_t inverse = value;
  for (int i = 0; i < 6; ++i) inverse *= 2 - value * inverse;
  return inverse & (modulus - 1);
}

}  // namespace

BlindRotationPlan make_blind_rotation_plan(
    std::span<const std::uint64_t> weights, std::size_t ring_degree) {
  const std::uint64_t modulus = 2 * ring_degree;
  if (!std::has_single_bit(ring_degree) || ring_degree == 0) {
    throw std::invalid_argument("blind rotation requires power-of-two degree");
  }
  std::map<std::uint64_t, std::vector<std::size_t>> merged;
  for (std::size_t i = 0; i < weights.size(); ++i) {
    const std::uint64_t weight = weights[i] & (modulus - 1);
    if (weight == 0) continue;
    if (weight & 1) {
      merged[weight].push_back(i);
    } else {
      merged[1].push_back(i);
      merged[weight - 1].push_back(i);
    }
  }

  BlindRotationPlan plan;
  plan.exponent_modulus = modulus;
  for (auto& [weight, indices] : merged) {
    plan.groups.push_back(BlindRotationGroup{weight, std::move(indices), 1});
  }
  if (plan.groups.empty()) return plan;
  plan.initial_automorphism =
      inverse_odd_power_of_two(plan.groups.front().odd_weight, modulus);
  for (std::size_t i = 0; i < plan.groups.size(); ++i) {
    const std::uint64_t next =
        i + 1 < plan.groups.size() ? plan.groups[i + 1].odd_weight : 1;
    plan.groups[i].automorphism =
        (plan.groups[i].odd_weight * inverse_odd_power_of_two(next, modulus)) &
        (modulus - 1);
  }
  return plan;
}

RlevCiphertext rlev_encrypt(std::span<const std::uint64_t> message,
                            Gadget gadget, const RlweSecretKey& key,
                            RlweContext& context, std::mt19937_64& random,
                            double sigma) {
  validate_gadget(gadget, context);
  RlevCiphertext out;
  out.gadget = gadget;
  out.samples.reserve(gadget.levels);
  for (std::uint32_t level = 0; level < gadget.levels; ++level) {
    const std::uint32_t shift =
        context.modulus_bits() - (level + 1) * gadget.base_bits;
    const Polynomial scaled = context.scale(message, std::uint64_t{1} << shift);
    out.samples.push_back(rlwe_encrypt(scaled, key, context, random, sigma));
  }
  return out;
}

RgswCiphertext rgsw_encrypt(std::span<const std::uint64_t> message,
                            Gadget gadget, const RlweSecretKey& key,
                            RlweContext& context, std::mt19937_64& random,
                            double sigma) {
  validate_gadget(gadget, context);
  const Polynomial secret_message = context.multiply(key.coefficients, message);
  Polynomial negative_secret_message(secret_message.size(), 0);
  context.sub_inplace(negative_secret_message, secret_message);
  RgswCiphertext out;
  out.gadget = gadget;
  out.negative_secret_message =
      rlev_encrypt(negative_secret_message, gadget, key, context, random, sigma);
  out.message = rlev_encrypt(message, gadget, key, context, random, sigma);
  return out;
}

RlevCiphertext trivial_rlev(Gadget gadget, const RlweContext& context) {
  validate_gadget(gadget, context);
  RlevCiphertext out;
  out.gadget = gadget;
  out.samples.reserve(gadget.levels);
  for (std::uint32_t level = 0; level < gadget.levels; ++level) {
    const std::uint32_t shift =
        context.modulus_bits() - (level + 1) * gadget.base_bits;
    RlweCiphertext sample{Polynomial(context.degree(), 0),
                          Polynomial(context.degree(), 0)};
    sample.b[0] = std::uint64_t{1} << shift;
    out.samples.push_back(std::move(sample));
  }
  return out;
}

RlevCiphertext automorphism_keygen(std::uint64_t exponent,
                                   const RlweSecretKey& key, Gadget gadget,
                                   RlweContext& context,
                                   std::mt19937_64& random, double sigma) {
  const Polynomial permuted =
      automorphism_negacyclic(key.coefficients, exponent, context);
  Polynomial negative(context.degree(), 0);
  context.sub_inplace(negative, permuted);
  return rlev_encrypt(negative, gadget, key, context, random, sigma);
}

RlweCiphertext polynomial_gadget_product(
    std::span<const std::uint64_t> polynomial, const RlevCiphertext& rlev,
    RlweContext& context) {
  validate_gadget(rlev.gadget, context);
  if (rlev.samples.size() != rlev.gadget.levels) {
    throw std::invalid_argument("RLEV sample count mismatch");
  }
  const auto digits = math::decompose_centered_gadget_64(
      polynomial,
      {context.modulus_bits(), rlev.gadget.levels, rlev.gadget.base_bits});
  RlweCiphertext out{Polynomial(context.degree(), 0),
                     Polynomial(context.degree(), 0)};
  for (std::uint32_t level = 0; level < rlev.gadget.levels; ++level) {
    const std::span<const std::uint64_t> digit(
        digits.data() + static_cast<std::size_t>(level) * context.degree(),
        context.degree());
    RlweCiphertext term{context.multiply(digit, rlev.samples[level].a),
                        context.multiply(digit, rlev.samples[level].b)};
    rlwe_add_inplace(out, term, context);
  }
  return out;
}

RlweCiphertext external_product(const RlweCiphertext& ciphertext,
                                const RgswCiphertext& rgsw,
                                RlweContext& context) {
  RlweCiphertext out = polynomial_gadget_product(
      ciphertext.a, rgsw.negative_secret_message, context);
  const RlweCiphertext b_term =
      polynomial_gadget_product(ciphertext.b, rgsw.message, context);
  rlwe_add_inplace(out, b_term, context);
  return out;
}

RgswCiphertext rlev_scheme_switch(const RlevCiphertext& input,
                                  const RlevCiphertext& relinearization_key,
                                  RlweContext& context) {
  validate_gadget(input.gadget, context);
  validate_gadget(relinearization_key.gadget, context);
  if (input.samples.size() != input.gadget.levels) {
    throw std::invalid_argument("RLEV sample count mismatch");
  }
  RlevCiphertext negative;
  negative.gadget = input.gadget;
  negative.samples.reserve(input.samples.size());
  for (const auto& sample : input.samples) {
    RlweCiphertext switched =
        polynomial_gadget_product(sample.a, relinearization_key, context);
    context.add_inplace(switched.a, sample.b);
    negative.samples.push_back(std::move(switched));
  }
  return RgswCiphertext{input.gadget, std::move(negative), input};
}

}  // namespace dyadoche::crypto
