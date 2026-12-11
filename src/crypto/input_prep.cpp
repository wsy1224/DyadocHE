#include "crypto/input_prep.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <stdexcept>

namespace dyadoche::crypto {
namespace {

using Clock = std::chrono::steady_clock;

RlweCiphertext rotate_rlwe(const RlweCiphertext& input, std::uint64_t shift,
                           const RlweContext& context) {
  return RlweCiphertext{rotate_polynomial(input.a, shift, context),
                        rotate_polynomial(input.b, shift, context)};
}

LweCiphertext fast_dimension_reduce(const LweCiphertext& input,
                                    std::span<const FastRlevCache> blocks,
                                    std::size_t source_degree,
                                    const RlweContext& pack_context) {
  const auto degree = pack_context.degree();
  if (input.a.size() != source_degree) {
    throw std::invalid_argument("unified RingSwitch input dimension mismatch");
  }
  RlweCiphertext acc{Polynomial(degree, 0), Polynomial(degree, 0)};
  acc.b[0] = input.b & pack_context.modulus_mask();
  Polynomial block(degree, 0);
  for (std::size_t j = 0; j < blocks.size(); ++j) {
    std::fill(block.begin(), block.end(), 0);
    const std::size_t base = j * degree;
    const std::size_t count = std::min(degree, source_degree - base);
    std::copy_n(input.a.begin() + static_cast<std::ptrdiff_t>(base), count,
                block.begin());
    fast_polynomial_gadget_product_add_to(acc, block, blocks[j], pack_context);
  }
  LweCiphertext out;
  out.a.resize(degree);
  out.a[0] = acc.a[0];
  for (std::size_t i = 1; i < degree; ++i) {
    out.a[i] = (0 - acc.a[degree - i]) & pack_context.modulus_mask();
  }
  out.b = acc.b[0];
  return out;
}

RlweCiphertext fast_revtrace_recursive(std::span<const LweCiphertext> inputs,
                                       std::size_t base, std::size_t stride,
                                       unsigned level,
                                       std::span<const FastRlevCache> atk,
                                       const RlweContext& pack_context) {
  const auto degree = pack_context.degree();
  if (level == 0) {
    const auto& input = inputs[base];
    RlweCiphertext out{
        automorphism_negacyclic(input.a, 2 * degree - 1, pack_context),
        Polynomial(degree, 0)};
    out.b[0] = input.b & pack_context.modulus_mask();
    return out;
  }
  auto odd = fast_revtrace_recursive(inputs, base + stride, 2 * stride,
                                     level - 1, atk, pack_context);
  auto half = fast_revtrace_recursive(inputs, base, 2 * stride, level - 1, atk,
                                      pack_context);
  odd = rotate_rlwe(odd, degree >> level, pack_context);
  pack_context.sub_inplace(half.a, odd.a);
  pack_context.sub_inplace(half.b, odd.b);
  for (auto& value : half.a) value >>= 1;
  for (auto& value : half.b) value >>= 1;

  const auto exponent = (std::uint64_t{1} << level) + 1;
  const auto permuted_mask =
      automorphism_negacyclic(half.a, exponent, pack_context);
  RlweCiphertext out{Polynomial(degree, 0), Polynomial(degree, 0)};
  fast_polynomial_gadget_product_to(out, permuted_mask, atk[level],
                                    pack_context);
  const auto permuted_body =
      automorphism_negacyclic(half.b, exponent, pack_context);
  pack_context.add_inplace(out.b, permuted_body);
  rlwe_add_inplace(out, half, pack_context);
  rlwe_add_inplace(out, odd, pack_context);
  return out;
}

}  // namespace

UnifiedInputKeys unified_input_keygen(
    std::span<const std::uint64_t> input_secret,
    const RlweSecretKey& packing_key, const RlweSecretKey& first_key,
    Gadget rs_gadget, Gadget pack_gadget, Gadget subks_gadget,
    double pack_sigma, double subks_sigma, RlweContext& pack_context,
    RlweContext& first_context, std::mt19937_64& random) {
  const auto pack_n = pack_context.degree();
  const auto n = first_context.degree();
  if (!std::has_single_bit(n) || !std::has_single_bit(pack_n) ||
      (pack_n != n && pack_n != 2 * n)) {
    throw std::invalid_argument(
        "unified input expects packing_degree == input_degree or 2*input_degree");
  }
  if (packing_key.coefficients.size() != pack_n ||
      first_key.coefficients.size() != n) {
    throw std::invalid_argument("unified input key size mismatch");
  }
  UnifiedInputKeys keys;
  keys.source_degree = input_secret.size();
  keys.packing_degree = pack_n;
  keys.input_degree = n;
  keys.ring_switch_gadget = rs_gadget;
  keys.packing_gadget = pack_gadget;
  keys.subring_ks_gadget = subks_gadget;

  const auto policy = fft::FftProductPolicy::single64_round();

  // RingSwitch blocks: encrypt negative reversed slices of input_secret under packing_key.
  const std::size_t block_count = (input_secret.size() + pack_n - 1) / pack_n;
  keys.ring_switch_blocks.reserve(block_count);
  for (std::size_t block = 0; block < block_count; ++block) {
    Polynomial negative_tilde(pack_n, 0);
    const std::size_t base = block * pack_n;
    if (base < input_secret.size()) {
      negative_tilde[0] = (0 - input_secret[base]) & pack_context.modulus_mask();
    }
    for (std::size_t i = 1; i < pack_n; ++i) {
      const std::size_t index = base + pack_n - i;
      if (index < input_secret.size()) {
        negative_tilde[i] = input_secret[index] & pack_context.modulus_mask();
      }
    }
    const auto rlev = rlev_encrypt(negative_tilde, rs_gadget, packing_key,
                                   pack_context, random, pack_sigma);
    keys.ring_switch_blocks.push_back(
        make_fast_rlev_cache(rlev, pack_context, policy));
  }

  // RevTrace automorphism keys for levels 1..log2(n) on packing ring.
  const auto pack_levels = static_cast<unsigned>(std::countr_zero(n));
  keys.revtrace_atk.resize(pack_levels + 1);
  for (unsigned level = 1; level <= pack_levels; ++level) {
    const auto exponent = (std::uint64_t{1} << level) + 1;
    const auto atk = automorphism_keygen(exponent, packing_key, pack_gadget,
                                         pack_context, random, pack_sigma);
    keys.revtrace_atk[level] = make_fast_rlev_cache(atk, pack_context, policy);
  }

  // Subring key-switch blocks when n_pack == 2 * n.
  if (pack_n == 2 * n) {
    const auto mask = first_context.modulus_mask();
    Polynomial neg_even(n), neg_odd(n);
    for (std::size_t i = 0; i < n; ++i) {
      neg_even[i] = (0 - packing_key.coefficients[2 * i]) & mask;
      neg_odd[i] = (0 - packing_key.coefficients[2 * i + 1]) & mask;
    }
    keys.subring_ks_blocks.push_back(make_fast_rlev_cache(
        rlev_encrypt(neg_even, subks_gadget, first_key, first_context, random,
                     subks_sigma),
        first_context, policy));
    keys.subring_ks_blocks.push_back(make_fast_rlev_cache(
        rlev_encrypt(neg_odd, subks_gadget, first_key, first_context, random,
                     subks_sigma),
        first_context, policy));
  }
  return keys;
}

RlweCiphertext prepare_unified_input(std::span<const LweCiphertext> inputs,
                                     const UnifiedInputKeys& keys,
                                     const RlweContext& pack_context,
                                     const RlweContext& first_context,
                                     UnifiedInputTimings* timings) {
  if (inputs.size() != keys.input_degree ||
      pack_context.degree() != keys.packing_degree ||
      first_context.degree() != keys.input_degree) {
    throw std::invalid_argument("unified input preparation shape mismatch");
  }
  const auto pack_start = Clock::now();
  prepare_fast_kernel_workspace(
      pack_context,
      std::max(keys.ring_switch_gadget.levels, keys.packing_gadget.levels));
  std::vector<LweCiphertext> reduced;
  reduced.reserve(inputs.size());
  for (const auto& input : inputs) {
    reduced.push_back(fast_dimension_reduce(input, keys.ring_switch_blocks,
                                            keys.source_degree, pack_context));
  }
  const auto rs_end = Clock::now();

  const auto levels = static_cast<unsigned>(std::countr_zero(inputs.size()));
  auto packed = fast_revtrace_recursive(reduced, 0, 1, levels,
                                        keys.revtrace_atk, pack_context);
  const auto pack_end = Clock::now();

  if (keys.packing_degree == keys.input_degree) {
    if (timings) {
      timings->ring_switch_seconds =
          std::chrono::duration<double>(rs_end - pack_start).count();
      timings->packing_seconds =
          std::chrono::duration<double>(pack_end - rs_end).count();
      timings->subring_ks_seconds = 0.0;
    }
    return packed;
  }

  const auto n = keys.input_degree;
  const auto mask = first_context.modulus_mask();
  Polynomial a_even(n), y_a_odd(n), b_even(n);
  for (std::size_t i = 0; i < n; ++i) {
    a_even[i] = packed.a[2 * i] & mask;
    b_even[i] = packed.b[2 * i] & mask;
  }
  y_a_odd[0] = (0 - packed.a[2 * n - 1]) & mask;
  for (std::size_t i = 1; i < n; ++i) {
    y_a_odd[i] = packed.a[2 * i - 1] & mask;
  }
  prepare_fast_kernel_workspace(first_context, keys.subring_ks_gadget.levels);
  RlweCiphertext switched{Polynomial(n, 0), std::move(b_even)};
  fast_polynomial_gadget_product_add_to(
      switched, a_even, keys.subring_ks_blocks[0], first_context);
  fast_polynomial_gadget_product_add_to(
      switched, y_a_odd, keys.subring_ks_blocks[1], first_context);
  const auto sub_end = Clock::now();
  if (timings) {
    timings->ring_switch_seconds =
        std::chrono::duration<double>(rs_end - pack_start).count();
    timings->packing_seconds =
        std::chrono::duration<double>(pack_end - rs_end).count();
    timings->subring_ks_seconds =
        std::chrono::duration<double>(sub_end - pack_end).count();
  }
  return switched;
}

PackedMaskBody modulus_switch_packed(const RlweCiphertext& packed,
                                     std::uint32_t source_bits,
                                     std::uint32_t phase_bits,
                                     std::size_t mean_numerator) {
  using i128 = __int128_t;
  if (phase_bits == 0 || phase_bits > source_bits || source_bits > 64) {
    throw std::invalid_argument("invalid modulus switch bit widths");
  }
  const i128 d = i128{1} << (source_bits - phase_bits);
  const std::uint64_t phase_mask = (std::uint64_t{1} << phase_bits) - 1;
  const auto n = packed.a.size();
  PackedMaskBody out{Polynomial(n), Polynomial(n)};
  std::vector<i128> mask_errors(n);
  i128 total = 0;
  for (std::size_t i = 0; i < n; ++i) {
    const i128 rounded = (i128{packed.a[i]} + d / 2) / d;
    out.mask[i] = static_cast<std::uint64_t>(rounded) & phase_mask;
    const i128 error = rounded * d - packed.a[i];
    mask_errors[i] = error;
    total += error;
  }
  i128 prefix = 0;
  const i128 denominator = d * static_cast<i128>(n);
  for (std::size_t i = 0; i < n; ++i) {
    prefix += mask_errors[i];
    const i128 correction =
        (2 * prefix - total) * static_cast<i128>(mean_numerator);
    const i128 rounded =
        i128{packed.b[i]} * static_cast<i128>(n) + correction + denominator / 2;
    const i128 remainder = rounded % denominator;
    const i128 quotient = rounded / denominator - (remainder < 0);
    out.body[i] = static_cast<std::uint64_t>(quotient) & phase_mask;
  }
  return out;
}

void set_lut_window(std::span<std::uint64_t> polynomial, std::uint64_t message,
                    std::int64_t step, std::uint64_t value) {
  const auto degree = polynomial.size();
  if (!std::has_single_bit(degree) || step < 1 ||
      message >= degree / static_cast<std::uint64_t>(step)) {
    throw std::invalid_argument("invalid LUT window");
  }
  for (auto offset = -(step - 1) / 2; offset <= step / 2; ++offset) {
    const auto phase = message * static_cast<std::uint64_t>(step) + offset;
    const auto index = (0 - phase) & (2 * degree - 1);
    polynomial[index & (degree - 1)] = index < degree ? value : 0 - value;
  }
}

}  // namespace dyadoche::crypto
