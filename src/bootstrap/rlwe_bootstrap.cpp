#include "bootstrap/rlwe_bootstrap.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <map>
#include <stdexcept>

namespace dyadoche::bootstrap {
namespace {

using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}

void validate_key(const algebra::MatrixDecomposition& crt,
                  const RlweBootstrapKey& key,
                  const crypto::RlweContext& context) {
  if (key.decomposition_identity != crt.identity() ||
      key.degree != context.degree() ||
      key.modulus_bits != context.modulus_bits()) {
    throw std::invalid_argument("RLWE bootstrap key, plan, or context mismatch");
  }
}

void add_automorphism_key(RlweAutomorphismKeyset& keyset,
                          std::uint64_t exponent,
                          const crypto::RlweSecretKey& secret,
                          crypto::RlweContext& context, std::mt19937_64& random,
                          double sigma, fft::FftProductPolicy policy) {
  if (exponent != 1 && !keyset.keys.contains(exponent)) {
    const auto samples = crypto::automorphism_keygen(
        exponent, secret, keyset.gadget, context, random, sigma);
    keyset.keys.emplace(exponent,
                        crypto::make_fast_rlev_cache(samples, context, policy));
  }
}

template <class Accumulator>
void apply_rlwe_groups(Accumulator& accumulator,
                       std::span<const crypto::FastRgswCache> controls,
                       const crypto::BlindRotationPlan& plan,
                       const RlweAutomorphismKeyset& keyset,
                       const crypto::RlweContext& context,
                       bool public_zero_a) {
  for (std::size_t gi = 0; gi < plan.groups.size(); ++gi) {
    const auto& group = plan.groups[gi];
    for (std::size_t ci = 0; ci < group.control_indices.size(); ++ci) {
      const auto index = group.control_indices[ci];
      if (ci + 1 < group.control_indices.size()) {
        crypto::fast_prefetch_control(controls[group.control_indices[ci + 1]]);
      }
      if constexpr (std::is_same_v<Accumulator, crypto::RlweCiphertext>) {
        crypto::fast_external_product_to(accumulator, accumulator,
                                         controls[index], context,
                                         public_zero_a);
      } else {
        crypto::fast_rlev_external_product_inplace(accumulator, controls[index],
                                                   context, public_zero_a);
      }
      public_zero_a = false;
    }
    if (group.automorphism != 1) {
      crypto::fast_automorphism_inplace(
          accumulator, group.automorphism, keyset.keys.at(group.automorphism),
          context, public_zero_a);
    }
  }
}

void blind_rotate_to_rlev(crypto::RlevCiphertext& output,
                          std::span<const crypto::FastRgswCache> controls,
                          const crypto::BlindRotationPlan& plan,
                          crypto::Gadget output_gadget,
                          const RlweAutomorphismKeyset& keyset,
                          const crypto::RlweContext& context) {
  output.gadget = output_gadget;
  for (std::size_t level = 0; level < output.samples.size(); ++level) {
    auto& sample = output.samples[level];
    std::ranges::fill(sample.a, 0);
    std::ranges::fill(sample.b, 0);
    const auto shift =
        context.modulus_bits() - (level + 1) * output_gadget.base_bits;
    sample.b.front() = std::uint64_t{1} << shift;
  }
  apply_rlwe_groups(output, controls, plan, keyset, context, true);
}

void apply_stage1_control_stationary(std::span<crypto::RlweCiphertext> result,
                                     const RlweStage1Controls& prepared,
                                     const RlweBootstrapKey& key,
                                     const crypto::RlweContext& context) {
  std::vector<unsigned char> seen_rows(result.size(), 0);
  const auto& control_rows = key.stage1_schedule.control_rows;
  for (std::size_t index = 0; index < control_rows.size(); ++index) {
    const auto& rows = control_rows[index];
    if (rows.empty()) continue;
    const auto& control = prepared.controls[index];
    for (auto it = rows.begin(); it != rows.end(); ++it) {
      if (it + 1 == rows.end() && index + 1 < prepared.controls.size()) {
        crypto::fast_prefetch_control(prepared.controls[index + 1]);
      }
      const auto row = *it;
      const bool public_zero_a = seen_rows[row] == 0;
      seen_rows[row] = 1;
      crypto::fast_external_product_to(result[row], result[row], control,
                                       context, public_zero_a);
    }
  }
}

void apply_stage1_weight_passes(std::span<crypto::RlweCiphertext> result,
                                const RlweStage1Controls& prepared,
                                const RlweBootstrapKey& key,
                                const crypto::RlweContext& context) {
  std::vector<unsigned char> seen_rows(result.size(), 0);
  for (const auto& pass : key.stage1_schedule.weight_passes) {
    for (std::size_t index = 0; index < pass.control_rows.size(); ++index) {
      const auto& rows = pass.control_rows[index];
      if (rows.empty()) continue;
      const auto& control = prepared.controls[index];
      for (auto it = rows.begin(); it != rows.end(); ++it) {
        if (it + 1 == rows.end() && index + 1 < prepared.controls.size()) {
          crypto::fast_prefetch_control(prepared.controls[index + 1]);
        }
        const auto row = *it;
        const bool public_zero_a = seen_rows[row] == 0;
        seen_rows[row] = 1;
        crypto::fast_external_product_to(result[row], result[row], control,
                                         context, public_zero_a);
      }
    }
    for (const auto& [row, exponent] : pass.automorphisms) {
      const bool public_zero_a = seen_rows[row] == 0;
      crypto::fast_automorphism_inplace(
          result[row], exponent, key.stage1_automorphism_keys.keys.at(exponent),
          context, public_zero_a);
    }
  }
}

}  // namespace

RlweBootstrapKey rlwe_bootstrap_keygen(
    const algebra::MatrixDecomposition& crt,
    std::span<const std::uint64_t> input_secret,
    const crypto::RlweSecretKey& output_key,
    const RlweBootstrapParameters& parameters, crypto::RlweContext& context,
    std::mt19937_64& random) {
  if (input_secret.size() != crt.degree() ||
      output_key.coefficients.size() != context.degree() ||
      !std::isfinite(parameters.sigma) || parameters.sigma < 0.0 ||
      !parameters.stage0_fft.valid() || !parameters.stage1_fft.valid() ||
      !parameters.scheme_switch_fft.valid()) {
    throw std::invalid_argument("invalid RLWE bootstrap key arguments");
  }
  RlweBootstrapKey key;
  key.decomposition_identity = crt.identity();
  key.degree = context.degree();
  key.modulus_bits = context.modulus_bits();
  key.parameters = parameters;
  key.generator = GeneratorTable::create(context.degree());
  const auto exponent_mask = 2 * context.degree() - 1;

  const auto preprocessed_secret = crt.preprocess_secret(input_secret);
  key.stage0_controls.reserve(preprocessed_secret.size());
  Polynomial monomial(context.degree(), 0);
  std::size_t previous_index = 0;
  const auto append_control = [&](std::uint64_t coordinate) {
    monomial[previous_index] = 0;
    const auto exponent = coordinate & exponent_mask;
    previous_index = exponent & (context.degree() - 1);
    monomial[previous_index] =
        exponent < context.degree() ? 1 : context.modulus_mask();
    const auto control =
        crypto::rgsw_encrypt(monomial, parameters.stage0, output_key, context,
                             random, parameters.sigma);
    key.stage0_controls.push_back(
        crypto::make_fast_rgsw_cache(control, context, parameters.stage0_fft));
    return key.stage0_controls.size() - 1;
  };

  for (const auto coordinate : preprocessed_secret) append_control(coordinate);
  key.individual_controls = key.stage0_controls.size();

  if (parameters.lmk_stage0) {
    const auto& supports = crt.component_structural_supports();
    std::map<std::pair<std::size_t, std::size_t>, std::size_t> adjacent;
    std::map<std::vector<std::size_t>, std::size_t> sum;
    key.lmk_rows.resize(supports.size());
    for (std::size_t row = 0; row < supports.size(); ++row) {
      auto& layout = key.lmk_rows[row];
      layout.columns = supports[row];
      if (layout.columns.empty()) continue;
      for (std::size_t i = 0; i + 1 < layout.columns.size(); ++i) {
        const auto pair = std::minmax(layout.columns[i], layout.columns[i + 1]);
        const auto [it, inserted] =
            adjacent.try_emplace({pair.first, pair.second}, 0);
        if (inserted) {
          it->second = append_control(preprocessed_secret.at(pair.first) +
                                      preprocessed_secret.at(pair.second));
        }
        layout.adjacent_controls.push_back(it->second);
      }
      auto sorted_cols = layout.columns;
      std::sort(sorted_cols.begin(), sorted_cols.end());
      const auto [it, inserted] = sum.try_emplace(std::move(sorted_cols), 0);
      if (inserted) {
        std::uint64_t coordinate = 0;
        for (const auto column : layout.columns) {
          coordinate -= preprocessed_secret.at(column);
        }
        it->second = append_control(coordinate);
      }
      layout.sum_control = it->second;
    }
    key.adjacent_controls = adjacent.size();
    key.sum_controls = sum.size();
  }

  const auto secret_squared =
      context.multiply(output_key.coefficients, output_key.coefficients);
  key.relinearization_key = crypto::make_fast_rlev_cache(
      crypto::rlev_encrypt(secret_squared, parameters.scheme_switch, output_key,
                           context, random, parameters.sigma),
      context, parameters.scheme_switch_fft);

  key.stage0_automorphism_keys.gadget = parameters.automorphism0;
  for (const auto exponent : stage0_required_automorphisms(
           key.generator, parameters.automorphism_window)) {
    add_automorphism_key(key.stage0_automorphism_keys, exponent, output_key,
                         context, random, parameters.sigma,
                         parameters.stage0_fft);
  }

  key.stage1_schedule = build_stage1_schedule(crt, key.generator);
  key.stage1_automorphism_keys.gadget = parameters.automorphism1;
  for (const auto exponent : key.stage1_schedule.required_automorphisms) {
    add_automorphism_key(key.stage1_automorphism_keys, exponent, output_key,
                         context, random, parameters.sigma,
                         parameters.stage1_fft);
  }
  return key;
}

RlweStage1Controls rlwe_prepare_stage1(
    const algebra::MatrixDecomposition& crt,
    std::span<const std::uint64_t> packed_mask, const RlweBootstrapKey& key,
    const crypto::RlweContext& context, BootstrapProfile* profile) {
  validate_key(crt, key, context);
  if (packed_mask.size() != crt.degree()) {
    throw std::invalid_argument("RLWE bootstrap mask shape mismatch");
  }
  const auto& p = key.parameters;
  crypto::prepare_fast_kernel_workspace(
      context,
      std::max({p.stage0.levels, p.automorphism0.levels, p.scheme_switch.levels}),
      p.stage1.levels);
  if (profile) *profile = {};
  const auto start = profile ? Clock::now() : Clock::time_point{};
  const auto component = crt.component_map(packed_mask);
  RlweStage1Controls prepared{key.identity, crt.identity(), {}};
  prepared.controls.reserve(component.size());
  crypto::RgswCiphertext switched{p.stage1,
                                  crypto::trivial_rlev(p.stage1, context),
                                  crypto::trivial_rlev(p.stage1, context)};
  if (profile) profile->stage0_seconds = seconds_since(start);
  const auto exponent_mask = 2 * context.degree() - 1;
  for (std::size_t row = 0; row < component.size(); ++row) {
    const auto s0_start = profile ? Clock::now() : Clock::time_point{};
    const auto weights = dense_row_weights(
        component[row], crt.preprocessed_size(), exponent_mask, true);
    const auto plan =
        make_stage0_plan(weights, row, key.lmk_rows, key.generator,
                         p.automorphism_window, p.lmk_stage0);
    blind_rotate_to_rlev(switched.message, key.stage0_controls, plan, p.stage1,
                         key.stage0_automorphism_keys, context);
    if (profile) {
      profile->stage0_seconds += seconds_since(s0_start);
      accumulate_plan_counts(plan, profile->stage0_external_products,
                             profile->stage0_automorphisms,
                             profile->stage0_max_external_products,
                             profile->stage0_max_automorphisms);
    }
    const auto ss_start = profile ? Clock::now() : Clock::time_point{};
    crypto::fast_scheme_switch_negative_to(
        switched.negative_secret_message, switched.message,
        key.relinearization_key, context, plan.groups.empty());
    prepared.controls.push_back(
        crypto::make_fast_rgsw_cache(switched, context, p.stage1_fft));
    if (profile) {
      profile->scheme_switch_seconds += seconds_since(ss_start);
      profile->scheme_switch_products += switched.message.samples.size();
    }
  }
  return prepared;
}

std::vector<crypto::RlweCiphertext> rlwe_evaluate_stage1(
    const algebra::MatrixDecomposition& crt,
    std::span<const std::uint64_t> packed_body,
    std::span<const Polynomial> test_polynomials,
    const RlweStage1Controls& prepared, const RlweBootstrapKey& key,
    const crypto::RlweContext& context, BootstrapProfile* profile) {
  validate_key(crt, key, context);
  if (prepared.key_identity != key.identity ||
      prepared.decomposition_identity != crt.identity() ||
      prepared.controls.size() != crt.intermediate_size() ||
      packed_body.size() != crt.degree() ||
      test_polynomials.size() != crt.degree()) {
    throw std::invalid_argument("RLWE Stage-1 control or initializer mismatch");
  }
  crypto::prepare_fast_kernel_workspace(
      context,
      std::max(key.parameters.stage1.levels, key.parameters.automorphism1.levels));
  const auto start = profile ? Clock::now() : Clock::time_point{};
  const auto& sched = key.stage1_schedule;
  const bool control_stationary =
      !sched.control_rows.empty() &&
      sched.control_rows.size() == prepared.controls.size();
  const bool multi_pass =
      !control_stationary && !sched.weight_passes.empty() &&
      sched.weight_passes.front().control_rows.size() ==
          prepared.controls.size();

  std::vector<crypto::RlweCiphertext> result;
  result.reserve(crt.degree());
  for (std::size_t row = 0; row < crt.degree(); ++row) {
    const auto& plan = sched.plans[row];
    auto& output = result.emplace_back(Polynomial(context.degree(), 0),
                                       Polynomial(context.degree(), 0));
    if (plan.initial_automorphism == 1) {
      crypto::rotate_polynomial_to(output.b, test_polynomials[row],
                                   packed_body[row], context);
    } else {
      auto& rotated = crypto::fast_rotation_scratch(context);
      crypto::rotate_polynomial_to(rotated, test_polynomials[row],
                                   packed_body[row], context);
      crypto::automorphism_negacyclic_to(output.b, rotated,
                                         plan.initial_automorphism, context);
    }
    if (!control_stationary && !multi_pass) {
      apply_rlwe_groups(output, prepared.controls, plan,
                        key.stage1_automorphism_keys, context, true);
    }
  }
  if (control_stationary) {
    apply_stage1_control_stationary(result, prepared, key, context);
  } else if (multi_pass) {
    apply_stage1_weight_passes(result, prepared, key, context);
  }
  if (profile) {
    profile->stage1_seconds += seconds_since(start);
    for (const auto& plan : sched.plans) {
      accumulate_plan_counts(plan, profile->stage1_external_products,
                             profile->stage1_automorphisms,
                             profile->stage1_max_external_products,
                             profile->stage1_max_automorphisms);
    }
  }
  return result;
}

std::vector<crypto::RlweCiphertext> rlwe_bootstrap(
    const algebra::MatrixDecomposition& crt,
    std::span<const std::uint64_t> packed_mask,
    std::span<const std::uint64_t> packed_body,
    std::span<const Polynomial> test_polynomials, const RlweBootstrapKey& key,
    const crypto::RlweContext& context, BootstrapProfile* profile) {
  const auto prepared =
      rlwe_prepare_stage1(crt, packed_mask, key, context, profile);
  return rlwe_evaluate_stage1(crt, packed_body, test_polynomials, prepared, key,
                              context, profile);
}

}  // namespace dyadoche::bootstrap
