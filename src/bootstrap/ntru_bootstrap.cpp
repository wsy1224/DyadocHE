#include "bootstrap/ntru_bootstrap.hpp"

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
                  const NtruBootstrapKey& key,
                  const crypto::RlweContext& context) {
  if (key.decomposition_identity != crt.identity() ||
      key.degree != context.degree() ||
      key.modulus_bits != context.modulus_bits()) {
    throw std::invalid_argument("NTRU bootstrap key, plan, or context mismatch");
  }
}

void add_ntru_atk(NtruAutomorphismKeyset& keyset, std::uint64_t exponent,
                  const crypto::NtruSecretKey& secret,
                  crypto::RlweContext& context, std::mt19937_64& random,
                  double sigma, fft::FftProductPolicy policy) {
  if (exponent != 1 && !keyset.keys.contains(exponent)) {
    const auto samples = crypto::ntru_automorphism_keygen(
        exponent, secret, keyset.gadget, context, random, sigma);
    keyset.keys.emplace(exponent,
                        crypto::make_fast_nlev_cache(samples, context, policy));
  }
}

template <class Accumulator>
void apply_ntru_groups(Accumulator& accumulator,
                       std::span<const crypto::FastNgswCache> controls,
                       const crypto::BlindRotationPlan& plan,
                       const NtruAutomorphismKeyset& keyset,
                       const crypto::RlweContext& context) {
  for (std::size_t gi = 0; gi < plan.groups.size(); ++gi) {
    const auto& group = plan.groups[gi];
    for (std::size_t ci = 0; ci < group.control_indices.size(); ++ci) {
      const auto index = group.control_indices[ci];
      if (ci + 1 < group.control_indices.size()) {
        crypto::fast_prefetch_nlev(controls[group.control_indices[ci + 1]]);
      }
      if constexpr (std::is_same_v<Accumulator, crypto::NtruCiphertext>) {
        crypto::fast_ntru_external_product_to(accumulator, accumulator,
                                              controls[index], context);
      } else {
        crypto::fast_nlev_external_product_inplace(accumulator, controls[index],
                                                   context);
      }
    }
    if (group.automorphism != 1) {
      crypto::fast_ntru_automorphism_inplace(
          accumulator, group.automorphism, keyset.keys.at(group.automorphism),
          context);
    }
  }
}

void blind_rotate_to_ngsw(crypto::NlevCiphertext& output,
                          std::span<const crypto::FastNgswCache> controls,
                          const crypto::BlindRotationPlan& plan,
                          crypto::Gadget output_gadget,
                          const NtruAutomorphismKeyset& keyset,
                          const crypto::RlweContext& context) {
  output.gadget = output_gadget;
  for (std::size_t level = 0; level < output.samples.size(); ++level) {
    auto& poly = output.samples[level].coefficients;
    std::ranges::fill(poly, 0);
    const auto shift =
        context.modulus_bits() - (level + 1) * output_gadget.base_bits;
    poly[0] = std::uint64_t{1} << shift;
  }
  // Because plan starts and ends at weight 1 (product of automorphisms == 1
  // mod 2N), the secret factor f carried by NGSW_f(1) = v_l*1 telescopes back
  // to sigma_1(f) = f at the end of the blind rotation.
  apply_ntru_groups(output, controls, plan, keyset, context);
}

void apply_stage1_control_stationary(std::span<crypto::NtruCiphertext> result,
                                     const NtruStage1Controls& prepared,
                                     const NtruBootstrapKey& key,
                                     const crypto::RlweContext& context) {
  const auto& control_rows = key.stage1_schedule.control_rows;
  for (std::size_t index = 0; index < control_rows.size(); ++index) {
    const auto& rows = control_rows[index];
    if (rows.empty()) continue;
    const auto& control = prepared.controls[index];
    for (auto it = rows.begin(); it != rows.end(); ++it) {
      if (it + 1 == rows.end() && index + 1 < prepared.controls.size()) {
        crypto::fast_prefetch_nlev(prepared.controls[index + 1]);
      }
      const auto row = *it;
      crypto::fast_ntru_external_product_to(result[row], result[row], control,
                                            context);
    }
  }
}

void apply_stage1_weight_passes(std::span<crypto::NtruCiphertext> result,
                                const NtruStage1Controls& prepared,
                                const NtruBootstrapKey& key,
                                const crypto::RlweContext& context) {
  for (const auto& pass : key.stage1_schedule.weight_passes) {
    for (std::size_t index = 0; index < pass.control_rows.size(); ++index) {
      const auto& rows = pass.control_rows[index];
      if (rows.empty()) continue;
      const auto& control = prepared.controls[index];
      for (auto it = rows.begin(); it != rows.end(); ++it) {
        if (it + 1 == rows.end() && index + 1 < prepared.controls.size()) {
          crypto::fast_prefetch_nlev(prepared.controls[index + 1]);
        }
        const auto row = *it;
        crypto::fast_ntru_external_product_to(result[row], result[row], control,
                                              context);
      }
    }
    for (const auto& [row, exponent] : pass.automorphisms) {
      crypto::fast_ntru_automorphism_inplace(
          result[row], exponent, key.stage1_automorphism_keys.keys.at(exponent),
          context);
    }
  }
}

}  // namespace

NtruBootstrapKey ntru_bootstrap_keygen(
    const algebra::MatrixDecomposition& crt,
    std::span<const std::uint64_t> input_secret,
    const crypto::NtruSecretKey& output_key,
    const NtruBootstrapParameters& parameters, crypto::RlweContext& context,
    std::mt19937_64& random) {
  if (input_secret.size() != crt.degree() ||
      output_key.coefficients.size() != context.degree() ||
      !std::isfinite(parameters.sigma) || parameters.sigma < 0.0 ||
      !parameters.stage0_fft.valid() || !parameters.stage1_fft.valid()) {
    throw std::invalid_argument("invalid NTRU bootstrap key arguments");
  }
  NtruBootstrapKey key;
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
        crypto::ngsw_encrypt(monomial, parameters.stage0, output_key, context,
                             random, parameters.sigma);
    key.stage0_controls.push_back(
        crypto::make_fast_nlev_cache(control, context, parameters.stage0_fft));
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

  Polynomial one(context.degree(), 0);
  one[0] = 1;
  key.circuit_key = crypto::make_fast_nlev_cache(
      crypto::nlev_encrypt(one, parameters.stage1, output_key, context, random,
                           parameters.sigma),
      context, parameters.stage1_fft);

  key.stage0_automorphism_keys.gadget = parameters.automorphism0;
  for (const auto exponent : stage0_required_automorphisms(
           key.generator, parameters.automorphism_window)) {
    add_ntru_atk(key.stage0_automorphism_keys, exponent, output_key, context,
                 random, parameters.sigma, parameters.stage0_fft);
  }

  key.stage1_schedule = build_stage1_schedule(crt, key.generator);
  key.stage1_automorphism_keys.gadget = parameters.automorphism1;
  for (const auto exponent : key.stage1_schedule.required_automorphisms) {
    add_ntru_atk(key.stage1_automorphism_keys, exponent, output_key, context,
                 random, parameters.sigma, parameters.stage1_fft);
  }
  return key;
}

NtruStage1Controls ntru_prepare_stage1(
    const algebra::MatrixDecomposition& crt,
    std::span<const std::uint64_t> packed_mask, const NtruBootstrapKey& key,
    const crypto::RlweContext& context, BootstrapProfile* profile) {
  validate_key(crt, key, context);
  if (packed_mask.size() != crt.degree()) {
    throw std::invalid_argument("NTRU bootstrap mask shape mismatch");
  }
  const auto& p = key.parameters;
  crypto::prepare_fast_kernel_workspace(
      context, std::max(p.stage0.levels, p.automorphism0.levels),
      p.stage1.levels);
  if (profile) *profile = {};
  const auto start = profile ? Clock::now() : Clock::time_point{};
  const auto component = crt.component_map(packed_mask);
  NtruStage1Controls prepared{key.identity, crt.identity(), {}};
  prepared.controls.reserve(component.size());

  crypto::NlevCiphertext accumulator;
  accumulator.gadget = p.stage1;
  accumulator.samples.resize(p.stage1.levels);
  for (auto& sample : accumulator.samples) {
    sample.coefficients.resize(context.degree());
  }

  if (profile) profile->stage0_seconds = seconds_since(start);
  const auto exponent_mask = 2 * context.degree() - 1;
  for (std::size_t row = 0; row < component.size(); ++row) {
    const auto s0_start = profile ? Clock::now() : Clock::time_point{};
    const auto weights = dense_row_weights(
        component[row], crt.preprocessed_size(), exponent_mask, true);
    const auto plan =
        make_stage0_plan(weights, row, key.lmk_rows, key.generator,
                         p.automorphism_window, p.lmk_stage0,
                         /*require_unit_product=*/true);
    blind_rotate_to_ngsw(accumulator, key.stage0_controls, plan, p.stage1,
                         key.stage0_automorphism_keys, context);
    prepared.controls.push_back(
        crypto::make_fast_nlev_cache(accumulator, context, p.stage1_fft));
    if (profile) {
      profile->stage0_seconds += seconds_since(s0_start);
      accumulate_plan_counts(plan, profile->stage0_external_products,
                             profile->stage0_automorphisms,
                             profile->stage0_max_external_products,
                             profile->stage0_max_automorphisms);
    }
  }
  return prepared;
}

std::vector<crypto::NtruCiphertext> ntru_evaluate_stage1(
    const algebra::MatrixDecomposition& crt,
    std::span<const std::uint64_t> packed_body,
    std::span<const Polynomial> test_polynomials,
    const NtruStage1Controls& prepared, const NtruBootstrapKey& key,
    const crypto::RlweContext& context, BootstrapProfile* profile) {
  validate_key(crt, key, context);
  if (prepared.key_identity != key.identity ||
      prepared.decomposition_identity != crt.identity() ||
      prepared.controls.size() != crt.intermediate_size() ||
      packed_body.size() != crt.degree() ||
      test_polynomials.size() != crt.degree()) {
    throw std::invalid_argument("NTRU Stage-1 control or initializer mismatch");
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

  std::vector<crypto::NtruCiphertext> result;
  result.reserve(crt.degree());
  Polynomial initialized(context.degree());
  for (std::size_t row = 0; row < crt.degree(); ++row) {
    const auto& plan = sched.plans[row];
    auto& acc = result.emplace_back();
    acc.coefficients.resize(context.degree());
    if (plan.initial_automorphism == 1) {
      crypto::rotate_polynomial_to(initialized, test_polynomials[row],
                                   packed_body[row], context);
    } else {
      auto& rotated = crypto::fast_rotation_scratch(context);
      crypto::rotate_polynomial_to(rotated, test_polynomials[row],
                                   packed_body[row], context);
      crypto::automorphism_negacyclic_to(initialized, rotated,
                                         plan.initial_automorphism, context);
    }
    crypto::fast_ntru_gadget_product_to(acc, initialized, key.circuit_key,
                                        context);
    if (!control_stationary && !multi_pass) {
      apply_ntru_groups(acc, prepared.controls, plan,
                        key.stage1_automorphism_keys, context);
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

std::vector<crypto::NtruCiphertext> ntru_bootstrap(
    const algebra::MatrixDecomposition& crt,
    std::span<const std::uint64_t> packed_mask,
    std::span<const std::uint64_t> packed_body,
    std::span<const Polynomial> test_polynomials, const NtruBootstrapKey& key,
    const crypto::RlweContext& context, BootstrapProfile* profile) {
  const auto prepared =
      ntru_prepare_stage1(crt, packed_mask, key, context, profile);
  return ntru_evaluate_stage1(crt, packed_body, test_polynomials, prepared, key,
                              context, profile);
}

}  // namespace dyadoche::bootstrap
