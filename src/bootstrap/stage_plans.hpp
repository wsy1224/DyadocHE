#pragma once

#include "algebra/crt_plan.hpp"
#include "crypto/rgsw.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace dyadoche::bootstrap {

struct GeneratorTable {
  std::size_t degree = 0;
  std::vector<std::uint64_t> powers;  // 5^k mod 2N for k in [0, N/2)
  std::vector<std::size_t> logs;      // index k for +-5^k mod 2N

  [[nodiscard]] static GeneratorTable create(std::size_t degree);
};

struct LmkStage0Row {
  std::vector<std::size_t> columns;
  std::vector<std::size_t> adjacent_controls;
  std::size_t sum_control = 0;
};

struct Stage1WeightPass {
  std::vector<std::vector<std::size_t>> control_rows;
  std::vector<std::pair<std::size_t, std::uint64_t>> automorphisms;
};

struct Stage1Schedule {
  std::vector<crypto::BlindRotationPlan> plans;
  // Non-empty for automorphism-free control-stationary execution (Cyclic CRT).
  std::vector<std::vector<std::size_t>> control_rows;
  // Non-empty for few-weight multi-pass control-stationary execution (TensorPm1 / TensorH7).
  std::vector<Stage1WeightPass> weight_passes;
  // Distinct non-trivial Stage-1 transition automorphism exponents (for public initializers).
  std::vector<std::uint64_t> required_automorphisms;
};

struct BootstrapProfile {
  double stage0_seconds = 0.0;
  double scheme_switch_seconds = 0.0;
  double stage1_seconds = 0.0;
  std::uint64_t stage0_external_products = 0;
  std::uint64_t stage0_automorphisms = 0;
  std::uint64_t stage0_max_external_products = 0;
  std::uint64_t stage0_max_automorphisms = 0;
  std::uint64_t scheme_switch_products = 0;
  std::uint64_t stage1_external_products = 0;
  std::uint64_t stage1_automorphisms = 0;
  std::uint64_t stage1_max_external_products = 0;
  std::uint64_t stage1_max_automorphisms = 0;
};

[[nodiscard]] std::vector<std::uint64_t> dense_row_weights(
    const algebra::SparseRow& row, std::size_t columns, std::uint64_t mask,
    bool negate);

[[nodiscard]] crypto::BlindRotationPlan make_stage0_plan(
    std::span<const std::uint64_t> weights, std::size_t row,
    std::span<const LmkStage0Row> lmk_rows, const GeneratorTable& gen,
    std::uint32_t automorphism_window, bool lmk_stage0,
    bool require_unit_product = false);

[[nodiscard]] Stage1Schedule build_stage1_schedule(
    const algebra::MatrixDecomposition& crt, const GeneratorTable& gen);

[[nodiscard]] std::vector<std::uint64_t> stage0_required_automorphisms(
    const GeneratorTable& gen, std::uint32_t automorphism_window);

void accumulate_plan_counts(const crypto::BlindRotationPlan& plan,
                            std::uint64_t& total_ep, std::uint64_t& total_at,
                            std::uint64_t& max_ep, std::uint64_t& max_at);

}  // namespace dyadoche::bootstrap
