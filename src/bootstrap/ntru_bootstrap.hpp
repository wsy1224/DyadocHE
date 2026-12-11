#pragma once

#include "algebra/crt_plan.hpp"
#include "bootstrap/stage_plans.hpp"
#include "crypto/fast_kernels.hpp"
#include "fft/fft_backend.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <random>
#include <span>
#include <unordered_map>
#include <vector>

namespace dyadoche::bootstrap {

struct NtruBootstrapParameters {
  crypto::Gadget stage0;
  crypto::Gadget stage1;
  crypto::Gadget automorphism0;
  crypto::Gadget automorphism1;
  fft::FftProductPolicy stage0_fft = fft::FftProductPolicy::split(40);
  fft::FftProductPolicy stage1_fft = fft::FftProductPolicy::single64_round();
  double sigma = 0.0;
  std::uint32_t automorphism_window = 0;
  bool lmk_stage0 = true;
};

struct NtruAutomorphismKeyset {
  crypto::Gadget gadget;
  std::unordered_map<std::uint64_t, crypto::FastNlevCache> keys;

  [[nodiscard]] std::size_t byte_size() const noexcept {
    std::size_t total = 0;
    for (const auto& [exp, k] : keys) total += k.byte_size();
    return total;
  }
};

struct NtruBootstrapKey {
  std::shared_ptr<const void> identity = std::make_shared<const int>(0);
  std::shared_ptr<const void> decomposition_identity;
  std::size_t degree = 0;
  std::uint32_t modulus_bits = 0;
  NtruBootstrapParameters parameters;
  GeneratorTable generator;
  std::vector<crypto::FastNgswCache> stage0_controls;
  std::vector<LmkStage0Row> lmk_rows;
  crypto::FastNlevCache circuit_key;  // NLEV_f(1) for Stage-1 initialization
  NtruAutomorphismKeyset stage0_automorphism_keys;
  NtruAutomorphismKeyset stage1_automorphism_keys;
  Stage1Schedule stage1_schedule;
  std::size_t individual_controls = 0;
  std::size_t adjacent_controls = 0;
  std::size_t sum_controls = 0;

  [[nodiscard]] std::size_t brk0_bytes() const noexcept {
    std::size_t total = 0;
    for (const auto& k : stage0_controls) total += k.byte_size();
    return total;
  }
  [[nodiscard]] std::size_t atk0_bytes() const noexcept {
    return stage0_automorphism_keys.byte_size();
  }
  [[nodiscard]] std::size_t atk1_bytes() const noexcept {
    return stage1_automorphism_keys.byte_size();
  }
  [[nodiscard]] std::size_t circuit_key_bytes() const noexcept {
    return circuit_key.byte_size();
  }
  [[nodiscard]] std::size_t total_bytes() const noexcept {
    return brk0_bytes() + atk0_bytes() + atk1_bytes() + circuit_key_bytes();
  }
};

struct NtruStage1Controls {
  std::shared_ptr<const void> key_identity;
  std::shared_ptr<const void> decomposition_identity;
  std::vector<crypto::FastNgswCache> controls;
};

[[nodiscard]] NtruBootstrapKey ntru_bootstrap_keygen(
    const algebra::MatrixDecomposition& crt,
    std::span<const std::uint64_t> input_secret,
    const crypto::NtruSecretKey& output_key,
    const NtruBootstrapParameters& parameters, crypto::RlweContext& context,
    std::mt19937_64& random);

// SS-free Stage 0: directly produces Stage-1 NGSW controls (run once for MultiLUT).
[[nodiscard]] NtruStage1Controls ntru_prepare_stage1(
    const algebra::MatrixDecomposition& crt,
    std::span<const std::uint64_t> packed_mask, const NtruBootstrapKey& key,
    const crypto::RlweContext& context, BootstrapProfile* profile = nullptr);

// Stage 1 evaluation for one LUT family (supports Cyclic, TensorPm1, TensorH7).
[[nodiscard]] std::vector<crypto::NtruCiphertext> ntru_evaluate_stage1(
    const algebra::MatrixDecomposition& crt,
    std::span<const std::uint64_t> packed_body,
    std::span<const Polynomial> test_polynomials,
    const NtruStage1Controls& prepared, const NtruBootstrapKey& key,
    const crypto::RlweContext& context, BootstrapProfile* profile = nullptr);

// Convenience single-LUT SS-free NTRU AmorPBS.
[[nodiscard]] std::vector<crypto::NtruCiphertext> ntru_bootstrap(
    const algebra::MatrixDecomposition& crt,
    std::span<const std::uint64_t> packed_mask,
    std::span<const std::uint64_t> packed_body,
    std::span<const Polynomial> test_polynomials, const NtruBootstrapKey& key,
    const crypto::RlweContext& context, BootstrapProfile* profile = nullptr);

}  // namespace dyadoche::bootstrap
