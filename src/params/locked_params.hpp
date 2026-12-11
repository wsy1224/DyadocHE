#pragma once

#include "crypto/rgsw.hpp"
#include "crypto/rlwe.hpp"
#include "fft/fft_backend.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace dyadoche::params {

enum class BackendKind {
  Rlwe,
  Ntru,
};

[[nodiscard]] std::string_view backend_name(BackendKind kind);
[[nodiscard]] BackendKind parse_backend_kind(std::string_view name);

struct PackingLayerParams {
  std::size_t n_pack = 2048;
  crypto::SecretDistKind secret_dist = crypto::SecretDistKind::UniformTernary;
  double sigma = 52428.8;  // 3.2 * 2^14
  double security_bits = 137.06;
  crypto::Gadget rs_gadget = crypto::Gadget::from_base_levels(16, 3);
  crypto::Gadget pack_gadget = crypto::Gadget::from_base_levels(16, 3);
};

struct FirstLayerParams {
  std::string name;
  std::size_t n = 1024;
  crypto::SecretDistKind secret_dist = crypto::SecretDistKind::FixedBinary;
  std::size_t h = 128;  // Used only for FixedBinary
  double sigma = 3518437208883.2;
  double security_bits = 129.70;
  bool mean_compensated = true;
  crypto::Gadget subks_gadget = crypto::Gadget::from_base_levels(2, 12);
};

struct ParameterSet {
  std::string name;
  std::string group;
  BackendKind backend = BackendKind::Rlwe;
  PackingLayerParams packing;
  FirstLayerParams first;
  std::size_t N = 4096;
  std::uint32_t precision = 6;
  crypto::SecretDistKind second_secret_dist =
      crypto::SecretDistKind::UniformTernary;
  double sigma = 1.5;
  std::uint32_t window = 2048;
  double target_log2_dfr = -64.0;
  double security_bits = 128.0;

  crypto::Gadget brk0;
  crypto::Gadget atk0;
  crypto::Gadget ssk;  // RLWE only
  crypto::Gadget stage1;
  crypto::Gadget atk1;

  fft::FftProductPolicy stage0_fft = fft::FftProductPolicy::split(40);
  fft::FftProductPolicy ss_fft = fft::FftProductPolicy::split(40);
  fft::FftProductPolicy stage1_fft = fft::FftProductPolicy::single64_round();

  [[nodiscard]] std::uint32_t phase_bits() const;
};

[[nodiscard]] PackingLayerParams locked_packing_layer();
[[nodiscard]] FirstLayerParams locked_first_layer(std::string_view name);
[[nodiscard]] const std::vector<ParameterSet>& all_locked_parameter_sets();
[[nodiscard]] ParameterSet get_locked_parameter_set(std::string_view name);
[[nodiscard]] bool has_locked_parameter_set(std::string_view name);

// Returns a small fast smoke test parameter set (n=32, N=128, Q=2^64).
[[nodiscard]] ParameterSet make_smoke_parameter_set(BackendKind backend);

}  // namespace dyadoche::params
