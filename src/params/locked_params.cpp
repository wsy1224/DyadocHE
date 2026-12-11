#include "params/locked_params.hpp"

#include <bit>
#include <stdexcept>

namespace dyadoche::params {

using crypto::Gadget;
using crypto::SecretDistKind;
using fft::FftProductPolicy;

std::string_view backend_name(BackendKind kind) {
  return kind == BackendKind::Rlwe ? "rlwe" : "ntru";
}

BackendKind parse_backend_kind(std::string_view name) {
  if (name == "rlwe" || name == "RLWE") return BackendKind::Rlwe;
  if (name == "ntru" || name == "NTRU") return BackendKind::Ntru;
  throw std::invalid_argument("unknown backend: " + std::string(name));
}

std::uint32_t ParameterSet::phase_bits() const {
  return static_cast<std::uint32_t>(std::bit_width(N));
}

PackingLayerParams locked_packing_layer() {
  return PackingLayerParams{
      .n_pack = 2048,
      .secret_dist = SecretDistKind::UniformTernary,
      .sigma = 52428.8,  // 3.2 * 2^14
      .security_bits = 137.06,
      .rs_gadget = Gadget::from_base_levels(16, 3),
      .pack_gadget = Gadget::from_base_levels(16, 3),
  };
}

FirstLayerParams locked_first_layer(std::string_view name) {
  if (name == "fixed_bin128" || name == "fixed" || name == "fixed_binary") {
    return FirstLayerParams{
        .name = "fixed_bin128",
        .n = 1024,
        .secret_dist = SecretDistKind::FixedBinary,
        .h = 128,
        .sigma = 3518437208883.2,  // 3.2 * 2^40
        .security_bits = 129.70,
        .mean_compensated = true,
        .subks_gadget = Gadget::from_base_levels(2, 12),
    };
  }
  if (name == "dense_uniform_binary" || name == "uniform_binary" ||
      name == "dense") {
    return FirstLayerParams{
        .name = "dense_uniform_binary",
        .n = 1024,
        .secret_dist = SecretDistKind::UniformBinary,
        .h = 0,
        .sigma = 1759218604441.6,  // 3.2 * 2^39
        .security_bits = 129.85,
        .mean_compensated = true,
        .subks_gadget = Gadget::from_base_levels(2, 12),
    };
  }
  if (name == "uniform_ternary") {
    return FirstLayerParams{
        .name = "uniform_ternary",
        .n = 1024,
        .secret_dist = SecretDistKind::UniformTernary,
        .h = 0,
        .sigma = 1759218604441.6,  // 3.2 * 2^39
        .security_bits = 130.0,
        .mean_compensated = false,
        .subks_gadget = Gadget::from_base_levels(2, 12),
    };
  }
  throw std::invalid_argument("unknown first-layer profile: " +
                              std::string(name));
}

const std::vector<ParameterSet>& all_locked_parameter_sets() {
  static const std::vector<ParameterSet> kSets = [] {
    const auto pack = locked_packing_layer();
    const auto fixed = locked_first_layer("fixed_bin128");
    const auto dense = locked_first_layer("dense_uniform_binary");
    return std::vector<ParameterSet>{
        // ---------------- RLWE main (4-8 bit) ----------------
        ParameterSet{
            .name = "RLWE_P4",
            .group = "rlwe_main",
            .backend = BackendKind::Rlwe,
            .packing = pack,
            .first = fixed,
            .N = 2048,
            .precision = 4,
            .second_secret_dist = SecretDistKind::UniformTernary,
            .sigma = 6553.6,
            .window = 512,
            .target_log2_dfr = -128.0,
            .security_bits = 128.79,
            .brk0 = Gadget::from_base_levels(10, 4),
            .atk0 = Gadget::from_base_levels(10, 4),
            .ssk = Gadget::from_base_levels(19, 2),
            .stage1 = Gadget::from_base_levels(9, 2),
            .atk1 = Gadget::from_base_levels(23, 1),
            .stage0_fft = FftProductPolicy::split(41),
            .ss_fft = FftProductPolicy::split(41),
            .stage1_fft = FftProductPolicy::single64_round(),
        },
        ParameterSet{
            .name = "RLWE_P5",
            .group = "rlwe_main",
            .backend = BackendKind::Rlwe,
            .packing = pack,
            .first = fixed,
            .N = 2048,
            .precision = 5,
            .second_secret_dist = SecretDistKind::UniformTernary,
            .sigma = 6553.6,
            .window = 512,
            .target_log2_dfr = -64.0,
            .security_bits = 128.79,
            .brk0 = Gadget::from_base_levels(7, 6),
            .atk0 = Gadget::from_base_levels(9, 5),
            .ssk = Gadget::from_base_levels(14, 3),
            .stage1 = Gadget::from_base_levels(10, 2),
            .atk1 = Gadget::from_base_levels(23, 1),
            .stage0_fft = FftProductPolicy::split(38),
            .ss_fft = FftProductPolicy::split(38),
            .stage1_fft = FftProductPolicy::single64_round(),
        },
        ParameterSet{
            .name = "RLWE_P6",
            .group = "rlwe_main",
            .backend = BackendKind::Rlwe,
            .packing = pack,
            .first = fixed,
            .N = 4096,
            .precision = 6,
            .second_secret_dist = SecretDistKind::UniformTernary,
            .sigma = 1.0,
            .window = 512,
            .target_log2_dfr = -64.0,
            .security_bits = 216.64,
            .brk0 = Gadget::from_base_levels(16, 3),
            .atk0 = Gadget::from_base_levels(16, 3),
            .ssk = Gadget::from_base_levels(22, 2),
            .stage1 = Gadget::from_base_levels(12, 2),
            .atk1 = Gadget::from_base_levels(23, 1),
            .stage0_fft = FftProductPolicy::split(44),
            .ss_fft = FftProductPolicy::split(44),
            .stage1_fft = FftProductPolicy::single64_round(),
        },
        ParameterSet{
            .name = "RLWE_P7",
            .group = "rlwe_main",
            .backend = BackendKind::Rlwe,
            .packing = pack,
            .first = fixed,
            .N = 8192,
            .precision = 7,
            .second_secret_dist = SecretDistKind::UniformTernary,
            .sigma = 1.0,
            .window = 1024,
            .target_log2_dfr = -64.0,
            .security_bits = 484.97,
            .brk0 = Gadget::from_base_levels(13, 4),
            .atk0 = Gadget::from_base_levels(13, 4),
            .ssk = Gadget::from_base_levels(23, 2),
            .stage1 = Gadget::from_base_levels(12, 2),
            .atk1 = Gadget::from_base_levels(23, 1),
            .stage0_fft = FftProductPolicy::split(46),
            .ss_fft = FftProductPolicy::split(46),
            .stage1_fft = FftProductPolicy::single64_round(),
        },
        ParameterSet{
            .name = "RLWE_P8",
            .group = "rlwe_main",
            .backend = BackendKind::Rlwe,
            .packing = pack,
            .first = fixed,
            .N = 16384,
            .precision = 8,
            .second_secret_dist = SecretDistKind::UniformTernary,
            .sigma = 1.0,
            .window = 1024,
            .target_log2_dfr = -64.0,
            .security_bits = 1089.15,
            .brk0 = Gadget::from_base_levels(13, 4),
            .atk0 = Gadget::from_base_levels(13, 4),
            .ssk = Gadget::from_base_levels(23, 2),
            .stage1 = Gadget::from_base_levels(8, 3),
            .atk1 = Gadget::from_base_levels(23, 1),
            .stage0_fft = FftProductPolicy::split(46),
            .ss_fft = FftProductPolicy::split(46),
            .stage1_fft = FftProductPolicy::single64_round(),
        },
        // ---------------- Safe NTRU (6-8 bit, N=4096 sigma=23.0) ----------------
        ParameterSet{
            .name = "NTRU_P6",
            .group = "ntru_safe",
            .backend = BackendKind::Ntru,
            .packing = pack,
            .first = fixed,
            .N = 4096,
            .precision = 6,
            .second_secret_dist = SecretDistKind::Gaussian,
            .sigma = 23.0,
            .window = 512,
            .target_log2_dfr = -64.0,
            .security_bits = 129.57,
            .brk0 = Gadget::from_base_levels(16, 3),
            .atk0 = Gadget::from_base_levels(16, 3),
            .ssk = Gadget{0, 0},
            .stage1 = Gadget::from_base_levels(13, 2),
            .atk1 = Gadget::from_base_levels(16, 2),
            .stage0_fft = FftProductPolicy::split(40),
            .ss_fft = FftProductPolicy::single64_round(),
            .stage1_fft = FftProductPolicy::single64_round(),
        },
        ParameterSet{
            .name = "NTRU_P7",
            .group = "ntru_safe",
            .backend = BackendKind::Ntru,
            .packing = pack,
            .first = fixed,
            .N = 8192,
            .precision = 7,
            .second_secret_dist = SecretDistKind::Gaussian,
            .sigma = 1.0,
            .window = 1024,
            .target_log2_dfr = -64.0,
            .security_bits = 156.69,
            .brk0 = Gadget::from_base_levels(16, 3),
            .atk0 = Gadget::from_base_levels(16, 3),
            .ssk = Gadget{0, 0},
            .stage1 = Gadget::from_base_levels(12, 2),
            .atk1 = Gadget::from_base_levels(16, 2),
            .stage0_fft = FftProductPolicy::split(40),
            .ss_fft = FftProductPolicy::single64_round(),
            .stage1_fft = FftProductPolicy::single64_round(),
        },
        ParameterSet{
            .name = "NTRU_P8",
            .group = "ntru_safe",
            .backend = BackendKind::Ntru,
            .packing = pack,
            .first = fixed,
            .N = 16384,
            .precision = 8,
            .second_secret_dist = SecretDistKind::Gaussian,
            .sigma = 1.0,
            .window = 1024,
            .target_log2_dfr = -64.0,
            .security_bits = 385.68,
            .brk0 = Gadget::from_base_levels(16, 3),
            .atk0 = Gadget::from_base_levels(16, 3),
            .ssk = Gadget{0, 0},
            .stage1 = Gadget::from_base_levels(12, 2),
            .atk1 = Gadget::from_base_levels(16, 2),
            .stage0_fft = FftProductPolicy::split(40),
            .ss_fft = FftProductPolicy::single64_round(),
            .stage1_fft = FftProductPolicy::single64_round(),
        },
        // ---------------- Pure Dense Uniform Binary (DFR < 2^-128) ----------------
        ParameterSet{
            .name = "DENSE_RLWE_P4",
            .group = "pure_dense",
            .backend = BackendKind::Rlwe,
            .packing = pack,
            .first = dense,
            .N = 2048,
            .precision = 4,
            .second_secret_dist = SecretDistKind::UniformTernary,
            .sigma = 6553.6,
            .window = 512,
            .target_log2_dfr = -128.0,
            .security_bits = 128.79,
            .brk0 = Gadget::from_base_levels(7, 6),
            .atk0 = Gadget::from_base_levels(7, 6),
            .ssk = Gadget::from_base_levels(14, 3),
            .stage1 = Gadget::from_base_levels(10, 2),
            .atk1 = Gadget::from_base_levels(23, 1),
            .stage0_fft = FftProductPolicy::split(39),
            .ss_fft = FftProductPolicy::split(39),
            .stage1_fft = FftProductPolicy::single64_round(),
        },
        ParameterSet{
            .name = "DENSE_RLWE_P5",
            .group = "pure_dense",
            .backend = BackendKind::Rlwe,
            .packing = pack,
            .first = dense,
            .N = 4096,
            .precision = 5,
            .second_secret_dist = SecretDistKind::UniformTernary,
            .sigma = 1.0,
            .window = 512,
            .target_log2_dfr = -128.0,
            .security_bits = 216.64,
            .brk0 = Gadget::from_base_levels(16, 3),
            .atk0 = Gadget::from_base_levels(16, 3),
            .ssk = Gadget::from_base_levels(22, 2),
            .stage1 = Gadget::from_base_levels(12, 2),
            .atk1 = Gadget::from_base_levels(23, 1),
            .stage0_fft = FftProductPolicy::split(44),
            .ss_fft = FftProductPolicy::split(44),
            .stage1_fft = FftProductPolicy::single64_round(),
        },
        ParameterSet{
            .name = "DENSE_RLWE_P6",
            .group = "pure_dense",
            .backend = BackendKind::Rlwe,
            .packing = pack,
            .first = dense,
            .N = 8192,
            .precision = 6,
            .second_secret_dist = SecretDistKind::UniformTernary,
            .sigma = 1.0,
            .window = 1024,
            .target_log2_dfr = -128.0,
            .security_bits = 484.97,
            .brk0 = Gadget::from_base_levels(13, 4),
            .atk0 = Gadget::from_base_levels(13, 4),
            .ssk = Gadget::from_base_levels(23, 2),
            .stage1 = Gadget::from_base_levels(12, 2),
            .atk1 = Gadget::from_base_levels(23, 1),
            .stage0_fft = FftProductPolicy::split(46),
            .ss_fft = FftProductPolicy::split(46),
            .stage1_fft = FftProductPolicy::single64_round(),
        },
        ParameterSet{
            .name = "DENSE_RLWE_P7",
            .group = "pure_dense",
            .backend = BackendKind::Rlwe,
            .packing = pack,
            .first = dense,
            .N = 16384,
            .precision = 7,
            .second_secret_dist = SecretDistKind::UniformTernary,
            .sigma = 1.0,
            .window = 1024,
            .target_log2_dfr = -128.0,
            .security_bits = 1089.15,
            .brk0 = Gadget::from_base_levels(13, 4),
            .atk0 = Gadget::from_base_levels(13, 4),
            .ssk = Gadget::from_base_levels(23, 2),
            .stage1 = Gadget::from_base_levels(8, 3),
            .atk1 = Gadget::from_base_levels(23, 1),
            .stage0_fft = FftProductPolicy::split(46),
            .ss_fft = FftProductPolicy::split(46),
            .stage1_fft = FftProductPolicy::single64_round(),
        },
        ParameterSet{
            .name = "DENSE_NTRU_P5",
            .group = "pure_dense",
            .backend = BackendKind::Ntru,
            .packing = pack,
            .first = dense,
            .N = 4096,
            .precision = 5,
            .second_secret_dist = SecretDistKind::Gaussian,
            .sigma = 23.0,
            .window = 512,
            .target_log2_dfr = -128.0,
            .security_bits = 129.57,
            .brk0 = Gadget::from_base_levels(16, 3),
            .atk0 = Gadget::from_base_levels(16, 3),
            .ssk = Gadget{0, 0},
            .stage1 = Gadget::from_base_levels(13, 2),
            .atk1 = Gadget::from_base_levels(16, 2),
            .stage0_fft = FftProductPolicy::split(40),
            .ss_fft = FftProductPolicy::single64_round(),
            .stage1_fft = FftProductPolicy::single64_round(),
        },
        ParameterSet{
            .name = "DENSE_NTRU_P6",
            .group = "pure_dense",
            .backend = BackendKind::Ntru,
            .packing = pack,
            .first = dense,
            .N = 8192,
            .precision = 6,
            .second_secret_dist = SecretDistKind::Gaussian,
            .sigma = 1.0,
            .window = 1024,
            .target_log2_dfr = -128.0,
            .security_bits = 156.69,
            .brk0 = Gadget::from_base_levels(16, 3),
            .atk0 = Gadget::from_base_levels(16, 3),
            .ssk = Gadget{0, 0},
            .stage1 = Gadget::from_base_levels(12, 2),
            .atk1 = Gadget::from_base_levels(16, 2),
            .stage0_fft = FftProductPolicy::split(40),
            .ss_fft = FftProductPolicy::single64_round(),
            .stage1_fft = FftProductPolicy::single64_round(),
        },
        ParameterSet{
            .name = "DENSE_NTRU_P7",
            .group = "pure_dense",
            .backend = BackendKind::Ntru,
            .packing = pack,
            .first = dense,
            .N = 16384,
            .precision = 7,
            .second_secret_dist = SecretDistKind::Gaussian,
            .sigma = 1.0,
            .window = 1024,
            .target_log2_dfr = -128.0,
            .security_bits = 385.68,
            .brk0 = Gadget::from_base_levels(16, 3),
            .atk0 = Gadget::from_base_levels(16, 3),
            .ssk = Gadget{0, 0},
            .stage1 = Gadget::from_base_levels(12, 2),
            .atk1 = Gadget::from_base_levels(16, 2),
            .stage0_fft = FftProductPolicy::split(40),
            .ss_fft = FftProductPolicy::single64_round(),
            .stage1_fft = FftProductPolicy::single64_round(),
        },
    };
  }();
  return kSets;
}

bool has_locked_parameter_set(std::string_view name) {
  for (const auto& s : all_locked_parameter_sets()) {
    if (s.name == name) return true;
  }
  return false;
}

ParameterSet get_locked_parameter_set(std::string_view name) {
  if (name == "SMOKE_RLWE" || name == "smoke_rlwe") {
    return make_smoke_parameter_set(BackendKind::Rlwe);
  }
  if (name == "SMOKE_NTRU" || name == "smoke_ntru") {
    return make_smoke_parameter_set(BackendKind::Ntru);
  }
  for (const auto& s : all_locked_parameter_sets()) {
    if (s.name == name) return s;
  }
  throw std::invalid_argument("unknown locked parameter set: " +
                              std::string(name));
}

ParameterSet make_smoke_parameter_set(BackendKind backend) {
  ParameterSet p;
  p.name = backend == BackendKind::Rlwe ? "SMOKE_RLWE" : "SMOKE_NTRU";
  p.group = "smoke";
  p.backend = backend;
  p.packing = PackingLayerParams{
      .n_pack = 64,
      .secret_dist = SecretDistKind::UniformTernary,
      .sigma = 1.0,
      .security_bits = 0.0,
      .rs_gadget = Gadget::from_base_levels(16, 4),
      .pack_gadget = Gadget::from_base_levels(16, 4),
  };
  p.first = FirstLayerParams{
      .name = "smoke_first",
      .n = 32,
      .secret_dist = SecretDistKind::FixedBinary,
      .h = 8,
      .sigma = 1.0,
      .security_bits = 0.0,
      .mean_compensated = true,
      .subks_gadget = Gadget::from_base_levels(16, 4),
  };
  p.N = 128;
  p.precision = 2;
  p.second_secret_dist = backend == BackendKind::Rlwe
                             ? SecretDistKind::UniformTernary
                             : SecretDistKind::Gaussian;
  p.sigma = 1.0;
  p.window = 16;
  p.target_log2_dfr = -64.0;
  p.security_bits = 0.0;
  p.brk0 = Gadget::from_base_levels(16, 4);
  p.atk0 = Gadget::from_base_levels(16, 4);
  p.ssk = backend == BackendKind::Rlwe ? Gadget::from_base_levels(16, 4)
                                       : Gadget{0, 0};
  p.stage1 = Gadget::from_base_levels(16, 3);
  p.atk1 = Gadget::from_base_levels(16, 3);
  p.stage0_fft = FftProductPolicy::split(40);
  p.ss_fft = FftProductPolicy::split(40);
  p.stage1_fft = FftProductPolicy::single64_round();
  return p;
}

}  // namespace dyadoche::params
