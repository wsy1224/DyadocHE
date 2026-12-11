#include "algebra/crt_plan.hpp"
#include "bootstrap/ntru_bootstrap.hpp"
#include "bootstrap/rlwe_bootstrap.hpp"
#include "crypto/input_prep.hpp"
#include "crypto/lwe.hpp"
#include "crypto/ntru.hpp"
#include "crypto/rlwe.hpp"
#include "params/locked_params.hpp"

#if defined(__unix__) || defined(__APPLE__)
#include <sys/resource.h>
#endif

#include <algorithm>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace dyadoche;
using Clock = std::chrono::steady_clock;
using u64 = std::uint64_t;

double elapsed_seconds(Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}

u64 parse_u64(std::string_view v, std::string_view flag) {
  u64 out = 0;
  auto res = std::from_chars(v.data(), v.data() + v.size(), out);
  if (res.ec != std::errc{} || res.ptr != v.data() + v.size()) {
    throw std::invalid_argument("expected unsigned integer for " +
                                std::string(flag));
  }
  return out;
}

double parse_double(std::string_view v, std::string_view flag) {
  std::size_t consumed = 0;
  double out = std::stod(std::string(v), &consumed);
  if (consumed != v.size() || !std::isfinite(out) || out < 0.0) {
    throw std::invalid_argument("expected finite nonnegative number for " +
                                std::string(flag));
  }
  return out;
}

std::string json_escape(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 4);
  for (const char c : s) {
    if (c == '\\' || c == '"') out.push_back('\\');
    out.push_back(c);
  }
  return out;
}

u64 get_peak_rss_bytes() {
#if defined(__unix__) || defined(__APPLE__)
  rusage usage{};
  if (getrusage(RUSAGE_SELF, &usage) != 0) return 0;
#if defined(__APPLE__)
  return static_cast<u64>(usage.ru_maxrss);
#else
  return static_cast<u64>(usage.ru_maxrss) * 1024ULL;
#endif
#else
  return 0;
#endif
}

struct CliOptions {
  std::string set_name = "RLWE_P6";
  std::optional<params::BackendKind> backend_override;
  algebra::CrtCarrierKind crt = algebra::CrtCarrierKind::TensorH7;
  std::string plan_file;
  std::optional<crypto::SecretDistKind> secret_override;
  std::size_t multilut = 1;
  std::size_t chain_rounds = 1;
  u64 seed = 20261201;
  std::optional<std::uint32_t> window_override;
  bool lmk_stage0 = true;
  std::optional<bool> center_override;
  std::optional<std::size_t> N_override;
  std::optional<std::uint32_t> prec_override;
  std::optional<double> sigma_override;
  std::string json_out;
  bool keys_only = false;
  bool describe_only = false;
  bool list_sets = false;
};

void print_usage(const char* prog) {
  std::cout
      << "Usage: " << prog << " [options]\n\n"
      << "Unified DyadocHE Amortized FHEW Bootstrapping Benchmark CLI\n\n"
      << "Core options:\n"
      << "  --set=<name>            Parameter set (default: RLWE_P6). Use --list-sets to inspect.\n"
      << "  --backend=rlwe|ntru     Override cryptographic backend\n"
      << "  --crt=cyclic|pm1|tensor Select Transposed Cyclotomic CRT carrier (default: tensor)\n"
      << "  --secret=fixed|uniform_binary|uniform_ternary\n"
      << "                          Override first-layer secret distribution\n"
      << "  --multilut=1|2|4|8|16   Number of LUT families evaluated per input (default: 1)\n"
      << "  --chain-rounds=1|2      Number of chained bootstrapping rounds (default: 1)\n"
      << "  --json-out=<path>       Write machine-readable JSON report to <path>\n"
      << "\nOptional overrides & utilities:\n"
      << "  --seed=<u64>            PRNG seed (default: 20261201)\n"
      << "  --plan-file=<path>      Load custom CRT plan file\n"
      << "  --window=<u32>          Override Stage-0 automorphism window\n"
      << "  --lmk=<0|1>             Enable/disable LMK Stage-0 adjacent-sum keys (default: 1)\n"
      << "  --center=<0|1>          Enable/disable binary mean compensation\n"
      << "  --N=<u64>               Override second-layer ring degree N\n"
      << "  --prec=<u32>            Override message precision bits\n"
      << "  --sigma=<double>        Override second-layer Gaussian sigma\n"
      << "  --keys-only             Measure keygen & key sizes only\n"
      << "  --describe-only         Print resolved configuration & CRT stats only\n"
      << "  --list-sets             List all locked parameter sets and exit\n"
      << "  --help                  Show this help message\n";
}

CliOptions parse_cli(int argc, char** argv) {
  CliOptions opt;
  for (int i = 1; i < argc; ++i) {
    std::string_view arg(argv[i]);
    if (arg == "--help" || arg == "-h") {
      print_usage(argv[0]);
      std::exit(0);
    }
    if (arg == "--list-sets") {
      opt.list_sets = true;
      continue;
    }
    if (arg == "--keys-only") {
      opt.keys_only = true;
      continue;
    }
    if (arg == "--describe-only") {
      opt.describe_only = true;
      continue;
    }
    std::string_view key = arg;
    std::string_view val;
    const auto eq = arg.find('=');
    if (eq != std::string_view::npos) {
      key = arg.substr(0, eq);
      val = arg.substr(eq + 1);
    } else {
      if (i + 1 >= argc) {
        throw std::invalid_argument("missing value for " + std::string(arg));
      }
      val = argv[++i];
    }

    if (key == "--set") {
      opt.set_name = std::string(val);
    } else if (key == "--backend") {
      opt.backend_override = params::parse_backend_kind(val);
    } else if (key == "--crt") {
      opt.crt = algebra::parse_carrier_kind(val);
    } else if (key == "--plan-file") {
      opt.plan_file = std::string(val);
    } else if (key == "--secret") {
      opt.secret_override = crypto::parse_secret_dist(val);
    } else if (key == "--multilut") {
      opt.multilut = static_cast<std::size_t>(parse_u64(val, key));
      if (!(opt.multilut == 1 || opt.multilut == 2 || opt.multilut == 4 ||
            opt.multilut == 8 || opt.multilut == 16)) {
        throw std::invalid_argument("--multilut must be one of 1,2,4,8,16");
      }
    } else if (key == "--chain-rounds") {
      opt.chain_rounds = static_cast<std::size_t>(parse_u64(val, key));
      if (opt.chain_rounds != 1 && opt.chain_rounds != 2) {
        throw std::invalid_argument("--chain-rounds must be 1 or 2");
      }
    } else if (key == "--seed") {
      opt.seed = parse_u64(val, key);
    } else if (key == "--window") {
      opt.window_override = static_cast<std::uint32_t>(parse_u64(val, key));
    } else if (key == "--lmk") {
      const auto v = parse_u64(val, key);
      if (v > 1) throw std::invalid_argument("--lmk must be 0 or 1");
      opt.lmk_stage0 = (v == 1);
    } else if (key == "--center") {
      const auto v = parse_u64(val, key);
      if (v > 1) throw std::invalid_argument("--center must be 0 or 1");
      opt.center_override = (v == 1);
    } else if (key == "--N") {
      opt.N_override = static_cast<std::size_t>(parse_u64(val, key));
    } else if (key == "--prec") {
      const auto v = parse_u64(val, key);
      if (v == 0 || v > 30) {
        throw std::invalid_argument("--prec must be in [1, 30]");
      }
      opt.prec_override = static_cast<std::uint32_t>(v);
    } else if (key == "--sigma") {
      opt.sigma_override = parse_double(val, key);
    } else if (key == "--json-out") {
      opt.json_out = std::string(val);
    } else {
      throw std::invalid_argument("unrecognized option: " + std::string(arg));
    }
  }
  return opt;
}

u64 function_value(std::size_t slot, std::size_t family, u64 message,
                   u64 mask) {
  const u64 odd_multiplier = 1 + 2 * ((slot + 5 * family + 1) & mask);
  return (message * odd_multiplier + slot + 7 * family + 1) & mask;
}

std::vector<Polynomial> make_luts(std::size_t batch, std::size_t degree,
                                  std::uint32_t precision, std::size_t family) {
  const auto count = u64{1} << precision;
  const auto amplitude = u64{1} << (63 - precision);
  const auto step = static_cast<std::int64_t>(degree / count);
  if (step < 1) {
    throw std::invalid_argument("LUT has insufficient phase resolution");
  }
  std::vector<Polynomial> out(batch, Polynomial(degree, 0));
  for (std::size_t slot = 0; slot < batch; ++slot) {
    for (u64 message = 0; message < count; ++message) {
      const u64 value =
          function_value(slot, family, message, count - 1) * amplitude;
      crypto::set_lut_window(out[slot], message, step, value);
    }
  }
  return out;
}

struct ResidualStats {
  std::size_t count = 0;
  std::size_t failures = 0;
  long double mean = 0.0L;
  long double m2 = 0.0L;
  long double max_abs = 0.0L;

  void add(long double value, long double threshold) {
    ++count;
    const long double diff = value - mean;
    mean += diff / static_cast<long double>(count);
    m2 += diff * (value - mean);
    max_abs = std::max(max_abs, std::abs(value));
    if (std::abs(value) >= threshold) ++failures;
  }

  [[nodiscard]] double stddev() const {
    return count > 1 ? static_cast<double>(std::sqrt(m2 / (count - 1))) : 0.0;
  }
};

void validate_lwe_outputs(std::span<const crypto::LweCiphertext> outputs,
                          std::span<const u64> messages, std::size_t family,
                          std::uint32_t precision,
                          std::span<const u64> secret,
                          const crypto::RlweContext& context,
                          ResidualStats& stats) {
  const auto count = u64{1} << precision;
  const auto amplitude = u64{1} << (63 - precision);
  for (std::size_t i = 0; i < outputs.size(); ++i) {
    const auto actual = crypto::lwe_decrypt(outputs[i], secret, context);
    const auto expected =
        function_value(i, family, messages[i], count - 1) * amplitude;
    const auto diff = std::bit_cast<std::int64_t>(actual - expected);
    stats.add(static_cast<long double>(diff),
              static_cast<long double>(amplitude / 2));
  }
}

struct MultiLutSnapshot {
  std::size_t t = 1;
  double cumulative_online_s = 0.0;
  double cumulative_stage1_s = 0.0;
  double cumulative_extract_s = 0.0;
  double ms_per_input = 0.0;
  double ms_per_output = 0.0;
  std::size_t checked = 0;
  std::size_t failures = 0;
};

}  // namespace

int main(int argc, char** argv) {
  try {
    const CliOptions opt = parse_cli(argc, argv);

    if (opt.list_sets) {
      std::cout << "Locked DyadocHE parameter sets:\n";
      for (const auto& s : params::all_locked_parameter_sets()) {
        std::cout << "  " << std::left << std::setw(15) << s.name
                  << " backend=" << std::setw(5)
                  << params::backend_name(s.backend) << " group="
                  << std::setw(11) << s.group << " N=" << std::setw(6) << s.N
                  << " prec=" << s.precision
                  << " first=" << crypto::secret_dist_name(s.first.secret_dist)
                  << " sigma=" << s.sigma
                  << " sec=" << s.security_bits << "b\n";
      }
      std::cout << "  SMOKE_RLWE      backend=rlwe  group=smoke       N=128    prec=2\n"
                << "  SMOKE_NTRU      backend=ntru  group=smoke       N=128    prec=2\n";
      return 0;
    }

    params::ParameterSet p = params::get_locked_parameter_set(opt.set_name);
    if (opt.backend_override) {
      const auto target = *opt.backend_override;
      if (target != p.backend) {
        p.backend = target;
        if (target == params::BackendKind::Ntru) {
          p.second_secret_dist = crypto::SecretDistKind::Gaussian;
          p.ssk = crypto::Gadget{0, 0};
          if (p.N == 4096 && p.sigma < 23.0) p.sigma = 23.0;
          if (p.atk1.levels < 2) {
            p.atk1 = crypto::Gadget::from_base_levels(16, 2);
          }
        } else {
          p.second_secret_dist = crypto::SecretDistKind::UniformTernary;
          if (p.ssk.levels == 0) {
            p.ssk = crypto::Gadget::from_base_levels(22, 2);
            p.ss_fft = p.stage0_fft;
          }
        }
      }
    }
    if (opt.secret_override) {
      const auto orig_n = p.first.n;
      const auto orig_subks = p.first.subks_gadget;
      const auto orig_sigma = p.first.sigma;
      if (orig_n == 1024) {
        p.first = params::locked_first_layer(
            crypto::secret_dist_name(*opt.secret_override));
      } else {
        p.first.secret_dist = *opt.secret_override;
        p.first.h = (*opt.secret_override == crypto::SecretDistKind::FixedBinary)
                        ? std::min<std::size_t>(8, orig_n)
                        : 0;
        p.first.mean_compensated =
            (*opt.secret_override != crypto::SecretDistKind::UniformTernary);
        p.first.subks_gadget = orig_subks;
        p.first.sigma = orig_sigma;
      }
    }
    if (opt.window_override) p.window = *opt.window_override;
    if (opt.center_override) p.first.mean_compensated = *opt.center_override;
    if (opt.N_override) p.N = *opt.N_override;
    if (opt.prec_override) p.precision = *opt.prec_override;
    if (opt.sigma_override) p.sigma = *opt.sigma_override;

    const auto plan_start = Clock::now();
    std::unique_ptr<algebra::MatrixDecomposition> crt =
        opt.plan_file.empty() ? algebra::make_crt_plan(opt.crt, p.first.n)
                              : algebra::load_crt_plan_file(opt.plan_file);
    const double plan_s = elapsed_seconds(plan_start);
    const auto stats = algebra::compute_crt_stats(*crt);

    const std::size_t batch = p.first.n;
    const std::size_t mean_numerator =
        !p.first.mean_compensated
            ? 0
            : (p.first.secret_dist == crypto::SecretDistKind::FixedBinary
                   ? p.first.h
                   : (p.first.secret_dist ==
                              crypto::SecretDistKind::UniformBinary
                          ? batch / 2
                          : 0));

    std::cout << std::setprecision(9);
    std::cout << "config set=" << p.name
              << " backend=" << params::backend_name(p.backend)
              << " fft_backend=" << DYADOCHE_FFT_BACKEND
              << " crt=" << algebra::carrier_name(opt.crt)
              << " n=" << p.first.n << " n_pack=" << p.packing.n_pack
              << " N=" << p.N << " precision=" << p.precision
              << " first_secret=" << crypto::secret_dist_name(p.first.secret_dist)
              << " first_h=" << p.first.h
              << " mean_comp=" << (mean_numerator != 0)
              << " second_secret=" << crypto::secret_dist_name(p.second_secret_dist)
              << " sigma=" << p.sigma << " window=" << p.window
              << " lmk=" << opt.lmk_stage0 << " multilut=" << opt.multilut
              << " chain_rounds=" << opt.chain_rounds << " seed=" << opt.seed
              << '\n';
    std::cout << "crt family=" << crt->family() << " width=" << stats.width
              << " d0=" << stats.stage0_max_fan_in
              << " nnz0=" << stats.stage0_total_nnz
              << " d1=" << stats.stage1_max_fan_in
              << " nnz1=" << stats.stage1_total_nnz
              << " plan_s=" << plan_s << '\n';

    if (opt.describe_only) return 0;

    std::mt19937_64 key_rng(opt.seed);
    std::mt19937_64 input_rng(opt.seed ^ 0x2ee91e503d7b2a4bULL);

    crypto::RlweContext first_ctx(p.first.n, 64);
    crypto::RlweContext pack_ctx(p.packing.n_pack, 64);
    crypto::RlweContext core_ctx(p.N, 64);

    // Key generation
    const auto keygen_start = Clock::now();
    const auto first_key = crypto::sample_rlwe_secret(
        p.first.secret_dist, p.first.h, first_ctx, key_rng);
    const auto pack_key = crypto::sample_rlwe_secret(
        p.packing.secret_dist, 0, pack_ctx, key_rng);

    std::optional<crypto::RlweSecretKey> rlwe_core_key;
    std::optional<crypto::NtruSecretKey> ntru_core_key;
    std::span<const u64> core_secret_span;

    if (p.backend == params::BackendKind::Rlwe) {
      rlwe_core_key = crypto::rlwe_uniform_ternary_keygen(core_ctx, key_rng);
      core_secret_span = rlwe_core_key->coefficients;
    } else {
      ntru_core_key = crypto::ntru_gaussian_keygen(core_ctx, p.sigma, key_rng);
      core_secret_span = ntru_core_key->coefficients;
    }

    const auto input_key_start = Clock::now();
    const auto input_keys = crypto::unified_input_keygen(
        core_secret_span, pack_key, first_key, p.packing.rs_gadget,
        p.packing.pack_gadget, p.first.subks_gadget, p.packing.sigma,
        p.first.sigma, pack_ctx, first_ctx, key_rng);
    const double input_key_s = elapsed_seconds(input_key_start);

    const auto br_key_start = Clock::now();
    std::optional<bootstrap::RlweBootstrapKey> rlwe_bk;
    std::optional<bootstrap::NtruBootstrapKey> ntru_bk;
    std::size_t brk0_bytes = 0, atk0_bytes = 0, atk1_bytes = 0, aux_bytes = 0;
    std::size_t brk0_count = 0, atk0_count = 0, atk1_count = 0;

    if (p.backend == params::BackendKind::Rlwe) {
      bootstrap::RlweBootstrapParameters bp{
          .stage0 = p.brk0,
          .stage1 = p.stage1,
          .automorphism0 = p.atk0,
          .automorphism1 = p.atk1,
          .scheme_switch = p.ssk,
          .stage0_fft = p.stage0_fft,
          .stage1_fft = p.stage1_fft,
          .scheme_switch_fft = p.ss_fft,
          .sigma = p.sigma,
          .automorphism_window = p.window,
          .lmk_stage0 = opt.lmk_stage0,
      };
      rlwe_bk = bootstrap::rlwe_bootstrap_keygen(
          *crt, first_key.coefficients, *rlwe_core_key, bp, core_ctx, key_rng);
      brk0_bytes = rlwe_bk->brk0_bytes();
      atk0_bytes = rlwe_bk->atk0_bytes();
      atk1_bytes = rlwe_bk->atk1_bytes();
      aux_bytes = rlwe_bk->ssk_bytes();
      brk0_count = rlwe_bk->stage0_controls.size();
      atk0_count = rlwe_bk->stage0_automorphism_keys.keys.size();
      atk1_count = rlwe_bk->stage1_automorphism_keys.keys.size();
    } else {
      bootstrap::NtruBootstrapParameters bp{
          .stage0 = p.brk0,
          .stage1 = p.stage1,
          .automorphism0 = p.atk0,
          .automorphism1 = p.atk1,
          .stage0_fft = p.stage0_fft,
          .stage1_fft = p.stage1_fft,
          .sigma = p.sigma,
          .automorphism_window = p.window,
          .lmk_stage0 = opt.lmk_stage0,
      };
      ntru_bk = bootstrap::ntru_bootstrap_keygen(
          *crt, first_key.coefficients, *ntru_core_key, bp, core_ctx, key_rng);
      brk0_bytes = ntru_bk->brk0_bytes();
      atk0_bytes = ntru_bk->atk0_bytes();
      atk1_bytes = ntru_bk->atk1_bytes();
      aux_bytes = ntru_bk->circuit_key_bytes();
      brk0_count = ntru_bk->stage0_controls.size();
      atk0_count = ntru_bk->stage0_automorphism_keys.keys.size();
      atk1_count = ntru_bk->stage1_automorphism_keys.keys.size();
    }
    const double br_key_s = elapsed_seconds(br_key_start);
    const double total_keygen_s = elapsed_seconds(keygen_start);
    const std::size_t core_key_bytes =
        brk0_bytes + atk0_bytes + atk1_bytes + aux_bytes;
    const std::size_t total_key_bytes =
        core_key_bytes + input_keys.total_bytes();

    std::cout << "keys total_s=" << total_keygen_s
              << " input_key_s=" << input_key_s << " br_key_s=" << br_key_s
              << " brk0_count=" << brk0_count << " atk0_count=" << atk0_count
              << " atk1_count=" << atk1_count
              << " brk0_bytes=" << brk0_bytes << " atk0_bytes=" << atk0_bytes
              << " atk1_bytes=" << atk1_bytes << " aux_bytes=" << aux_bytes
              << " core_key_bytes=" << core_key_bytes
              << " input_key_bytes=" << input_keys.total_bytes()
              << " total_key_bytes=" << total_key_bytes << '\n'
              << std::flush;

    if (opt.keys_only) {
      std::cout << "peak_rss_bytes=" << get_peak_rss_bytes() << '\n';
      return 0;
    }

    // Encrypt fresh batch of n LWE ciphertexts under the second-layer secret.
    std::vector<u64> messages(batch);
    const u64 msg_mask = (u64{1} << p.precision) - 1;
    std::vector<crypto::LweCiphertext> inputs;
    inputs.reserve(batch);
    for (std::size_t i = 0; i < batch; ++i) {
      messages[i] = input_rng() & msg_mask;
      const u64 encoded = messages[i] << (63 - p.precision);
      inputs.push_back(crypto::lwe_encrypt(encoded, core_secret_span, core_ctx,
                                           input_rng, p.sigma));
    }

    // Round 1: Unified input preparation + Modulus switch
    crypto::UnifiedInputTimings prep_timings;
    const auto packed = crypto::prepare_unified_input(
        inputs, input_keys, pack_ctx, first_ctx, &prep_timings);
    const auto ms_start = Clock::now();
    const auto switched = crypto::modulus_switch_packed(
        packed, 64, p.phase_bits(), mean_numerator);
    prep_timings.modswitch_seconds = elapsed_seconds(ms_start);

    // Round 1: Shared Stage 0 (+ Scheme Switch for RLWE)
    bootstrap::BootstrapProfile shared_profile;
    std::optional<bootstrap::RlweStage1Controls> rlwe_controls;
    std::optional<bootstrap::NtruStage1Controls> ntru_controls;
    if (p.backend == params::BackendKind::Rlwe) {
      rlwe_controls = bootstrap::rlwe_prepare_stage1(
          *crt, switched.mask, *rlwe_bk, core_ctx, &shared_profile);
    } else {
      ntru_controls = bootstrap::ntru_prepare_stage1(
          *crt, switched.mask, *ntru_bk, core_ctx, &shared_profile);
    }

    // Round 1: Stage 1 evaluation for t = 1..multilut LUT families
    ResidualStats round1_residuals;
    std::vector<crypto::LweCiphertext> chain_inputs;
    std::vector<MultiLutSnapshot> multilut_snapshots;
    double cumulative_stage1_s = 0.0;
    double cumulative_extract_s = 0.0;
    double t1_stage1_s = 0.0;
    double t1_extract_s = 0.0;
    bootstrap::BootstrapProfile t1_stage1_profile;

    for (std::size_t family = 0; family < opt.multilut; ++family) {
      const auto luts = make_luts(batch, p.N, p.precision, family);
      bootstrap::BootstrapProfile s1_prof;
      std::vector<crypto::LweCiphertext> extracted;
      double s1_s = 0.0;
      double ext_s = 0.0;

      if (p.backend == params::BackendKind::Rlwe) {
        const auto t0 = Clock::now();
        const auto res = bootstrap::rlwe_evaluate_stage1(
            *crt, switched.body, luts, *rlwe_controls, *rlwe_bk, core_ctx,
            &s1_prof);
        s1_s = elapsed_seconds(t0);
        const auto t1 = Clock::now();
        extracted = crypto::extract_lwe_batch_from_rlwe(res, core_ctx);
        ext_s = elapsed_seconds(t1);
      } else {
        const auto t0 = Clock::now();
        const auto res = bootstrap::ntru_evaluate_stage1(
            *crt, switched.body, luts, *ntru_controls, *ntru_bk, core_ctx,
            &s1_prof);
        s1_s = elapsed_seconds(t0);
        const auto t1 = Clock::now();
        extracted = crypto::extract_lwe_batch_from_ntru(res, core_ctx);
        ext_s = elapsed_seconds(t1);
      }

      cumulative_stage1_s += s1_s;
      cumulative_extract_s += ext_s;
      if (family == 0) {
        t1_stage1_s = s1_s;
        t1_extract_s = ext_s;
        t1_stage1_profile = s1_prof;
        if (opt.chain_rounds == 2) chain_inputs = extracted;
      }

      validate_lwe_outputs(extracted, messages, family, p.precision,
                           core_secret_span, core_ctx, round1_residuals);

      const std::size_t t = family + 1;
      if (std::has_single_bit(t)) {
        const double cum_online =
            prep_timings.total_seconds() + shared_profile.stage0_seconds +
            shared_profile.scheme_switch_seconds + cumulative_stage1_s +
            cumulative_extract_s;
        MultiLutSnapshot snap{
            .t = t,
            .cumulative_online_s = cum_online,
            .cumulative_stage1_s = cumulative_stage1_s,
            .cumulative_extract_s = cumulative_extract_s,
            .ms_per_input = cum_online * 1000.0 / static_cast<double>(batch),
            .ms_per_output =
                cum_online * 1000.0 / static_cast<double>(batch * t),
            .checked = round1_residuals.count,
            .failures = round1_residuals.failures,
        };
        multilut_snapshots.push_back(snap);
        std::cout << "multilut t=" << t << " online_s=" << cum_online
                  << " ms_per_input=" << snap.ms_per_input
                  << " ms_per_output=" << snap.ms_per_output
                  << " checked=" << snap.checked
                  << " failures=" << snap.failures << '\n'
                  << std::flush;
      }
    }

    const double single_online_s =
        prep_timings.total_seconds() + shared_profile.stage0_seconds +
        shared_profile.scheme_switch_seconds + t1_stage1_s + t1_extract_s;
    std::cout << "timing pre_s=" << prep_timings.total_seconds()
              << " rs_s=" << prep_timings.ring_switch_seconds
              << " pack_s=" << prep_timings.packing_seconds
              << " subks_s=" << prep_timings.subring_ks_seconds
              << " modswitch_s=" << prep_timings.modswitch_seconds
              << " stage0_s=" << shared_profile.stage0_seconds
              << " ss_s=" << shared_profile.scheme_switch_seconds
              << " stage1_s=" << t1_stage1_s << " extract_s=" << t1_extract_s
              << " online_s=" << single_online_s
              << " amortized_ms="
              << single_online_s * 1000.0 / static_cast<double>(batch)
              << " failures=" << round1_residuals.failures
              << " stddev=" << round1_residuals.stddev()
              << " max_abs=" << static_cast<double>(round1_residuals.max_abs)
              << '\n';

    // Round 2 (chained bootstrapping)
    ResidualStats round2_residuals;
    double round2_online_s = 0.0;
    if (opt.chain_rounds == 2) {
      const auto r2_start = Clock::now();
      const auto r2_packed = crypto::prepare_unified_input(
          chain_inputs, input_keys, pack_ctx, first_ctx);
      const auto r2_switched = crypto::modulus_switch_packed(
          r2_packed, 64, p.phase_bits(), mean_numerator);
      const auto r2_luts = make_luts(batch, p.N, p.precision, 1);
      std::vector<crypto::LweCiphertext> r2_extracted;
      if (p.backend == params::BackendKind::Rlwe) {
        const auto r2_res = bootstrap::rlwe_bootstrap(
            *crt, r2_switched.mask, r2_switched.body, r2_luts, *rlwe_bk,
            core_ctx);
        r2_extracted = crypto::extract_lwe_batch_from_rlwe(r2_res, core_ctx);
      } else {
        const auto r2_res = bootstrap::ntru_bootstrap(
            *crt, r2_switched.mask, r2_switched.body, r2_luts, *ntru_bk,
            core_ctx);
        r2_extracted = crypto::extract_lwe_batch_from_ntru(r2_res, core_ctx);
      }
      round2_online_s = elapsed_seconds(r2_start);
      std::vector<u64> r1_expected(batch);
      for (std::size_t i = 0; i < batch; ++i) {
        r1_expected[i] = function_value(i, 0, messages[i], msg_mask);
      }
      validate_lwe_outputs(r2_extracted, r1_expected, 1, p.precision,
                           core_secret_span, core_ctx, round2_residuals);
      std::cout << "chained round2_s=" << round2_online_s
                << " checked=" << round2_residuals.count
                << " failures=" << round2_residuals.failures
                << " stddev=" << round2_residuals.stddev()
                << " max_abs=" << static_cast<double>(round2_residuals.max_abs)
                << '\n';
    }

    const u64 peak_rss = get_peak_rss_bytes();
    std::cout << "peak_rss_bytes=" << peak_rss << '\n';

    // Write structured JSON report if requested
    if (!opt.json_out.empty()) {
      std::ofstream jf(opt.json_out);
      if (!jf) {
        throw std::runtime_error("cannot open JSON output file: " +
                                 opt.json_out);
      }
      jf << std::setprecision(12);
      jf << "{\n";
      jf << "  \"config\": {\n"
         << "    \"set\": \"" << json_escape(p.name) << "\",\n"
         << "    \"group\": \"" << json_escape(p.group) << "\",\n"
         << "    \"backend\": \"" << params::backend_name(p.backend) << "\",\n"
         << "    \"fft_backend\": \"" << DYADOCHE_FFT_BACKEND << "\",\n"
         << "    \"crt\": \"" << algebra::carrier_name(opt.crt) << "\",\n"
         << "    \"crt_family\": \"" << crt->family() << "\",\n"
         << "    \"n\": " << p.first.n << ",\n"
         << "    \"n_pack\": " << p.packing.n_pack << ",\n"
         << "    \"N\": " << p.N << ",\n"
         << "    \"precision\": " << p.precision << ",\n"
         << "    \"first_secret\": \""
         << crypto::secret_dist_name(p.first.secret_dist) << "\",\n"
         << "    \"first_h\": " << p.first.h << ",\n"
         << "    \"mean_compensated\": " << (mean_numerator != 0 ? "true" : "false")
         << ",\n"
         << "    \"second_secret\": \""
         << crypto::secret_dist_name(p.second_secret_dist) << "\",\n"
         << "    \"sigma\": " << p.sigma << ",\n"
         << "    \"window\": " << p.window << ",\n"
         << "    \"lmk_stage0\": " << (opt.lmk_stage0 ? "true" : "false") << ",\n"
         << "    \"multilut\": " << opt.multilut << ",\n"
         << "    \"chain_rounds\": " << opt.chain_rounds << ",\n"
         << "    \"seed\": " << opt.seed << ",\n"
         << "    \"security_bits\": " << p.security_bits << "\n"
         << "  },\n";
      jf << "  \"crt_stats\": {\n"
         << "    \"degree\": " << stats.degree << ",\n"
         << "    \"width\": " << stats.width << ",\n"
         << "    \"stage0_max_fan_in\": " << stats.stage0_max_fan_in << ",\n"
         << "    \"stage0_total_nnz\": " << stats.stage0_total_nnz << ",\n"
         << "    \"stage1_max_fan_in\": " << stats.stage1_max_fan_in << ",\n"
         << "    \"stage1_total_nnz\": " << stats.stage1_total_nnz << ",\n"
         << "    \"plan_build_s\": " << plan_s << "\n"
         << "  },\n";
      jf << "  \"keys\": {\n"
         << "    \"keygen_total_s\": " << total_keygen_s << ",\n"
         << "    \"input_key_s\": " << input_key_s << ",\n"
         << "    \"br_key_s\": " << br_key_s << ",\n"
         << "    \"brk0_count\": " << brk0_count << ",\n"
         << "    \"atk0_count\": " << atk0_count << ",\n"
         << "    \"atk1_count\": " << atk1_count << ",\n"
         << "    \"brk0_bytes\": " << brk0_bytes << ",\n"
         << "    \"atk0_bytes\": " << atk0_bytes << ",\n"
         << "    \"atk1_bytes\": " << atk1_bytes << ",\n"
         << "    \"aux_bytes\": " << aux_bytes << ",\n"
         << "    \"core_bytes\": " << core_key_bytes << ",\n"
         << "    \"ring_switch_bytes\": " << input_keys.ring_switch_bytes() << ",\n"
         << "    \"revtrace_bytes\": " << input_keys.revtrace_bytes() << ",\n"
         << "    \"subring_ks_bytes\": " << input_keys.subring_ks_bytes() << ",\n"
         << "    \"input_prep_bytes\": " << input_keys.total_bytes() << ",\n"
         << "    \"total_bytes\": " << total_key_bytes << "\n"
         << "  },\n";
      jf << "  \"timings_single_lut\": {\n"
         << "    \"ring_switch_s\": " << prep_timings.ring_switch_seconds << ",\n"
         << "    \"revtrace_s\": " << prep_timings.packing_seconds << ",\n"
         << "    \"subring_ks_s\": " << prep_timings.subring_ks_seconds << ",\n"
         << "    \"modswitch_s\": " << prep_timings.modswitch_seconds << ",\n"
         << "    \"input_prep_total_s\": " << prep_timings.total_seconds() << ",\n"
         << "    \"stage0_s\": " << shared_profile.stage0_seconds << ",\n"
         << "    \"scheme_switch_s\": " << shared_profile.scheme_switch_seconds << ",\n"
         << "    \"stage1_s\": " << t1_stage1_s << ",\n"
         << "    \"extract_s\": " << t1_extract_s << ",\n"
         << "    \"online_total_s\": " << single_online_s << ",\n"
         << "    \"amortized_ms_per_input\": "
         << single_online_s * 1000.0 / static_cast<double>(batch) << "\n"
         << "  },\n";
      jf << "  \"operation_counts\": {\n"
         << "    \"stage0_ep_per_level\": " << shared_profile.stage0_external_products << ",\n"
         << "    \"stage0_at_per_level\": " << shared_profile.stage0_automorphisms << ",\n"
         << "    \"stage0_max_ep_per_level\": " << shared_profile.stage0_max_external_products << ",\n"
         << "    \"stage0_max_at_per_level\": " << shared_profile.stage0_max_automorphisms << ",\n"
         << "    \"scheme_switch_products\": " << shared_profile.scheme_switch_products << ",\n"
         << "    \"stage1_ep\": " << t1_stage1_profile.stage1_external_products << ",\n"
         << "    \"stage1_at\": " << t1_stage1_profile.stage1_automorphisms << ",\n"
         << "    \"stage1_max_ep\": " << t1_stage1_profile.stage1_max_external_products << ",\n"
         << "    \"stage1_max_at\": " << t1_stage1_profile.stage1_max_automorphisms << "\n"
         << "  },\n";
      jf << "  \"multilut\": [\n";
      for (std::size_t i = 0; i < multilut_snapshots.size(); ++i) {
        const auto& s = multilut_snapshots[i];
        jf << "    {\"t\": " << s.t
           << ", \"online_s\": " << s.cumulative_online_s
           << ", \"stage1_s\": " << s.cumulative_stage1_s
           << ", \"extract_s\": " << s.cumulative_extract_s
           << ", \"ms_per_input\": " << s.ms_per_input
           << ", \"ms_per_output\": " << s.ms_per_output
           << ", \"checked\": " << s.checked
           << ", \"failures\": " << s.failures << "}"
           << (i + 1 < multilut_snapshots.size() ? "," : "") << "\n";
      }
      jf << "  ],\n";
      jf << "  \"validation\": {\n"
         << "    \"round1_checked\": " << round1_residuals.count << ",\n"
         << "    \"round1_failures\": " << round1_residuals.failures << ",\n"
         << "    \"round1_stddev\": " << round1_residuals.stddev() << ",\n"
         << "    \"round1_max_abs\": " << static_cast<double>(round1_residuals.max_abs) << ",\n"
         << "    \"round2_enabled\": " << (opt.chain_rounds == 2 ? "true" : "false") << ",\n"
         << "    \"round2_s\": " << round2_online_s << ",\n"
         << "    \"round2_checked\": " << round2_residuals.count << ",\n"
         << "    \"round2_failures\": " << round2_residuals.failures << ",\n"
         << "    \"round2_stddev\": " << round2_residuals.stddev() << ",\n"
         << "    \"round2_max_abs\": " << static_cast<double>(round2_residuals.max_abs) << "\n"
         << "  },\n";
      jf << "  \"peak_rss_bytes\": " << peak_rss << "\n";
      jf << "}\n";
    }

    return (round1_residuals.failures == 0 && round2_residuals.failures == 0)
               ? 0
               : 2;
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
  }
}
