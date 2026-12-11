#include "fft/fft_backend.hpp"

#include "spqlios-fft.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

#if defined(__i386__) || defined(__x86_64__)
#include <immintrin.h>
#endif

namespace dyadoche::fft {
namespace {

[[nodiscard]] bool is_power_of_two(std::size_t value) {
  return value != 0 && (value & (value - 1)) == 0;
}

void require_size(std::size_t actual, std::size_t expected,
                  const char* message) {
  if (actual != expected) throw std::invalid_argument(message);
}

std::uint64_t rounded_double_to_torus(double rounded,
                                      std::uint32_t output_shift) {
  if (rounded == 0.0) return 0;
  if (rounded >= -0x1p63 && rounded < 0x1p63) {
    return static_cast<std::uint64_t>(static_cast<std::int64_t>(rounded))
           << output_shift;
  }

  const std::uint64_t bits = std::bit_cast<std::uint64_t>(rounded);
  constexpr std::uint64_t mantissa_mask = 0x000fffffffffffffULL;
  constexpr std::uint64_t implicit_bit = 0x0010000000000000ULL;
  constexpr std::uint64_t exponent_mask = 0x7ffULL;
  const std::uint64_t exponent = (bits >> 52) & exponent_mask;
  if (exponent == 0 || exponent == exponent_mask) return 0;

  const std::uint64_t mantissa = (bits & mantissa_mask) | implicit_bit;
  const int shift =
      static_cast<int>(exponent) - 1075 + static_cast<int>(output_shift);
  std::uint64_t value = 0;
  if (shift >= 0 && shift < 64) value = mantissa << shift;
  else if (shift < 0 && shift > -64) value = mantissa >> (-shift);
  return (bits >> 63) ? std::uint64_t{0} - value : value;
}

double round_to_nearest_even(double value) {
  const std::uint64_t bits = std::bit_cast<std::uint64_t>(value);
  const std::uint64_t exponent = (bits >> 52) & 0x7ffULL;
  if (exponent == 0x7ffULL || exponent >= 1075) return value;
  if (exponent < 1022) return 0.0;

  const std::uint64_t significand =
      (bits & 0x000fffffffffffffULL) | 0x0010000000000000ULL;
  const unsigned fractional_bits = static_cast<unsigned>(1075 - exponent);
  std::uint64_t integer = significand >> fractional_bits;
  const std::uint64_t remainder =
      significand & ((std::uint64_t{1} << fractional_bits) - 1);
  const std::uint64_t halfway = std::uint64_t{1} << (fractional_bits - 1);
  if (remainder > halfway || (remainder == halfway && (integer & 1) != 0)) {
    ++integer;
  }
  const double rounded = static_cast<double>(integer);
  return (bits >> 63) ? -rounded : rounded;
}

void recover_torus_scalar(std::span<Torus64> coefficients,
                          std::span<const double> values,
                          std::uint32_t output_shift, bool add,
                          std::size_t begin = 0) {
  if (add) {
    for (std::size_t i = begin; i < values.size(); ++i) {
      const double rounded = round_to_nearest_even(values[i]);
      coefficients[i] += rounded_double_to_torus(rounded, output_shift);
    }
  } else {
    for (std::size_t i = begin; i < values.size(); ++i) {
      const double rounded = round_to_nearest_even(values[i]);
      coefficients[i] = rounded_double_to_torus(rounded, output_shift);
    }
  }
}

#if (defined(__GNUC__) || defined(__clang__)) && \
    (defined(__i386__) || defined(__x86_64__))

#if !defined(DYADOCHE_SPQLIOS_AVX512)
template <bool Add>
__attribute__((target("avx2")))
void recover_torus_avx2(std::span<Torus64> coefficients,
                        std::span<const double> values,
                        std::uint32_t output_shift) {
  constexpr std::uint64_t mantissa_mask = 0x000fffffffffffffULL;
  constexpr std::uint64_t implicit_bit = 0x0010000000000000ULL;
  constexpr std::uint64_t exponent_mask = 0x7ffULL;
  const __m256i zero = _mm256_setzero_si256();
  const __m256i exponent_limit = _mm256_set1_epi64x(0x7ff);
  const __m256i exponent_bits = _mm256_set1_epi64x(exponent_mask);
  const __m256i mantissa_bits = _mm256_set1_epi64x(mantissa_mask);
  const __m256i hidden_bit = _mm256_set1_epi64x(implicit_bit);
  const __m256i exponent_bias =
      _mm256_set1_epi64x(static_cast<std::int64_t>(output_shift) - 1075);

  std::size_t i = 0;
  for (; i + 4 <= values.size(); i += 4) {
    const __m256d input = _mm256_loadu_pd(values.data() + i);
    const __m256d rounded = _mm256_round_pd(
        input, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256i bits = _mm256_castpd_si256(rounded);
    const __m256i exponent =
        _mm256_and_si256(_mm256_srli_epi64(bits, 52), exponent_bits);
    const __m256i mantissa =
        _mm256_or_si256(_mm256_and_si256(bits, mantissa_bits), hidden_bit);
    const __m256i shift = _mm256_add_epi64(exponent, exponent_bias);
    const __m256i left = _mm256_sllv_epi64(mantissa, shift);
    const __m256i right =
        _mm256_srlv_epi64(mantissa, _mm256_sub_epi64(zero, shift));
    __m256i value = _mm256_or_si256(left, right);

    const __m256i valid_exponent = _mm256_and_si256(
        _mm256_cmpgt_epi64(exponent, zero),
        _mm256_cmpgt_epi64(exponent_limit, exponent));
    value = _mm256_and_si256(value, valid_exponent);

    const __m256i sign_bit = _mm256_srli_epi64(bits, 63);
    const __m256i sign_mask = _mm256_sub_epi64(zero, sign_bit);
    value = _mm256_sub_epi64(_mm256_xor_si256(value, sign_mask), sign_mask);
    if constexpr (Add) {
      value = _mm256_add_epi64(
          value, _mm256_loadu_si256(
                     reinterpret_cast<const __m256i*>(coefficients.data() + i)));
    }
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(coefficients.data() + i),
                        value);
  }
  recover_torus_scalar(coefficients, values, output_shift, Add, i);
}
#endif

#if defined(DYADOCHE_SPQLIOS_AVX512)
template <bool Add>
__attribute__((target("avx512f,avx512dq,avx512vl")))
void recover_torus_avx512(std::span<Torus64> coefficients,
                          std::span<const double> values,
                          std::uint32_t output_shift) {
  constexpr std::uint64_t mantissa_mask = 0x000fffffffffffffULL;
  constexpr std::uint64_t implicit_bit = 0x0010000000000000ULL;
  constexpr std::uint64_t exponent_mask = 0x7ffULL;
  const __m512i zero = _mm512_setzero_si512();
  const __m512i exponent_limit = _mm512_set1_epi64(0x7ff);
  const __m512i exponent_bits = _mm512_set1_epi64(exponent_mask);
  const __m512i mantissa_bits = _mm512_set1_epi64(mantissa_mask);
  const __m512i hidden_bit = _mm512_set1_epi64(implicit_bit);
  const __m512i exponent_bias =
      _mm512_set1_epi64(static_cast<std::int64_t>(output_shift) - 1075);

  std::size_t i = 0;
  for (; i + 8 <= values.size(); i += 8) {
    const __m512d input = _mm512_loadu_pd(values.data() + i);
    const __m512d rounded = _mm512_roundscale_pd(
        input, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m512i bits = _mm512_castpd_si512(rounded);
    const __m512i exponent =
        _mm512_and_si512(_mm512_srli_epi64(bits, 52), exponent_bits);
    const __m512i mantissa =
        _mm512_or_si512(_mm512_and_si512(bits, mantissa_bits), hidden_bit);
    const __m512i shift = _mm512_add_epi64(exponent, exponent_bias);
    const __m512i left = _mm512_sllv_epi64(mantissa, shift);
    const __m512i right =
        _mm512_srlv_epi64(mantissa, _mm512_sub_epi64(zero, shift));
    __m512i value = _mm512_or_si512(left, right);

    const __mmask8 valid_exponent =
        _mm512_cmpneq_epi64_mask(exponent, zero) &
        _mm512_cmplt_epi64_mask(exponent, exponent_limit);
    value = _mm512_maskz_mov_epi64(valid_exponent, value);

    const __m512i sign_bit = _mm512_srli_epi64(bits, 63);
    const __m512i sign_mask = _mm512_sub_epi64(zero, sign_bit);
    value = _mm512_sub_epi64(_mm512_xor_si512(value, sign_mask), sign_mask);
    if constexpr (Add) {
      value = _mm512_add_epi64(value, _mm512_loadu_si512(coefficients.data() + i));
    }
    _mm512_storeu_si512(coefficients.data() + i, value);
  }
  recover_torus_scalar(coefficients, values, output_shift, Add, i);
}
#endif

#endif

}  // namespace

SplitPlan SplitPlan::from_widths(std::initializer_list<std::uint32_t> widths) {
  SplitPlan plan;
  std::uint32_t offset = 0;
  for (const std::uint32_t bits : widths) {
    if (bits == 0 || bits > 53 || offset + bits > 64) {
      throw std::invalid_argument("invalid SplitPlan limb widths");
    }
    plan.limbs_.push_back({offset, bits});
    offset += bits;
  }
  if (offset != 64) {
    throw std::invalid_argument("SplitPlan limb widths must sum to 64");
  }
  return plan;
}

namespace detail {

void recover_torus_from_doubles(std::span<Torus64> coefficients,
                                std::span<const double> values,
                                std::uint32_t output_shift, bool add) {
  require_size(coefficients.size(), values.size(),
               "SPQLIOS recover vectors have different sizes");
  if (output_shift >= 64) {
    throw std::invalid_argument("SPQLIOS output shift must be below 64");
  }
#if defined(DYADOCHE_SPQLIOS_AVX512) && \
    (defined(__GNUC__) || defined(__clang__)) && \
    (defined(__i386__) || defined(__x86_64__))
  if (add) recover_torus_avx512<true>(coefficients, values, output_shift);
  else recover_torus_avx512<false>(coefficients, values, output_shift);
#elif (defined(__GNUC__) || defined(__clang__)) && \
      (defined(__i386__) || defined(__x86_64__))
  if (__builtin_cpu_supports("avx2")) {
    if (add) recover_torus_avx2<true>(coefficients, values, output_shift);
    else recover_torus_avx2<false>(coefficients, values, output_shift);
  } else {
    recover_torus_scalar(coefficients, values, output_shift, add);
  }
#else
  recover_torus_scalar(coefficients, values, output_shift, add);
#endif
}

}  // namespace detail

SpqliosBackend::SpqliosBackend(std::size_t degree) : degree_(degree) {
#if defined(DYADOCHE_SPQLIOS_AVX512)
  constexpr std::size_t minimum_degree = 32;
#else
  constexpr std::size_t minimum_degree = 16;
#endif
  if (degree < minimum_degree || !is_power_of_two(degree) ||
      degree >
          static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
    throw std::invalid_argument(
        "SPQLIOS degree must be a supported power of two");
  }
  forward_table_ = new_ifft_table(static_cast<std::int32_t>(degree));
  inverse_table_ = new_fft_table(static_cast<std::int32_t>(degree));
  if (forward_table_ == nullptr || inverse_table_ == nullptr) {
    throw std::runtime_error("failed to initialize SPQLIOS tables");
  }
  forward_buffer_ = ifft_table_get_buffer(forward_table_);
  inverse_buffer_ = fft_table_get_buffer(inverse_table_);
}

SpqliosBackend::~SpqliosBackend() {
  delete_ifft_table(forward_table_);
  delete_fft_table(inverse_table_);
}

void SpqliosBackend::forward_signed(
    std::span<double> spectrum, std::span<const SignedDigit64> coefficients) {
  require_size(spectrum.size(), degree_, "SPQLIOS spectrum has wrong size");
  const std::span<const double> transformed = forward_signed_view(coefficients);
  std::memcpy(spectrum.data(), transformed.data(), degree_ * sizeof(double));
}

std::span<const double> SpqliosBackend::forward_signed_view(
    std::span<const SignedDigit64> coefficients) {
  require_size(coefficients.size(), degree_,
               "SPQLIOS coefficient vector has wrong size");
  for (std::size_t i = 0; i < degree_; ++i) {
    forward_buffer_[i] =
        static_cast<double>(static_cast<std::int64_t>(coefficients[i]));
  }
  ::ifft(forward_table_, forward_buffer_);
  return std::span<const double>(forward_buffer_, degree_);
}

std::span<double> SpqliosBackend::inverse_workspace() {
  return std::span<double>(inverse_buffer_, degree_);
}

template <bool Add>
void SpqliosBackend::multiply_impl(std::span<double> accumulator,
                                   std::span<const double> lhs,
                                   std::span<const double> rhs) const {
  require_size(accumulator.size(), degree_,
               "SPQLIOS accumulator has wrong size");
  require_size(lhs.size(), degree_, "SPQLIOS left spectrum has wrong size");
  require_size(rhs.size(), degree_, "SPQLIOS right spectrum has wrong size");
  const std::size_t half = degree_ / 2;
#if defined(DYADOCHE_SPQLIOS_AVX512)
  std::size_t i = 0;
  for (; i + 8 <= half; i += 8) {
    const __m512d ar = _mm512_loadu_pd(lhs.data() + i);
    const __m512d ai = _mm512_loadu_pd(lhs.data() + half + i);
    const __m512d br = _mm512_loadu_pd(rhs.data() + i);
    const __m512d bi = _mm512_loadu_pd(rhs.data() + half + i);
    const __m512d real_product =
        _mm512_fmsub_pd(ar, br, _mm512_mul_pd(ai, bi));
    const __m512d imag_product =
        _mm512_fmadd_pd(ar, bi, _mm512_mul_pd(ai, br));
    if constexpr (Add) {
      const __m512d old_re = _mm512_loadu_pd(accumulator.data() + i);
      const __m512d old_im = _mm512_loadu_pd(accumulator.data() + half + i);
      _mm512_storeu_pd(accumulator.data() + i,
                       _mm512_add_pd(old_re, real_product));
      _mm512_storeu_pd(accumulator.data() + half + i,
                       _mm512_add_pd(old_im, imag_product));
    } else {
      _mm512_storeu_pd(accumulator.data() + i, real_product);
      _mm512_storeu_pd(accumulator.data() + half + i, imag_product);
    }
  }
  for (; i < half; ++i) {
#else
  for (std::size_t i = 0; i < half; ++i) {
#endif
    const double ar = lhs[i];
    const double ai = lhs[i + half];
    const double br = rhs[i];
    const double bi = rhs[i + half];
    if constexpr (Add) {
      accumulator[i] += ar * br - ai * bi;
      accumulator[i + half] += ar * bi + ai * br;
    } else {
      accumulator[i] = ar * br - ai * bi;
      accumulator[i + half] = ar * bi + ai * br;
    }
  }
}

void SpqliosBackend::multiply(std::span<double> output,
                              std::span<const double> lhs,
                              std::span<const double> rhs) const {
  multiply_impl<false>(output, lhs, rhs);
}

void SpqliosBackend::multiply_add(std::span<double> accumulator,
                                  std::span<const double> lhs,
                                  std::span<const double> rhs) const {
  multiply_impl<true>(accumulator, lhs, rhs);
}

void SpqliosBackend::inverse_add(std::span<Torus64> coefficients,
                                 std::span<const double> spectrum,
                                 std::uint32_t output_shift) {
  inverse_recover(coefficients, spectrum, output_shift, true);
}

void SpqliosBackend::inverse_overwrite(std::span<Torus64> coefficients,
                                       std::span<const double> spectrum,
                                       std::uint32_t output_shift) {
  inverse_recover(coefficients, spectrum, output_shift, false);
}

void SpqliosBackend::inverse_recover(std::span<Torus64> coefficients,
                                     std::span<const double> spectrum,
                                     std::uint32_t output_shift, bool add) {
  require_size(coefficients.size(), degree_,
               "SPQLIOS coefficient vector has wrong size");
  require_size(spectrum.size(), degree_, "SPQLIOS spectrum has wrong size");
  if (output_shift >= 64) {
    throw std::invalid_argument("SPQLIOS output shift must be below 64");
  }
  const double scale = 2.0 / static_cast<double>(degree_);
  for (std::size_t i = 0; i < degree_; ++i) {
    inverse_buffer_[i] = spectrum[i] * scale;
  }
  transform_inverse_buffer(coefficients, output_shift, add);
}

void SpqliosBackend::inverse_workspace_overwrite(
    std::span<Torus64> coefficients, std::uint32_t output_shift) {
  require_size(coefficients.size(), degree_,
               "SPQLIOS coefficient vector has wrong size");
  if (output_shift >= 64) {
    throw std::invalid_argument("SPQLIOS output shift must be below 64");
  }
  const double scale = 2.0 / static_cast<double>(degree_);
  for (std::size_t i = 0; i < degree_; ++i) inverse_buffer_[i] *= scale;
  transform_inverse_buffer(coefficients, output_shift, false);
}

void SpqliosBackend::inverse_add_prescaled(std::span<Torus64> coefficients,
                                           std::span<const double> spectrum,
                                           std::uint32_t output_shift) {
  require_size(coefficients.size(), degree_,
               "SPQLIOS coefficient vector has wrong size");
  require_size(spectrum.size(), degree_, "SPQLIOS spectrum has wrong size");
  if (output_shift >= 64) {
    throw std::invalid_argument("SPQLIOS output shift must be below 64");
  }
  if (spectrum.data() != inverse_buffer_) {
    std::memmove(inverse_buffer_, spectrum.data(), degree_ * sizeof(double));
  }
  transform_inverse_buffer(coefficients, output_shift, true);
}

void SpqliosBackend::inverse_workspace_overwrite_prescaled(
    std::span<Torus64> coefficients, std::uint32_t output_shift) {
  require_size(coefficients.size(), degree_,
               "SPQLIOS coefficient vector has wrong size");
  if (output_shift >= 64) {
    throw std::invalid_argument("SPQLIOS output shift must be below 64");
  }
  transform_inverse_buffer(coefficients, output_shift, false);
}

void SpqliosBackend::transform_inverse_buffer(std::span<Torus64> coefficients,
                                              std::uint32_t output_shift,
                                              bool add) {
  ::fft(inverse_table_, inverse_buffer_);
  detail::recover_torus_from_doubles(
      coefficients, std::span<const double>(inverse_buffer_, degree_),
      output_shift, add);
}

}  // namespace dyadoche::fft
