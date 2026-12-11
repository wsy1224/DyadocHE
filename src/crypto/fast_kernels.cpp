#include "crypto/fast_kernels.hpp"

#include "spqlios-fft.h"

#include <algorithm>
#include <memory>
#include <stdexcept>
#include <unordered_map>

#if defined(DYADOCHE_SPQLIOS_AVX512) && \
    (defined(__GNUC__) || defined(__clang__)) && \
    (defined(__x86_64__) || defined(__i386__))
#include <immintrin.h>
#define DYADOCHE_HAS_AVX512 1
#endif

namespace dyadoche::crypto {
namespace {

constexpr std::size_t vector_lanes = SpectrumLine::width;
constexpr std::size_t tile_complex = 64;

struct FftTables {
  explicit FftTables(std::int32_t degree)
      : forward(::new_ifft_table(degree), ::delete_ifft_table),
        inverse(::new_fft_table(degree), ::delete_fft_table) {}

  std::unique_ptr<void, decltype(&::delete_ifft_table)> forward;
  std::unique_ptr<void, decltype(&::delete_fft_table)> inverse;
};

struct ProductWorkspace {
  std::unordered_map<std::size_t, FftTables> tables;
  ScratchBuffer<double> digit_spectra;
  ScratchBuffer<double> accumulator_spectra;
  ScratchBuffer<std::uint64_t> permuted_masks;
  Polynomial permuted_body;
  Polynomial rotation;
};

thread_local ProductWorkspace workspace;

const FftTables& fft_tables(std::size_t degree) {
  return workspace.tables.try_emplace(degree, static_cast<std::int32_t>(degree))
      .first->second;
}

template <typename T>
std::span<T> acquire_aligned(ScratchBuffer<T>& buffer, std::size_t count) {
  constexpr std::size_t alignment = 64;
  const auto storage = buffer.acquire(count + alignment / sizeof(T) - 1);
  void* start = storage.data();
  auto bytes = storage.size_bytes();
  return {static_cast<T*>(
              std::align(alignment, count * sizeof(T), start, bytes)),
          count};
}

void validate_gadget(Gadget gadget, const RlweContext& context) {
  if (gadget.levels == 0 || gadget.base_bits == 0 || gadget.base_bits >= 64 ||
      gadget.levels > context.modulus_bits() / gadget.base_bits) {
    throw std::invalid_argument("invalid fast kernel gadget");
  }
}

void validate_sample(const RlweCiphertext& sample, std::size_t degree) {
  if (sample.a.size() != degree || sample.b.size() != degree) {
    throw std::invalid_argument("RLWE coefficient sample has wrong degree");
  }
}

void validate_samples(const RlevCiphertext& ciphertext, std::size_t levels,
                      std::size_t degree) {
  if (ciphertext.samples.size() != levels) {
    throw std::invalid_argument("fast RLEV kernel requires coefficient samples");
  }
  for (const auto& sample : ciphertext.samples) validate_sample(sample, degree);
}

void validate_ntru_sample(const NtruCiphertext& sample, std::size_t degree) {
  if (sample.coefficients.size() != degree) {
    throw std::invalid_argument("NTRU coefficient sample has wrong degree");
  }
}

void validate_ntru_samples(const NlevCiphertext& ciphertext, std::size_t levels,
                           std::size_t degree) {
  if (ciphertext.samples.size() != levels) {
    throw std::invalid_argument("fast NLEV kernel requires coefficient samples");
  }
  for (const auto& sample : ciphertext.samples) {
    validate_ntru_sample(sample, degree);
  }
}

std::size_t rlev_spectrum_line_count(Gadget gadget,
                                     fft::FftProductPolicy policy,
                                     std::size_t degree) {
  return static_cast<std::size_t>(gadget.levels) * 2 * policy.limb_count() *
         (degree / vector_lanes);
}

std::size_t nlev_spectrum_line_count(Gadget gadget,
                                     fft::FftProductPolicy policy,
                                     std::size_t degree) {
  return static_cast<std::size_t>(gadget.levels) * policy.limb_count() *
         (degree / vector_lanes);
}

void validate_rlev_cache(const FastRlevCache& key, const RlweContext& context) {
  validate_gadget(key.gadget, context);
  if (!key.policy.valid() || key.degree != context.degree() ||
      key.modulus_bits != context.modulus_bits() ||
      key.spectra.size() !=
          rlev_spectrum_line_count(key.gadget, key.policy, key.degree)) {
    throw std::invalid_argument("fast RLEV FFT cache shape mismatch");
  }
}

void validate_rgsw_cache(const FastRgswCache& key, const RlweContext& context) {
  if (key.gadget != key.negative_secret_message.gadget ||
      key.gadget != key.message.gadget ||
      key.policy != key.negative_secret_message.policy ||
      key.policy != key.message.policy) {
    throw std::invalid_argument("fast RGSW FFT cache shape mismatch");
  }
  validate_rlev_cache(key.negative_secret_message, context);
  validate_rlev_cache(key.message, context);
}

void validate_nlev_cache(const FastNlevCache& key, const RlweContext& context) {
  validate_gadget(key.gadget, context);
  if (!key.policy.valid() || key.degree != context.degree() ||
      key.modulus_bits != context.modulus_bits() ||
      key.spectra.size() !=
          nlev_spectrum_line_count(key.gadget, key.policy, key.degree)) {
    throw std::invalid_argument("fast NLEV FFT cache shape mismatch");
  }
}

template <std::size_t Channels>
struct ProductBuffers {
  ProductBuffers(std::size_t degree, std::size_t count)
      : degree(degree),
        count(count),
        stride(degree + 9 * vector_lanes),
        digits(acquire_aligned(workspace.digit_spectra, count * stride).data()),
        accumulators(acquire_aligned(workspace.accumulator_spectra,
                                     count * Channels * stride)
                         .data()) {}

  double* digit(std::size_t sample) const { return digits + sample * stride; }
  double* accumulator(std::size_t sample, std::size_t channel = 0) const {
    return accumulators + (sample * Channels + channel) * stride;
  }

  std::size_t degree;
  std::size_t count;
  std::size_t stride;
  double* digits;
  double* accumulators;
};

struct GadgetDecomposition {
  GadgetDecomposition(Gadget gadget, std::uint32_t modulus_bits)
      : half(std::uint64_t{1} << (gadget.base_bits - 1)),
        mask((std::uint64_t{1} << gadget.base_bits) - 1),
        modulus_mask(modulus_bits == 64 ? ~std::uint64_t{0}
                                        : (std::uint64_t{1} << modulus_bits) -
                                              1) {
    for (std::uint32_t level = 0; level < gadget.levels; ++level) {
      offset += std::uint64_t{1}
                << (modulus_bits - 1 - level * gadget.base_bits);
    }
    const auto ignored = modulus_bits - gadget.levels * gadget.base_bits;
    if (ignored != 0) offset += std::uint64_t{1} << (ignored - 1);
  }

  std::uint64_t offset = 0;
  std::uint64_t half;
  std::uint64_t mask;
  std::uint64_t modulus_mask;
};

void decompose_level_to_doubles(double* output,
                                std::span<const std::uint64_t> coefficients,
                                const GadgetDecomposition& decomposition,
                                std::uint32_t shift) {
#if defined(DYADOCHE_HAS_AVX512)
  const __m512i offset = _mm512_set1_epi64(decomposition.offset);
  const __m512i mask = _mm512_set1_epi64(decomposition.mask);
  const __m512i half = _mm512_set1_epi64(decomposition.half);
  const __m512i mod_mask = _mm512_set1_epi64(decomposition.modulus_mask);
  const __m512i shifts = _mm512_set1_epi64(shift);
  for (std::size_t i = 0; i < coefficients.size(); i += vector_lanes) {
    const __m512i value = _mm512_loadu_si512(coefficients.data() + i);
    const __m512i sum = _mm512_and_si512(_mm512_add_epi64(value, offset), mod_mask);
    const __m512i shifted = _mm512_maskz_srlv_epi64(0xff, sum, shifts);
    const __m512i digit =
        _mm512_sub_epi64(_mm512_and_si512(shifted, mask), half);
    _mm512_store_pd(output + i, _mm512_maskz_cvtepi64_pd(0xff, digit));
  }
#else
  for (std::size_t i = 0; i < coefficients.size(); ++i) {
    const auto digit =
        ((((coefficients[i] + decomposition.offset) &
           decomposition.modulus_mask) >>
          shift) &
         decomposition.mask) -
        decomposition.half;
    output[i] = static_cast<double>(static_cast<std::int64_t>(digit));
  }
#endif
}

template <std::size_t Channels, bool Add, bool Batched>
void spectrum_mac(const ProductBuffers<Channels>& buffers,
                  const SpectrumLine* key) {
  const std::size_t half = buffers.degree / 2;
  const std::size_t tile_size = std::min(half, tile_complex);
  const std::size_t count = Batched ? buffers.count : 1;
  for (std::size_t tile = 0; tile < half; tile += tile_size) {
#if defined(DYADOCHE_HAS_AVX512)
    if (tile + tile_size < half) {
      const SpectrumLine* next_tile =
          key + 2 * Channels * (tile_size / vector_lanes);
      _mm_prefetch(reinterpret_cast<const char*>(next_tile), _MM_HINT_T0);
      _mm_prefetch(reinterpret_cast<const char*>(next_tile + 1), _MM_HINT_T0);
    }
#endif
    for (std::size_t channel = 0; channel < Channels; ++channel) {
      for (std::size_t i = tile; i < tile + tile_size; i += vector_lanes) {
#if defined(DYADOCHE_HAS_AVX512)
        const __m512d br = _mm512_load_pd(key[0].lanes);
        const __m512d bi = _mm512_load_pd(key[1].lanes);
        for (std::size_t sample = 0; sample < count; ++sample) {
          const double* digit = buffers.digit(sample);
          const __m512d ar = _mm512_load_pd(digit + i);
          const __m512d ai = _mm512_load_pd(digit + half + i);
          __m512d real = _mm512_fmsub_pd(ar, br, _mm512_mul_pd(ai, bi));
          __m512d imag = _mm512_fmadd_pd(ar, bi, _mm512_mul_pd(ai, br));
          double* accumulator = buffers.accumulator(sample, channel);
          if constexpr (Add) {
            real = _mm512_add_pd(_mm512_load_pd(accumulator + i), real);
            imag = _mm512_add_pd(_mm512_load_pd(accumulator + half + i), imag);
          }
          _mm512_store_pd(accumulator + i, real);
          _mm512_store_pd(accumulator + half + i, imag);
        }
#else
        for (std::size_t sample = 0; sample < count; ++sample) {
          const double* digit = buffers.digit(sample);
          double* accumulator = buffers.accumulator(sample, channel);
          for (std::size_t lane = 0; lane < vector_lanes; ++lane) {
            const std::size_t re = i + lane;
            const std::size_t im = re + half;
            const double ar = digit[re];
            const double ai = digit[im];
            const double br = key[0].lanes[lane];
            const double bi = key[1].lanes[lane];
            if constexpr (Add) {
              accumulator[re] += ar * br - ai * bi;
              accumulator[im] += ar * bi + ai * br;
            } else {
              accumulator[re] = ar * br - ai * bi;
              accumulator[im] = ar * bi + ai * br;
            }
          }
        }
#endif
        key += 2;
      }
    }
  }
}

template <std::size_t Channels, bool Batched, typename Cache,
          typename Coefficients>
void accumulate_cache(const ProductBuffers<Channels>& buffers,
                      const FftTables& tables, const Cache& key,
                      Coefficients coefficients, bool overwrite) {
  const GadgetDecomposition decomposition(key.gadget, key.modulus_bits);
  for (std::uint32_t level = 0; level < key.gadget.levels; ++level) {
    const auto shift = key.modulus_bits - (level + 1) * key.gadget.base_bits;
    const std::size_t count = Batched ? buffers.count : 1;
    for (std::size_t sample = 0; sample < count; ++sample) {
      double* digit = buffers.digit(sample);
      decompose_level_to_doubles(digit, coefficients(sample), decomposition,
                                 shift);
      ::ifft(tables.forward.get(), digit);
    }
    const auto* spectrum =
        key.spectra.data() + level * Channels * (key.degree / vector_lanes);
    if (overwrite && level == 0) {
      spectrum_mac<Channels, false, Batched>(buffers, spectrum);
    } else {
      spectrum_mac<Channels, true, Batched>(buffers, spectrum);
    }
  }
}

#if defined(DYADOCHE_HAS_AVX512)
__m512i torus_from_doubles(__m512d input, __m512i exponent_bias) {
  const __m512i zero = _mm512_setzero_si512();
  const __m512d rounded = _mm512_maskz_roundscale_pd(
      0xff, input, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  const __m512i bits = _mm512_castpd_si512(rounded);
  const __m512i exponent = _mm512_and_si512(
      _mm512_maskz_srli_epi64(0xff, bits, 52), _mm512_set1_epi64(0x7ff));
  const __m512i mantissa = _mm512_or_si512(
      _mm512_and_si512(bits, _mm512_set1_epi64(0x000fffffffffffffULL)),
      _mm512_set1_epi64(0x0010000000000000ULL));
  const __m512i shift = _mm512_add_epi64(exponent, exponent_bias);
  const __m512i left = _mm512_maskz_sllv_epi64(0xff, mantissa, shift);
  const __m512i right =
      _mm512_maskz_srlv_epi64(0xff, mantissa, _mm512_sub_epi64(zero, shift));
  const __mmask8 valid =
      _mm512_cmpneq_epi64_mask(exponent, zero) &
      _mm512_cmplt_epi64_mask(exponent, _mm512_set1_epi64(0x7ff));
  const __m512i value =
      _mm512_maskz_mov_epi64(valid, _mm512_or_si512(left, right));
  return _mm512_mask_sub_epi64(value, _mm512_movepi64_mask(bits), zero, value);
}
#endif

template <std::size_t Channels, bool Add>
void finish_rlwe_product(RlweCiphertext& output,
                         const ProductBuffers<Channels>& buffers,
                         std::size_t sample, const FftTables& tables,
                         const FastRlevCache& key, const RlweContext& context) {
  for (std::size_t channel = 0; channel < Channels; ++channel) {
    ::fft(tables.inverse.get(), buffers.accumulator(sample, channel));
  }
  const double* a_low = buffers.accumulator(sample, 0);
  const double* b_low = buffers.accumulator(sample, Channels / 2);
  const auto limb_shift = key.policy.low_limb_bits;
#if defined(DYADOCHE_HAS_AVX512)
  const __m512i low_bias = _mm512_set1_epi64(-1075);
  const __m512i high_bias =
      _mm512_set1_epi64(static_cast<std::int64_t>(limb_shift) - 1075);
  const __m512i modulus_mask = _mm512_set1_epi64(context.modulus_mask());
  for (std::size_t i = 0; i < buffers.degree; i += vector_lanes) {
    __m512i a = torus_from_doubles(_mm512_load_pd(a_low + i), low_bias);
    __m512i b = torus_from_doubles(_mm512_load_pd(b_low + i), low_bias);
    if constexpr (Channels == 4) {
      const double* a_high = buffers.accumulator(sample, 1);
      const double* b_high = buffers.accumulator(sample, 3);
      a = _mm512_add_epi64(
          a, torus_from_doubles(_mm512_load_pd(a_high + i), high_bias));
      b = _mm512_add_epi64(
          b, torus_from_doubles(_mm512_load_pd(b_high + i), high_bias));
    }
    if constexpr (Add) {
      a = _mm512_add_epi64(a, _mm512_loadu_si512(output.a.data() + i));
      b = _mm512_add_epi64(b, _mm512_loadu_si512(output.b.data() + i));
    }
    _mm512_storeu_si512(output.a.data() + i, _mm512_and_si512(a, modulus_mask));
    _mm512_storeu_si512(output.b.data() + i, _mm512_and_si512(b, modulus_mask));
  }
#else
  const std::size_t degree = buffers.degree;
  fft::detail::recover_torus_from_doubles(output.a, {a_low, degree}, 0, Add);
  fft::detail::recover_torus_from_doubles(output.b, {b_low, degree}, 0, Add);
  if constexpr (Channels == 4) {
    fft::detail::recover_torus_from_doubles(
        output.a, {buffers.accumulator(sample, 1), degree}, limb_shift, true);
    fft::detail::recover_torus_from_doubles(
        output.b, {buffers.accumulator(sample, 3), degree}, limb_shift, true);
  }
  if (context.modulus_bits() != 64) {
    for (auto& value : output.a) value &= context.modulus_mask();
    for (auto& value : output.b) value &= context.modulus_mask();
  }
#endif
}

template <std::size_t Channels>
void finish_ntru_product(NtruCiphertext& output,
                         const ProductBuffers<Channels>& buffers,
                         std::size_t sample, const FftTables& tables,
                         const FastNlevCache& key, const RlweContext& context) {
  for (std::size_t channel = 0; channel < Channels; ++channel) {
    ::fft(tables.inverse.get(), buffers.accumulator(sample, channel));
  }
  const double* low = buffers.accumulator(sample, 0);
  const auto limb_shift = key.policy.low_limb_bits;
#if defined(DYADOCHE_HAS_AVX512)
  const __m512i low_bias = _mm512_set1_epi64(-1075);
  const __m512i high_bias =
      _mm512_set1_epi64(static_cast<std::int64_t>(limb_shift) - 1075);
  const __m512i modulus_mask = _mm512_set1_epi64(context.modulus_mask());
  for (std::size_t i = 0; i < buffers.degree; i += vector_lanes) {
    __m512i c = torus_from_doubles(_mm512_load_pd(low + i), low_bias);
    if constexpr (Channels == 2) {
      const double* high = buffers.accumulator(sample, 1);
      c = _mm512_add_epi64(
          c, torus_from_doubles(_mm512_load_pd(high + i), high_bias));
    }
    _mm512_storeu_si512(output.coefficients.data() + i,
                        _mm512_and_si512(c, modulus_mask));
  }
#else
  const std::size_t degree = buffers.degree;
  fft::detail::recover_torus_from_doubles(output.coefficients, {low, degree}, 0,
                                          false);
  if constexpr (Channels == 2) {
    fft::detail::recover_torus_from_doubles(
        output.coefficients, {buffers.accumulator(sample, 1), degree},
        limb_shift, true);
  }
  if (context.modulus_bits() != 64) {
    for (auto& value : output.coefficients) value &= context.modulus_mask();
  }
#endif
}

template <std::size_t Channels, bool Add = false>
void rlwe_product_to(RlweCiphertext& output,
                     std::span<const std::uint64_t> first,
                     const FastRlevCache& first_key,
                     const RlweContext& context,
                     std::span<const std::uint64_t> second = {},
                     const FastRlevCache* second_key = nullptr) {
  const ProductBuffers<Channels> buffers(first_key.degree, 1);
  const auto& tables = fft_tables(first_key.degree);
  accumulate_cache<Channels, false>(buffers, tables, first_key,
                                    [first](std::size_t) { return first; },
                                    true);
  if (second_key) {
    accumulate_cache<Channels, false>(buffers, tables, *second_key,
                                      [second](std::size_t) { return second; },
                                      false);
  }
  finish_rlwe_product<Channels, Add>(output, buffers, 0, tables, first_key,
                                     context);
}

template <bool Add = false>
void rlwe_gadget_product_to(RlweCiphertext& output,
                            std::span<const std::uint64_t> polynomial,
                            const FastRlevCache& key,
                            const RlweContext& context) {
  if (key.policy.is_split()) {
    rlwe_product_to<4, Add>(output, polynomial, key, context);
  } else {
    rlwe_product_to<2, Add>(output, polynomial, key, context);
  }
}

void rlwe_external_product_to_impl(RlweCiphertext& output,
                                   const RlweCiphertext& input,
                                   const FastRgswCache& key,
                                   const RlweContext& context,
                                   bool public_zero_a) {
  if (public_zero_a) {
    rlwe_gadget_product_to(output, input.b, key.message, context);
  } else if (key.policy.is_split()) {
    rlwe_product_to<4>(output, input.a, key.negative_secret_message, context,
                       input.b, &key.message);
  } else {
    rlwe_product_to<2>(output, input.a, key.negative_secret_message, context,
                       input.b, &key.message);
  }
}

template <std::size_t Channels>
void rlwe_external_products_inplace(std::span<RlweCiphertext> samples,
                                    const FastRgswCache& key,
                                    const RlweContext& context,
                                    bool public_zero_a) {
  const ProductBuffers<Channels> buffers(context.degree(), samples.size());
  const auto& tables = fft_tables(context.degree());
  if (!public_zero_a) {
    accumulate_cache<Channels, true>(
        buffers, tables, key.negative_secret_message,
        [samples](std::size_t i) { return std::span{samples[i].a}; }, true);
  }
  accumulate_cache<Channels, true>(
      buffers, tables, key.message,
      [samples](std::size_t i) { return std::span{samples[i].b}; },
      public_zero_a);
  for (std::size_t i = 0; i < samples.size(); ++i) {
    finish_rlwe_product<Channels, false>(samples[i], buffers, i, tables,
                                         key.message, context);
  }
}

void rlwe_automorphism_inplace_impl(RlweCiphertext& ciphertext,
                                    std::uint64_t exponent,
                                    const FastRlevCache& key,
                                    const RlweContext& context,
                                    bool public_zero_a) {
  workspace.permuted_body.resize(context.degree());
  automorphism_negacyclic_to(workspace.permuted_body, ciphertext.b, exponent,
                             context);
  if (public_zero_a) {
    std::ranges::copy(workspace.permuted_body, ciphertext.b.begin());
    return;
  }
  const auto mask = workspace.permuted_masks.acquire(context.degree());
  automorphism_negacyclic_to(mask, ciphertext.a, exponent, context);
  rlwe_gadget_product_to(ciphertext, mask, key, context);
  context.add_inplace(ciphertext.b, workspace.permuted_body);
}

template <std::size_t Channels>
void rlwe_automorphisms_inplace(std::span<RlweCiphertext> samples,
                                std::uint64_t exponent,
                                const FastRlevCache& key,
                                const RlweContext& context) {
  const auto degree = context.degree();
  const auto masks = workspace.permuted_masks.acquire(samples.size() * degree);
  for (std::size_t i = 0; i < samples.size(); ++i) {
    automorphism_negacyclic_to(masks.subspan(i * degree, degree), samples[i].a,
                               exponent, context);
  }
  const ProductBuffers<Channels> buffers(degree, samples.size());
  const auto& tables = fft_tables(degree);
  accumulate_cache<Channels, true>(
      buffers, tables, key,
      [masks, degree](std::size_t i) {
        return masks.subspan(i * degree, degree);
      },
      true);
  workspace.permuted_body.resize(degree);
  for (std::size_t i = 0; i < samples.size(); ++i) {
    automorphism_negacyclic_to(workspace.permuted_body, samples[i].b, exponent,
                               context);
    finish_rlwe_product<Channels, false>(samples[i], buffers, i, tables, key,
                                         context);
    context.add_inplace(samples[i].b, workspace.permuted_body);
  }
}

template <std::size_t Channels>
void ntru_product_to(NtruCiphertext& output,
                     std::span<const std::uint64_t> polynomial,
                     const FastNlevCache& key, const RlweContext& context) {
  const ProductBuffers<Channels> buffers(key.degree, 1);
  const auto& tables = fft_tables(key.degree);
  accumulate_cache<Channels, false>(
      buffers, tables, key, [polynomial](std::size_t) { return polynomial; },
      true);
  finish_ntru_product<Channels>(output, buffers, 0, tables, key, context);
}

template <std::size_t Channels>
void ntru_products_inplace(std::span<NtruCiphertext> samples,
                           const FastNgswCache& key,
                           const RlweContext& context) {
  const ProductBuffers<Channels> buffers(context.degree(), samples.size());
  const auto& tables = fft_tables(context.degree());
  accumulate_cache<Channels, true>(
      buffers, tables, key,
      [samples](std::size_t i) { return std::span{samples[i].coefficients}; },
      true);
  for (std::size_t i = 0; i < samples.size(); ++i) {
    finish_ntru_product<Channels>(samples[i], buffers, i, tables, key, context);
  }
}

template <std::size_t Channels>
void ntru_automorphisms_inplace(std::span<NtruCiphertext> samples,
                                std::uint64_t exponent,
                                const FastNlevCache& key,
                                const RlweContext& context) {
  const auto degree = context.degree();
  const auto permuted =
      workspace.permuted_masks.acquire(samples.size() * degree);
  for (std::size_t i = 0; i < samples.size(); ++i) {
    automorphism_negacyclic_to(permuted.subspan(i * degree, degree),
                               samples[i].coefficients, exponent, context);
  }
  const ProductBuffers<Channels> buffers(degree, samples.size());
  const auto& tables = fft_tables(degree);
  accumulate_cache<Channels, true>(
      buffers, tables, key,
      [permuted, degree](std::size_t i) {
        return permuted.subspan(i * degree, degree);
      },
      true);
  for (std::size_t i = 0; i < samples.size(); ++i) {
    finish_ntru_product<Channels>(samples[i], buffers, i, tables, key, context);
  }
}

std::int64_t center_word(std::uint64_t word, std::uint32_t modulus_bits,
                         std::uint64_t modulus_mask) {
  if (modulus_bits == 64) return static_cast<std::int64_t>(word);
  const auto sign = std::uint64_t{1} << (modulus_bits - 1);
  return static_cast<std::int64_t>(((word & modulus_mask) ^ sign) - sign);
}

}  // namespace

void prepare_fast_kernel_workspace(const RlweContext& context,
                                   std::size_t max_levels,
                                   std::size_t max_batch) {
  const auto degree = context.degree();
  if (max_levels > context.modulus_bits() || max_batch == 0 ||
      max_batch > context.modulus_bits()) {
    throw std::invalid_argument("fast kernel workspace size out of range");
  }
  static_cast<void>(fft_tables(degree));
  static_cast<void>(ProductBuffers<4>(degree, max_batch));
  static_cast<void>(workspace.permuted_masks.acquire(degree * max_batch));
  workspace.permuted_body.resize(degree);
  workspace.rotation.resize(degree);
}

Polynomial& fast_rotation_scratch(const RlweContext& context) {
  workspace.rotation.resize(context.degree());
  return workspace.rotation;
}

FastRlevCache make_fast_rlev_cache(const RlevCiphertext& ciphertext,
                                   const RlweContext& context,
                                   fft::FftProductPolicy policy) {
  validate_gadget(ciphertext.gadget, context);
  validate_samples(ciphertext, ciphertext.gadget.levels, context.degree());
  if (!policy.valid()) {
    throw std::invalid_argument("invalid fast RLWE FFT product policy");
  }
  const std::size_t degree = context.degree();
  const auto mod_bits = context.modulus_bits();
  const auto mod_mask = context.modulus_mask();
  FastRlevCache key{
      ciphertext.gadget, policy, degree, mod_bits,
      std::vector<SpectrumLine>(
          rlev_spectrum_line_count(ciphertext.gadget, policy, degree))};
  const auto forward = acquire_aligned(workspace.digit_spectra, degree);
  const auto& tables = fft_tables(degree);
  const std::size_t half = degree / 2;
  const std::size_t tile_size = std::min(half, tile_complex);
  const std::size_t channels = 2 * policy.limb_count();
  const double scale = 2.0 / static_cast<double>(degree);
  const auto save = [&](const Polynomial& polynomial, SpectrumLine* destination,
                        auto convert) {
    std::ranges::transform(polynomial, forward.begin(), convert);
    ::ifft(tables.forward.get(), forward.data());
    for (std::size_t tile = 0; tile < half; tile += tile_size) {
      SpectrumLine* block = destination + 2 * channels * (tile / vector_lanes);
      for (std::size_t i = tile; i < tile + tile_size; i += vector_lanes) {
        for (std::size_t lane = 0; lane < vector_lanes; ++lane) {
          block[0].lanes[lane] = forward[i + lane] * scale;
          block[1].lanes[lane] = forward[half + i + lane] * scale;
        }
        block += 2;
      }
    }
  };
  const std::size_t channel_lines = 2 * tile_size / vector_lanes;
  SpectrumLine* level_spectra = key.spectra.data();
  for (const auto& sample : ciphertext.samples) {
    SpectrumLine* destination = level_spectra;
    for (const Polynomial* polynomial : {&sample.a, &sample.b}) {
      if (policy.is_split()) {
        const auto low_mask = (std::uint64_t{1} << policy.low_limb_bits) - 1;
        save(*polynomial, destination, [low_mask](std::uint64_t word) {
          return static_cast<double>(word & low_mask);
        });
        destination += channel_lines;
        save(*polynomial, destination, [policy](std::uint64_t word) {
          return static_cast<double>(word >> policy.low_limb_bits);
        });
      } else {
        save(*polynomial, destination,
             [mod_bits, mod_mask](std::uint64_t word) {
               return static_cast<double>(
                   center_word(word, mod_bits, mod_mask));
             });
      }
      destination += channel_lines;
    }
    level_spectra += channels * (degree / vector_lanes);
  }
  return key;
}

FastRgswCache make_fast_rgsw_cache(const RgswCiphertext& ciphertext,
                                   const RlweContext& context,
                                   fft::FftProductPolicy policy) {
  if (ciphertext.gadget != ciphertext.negative_secret_message.gadget ||
      ciphertext.gadget != ciphertext.message.gadget) {
    throw std::invalid_argument("fast RGSW gadget mismatch");
  }
  return {ciphertext.gadget, policy,
          make_fast_rlev_cache(ciphertext.negative_secret_message, context,
                               policy),
          make_fast_rlev_cache(ciphertext.message, context, policy)};
}

void fast_polynomial_gadget_product_to(
    RlweCiphertext& output, std::span<const std::uint64_t> polynomial,
    const FastRlevCache& key, const RlweContext& context) {
  validate_rlev_cache(key, context);
  validate_sample(output, context.degree());
  if (polynomial.size() != context.degree()) {
    throw std::invalid_argument("fast RLWE gadget input has wrong degree");
  }
  rlwe_gadget_product_to(output, polynomial, key, context);
}

void fast_polynomial_gadget_product_add_to(
    RlweCiphertext& output, std::span<const std::uint64_t> polynomial,
    const FastRlevCache& key, const RlweContext& context) {
  validate_rlev_cache(key, context);
  validate_sample(output, context.degree());
  if (polynomial.size() != context.degree()) {
    throw std::invalid_argument("fast RLWE gadget input has wrong degree");
  }
  rlwe_gadget_product_to<true>(output, polynomial, key, context);
}

void fast_external_product_to(RlweCiphertext& output,
                              const RlweCiphertext& input,
                              const FastRgswCache& key,
                              const RlweContext& context, bool public_zero_a) {
  validate_rgsw_cache(key, context);
  validate_sample(input, context.degree());
  if (&output != &input) validate_sample(output, context.degree());
  rlwe_external_product_to_impl(output, input, key, context, public_zero_a);
}

void fast_rlev_external_product_inplace(RlevCiphertext& ciphertext,
                                        const FastRgswCache& key,
                                        const RlweContext& context,
                                        bool public_zero_a) {
  validate_rgsw_cache(key, context);
  validate_gadget(ciphertext.gadget, context);
  validate_samples(ciphertext, ciphertext.gadget.levels, context.degree());
  if (ciphertext.samples.size() == 1) {
    auto& sample = ciphertext.samples.front();
    rlwe_external_product_to_impl(sample, sample, key, context, public_zero_a);
  } else if (key.policy.is_split()) {
    rlwe_external_products_inplace<4>(ciphertext.samples, key, context,
                                      public_zero_a);
  } else {
    rlwe_external_products_inplace<2>(ciphertext.samples, key, context,
                                      public_zero_a);
  }
}

void fast_automorphism_inplace(RlweCiphertext& ciphertext,
                               std::uint64_t exponent, const FastRlevCache& key,
                               const RlweContext& context, bool public_zero_a) {
  validate_rlev_cache(key, context);
  validate_sample(ciphertext, context.degree());
  rlwe_automorphism_inplace_impl(ciphertext, exponent, key, context,
                                 public_zero_a);
}

void fast_automorphism_inplace(RlevCiphertext& ciphertext,
                               std::uint64_t exponent, const FastRlevCache& key,
                               const RlweContext& context, bool public_zero_a) {
  validate_rlev_cache(key, context);
  validate_gadget(ciphertext.gadget, context);
  validate_samples(ciphertext, ciphertext.gadget.levels, context.degree());
  if (public_zero_a || ciphertext.samples.size() == 1) {
    for (auto& sample : ciphertext.samples) {
      rlwe_automorphism_inplace_impl(sample, exponent, key, context,
                                     public_zero_a);
    }
  } else if (key.policy.is_split()) {
    rlwe_automorphisms_inplace<4>(ciphertext.samples, exponent, key, context);
  } else {
    rlwe_automorphisms_inplace<2>(ciphertext.samples, exponent, key, context);
  }
}

void fast_scheme_switch_negative_to(RlevCiphertext& output,
                                    const RlevCiphertext& input,
                                    const FastRlevCache& relinearization_key,
                                    const RlweContext& context,
                                    bool public_zero_a) {
  if (&output == &input) {
    throw std::invalid_argument("scheme switch negative output aliases input");
  }
  validate_rlev_cache(relinearization_key, context);
  validate_gadget(input.gadget, context);
  validate_samples(input, input.gadget.levels, context.degree());
  validate_samples(output, input.samples.size(), context.degree());
  output.gadget = input.gadget;
  const auto mask = context.modulus_mask();
  for (std::size_t i = 0; i < input.samples.size(); ++i) {
    const auto& sample = input.samples[i];
    auto& switched = output.samples[i];
    if (public_zero_a) {
      std::ranges::transform(sample.b, switched.a.begin(),
                             [mask](auto value) { return value & mask; });
      std::ranges::fill(switched.b, 0);
    } else {
      rlwe_gadget_product_to(switched, sample.a, relinearization_key, context);
      context.add_inplace(switched.a, sample.b);
    }
  }
}

void fast_scheme_switch_to(RgswCiphertext& output, const RlevCiphertext& input,
                           const FastRlevCache& relinearization_key,
                           const RlweContext& context, bool public_zero_a) {
  if (&output.message != &input) {
    validate_samples(output.message, input.samples.size(), context.degree());
  }
  fast_scheme_switch_negative_to(output.negative_secret_message, input,
                                 relinearization_key, context, public_zero_a);
  output.gadget = input.gadget;
  if (&output.message == &input) return;
  output.message.gadget = input.gadget;
  for (std::size_t i = 0; i < input.samples.size(); ++i) {
    std::ranges::copy(input.samples[i].a, output.message.samples[i].a.begin());
    std::ranges::copy(input.samples[i].b, output.message.samples[i].b.begin());
  }
}

// ---------------------------------------------------------------------------
// NTRU fast kernels
// ---------------------------------------------------------------------------
FastNlevCache make_fast_nlev_cache(const NlevCiphertext& ciphertext,
                                   const RlweContext& context,
                                   fft::FftProductPolicy policy) {
  validate_gadget(ciphertext.gadget, context);
  validate_ntru_samples(ciphertext, ciphertext.gadget.levels, context.degree());
  if (!policy.valid()) {
    throw std::invalid_argument("invalid fast NTRU FFT product policy");
  }
  const std::size_t degree = context.degree();
  const auto mod_bits = context.modulus_bits();
  const auto mod_mask = context.modulus_mask();
  FastNlevCache key{
      ciphertext.gadget, policy, degree, mod_bits,
      std::vector<SpectrumLine>(
          nlev_spectrum_line_count(ciphertext.gadget, policy, degree))};
  const auto forward = acquire_aligned(workspace.digit_spectra, degree);
  const auto& tables = fft_tables(degree);
  const std::size_t half = degree / 2;
  const std::size_t tile_size = std::min(half, tile_complex);
  const std::size_t channels = policy.limb_count();
  const double scale = 2.0 / static_cast<double>(degree);
  const auto save = [&](const Polynomial& polynomial, SpectrumLine* destination,
                        auto convert) {
    std::ranges::transform(polynomial, forward.begin(), convert);
    ::ifft(tables.forward.get(), forward.data());
    for (std::size_t tile = 0; tile < half; tile += tile_size) {
      SpectrumLine* block = destination + 2 * channels * (tile / vector_lanes);
      for (std::size_t i = tile; i < tile + tile_size; i += vector_lanes) {
        for (std::size_t lane = 0; lane < vector_lanes; ++lane) {
          block[0].lanes[lane] = forward[i + lane] * scale;
          block[1].lanes[lane] = forward[half + i + lane] * scale;
        }
        block += 2;
      }
    }
  };
  const std::size_t channel_lines = 2 * tile_size / vector_lanes;
  SpectrumLine* level_spectra = key.spectra.data();
  for (const auto& sample : ciphertext.samples) {
    SpectrumLine* destination = level_spectra;
    if (policy.is_split()) {
      const auto low_mask = (std::uint64_t{1} << policy.low_limb_bits) - 1;
      save(sample.coefficients, destination, [low_mask](std::uint64_t word) {
        return static_cast<double>(word & low_mask);
      });
      destination += channel_lines;
      save(sample.coefficients, destination, [policy](std::uint64_t word) {
        return static_cast<double>(word >> policy.low_limb_bits);
      });
    } else {
      save(sample.coefficients, destination,
           [mod_bits, mod_mask](std::uint64_t word) {
             return static_cast<double>(center_word(word, mod_bits, mod_mask));
           });
    }
    level_spectra += channels * (degree / vector_lanes);
  }
  return key;
}

void fast_ntru_gadget_product_to(NtruCiphertext& output,
                                 std::span<const std::uint64_t> polynomial,
                                 const FastNlevCache& key,
                                 const RlweContext& context) {
  validate_nlev_cache(key, context);
  if (polynomial.size() != context.degree()) {
    throw std::invalid_argument("fast NTRU gadget input has wrong degree");
  }
  output.coefficients.resize(context.degree());
  if (key.policy.is_split()) {
    ntru_product_to<2>(output, polynomial, key, context);
  } else {
    ntru_product_to<1>(output, polynomial, key, context);
  }
}

void fast_ntru_external_product_to(NtruCiphertext& output,
                                   const NtruCiphertext& input,
                                   const FastNgswCache& key,
                                   const RlweContext& context) {
  validate_ntru_sample(input, context.degree());
  fast_ntru_gadget_product_to(output, input.coefficients, key, context);
}

void fast_nlev_external_product_inplace(NlevCiphertext& ciphertext,
                                        const FastNgswCache& key,
                                        const RlweContext& context) {
  validate_nlev_cache(key, context);
  validate_gadget(ciphertext.gadget, context);
  validate_ntru_samples(ciphertext, ciphertext.gadget.levels, context.degree());
  if (ciphertext.samples.size() == 1) {
    auto& sample = ciphertext.samples.front();
    fast_ntru_gadget_product_to(sample, sample.coefficients, key, context);
  } else if (key.policy.is_split()) {
    ntru_products_inplace<2>(ciphertext.samples, key, context);
  } else {
    ntru_products_inplace<1>(ciphertext.samples, key, context);
  }
}

void fast_ntru_automorphism_inplace(NtruCiphertext& ciphertext,
                                    std::uint64_t exponent,
                                    const FastNlevCache& key,
                                    const RlweContext& context) {
  validate_nlev_cache(key, context);
  validate_ntru_sample(ciphertext, context.degree());
  const auto permuted = workspace.permuted_masks.acquire(context.degree());
  automorphism_negacyclic_to(permuted, ciphertext.coefficients, exponent,
                             context);
  if (key.policy.is_split()) {
    ntru_product_to<2>(ciphertext, permuted, key, context);
  } else {
    ntru_product_to<1>(ciphertext, permuted, key, context);
  }
}

void fast_ntru_automorphism_inplace(NlevCiphertext& ciphertext,
                                    std::uint64_t exponent,
                                    const FastNlevCache& key,
                                    const RlweContext& context) {
  validate_nlev_cache(key, context);
  validate_gadget(ciphertext.gadget, context);
  validate_ntru_samples(ciphertext, ciphertext.gadget.levels, context.degree());
  if (ciphertext.samples.size() == 1) {
    fast_ntru_automorphism_inplace(ciphertext.samples.front(), exponent, key,
                                   context);
  } else if (key.policy.is_split()) {
    ntru_automorphisms_inplace<2>(ciphertext.samples, exponent, key, context);
  } else {
    ntru_automorphisms_inplace<1>(ciphertext.samples, exponent, key, context);
  }
}

}  // namespace dyadoche::crypto
