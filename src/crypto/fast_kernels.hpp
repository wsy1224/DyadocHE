#pragma once

#include "crypto/ntru.hpp"
#include "crypto/rgsw.hpp"
#include "fft/fft_backend.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#if defined(DYADOCHE_SPQLIOS_AVX512) && \
    (defined(__x86_64__) || defined(__i386__))
#include <xmmintrin.h>
#endif

namespace dyadoche::crypto {

struct alignas(64) SpectrumLine {
  static constexpr std::size_t width = 8;
  double lanes[width];
};

// Pre-tiled, 2/N-prescaled frequency-domain cache for RLWE RLEV keys.
struct FastRlevCache {
  Gadget gadget;
  fft::FftProductPolicy policy = fft::FftProductPolicy::split();
  std::size_t degree = 0;
  std::uint32_t modulus_bits = 0;
  std::vector<SpectrumLine> spectra;

  [[nodiscard]] std::size_t byte_size() const noexcept {
    return spectra.size() * sizeof(SpectrumLine);
  }
};

struct FastRgswCache {
  Gadget gadget;
  fft::FftProductPolicy policy = fft::FftProductPolicy::split();
  FastRlevCache negative_secret_message;
  FastRlevCache message;

  [[nodiscard]] std::size_t byte_size() const noexcept {
    return negative_secret_message.byte_size() + message.byte_size();
  }
};

// Pre-tiled, 2/N-prescaled frequency-domain cache for NTRU NLEV/NGSW keys.
struct FastNlevCache {
  Gadget gadget;
  fft::FftProductPolicy policy = fft::FftProductPolicy::single64_round();
  std::size_t degree = 0;
  std::uint32_t modulus_bits = 0;
  std::vector<SpectrumLine> spectra;

  [[nodiscard]] std::size_t byte_size() const noexcept {
    return spectra.size() * sizeof(SpectrumLine);
  }
};

using FastNgswCache = FastNlevCache;

inline void fast_prefetch_lines([[maybe_unused]] const SpectrumLine* data,
                                [[maybe_unused]] std::size_t count) {
#if defined(DYADOCHE_SPQLIOS_AVX512) && \
    (defined(__x86_64__) || defined(__i386__))
  for (std::size_t i = 0; i < 4 && i < count; ++i) {
    _mm_prefetch(reinterpret_cast<const char*>(data + i), _MM_HINT_T0);
  }
#endif
}

inline void fast_prefetch_rlev(const FastRlevCache& key) {
  fast_prefetch_lines(key.spectra.data(), key.spectra.size());
}

inline void fast_prefetch_control(const FastRgswCache& key) {
  fast_prefetch_rlev(key.negative_secret_message);
  fast_prefetch_rlev(key.message);
}

inline void fast_prefetch_nlev(const FastNlevCache& key) {
  fast_prefetch_lines(key.spectra.data(), key.spectra.size());
}

// Workspace warmup (kernels also grow on demand).
void prepare_fast_kernel_workspace(const RlweContext& context,
                                   std::size_t max_levels,
                                   std::size_t max_batch = 1);

[[nodiscard]] Polynomial& fast_rotation_scratch(const RlweContext& context);

// ---------------------------------------------------------------------------
// RLWE fast kernels
// ---------------------------------------------------------------------------
[[nodiscard]] FastRlevCache make_fast_rlev_cache(
    const RlevCiphertext& ciphertext, const RlweContext& context,
    fft::FftProductPolicy policy = fft::FftProductPolicy::split());

[[nodiscard]] FastRgswCache make_fast_rgsw_cache(
    const RgswCiphertext& ciphertext, const RlweContext& context,
    fft::FftProductPolicy policy = fft::FftProductPolicy::split());

void fast_polynomial_gadget_product_to(
    RlweCiphertext& output, std::span<const std::uint64_t> polynomial,
    const FastRlevCache& key, const RlweContext& context);

void fast_polynomial_gadget_product_add_to(
    RlweCiphertext& output, std::span<const std::uint64_t> polynomial,
    const FastRlevCache& key, const RlweContext& context);

void fast_external_product_to(RlweCiphertext& output,
                              const RlweCiphertext& input,
                              const FastRgswCache& key,
                              const RlweContext& context,
                              bool public_zero_a = false);

void fast_rlev_external_product_inplace(RlevCiphertext& ciphertext,
                                        const FastRgswCache& key,
                                        const RlweContext& context,
                                        bool public_zero_a = false);

void fast_automorphism_inplace(RlweCiphertext& ciphertext,
                               std::uint64_t exponent, const FastRlevCache& key,
                               const RlweContext& context,
                               bool public_zero_a = false);

void fast_automorphism_inplace(RlevCiphertext& ciphertext,
                               std::uint64_t exponent, const FastRlevCache& key,
                               const RlweContext& context,
                               bool public_zero_a = false);

void fast_scheme_switch_negative_to(RlevCiphertext& output,
                                    const RlevCiphertext& input,
                                    const FastRlevCache& relinearization_key,
                                    const RlweContext& context,
                                    bool public_zero_a = false);

void fast_scheme_switch_to(RgswCiphertext& output, const RlevCiphertext& input,
                           const FastRlevCache& relinearization_key,
                           const RlweContext& context,
                           bool public_zero_a = false);

// ---------------------------------------------------------------------------
// NTRU fast kernels (1 polynomial per level; batched Stage-0 external product)
// ---------------------------------------------------------------------------
[[nodiscard]] FastNlevCache make_fast_nlev_cache(
    const NlevCiphertext& ciphertext, const RlweContext& context,
    fft::FftProductPolicy policy = fft::FftProductPolicy::single64_round());

void fast_ntru_gadget_product_to(NtruCiphertext& output,
                                 std::span<const std::uint64_t> polynomial,
                                 const FastNlevCache& key,
                                 const RlweContext& context);

void fast_ntru_external_product_to(NtruCiphertext& output,
                                   const NtruCiphertext& input,
                                   const FastNgswCache& key,
                                   const RlweContext& context);

void fast_nlev_external_product_inplace(NlevCiphertext& ciphertext,
                                        const FastNgswCache& key,
                                        const RlweContext& context);

void fast_ntru_automorphism_inplace(NtruCiphertext& ciphertext,
                                    std::uint64_t exponent,
                                    const FastNlevCache& key,
                                    const RlweContext& context);

void fast_ntru_automorphism_inplace(NlevCiphertext& ciphertext,
                                    std::uint64_t exponent,
                                    const FastNlevCache& key,
                                    const RlweContext& context);

}  // namespace dyadoche::crypto
