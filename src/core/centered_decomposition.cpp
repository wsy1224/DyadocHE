#include "core/centered_decomposition.hpp"

#include <stdexcept>

#if (defined(__GNUC__) || defined(__clang__)) && \
    (defined(__x86_64__) || defined(__i386__))
#include <immintrin.h>
#define DYADOCHE_HAS_X86_SIMD 1
#endif

namespace dyadoche::math {
namespace {

#if defined(DYADOCHE_HAS_X86_SIMD)
#if defined(DYADOCHE_SPQLIOS_AVX512)
void decompose_gadget_avx512(
    std::uint64_t* out, const std::uint64_t* in, std::size_t n,
    CenteredDecompositionParameters parameters, std::uint64_t offset,
    std::uint64_t mask, std::uint64_t half, std::uint64_t modulus_mask) {
  const __m512i offset_v = _mm512_set1_epi64(static_cast<long long>(offset));
  const __m512i mask_v = _mm512_set1_epi64(static_cast<long long>(mask));
  const __m512i half_v = _mm512_set1_epi64(static_cast<long long>(half));
  const __m512i mod_mask_v =
      _mm512_set1_epi64(static_cast<long long>(modulus_mask));
  for (std::uint32_t level = 0; level < parameters.levels; ++level) {
    const std::uint32_t shift =
        parameters.modulus_bits - (level + 1) * parameters.base_bits;
    const __m512i shift_v = _mm512_set1_epi64(static_cast<long long>(shift));
    std::uint64_t* row = out + static_cast<std::size_t>(level) * n;
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
      const __m512i value = _mm512_loadu_si512(in + i);
      const __m512i shifted = _mm512_srlv_epi64(
          _mm512_and_si512(_mm512_add_epi64(value, offset_v), mod_mask_v),
          shift_v);
      const __m512i digit =
          _mm512_sub_epi64(_mm512_and_si512(shifted, mask_v), half_v);
      _mm512_storeu_si512(row + i, digit);
    }
    for (; i < n; ++i) {
      row[i] = ((((in[i] + offset) & modulus_mask) >> shift) & mask) - half;
    }
  }
}
#else
[[nodiscard]] bool supports_avx2() {
  static const bool supported = [] {
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2");
  }();
  return supported;
}

__attribute__((target("avx2"))) void decompose_gadget_avx2(
    std::uint64_t* out, const std::uint64_t* in, std::size_t n,
    CenteredDecompositionParameters parameters, std::uint64_t offset,
    std::uint64_t mask, std::uint64_t half, std::uint64_t modulus_mask) {
  const __m256i offset_v =
      _mm256_set1_epi64x(static_cast<long long>(offset));
  const __m256i mask_v = _mm256_set1_epi64x(static_cast<long long>(mask));
  const __m256i half_v = _mm256_set1_epi64x(static_cast<long long>(half));
  const __m256i modulus_mask_v =
      _mm256_set1_epi64x(static_cast<long long>(modulus_mask));
  for (std::uint32_t level = 0; level < parameters.levels; ++level) {
    const std::uint32_t shift =
        parameters.modulus_bits - (level + 1) * parameters.base_bits;
    const __m256i shift_v =
        _mm256_set1_epi64x(static_cast<long long>(shift));
    std::uint64_t* row = out + static_cast<std::size_t>(level) * n;
    std::size_t i = 0;
    for (; i + 4 <= n; i += 4) {
      const __m256i value =
          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + i));
      const __m256i shifted = _mm256_srlv_epi64(
          _mm256_and_si256(_mm256_add_epi64(value, offset_v), modulus_mask_v),
          shift_v);
      const __m256i digit =
          _mm256_sub_epi64(_mm256_and_si256(shifted, mask_v), half_v);
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(row + i), digit);
    }
    for (; i < n; ++i) {
      row[i] = ((((in[i] + offset) & modulus_mask) >> shift) & mask) - half;
    }
  }
}
#endif
#endif

}  // namespace

std::uint32_t CenteredDecompositionParameters::ignored_bits() const {
  validate();
  return modulus_bits - levels * base_bits;
}

void CenteredDecompositionParameters::validate() const {
  if (modulus_bits == 0 || modulus_bits > 64 || levels == 0 ||
      base_bits == 0 || base_bits > modulus_bits ||
      levels > modulus_bits / base_bits) {
    throw std::invalid_argument("invalid centered decomposition parameters");
  }
}

void decompose_centered_gadget_64(
    std::span<SignedDigit64> out, std::span<const Torus64> in,
    CenteredDecompositionParameters parameters) {
  parameters.validate();
  if (out.size() != in.size() * parameters.levels) {
    throw std::invalid_argument("centered decomposition output has wrong size");
  }
  if (parameters.base_bits == 64) {
    throw std::invalid_argument("gadget decomposition requires base_bits < 64");
  }

  const std::uint64_t half =
      std::uint64_t{1} << (parameters.base_bits - 1);
  const std::uint64_t mask =
      (std::uint64_t{1} << parameters.base_bits) - 1;
  std::uint64_t offset = 0;
  for (std::uint32_t level = 0; level < parameters.levels; ++level) {
    offset += std::uint64_t{1}
              << (parameters.modulus_bits - 1 - level * parameters.base_bits);
  }
  if (parameters.ignored_bits() != 0) {
    offset += std::uint64_t{1} << (parameters.ignored_bits() - 1);
  }
  const std::size_t n = in.size();
  const std::uint64_t modulus_mask =
      parameters.modulus_bits == 64
          ? ~std::uint64_t{0}
          : ((std::uint64_t{1} << parameters.modulus_bits) - 1);

#if defined(DYADOCHE_HAS_X86_SIMD)
#if defined(DYADOCHE_SPQLIOS_AVX512)
  decompose_gadget_avx512(out.data(), in.data(), n, parameters, offset, mask,
                          half, modulus_mask);
  return;
#else
  if (supports_avx2()) {
    decompose_gadget_avx2(out.data(), in.data(), n, parameters, offset, mask,
                          half, modulus_mask);
    return;
  }
#endif
#endif

  for (std::uint32_t level = 0; level < parameters.levels; ++level) {
    const std::uint32_t shift =
        parameters.modulus_bits - (level + 1) * parameters.base_bits;
    std::uint64_t* row = out.data() + static_cast<std::size_t>(level) * n;
    for (std::size_t i = 0; i < n; ++i) {
      row[i] = ((((in[i] + offset) & modulus_mask) >> shift) & mask) - half;
    }
  }
}

std::vector<SignedDigit64> decompose_centered_gadget_64(
    std::span<const Torus64> in, CenteredDecompositionParameters parameters) {
  parameters.validate();
  std::vector<SignedDigit64> result(in.size() * parameters.levels);
  decompose_centered_gadget_64(result, in, parameters);
  return result;
}

}  // namespace dyadoche::math
