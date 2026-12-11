#include "spqlios-fft.h"

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <numbers>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

struct BufferDeleter {
  void operator()(double* buffer) const { std::free(buffer); }
};

struct PortableFftTable {
  explicit PortableFftTable(std::uint32_t degree)
      : size(degree / 2),
        buffer(static_cast<double*>(safe_aligned_malloc(degree * sizeof(double)))),
        twist_cos(size),
        twist_sin(size),
        fft_cos(size),
        fft_sin(size) {
    for (std::uint32_t i = 0; i < size; ++i) {
      const double angle = std::numbers::pi * i / degree;
      twist_cos[i] = std::cos(angle);
      twist_sin[i] = std::sin(angle);
    }
    // Precompute exact stage twiddles (index offset = half + j for stage half = len/2)
    // to avoid iterative recurrence drift in radix-2 butterflies.
    for (std::uint32_t half = 1; half < size; half <<= 1) {
      const double step = std::numbers::pi / static_cast<double>(half);
      for (std::uint32_t j = 0; j < half; ++j) {
        const double ang = step * static_cast<double>(j);
        fft_cos[half + j] = std::cos(ang);
        fft_sin[half + j] = std::sin(ang);
      }
    }
  }

  const std::uint32_t size;
  std::unique_ptr<double, BufferDeleter> buffer;
  std::vector<double> twist_cos;
  std::vector<double> twist_sin;
  std::vector<double> fft_cos;
  std::vector<double> fft_sin;
};

void radix2_complex_fft(const PortableFftTable& table, double* re, double* im,
                        double sign) {
  const std::uint32_t n = table.size;
  for (std::uint32_t i = 1, j = 0; i < n; ++i) {
    std::uint32_t bit = n >> 1;
    for (; (j & bit) != 0; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      std::swap(re[i], re[j]);
      std::swap(im[i], im[j]);
    }
  }
  for (std::uint32_t len = 2; len <= n; len <<= 1) {
    const std::uint32_t half = len >> 1;
    const double* cos_row = table.fft_cos.data() + half;
    const double* sin_row = table.fft_sin.data() + half;
    for (std::uint32_t i = 0; i < n; i += len) {
      for (std::uint32_t j = 0; j < half; ++j) {
        const double w_re = cos_row[j];
        const double w_im = sign * sin_row[j];
        const double u_re = re[i + j];
        const double u_im = im[i + j];
        const double v_re = re[i + j + half] * w_re - im[i + j + half] * w_im;
        const double v_im = re[i + j + half] * w_im + im[i + j + half] * w_re;
        re[i + j] = u_re + v_re;
        im[i + j] = u_im + v_im;
        re[i + j + half] = u_re - v_re;
        im[i + j + half] = u_im - v_im;
      }
    }
  }
}

void bit_reverse_permute(double* re, double* im, std::uint32_t n) {
  for (std::uint32_t i = 1, j = 0; i < n; ++i) {
    std::uint32_t bit = n >> 1;
    for (; (j & bit) != 0; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      std::swap(re[i], re[j]);
      std::swap(im[i], im[j]);
    }
  }
}

void twist(const PortableFftTable& table, double* re, double* im, double sign) {
  for (std::uint32_t i = 0; i < table.size; ++i) {
    const double r = re[i];
    const double imv = im[i];
    const double c = table.twist_cos[i];
    const double s = sign * table.twist_sin[i];
    re[i] = r * c - imv * s;
    im[i] = r * s + imv * c;
  }
}

void* make_table(std::int32_t degree) {
  if (degree < 16 || !std::has_single_bit(static_cast<std::uint32_t>(degree))) {
    throw std::invalid_argument("SPQLIOS degree must be a power of two >= 16");
  }
  return new PortableFftTable(static_cast<std::uint32_t>(degree));
}

}  // namespace

void* safe_malloc(std::size_t size) {
  void* buffer = std::malloc(size);
  if (buffer == nullptr) std::abort();
  return buffer;
}

void* safe_aligned_malloc(std::size_t size) {
  void* buffer = nullptr;
  if (posix_memalign(&buffer, 64, size) != 0) std::abort();
  return buffer;
}

void* new_fft_table(std::int32_t degree) { return make_table(degree); }
void* new_ifft_table(std::int32_t degree) { return make_table(degree); }
void delete_fft_table(void* table) { delete static_cast<PortableFftTable*>(table); }
void delete_ifft_table(void* table) { delete static_cast<PortableFftTable*>(table); }

double* fft_table_get_buffer(const void* table) {
  return static_cast<const PortableFftTable*>(table)->buffer.get();
}

double* ifft_table_get_buffer(const void* table) {
  return fft_table_get_buffer(table);
}

void ifft(const void* opaque_table, double* data) {
  const auto& table = *static_cast<const PortableFftTable*>(opaque_table);
  double* re = data;
  double* im = data + table.size;
  twist(table, re, im, 1.0);
  radix2_complex_fft(table, re, im, 1.0);
  bit_reverse_permute(re, im, table.size);
}

void fft(const void* opaque_table, double* data) {
  const auto& table = *static_cast<const PortableFftTable*>(opaque_table);
  double* re = data;
  double* im = data + table.size;
  bit_reverse_permute(re, im, table.size);
  radix2_complex_fft(table, re, im, -1.0);
  twist(table, re, im, -1.0);
}

void fft_model(const void* table) { fft(table, fft_table_get_buffer(table)); }
void ifft_model(void* table) { ifft(table, ifft_table_get_buffer(table)); }
