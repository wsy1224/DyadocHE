#include "spqlios-fft.h"

#include <Accelerate/Accelerate.h>

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <numbers>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

struct FftSetupDeleter {
  void operator()(FFTSetupD setup) const { vDSP_destroy_fftsetupD(setup); }
};

struct BufferDeleter {
  void operator()(double* buffer) const { std::free(buffer); }
};

struct FftTable {
  explicit FftTable(std::uint32_t degree)
      : size(degree / 2),
        log_size(std::countr_zero(size)),
        setup(vDSP_create_fftsetupD(log_size, kFFTRadix2)),
        buffer(static_cast<double*>(safe_aligned_malloc(degree * sizeof(double)))),
        cosine(size),
        sine(size) {
    if (!setup) throw std::runtime_error("failed to allocate vDSP FFT setup");
    std::uint32_t reversed = 0;
    for (std::uint32_t i = 0; i < size; ++i) {
      const double angle = std::numbers::pi * i / degree;
      cosine[i] = std::cos(angle);
      sine[i] = std::sin(angle);
      if (i < reversed) swaps.emplace_back(i, reversed);
      std::uint32_t bit = size / 2;
      while ((reversed & bit) != 0) {
        reversed ^= bit;
        bit >>= 1;
      }
      reversed ^= bit;
    }
  }

  const std::uint32_t size;
  const vDSP_Length log_size;
  std::unique_ptr<std::remove_pointer_t<FFTSetupD>, FftSetupDeleter> setup;
  std::unique_ptr<double, BufferDeleter> buffer;
  std::vector<double> cosine;
  std::vector<double> sine;
  std::vector<std::pair<std::uint32_t, std::uint32_t>> swaps;
};

void* make_table(std::int32_t degree) {
  if (degree < 16 || !std::has_single_bit(static_cast<std::uint32_t>(degree))) {
    throw std::invalid_argument("SPQLIOS degree must be a power of two >= 16");
  }
  return new FftTable(static_cast<std::uint32_t>(degree));
}

void permute(const FftTable& table, const DSPDoubleSplitComplex& data) {
  for (const auto& [i, j] : table.swaps) {
    std::swap(data.realp[i], data.realp[j]);
    std::swap(data.imagp[i], data.imagp[j]);
  }
}

void twist(const FftTable& table, const DSPDoubleSplitComplex& data,
           double sign) {
  for (std::uint32_t i = 0; i < table.size; ++i) {
    const double re = data.realp[i];
    const double im = data.imagp[i];
    const double s = sign * table.sine[i];
    const double c = table.cosine[i];
    data.realp[i] = re * c - im * s;
    data.imagp[i] = re * s + im * c;
  }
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

void delete_fft_table(void* table) { delete static_cast<FftTable*>(table); }
void delete_ifft_table(void* table) { delete static_cast<FftTable*>(table); }

double* fft_table_get_buffer(const void* table) {
  return static_cast<const FftTable*>(table)->buffer.get();
}

double* ifft_table_get_buffer(const void* table) {
  return fft_table_get_buffer(table);
}

void ifft(const void* opaque_table, double* data) {
  const auto& table = *static_cast<const FftTable*>(opaque_table);
  DSPDoubleSplitComplex split{data, data + table.size};
  twist(table, split, 1.0);
  vDSP_fft_zipD(table.setup.get(), &split, 1, table.log_size, FFT_INVERSE);
  permute(table, split);
}

void fft(const void* opaque_table, double* data) {
  const auto& table = *static_cast<const FftTable*>(opaque_table);
  DSPDoubleSplitComplex split{data, data + table.size};
  permute(table, split);
  vDSP_fft_zipD(table.setup.get(), &split, 1, table.log_size, FFT_FORWARD);
  twist(table, split, -1.0);
}

void fft_model(const void* table) { fft(table, fft_table_get_buffer(table)); }
void ifft_model(void* table) { ifft(table, ifft_table_get_buffer(table)); }
