#include "crypto/noise.hpp"

#include <cmath>
#include <stdexcept>

namespace dyadoche::crypto {

std::int64_t sample_discrete_gaussian(double sigma, std::mt19937_64& random) {
  if (sigma < 0.0 || !std::isfinite(sigma)) {
    throw std::invalid_argument("Gaussian sigma must be finite and nonnegative");
  }
  if (sigma == 0.0) return 0;
  std::normal_distribution<double> distribution(0.0, sigma);
  return static_cast<std::int64_t>(std::llround(distribution(random)));
}

}  // namespace dyadoche::crypto
