#pragma once

#include <cstdint>
#include <random>

namespace dyadoche::crypto {

// Rounded Gaussian sampler round(N(0, sigma^2)); returns 0 when sigma == 0.
[[nodiscard]] std::int64_t sample_discrete_gaussian(double sigma,
                                                    std::mt19937_64& random);

}  // namespace dyadoche::crypto
