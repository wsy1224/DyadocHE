#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <utility>
#include <vector>

namespace dyadoche::algebra::detail {

using Poly = std::vector<std::uint64_t>;

void trim(Poly& value);
Poly poly_add(const Poly& a, const Poly& b);
Poly poly_sub(const Poly& a, const Poly& b);
Poly poly_mul(const Poly& lhs, const Poly& rhs);
std::pair<Poly, Poly> poly_divmod(Poly dividend, const Poly& divisor);
Poly poly_mod(const Poly& value, const Poly& modulus);
Poly poly_mul_mod(const Poly& lhs, const Poly& rhs, const Poly& modulus);
Poly multiply_by_z_mod(const Poly& value, const Poly& modulus);
Poly parity(Poly p);
Poly binary_remainder(Poly a, const Poly& b);
Poly general_inverse(const Poly& value, const Poly& modulus);
Poly cyclotomic_polynomial(std::size_t m, std::map<std::size_t, Poly>& cache);

}  // namespace dyadoche::algebra::detail
