#include "algebra/polynomial_mod2k.hpp"

#include <algorithm>
#include <stdexcept>

namespace dyadoche::algebra::detail {

void trim(Poly& value) {
  while (!value.empty() && value.back() == 0) value.pop_back();
}

Poly poly_add(const Poly& a, const Poly& b) {
  const auto n = std::max(a.size(), b.size());
  Poly out(n, 0);
  for (std::size_t i = 0; i < a.size(); ++i) out[i] += a[i];
  for (std::size_t i = 0; i < b.size(); ++i) out[i] += b[i];
  trim(out);
  return out;
}

Poly poly_sub(const Poly& a, const Poly& b) {
  const auto n = std::max(a.size(), b.size());
  Poly out(n, 0);
  for (std::size_t i = 0; i < a.size(); ++i) out[i] += a[i];
  for (std::size_t i = 0; i < b.size(); ++i) out[i] -= b[i];
  trim(out);
  return out;
}

Poly poly_mul(const Poly& lhs, const Poly& rhs) {
  if (lhs.empty() || rhs.empty()) return {};
  Poly out(lhs.size() + rhs.size() - 1, 0);
  for (std::size_t i = 0; i < lhs.size(); ++i) {
    if (!lhs[i]) continue;
    for (std::size_t j = 0; j < rhs.size(); ++j) {
      out[i + j] += lhs[i] * rhs[j];
    }
  }
  trim(out);
  return out;
}

std::pair<Poly, Poly> poly_divmod(Poly dividend, const Poly& divisor) {
  if (divisor.empty() || divisor.back() != 1) {
    throw std::invalid_argument("polynomial division requires a monic divisor");
  }
  if (dividend.size() < divisor.size()) return {{}, std::move(dividend)};
  Poly quotient(dividend.size() - divisor.size() + 1, 0);
  while (dividend.size() >= divisor.size()) {
    const std::size_t shift = dividend.size() - divisor.size();
    const std::uint64_t coefficient = dividend.back();
    quotient[shift] = coefficient;
    for (std::size_t i = 0; i < divisor.size(); ++i) {
      dividend[i + shift] -= coefficient * divisor[i];
    }
    trim(dividend);
  }
  trim(quotient);
  return {std::move(quotient), std::move(dividend)};
}

Poly poly_mod(const Poly& value, const Poly& modulus) {
  return poly_divmod(value, modulus).second;
}

Poly poly_mul_mod(const Poly& lhs, const Poly& rhs, const Poly& modulus) {
  return poly_mod(poly_mul(lhs, rhs), modulus);
}

Poly multiply_by_z_mod(const Poly& value, const Poly& modulus) {
  Poly shifted(value.size() + 1, 0);
  for (std::size_t i = 0; i < value.size(); ++i) shifted[i + 1] = value[i];
  return poly_mod(shifted, modulus);
}

Poly parity(Poly p) {
  for (auto& x : p) x &= 1;
  trim(p);
  return p;
}

Poly binary_remainder(Poly a, const Poly& b) {
  if (b.empty()) throw std::invalid_argument("zero binary divisor");
  while (a.size() >= b.size()) {
    const auto shift = a.size() - b.size();
    for (std::size_t i = 0; i < b.size(); ++i) a[i + shift] ^= b[i];
    trim(a);
  }
  return a;
}

Poly general_inverse(const Poly& value, const Poly& modulus) {
  const auto bm = parity(modulus);
  Poly u = binary_remainder(parity(value), bm), v = bm, a{1}, b;
  while (u.size() > 1) {
    if (u.size() < v.size()) {
      std::swap(u, v);
      std::swap(a, b);
    }
    const auto shift = u.size() - v.size();
    for (std::size_t i = 0; i < v.size(); ++i) u[i + shift] ^= v[i];
    trim(u);
    a.resize(std::max(a.size(), b.size() + shift), 0);
    for (std::size_t i = 0; i < b.size(); ++i) a[i + shift] ^= b[i];
    trim(a);
  }
  if (u != Poly{1}) {
    throw std::invalid_argument("cyclotomic factors not coprime modulo 2");
  }
  Poly inv = binary_remainder(a, bm);
  const auto reduced = poly_mod(value, modulus);
  for (int i = 0; i < 6; ++i) {
    auto correction = poly_mul_mod(reduced, inv, modulus);
    for (auto& x : correction) x = 0 - x;
    if (correction.empty()) correction.resize(1);
    correction[0] += 2;
    inv = poly_mul_mod(inv, correction, modulus);
  }
  if (poly_mul_mod(reduced, inv, modulus) != Poly{1}) {
    throw std::runtime_error("cyclotomic inverse failed modulo 2^64");
  }
  return inv;
}

Poly cyclotomic_polynomial(std::size_t m, std::map<std::size_t, Poly>& cache) {
  if (cache.contains(m)) return cache.at(m);
  Poly p(m + 1, 0);
  p[0] = 0 - std::uint64_t{1};
  p[m] = 1;
  for (std::size_t d = 1; d < m; ++d) {
    if (m % d == 0) {
      auto [quotient, remainder] =
          poly_divmod(p, cyclotomic_polynomial(d, cache));
      if (!remainder.empty()) {
        throw std::runtime_error("inexact cyclotomic division");
      }
      p = std::move(quotient);
    }
  }
  cache.emplace(m, p);
  return p;
}

}  // namespace dyadoche::algebra::detail
