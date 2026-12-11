#include "algebra/crt_plan.hpp"

#include "algebra/polynomial_mod2k.hpp"

#include <algorithm>
#include <array>
#include <fstream>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace dyadoche::algebra {
namespace {

using namespace detail;
using u64 = std::uint64_t;

Poly folded(const Poly& p, std::size_t n) {
  Poly out(n, 0);
  for (std::size_t j = 0; j < p.size(); ++j) {
    if ((j / n) & 1) out[j % n] -= p[j];
    else out[j % n] += p[j];
  }
  return out;
}

Poly mask_low_bits(Poly p, unsigned bits) {
  if (bits < 64) {
    const u64 mask = (u64{1} << bits) - 1;
    for (auto& c : p) c &= mask;
  }
  trim(p);
  return p;
}

Poly trim_mod2(Poly p) {
  for (auto& c : p) c &= 1;
  trim(p);
  return p;
}

std::tuple<Poly, Poly, Poly> poly_xgcd_gf2(Poly a, Poly b) {
  a = trim_mod2(std::move(a));
  b = trim_mod2(std::move(b));
  Poly u0{1}, u1, v0, v1{1};
  while (!b.empty()) {
    auto [q, r] = poly_divmod(a, b);
    q = trim_mod2(std::move(q));
    r = trim_mod2(std::move(r));
    a = std::move(b);
    b = std::move(r);
    auto next_u = trim_mod2(poly_sub(u0, poly_mul(q, u1)));
    u0 = std::move(u1);
    u1 = std::move(next_u);
    auto next_v = trim_mod2(poly_sub(v0, poly_mul(q, v1)));
    v0 = std::move(v1);
    v1 = std::move(next_v);
  }
  return {std::move(a), std::move(u0), std::move(v0)};
}

std::pair<Poly, Poly> hensel_lift_pair_64(const Poly& F, const Poly& f0_mod2,
                                          const Poly& g0_mod2) {
  auto [gcd, s, t] = poly_xgcd_gf2(f0_mod2, g0_mod2);
  if (gcd.size() != 1 || gcd[0] != 1) {
    throw std::invalid_argument("Hensel factors must be coprime mod 2");
  }
  const auto df = f0_mod2.size() - 1;
  const auto dg = g0_mod2.size() - 1;
  auto f = trim_mod2(f0_mod2);
  auto g = trim_mod2(g0_mod2);
  unsigned bits = 1;
  while (bits < 64) {
    const unsigned next_bits = std::min(bits * 2, 64U);
    const auto e = mask_low_bits(poly_sub(F, poly_mul(f, g)), next_bits);
    const auto se = mask_low_bits(poly_mul(s, e), next_bits);
    auto [q, r] = poly_divmod(se, g);
    q = mask_low_bits(std::move(q), next_bits);
    r = mask_low_bits(std::move(r), next_bits);
    auto f_new = mask_low_bits(
        poly_add(f, poly_add(poly_mul(t, e), poly_mul(q, f))), next_bits);
    auto g_new = mask_low_bits(poly_add(g, r), next_bits);
    f_new.resize(df + 1, 0);
    g_new.resize(dg + 1, 0);
    trim(f_new);
    trim(g_new);
    const auto e2 = mask_low_bits(
        poly_sub(poly_add(poly_mul(s, f_new), poly_mul(t, g_new)), Poly{1}),
        next_bits);
    const auto se2 = mask_low_bits(poly_mul(s, e2), next_bits);
    auto [q2, r2] = poly_divmod(se2, g_new);
    s = mask_low_bits(poly_sub(s, r2), next_bits);
    t = mask_low_bits(
        poly_sub(t, poly_add(poly_mul(t, e2), poly_mul(q2, f_new))), next_bits);
    f = std::move(f_new);
    g = std::move(g_new);
    bits = next_bits;
  }
  return {std::move(f), std::move(g)};
}

std::array<Poly, 2> get_g7_factors(std::map<std::size_t, Poly>& phi_cache) {
  const auto& phi7 = cyclotomic_polynomial(7, phi_cache);
  const auto [f0, f1] =
      hensel_lift_pair_64(phi7, Poly{1, 1, 0, 1}, Poly{1, 0, 1, 1});
  return {f0, f1};
}

Poly substitute_pow2(const Poly& p, std::size_t mult) {
  if (p.empty()) return {};
  Poly out(mult * (p.size() - 1) + 1, 0);
  for (std::size_t i = 0; i < p.size(); ++i) out[i * mult] = p[i];
  trim(out);
  return out;
}

std::vector<u64> invert_matrix_mod64(const std::vector<u64>& mat,
                                     std::size_t f) {
  std::vector<u64> aug(f * 2 * f, 0);
  for (std::size_t r = 0; r < f; ++r) {
    for (std::size_t c = 0; c < f; ++c) {
      aug[r * (2 * f) + c] = mat[r * f + c] & 1;
    }
    aug[r * (2 * f) + f + r] = 1;
  }
  for (std::size_t col = 0; col < f; ++col) {
    std::size_t pivot = col;
    while (pivot < f && aug[pivot * (2 * f) + col] == 0) ++pivot;
    if (pivot == f) {
      throw std::invalid_argument(
          "hybrid CRT change-of-basis matrix is singular mod 2");
    }
    if (pivot != col) {
      for (std::size_t cc = 0; cc < 2 * f; ++cc) {
        std::swap(aug[col * (2 * f) + cc], aug[pivot * (2 * f) + cc]);
      }
    }
    for (std::size_t r = 0; r < f; ++r) {
      if (r != col && aug[r * (2 * f) + col] == 1) {
        for (std::size_t cc = 0; cc < 2 * f; ++cc) {
          aug[r * (2 * f) + cc] ^= aug[col * (2 * f) + cc];
        }
      }
    }
  }
  std::vector<u64> inv(f * f);
  for (std::size_t r = 0; r < f; ++r) {
    for (std::size_t c = 0; c < f; ++c) {
      inv[r * f + c] = aug[r * (2 * f) + f + c];
    }
  }
  std::vector<u64> mx(f * f), corr(f * f), next(f * f);
  for (int iter = 0; iter < 6; ++iter) {
    std::ranges::fill(mx, 0);
    for (std::size_t r = 0; r < f; ++r) {
      for (std::size_t k = 0; k < f; ++k) {
        const u64 a = mat[r * f + k];
        if (!a) continue;
        for (std::size_t c = 0; c < f; ++c) {
          mx[r * f + c] += a * inv[k * f + c];
        }
      }
    }
    for (std::size_t r = 0; r < f; ++r) {
      for (std::size_t c = 0; c < f; ++c) {
        corr[r * f + c] = (r == c ? 2 : 0) - mx[r * f + c];
      }
    }
    std::ranges::fill(next, 0);
    for (std::size_t r = 0; r < f; ++r) {
      for (std::size_t k = 0; k < f; ++k) {
        const u64 a = inv[r * f + k];
        if (!a) continue;
        for (std::size_t c = 0; c < f; ++c) {
          next[r * f + c] += a * corr[k * f + c];
        }
      }
    }
    inv.swap(next);
  }
  return inv;
}

HybridBlockKind parse_block_kind(std::string_view name) {
  if (name == "cyclic") return HybridBlockKind::Cyclic;
  if (name == "exact_pm1") return HybridBlockKind::ExactPm1;
  if (name == "tensor_pm1") return HybridBlockKind::TensorPm1;
  if (name == "hensel7") return HybridBlockKind::Hensel7;
  throw std::invalid_argument("unknown hybrid CRT block kind: " +
                              std::string(name));
}

// ---------------------------------------------------------------------------
// Canonical embedded n = 1024 specs (bit-exact match with locked_params & noise_calc.py)
// ---------------------------------------------------------------------------
constexpr std::string_view kCyclicN1024Spec = R"(
carrier-crt-v1 1024 86 85 43
31 1 31
32 6 1 2 4 8 16 32
33 1 33
34 2 17 34
35 1 35
36 3 9 18 36
37 1 37
38 2 19 38
39 1 39
40 4 5 10 20 40
41 1 41
42 2 21 42
43 1 43
44 3 11 22 44
45 1 45
46 2 23 46
47 1 47
48 5 3 6 12 24 48
49 1 49
50 2 25 50
51 1 51
52 3 13 26 52
53 1 53
54 2 27 54
55 1 55
56 4 7 14 28 56
57 1 57
58 2 29 58
59 1 59
60 3 15 30 60
61 1 61
63 1 63
65 1 65
67 1 67
69 1 69
71 1 71
73 1 73
75 1 75
77 1 77
79 1 79
81 1 81
83 1 83
85 1 85
)";

constexpr std::string_view kPm1N1024Spec = R"(
hybrid-crt-v1 1024 70 69 44
cyclic 1 1 5 0 0
exact_pm1 3 1 4 0 1
exact_pm1 5 1 3 0 4
exact_pm1 7 1 3 0 0
exact_pm1 9 1 3 0 2
exact_pm1 11 1 2 0 2
exact_pm1 13 1 2 0 12
exact_pm1 15 1 2 0 10
cyclic 1 17 1 0 0
cyclic 1 19 1 0 0
tensor_pm1 3 7 1 0 2
cyclic 1 23 1 0 0
exact_pm1 25 1 1 0 11
exact_pm1 27 1 1 0 17
cyclic 1 29 0 0 0
cyclic 1 31 0 0 0
tensor_pm1 3 11 1 0 2
tensor_pm1 5 7 0 0 3
cyclic 1 37 0 0 0
tensor_pm1 3 13 0 0 1
cyclic 1 41 0 0 0
cyclic 1 43 0 0 0
exact_pm1 45 1 1 0 19
cyclic 1 47 0 0 0
exact_pm1 49 1 0 0 19
tensor_pm1 3 17 0 0 2
cyclic 1 53 0 0 0
tensor_pm1 5 11 0 0 3
tensor_pm1 3 19 0 0 0
cyclic 1 59 0 0 0
cyclic 1 61 0 0 0
exact_pm1 63 1 0 0 32
tensor_pm1 5 13 0 0 2
cyclic 1 67 0 0 0
tensor_pm1 3 23 0 0 1
cyclic 1 71 0 0 0
exact_pm1 75 1 0 0 70
tensor_pm1 7 11 0 0 5
exact_pm1 81 1 0 0 80
tensor_pm1 5 17 0 0 1
tensor_pm1 3 29 0 0 2
tensor_pm1 3 31 0 0 0
exact_pm1 99 1 0 0 86
tensor_pm1 15 7 0 0 13
)";

constexpr std::string_view kTensorH7N1024Spec = R"(
hybrid-crt-v1 1024 65 64 52
cyclic 1 1 5 0 0
exact_pm1 3 1 4 0 0
exact_pm1 5 1 3 0 0
hensel7 7 1 3 0 2
hensel7 7 1 3 1 6
exact_pm1 9 1 2 0 8
exact_pm1 11 1 2 0 0
cyclic 1 13 1 0 0
exact_pm1 15 1 2 0 12
cyclic 1 17 1 0 0
cyclic 1 19 1 0 0
hensel7 7 3 2 0 1
hensel7 7 3 2 1 3
cyclic 1 23 0 0 0
exact_pm1 25 1 1 0 8
exact_pm1 27 1 1 0 17
cyclic 1 29 0 0 0
cyclic 1 31 0 0 0
tensor_pm1 3 11 0 0 0
hensel7 7 5 1 0 6
hensel7 7 5 1 1 1
cyclic 1 37 0 0 0
tensor_pm1 3 13 0 0 2
cyclic 1 41 0 0 0
cyclic 1 43 0 0 0
exact_pm1 45 1 0 0 36
cyclic 1 47 0 0 0
exact_pm1 49 1 0 0 29
tensor_pm1 3 17 0 0 1
cyclic 1 53 0 0 0
tensor_pm1 5 11 0 0 3
tensor_pm1 3 19 0 0 2
cyclic 1 59 0 0 0
cyclic 1 61 0 0 0
exact_pm1 63 1 0 0 41
tensor_pm1 5 13 0 0 0
tensor_pm1 3 23 0 0 2
exact_pm1 75 1 0 0 68
hensel7 7 11 0 0 0
hensel7 7 11 0 1 4
exact_pm1 81 1 0 0 56
tensor_pm1 3 29 0 0 0
hensel7 7 13 0 0 2
hensel7 7 13 0 1 6
tensor_pm1 3 31 0 0 0
exact_pm1 99 1 0 0 86
hensel7 7 15 0 0 6
hensel7 7 15 0 1 5
hensel7 7 17 0 0 1
hensel7 7 17 0 1 3
hensel7 7 19 0 0 3
hensel7 7 19 0 1 5
)";

}  // namespace

std::string_view carrier_name(CrtCarrierKind kind) {
  switch (kind) {
    case CrtCarrierKind::Cyclic:
      return "cyclic";
    case CrtCarrierKind::TensorPm1:
      return "pm1";
    case CrtCarrierKind::TensorH7:
      return "tensor";
  }
  return "unknown";
}

CrtCarrierKind parse_carrier_kind(std::string_view name) {
  if (name == "cyclic") return CrtCarrierKind::Cyclic;
  if (name == "pm1" || name == "tensor_pm1") return CrtCarrierKind::TensorPm1;
  if (name == "tensor" || name == "h7" || name == "tensor_h7") {
    return CrtCarrierKind::TensorH7;
  }
  throw std::invalid_argument("unknown CRT carrier kind: " + std::string(name));
}

// ---------------------------------------------------------------------------
// MatrixDecomposition helpers
// ---------------------------------------------------------------------------
std::vector<std::uint64_t> MatrixDecomposition::apply(
    const SparseMatrix& matrix, std::span<const std::uint64_t> input) const {
  std::vector<std::uint64_t> output(matrix.size(), 0);
  for (std::size_t row = 0; row < matrix.size(); ++row) {
    for (const SparseEntry entry : matrix[row]) {
      if (entry.column >= input.size()) {
        throw std::invalid_argument("sparse matrix column is out of range");
      }
      output[row] += entry.coefficient * input[entry.column];
    }
  }
  return output;
}

std::vector<std::uint64_t> MatrixDecomposition::multiply(
    std::span<const std::uint64_t> mask,
    std::span<const std::uint64_t> secret) const {
  const auto preprocessed = preprocess_secret(secret);
  const auto components = apply(component_map(mask), preprocessed);
  return apply(interpolation_map(), components);
}

// ---------------------------------------------------------------------------
// CyclicCrtPlan
// ---------------------------------------------------------------------------
struct CyclicCrtPlan::Impl {
  enum class Kind { Cyclic, Zero, Infinity };
  struct Block {
    Kind kind;
    std::size_t period = 0;
    std::size_t offset = 0;
    Poly factor;
  };
  CyclicCrtSpec spec;
  std::size_t width = 0;
  std::size_t finite_degree = 0;
  std::size_t infinity_shift = 0;
  std::vector<Block> blocks;
  std::vector<Poly> secret_rows;
  std::vector<std::vector<std::size_t>> supports;
  SparseMatrix reconstruction;
};

CyclicCrtPlan::CyclicCrtPlan(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
CyclicCrtPlan::~CyclicCrtPlan() = default;
CyclicCrtPlan::CyclicCrtPlan(CyclicCrtPlan&&) noexcept = default;
CyclicCrtPlan& CyclicCrtPlan::operator=(CyclicCrtPlan&&) noexcept = default;

CyclicCrtPlan CyclicCrtPlan::create(const CyclicCrtSpec& spec) {
  const auto n = spec.dimension;
  if (!n || n > 16384 || spec.zero_length > n || spec.infinity_length > n) {
    throw std::invalid_argument("invalid cyclic CRT dimensions");
  }
  auto out = std::make_unique<Impl>();
  out->spec = spec;
  std::map<std::size_t, Poly> cache;
  std::map<std::size_t, std::size_t> root_owner;
  Poly finite{1};
  for (std::size_t b = 0; b < spec.cyclic.size(); ++b) {
    const auto& c = spec.cyclic[b];
    if (!c.period || c.period > 4 * n + 1 || c.factor_orders.empty()) {
      throw std::invalid_argument("invalid cyclic carrier");
    }
    Poly factor{1};
    std::set<std::size_t> selected;
    for (auto order : c.factor_orders) {
      if (!order || c.period % order || !selected.insert(order).second) {
        throw std::invalid_argument(
            "cyclic factor orders must be distinct divisors");
      }
      auto odd = order;
      while ((odd & 1) == 0) odd /= 2;
      auto [it, inserted] = root_owner.emplace(odd, b);
      if (!inserted && it->second != b) {
        throw std::invalid_argument(
            "one odd root class split across CRT blocks");
      }
      factor = poly_mul(factor, cyclotomic_polynomial(order, cache));
    }
    Poly carrier(c.period + 1, 0);
    carrier[0] = 0 - u64{1};
    carrier.back() = 1;
    if (!poly_mod(carrier, factor).empty()) {
      throw std::invalid_argument("factor does not divide carrier");
    }
    out->blocks.push_back({Impl::Kind::Cyclic, c.period, out->width, factor});
    out->width += c.period;
    finite = poly_mul(finite, factor);
  }
  if (spec.zero_length) {
    Poly factor(spec.zero_length + 1, 0);
    factor.back() = 1;
    out->blocks.push_back(
        {Impl::Kind::Zero, spec.zero_length, out->width, factor});
    out->width += spec.zero_length;
    finite = poly_mul(finite, factor);
  }
  out->finite_degree = finite.size() - 1;
  const auto total = out->finite_degree + spec.infinity_length;
  if (total < 2 * n - 1 || out->width + spec.infinity_length > 16 * n) {
    throw std::invalid_argument("cyclic CRT degree coverage or width invalid");
  }
  out->infinity_shift = total - (2 * n - 1);
  if (spec.infinity_length) {
    out->blocks.push_back(
        {Impl::Kind::Infinity, spec.infinity_length, out->width, {}});
    out->width += spec.infinity_length;
  }

  out->secret_rows.assign(out->width, Poly(n, 0));
  out->supports.resize(out->width);
  out->reconstruction.resize(n);

  for (const auto& block : out->blocks) {
    const auto m = block.period;
    const auto off = block.offset;
    if (block.kind == Impl::Kind::Infinity) {
      Poly inverse(m, 0);
      inverse[0] = 1;
      for (std::size_t k = 1; k < m; ++k) {
        for (std::size_t j = 1; j <= k && j < finite.size(); ++j) {
          inverse[k] -= finite[finite.size() - 1 - j] * inverse[k - j];
        }
      }
      for (std::size_t j = 0; j < m; ++j) {
        Poly u(m, 0);
        for (std::size_t k = j; k < m; ++k) u[m - 1 - k] = inverse[k - j];
        out->secret_rows[off + j] = folded(poly_mul(finite, u), n);
      }
    } else {
      auto [cofactor, remainder] = poly_divmod(finite, block.factor);
      if (!remainder.empty()) {
        throw std::runtime_error("inexact finite CRT division");
      }
      const auto inverse = general_inverse(cofactor, block.factor);
      Poly column = poly_mul(cofactor, inverse);
      const auto f = block.factor.size() - 1;
      std::vector<Poly> columns;
      columns.reserve(f);
      for (std::size_t e = 0; e < f; ++e) {
        columns.push_back(folded(column, n));
        column = multiply_by_z_mod(column, finite);
      }
      Poly power{1};
      for (std::size_t u = 0; u < m; ++u) {
        for (std::size_t e = 0; e < power.size(); ++e) {
          if (!power[e]) continue;
          for (std::size_t j = 0; j < n; ++j) {
            out->secret_rows[off + u][j] += power[e] * columns[e][j];
          }
        }
        power = multiply_by_z_mod(power, block.factor);
      }
    }
    for (std::size_t u = 0; u < m; ++u) {
      auto& support = out->supports[off + u];
      if (block.kind == Impl::Kind::Cyclic) {
        for (std::size_t e = 0; e + 1 < block.factor.size(); ++e) {
          support.push_back(off + (u + e) % m);
        }
      } else {
        const auto shift =
            block.kind == Impl::Kind::Infinity ? out->infinity_shift : 0;
        for (std::size_t v = u + shift; v < m; ++v) support.push_back(off + v);
      }
    }
    if (block.kind == Impl::Kind::Cyclic) {
      for (std::size_t j = 0; j < n; ++j) {
        out->reconstruction[j].push_back({off + j % m, 1});
      }
    } else if (block.kind == Impl::Kind::Zero) {
      for (std::size_t j = 0; j < m; ++j) {
        out->reconstruction[j].push_back({off + j, 1});
      }
    } else {
      for (std::size_t j = 0; j < m; ++j) {
        out->reconstruction[n - 1 - j].push_back({off + j, 1});
      }
    }
  }
  return CyclicCrtPlan(std::move(out));
}

std::size_t CyclicCrtPlan::degree() const { return impl_->spec.dimension; }
std::size_t CyclicCrtPlan::preprocessed_size() const { return impl_->width; }
std::size_t CyclicCrtPlan::intermediate_size() const { return impl_->width; }
const CyclicCrtSpec& CyclicCrtPlan::specification() const { return impl_->spec; }
const std::vector<std::vector<std::size_t>>&
CyclicCrtPlan::component_structural_supports() const {
  return impl_->supports;
}
const SparseMatrix& CyclicCrtPlan::interpolation_map() const {
  return impl_->reconstruction;
}

std::vector<u64> CyclicCrtPlan::preprocess_secret(
    std::span<const u64> secret) const {
  if (secret.size() != degree()) {
    throw std::invalid_argument("cyclic CRT secret shape mismatch");
  }
  Poly out(preprocessed_size(), 0);
  for (std::size_t i = 0; i < out.size(); ++i) {
    u64 acc = 0;
    const auto& row = impl_->secret_rows[i];
    for (std::size_t j = 0; j < secret.size(); ++j) acc += row[j] * secret[j];
    out[i] = acc;
  }
  return out;
}

SparseMatrix CyclicCrtPlan::component_map(std::span<const u64> mask) const {
  if (mask.size() != degree()) {
    throw std::invalid_argument("cyclic CRT mask shape mismatch");
  }
  Poly a(degree());
  a[0] = mask[0];
  for (std::size_t j = 1; j < degree(); ++j) a[degree() - j] = 0 - mask[j];
  trim(a);

  SparseMatrix result(intermediate_size());
  for (const auto& b : impl_->blocks) {
    Poly c;
    if (b.kind == Impl::Kind::Cyclic || b.kind == Impl::Kind::Zero) {
      c = poly_mod(a, b.factor);
    } else {
      c.assign(b.period, 0);
      auto a_full = a;
      a_full.resize(degree(), 0);
      for (std::size_t j = impl_->infinity_shift; j < b.period; ++j) {
        c[j] = a_full[degree() - 1 - (j - impl_->infinity_shift)];
      }
    }
    for (std::size_t u = 0; u < b.period; ++u) {
      for (const auto v : impl_->supports[b.offset + u]) {
        const auto index = b.kind == Impl::Kind::Cyclic
                               ? (v - b.offset + b.period - u) % b.period
                               : v - b.offset - u;
        if (index < c.size() && c[index]) {
          result[b.offset + u].push_back({v, c[index]});
        }
      }
    }
  }
  return result;
}

CyclicCrtSpec read_cyclic_crt_spec(std::istream& input) {
  CyclicCrtSpec spec;
  std::string version;
  std::size_t blocks = 0;
  if (!(input >> version >> spec.dimension >> spec.zero_length >>
        spec.infinity_length >> blocks) ||
      version != "carrier-crt-v1" || !spec.dimension || spec.dimension > 16384 ||
      blocks > 4 * spec.dimension) {
    throw std::invalid_argument("invalid cyclic CRT plan header");
  }
  for (std::size_t i = 0; i < blocks; ++i) {
    CyclicCarrierSpec block;
    std::size_t count = 0;
    if (!(input >> block.period >> count) || !count ||
        count > 4 * spec.dimension) {
      throw std::invalid_argument("invalid cyclic CRT plan block");
    }
    block.factor_orders.resize(count);
    for (auto& x : block.factor_orders) {
      if (!(input >> x)) throw std::invalid_argument("truncated cyclic plan");
    }
    spec.cyclic.push_back(std::move(block));
  }
  std::string trailing;
  if (input >> trailing) {
    throw std::invalid_argument("trailing data in cyclic CRT plan");
  }
  return spec;
}

// ---------------------------------------------------------------------------
// HybridCrtPlan (TensorPm1 / TensorH7)
// ---------------------------------------------------------------------------
struct HybridCrtPlan::Impl {
  struct Block {
    HybridCrtBlockSpec spec;
    std::size_t m = 0;
    std::size_t e = 0;
    std::size_t f_y = 0;
    std::size_t f = 0;
    std::size_t offset = 0;
    Poly g;
    Poly fy;
    Poly h;
    std::vector<u64> z_to_ay;
  };

  HybridCrtSpec spec;
  std::size_t width = 0;
  std::size_t zero_offset = 0;
  std::size_t inf_offset = 0;
  std::size_t finite_degree = 0;
  std::size_t infinity_shift = 0;
  Poly finite_poly;
  std::vector<Block> blocks;
  std::vector<Poly> secret_rows;
  std::vector<std::vector<std::size_t>> supports;
  SparseMatrix reconstruction;
};

HybridCrtPlan::HybridCrtPlan(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
HybridCrtPlan::~HybridCrtPlan() = default;
HybridCrtPlan::HybridCrtPlan(HybridCrtPlan&&) noexcept = default;
HybridCrtPlan& HybridCrtPlan::operator=(HybridCrtPlan&&) noexcept = default;

HybridCrtPlan HybridCrtPlan::create(const HybridCrtSpec& spec) {
  const auto n = spec.dimension;
  if (!n || n > 16384 || spec.zero_length > n || spec.infinity_length > n) {
    throw std::invalid_argument("invalid hybrid CRT dimensions");
  }
  auto out = std::make_unique<Impl>();
  out->spec = spec;
  std::map<std::size_t, Poly> phi_cache;
  const auto g7 = get_g7_factors(phi_cache);

  std::vector<Poly> finite_factors;
  finite_factors.reserve(spec.blocks.size() + 1);
  out->finite_poly = Poly{1};

  for (const auto& bspec : spec.blocks) {
    if (!bspec.r || !(bspec.r & 1) || !bspec.m_odd || !(bspec.m_odd & 1) ||
        bspec.s_pow2 > 20 || std::gcd(bspec.r, bspec.m_odd) != 1 ||
        bspec.shift >= bspec.r) {
      throw std::invalid_argument("invalid hybrid CRT block parameters");
    }
    const auto mult = std::size_t{1} << bspec.s_pow2;
    const auto m = mult * bspec.m_odd;
    if (m > 4 * n) {
      throw std::invalid_argument("hybrid CRT carrier period exceeds 4n");
    }

    Impl::Block block;
    block.spec = bspec;
    block.m = m;
    block.offset = out->width;

    if (bspec.kind == HybridBlockKind::Cyclic) {
      if (bspec.r != 1 || bspec.fac_idx != 0) {
        throw std::invalid_argument("invalid cyclic hybrid block");
      }
      block.g = Poly{0 - u64{1}, 1};
    } else if (bspec.kind == HybridBlockKind::ExactPm1 ||
               bspec.kind == HybridBlockKind::TensorPm1) {
      if (bspec.r < 3 || bspec.fac_idx != 0) {
        throw std::invalid_argument("invalid +-1 hybrid block");
      }
      block.g = cyclotomic_polynomial(bspec.r, phi_cache);
    } else {
      if (bspec.r != 7 || bspec.fac_idx > 1) {
        throw std::invalid_argument("invalid Hensel-7 hybrid block");
      }
      block.g = g7[bspec.fac_idx];
    }

    if (bspec.m_odd == 1) {
      block.fy.assign(mult + 1, 0);
      block.fy[0] = 0 - u64{1};
      block.fy.back() = 1;
    } else {
      block.fy =
          substitute_pow2(cyclotomic_polynomial(bspec.m_odd, phi_cache), mult);
    }

    block.e = block.g.size() - 1;
    block.f_y = block.fy.size() - 1;
    block.f = block.e * block.f_y;

    if (block.e == 1) {
      block.h = block.fy;
    } else if (bspec.kind == HybridBlockKind::ExactPm1 ||
               bspec.kind == HybridBlockKind::TensorPm1) {
      block.h = substitute_pow2(
          cyclotomic_polynomial(bspec.r * bspec.m_odd, phi_cache), mult);
    } else {
      const auto mod7 = m % 7;
      const auto eff_idx = (mod7 == 1 || mod7 == 2 || mod7 == 4)
                               ? bspec.fac_idx
                               : (1 - bspec.fac_idx);
      const auto& g_eff = g7[eff_idx];
      if (bspec.m_odd == 1) {
        block.h = substitute_pow2(g_eff, mult);
      } else {
        const auto& phi_7m =
            cyclotomic_polynomial(7 * bspec.m_odd, phi_cache);
        Poly g_xm(bspec.m_odd * 3 + 1, 0);
        for (std::size_t idx = 0; idx < g_eff.size(); ++idx) {
          g_xm[idx * bspec.m_odd] = g_eff[idx] & 1;
        }
        const auto phi_mod2 = trim_mod2(phi_7m);
        auto [f0_mod2, u_unused, v_unused] = poly_xgcd_gf2(phi_mod2, g_xm);
        (void)u_unused;
        (void)v_unused;
        auto [f1_mod2, rem2] = poly_divmod(phi_mod2, f0_mod2);
        if (!trim_mod2(rem2).empty()) {
          throw std::runtime_error("inexact mod-2 factor division in Hensel-7");
        }
        f1_mod2 = trim_mod2(std::move(f1_mod2));
        auto [h_base, unused] = hensel_lift_pair_64(phi_7m, f0_mod2, f1_mod2);
        (void)unused;
        block.h = substitute_pow2(h_base, mult);
      }
    }

    if (block.h.size() - 1 != block.f) {
      throw std::runtime_error("hybrid CRT factor degree mismatch");
    }

    block.z_to_ay.assign(block.f * block.f, 0);
    Poly pa{1}, py{1};
    for (std::size_t d = 0; d < block.f; ++d) {
      for (std::size_t a = 0; a < pa.size(); ++a) {
        if (!pa[a]) continue;
        for (std::size_t b = 0; b < py.size(); ++b) {
          if (py[b]) {
            block.z_to_ay[(b * block.e + a) * block.f + d] += pa[a] * py[b];
          }
        }
      }
      pa = multiply_by_z_mod(pa, block.g);
      py = multiply_by_z_mod(py, block.fy);
    }

    finite_factors.push_back(block.h);
    out->finite_poly = poly_mul(out->finite_poly, block.h);
    out->width += block.e * block.m;
    out->blocks.push_back(std::move(block));
  }

  out->zero_offset = out->width;
  if (spec.zero_length) {
    Poly zero_h(spec.zero_length + 1, 0);
    zero_h.back() = 1;
    finite_factors.push_back(zero_h);
    out->finite_poly = poly_mul(out->finite_poly, zero_h);
    out->width += spec.zero_length;
  }

  for (std::size_t i = 0; i < finite_factors.size(); ++i) {
    const auto hi = trim_mod2(finite_factors[i]);
    for (std::size_t j = i + 1; j < finite_factors.size(); ++j) {
      auto [g_cd, u_un, v_un] = poly_xgcd_gf2(hi, finite_factors[j]);
      (void)u_un;
      (void)v_un;
      if (g_cd.size() != 1 || g_cd[0] != 1) {
        throw std::invalid_argument(
            "hybrid CRT block factors are not pairwise coprime mod 2");
      }
    }
  }

  out->finite_degree = out->finite_poly.size() - 1;
  const auto total_degree = out->finite_degree + spec.infinity_length;
  if (total_degree < 2 * n - 1 || out->width > 16 * n) {
    throw std::invalid_argument("hybrid CRT degree coverage or width invalid");
  }
  out->infinity_shift = total_degree - (2 * n - 1);
  out->inf_offset = out->width;
  out->width += spec.infinity_length;

  out->secret_rows.assign(out->width, Poly(n, 0));
  out->supports.resize(out->width);
  out->reconstruction.resize(n);

  for (const auto& block : out->blocks) {
    const auto e = block.e, m = block.m, f_y = block.f_y, f = block.f;
    const auto off = block.offset;
    const auto r = block.spec.r;
    const auto shift = block.spec.shift;

    const auto ay_to_z = invert_matrix_mod64(block.z_to_ay, f);
    auto [cofactor, rem] = poly_divmod(out->finite_poly, block.h);
    if (!rem.empty()) throw std::runtime_error("inexact finite CRT division");
    const auto inverse = general_inverse(cofactor, block.h);
    Poly col_cur = poly_mul(cofactor, inverse);
    std::vector<Poly> columns;
    columns.reserve(f);
    for (std::size_t d = 0; d < f; ++d) {
      columns.push_back(folded(col_cur, n));
      col_cur = multiply_by_z_mod(col_cur, out->finite_poly);
    }

    std::vector<Poly> a_sh_polys;
    a_sh_polys.reserve(e);
    Poly cur_a{1};
    for (std::size_t k = 0; k < shift; ++k) {
      cur_a = multiply_by_z_mod(cur_a, block.g);
    }
    for (std::size_t u = 0; u < e; ++u) {
      a_sh_polys.push_back(cur_a);
      cur_a = multiply_by_z_mod(cur_a, block.g);
    }
    std::vector<Poly> y_polys;
    y_polys.reserve(m);
    Poly cur_y{1};
    for (std::size_t v = 0; v < m; ++v) {
      y_polys.push_back(cur_y);
      cur_y = multiply_by_z_mod(cur_y, block.fy);
    }

    std::vector<u64> vec(f), z_coeffs(f);
    for (std::size_t u = 0; u < e; ++u) {
      const auto& ap = a_sh_polys[u];
      for (std::size_t v = 0; v < m; ++v) {
        const auto& yp = y_polys[v];
        std::ranges::fill(vec, 0);
        for (std::size_t a = 0; a < ap.size(); ++a) {
          if (!ap[a]) continue;
          for (std::size_t b = 0; b < yp.size(); ++b) {
            if (yp[b]) vec[b * e + a] += ap[a] * yp[b];
          }
        }
        std::ranges::fill(z_coeffs, 0);
        for (std::size_t d = 0; d < f; ++d) {
          u64 acc = 0;
          const u64* row = &ay_to_z[d * f];
          for (std::size_t k = 0; k < f; ++k) acc += row[k] * vec[k];
          z_coeffs[d] = acc;
        }
        auto& r_row = out->secret_rows[off + u * m + v];
        for (std::size_t d = 0; d < f; ++d) {
          const u64 zc = z_coeffs[d];
          if (!zc) continue;
          const auto& col_d = columns[d];
          for (std::size_t j = 0; j < n; ++j) r_row[j] += zc * col_d[j];
        }
      }
    }

    for (std::size_t vp = 0; vp < m; ++vp) {
      std::vector<std::size_t> supp;
      supp.reserve(f);
      for (std::size_t b = 0; b < f_y; ++b) {
        const std::size_t col_v = (vp + b) % m;
        for (std::size_t u = 0; u < e; ++u) {
          supp.push_back(off + u * m + col_v);
        }
      }
      for (std::size_t up = 0; up < e; ++up) {
        out->supports[off + up * m + vp] = supp;
      }
    }

    std::vector<Poly> a_pows_r;
    a_pows_r.reserve(r);
    cur_a = Poly{1};
    for (std::size_t k = 0; k < r; ++k) {
      a_pows_r.push_back(cur_a);
      cur_a = multiply_by_z_mod(cur_a, block.g);
    }
    for (std::size_t j = 0; j < n; ++j) {
      const auto v = j % m;
      const auto idx_r = (j + r - (shift % r)) % r;
      const auto& ap = a_pows_r[idx_r];
      for (std::size_t u = 0; u < ap.size(); ++u) {
        if (ap[u]) out->reconstruction[j].push_back({off + u * m + v, ap[u]});
      }
    }
  }

  if (spec.zero_length) {
    Poly zero_h(spec.zero_length + 1, 0);
    zero_h.back() = 1;
    auto [cofactor, rem] = poly_divmod(out->finite_poly, zero_h);
    if (!rem.empty()) throw std::runtime_error("inexact zero CRT division");
    const auto inverse = general_inverse(cofactor, zero_h);
    Poly col = poly_mul(cofactor, inverse);
    const auto off = out->zero_offset;
    for (std::size_t u = 0; u < spec.zero_length; ++u) {
      out->secret_rows[off + u] = folded(col, n);
      col = multiply_by_z_mod(col, out->finite_poly);
      auto& supp = out->supports[off + u];
      for (std::size_t v = u; v < spec.zero_length; ++v) {
        supp.push_back(off + v);
      }
      out->reconstruction[u].push_back({off + u, 1});
    }
  }

  if (spec.infinity_length) {
    const auto m = spec.infinity_length;
    const auto off = out->inf_offset;
    Poly inv_rev(m, 0);
    inv_rev[0] = 1;
    for (std::size_t k = 1; k < m; ++k) {
      for (std::size_t j = 1; j <= k && j < out->finite_poly.size(); ++j) {
        inv_rev[k] -= out->finite_poly[out->finite_poly.size() - 1 - j] *
                      inv_rev[k - j];
      }
    }
    for (std::size_t j = 0; j < m; ++j) {
      Poly u_poly(m, 0);
      for (std::size_t k = j; k < m; ++k) u_poly[m - 1 - k] = inv_rev[k - j];
      out->secret_rows[off + j] =
          folded(poly_mul(out->finite_poly, u_poly), n);
      auto& supp = out->supports[off + j];
      for (std::size_t v = j + out->infinity_shift; v < m; ++v) {
        supp.push_back(off + v);
      }
      out->reconstruction[n - 1 - j].push_back({off + j, 1});
    }
  }

  return HybridCrtPlan(std::move(out));
}

std::size_t HybridCrtPlan::degree() const { return impl_->spec.dimension; }
std::size_t HybridCrtPlan::preprocessed_size() const { return impl_->width; }
std::size_t HybridCrtPlan::intermediate_size() const { return impl_->width; }
const HybridCrtSpec& HybridCrtPlan::specification() const { return impl_->spec; }
const std::vector<std::vector<std::size_t>>&
HybridCrtPlan::component_structural_supports() const {
  return impl_->supports;
}
const SparseMatrix& HybridCrtPlan::interpolation_map() const {
  return impl_->reconstruction;
}

std::vector<u64> HybridCrtPlan::preprocess_secret(
    std::span<const u64> secret) const {
  if (secret.size() != degree()) {
    throw std::invalid_argument("hybrid CRT secret shape mismatch");
  }
  Poly out(preprocessed_size(), 0);
  for (std::size_t i = 0; i < out.size(); ++i) {
    u64 acc = 0;
    const auto& row = impl_->secret_rows[i];
    for (std::size_t j = 0; j < secret.size(); ++j) acc += row[j] * secret[j];
    out[i] = acc;
  }
  return out;
}

SparseMatrix HybridCrtPlan::component_map(std::span<const u64> mask) const {
  if (mask.size() != degree()) {
    throw std::invalid_argument("hybrid CRT mask shape mismatch");
  }
  Poly a(degree());
  a[0] = mask[0];
  for (std::size_t j = 1; j < degree(); ++j) a[degree() - j] = 0 - mask[j];
  trim(a);

  SparseMatrix result(intermediate_size());
  for (const auto& block : impl_->blocks) {
    const auto e = block.e, m = block.m, f_y = block.f_y, f = block.f;
    const auto off = block.offset;
    auto a_mod_h = poly_mod(a, block.h);
    a_mod_h.resize(f, 0);

    std::vector<u64> c_ab(f, 0);
    for (std::size_t r = 0; r < f; ++r) {
      u64 acc = 0;
      const u64* row = &block.z_to_ay[r * f];
      for (std::size_t d = 0; d < f; ++d) acc += row[d] * a_mod_h[d];
      c_ab[r] = acc;
    }

    std::vector<std::vector<u64>> mb_all(f_y, std::vector<u64>(e * e, 0));
    for (std::size_t b = 0; b < f_y; ++b) {
      Poly cb(c_ab.begin() + static_cast<std::ptrdiff_t>(b * e),
              c_ab.begin() + static_cast<std::ptrdiff_t>((b + 1) * e));
      trim(cb);
      for (std::size_t up = 0; up < e; ++up) {
        for (std::size_t u = 0; u < cb.size() && u < e; ++u) {
          mb_all[b][up * e + u] = cb[u];
        }
        cb = multiply_by_z_mod(cb, block.g);
      }
    }

    for (std::size_t up = 0; up < e; ++up) {
      for (std::size_t vp = 0; vp < m; ++vp) {
        auto& out_row = result[off + up * m + vp];
        for (std::size_t b = 0; b < f_y; ++b) {
          const std::size_t col_v = (vp + b) % m;
          const u64* mb_row = &mb_all[b][up * e];
          for (std::size_t u = 0; u < e; ++u) {
            if (mb_row[u]) out_row.push_back({off + u * m + col_v, mb_row[u]});
          }
        }
      }
    }
  }

  if (impl_->spec.zero_length) {
    Poly zero_h(impl_->spec.zero_length + 1, 0);
    zero_h.back() = 1;
    auto c_z = poly_mod(a, zero_h);
    c_z.resize(impl_->spec.zero_length, 0);
    const auto off = impl_->zero_offset;
    for (std::size_t u = 0; u < impl_->spec.zero_length; ++u) {
      for (std::size_t v = u; v < impl_->spec.zero_length; ++v) {
        if (c_z[v - u]) result[off + u].push_back({off + v, c_z[v - u]});
      }
    }
  }

  if (impl_->spec.infinity_length) {
    const auto m = impl_->spec.infinity_length;
    const auto off = impl_->inf_offset;
    Poly c_inf(m, 0);
    auto a_full = a;
    a_full.resize(degree(), 0);
    for (std::size_t j = impl_->infinity_shift; j < m; ++j) {
      c_inf[j] = a_full[degree() - 1 - (j - impl_->infinity_shift)];
    }
    for (std::size_t u = 0; u < m; ++u) {
      for (std::size_t v = u + impl_->infinity_shift; v < m; ++v) {
        if (c_inf[v - u]) result[off + u].push_back({off + v, c_inf[v - u]});
      }
    }
  }

  return result;
}

HybridCrtSpec read_hybrid_crt_spec(std::istream& input) {
  HybridCrtSpec spec;
  std::string version;
  std::size_t count = 0;
  if (!(input >> version >> spec.dimension >> spec.zero_length >>
        spec.infinity_length >> count) ||
      version != "hybrid-crt-v1" || !spec.dimension || spec.dimension > 16384 ||
      count > 4 * spec.dimension) {
    throw std::invalid_argument("invalid hybrid CRT plan header");
  }
  spec.blocks.reserve(count);
  for (std::size_t i = 0; i < count; ++i) {
    std::string kind_str;
    HybridCrtBlockSpec block;
    if (!(input >> kind_str >> block.r >> block.m_odd >> block.s_pow2 >>
          block.fac_idx >> block.shift)) {
      throw std::invalid_argument("truncated hybrid CRT plan block");
    }
    block.kind = parse_block_kind(kind_str);
    spec.blocks.push_back(block);
  }
  std::string trailing;
  if (input >> trailing) {
    throw std::invalid_argument("trailing data in hybrid CRT plan");
  }
  return spec;
}

CrtStats compute_crt_stats(const MatrixDecomposition& plan) {
  CrtStats stats;
  stats.degree = plan.degree();
  stats.width = plan.intermediate_size();
  for (const auto& supp : plan.component_structural_supports()) {
    stats.stage0_max_fan_in = std::max(stats.stage0_max_fan_in, supp.size());
    stats.stage0_total_nnz += supp.size();
  }
  for (const auto& row : plan.interpolation_map()) {
    stats.stage1_max_fan_in = std::max(stats.stage1_max_fan_in, row.size());
    stats.stage1_total_nnz += row.size();
  }
  return stats;
}

std::unique_ptr<MatrixDecomposition> make_crt_plan(CrtCarrierKind kind,
                                                   std::size_t degree) {
  if (degree == 1024) {
    if (kind == CrtCarrierKind::Cyclic) {
      std::istringstream in{std::string(kCyclicN1024Spec)};
      return std::make_unique<CyclicCrtPlan>(
          CyclicCrtPlan::create(read_cyclic_crt_spec(in)));
    }
    if (kind == CrtCarrierKind::TensorPm1) {
      std::istringstream in{std::string(kPm1N1024Spec)};
      return std::make_unique<HybridCrtPlan>(
          HybridCrtPlan::create(read_hybrid_crt_spec(in)));
    }
    std::istringstream in{std::string(kTensorH7N1024Spec)};
    return std::make_unique<HybridCrtPlan>(
        HybridCrtPlan::create(read_hybrid_crt_spec(in)));
  }
  if (degree == 32) {
    if (kind == CrtCarrierKind::Cyclic) {
      return std::make_unique<CyclicCrtPlan>(CyclicCrtPlan::create(
          {32, {{32, {1, 2, 4, 8, 16, 32}}, {3, {3}}}, 15, 14}));
    }
    if (kind == CrtCarrierKind::TensorPm1) {
      return std::make_unique<HybridCrtPlan>(HybridCrtPlan::create({
          32,
          2,
          2,
          {
              {HybridBlockKind::Cyclic, 1, 1, 3, 0, 0},
              {HybridBlockKind::ExactPm1, 3, 1, 2, 0, 1},
              {HybridBlockKind::ExactPm1, 5, 1, 2, 0, 3},
              {HybridBlockKind::ExactPm1, 7, 1, 1, 0, 2},
              {HybridBlockKind::TensorPm1, 3, 5, 1, 0, 2},
          },
      }));
    }
    return std::make_unique<HybridCrtPlan>(HybridCrtPlan::create({
        32,
        3,
        2,
        {
            {HybridBlockKind::Cyclic, 1, 1, 3, 0, 0},
            {HybridBlockKind::Hensel7, 7, 3, 0, 0, 5},
            {HybridBlockKind::Hensel7, 7, 3, 0, 1, 1},
            {HybridBlockKind::Hensel7, 7, 5, 0, 0, 6},
            {HybridBlockKind::Hensel7, 7, 5, 0, 1, 3},
            {HybridBlockKind::TensorPm1, 5, 3, 1, 0, 4},
        },
    }));
  }
  throw std::invalid_argument(
      "no embedded CRT plan for degree " + std::to_string(degree));
}

std::unique_ptr<MatrixDecomposition> load_crt_plan_file(
    const std::string& path) {
  std::ifstream input(path);
  if (!input) {
    throw std::runtime_error("cannot open CRT plan file: " + path);
  }
  std::string version;
  if (!(input >> version)) {
    throw std::invalid_argument("empty CRT plan file: " + path);
  }
  input.clear();
  input.seekg(0);
  if (version == "carrier-crt-v1") {
    return std::make_unique<CyclicCrtPlan>(
        CyclicCrtPlan::create(read_cyclic_crt_spec(input)));
  }
  if (version == "hybrid-crt-v1") {
    return std::make_unique<HybridCrtPlan>(
        HybridCrtPlan::create(read_hybrid_crt_spec(input)));
  }
  throw std::invalid_argument("unsupported CRT plan version: " + version);
}

}  // namespace dyadoche::algebra
