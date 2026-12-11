#pragma once

#include <cstddef>
#include <cstdint>
#include <istream>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace dyadoche::algebra {

struct SparseEntry {
  std::size_t column = 0;
  std::uint64_t coefficient = 0;
};
using SparseRow = std::vector<SparseEntry>;
using SparseMatrix = std::vector<SparseRow>;

enum class CrtCarrierKind {
  Cyclic,
  TensorPm1,
  TensorH7,
};

[[nodiscard]] std::string_view carrier_name(CrtCarrierKind kind);
[[nodiscard]] CrtCarrierKind parse_carrier_kind(std::string_view name);

// Immutable two-stage decomposition A_a = P * A'_a * R mod 2^64.
class MatrixDecomposition {
 public:
  MatrixDecomposition() = default;
  virtual ~MatrixDecomposition() = default;
  MatrixDecomposition(MatrixDecomposition&&) noexcept = default;
  MatrixDecomposition& operator=(MatrixDecomposition&&) noexcept = default;
  MatrixDecomposition(const MatrixDecomposition&) = delete;
  MatrixDecomposition& operator=(const MatrixDecomposition&) = delete;

  [[nodiscard]] virtual std::size_t degree() const = 0;
  [[nodiscard]] virtual std::size_t preprocessed_size() const = 0;
  [[nodiscard]] virtual std::size_t intermediate_size() const = 0;
  [[nodiscard]] virtual std::string_view family() const = 0;
  [[nodiscard]] virtual bool uses_few_weight_stage1() const = 0;

  [[nodiscard]] virtual std::vector<std::uint64_t> preprocess_secret(
      std::span<const std::uint64_t> secret) const = 0;
  [[nodiscard]] virtual SparseMatrix component_map(
      std::span<const std::uint64_t> mask) const = 0;
  [[nodiscard]] virtual const std::vector<std::vector<std::size_t>>&
  component_structural_supports() const = 0;
  [[nodiscard]] virtual const SparseMatrix& interpolation_map() const = 0;

  [[nodiscard]] const std::shared_ptr<const void>& identity() const {
    return identity_;
  }
  [[nodiscard]] std::vector<std::uint64_t> apply(
      const SparseMatrix& matrix, std::span<const std::uint64_t> input) const;
  [[nodiscard]] std::vector<std::uint64_t> multiply(
      std::span<const std::uint64_t> mask,
      std::span<const std::uint64_t> secret) const;

 private:
  std::shared_ptr<const void> identity_ = std::make_shared<const int>(0);
};

// ---------------------------------------------------------------------------
// Cyclic CRT Plan (automophism-free P in {0,1}^{n x n'})
// ---------------------------------------------------------------------------
struct CyclicCarrierSpec {
  std::size_t period = 0;
  std::vector<std::size_t> factor_orders;
};

struct CyclicCrtSpec {
  std::size_t dimension = 0;
  std::vector<CyclicCarrierSpec> cyclic;
  std::size_t zero_length = 0;
  std::size_t infinity_length = 0;
};

[[nodiscard]] CyclicCrtSpec read_cyclic_crt_spec(std::istream& input);

class CyclicCrtPlan final : public MatrixDecomposition {
 public:
  [[nodiscard]] static CyclicCrtPlan create(const CyclicCrtSpec& spec);
  ~CyclicCrtPlan() override;
  CyclicCrtPlan(CyclicCrtPlan&&) noexcept;
  CyclicCrtPlan& operator=(CyclicCrtPlan&&) noexcept;

  std::size_t degree() const override;
  std::size_t preprocessed_size() const override;
  std::size_t intermediate_size() const override;
  std::string_view family() const override { return "cyclic-crt"; }
  bool uses_few_weight_stage1() const override { return false; }

  std::vector<std::uint64_t> preprocess_secret(
      std::span<const std::uint64_t> secret) const override;
  SparseMatrix component_map(
      std::span<const std::uint64_t> mask) const override;
  const std::vector<std::vector<std::size_t>>& component_structural_supports()
      const override;
  const SparseMatrix& interpolation_map() const override;
  [[nodiscard]] const CyclicCrtSpec& specification() const;

 private:
  struct Impl;
  explicit CyclicCrtPlan(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

// ---------------------------------------------------------------------------
// Hybrid / Tensor CRT Plan (Cyclic + ExactPm1 + TensorPm1 + Hensel7)
// ---------------------------------------------------------------------------
enum class HybridBlockKind { Cyclic, ExactPm1, TensorPm1, Hensel7 };

struct HybridCrtBlockSpec {
  HybridBlockKind kind = HybridBlockKind::Cyclic;
  std::size_t r = 1;
  std::size_t m_odd = 1;
  std::size_t s_pow2 = 0;
  std::size_t fac_idx = 0;
  std::size_t shift = 0;
};

struct HybridCrtSpec {
  std::size_t dimension = 0;
  std::size_t zero_length = 0;
  std::size_t infinity_length = 0;
  std::vector<HybridCrtBlockSpec> blocks;
};

[[nodiscard]] HybridCrtSpec read_hybrid_crt_spec(std::istream& input);

class HybridCrtPlan final : public MatrixDecomposition {
 public:
  [[nodiscard]] static HybridCrtPlan create(const HybridCrtSpec& spec);
  ~HybridCrtPlan() override;
  HybridCrtPlan(HybridCrtPlan&&) noexcept;
  HybridCrtPlan& operator=(HybridCrtPlan&&) noexcept;

  std::size_t degree() const override;
  std::size_t preprocessed_size() const override;
  std::size_t intermediate_size() const override;
  std::string_view family() const override { return "tensor-crt"; }
  bool uses_few_weight_stage1() const override { return true; }

  std::vector<std::uint64_t> preprocess_secret(
      std::span<const std::uint64_t> secret) const override;
  SparseMatrix component_map(
      std::span<const std::uint64_t> mask) const override;
  const std::vector<std::vector<std::size_t>>& component_structural_supports()
      const override;
  const SparseMatrix& interpolation_map() const override;
  [[nodiscard]] const HybridCrtSpec& specification() const;

 private:
  struct Impl;
  explicit HybridCrtPlan(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

// ---------------------------------------------------------------------------
// Embedded canonical plans & factory
// ---------------------------------------------------------------------------
struct CrtStats {
  std::size_t degree = 0;
  std::size_t width = 0;
  std::size_t stage0_max_fan_in = 0;
  std::size_t stage0_total_nnz = 0;
  std::size_t stage1_max_fan_in = 0;
  std::size_t stage1_total_nnz = 0;
};

[[nodiscard]] CrtStats compute_crt_stats(const MatrixDecomposition& plan);

// Builds the embedded canonical plan for n = 1024 (production) or n = 32 (smoke).
[[nodiscard]] std::unique_ptr<MatrixDecomposition> make_crt_plan(
    CrtCarrierKind kind, std::size_t degree = 1024);

// Loads either carrier-crt-v1 or hybrid-crt-v1 from a plan file path.
[[nodiscard]] std::unique_ptr<MatrixDecomposition> load_crt_plan_file(
    const std::string& path);

}  // namespace dyadoche::algebra
