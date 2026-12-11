#include "bootstrap/stage_plans.hpp"

#include <algorithm>
#include <bit>
#include <map>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace dyadoche::bootstrap {
namespace {

using WeightGroups = std::map<std::uint64_t, std::vector<std::size_t>>;

std::uint64_t inverse_odd(std::uint64_t value, std::uint64_t mask) {
  std::uint64_t inverse = value;
  for (int i = 0; i < 6; ++i) inverse *= 2 - value * inverse;
  return inverse & mask;
}

WeightGroups take_weight_groups(crypto::BlindRotationPlan plan) {
  WeightGroups weights;
  for (auto& group : plan.groups) {
    weights.emplace(group.odd_weight, std::move(group.control_indices));
  }
  return weights;
}

WeightGroups lmk_weights(std::span<const std::uint64_t> weights,
                         const LmkStage0Row& row, std::uint64_t mask) {
  if (row.columns.empty()) return {};
  WeightGroups groups;
  const auto first_weight = weights[row.columns.front()];
  const std::uint64_t offset = (first_weight & 1) == 0;
  if (offset != 0) groups[1].push_back(row.sum_control);
  std::uint64_t current = (first_weight + offset) & mask;
  for (std::size_t i = 0; i + 1 < row.columns.size(); ++i) {
    const auto next = (weights[row.columns[i + 1]] + offset) & mask;
    if (next & 1) {
      groups[current].push_back(row.columns[i]);
      current = next;
    } else {
      groups[current].push_back(row.adjacent_controls[i]);
      current = (next - current) & mask;
    }
  }
  groups[current].push_back(row.columns.back());
  return groups;
}

crypto::BlindRotationPlan make_generator_plan(WeightGroups weights_by_group,
                                              const GeneratorTable& gen,
                                              std::uint32_t maximum_step) {
  crypto::BlindRotationPlan result;
  result.exponent_modulus = 2 * gen.degree;
  if (weights_by_group.empty()) return result;
  const auto mask = result.exponent_modulus - 1;
  const auto order = gen.powers.size();
  const auto step_limit = maximum_step == 0
                              ? order - 1
                              : std::min<std::size_t>(maximum_step, order - 1);
  struct Node {
    bool negative;
    std::size_t log;
    std::uint64_t weight;
    std::vector<std::size_t> controls;
  };
  std::vector<Node> nodes;
  nodes.reserve(weights_by_group.size() + 5);
  const auto append = [&](bool negative, std::size_t log,
                          std::vector<std::size_t> controls = {}) {
    const auto power = gen.powers[log];
    nodes.push_back({negative, log, negative ? (0 - power) & mask : power,
                     std::move(controls)});
  };
  for (auto& [weight, indices] : weights_by_group) {
    const bool negative = (weight & 3) == 3;
    append(negative, gen.logs[weight], std::move(indices));
  }
  const auto anchor = [&](bool negative, std::size_t log,
                          std::uint64_t weight) {
    if (!weights_by_group.contains(weight)) append(negative, log);
  };
  anchor(false, 0, 1);
  anchor(true, order - 1, (0 - gen.powers.back()) & mask);
  anchor(true, 0, mask);
  anchor(false, order - 1, gen.powers.back());
  const auto position = [order](const Node& node) {
    if (!node.negative && node.log == 0) return std::size_t{0};
    return node.negative ? order - node.log : 2 * order - node.log;
  };
  std::ranges::sort(nodes, {}, position);
  append(false, 0);
  for (std::size_t i = 0; i + 1 < nodes.size(); ++i) {
    auto& node = nodes[i];
    const auto& next = nodes[i + 1];
    crypto::BlindRotationGroup group{node.weight, std::move(node.controls), 1};
    if (node.negative != next.negative) {
      group.automorphism = (0 - std::uint64_t{5}) & mask;
      result.groups.push_back(std::move(group));
      continue;
    }
    for (std::size_t gap = node.log - next.log; gap != 0;) {
      const auto step = std::min(gap, step_limit);
      group.automorphism = gen.powers[step];
      result.groups.push_back(std::move(group));
      group = {1, {}, 1};
      gap -= step;
    }
  }
  return result;
}

crypto::BlindRotationPlan make_fixed_stage1_plan(
    std::span<const std::uint64_t> weights, const GeneratorTable& gen,
    bool direct_few_weight,
    const std::unordered_set<std::uint64_t>& global_odd_weights) {
  const auto mask = 2 * gen.degree - 1;
  WeightGroups groups;
  for (std::size_t i = 0; i < weights.size(); ++i) {
    const std::uint64_t w = weights[i] & mask;
    if (w == 0) continue;
    if (w & 1) {
      groups[w].push_back(i);
    } else if (direct_few_weight) {
      const std::uint64_t wm1 = (w - 1) & mask;
      const std::uint64_t wp1 = (w + 1) & mask;
      if (global_odd_weights.contains(wm1)) {
        groups[1].push_back(i);
        groups[wm1].push_back(i);
      } else if (global_odd_weights.contains(wp1)) {
        groups[mask].push_back(i);
        groups[wp1].push_back(i);
      } else {
        groups[1].push_back(i);
        groups[wm1].push_back(i);
      }
    } else {
      groups[1].push_back(i);
      groups[(w - 1) & mask].push_back(i);
    }
  }
  if (groups.empty()) {
    crypto::BlindRotationPlan empty;
    empty.exponent_modulus = 2 * gen.degree;
    return empty;
  }
  if (groups.size() == 1 && groups.contains(1)) {
    crypto::BlindRotationPlan single;
    single.exponent_modulus = 2 * gen.degree;
    single.initial_automorphism = 1;
    single.groups.push_back({1, std::move(groups.at(1)), 1});
    return single;
  }
  if (direct_few_weight && groups.size() <= 8) {
    std::vector<std::uint64_t> ordered;
    ordered.reserve(groups.size());
    for (const auto& [weight, indices] : groups) {
      if (weight != 1 && weight != mask) ordered.push_back(weight);
    }
    if (groups.contains(mask)) ordered.push_back(mask);
    if (groups.contains(1)) ordered.push_back(1);
    crypto::BlindRotationPlan result;
    result.exponent_modulus = 2 * gen.degree;
    result.initial_automorphism = inverse_odd(ordered.front(), mask);
    result.groups.reserve(ordered.size());
    for (std::size_t i = 0; i < ordered.size(); ++i) {
      const auto next =
          i + 1 < ordered.size() ? ordered[i + 1] : std::uint64_t{1};
      const auto automorphism =
          (ordered[i] * inverse_odd(next, mask)) & mask;
      result.groups.push_back(
          {ordered[i], std::move(groups.at(ordered[i])), automorphism});
    }
    return result;
  }
  return make_generator_plan(std::move(groups), gen, 0);
}

}  // namespace

GeneratorTable GeneratorTable::create(std::size_t degree) {
  if (degree < 4 || !std::has_single_bit(degree)) {
    throw std::invalid_argument(
        "generator table requires power-of-two degree >= 4");
  }
  GeneratorTable table;
  table.degree = degree;
  const auto mask = 2 * degree - 1;
  const std::size_t order = degree / 2;
  table.powers.resize(order);
  table.logs.resize(2 * degree);
  for (std::uint64_t power = 1, i = 0; i < order; ++i) {
    table.powers[i] = power;
    table.logs[power] = i;
    table.logs[(0 - power) & mask] = i;
    power = (power * 5) & mask;
  }
  return table;
}

std::vector<std::uint64_t> dense_row_weights(const algebra::SparseRow& row,
                                             std::size_t columns,
                                             std::uint64_t mask, bool negate) {
  std::vector<std::uint64_t> weights(columns, 0);
  for (const auto& entry : row) {
    auto& weight = weights.at(entry.column);
    weight =
        (weight + (negate ? 0 - entry.coefficient : entry.coefficient)) & mask;
  }
  return weights;
}

crypto::BlindRotationPlan make_stage0_plan(
    std::span<const std::uint64_t> weights, std::size_t row,
    std::span<const LmkStage0Row> lmk_rows, const GeneratorTable& gen,
    std::uint32_t automorphism_window, bool lmk_stage0,
    bool require_unit_product) {
  const auto degree = gen.degree;
  const auto mask = 2 * degree - 1;
  if (std::ranges::all_of(weights, [](auto v) { return v == 0; })) {
    crypto::BlindRotationPlan empty;
    empty.exponent_modulus = 2 * degree;
    return empty;
  }
  const auto ensure_unit = [&](crypto::BlindRotationPlan plan) {
    if (require_unit_product && !plan.groups.empty() &&
        plan.groups.front().odd_weight != 1) {
      const auto first_w = plan.groups.front().odd_weight;
      plan.groups.insert(plan.groups.begin(),
                         crypto::BlindRotationGroup{
                             1, {}, inverse_odd(first_w, mask)});
      plan.initial_automorphism = 1;
    }
    return plan;
  };
  if (!lmk_stage0 && automorphism_window == 0) {
    return ensure_unit(crypto::make_blind_rotation_plan(weights, degree));
  }
  auto groups =
      lmk_stage0
          ? lmk_weights(weights, lmk_rows[row], mask)
          : take_weight_groups(crypto::make_blind_rotation_plan(weights, degree));
  if (automorphism_window != 0) {
    // Generator walk always starts and ends at weight 1 (total product == 1).
    return make_generator_plan(std::move(groups), gen, automorphism_window);
  }
  crypto::BlindRotationPlan result;
  result.exponent_modulus = 2 * degree;
  for (auto& [weight, indices] : groups) {
    result.groups.push_back({weight, std::move(indices), 1});
  }
  for (std::size_t i = 0; i < result.groups.size(); ++i) {
    const auto next =
        i + 1 < result.groups.size() ? result.groups[i + 1].odd_weight : 1;
    result.groups[i].automorphism =
        (result.groups[i].odd_weight * inverse_odd(next, mask)) & mask;
  }
  return ensure_unit(std::move(result));
}

Stage1Schedule build_stage1_schedule(const algebra::MatrixDecomposition& crt,
                                     const GeneratorTable& gen) {
  Stage1Schedule schedule;
  const auto mask = 2 * gen.degree - 1;
  const bool direct_few_weight = crt.uses_few_weight_stage1();
  std::unordered_set<std::uint64_t> global_odd_weights;
  if (direct_few_weight) {
    for (const auto& row : crt.interpolation_map()) {
      for (const auto& entry : row) {
        const auto w = entry.coefficient & mask;
        if (w & 1) global_odd_weights.insert(w);
      }
    }
  }
  schedule.plans.reserve(crt.interpolation_map().size());
  for (const auto& row : crt.interpolation_map()) {
    const auto weights =
        dense_row_weights(row, crt.intermediate_size(), mask, false);
    schedule.plans.push_back(make_fixed_stage1_plan(
        weights, gen, direct_few_weight, global_odd_weights));
  }

  const auto can_invert = [](const crypto::BlindRotationPlan& plan) {
    if (plan.initial_automorphism != 1 || plan.groups.size() > 1) return false;
    if (plan.groups.empty()) return true;
    const auto& group = plan.groups.front();
    return group.automorphism == 1 &&
           std::ranges::is_sorted(group.control_indices);
  };

  if (schedule.plans.size() == crt.degree() &&
      std::ranges::all_of(schedule.plans, can_invert)) {
    schedule.control_rows.resize(crt.intermediate_size());
    for (std::size_t row = 0; row < schedule.plans.size(); ++row) {
      const auto& groups = schedule.plans[row].groups;
      if (groups.empty()) continue;
      for (const auto index : groups.front().control_indices) {
        schedule.control_rows[index].push_back(row);
      }
    }
  } else if (direct_few_weight && schedule.plans.size() == crt.degree()) {
    std::vector<std::uint64_t> ordered_weights;
    bool has_neg_one = false;
    bool has_one = false;
    bool sorted_ok = true;
    for (const auto& plan : schedule.plans) {
      for (const auto& group : plan.groups) {
        if (!std::ranges::is_sorted(group.control_indices)) {
          sorted_ok = false;
          break;
        }
        if (group.odd_weight == 1) {
          has_one = true;
        } else if (group.odd_weight == mask) {
          has_neg_one = true;
        } else {
          ordered_weights.push_back(group.odd_weight);
        }
      }
      if (!sorted_ok) break;
    }
    std::ranges::sort(ordered_weights);
    ordered_weights.erase(std::ranges::unique(ordered_weights).begin(),
                          ordered_weights.end());
    if (has_neg_one) ordered_weights.push_back(mask);
    if (has_one) ordered_weights.push_back(1);
    if (sorted_ok && !ordered_weights.empty() && ordered_weights.size() <= 16) {
      std::unordered_map<std::uint64_t, std::size_t> weight_to_pass;
      for (std::size_t p = 0; p < ordered_weights.size(); ++p) {
        weight_to_pass.emplace(ordered_weights[p], p);
      }
      schedule.weight_passes.resize(ordered_weights.size());
      for (auto& pass : schedule.weight_passes) {
        pass.control_rows.resize(crt.intermediate_size());
      }
      for (std::size_t row = 0; row < schedule.plans.size(); ++row) {
        for (const auto& group : schedule.plans[row].groups) {
          auto& pass =
              schedule.weight_passes[weight_to_pass.at(group.odd_weight)];
          for (const auto index : group.control_indices) {
            pass.control_rows[index].push_back(row);
          }
          if (group.automorphism != 1) {
            pass.automorphisms.emplace_back(row, group.automorphism);
          }
        }
      }
    }
  }

  for (const auto& plan : schedule.plans) {
    for (const auto& group : plan.groups) {
      if (group.automorphism != 1) {
        schedule.required_automorphisms.push_back(group.automorphism);
      }
    }
  }
  std::ranges::sort(schedule.required_automorphisms);
  schedule.required_automorphisms.erase(
      std::ranges::unique(schedule.required_automorphisms).begin(),
      schedule.required_automorphisms.end());
  return schedule;
}

std::vector<std::uint64_t> stage0_required_automorphisms(
    const GeneratorTable& gen, std::uint32_t automorphism_window) {
  const auto mask = 2 * gen.degree - 1;
  std::vector<std::uint64_t> exponents;
  if (automorphism_window != 0) {
    const auto window =
        std::min<std::size_t>(automorphism_window, gen.powers.size() - 1);
    exponents.reserve(window + 1);
    for (std::size_t step = 1; step <= window; ++step) {
      exponents.push_back(gen.powers[step]);
    }
    exponents.push_back((0 - std::uint64_t{5}) & mask);
  } else {
    exponents.reserve(gen.degree - 1);
    for (std::uint64_t exponent = 3; exponent <= mask; exponent += 2) {
      exponents.push_back(exponent);
    }
  }
  return exponents;
}

void accumulate_plan_counts(const crypto::BlindRotationPlan& plan,
                            std::uint64_t& total_ep, std::uint64_t& total_at,
                            std::uint64_t& max_ep, std::uint64_t& max_at) {
  std::uint64_t ep = 0;
  std::uint64_t at = 0;
  for (const auto& group : plan.groups) {
    ep += group.control_indices.size();
    at += group.automorphism != 1;
  }
  total_ep += ep;
  total_at += at;
  max_ep = std::max(max_ep, ep);
  max_at = std::max(max_at, at);
}

}  // namespace dyadoche::bootstrap
