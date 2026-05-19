#include "hummingbird/kernel_splitter/optimal_split.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace hummingbird::kernel_splitter {

int volume_blocks(unsigned gx, unsigned gy, unsigned gz) noexcept {
  return static_cast<int>(static_cast<unsigned long long>(gx) * gy * gz);
}

OptimalSplitDecision hardware_only_guess(const HardwareCaps& hw, const OccupancyEstimate& occ, unsigned gx,
                                         unsigned gy, unsigned gz) {
  OptimalSplitDecision d{};
  d.total_thread_blocks = volume_blocks(gx, gy, gz);
  const int wave = saturated_wave_block_count(hw, occ);
  d.first_guess_blocks_per_split = std::max(1, std::min(d.total_thread_blocks, wave));
  d.refined_blocks_per_split = d.first_guess_blocks_per_split;
  d.plateau_time_us = 0.0;
  d.appears_memory_bound = false;
  return d;
}

int refine_blocks_per_split_from_samples(const std::vector<std::pair<int, double>>& samples, int first_guess,
                                         int max_blocks, double rel_tol) {
  if (max_blocks < 1) {
    return 1;
  }
  std::vector<std::pair<int, double>> cleaned;
  cleaned.reserve(samples.size());
  for (const auto& pr : samples) {
    if (pr.first > 0 && pr.first <= max_blocks && std::isfinite(pr.second) && pr.second > 0.0) {
      cleaned.push_back(pr);
    }
  }
  if (cleaned.empty()) {
    return std::max(1, std::min(first_guess, max_blocks));
  }

  double min_t = std::numeric_limits<double>::infinity();
  for (const auto& pr : cleaned) {
    min_t = std::min(min_t, pr.second);
  }
  if (!std::isfinite(min_t) || min_t <= 0.0) {
    return std::max(1, std::min(first_guess, max_blocks));
  }

  const double threshold = min_t * (1.0 + rel_tol);
  int best_n = 1;
  for (const auto& pr : cleaned) {
    if (pr.second <= threshold) {
      best_n = std::max(best_n, pr.first);
    }
  }
  best_n = std::max(1, std::min(best_n, max_blocks));
  return best_n;
}

OptimalSplitDecision finalize_decision(unsigned gx, unsigned gy, unsigned gz, const HardwareCaps& hw,
                                       const OccupancyEstimate& occ,
                                       const std::vector<std::pair<int, double>>& samples, double rel_tol) {
  OptimalSplitDecision base = hardware_only_guess(hw, occ, gx, gy, gz);
  base.refined_blocks_per_split =
      refine_blocks_per_split_from_samples(samples, base.first_guess_blocks_per_split, base.total_thread_blocks, rel_tol);

  // Memory-bound heuristic: if noticeably faster at strictly fewer blocks than the first guess.
  base.appears_memory_bound = false;
  double t_guess = 0.0;
  bool have_guess = false;
  double t_min = std::numeric_limits<double>::infinity();
  int n_at_min = base.refined_blocks_per_split;
  for (const auto& pr : samples) {
    if (pr.first <= 0 || pr.first > base.total_thread_blocks || !std::isfinite(pr.second)) {
      continue;
    }
    if (pr.first == base.first_guess_blocks_per_split) {
      t_guess = pr.second;
      have_guess = true;
    }
    if (pr.second < t_min) {
      t_min = pr.second;
      n_at_min = pr.first;
    }
  }
  if (have_guess && std::isfinite(t_min) && n_at_min < base.first_guess_blocks_per_split && t_min < 0.97 * t_guess) {
    base.appears_memory_bound = true;
  }

  // Representative time: pick sample for refined n if present, else closest.
  base.plateau_time_us = 0.0;
  for (const auto& pr : samples) {
    if (pr.first == base.refined_blocks_per_split) {
      base.plateau_time_us = pr.second;  // samples are microseconds (cudaEventElapsedTime * 1000)
      break;
    }
  }
  return base;
}

}  // namespace hummingbird::kernel_splitter
