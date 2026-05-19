#pragma once

#include <cstdint>
#include <fstream>
#include <mutex>
#include <string>

namespace hummingbird::runtime_scheduler {

// JSONL logger whose schema is consumed by scripts/evaluate_logs.py.
class RuntimeEventLogger {
 public:
  explicit RuntimeEventLogger(const std::string& path) : out_(path, std::ios::app) {}

  bool ok() const { return static_cast<bool>(out_); }

  void log_hp_request(double latency_us, double slo_us) {
    write("{\"event\":\"hp_request\",\"latency_us\":" + std::to_string(latency_us) +
          ",\"slo_us\":" + std::to_string(slo_us) + "}");
  }

  void log_lp_progress(double items, double duration_us) {
    write("{\"event\":\"lp_progress\",\"items\":" + std::to_string(items) +
          ",\"duration_us\":" + std::to_string(duration_us) + "}");
  }

  void log_preemption(double delay_us) {
    write("{\"event\":\"preemption\",\"delay_us\":" + std::to_string(delay_us) + "}");
  }

  void log_bubble(const std::string& kind, double duration_us, double harvested_us) {
    write("{\"event\":\"bubble\",\"kind\":\"" + kind + "\",\"duration_us\":" + std::to_string(duration_us) +
          ",\"harvested_us\":" + std::to_string(harvested_us) + "}");
  }

 private:
  void write(const std::string& line) {
    std::lock_guard<std::mutex> lk(mu_);
    // Data flow: scheduler/evaluation event -> one JSONL line parsed by evaluator.
    out_ << line << '\n';
    out_.flush();
  }

  std::mutex mu_{};
  std::ofstream out_{};
};

}  // namespace hummingbird::runtime_scheduler
