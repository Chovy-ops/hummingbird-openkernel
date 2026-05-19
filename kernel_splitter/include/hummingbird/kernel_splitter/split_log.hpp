#pragma once

#include <fstream>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "fingerprint.hpp"
#include "optimal_split.hpp"

namespace hummingbird::kernel_splitter {

// JSON-lines splitting log consumed by the runtime scheduler (paper §4.2).
class SplitLogWriter {
 public:
  explicit SplitLogWriter(std::string path);
  ~SplitLogWriter();

  void append(const KernelFingerprint& fp, const HardwareCaps& hw, const OptimalSplitDecision& d,
              const std::string& note = {});

 private:
  std::mutex mu_;
  std::ofstream out_;
};

struct SplitLogRecord {
  std::uint64_t fp_hash{};
  std::string fingerprint_text{};
  std::string device_name{};
  int n_sm{};
  OptimalSplitDecision decision{};
  std::string note{};
};

// JSON-lines splitting log reader consumed by the runtime scheduler.
// Data flow: log file path -> vector<SplitLogRecord>; lookup returns the latest matching hash.
class SplitLogReader {
 public:
  explicit SplitLogReader(std::string path);

  std::vector<SplitLogRecord> load_all() const;
  std::optional<SplitLogRecord> lookup_by_hash(std::uint64_t fp_hash) const;

 private:
  std::string path_;
};

}  // namespace hummingbird::kernel_splitter
