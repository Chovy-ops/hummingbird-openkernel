#include "hummingbird/kernel_splitter/split_log.hpp"

#include <iomanip>
#include <fstream>
#include <optional>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace hummingbird::kernel_splitter {

namespace {

std::string json_escape(const std::string& s) {
  std::string o;
  o.reserve(s.size() + 8);
  for (const char c : s) {
    if (c == '\\' || c == '"') {
      o.push_back('\\');
    }
    o.push_back(c);
  }
  return o;
}

std::optional<std::string> extract_json_string(const std::string& line, const char* key) {
  const std::regex rx(std::string("\"") + key + "\"\\s*:\\s*\"((?:\\\\.|[^\"\\\\])*)\"");
  std::smatch m;
  if (!std::regex_search(line, m, rx)) {
    return std::nullopt;
  }
  std::string out;
  out.reserve(m[1].str().size());
  bool escape = false;
  for (const char c : m[1].str()) {
    if (escape) {
      out.push_back(c);
      escape = false;
    } else if (c == '\\') {
      escape = true;
    } else {
      out.push_back(c);
    }
  }
  return out;
}

template <typename T>
std::optional<T> extract_json_number(const std::string& line, const char* key) {
  const std::regex rx(std::string("\"") + key + "\"\\s*:\\s*(-?[0-9]+(?:\\.[0-9]+)?)");
  std::smatch m;
  if (!std::regex_search(line, m, rx)) {
    return std::nullopt;
  }
  std::istringstream in(m[1].str());
  T value{};
  in >> value;
  if (!in) {
    return std::nullopt;
  }
  return value;
}

std::optional<bool> extract_json_bool(const std::string& line, const char* key) {
  const std::regex rx(std::string("\"") + key + "\"\\s*:\\s*(true|false)");
  std::smatch m;
  if (!std::regex_search(line, m, rx)) {
    return std::nullopt;
  }
  return m[1].str() == "true";
}

std::optional<SplitLogRecord> parse_split_log_line(const std::string& line) {
  SplitLogRecord r{};
  const auto hash = extract_json_number<std::uint64_t>(line, "fp_hash");
  const auto fp = extract_json_string(line, "fp");
  const auto device = extract_json_string(line, "device");
  const auto n_sm = extract_json_number<int>(line, "n_sm");
  const auto total = extract_json_number<int>(line, "total_blocks");
  const auto first = extract_json_number<int>(line, "first_guess_blocks");
  const auto refined = extract_json_number<int>(line, "refined_blocks");
  const auto memory_bound = extract_json_bool(line, "memory_bound");
  const auto plateau = extract_json_number<double>(line, "plateau_time_us");
  if (!hash || !fp || !device || !n_sm || !total || !first || !refined || !memory_bound || !plateau) {
    return std::nullopt;
  }

  // Data flow: one JSON line -> SplitLogRecord with the scheduler-facing split decision.
  r.fp_hash = *hash;
  r.fingerprint_text = *fp;
  r.device_name = *device;
  r.n_sm = *n_sm;
  r.decision.total_thread_blocks = *total;
  r.decision.first_guess_blocks_per_split = *first;
  r.decision.refined_blocks_per_split = *refined;
  r.decision.appears_memory_bound = *memory_bound;
  r.decision.plateau_time_us = *plateau;
  if (const auto note = extract_json_string(line, "note")) {
    r.note = *note;
  }
  return r;
}

}  // namespace

SplitLogWriter::SplitLogWriter(std::string path) : out_(path, std::ios::app) {
  if (!out_) {
    throw std::runtime_error("SplitLogWriter: failed to open log path");
  }
}

SplitLogWriter::~SplitLogWriter() = default;

void SplitLogWriter::append(const KernelFingerprint& fp, const HardwareCaps& hw, const OptimalSplitDecision& d,
                            const std::string& note) {
  std::ostringstream line;
  line << '{'
       << "\"fp_hash\":" << fp.hash64() << ','
       << "\"fp\":\"" << json_escape(fp.to_string()) << "\","
       << "\"device\":\"" << json_escape(hw.device_name) << "\","
       << "\"n_sm\":" << hw.multi_processor_count << ','
       << "\"total_blocks\":" << d.total_thread_blocks << ','
       << "\"first_guess_blocks\":" << d.first_guess_blocks_per_split << ','
       << "\"refined_blocks\":" << d.refined_blocks_per_split << ','
       << "\"memory_bound\":" << (d.appears_memory_bound ? "true" : "false") << ','
       << "\"plateau_time_us\":" << std::fixed << std::setprecision(3) << d.plateau_time_us << ','
       << "\"note\":\"" << json_escape(note) << "\""
       << "}\n";

  std::lock_guard<std::mutex> lk(mu_);
  out_ << line.str();
  out_.flush();
}

SplitLogReader::SplitLogReader(std::string path) : path_(std::move(path)) {}

std::vector<SplitLogRecord> SplitLogReader::load_all() const {
  std::ifstream in(path_);
  if (!in) {
    throw std::runtime_error("SplitLogReader: failed to open log path");
  }
  std::vector<SplitLogRecord> records;
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty()) {
      continue;
    }
    if (auto rec = parse_split_log_line(line)) {
      records.push_back(std::move(*rec));
    }
  }
  return records;
}

std::optional<SplitLogRecord> SplitLogReader::lookup_by_hash(std::uint64_t fp_hash) const {
  const auto records = load_all();
  for (auto it = records.rbegin(); it != records.rend(); ++it) {
    if (it->fp_hash == fp_hash) {
      return *it;
    }
  }
  return std::nullopt;
}

}  // namespace hummingbird::kernel_splitter
