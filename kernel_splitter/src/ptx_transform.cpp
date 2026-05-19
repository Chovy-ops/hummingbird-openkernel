#include "hummingbird/kernel_splitter/ptx_transform.hpp"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstring>
#include <optional>
#include <regex>
#include <string>

namespace hummingbird::kernel_splitter {

namespace {

bool is_space(char c) {
  return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

bool find_entry_param_close(const std::string& s, const std::string& kernel_name, std::size_t& open_paren,
                            std::size_t& close_paren) {
  const std::string needle = ".visible .entry " + kernel_name;
  std::size_t pos = s.find(needle);
  if (pos == std::string::npos) {
    return false;
  }
  pos = s.find('(', pos + needle.size());
  if (pos == std::string::npos) {
    return false;
  }
  open_paren = pos;
  int depth = 0;
  for (std::size_t i = pos; i < s.size(); ++i) {
    if (s[i] == '(') {
      depth++;
    } else if (s[i] == ')') {
      depth--;
      if (depth == 0) {
        close_paren = i;
        return true;
      }
    }
  }
  return false;
}

bool param_list_nonempty(const std::string& s, std::size_t open_paren, std::size_t close_paren) {
  for (std::size_t i = open_paren + 1; i < close_paren; ++i) {
    if (!is_space(s[i])) {
      return true;
    }
  }
  return false;
}

bool param_list_has_hummingbird_offsets(const std::string& s, std::size_t open_paren, std::size_t close_paren) {
  const std::string params = s.substr(open_paren + 1, close_paren - open_paren - 1);
  return params.find("__hb_off_x") != std::string::npos && params.find("__hb_off_y") != std::string::npos &&
         params.find("__hb_off_z") != std::string::npos;
}

std::optional<std::size_t> find_closing_brace(const std::string& s, std::size_t open_brace) {
  int depth = 0;
  for (std::size_t i = open_brace; i < s.size(); ++i) {
    if (s[i] == '{') {
      depth++;
    } else if (s[i] == '}') {
      depth--;
      if (depth == 0) {
        return i;
      }
    }
  }
  return std::nullopt;
}

std::string inject_offsets_into_param_list(const std::string& s, std::size_t open_paren, std::size_t close_paren) {
  static const char* extra_params = ".param .u32 __hb_off_x, .param .u32 __hb_off_y, .param .u32 __hb_off_z";
  const bool needs_comma = param_list_nonempty(s, open_paren, close_paren);
  std::string out;
  out.reserve(s.size() + 128);
  out.append(s, 0, close_paren);
  if (needs_comma) {
    out.append(", ");
  } else {
    out.append(" ");
  }
  out.append(extra_params);
  out.append(s, close_paren, std::string::npos);
  return out;
}

static const char* kOffsetHeader =
    "\n\t.reg .b32 %__hb_rx;\n\t.reg .b32 %__hb_ry;\n\t.reg .b32 %__hb_rz;\n\t"
    "ld.param.u32 %__hb_rx, [__hb_off_x];\n\t"
    "ld.param.u32 %__hb_ry, [__hb_off_y];\n\t"
    "ld.param.u32 %__hb_rz, [__hb_off_z];\n";

std::string rewrite_mov_ctaid_axes(std::string s) {
  try {
    std::regex rx(R"((^|\n)([\t ]*)mov\.u32\s+(%[A-Za-z0-9_]+)\s*,\s*%ctaid\.x\s*;)");
    s = std::regex_replace(s, rx, "$1$2mov.u32 $3, %ctaid.x;\n$2add.s32 $3, $3, %__hb_rx;");
    std::regex ry(R"((^|\n)([\t ]*)mov\.u32\s+(%[A-Za-z0-9_]+)\s*,\s*%ctaid\.y\s*;)");
    s = std::regex_replace(s, ry, "$1$2mov.u32 $3, %ctaid.y;\n$2add.s32 $3, $3, %__hb_ry;");
    std::regex rz(R"((^|\n)([\t ]*)mov\.u32\s+(%[A-Za-z0-9_]+)\s*,\s*%ctaid\.z\s*;)");
    s = std::regex_replace(s, rz, "$1$2mov.u32 $3, %ctaid.z;\n$2add.s32 $3, $3, %__hb_rz;");
  } catch (...) {
    return s;
  }
  return s;
}

bool contains_unsupported_grid_sync(const std::string& body) {
  return body.find("grid.sync") != std::string::npos || body.find("griddepcontrol") != std::string::npos ||
         body.find("barrier.cluster") != std::string::npos;
}

}  // namespace

bool looks_like_ptx_text(const void* image, std::size_t nbytes) noexcept {
  if (!image || nbytes < 8) {
    return false;
  }
  const auto* s = static_cast<const char*>(image);
  const std::size_t scan = std::min<std::size_t>(nbytes, 4096);
  std::size_t i = 0;
  while (i < scan && is_space(s[i])) {
    ++i;
  }
  if (i + 8 <= scan && std::strncmp(s + i, ".version", 8) == 0) {
    return true;
  }
  if (i + 2 <= scan && s[i] == '/' && s[i + 1] == '/') {
    return true;
  }
  if (nbytes >= 32) {
    std::string head(s, s + std::min<std::size_t>(nbytes, 2048));
    if (head.find(".version") != std::string::npos && head.find(".address_size") != std::string::npos) {
      return true;
    }
  }
  return false;
}

PtxTransformResult transform_kernel_ptx(const std::string& ptx, const std::string& kernel_name) {
  PtxTransformResult out{};
  out.ptx_text = ptx;
  std::size_t openp = 0;
  std::size_t closep = 0;
  if (!find_entry_param_close(ptx, kernel_name, openp, closep)) {
    out.diagnostic = "kernel entry not found: " + kernel_name;
    return out;
  }
  if (param_list_has_hummingbird_offsets(ptx, openp, closep)) {
    // Data flow: already-instrumented PTX -> unchanged PTX. This prevents duplicate
    // `__hb_off_*` parameters when a module load path is hooked more than once.
    out.diagnostic = "kernel already transformed: " + kernel_name;
    return out;
  }

  const std::string with_params = inject_offsets_into_param_list(ptx, openp, closep);

  std::size_t open2 = 0;
  std::size_t close2 = 0;
  if (!find_entry_param_close(with_params, kernel_name, open2, close2)) {
    out.diagnostic = "internal error: lost kernel after param rewrite";
    return out;
  }

  const std::size_t body_open = with_params.find('{', close2);
  if (body_open == std::string::npos) {
    out.diagnostic = "kernel body '{' not found";
    return out;
  }

  const auto body_close = find_closing_brace(with_params, body_open);
  if (!body_close) {
    out.diagnostic = "unbalanced braces in kernel body";
    return out;
  }

  std::string before = with_params.substr(0, body_open + 1);
  std::string body = with_params.substr(body_open + 1, *body_close - body_open - 1);
  const std::string tail = with_params.substr(*body_close);
  if (contains_unsupported_grid_sync(body)) {
    // Paper §5 generality corner case:
    // special kernels with cross-block/grid synchronization are not split.
    // Data flow: PTX body with grid-level sync -> unchanged PTX + diagnostic fallback.
    out.diagnostic = "unsupported grid-level synchronization: " + kernel_name;
    return out;
  }

  body = std::string(kOffsetHeader) + rewrite_mov_ctaid_axes(std::move(body));
  out.ptx_text = before + body + tail;
  out.modified = true;
  out.diagnostic = "ok";
  return out;
}

PtxTransformResult transform_selected_kernels_ptx(const std::string& ptx,
                                                    const std::vector<std::string>& kernel_names) {
  PtxTransformResult acc{};
  acc.ptx_text = ptx;
  if (kernel_names.empty()) {
    acc.diagnostic = "no kernel names supplied";
    return acc;
  }
  for (const auto& name : kernel_names) {
    if (name.empty()) {
      continue;
    }
    auto step = transform_kernel_ptx(acc.ptx_text, name);
    if (!step.diagnostic.empty() && step.diagnostic != "ok") {
      acc.diagnostic += step.diagnostic + "; ";
    }
    if (step.modified) {
      acc.ptx_text = std::move(step.ptx_text);
      acc.modified = true;
    }
  }
  if (acc.diagnostic.empty()) {
    acc.diagnostic = acc.modified ? "ok" : "no matching kernels";
  }
  return acc;
}

}  // namespace hummingbird::kernel_splitter
