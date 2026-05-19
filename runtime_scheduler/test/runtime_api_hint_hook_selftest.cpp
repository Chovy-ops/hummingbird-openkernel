#include <cassert>
#include <cstdint>
#include <cstdlib>

extern "C" void hb_runtime_hint_hook_reset_stats();
extern "C" void hb_runtime_hint_hook_observe_for_test(int event);
extern "C" void hb_runtime_hint_hook_snapshot(std::uint64_t* memcpy_async, std::uint64_t* stream_sync,
                                              std::uint64_t* small_patterns, std::uint64_t* small_detected);

namespace {

struct Snapshot {
  std::uint64_t memcpy_async{};
  std::uint64_t stream_sync{};
  std::uint64_t small_patterns{};
  std::uint64_t small_detected{};
};

Snapshot snapshot() {
  Snapshot s{};
  hb_runtime_hint_hook_snapshot(&s.memcpy_async, &s.stream_sync, &s.small_patterns, &s.small_detected);
  return s;
}

}  // namespace

int main() {
  hb_runtime_hint_hook_reset_stats();

  hb_runtime_hint_hook_observe_for_test(0);  // cudaMemcpyAsync
  Snapshot s = snapshot();
  assert(s.memcpy_async == 1);
  assert(s.stream_sync == 0);
  assert(s.small_patterns == 0);

  hb_runtime_hint_hook_observe_for_test(1);  // cudaStreamSynchronize
  s = snapshot();
  assert(s.memcpy_async == 1);
  assert(s.stream_sync == 1);
  assert(s.small_patterns == 1);

  hb_runtime_hint_hook_observe_for_test(1);  // synchronize alone should not re-arm
  s = snapshot();
  assert(s.stream_sync == 2);
  assert(s.small_patterns == 1);

  hb_runtime_hint_hook_observe_for_test(2);  // NCCL send/recv is an immediate hint
  s = snapshot();
  assert(s.small_patterns == 2);

  hb_runtime_hint_hook_observe_for_test(3);  // Other resets partial patterns
  hb_runtime_hint_hook_observe_for_test(1);
  s = snapshot();
  assert(s.stream_sync == 3);
  assert(s.small_patterns == 2);

  return EXIT_SUCCESS;
}
