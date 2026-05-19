// Minimal kernel used to generate PTX for splitter self-tests.
// `extern "C"` keeps the PTX entry name stable: `.visible .entry hb_smoke_mov_ctaid`.

extern "C" __global__ void hb_smoke_mov_ctaid(float* out) {
  const int bx = static_cast<int>(blockIdx.x);
  const int by = static_cast<int>(blockIdx.y);
  out[by * 64 + bx] = static_cast<float>(bx + by * 1000);
}
