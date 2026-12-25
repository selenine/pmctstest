// Model checks against JAX (tools/model_parity.py) and throughput benchmark.
//   test_model --layout DIR   write DIR/layout.txt (parameter names, shapes, offsets)
//   test_model DIR            forward + loss + backward on DIR's params/batch; writes c_*.bin
//   test_model --bench        inference / training throughput (--bench-inf [B]: inference only)
#include <chrono>
#include <string>
#include <vector>
#include "netk.cuh"

using namespace model;

static std::vector<char> read_file(const std::string& p) {
  FILE* f = fopen(p.c_str(), "rb");
  if (!f) { fprintf(stderr, "missing %s\n", p.c_str()); exit(1); }
  fseek(f, 0, SEEK_END);
  std::vector<char> v(ftell(f));
  fseek(f, 0, SEEK_SET);
  if (fread(v.data(), 1, v.size(), f) != v.size()) exit(1);
  fclose(f);
  return v;
}
static void write_file(const std::string& p, const void* d, size_t n) {
  FILE* f = fopen(p.c_str(), "wb");
  fwrite(d, 1, n, f);
  fclose(f);
}
template <class T>
static T* upload(const std::vector<char>& v) {
  T* d = (T*)dalloc<char>(v.size());
  CK(cudaMemcpy(d, v.data(), v.size(), cudaMemcpyHostToDevice));
  return d;
}

static void run_train_step(Model& m, Work& w, int B, float* stats) {
  forward(m, w, B);
  CK(cudaMemsetAsync(stats, 0, 16, m.st));
  loss_k<<<B, 256, 0, m.st>>>(w.pol, w.wdl, w.legal, w.pidx, w.pval, w.z, B, w.dpol, w.dwdl, stats);
  backward(m, w, B);
}

int main(int argc, char** argv) {
  if (argc < 2) { fprintf(stderr, "usage: test_model --layout DIR | DIR | --bench\n"); return 1; }
  const std::string a1 = argv[1];
  Layout lay;
  if (a1 == "--layout") {
    std::string out;
    for (auto& t : lay.t) {
      out += t.name + " " + std::to_string(t.off);
      for (int s : t.shape) out += " " + std::to_string(s);
      out += "\n";
    }
    out += "TOTAL " + std::to_string(lay.total) + "\n";
    write_file(std::string(argv[2]) + "/layout.txt", out.data(), out.size());
    printf("params %.2fM (%zu floats incl. padding)\n", lay.count() / 1e6, lay.total);
    return 0;
  }
  cudaStream_t st;
  CK(cudaStreamCreate(&st));
  Model m;
  m.init(st, true);
  infer_init(m);

  if (a1 == "--bench" || a1 == "--bench-inf") {
    m.init_params(1);
    std::vector<int> sizes = {256, 1024, 4096, 16384};
    if (a1 == "--bench-inf") sizes = {argc > 2 ? atoi(argv[2]) : 16384};
    for (int B : sizes) {
      Work w;
      char* arena = dalloc<char>(Work::bytes(B, false, true));
      w.carve(arena, B, false, true);
      std::vector<float> obs((size_t)B * NSQ * NF);
      for (size_t i = 0; i < obs.size(); i++) obs[i] = (i * 2654435761u >> 7) % 7 == 0;
      float* dobs = dalloc<float>(obs.size());
      CK(cudaMemcpy(dobs, obs.data(), obs.size() * 4, cudaMemcpyHostToDevice));
      encode_obs_float_k<<<cdiv((long)B * T * NFP, 256), 256, 0, st>>>(dobs, B, w.obs);
      chess::ObsC* cobs = dalloc<chess::ObsC>(B);
      CK(cudaMemset(cobs, 0, sizeof(chess::ObsC) * B));
      const char* names[] = {"reference", "net kernel"};
      for (int path = 0; path < 2; path++) {
        auto fwd = [&]() { path ? forward_infer(m, w, B, st, cobs) : forward(m, w, B); };
        fwd();
        CK(cudaStreamSynchronize(st));
        const int it = B >= 4096 ? 10 : 50;
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < it; i++) fwd();
        CK(cudaStreamSynchronize(st));
        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / it;
        printf("inference %-10s B=%5d: %7.3f ms  %9.0f pos/s\n", names[path], B, dt * 1e3, B / dt);
      }
#ifdef NK_PROF
      {
        unsigned long long pr[32];
        CK(cudaMemcpyFromSymbol(pr, nk_prof, sizeof(pr)));
        const char* nm[] = {"", "embed", "ln1", "pos: P", "pos: up", "", "pos: conv", "qkv", "attn", "out", "ln2", "up", "down"};
        for (int i = 1; i <= 12; i++) printf("  %-10s %8.0f cycles\n", nm[i], pr[i] / (B >= 4096 ? 11.0 : 51.0));
      }
#endif
      CK(cudaFree(arena));
      CK(cudaFree(dobs));
      CK(cudaFree(cobs));
    }
    for (int B : {1024, 2048}) {
      if (a1 == "--bench-inf") break;
      Work w;
      const size_t bytes = Work::bytes(B, true);
      char* arena = dalloc<char>(bytes);
      w.carve(arena, B, true);
      CK(cudaMemset(arena, 0, bytes));
      // all-legal mask, target = first move
      std::vector<uint32_t> legal((size_t)B * (NA / 32 + 1), 0xffffffffu);
      CK(cudaMemcpy(w.legal, legal.data(), legal.size() * 4, cudaMemcpyHostToDevice));
      float* stats = dalloc<float>(4);
      run_train_step(m, w, B, stats);
      adamw_step(m, 5e-4f, 10, 0.01f, 1.f);
      CK(cudaStreamSynchronize(st));
      const int it = 10;
      auto t0 = std::chrono::steady_clock::now();
      for (int i = 0; i < it; i++) {
        run_train_step(m, w, B, stats);
        adamw_step(m, 5e-4f, 10, 0.01f, 1.f);
      }
      CK(cudaStreamSynchronize(st));
      const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / it;
      printf("train step B=%4d: %7.2f ms  %8.0f samples/s  (workspace %.1f GB)\n", B, dt * 1e3, B / dt, bytes / 1e9);
      CK(cudaFree(arena));
    }
    return 0;
  }

  // parity run
  const std::string dir = a1;
  int B;
  {
    FILE* f = fopen((dir + "/batch.txt").c_str(), "r");
    if (!f || fscanf(f, "%d", &B) != 1) { fprintf(stderr, "bad batch.txt\n"); return 1; }
    fclose(f);
  }
  auto params = read_file(dir + "/params.bin");
  if (params.size() != lay.total * 4) { fprintf(stderr, "params.bin size mismatch\n"); return 1; }
  CK(cudaMemcpy(m.P, params.data(), params.size(), cudaMemcpyHostToDevice));
  m.refresh();
  Work w;
  char* arena = dalloc<char>(Work::bytes(B, true));
  w.carve(arena, B, true);
  float* dobs = upload<float>(read_file(dir + "/obs.bin"));
  encode_obs_float_k<<<cdiv((long)B * T * NFP, 256), 256, 0, st>>>(dobs, B, w.obs);
  auto legal = read_file(dir + "/legal.bin");
  CK(cudaMemcpy(w.legal, legal.data(), legal.size(), cudaMemcpyHostToDevice));
  auto pidx = read_file(dir + "/pidx.bin"), pval = read_file(dir + "/pval.bin"), z = read_file(dir + "/z.bin");
  CK(cudaMemcpy(w.pidx, pidx.data(), pidx.size(), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(w.pval, pval.data(), pval.size(), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(w.z, z.data(), z.size(), cudaMemcpyHostToDevice));
  float* stats = dalloc<float>(4);
  run_train_step(m, w, B, stats);
  CK(cudaStreamSynchronize(st));
  std::vector<float> h((size_t)B * NA);
  CK(cudaMemcpy(h.data(), w.pol, (size_t)B * NA * 4, cudaMemcpyDeviceToHost));
  write_file(dir + "/c_pol.bin", h.data(), (size_t)B * NA * 4);
  CK(cudaMemcpy(h.data(), w.wdl, (size_t)B * 3 * 4, cudaMemcpyDeviceToHost));
  write_file(dir + "/c_wdl.bin", h.data(), (size_t)B * 3 * 4);
  float hs[4];
  CK(cudaMemcpy(hs, stats, 16, cudaMemcpyDeviceToHost));
  write_file(dir + "/c_stats.bin", hs, 12);
  std::vector<float> gr(lay.total);
  CK(cudaMemcpy(gr.data(), m.G, lay.total * 4, cudaMemcpyDeviceToHost));
  write_file(dir + "/c_grads.bin", gr.data(), lay.total * 4);
  printf("pol_loss %.5f entropy %.5f val_loss %.5f\n", hs[0], hs[1], hs[2]);
  {  // inference path (netk.cuh) on the same batch
    Work wi;
    char* ar = dalloc<char>(Work::bytes(B, false, true));
    wi.carve(ar, B, false, true);
    encode_obs_float_k<<<cdiv((long)B * T * NFP, 256), 256, 0, st>>>(dobs, B, wi.obs);
    forward_infer(m, wi, B, st, nullptr);
    infer_heads(m, wi, B, st);
    CK(cudaStreamSynchronize(st));
    CK(cudaMemcpy(h.data(), wi.pol, (size_t)B * NA * 4, cudaMemcpyDeviceToHost));
    write_file(dir + "/c_pol_inf.bin", h.data(), (size_t)B * NA * 4);
    CK(cudaMemcpy(h.data(), wi.wdl, (size_t)B * 3 * 4, cudaMemcpyDeviceToHost));
    write_file(dir + "/c_wdl_inf.bin", h.data(), (size_t)B * 3 * 4);
  }
  return 0;
}
