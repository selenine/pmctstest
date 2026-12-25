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
// a file's bytes -> device
template <class T>
static void upload_file(cuda::stream_ref s, const std::string& p, T* d) {
  upload(s, read_file(p), (char*)d);
}

static void run_train_step(Model& m, Work& w, int B, float* stats) {
  forward(m, w, B);
  fill(m.st, stats, 4, 0);
  cuda::launch(m.st, blocks<256>(B), loss_k, w.pol, w.wdl, w.legal, w.pidx, w.pval, w.z, B, w.dpol, w.dwdl, stats);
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
  const cuda::stream st{DEVICE};
  Model m;
  m.init(st, true);
  infer_init(m);

  if (a1 == "--bench" || a1 == "--bench-inf") {
    m.init_params(1);
    std::vector<int> sizes = {256, 1024, 4096, 16384};
    if (a1 == "--bench-inf") sizes = {argc > 2 ? atoi(argv[2]) : 16384};
    for (int B : sizes) {
      Work w;
      auto arena = device_array<char>(st, Work::bytes(B, false, true));
      w.carve(arena.data(), B, false, true);
      std::vector<float> obs((size_t)B * NSQ * NF);
      for (size_t i = 0; i < obs.size(); i++) obs[i] = (i * 2654435761u >> 7) % 7 == 0;
      auto dobs = device_array<float>(st, obs.size());
      upload(st, obs, dobs.data());
      cuda::launch(st, cuda::distribute<256>((long)B * T * NFP), encode_obs_float_k, dobs.data(), B, w.obs);
      auto cobs = device_array<chess::ObsC>(st, B);
      cuda::fill_bytes(st, cobs, 0);
      const char* names[] = {"reference", "net kernel"};
      for (int path = 0; path < 2; path++) {
        auto fwd = [&]() { path ? forward_infer(m, w, B, st, cobs.data()) : forward(m, w, B); };
        fwd();
        st.sync();
        const int it = B >= 4096 ? 10 : 50;
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < it; i++) fwd();
        st.sync();
        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / it;
        printf("inference %-10s B=%5d: %7.3f ms  %9.0f pos/s\n", names[path], B, dt * 1e3, B / dt);
      }
#ifdef NK_PROF
      {
        unsigned long long pr[32];
        check(cudaMemcpyFromSymbol(pr, nk_prof, sizeof(pr)), "nk_prof");
        const char* nm[] = {"", "embed", "ln1", "pos: P", "pos: up", "", "pos: conv", "qkv", "attn", "out", "ln2", "up", "down"};
        for (int i = 1; i <= 12; i++) printf("  %-10s %8.0f cycles\n", nm[i], pr[i] / (B >= 4096 ? 11.0 : 51.0));
      }
#endif
    }
    for (int B : {1024, 2048}) {
      if (a1 == "--bench-inf") break;
      Work w;
      const size_t bytes = Work::bytes(B, true);
      auto arena = device_array<char>(st, bytes);
      w.carve(arena.data(), B, true);
      cuda::fill_bytes(st, arena, 0);
      // all-legal mask, target = first move
      std::vector<uint32_t> legal((size_t)B * (NA / 32 + 1), 0xffffffffu);
      upload(st, legal, w.legal);
      auto stats = device_array<float>(st, 4);
      run_train_step(m, w, B, stats.data());
      adamw_step(m, 5e-4f, 10, 0.01f, 1.f);
      st.sync();
      const int it = 10;
      auto t0 = std::chrono::steady_clock::now();
      for (int i = 0; i < it; i++) {
        run_train_step(m, w, B, stats.data());
        adamw_step(m, 5e-4f, 10, 0.01f, 1.f);
      }
      st.sync();
      const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / it;
      printf("train step B=%4d: %7.2f ms  %8.0f samples/s  (workspace %.1f GB)\n", B, dt * 1e3, B / dt, bytes / 1e9);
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
  upload(st, params, (char*)m.P);
  m.refresh();
  Work w;
  DeviceMemory mem(st);
  w.carve(mem.alloc<char>(Work::bytes(B, true)), B, true);
  float* dobs = mem.alloc<float>((size_t)B * NSQ * NF);
  upload_file(st, dir + "/obs.bin", dobs);
  cuda::launch(st, cuda::distribute<256>((long)B * T * NFP), encode_obs_float_k, dobs, B, w.obs);
  upload_file(st, dir + "/legal.bin", w.legal);
  upload_file(st, dir + "/pidx.bin", w.pidx);
  upload_file(st, dir + "/pval.bin", w.pval);
  upload_file(st, dir + "/z.bin", w.z);
  float* stats = mem.alloc<float>(4);
  run_train_step(m, w, B, stats);
  std::vector<float> h((size_t)B * NA);
  download(st, w.pol, (size_t)B * NA, h.data());
  write_file(dir + "/c_pol.bin", h.data(), (size_t)B * NA * 4);
  download(st, w.wdl, (size_t)B * 3, h.data());
  write_file(dir + "/c_wdl.bin", h.data(), (size_t)B * 3 * 4);
  float hs[4];
  download(st, stats, 4, hs);
  write_file(dir + "/c_stats.bin", hs, 12);
  const std::vector<float> gr = download(st, m.G, lay.total);
  write_file(dir + "/c_grads.bin", gr.data(), lay.total * 4);
  printf("pol_loss %.5f entropy %.5f val_loss %.5f\n", hs[0], hs[1], hs[2]);
  {  // inference path (netk.cuh) on the same batch
    Work wi;
    wi.carve(mem.alloc<char>(Work::bytes(B, false, true)), B, false, true);
    cuda::launch(st, cuda::distribute<256>((long)B * T * NFP), encode_obs_float_k, dobs, B, wi.obs);
    forward_infer(m, wi, B, st, nullptr);
    infer_heads(m, wi, B, st);
    download(st, wi.pol, (size_t)B * NA, h.data());
    write_file(dir + "/c_pol_inf.bin", h.data(), (size_t)B * NA * 4);
    download(st, wi.wdl, (size_t)B * 3, h.data());
    write_file(dir + "/c_wdl_inf.bin", h.data(), (size_t)B * 3 * 4);
  }
  return 0;
}
