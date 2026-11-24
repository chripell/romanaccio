/**
 * @file stress_hw01_vision.cpp
 * @brief HW-01-style timing-margin stress for the vision conv geometries, on either die.
 *
 * HW-01 (findings/HARDWARE_BUGS.md) is an intermittent dynamic IR-drop / Fmax droop on **Die 0** at
 * 1.50 GHz @ 1050 mV, observed on `W16A16 down_proj` under 8/8 token-slot load. Its signature is
 * **silent intermittent numerical corruption**, not a crash. The LLM-specific slot geometry does not
 * transfer to convs, but the *detector* does: submit the SAME input repeatedly and require
 * bit-identical output. Any divergence is a timing-margin event.
 *
 * Immunity is per-geometry (HW-01 note): a clean LFM3/LFM2.5 sweep buys nothing here. Vision convs
 * have never been swept, which is why this probe exists.
 *
 * Inputs alternate between benign and worst-case toggle patterns (max simultaneous switching), and
 * the run covers both dies. Reports failures/total so a zero is a measurement, not an assumption.
 *
 * Build: make CROSS_COMPILE=riscv64-linux-gnu- build/stress_hw01_vision
 * Run:   sudo LD_LIBRARY_PATH=build ./build/stress_hw01_vision manifest.txt --die 0 --seeds 16 --repeats 8
 */

#include "../src/backend/driver_wrapper.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace eswin;

namespace {

constexpr size_t kEntrySize = 2u * 1024u * 1024u;

struct Spec { std::string name, path; int C, H, W; size_t bytes() const { return size_t(C) * H * W * 2; } };

float h2f(uint16_t h) {
    uint32_t s = (h >> 15) & 1, e = (h >> 10) & 0x1F, m = h & 0x3FF, b;
    if (e == 0) {
        if (m == 0) b = s << 31;
        else { e = 127 - 15 + 1; while (!(m & 0x400)) { m <<= 1; --e; }
               b = (s << 31) | (e << 23) | ((m & 0x3FF) << 13); }
    } else if (e == 31) b = (s << 31) | 0x7F800000u | (m << 13);
    else b = (s << 31) | ((e + 127 - 15) << 23) | (m << 13);
    float f; std::memcpy(&f, &b, 4); return f;
}

uint16_t f2h(float f) {
    uint32_t b; std::memcpy(&b, &f, 4);
    const uint32_t s = (b >> 31) & 1;
    const int e = static_cast<int>((b >> 23) & 0xFF) - 127 + 15;
    uint32_t m = b & 0x7FFFFF;
    if (e >= 31) return static_cast<uint16_t>((s << 15) | 0x7C00);
    if (e <= 0) return static_cast<uint16_t>(s << 15);
    return static_cast<uint16_t>((s << 15) | (uint32_t(e) << 10) | (m >> 13));
}

} // namespace

int main(int argc, char **argv) {
    if (argc < 2) {
        std::printf("usage: %s <manifest> [--die N] [--seeds N] [--repeats N]\n", argv[0]);
        return 2;
    }
    int die = 0, seeds = 16, repeats = 8;
    for (int i = 2; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--die") && i + 1 < argc) die = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--seeds") && i + 1 < argc) seeds = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--repeats") && i + 1 < argc) repeats = std::atoi(argv[++i]);
        else { std::printf("FAIL: unknown option %s\n", argv[i]); return 2; }
    }

    std::ifstream mf(argv[1]);
    if (!mf) { std::printf("FAIL: cannot open manifest\n"); return 1; }
    std::string in_path; int inC = 0, inH = 0, inW = 0, in_atom = 0;
    std::vector<Spec> specs;
    std::string line;
    while (std::getline(mf, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ss(line); std::string k; ss >> k;
        if (k == "input") ss >> in_path >> inC >> inH >> inW;
        else if (k == "in_atom") ss >> in_atom;
        else if (k == "out") { Spec s; ss >> s.name >> s.path >> s.C >> s.H >> s.W; specs.push_back(s); }
        else if (k == "chain" || k == "in_staged") {
            // This tool generates its own inputs and submits every loadable against that one
            // input, so it cannot honour a chained dependency. Silently skipping `chain` lines
            // made a chained manifest look swept while only the trunk was exercised — refuse
            // instead, and sweep each chained stage standalone with its own correct input.
            std::printf("FAIL: '%s' is not supported here; this tool sweeps one shared input. "
                        "Sweep each chained stage standalone with its own input.\n", k.c_str());
            return 2;
        }
    }
    if (specs.empty() || inC == 0) { std::printf("FAIL: bad manifest\n"); return 1; }
    (void)in_path; (void)in_atom;   // stress generates its own inputs

    EswinDriver &drv = EswinDriver::instance();
    if (!drv.initialize()) { std::printf("SKIP: no NPU hardware\n"); return 2; }
    if (drv.set_device(static_cast<uint16_t>(die)) != 0) {
        std::printf("FAIL: set_device(%d)\n", die); return 1;
    }
    const size_t in_bytes = size_t(inC) * inH * inW * 2;
    uint64_t ifd = 0;
    if (drv.mem_alloc(&ifd, (in_bytes + 4095) & ~4095ull, CacheMode::Cached,
                      die == 0 ? "mmz_nid_0_part_0" : "mmz_nid_1_part_0") != 0) {
        std::printf("FAIL: mem_alloc input\n"); return 1;
    }
    void *iva = drv.mem_mmap(ifd, (in_bytes + 4095) & ~4095ull, CacheMode::Cached);
    if (!iva) { std::printf("FAIL: mmap input\n"); return 1; }

    struct Live { const Spec *s; uint64_t fd; void *va; uint32_t mid; DevBuf od; };
    std::vector<Live> live;
    for (const auto &s : specs) {
        Live L{}; L.s = &s;
        if (drv.mem_alloc(&L.fd, kEntrySize, CacheMode::Cached,
                          die == 0 ? "mmz_nid_0_part_0" : "mmz_nid_1_part_0") != 0) {
            std::printf("FAIL: mem_alloc %s\n", s.name.c_str()); return 1;
        }
        L.va = drv.mem_mmap(L.fd, kEntrySize, CacheMode::Cached);
        if (!L.va) { std::printf("FAIL: mmap %s\n", s.name.c_str()); return 1; }
        if (drv.load_model(&L.mid, s.path) != 0) {
            std::printf("FAIL: load %s\n", s.path.c_str()); return 1;
        }
        DevBuf id{ifd, 0, in_bytes, 0};
        L.od = DevBuf{L.fd, 0, s.bytes(), 0};
        if (drv.prepare_dev_buf(&id) != 0 || drv.prepare_dev_buf(&L.od) != 0) {
            std::printf("FAIL: prepare %s\n", s.name.c_str()); return 1;
        }
        live.push_back(L);
    }

    const size_t nin = in_bytes / 2;
    uint16_t *ip = static_cast<uint16_t *>(iva);
    long total = 0, failures = 0;
    std::vector<std::vector<uint16_t>> ref(live.size());

    for (int seed = 0; seed < seeds; ++seed) {
        // Alternate benign random and worst-case toggle: maximise simultaneous switching.
        std::mt19937 rng(static_cast<unsigned>(seed) * 2654435761u + 1u);
        const bool toggle = (seed % 2) == 1;
        for (size_t k = 0; k < nin; ++k) {
            float v;
            if (toggle) v = (k % 2 == 0) ? 6.0f : -6.0f;
            else v = (static_cast<float>(rng() % 2000) / 1000.0f) - 1.0f;
            ip[k] = f2h(v);
        }
        drv.mem_flush_cache(ifd);

        for (int r = 0; r < repeats; ++r) {
            for (auto &L : live) {
                std::memset(L.va, 0, kEntrySize);      // re-prime every submit (§57.1)
                drv.mem_flush_cache(L.fd);
                DevBuf id{ifd, 0, in_bytes, 0};
                NpuTask t; std::memset(&t, 0, sizeof(t));
                t.taskId = 1; t.modelId = L.mid;
                t.inputFdNum = 1; t.inputFd[0] = id;
                t.outputFdNum = 1; t.outputFd[0] = L.od;
                if (drv.submit_task(&t, 1) != 0) {
                    std::printf("FAIL: submit die%d seed%d r%d %s\n", die, seed, r, L.s->name.c_str());
                    ++failures; ++total; continue;
                }
                const uint16_t *p = static_cast<const uint16_t *>(L.va);
                const size_t n = L.s->bytes() / 2;
                ++total;
                if (r == 0) { ref[&L - live.data()].assign(p, p + n); continue; }
                bool bad = std::memcmp(p, ref[&L - live.data()].data(), n * 2) != 0;
                for (size_t k = 0; k < n && !bad; ++k) if (!std::isfinite(h2f(p[k]))) bad = true;
                if (bad) {
                    ++failures;
                    std::printf("  DIVERGENCE die%d seed%d(%s) r%d %s\n", die, seed,
                                toggle ? "toggle" : "random", r, L.s->name.c_str());
                }
            }
        }
    }
    for (auto &L : live) { drv.unload_model(L.mid); drv.mem_free(L.fd); }
    drv.mem_free(ifd);
    std::printf("die%d seeds=%d repeats=%d loadables=%zu : %ld/%ld failures\n",
                die, seeds, repeats, live.size(), failures, total);
    std::printf("%s\n", failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}
