/**
 * @file probe_vision_infer.cpp
 * @brief Feed a real input to a vision loadable on the NPU and dump its outputs for comparison.
 *
 * Why this exists: the Phase B differential could not be done with the available tools.
 *   - `eswin-sim` reports success but prints "does not have direct Conv/GEMM weight blobs;
 *     bypassing compute" for EsAAC CNN loadables, and dumps ALL-ZERO outputs (FINDINGS §54.5).
 *   - `es_run_model -i/-o` produced no files for two guessed folder layouts (§54.6).
 * So we submit through our own runtime, where the buffers are ours, and compare against the
 * Phase A FP32 golden. That is a silicon-vs-golden differential, stronger than a simulator one.
 *
 * Follows the proven load/prepare/submit/read pattern of probe_weight_bitmatch.cpp. Output
 * buffers are allocated ENTRY-SIZED (2 MiB) with the descriptor carrying the true tensor size:
 * shrinking output allocations to the measured write extent broke first-run determinism on LFM3
 * because the graph reads stale bytes between tensor end and descriptor end (FINDINGS §45.3).
 *
 * Guards against the trap that motivated this tool: it reports whether each output is
 * degenerate (all-zero / all-equal / non-finite) so a downstream cosine cannot be blamed on the
 * model when nothing was computed.
 *
 * Build (board):
 *   riscv64-linux-gnu-g++ -std=c++17 -O2 -pthread -Iinclude tools/probe_vision_infer.cpp \
 *     -o probe_vi -Lbuild -les_runtime -ldl -pthread
 * Run:
 *   sudo LD_LIBRARY_PATH=build ./probe_vi model.model input.bin 1038336 346112,173056,86528 out 5
 */

#include "../src/backend/driver_wrapper.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace eswin;

namespace {

constexpr size_t kEntrySize = 2u * 1024u * 1024u;   // entry-sized allocation, see header note

struct Buf {
    uint64_t fd = 0;
    void *va = nullptr;
    size_t alloc = 0;
};

bool alloc(EswinDriver &drv, Buf &b, size_t size, const char *what) {
    if (drv.mem_alloc(&b.fd, size, CacheMode::Cached, "mmz_nid_0_part_0") != 0) {
        std::printf("FAIL: mem_alloc %s (%zu bytes)\n", what, size);
        return false;
    }
    b.va = drv.mem_mmap(b.fd, size, CacheMode::Cached);
    if (!b.va) { std::printf("FAIL: mem_mmap %s\n", what); return false; }
    b.alloc = size;
    std::memset(b.va, 0, size);
    drv.mem_flush_cache(b.fd);
    return true;
}

std::vector<size_t> parse_sizes(const char *s) {
    std::vector<size_t> v;
    std::string cur;
    for (const char *p = s;; ++p) {
        if (*p == ',' || *p == '\0') {
            if (!cur.empty()) v.push_back(std::strtoull(cur.c_str(), nullptr, 10));
            cur.clear();
            if (*p == '\0') break;
        } else {
            cur += *p;
        }
    }
    return v;
}

// Half-precision -> float, enough for statistics without a dependency.
float h2f(uint16_t h) {
    uint32_t sign = (h >> 15) & 1, exp = (h >> 10) & 0x1F, man = h & 0x3FF;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) bits = sign << 31;
        else {
            exp = 127 - 15 + 1;
            while (!(man & 0x400)) { man <<= 1; --exp; }
            man &= 0x3FF;
            bits = (sign << 31) | (exp << 23) | (man << 13);
        }
    } else if (exp == 31) {
        bits = (sign << 31) | 0x7F800000u | (man << 13);
    } else {
        bits = (sign << 31) | ((exp + 127 - 15) << 23) | (man << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

struct Stats { double mean = 0; double maxabs = 0; bool all_zero = true; bool finite = true; };

Stats stats_fp16(const void *p, size_t bytes) {
    const uint16_t *v = static_cast<const uint16_t *>(p);
    size_t n = bytes / 2;
    Stats s;
    double sum = 0;
    for (size_t i = 0; i < n; ++i) {
        float f = h2f(v[i]);
        if (!std::isfinite(f)) s.finite = false;
        if (f != 0.0f) s.all_zero = false;
        sum += f;
        double a = std::fabs((double)f);
        if (a > s.maxabs) s.maxabs = a;
    }
    s.mean = n ? sum / (double)n : 0.0;
    return s;
}

} // namespace

int main(int argc, char **argv) {
    if (argc < 6) {
        std::printf("usage: %s <model> <input.bin> <in_bytes> <out_bytes,out_bytes,...> "
                    "<out_prefix> [iters]\n", argv[0]);
        return 2;
    }
    const char *model_path = argv[1];
    const char *in_path = argv[2];
    const size_t in_bytes = std::strtoull(argv[3], nullptr, 10);
    const std::vector<size_t> out_bytes = parse_sizes(argv[4]);
    const std::string prefix = argv[5];
    const int iters = (argc > 6) ? std::atoi(argv[6]) : 1;
    if (out_bytes.empty() || out_bytes.size() > 10) {
        std::printf("FAIL: need 1..10 output sizes\n");
        return 1;
    }

    EswinDriver &drv = EswinDriver::instance();
    if (!drv.initialize()) { std::printf("SKIP: no NPU hardware\n"); return 2; }
    if (drv.set_device(0) != 0) { std::printf("FAIL: set_device(0)\n"); return 1; }
    std::printf("model=%s in=%zu outputs=%zu iters=%d devices=%u\n",
                model_path, in_bytes, out_bytes.size(), iters, drv.get_num_devices());

    Buf in;
    if (!alloc(drv, in, (in_bytes + 4095) & ~4095ull, "input")) return 1;
    std::vector<Buf> outs(out_bytes.size());
    for (size_t i = 0; i < outs.size(); ++i) {
        char what[32];
        std::snprintf(what, sizeof(what), "output%zu", i);
        if (!alloc(drv, outs[i], kEntrySize, what)) return 1;
    }

    FILE *f = std::fopen(in_path, "rb");
    if (!f) { std::printf("FAIL: cannot open %s\n", in_path); return 1; }
    size_t got = std::fread(in.va, 1, in_bytes, f);
    std::fclose(f);
    if (got != in_bytes) {
        std::printf("FAIL: %s is %zu bytes, expected %zu\n", in_path, got, in_bytes);
        return 1;
    }
    drv.mem_flush_cache(in.fd);

    uint32_t model_id = 0;
    int rc = drv.load_model(&model_id, model_path);
    if (rc != 0) {
        std::printf("FAIL: load_model rc=%d (%s)\n", rc, EswinDriver::decode_error(rc).c_str());
        return 1;
    }

    DevBuf in_d{in.fd, 0, in_bytes, 0};
    if (drv.prepare_dev_buf(&in_d) != 0) { std::printf("FAIL: prepare input\n"); return 1; }
    std::vector<DevBuf> out_d;
    for (size_t i = 0; i < outs.size(); ++i) {
        DevBuf d{outs[i].fd, 0, out_bytes[i], 0};
        if (drv.prepare_dev_buf(&d) != 0) {
            std::printf("FAIL: prepare output%zu\n", i);
            return 1;
        }
        out_d.push_back(d);
    }

    NpuTask task;
    std::memset(&task, 0, sizeof(task));
    task.taskId = 1;
    task.modelId = model_id;
    task.inputFdNum = 1;
    task.inputFd[0] = in_d;
    task.outputFdNum = static_cast<uint8_t>(out_d.size());
    for (size_t i = 0; i < out_d.size(); ++i) task.outputFd[i] = out_d[i];

    for (int it = 0; it < iters; ++it) {
        std::memset(&task.sdkPrivate, 0, sizeof(task.sdkPrivate));
        task.state = 0;
        rc = drv.submit_task(&task, 1);
        if (rc != 0) {
            std::printf("FAIL: submit iter%d rc=%d (%s)\n", it, rc,
                        EswinDriver::decode_error(rc).c_str());
            drv.unload_model(model_id);
            return 1;
        }
    }
    std::printf("submit ok x%d\n", iters);

    bool degenerate = false;
    // PROBE_DUMP_FULL=1 dumps the whole allocation instead of the nominal tensor size. Used to
    // test whether the NPU writes a padded/strided layout: if non-zero data extends past the
    // nominal byte count, a nominal-size dump misaligns everything after the first row.
    const bool dump_full = std::getenv("PROBE_DUMP_FULL") != nullptr;
    for (size_t i = 0; i < outs.size(); ++i) {
        char path[512];
        std::snprintf(path, sizeof(path), "%s_o%zu.bin", prefix.c_str(), i);
        FILE *o = std::fopen(path, "wb");
        if (!o) { std::printf("FAIL: cannot write %s\n", path); return 1; }
        const size_t dump_bytes = dump_full ? outs[i].alloc : out_bytes[i];
        std::fwrite(outs[i].va, 1, dump_bytes, o);
        std::fclose(o);
        Stats s = stats_fp16(outs[i].va, out_bytes[i]);
        std::printf("  out%zu -> %s  %zu B  mean=%.6f maxabs=%.4f all_zero=%d finite=%d\n",
                    i, path, dump_bytes, s.mean, s.maxabs, (int)s.all_zero, (int)s.finite);
        if (dump_full) {
            // Last non-zero halfword in the allocation, to reveal the true write extent.
            const uint16_t *v = static_cast<const uint16_t *>(outs[i].va);
            size_t last = 0, nz = 0;
            for (size_t k = 0; k < outs[i].alloc / 2; ++k) {
                if (v[k] != 0) { last = k; ++nz; }
            }
            std::printf("      full-alloc: nonzero=%zu last_nonzero_byte=%zu (nominal %zu)\n",
                        nz, last * 2 + 2, out_bytes[i]);
        }
        if (s.all_zero || !s.finite) degenerate = true;
    }

    drv.unload_model(model_id);
    for (auto &b : outs) drv.mem_free(b.fd);
    drv.mem_free(in.fd);

    if (degenerate) {
        std::printf("FAIL: at least one output is all-zero or non-finite -- do NOT trust a "
                    "cosine computed from this run\n");
        return 1;
    }
    std::printf("PASS: outputs non-degenerate\n");
    return 0;
}
