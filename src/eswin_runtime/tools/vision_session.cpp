/**
 * @file vision_session.cpp
 * @brief Phase C vision engine: run a set of single-output loadables over one staged input.
 *
 * Encodes the conventions that were measured the hard way, so callers do not re-derive them:
 *
 *  1. **One output per loadable.** A multi-output build mis-lays-out its surfaces: the same
 *     yolov8n trunk gave P3 0.998 / P4 0.624 / P5 0.044 fused, but 0.99821 / 0.99562 / 0.99000
 *     split (FINDINGS §55.18). Use `bakeoff/split_outputs.py` to produce the loadables.
 *  2. **Input staging.** A multi-channel conv input must be contiguous channel atoms
 *     `[C/A,H,W,A]`; a C=3 image input stays NCHW (§55.13). **The atom width depends on the
 *     kernel: 3x3 needs A=4, 1x1 needs A=16** (§65, confirmed on random-weight and real-weight
 *     graphs). `in_atom N` means "the file is NCHW, stage it into atom-N"; 0 leaves NCHW.
 *  2b. **Never stage twice.** `npz_to_bins.py --in-atom N` already writes the staged layout. Passing
 *     such a file with `in_atom N` permutes it again and produces cosine 0.16-0.80 against a valid
 *     golden — which is what every "NPU conv divergence" in §§58.4/59/61.1 actually was (§65).
 *     Declare `in_staged 1` when the file is already in atom-`in_atom` layout.
 *  3. **Outputs are plain NCHW** for single-output builds (§55.18).
 *  4. **Entry-sized output allocations** (2 MiB) with the descriptor carrying the true tensor
 *     size — shrinking to the write extent broke first-run determinism (§45.3).
 *  5. **Never trust a degenerate output.** All-zero / non-finite is a hard failure, because
 *     `eswin-sim` silently bypasses compute on these loadables (§54.5).
 *
 * Manifest is plain `key value...` lines (no JSON dependency, matching the repo's style):
 *
 *   in_atom 0
 *   input   image.bin 3 416 416
 *   out     p3 only_p3_npu_b1.model 64 52 52
 *   out     p4 only_p4_npu_b1.model 128 26 26
 *   out     p5 only_p5_npu_b1.model 256 13 13
 *
 * Build (board): make CROSS_COMPILE=riscv64-linux-gnu- build/vision_session
 * Run:  sudo LD_LIBRARY_PATH=build ./build/vision_session pkg/manifest.txt --out-dir dumps
 *       ... --verify-golden golden/   (expects golden/<name>.bin, FP16 NCHW)
 */

#include "../src/backend/driver_wrapper.hpp"
#include "../src/vision/detect_head.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <chrono>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace eswin;

namespace {

constexpr size_t kEntrySize = 2u * 1024u * 1024u;

struct OutSpec {
    std::string name, path;
    int C = 0, H = 0, W = 0;
    // Chained stage: this loadable's input is a previous output, not the file. `from` names that
    // output; `atom` is the channel-atom width its first conv needs (3x3 -> 4, 1x1 -> 16, §65).
    // Trunk outputs are NCHW, so they must be staged before being fed back into the array.
    std::string from;
    int atom = 0;
    // Host post-processing applied to THIS output right after its submit, before anything reads it
    // (dump, golden check, or a downstream chain). The split-rescale design needs it: weights are
    // scaled by 1/s so the FP16 array stays accurate, and the activation must see the unscaled
    // pre-activation, because SiLU(w*x/s) != SiLU(w*x)/s (FINDINGS §71.1).
    float post_scale = 0.0f;   // 0 = none
    int post_silu = 0;
    int depth = 0;             // dependency level, filled by read_manifest
    // EsAAC --quant-stats loadables declare 1 byte/element; FP16 builds declare 2. Sizing an
    // INT8 surface as FP16 makes the descriptor exactly 2x too big and the driver rejects it
    // (`io_tensor_size 224 != tensor_size 112`) -- FINDINGS §79.
    int io_bytes = 2;
    float out_scale = 0.0f;   // int8 -> float multiplier (table int8_step); 0 = leave as FP16
    size_t bytes() const { return static_cast<size_t>(C) * H * W * io_bytes; }
};

struct Manifest {
    int in_atom = 0;
    // `in_atom N` means "the file is NCHW, stage it into atom-N". Files produced by
    // `npz_to_bins.py --in-atom N` are ALREADY staged, and staging them again silently permutes
    // the input into garbage (FINDINGS §65 — this alone explained every "NPU conv divergence").
    // `in_staged 1` declares the file is already in atom-`in_atom` layout and skips the transform.
    int in_staged = 0;
    int io_bytes = 2;      // 1 for INT8 loadables
    float in_scale = 0.0f; // float -> int8 divisor (table int8_step)
    std::string input_path;
    int in_C = 0, in_H = 0, in_W = 0;
    std::vector<OutSpec> outs;
};

Manifest read_manifest(const std::string &path) {
    std::ifstream f(path);
    if (!f) { std::printf("FAIL: cannot open manifest %s\n", path.c_str()); std::exit(1); }
    Manifest m;
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ss(line);
        std::string key;
        ss >> key;
        if (key == "in_atom") {
            ss >> m.in_atom;
        } else if (key == "in_staged") {
            ss >> m.in_staged;
        } else if (key == "io_bytes") {
            ss >> m.io_bytes;
        } else if (key == "in_scale") {
            ss >> m.in_scale;
        } else if (key == "input") {
            ss >> m.input_path >> m.in_C >> m.in_H >> m.in_W;
        } else if (key == "out") {
            OutSpec o;
            ss >> o.name >> o.path >> o.C >> o.H >> o.W;
            std::string kw2;
            while (ss >> kw2) {
                if (kw2 == "scale") { if (!(ss >> o.out_scale)) {
                    std::printf("FAIL: out scale needs a value\n"); std::exit(1); } }
                else { std::printf("FAIL: unknown out option '%s'\n", kw2.c_str()); std::exit(1); }
            }
            m.outs.push_back(o);
        } else if (key == "chain") {
            // chain NAME MODEL C H W from SRC atom A [scale R [silu]]
            OutSpec o;
            std::string kw;
            ss >> o.name >> o.path >> o.C >> o.H >> o.W >> kw >> o.from >> kw >> o.atom;
            if (kw != "atom" || o.from.empty() || o.atom < 0) {
                std::printf("FAIL: chain needs 'from SRC atom A' (A=0 means plain NCHW), "
                            "got '%s'\n", line.c_str());
                std::exit(1);
            }
            while (ss >> kw) {
                if (kw == "scale") { if (!(ss >> o.post_scale)) {
                    std::printf("FAIL: scale needs a value\n"); std::exit(1); } }
                else if (kw == "silu") o.post_silu = 1;
                else { std::printf("FAIL: unknown chain option '%s'\n", kw.c_str()); std::exit(1); }
            }
            m.outs.push_back(o);
        } else {
            std::printf("FAIL: unknown manifest key '%s'\n", key.c_str());
            std::exit(1);
        }
    }
    if (m.input_path.empty() || m.outs.empty()) {
        std::printf("FAIL: manifest needs an input and at least one out\n");
        std::exit(1);
    }
    for (auto &o : m.outs) o.io_bytes = m.io_bytes;
    for (const auto &o : m.outs) {
        if (o.from.empty()) continue;
        const OutSpec *src = nullptr;
        for (const auto &p : m.outs) if (p.name == o.from) src = &p;
        if (!src) {
            std::printf("FAIL: chain %s references unknown source '%s'\n",
                        o.name.c_str(), o.from.c_str());
            std::exit(1);
        }
        if (o.atom > 0 && src->C % o.atom) {
            std::printf("FAIL: chain %s atom %d does not divide source C=%d\n",
                        o.name.c_str(), o.atom, src->C);
            std::exit(1);
        }
    }
    // Dependency depth, so chains can source other chains (a head branch is trunk -> s0 -> s1 -> s2).
    // Iterate to a fixed point; a cycle leaves a node unresolved and is rejected rather than hung.
    for (size_t iter = 0; iter <= m.outs.size(); ++iter) {
        bool changed = false;
        for (auto &o : m.outs) {
            if (o.from.empty()) { o.depth = 0; continue; }
            for (const auto &p : m.outs)
                if (p.name == o.from && o.depth < p.depth + 1) { o.depth = p.depth + 1; changed = true; }
        }
        if (!changed) break;
        if (iter == m.outs.size()) {
            std::printf("FAIL: chain dependency cycle\n"); std::exit(1);
        }
    }
    return m;
}

// Round-to-nearest-even float32 -> IEEE half. Only needed to write a host-corrected tensor back
// into an FP16 DMA surface; the values here are well inside half range (checked by the caller).
uint16_t f2h(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp >= 0x1F) return static_cast<uint16_t>(sign | 0x7C00u);          // overflow -> inf
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        uint32_t m = mant >> shift;
        if ((mant >> (shift - 1)) & 1u) ++m;                                // round
        return static_cast<uint16_t>(sign | m);
    }
    uint32_t m = mant >> 13;
    if (mant & 0x1000u) { ++m; if (m == 0x400u) { m = 0; ++exp; } }
    if (exp >= 0x1F) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | m);
}

float h2f(uint16_t h) {
    uint32_t sign = (h >> 15) & 1, exp = (h >> 10) & 0x1F, man = h & 0x3FF, bits;
    if (exp == 0) {
        if (man == 0) bits = sign << 31;
        else {
            exp = 127 - 15 + 1;
            while (!(man & 0x400)) { man <<= 1; --exp; }
            bits = (sign << 31) | (exp << 23) | ((man & 0x3FF) << 13);
        }
    } else if (exp == 31) bits = (sign << 31) | 0x7F800000u | (man << 13);
    else bits = (sign << 31) | ((exp + 127 - 15) << 23) | (man << 13);
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

// NCHW -> contiguous channel atoms [C/A,H,W,A]. Only valid when C%A==0.
std::vector<uint16_t> to_atoms(const std::vector<uint16_t> &src, int C, int H, int W, int A) {
    std::vector<uint16_t> dst(src.size());
    const int na = C / A;
    for (int cg = 0; cg < na; ++cg)
        for (int h = 0; h < H; ++h)
            for (int w = 0; w < W; ++w)
                for (int a = 0; a < A; ++a)
                    dst[((static_cast<size_t>(cg) * H + h) * W + w) * A + a] =
                        src[(static_cast<size_t>(cg * A + a) * H + h) * W + w];
    return dst;
}

bool read_file(const std::string &p, std::vector<uint16_t> &dst, size_t expect) {
    std::ifstream f(p, std::ios::binary);
    if (!f) { std::printf("FAIL: cannot open %s\n", p.c_str()); return false; }
    dst.resize(expect / 2);
    f.read(reinterpret_cast<char *>(dst.data()), static_cast<std::streamsize>(expect));
    if (static_cast<size_t>(f.gcount()) != expect) {
        std::printf("FAIL: %s has %lld bytes, expected %zu\n", p.c_str(),
                    static_cast<long long>(f.gcount()), expect);
        return false;
    }
    return true;
}

double cosine_f(const float *a, const float *b, size_t n) {
    double dot = 0, na = 0, nb = 0;
    for (size_t i = 0; i < n; ++i) {
        const double x = a[i], y = b[i];
        if (!std::isfinite(x) || !std::isfinite(y)) return std::nan("");
        dot += x * y; na += x * x; nb += y * y;
    }
    if (na <= 0 || nb <= 0) return std::nan("");
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

double cosine(const uint16_t *a, const uint16_t *b, size_t n) {
    double dot = 0, na = 0, nb = 0;
    for (size_t i = 0; i < n; ++i) {
        double x = h2f(a[i]), y = h2f(b[i]);
        if (!std::isfinite(x) || !std::isfinite(y)) return std::nan("");
        dot += x * y; na += x * x; nb += y * y;
    }
    if (na <= 0 || nb <= 0) return std::nan("");
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

} // namespace

int main(int argc, char **argv) {
    if (argc < 2) {
        std::printf("usage: %s <manifest> [--out-dir DIR] [--verify-golden DIR] [--iters N] [--integrity] [--die N] [--head WDIR --json OUT --img S --conf F --iou F]\n"
                    "       seg: [--seg NM --cls-sigmoid 0|1 --mask-thresh F --proto-golden FILE]\n",
                    argv[0]);
        return 2;
    }
    std::string out_dir = ".", golden_dir;
    int iters = 1;
    bool integrity = false;
    int die = 0;
    std::string head_dir, json_out;
    int img_size = 416;
    float conf = 0.25f, iou = 0.45f;
    int seg_masks = 0, cls_sigmoid = 1;
    bool head_npu = false, load_only = false;
    float mask_thresh = 0.5f;
    std::string proto_golden, head_from_golden;
    for (int i = 2; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--out-dir") && i + 1 < argc) out_dir = argv[++i];
        else if (!std::strcmp(argv[i], "--verify-golden") && i + 1 < argc) golden_dir = argv[++i];
        else if (!std::strcmp(argv[i], "--iters") && i + 1 < argc) iters = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--integrity")) integrity = true;
        else if (!std::strcmp(argv[i], "--die") && i + 1 < argc) die = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--head") && i + 1 < argc) head_dir = argv[++i];
        else if (!std::strcmp(argv[i], "--json") && i + 1 < argc) json_out = argv[++i];
        else if (!std::strcmp(argv[i], "--img") && i + 1 < argc) img_size = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--conf") && i + 1 < argc) conf = std::atof(argv[++i]);
        else if (!std::strcmp(argv[i], "--iou") && i + 1 < argc) iou = std::atof(argv[++i]);
        else if (!std::strcmp(argv[i], "--head-npu")) head_npu = true;
        else if (!std::strcmp(argv[i], "--load-only")) load_only = true;
        else if (!std::strcmp(argv[i], "--seg") && i + 1 < argc) seg_masks = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--cls-sigmoid") && i + 1 < argc) cls_sigmoid = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--mask-thresh") && i + 1 < argc) mask_thresh = std::atof(argv[++i]);
        else if (!std::strcmp(argv[i], "--proto-golden") && i + 1 < argc) proto_golden = argv[++i];
        else if (!std::strcmp(argv[i], "--head-from-golden") && i + 1 < argc) head_from_golden = argv[++i];
        else { std::printf("FAIL: unknown option %s\n", argv[i]); return 2; }
    }

    Manifest m = read_manifest(argv[1]);
    EswinDriver &drv = EswinDriver::instance();
    if (!drv.initialize()) { std::printf("SKIP: no NPU hardware\n"); return 2; }
    // Init ordering is mandatory: device count before set_device/load/prepare.
    if (drv.set_device(static_cast<uint16_t>(die)) != 0) {
        std::printf("FAIL: set_device(%d)\n", die); return 1;
    }

    const size_t in_bytes = static_cast<size_t>(m.in_C) * m.in_H * m.in_W * m.io_bytes;
    // The file on disk is always FP16; an INT8 surface is produced by quantizing it here.
    std::vector<uint16_t> raw;
    if (!read_file(m.input_path, raw,
                   static_cast<size_t>(m.in_C) * m.in_H * m.in_W * 2)) return 1;
    if (m.in_staged && m.in_atom <= 0) {
        std::printf("FAIL: in_staged 1 needs in_atom > 0 to say which layout the file is in\n");
        return 1;
    }
    if (m.in_atom > 0 && !m.in_staged) {
        if (m.in_C % m.in_atom) {
            std::printf("FAIL: in_atom %d does not divide C=%d\n", m.in_atom, m.in_C);
            return 1;
        }
        raw = to_atoms(raw, m.in_C, m.in_H, m.in_W, m.in_atom);
        std::printf("input staged NCHW -> contiguous atom-%d (file assumed NCHW)\n", m.in_atom);
    } else if (m.in_atom > 0) {
        std::printf("input taken as ALREADY staged atom-%d (no transform applied)\n", m.in_atom);
    } else {
        std::printf("input staged NCHW\n");
    }

    uint64_t in_fd = 0;
    if (drv.mem_alloc(&in_fd, (in_bytes + 4095) & ~4095ull, CacheMode::Cached,
                      die == 0 ? "mmz_nid_0_part_0" : "mmz_nid_1_part_0") != 0) {
        std::printf("FAIL: mem_alloc input\n"); return 1;
    }
    void *in_va = drv.mem_mmap(in_fd, (in_bytes + 4095) & ~4095ull, CacheMode::Cached);
    if (!in_va) { std::printf("FAIL: mem_mmap input\n"); return 1; }
    if (m.io_bytes == 1) {
        if (m.in_scale <= 0.0f) {
            std::printf("FAIL: io_bytes 1 needs in_scale > 0 (the table's int8_step)\n"); return 1;
        }
        int8_t *q = static_cast<int8_t *>(in_va);
        for (size_t i = 0; i < raw.size(); ++i) {
            float v = h2f(raw[i]) / m.in_scale;
            v = std::max(-127.0f, std::min(127.0f, std::round(v)));
            q[i] = static_cast<int8_t>(v);
        }
        std::printf("input quantized to INT8 (step %g)\n", m.in_scale);
    } else {
        std::memcpy(in_va, raw.data(), in_bytes);
    }
    drv.mem_flush_cache(in_fd);   // flush AFTER staging, BEFORE submit (§44 write-back)

    // Load and prepare EVERY loadable before submitting any. Submitting-then-unloading in a loop
    // makes only the first loadable produce output (the rest read back all-zero), independent of
    // order — measured 2026-11-24. Keeping them all resident across the submits avoids it.
    struct Live { const OutSpec *spec; uint64_t fd; void *va; uint32_t mid; DevBuf od;
                  uint64_t ifd = 0; void *iva = nullptr; size_t ibytes = 0; };
    std::vector<Live> live;
    int failures = 0;
    for (const auto &o : m.outs) {
        Live L{};
        L.spec = &o;
        if (!o.from.empty()) {
            // Chained loadables get their own input surface, filled from the source output after
            // the first pass. Allocated and prepared here so ALL loadables are resident before any
            // submit (§56.1).
            const OutSpec *src = nullptr;
            for (const auto &p : m.outs) if (p.name == o.from) src = &p;
            L.ibytes = src->bytes();
            const size_t asz = (L.ibytes + 4095) & ~4095ull;
            if (drv.mem_alloc(&L.ifd, asz, CacheMode::Cached,
                              die == 0 ? "mmz_nid_0_part_0" : "mmz_nid_1_part_0") != 0) {
                std::printf("FAIL: mem_alloc chain input %s\n", o.name.c_str()); ++failures; continue;
            }
            L.iva = drv.mem_mmap(L.ifd, asz, CacheMode::Cached);
            if (!L.iva) {
                std::printf("FAIL: mem_mmap chain input %s\n", o.name.c_str());
                ++failures; drv.mem_free(L.ifd); continue;
            }
            std::memset(L.iva, 0, asz);
            drv.mem_flush_cache(L.ifd);
        }
        if (drv.mem_alloc(&L.fd, kEntrySize, CacheMode::Cached,
                          die == 0 ? "mmz_nid_0_part_0" : "mmz_nid_1_part_0") != 0) {
            std::printf("FAIL: mem_alloc %s\n", o.name.c_str()); ++failures; continue;
        }
        L.va = drv.mem_mmap(L.fd, kEntrySize, CacheMode::Cached);
        if (!L.va) { std::printf("FAIL: mem_mmap %s\n", o.name.c_str()); ++failures; continue; }
        std::memset(L.va, 0, kEntrySize);
        drv.mem_flush_cache(L.fd);
        int rc = drv.load_model(&L.mid, o.path);
        if (rc != 0) {
            std::printf("FAIL: load %s rc=%d (%s)\n", o.path.c_str(), rc,
                        EswinDriver::decode_error(rc).c_str());
            ++failures; drv.mem_free(L.fd); continue;
        }
        DevBuf id = o.from.empty() ? DevBuf{in_fd, 0, in_bytes, 0}
                                   : DevBuf{L.ifd, 0, L.ibytes, 0};
        L.od = DevBuf{L.fd, 0, o.bytes(), 0};
        if (drv.prepare_dev_buf(&id) != 0 || drv.prepare_dev_buf(&L.od) != 0) {
            std::printf("FAIL: prepare %s\n", o.name.c_str());
            ++failures; drv.unload_model(L.mid); drv.mem_free(L.fd); continue;
        }
        live.push_back(L);
    }

    // --load-only isolates the LOAD gate from the submit path. The >416 failure is at load
    // (`dla_get_sram_address fail`), and a bad submit can wedge the driver globally, so probing
    // resolution by submitting would risk a reboot for information load alone already gives.
    if (load_only) {
        std::printf("load-only: %zu/%zu loadables loaded and prepared, %d failure(s)\n",
                    live.size(), m.outs.size(), failures);
        for (const auto &L : live) { drv.unload_model(L.mid); drv.mem_free(L.fd);
                                     if (L.ifd) drv.mem_free(L.ifd); }
        drv.mem_free(in_fd);
        std::printf("%s\n", failures ? "FAIL" : "PASS");
        return failures ? 1 : 0;
    }

    // One pass per dependency depth: file-fed loadables (depth 0) first, then each chained level.
    int max_depth = 0;
    for (const auto &L : live) max_depth = std::max(max_depth, L.spec->depth);
    for (int pass = 0; pass <= max_depth; ++pass) {
    for (const auto &L : live) {
        const OutSpec &o = *L.spec;
        if (o.depth != pass) continue;
        if (!o.from.empty()) {
            const Live *src = nullptr;
            for (const auto &S : live) if (S.spec->name == o.from) src = &S;
            if (!src) { std::printf("FAIL: chain %s source missing\n", o.name.c_str());
                        ++failures; continue; }
            const uint16_t *sp = static_cast<const uint16_t *>(src->va);
            const size_t n = src->spec->bytes() / 2;
            std::vector<uint16_t> v(sp, sp + n);
            // atom 0 = feed the source's plain NCHW straight through. The required input layout
            // depends on Ci, not just the kernel: a 3x3 s1 p1 conv wants atom-4 at Ci=64 but
            // plain NCHW at Ci=128/256/512 (FINDINGS §67).
            if (o.atom > 0) v = to_atoms(v, src->spec->C, src->spec->H, src->spec->W, o.atom);
            std::memcpy(L.iva, v.data(), L.ibytes);
            drv.mem_flush_cache(L.ifd);   // write-back before submit (HW-02)
            std::memset(L.va, 0, kEntrySize);
            drv.mem_flush_cache(L.fd);    // re-prime the output every submit (§57.1)
        }
        DevBuf id = o.from.empty() ? DevBuf{in_fd, 0, in_bytes, 0}
                                   : DevBuf{L.ifd, 0, L.ibytes, 0};
        NpuTask t;
        std::memset(&t, 0, sizeof(t));
        t.taskId = 1; t.modelId = L.mid;
        t.inputFdNum = 1; t.inputFd[0] = id;
        t.outputFdNum = 1; t.outputFd[0] = L.od;
        int rc = 0;
        const auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < iters; ++it) {
            std::memset(&t.sdkPrivate, 0, sizeof(t.sdkPrivate));
            t.state = 0;
            rc = drv.submit_task(&t, 1);
            if (rc != 0) {
                std::printf("FAIL: submit %s rc=%d (%s)\n", o.name.c_str(), rc,
                            EswinDriver::decode_error(rc).c_str());
                ++failures; break;
            }
        }
        if (rc != 0) continue;
        const double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        std::printf("  %-6s die%d %d submits %.3f ms total, %.4f ms/submit\n",
                    o.name.c_str(), die, iters, ms, ms / (iters > 0 ? iters : 1));
        // Host post-processing, applied in place BEFORE the dump, the golden check and any
        // downstream chain read this surface, so all three see the corrected tensor (§71.1).
        double post_ms = 0.0;
        if (o.post_scale != 0.0f) {
            uint16_t *q = static_cast<uint16_t *>(L.va);
            const size_t nn = o.bytes() / 2;
            const auto p0 = std::chrono::steady_clock::now();
#pragma omp parallel for schedule(static)
            for (size_t i = 0; i < nn; ++i) {
                float v = h2f(q[i]) * o.post_scale;
                if (o.post_silu) v = v / (1.0f + std::exp(-v));
                q[i] = f2h(v);
            }
            post_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - p0).count();
            drv.mem_flush_cache(L.fd);   // write-back the corrected lines (HW-02)
            std::printf("  %-6s host x%g%s %.4f ms\n", o.name.c_str(), o.post_scale,
                        o.post_silu ? "+SiLU" : "", post_ms);
        }
        // INT8 surfaces are dequantized into an FP16 view so the dump, the golden check and the
        // head all keep working on one representation (§79).
        std::vector<uint16_t> deq;
        if (o.io_bytes == 1) {
            const size_t ne = static_cast<size_t>(o.C) * o.H * o.W;
            const int8_t *q = static_cast<const int8_t *>(L.va);
            deq.resize(ne);
            const float sc = o.out_scale > 0.0f ? o.out_scale : 1.0f;
            for (size_t i = 0; i < ne; ++i) deq[i] = f2h(static_cast<float>(q[i]) * sc);
        }
        const uint16_t *p = o.io_bytes == 1 ? deq.data()
                                           : static_cast<const uint16_t *>(L.va);
        const size_t n = static_cast<size_t>(o.C) * o.H * o.W;
        bool any = false, finite = true;
        for (size_t i = 0; i < n; ++i) {
            float v = h2f(p[i]);
            if (!std::isfinite(v)) finite = false;
            if (v != 0.0f) any = true;
        }
        std::string dump = out_dir + "/" + o.name + ".bin";
        std::ofstream df(dump, std::ios::binary);
        if (!df) {
            std::printf("FAIL: cannot write %s (does --out-dir exist?)\n", dump.c_str());
            ++failures;
        } else {
            df.write(reinterpret_cast<const char *>(p), static_cast<std::streamsize>(n * 2));
            df.close();
        }
        if (!any || !finite) {
            std::printf("  %-6s %s  DEGENERATE (all_zero=%d finite=%d) -- refusing\n",
                        o.name.c_str(), dump.c_str(), (int)!any, (int)finite);
            ++failures;
        } else if (!golden_dir.empty()) {
            // Refuse to compare a dump against itself. If --out-dir and --verify-golden resolve to
            // the same file, the dump above has already overwritten the golden and the comparison
            // is vacuously exact. That silently produced several false "distance 0" results.
            const std::string gpath = golden_dir + "/" + o.name + ".bin";
            if (gpath == dump) {
                std::printf("FAIL: golden path == dump path (%s); use separate directories\n",
                            gpath.c_str());
                ++failures;
                continue;
            }
            std::vector<uint16_t> g;
            if (read_file(gpath, g, o.bytes())) {
                double c = cosine(p, g.data(), n);
                bool pass = std::isfinite(c) && (1.0 - c) <= 0.01;
                std::printf("  %-6s cos=%.10f distance=%.4e %s\n", o.name.c_str(), c,
                            std::isfinite(c) ? 1.0 - c : std::nan(""), pass ? "PASS" : "FAIL");
                if (!pass) ++failures;
            } else ++failures;
        } else {
            std::printf("  %-6s %s  %zu B  non-degenerate\n", o.name.c_str(), dump.c_str(),
                        o.bytes());
        }
    }
    }   // end depth-ordered submit passes
    // Optional host Detect head: run it on the maps we just produced and emit detections.
    if (!head_dir.empty()) {
        eswin::vision::HeadWeights hw;
        std::string herr;
        if (!hw.load(head_dir, &herr)) {
            std::printf("FAIL: head weights: %s\n", herr.c_str());
            ++failures;
        } else {
            eswin::vision::HeadConfig hc;
            hc.img = img_size;
            hc.conf_thresh = conf;
            hc.iou_thresh = iou;
            hc.num_masks = seg_masks;
            hc.mask_thresh = mask_thresh;
            // Whether the export already sigmoid'd the class scores differs per graph; applying
            // it twice squashes scores toward 0.5 and destroys ranking.
            hc.cls_sigmoid = cls_sigmoid != 0;
            // Trunk maps are the file-fed outputs, in manifest order; chained ones are not maps.
            std::vector<float> maps[3];
            int idx = 0;
            for (const auto &L : live) {
                if (!L.spec->from.empty() || idx >= 3) continue;
                const uint16_t *pp = static_cast<const uint16_t *>(L.va);
                const size_t nn = L.spec->bytes() / 2;
                maps[idx].resize(nn);
                for (size_t k = 0; k < nn; ++k) maps[idx][k] = h2f(pp[k]);
                ++idx;
            }
            // --head-npu: take the branch conv outputs from the chained loadables instead of
            // computing them on the P550. Names are cv2_i / cv3_i / cv4_i for scale i.
            eswin::vision::BranchInputs bi;
            std::vector<float> bstore[3][3];
            bool head_on_npu = false;
            if (head_npu) {
                head_on_npu = true;
                const char *pfx[3] = {"cv2", "cv3", "cv4"};
                for (int i = 0; i < 3 && head_on_npu; ++i) {
                    for (int b = 0; b < 3; ++b) {
                        if (b == 2 && seg_masks <= 0) continue;
                        char nm[32];
                        std::snprintf(nm, sizeof(nm), "%s_%d", pfx[b], i);
                        const Live *src = nullptr;
                        for (const auto &S : live) if (S.spec->name == nm) src = &S;
                        if (!src) {
                            std::printf("FAIL: --head-npu needs a chained output named %s\n", nm);
                            ++failures; head_on_npu = false; break;
                        }
                        const uint16_t *pp = static_cast<const uint16_t *>(src->va);
                        const size_t nn = src->spec->bytes() / 2;
                        bstore[i][b].resize(nn);
                        for (size_t k = 0; k < nn; ++k) bstore[i][b][k] = h2f(pp[k]);
                        const float *p = bstore[i][b].data();
                        if (b == 0) bi.box[i] = p; else if (b == 1) bi.cls[i] = p;
                        else bi.msk[i] = p;
                    }
                }
                if (head_on_npu) std::printf("  head convs taken from NPU chained loadables\n");
            }
            // Feed the head/proto from golden maps instead of the NPU's, to separate host-side
            // correctness from trunk FP16 error. Without this the two are confounded.
            if (!head_from_golden.empty()) {
                const char *nm3[3] = {"p3", "p4", "p5"};
                for (int k = 0; k < 3; ++k) {
                    std::vector<uint16_t> g;
                    const std::string path = head_from_golden + "/" + nm3[k] + ".bin";
                    if (!read_file(path, g, maps[k].size() * 2)) { ++failures; break; }
                    if (g.size() != maps[k].size()) {
                        std::printf("FAIL: %s golden size %zu != %zu\n", path.c_str(),
                                    g.size(), maps[k].size());
                        ++failures; break;
                    }
                    for (size_t j = 0; j < g.size(); ++j) maps[k][j] = h2f(g[j]);
                }
                std::printf("  head/proto fed from golden maps: %s\n", head_from_golden.c_str());
            }
            if (idx != 3) {
                std::printf("FAIL: --head needs exactly 3 feature maps, got %d\n", idx);
                ++failures;
            } else {
                std::vector<float> coeff;
                auto raw = eswin::vision::detect_head_raw(hw, hc, maps[0].data(),
                                                          maps[1].data(), maps[2].data(), &herr,
                                                          seg_masks > 0 ? &coeff : nullptr,
                                                          head_on_npu ? &bi : nullptr);
                if (raw.empty()) {
                    std::printf("FAIL: head: %s\n", herr.c_str());
                    ++failures;
                } else {
                    auto dets = eswin::vision::nms_from_raw(raw, hc);
                    std::printf("  head: %zu detections\n", dets.size());
                    std::vector<float> proto;
                    std::vector<eswin::vision::Mask> masks;
                    int ph = 0, pw = 0;
                    if (seg_masks > 0) {
                        const auto pr0 = std::chrono::steady_clock::now();
                        if (!eswin::vision::proto_forward(hw, hc, maps[0].data(), proto, &herr)) {
                            std::printf("FAIL: proto: %s\n", herr.c_str());
                            ++failures;
                        } else {
                            ph = pw = 2 * (img_size / 8);
                            std::printf("  proto: %zu floats [%d,%d,%d]  host %.4f ms\n",
                                        proto.size(), seg_masks, ph, pw,
                                        std::chrono::duration<double, std::milli>(
                                            std::chrono::steady_clock::now() - pr0).count());
                            if (!proto_golden.empty()) {
                                std::vector<uint16_t> g;
                                if (!read_file(proto_golden, g, proto.size() * 2)) ++failures;
                                else if (g.size() != proto.size()) {
                                    std::printf("FAIL: proto golden size %zu != %zu\n",
                                                g.size(), proto.size());
                                    ++failures;
                                } else {
                                    std::vector<float> gf(g.size());
                                    for (size_t k = 0; k < g.size(); ++k) gf[k] = h2f(g[k]);
                                    const double c = cosine_f(proto.data(), gf.data(), proto.size());
                                    // Gate on distance (1-cosine), the same currency the trunk
                                    // gates use. A flat 0.999 cosine bar would fail a proto that
                                    // merely inherits its FP16 input's error.
                                    const double dist = 1.0 - c;
                                    const bool ok = std::isfinite(c) && dist < 5e-3;
                                    std::printf("  proto vs golden: cosine %.7f distance %.3e  %s\n",
                                                c, dist, ok ? "PASS" : "FAIL");
                                    if (!ok) ++failures;
                                }
                            }
                            const size_t anchors = raw.size() / (4 + hc.num_classes);
                            const auto ma0 = std::chrono::steady_clock::now();
                            masks = eswin::vision::assemble_masks(proto, ph, pw, coeff,
                                                                  anchors, dets, hc);
                            std::printf("  masks: %zu  host %.4f ms\n", masks.size(),
                                        std::chrono::duration<double, std::milli>(
                                            std::chrono::steady_clock::now() - ma0).count());
                        }
                    }
                    if (!json_out.empty()) {
                        std::ofstream jf(json_out);
                        if (!jf) { std::printf("FAIL: cannot write %s\n", json_out.c_str()); ++failures; }
                        else {
                            jf << "[";
                            for (size_t i = 0; i < dets.size(); ++i) {
                                const auto &d = dets[i];
                                if (i) jf << ",";
                                jf << "{\"category_id\":" << d.cls
                                   << ",\"bbox\":[" << d.x1 << "," << d.y1 << ","
                                   << (d.x2 - d.x1) << "," << (d.y2 - d.y1) << "]"
                                   << ",\"score\":" << d.score;
                                if (i < masks.size()) {
                                    const auto &mk = masks[i];
                                    jf << ",\"segmentation\":{\"size\":[" << mk.h << "," << mk.w
                                       << "],\"counts\":[";
                                    for (size_t k = 0; k < mk.counts.size(); ++k) {
                                        if (k) jf << ",";
                                        jf << mk.counts[k];
                                    }
                                    jf << "]}";
                                }
                                jf << "}";
                            }
                            jf << "]\n";
                        }
                    }
                }
            }
        }
    }

    // Phase D gate integrity: a gate that cannot fail is worthless. Re-submit for determinism,
    // perturb the input to prove the comparison is sensitive, then restore and require the
    // baseline to reproduce exactly. Non-finite counts as movement, never as "no change".
    if (integrity && !live.empty()) {
        auto submit_all = [&]() {
            for (const auto &L : live) {
                // Re-prime and flush the output before every submit. The graph reads bytes between
                // the tensor end and the descriptor end (§45.3); after a perturbed run that tail
                // holds different values, which is why RESTORE was only ~0.99995 and varied run to
                // run. Flush AFTER priming, BEFORE submit — the vendor flush writes back (§44).
                std::memset(L.va, 0, kEntrySize);
                drv.mem_flush_cache(L.fd);
                DevBuf id{in_fd, 0, in_bytes, 0};
                NpuTask t;
                std::memset(&t, 0, sizeof(t));
                t.taskId = 1; t.modelId = L.mid;
                t.inputFdNum = 1; t.inputFd[0] = id;
                t.outputFdNum = 1; t.outputFd[0] = L.od;
                std::memset(&t.sdkPrivate, 0, sizeof(t.sdkPrivate));
                t.state = 0;
                if (drv.submit_task(&t, 1) != 0) return false;
            }
            return true;
        };
        std::vector<std::vector<uint16_t>> base;
        for (const auto &L : live) {
            const uint16_t *p = static_cast<const uint16_t *>(L.va);
            base.emplace_back(p, p + L.spec->bytes() / 2);
        }
        auto same_as_base = [&](const char *label, bool want_same) {
            bool ok = true;
            for (size_t i = 0; i < live.size(); ++i) {
                const uint16_t *p = static_cast<const uint16_t *>(live[i].va);
                const size_t n = base[i].size();
                bool identical = std::memcmp(p, base[i].data(), n * 2) == 0;
                bool moved = !identical;
                for (size_t k = 0; k < n && !moved; ++k)
                    if (!std::isfinite(h2f(p[k]))) moved = true;
                if (want_same ? !identical : !moved) {
                    double d = 0, x = 0, y = 0, mx = 0;
                    for (size_t k = 0; k < n; ++k) {
                        const double a = h2f(p[k]), b = h2f(base[i][k]);
                        d += a * b; x += a * a; y += b * b;
                        mx = std::max(mx, std::fabs(a - b));
                    }
                    const double c = (x > 0 && y > 0) ? d / (std::sqrt(x) * std::sqrt(y)) : 0.0;
                    std::printf("  INTEGRITY %s: %s unexpected (cos=%.10f max_abs=%.4f)\n",
                                label, live[i].spec->name.c_str(), c, mx);
                    ok = false;
                }
            }
            std::printf("  INTEGRITY %-11s %s\n", label, ok ? "OK" : "FAILED");
            return ok;
        };

        if (!submit_all() || !same_as_base("DETERMINISM", true)) ++failures;

        // Perturb a real span of the input (offset 0 is always read; a mid-buffer offset can land
        // in alignment padding where corruption is legitimately invisible).
        std::vector<uint16_t> saved(in_bytes / 2);
        std::memcpy(saved.data(), in_va, in_bytes);
        uint16_t *ip = static_cast<uint16_t *>(in_va);
        const size_t span = std::min<size_t>(in_bytes / 2, 512u * 1024u);
        for (size_t k = 0; k < span; ++k) ip[k] ^= 0xFF00u;
        drv.mem_flush_cache(in_fd);
        if (!submit_all() || !same_as_base("SENSITIVITY", false)) ++failures;

        std::memcpy(in_va, saved.data(), in_bytes);
        drv.mem_flush_cache(in_fd);
        if (!submit_all() || !same_as_base("RESTORE", true)) ++failures;
    }

    for (const auto &L : live) { drv.unload_model(L.mid); drv.mem_free(L.fd); }
    drv.mem_free(in_fd);
    std::printf("%s (%d failure(s))\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
