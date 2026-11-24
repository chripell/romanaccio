/**
 * @file vision_head_check.cpp
 * @brief Validate the host C++ Detect head against the ONNX head, on real NPU feature maps.
 *
 * Reads FP16 NCHW feature-map dumps (as produced by vision_session), runs the C++ head, and
 * compares the raw [1,4+nc,anchors] output against a golden produced by the ONNX head under
 * onnxruntime. Also reports NMS detections so box-level behaviour is visible, not just cosine.
 *
 * Build: make BUILD_DIR=build_host build_host/vision_head_check
 * Run:   ./vision_head_check <weights_dir> <p3.bin> <p4.bin> <p5.bin> <golden_raw.bin> [img]
 */

#include "../src/vision/detect_head.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

using namespace eswin::vision;

namespace {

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

bool read_fp16(const char *p, size_t n, std::vector<float> &out) {
    std::ifstream f(p, std::ios::binary);
    if (!f) { std::printf("FAIL: cannot open %s\n", p); return false; }
    std::vector<uint16_t> tmp(n);
    f.read(reinterpret_cast<char *>(tmp.data()), static_cast<std::streamsize>(n * 2));
    if (static_cast<size_t>(f.gcount()) != n * 2) {
        std::printf("FAIL: %s short read (%lld of %zu)\n", p,
                    static_cast<long long>(f.gcount()), n * 2);
        return false;
    }
    out.resize(n);
    for (size_t i = 0; i < n; ++i) out[i] = h2f(tmp[i]);
    return true;
}

bool read_fp32(const char *p, std::vector<float> &out) {
    std::ifstream f(p, std::ios::binary);
    if (!f) { std::printf("FAIL: cannot open %s\n", p); return false; }
    f.seekg(0, std::ios::end);
    const size_t bytes = static_cast<size_t>(f.tellg());
    f.seekg(0);
    out.resize(bytes / 4);
    f.read(reinterpret_cast<char *>(out.data()), static_cast<std::streamsize>(bytes));
    return static_cast<size_t>(f.gcount()) == bytes;
}

} // namespace

int main(int argc, char **argv) {
    if (argc < 6) {
        std::printf("usage: %s <weights_dir> <p3.bin> <p4.bin> <p5.bin> <golden_raw.bin> [img]\n",
                    argv[0]);
        return 2;
    }
    HeadConfig cfg;
    if (argc > 6) cfg.img = std::atoi(argv[6]);
    const int S = cfg.img;

    HeadWeights w;
    std::string err;
    if (!w.load(argv[1], &err)) { std::printf("FAIL: weights: %s\n", err.c_str()); return 1; }

    std::vector<float> p3, p4, p5;
    if (!read_fp16(argv[2], static_cast<size_t>(64) * (S / 8) * (S / 8), p3)) return 1;
    if (!read_fp16(argv[3], static_cast<size_t>(128) * (S / 16) * (S / 16), p4)) return 1;
    if (!read_fp16(argv[4], static_cast<size_t>(256) * (S / 32) * (S / 32), p5)) return 1;

    std::vector<float> raw = detect_head_raw(w, cfg, p3.data(), p4.data(), p5.data(), &err);
    if (raw.empty()) { std::printf("FAIL: head: %s\n", err.c_str()); return 1; }

    std::vector<float> gold;
    if (!read_fp32(argv[5], gold)) return 1;
    if (gold.size() != raw.size()) {
        std::printf("FAIL: raw size %zu vs golden %zu\n", raw.size(), gold.size());
        return 1;
    }
    double dot = 0, na = 0, nb = 0, maxabs = 0;
    bool finite = true;
    for (size_t i = 0; i < raw.size(); ++i) {
        if (!std::isfinite(raw[i])) finite = false;
        dot += static_cast<double>(raw[i]) * gold[i];
        na += static_cast<double>(raw[i]) * raw[i];
        nb += static_cast<double>(gold[i]) * gold[i];
        maxabs = std::max(maxabs, std::fabs(static_cast<double>(raw[i]) - gold[i]));
    }
    const double cosv = (na > 0 && nb > 0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 0.0;
    std::printf("raw elements=%zu finite=%d cosine=%.10f distance=%.4e max_abs=%.4f\n",
                raw.size(), (int)finite, cosv, 1.0 - cosv, maxabs);

    // A single cosine is dominated by the box channels (values ~100) over class scores (~0-1),
    // so a wrong class branch can hide inside a 1.0 overall cosine. Score the sections separately.
    const size_t total = raw.size() / static_cast<size_t>(4 + cfg.num_classes);
    auto section = [&](size_t r0, size_t r1, const char *label) {
        double d = 0, x = 0, y = 0, mx = 0;
        for (size_t r = r0; r < r1; ++r)
            for (size_t a = 0; a < total; ++a) {
                const size_t i = r * total + a;
                d += static_cast<double>(raw[i]) * gold[i];
                x += static_cast<double>(raw[i]) * raw[i];
                y += static_cast<double>(gold[i]) * gold[i];
                mx = std::max(mx, std::fabs(static_cast<double>(raw[i]) - gold[i]));
            }
        const double c = (x > 0 && y > 0) ? d / (std::sqrt(x) * std::sqrt(y)) : 0.0;
        std::printf("  %-5s cosine=%.10f distance=%.4e max_abs=%.4f\n", label, c, 1.0 - c, mx);
        return c;
    };
    const double cbox = section(0, 4, "box");
    const double ccls = section(4, static_cast<size_t>(4 + cfg.num_classes), "cls");
    std::ofstream rd("head_cpp_raw.bin", std::ios::binary);
    rd.write(reinterpret_cast<const char *>(raw.data()),
             static_cast<std::streamsize>(raw.size() * 4));
    rd.close();

    auto dets = nms_from_raw(raw, cfg);
    std::printf("detections after NMS (conf>%.2f iou>%.2f): %zu\n", cfg.conf_thresh,
                cfg.iou_thresh, dets.size());
    for (size_t i = 0; i < dets.size() && i < 8; ++i)
        std::printf("  cls=%2d score=%.4f box=[%.1f %.1f %.1f %.1f]\n", dets[i].cls,
                    dets[i].score, dets[i].x1, dets[i].y1, dets[i].x2, dets[i].y2);

    const bool pass = finite && (1.0 - cbox) <= 0.01 && (1.0 - ccls) <= 0.01;
    std::printf("%s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
