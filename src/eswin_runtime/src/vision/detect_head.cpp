/**
 * @file detect_head.cpp
 * @brief Host YOLO Detect head implementation. See detect_head.hpp for the contract.
 */

#include "detect_head.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>

namespace eswin {
namespace vision {
namespace {

void fail(std::string *err, const std::string &m) { if (err) *err = m; }

// NCHW conv, stride 1, symmetric padding p = k/2. Bias optional. SiLU applied when asked.
//
// Loop order is co -> ci -> kh -> kw -> h -> w so the weight is a hoisted scalar and the innermost
// loop is contiguous in BOTH input and output, which the compiler can vectorise. The earlier
// co,h,w,ci,kh,kw order re-derived the bounds per element and strided the input; it cost 3.02 s per
// frame on the P550 (§56.4). Padding is handled by clamping the w range and skipping invalid rows
// once, not by a branch inside the inner loop. Output channels are independent, so they parallelise.
void conv(const float *in, int Ci, int H, int W, const HeadTensor &wt, const HeadTensor *bt,
          bool silu, std::vector<float> &out) {
    const int Co = wt.d0, k = wt.d2, p = k / 2;
    out.assign(static_cast<size_t>(Co) * H * W, 0.0f);
    const float *wp = wt.data.data();
    const float *bp = bt ? bt->data.data() : nullptr;
    const size_t plane = static_cast<size_t>(H) * W;

#pragma omp parallel for schedule(static)
    for (int co = 0; co < Co; ++co) {
        float *o = out.data() + static_cast<size_t>(co) * plane;
        const float b = bp ? bp[co] : 0.0f;
        for (size_t i = 0; i < plane; ++i) o[i] = b;
        for (int ci = 0; ci < Ci; ++ci) {
            const float *wci = wp + (static_cast<size_t>(co) * Ci + ci) * k * k;
            const float *inci = in + static_cast<size_t>(ci) * plane;
            for (int kh = 0; kh < k; ++kh) {
                const int hoff = kh - p;
                const int hlo = std::max(0, -hoff), hhi = std::min(H, H - hoff);
                for (int kw = 0; kw < k; ++kw) {
                    const float wv = wci[kh * k + kw];
                    const int woff = kw - p;
                    const int wlo = std::max(0, -woff), whi = std::min(W, W - woff);
                    if (wlo >= whi) continue;
                    for (int h = hlo; h < hhi; ++h) {
                        const float *src = inci + static_cast<size_t>(h + hoff) * W + woff;
                        float *dst = o + static_cast<size_t>(h) * W;
                        for (int w = wlo; w < whi; ++w) dst[w] += wv * src[w];
                    }
                }
            }
        }
        if (silu)
            for (size_t i = 0; i < plane; ++i) o[i] = o[i] / (1.0f + std::exp(-o[i]));
    }
}

float iou(const Detection &a, const Detection &b) {
    const float ix1 = std::max(a.x1, b.x1), iy1 = std::max(a.y1, b.y1);
    const float ix2 = std::min(a.x2, b.x2), iy2 = std::min(a.y2, b.y2);
    const float iw = std::max(0.0f, ix2 - ix1), ih = std::max(0.0f, iy2 - iy1);
    const float inter = iw * ih;
    const float ua = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter;
    return ua > 0 ? inter / ua : 0.0f;
}

} // namespace

bool HeadWeights::load(const std::string &dir, std::string *err) {
    std::ifstream bf(dir + "/head_weights.bin", std::ios::binary);
    if (!bf) { fail(err, "cannot open head_weights.bin"); return false; }
    bf.seekg(0, std::ios::end);
    const size_t bytes = static_cast<size_t>(bf.tellg());
    bf.seekg(0);
    blob_.resize(bytes / 4);
    bf.read(reinterpret_cast<char *>(blob_.data()), static_cast<std::streamsize>(bytes));
    if (static_cast<size_t>(bf.gcount()) != bytes) { fail(err, "short read on weights"); return false; }

    std::ifstream mf(dir + "/head_weights.txt");
    if (!mf) { fail(err, "cannot open head_weights.txt"); return false; }
    std::string line;
    while (std::getline(mf, line)) {
        if (line.empty()) continue;
        std::istringstream ss(line);
        std::string key;
        size_t off, n;
        int d0, d1, d2, d3;
        if (!(ss >> key >> off >> n >> d0 >> d1 >> d2 >> d3)) {
            fail(err, "bad manifest line: " + line); return false;
        }
        if (off + n > blob_.size()) { fail(err, "manifest range past blob: " + key); return false; }
        HeadTensor t;
        t.d0 = d0; t.d1 = d1; t.d2 = d2; t.d3 = d3;
        t.data.assign(blob_.begin() + off, blob_.begin() + off + n);
        tensors_.emplace_back(key, std::move(t));
    }
    if (tensors_.empty()) { fail(err, "no tensors in manifest"); return false; }
    return true;
}

const HeadTensor *HeadWeights::get(const std::string &key) const {
    for (const auto &kv : tensors_) if (kv.first == key) return &kv.second;
    return nullptr;
}

std::vector<float> detect_head_raw(const HeadWeights &w, const HeadConfig &cfg,
                                   const float *p3, const float *p4, const float *p5,
                                   std::string *err, std::vector<float> *coeff,
                                   const BranchInputs *npu) {
    const int S = cfg.img;
    const int strides[3] = {8, 16, 32};
    const float *maps[3] = {p3, p4, p5};
    const int Cin[3] = {64, 128, 256};
    const int nc = cfg.num_classes, rm = cfg.reg_max;
    const int box_ch = 4 * rm;

    size_t total = 0;
    for (int i = 0; i < 3; ++i) { const int s = S / strides[i]; total += static_cast<size_t>(s) * s; }
    std::vector<float> out(static_cast<size_t>(4 + nc) * total, 0.0f);
    const int nm = coeff ? cfg.num_masks : 0;
    if (nm > 0) coeff->assign(static_cast<size_t>(nm) * total, 0.0f);

    size_t anchor_base = 0;
    for (int i = 0; i < 3; ++i) {
        const int s = S / strides[i], stride = strides[i];
        char key[160];
        std::vector<float> b1, b2, box, c1, c2, cls;
        const bool use_npu = npu && npu->box[i] && npu->cls[i];
        // cv2: 3x3+SiLU, 3x3+SiLU, 1x1  -> 4*reg_max channels
        for (int stage = 0; !use_npu && stage < 3; ++stage) {
            std::snprintf(key, sizeof(key), "/model.22/cv2.%d/cv2.%d.%d/%s|w", i, i, stage,
                          stage < 2 ? "conv/Conv" : "Conv");
            const HeadTensor *wt = w.get(key);
            std::snprintf(key, sizeof(key), "/model.22/cv2.%d/cv2.%d.%d/%s|b", i, i, stage,
                          stage < 2 ? "conv/Conv" : "Conv");
            const HeadTensor *bt = w.get(key);
            if (!wt) { fail(err, std::string("missing head weight ") + key); return {}; }
            const float *src = stage == 0 ? maps[i] : (stage == 1 ? b1.data() : b2.data());
            const int ci = stage == 0 ? Cin[i] : box_ch;
            conv(src, ci, s, s, *wt, bt, stage < 2, stage == 0 ? b1 : (stage == 1 ? b2 : box));
        }
        // cv3: same shape pattern -> nc channels
        for (int stage = 0; !use_npu && stage < 3; ++stage) {
            std::snprintf(key, sizeof(key), "/model.22/cv3.%d/cv3.%d.%d/%s|w", i, i, stage,
                          stage < 2 ? "conv/Conv" : "Conv");
            const HeadTensor *wt = w.get(key);
            std::snprintf(key, sizeof(key), "/model.22/cv3.%d/cv3.%d.%d/%s|b", i, i, stage,
                          stage < 2 ? "conv/Conv" : "Conv");
            const HeadTensor *bt = w.get(key);
            if (!wt) { fail(err, std::string("missing head weight ") + key); return {}; }
            const float *src = stage == 0 ? maps[i] : (stage == 1 ? c1.data() : c2.data());
            const int ci = stage == 0 ? Cin[i] : nc;
            conv(src, ci, s, s, *wt, bt, stage < 2, stage == 0 ? c1 : (stage == 1 ? c2 : cls));
        }

        // cv4: mask coefficients. Identical 3-conv shape to cv3, so the same loop with nc -> nm.
        std::vector<float> m1, m2, msk;
        if (nm > 0 && !use_npu) {
            for (int stage = 0; stage < 3; ++stage) {
                std::snprintf(key, sizeof(key), "/model.22/cv4.%d/cv4.%d.%d/%s|w", i, i, stage,
                              stage < 2 ? "conv/Conv" : "Conv");
                const HeadTensor *wt = w.get(key);
                std::snprintf(key, sizeof(key), "/model.22/cv4.%d/cv4.%d.%d/%s|b", i, i, stage,
                              stage < 2 ? "conv/Conv" : "Conv");
                const HeadTensor *bt = w.get(key);
                if (!wt) { fail(err, std::string("missing head weight ") + key); return {}; }
                const float *src = stage == 0 ? maps[i] : (stage == 1 ? m1.data() : m2.data());
                const int ci = stage == 0 ? Cin[i] : nm;
                conv(src, ci, s, s, *wt, bt, stage < 2, stage == 0 ? m1 : (stage == 1 ? m2 : msk));
            }
        }

        const float *boxp = use_npu ? npu->box[i] : box.data();
        const float *clsp = use_npu ? npu->cls[i] : cls.data();
        const float *mskp = use_npu ? npu->msk[i] : msk.data();
        if (nm > 0 && !mskp) { fail(err, "mask coefficients requested but not supplied"); return {}; }
        const size_t A = static_cast<size_t>(s) * s;
        for (size_t a = 0; a < A; ++a) {
            const int gy = static_cast<int>(a) / s, gx = static_cast<int>(a) % s;
            // DFL: softmax over reg_max bins, then expectation with arange(reg_max)
            float dist[4];
            for (int e = 0; e < 4; ++e) {
                const float *src = boxp + static_cast<size_t>(e) * rm * A + a;
                float mx = -INFINITY;
                for (int r = 0; r < rm; ++r) mx = std::max(mx, src[static_cast<size_t>(r) * A]);
                float sum = 0, acc = 0;
                for (int r = 0; r < rm; ++r) {
                    const float ex = std::exp(src[static_cast<size_t>(r) * A] - mx);
                    sum += ex; acc += ex * static_cast<float>(r);
                }
                dist[e] = sum > 0 ? acc / sum : 0.0f;
            }
            const float cx = (static_cast<float>(gx) + 0.5f) * stride;
            const float cy = (static_cast<float>(gy) + 0.5f) * stride;
            const float x1 = cx - dist[0] * stride, y1 = cy - dist[1] * stride;
            const float x2 = cx + dist[2] * stride, y2 = cy + dist[3] * stride;
            const size_t o = anchor_base + a;
            out[0 * total + o] = (x1 + x2) * 0.5f;
            out[1 * total + o] = (y1 + y2) * 0.5f;
            out[2 * total + o] = x2 - x1;
            out[3 * total + o] = y2 - y1;
            for (int c = 0; c < nc; ++c) {
                float v = clsp[static_cast<size_t>(c) * A + a];
                if (cfg.cls_sigmoid) v = 1.0f / (1.0f + std::exp(-v));
                out[static_cast<size_t>(4 + c) * total + o] = v;
            }
            for (int k = 0; k < nm; ++k)
                (*coeff)[static_cast<size_t>(k) * total + o] = mskp[static_cast<size_t>(k) * A + a];
        }
        anchor_base += A;
    }
    return out;
}

std::vector<Detection> nms_from_raw(const std::vector<float> &raw, const HeadConfig &cfg) {
    if (raw.empty()) return {};
    const int nc = cfg.num_classes;
    const size_t total = raw.size() / static_cast<size_t>(4 + nc);
    std::vector<Detection> cand;
    for (size_t a = 0; a < total; ++a) {
        int best = -1; float bs = cfg.conf_thresh;
        for (int c = 0; c < nc; ++c) {
            const float v = raw[static_cast<size_t>(4 + c) * total + a];
            if (v > bs) { bs = v; best = c; }
        }
        if (best < 0) continue;
        const float cx = raw[0 * total + a], cy = raw[1 * total + a];
        const float bw = raw[2 * total + a], bh = raw[3 * total + a];
        Detection d;
        d.x1 = cx - bw * 0.5f; d.y1 = cy - bh * 0.5f;
        d.x2 = cx + bw * 0.5f; d.y2 = cy + bh * 0.5f;
        d.score = bs; d.cls = best; d.anchor = a;
        cand.push_back(d);
    }
    std::sort(cand.begin(), cand.end(),
              [](const Detection &a, const Detection &b) { return a.score > b.score; });
    std::vector<Detection> keep;
    std::vector<bool> suppressed(cand.size(), false);
    for (size_t i = 0; i < cand.size(); ++i) {
        if (suppressed[i]) continue;
        keep.push_back(cand[i]);
        for (size_t j = i + 1; j < cand.size(); ++j) {
            if (suppressed[j] || cand[j].cls != cand[i].cls) continue;
            if (iou(cand[i], cand[j]) > cfg.iou_thresh) suppressed[j] = true;
        }
    }
    return keep;
}

std::vector<Detection> detect_head(const HeadWeights &w, const HeadConfig &cfg,
                                   const float *p3, const float *p4, const float *p5,
                                   std::string *err) {
    return nms_from_raw(detect_head_raw(w, cfg, p3, p4, p5, err), cfg);
}

bool proto_forward(const HeadWeights &w, const HeadConfig &cfg, const float *p3,
                   std::vector<float> &out, std::string *err) {
    const int s = cfg.img / 8;
    auto need = [&](const std::string &k) -> const HeadTensor * {
        const HeadTensor *t = w.get(k);
        if (!t) fail(err, "missing proto weight " + k);
        return t;
    };
    const HeadTensor *w1 = need("/model.22/proto/cv1/conv/Conv|w");
    const HeadTensor *b1 = w.get("/model.22/proto/cv1/conv/Conv|b");
    const HeadTensor *wu = need("/model.22/proto/upsample/upsample_as_conv1x1|w");
    const HeadTensor *bu = w.get("/model.22/proto/upsample/upsample_as_conv1x1|b");
    const HeadTensor *w2 = need("/model.22/proto/cv2/conv/Conv|w");
    const HeadTensor *b2 = w.get("/model.22/proto/cv2/conv/Conv|b");
    const HeadTensor *w3 = need("/model.22/proto/cv3/conv/Conv|w");
    const HeadTensor *b3 = w.get("/model.22/proto/cv3/conv/Conv|b");
    if (!w1 || !wu || !w2 || !w3) return false;

    std::vector<float> a, u, shuf, b;
    conv(p3, w1->d1, s, s, *w1, b1, true, a);
    conv(a.data(), wu->d1, s, s, *wu, bu, false, u);   // 4*Cout channels, no activation

    // depth-to-space: out[co, 2h+kh, 2w+kw] = u[co*4 + kh*2 + kw, h, w]
    const int C = wu->d0 / 4, H2 = 2 * s, W2 = 2 * s;
    shuf.assign(static_cast<size_t>(C) * H2 * W2, 0.0f);
#pragma omp parallel for schedule(static)
    for (int co = 0; co < C; ++co) {
        for (int h = 0; h < s; ++h) {
            for (int ww = 0; ww < s; ++ww) {
                for (int kh = 0; kh < 2; ++kh) {
                    for (int kw = 0; kw < 2; ++kw) {
                        shuf[(static_cast<size_t>(co) * H2 + 2 * h + kh) * W2 + 2 * ww + kw] =
                            u[(static_cast<size_t>(co * 4 + kh * 2 + kw) * s + h) * s + ww];
                    }
                }
            }
        }
    }
    conv(shuf.data(), w2->d1, H2, W2, *w2, b2, true, b);
    conv(b.data(), w3->d1, H2, W2, *w3, b3, true, out);
    return true;
}

std::vector<Mask> assemble_masks(const std::vector<float> &proto, int ph, int pw,
                                 const std::vector<float> &coeff, size_t anchors,
                                 const std::vector<Detection> &dets, const HeadConfig &cfg) {
    const int nm = cfg.num_masks;
    const size_t plane = static_cast<size_t>(ph) * pw;
    std::vector<Mask> out;
    if (nm <= 0 || proto.size() != static_cast<size_t>(nm) * plane) return out;
    const float scale = static_cast<float>(ph) / static_cast<float>(cfg.img);
    std::vector<float> m(plane);
    std::vector<uint8_t> bin(plane);
    for (const auto &d : dets) {
        if (d.anchor >= anchors) continue;
        const float *c = coeff.data() + d.anchor;      // stride `anchors` between mask channels
        std::fill(m.begin(), m.end(), 0.0f);
        for (int k = 0; k < nm; ++k) {
            const float ck = c[static_cast<size_t>(k) * anchors];
            const float *pk = proto.data() + static_cast<size_t>(k) * plane;
            for (size_t i = 0; i < plane; ++i) m[i] += ck * pk[i];
        }
        // Crop to the box in proto coordinates. Everything outside is background, exactly as
        // Ultralytics' crop_mask does; without it an instance's mask bleeds across the frame.
        const float bx1 = d.x1 * scale, by1 = d.y1 * scale;
        const float bx2 = d.x2 * scale, by2 = d.y2 * scale;
        Mask mk; mk.w = pw; mk.h = ph;
        for (int y = 0; y < ph; ++y) {
            for (int x = 0; x < pw; ++x) {
                const size_t i = static_cast<size_t>(y) * pw + x;
                const bool inside = (x + 0.5f) >= bx1 && (x + 0.5f) < bx2 &&
                                    (y + 0.5f) >= by1 && (y + 0.5f) < by2;
                const float v = inside ? 1.0f / (1.0f + std::exp(-m[i])) : 0.0f;
                bin[i] = v > cfg.mask_thresh ? 1 : 0;
            }
        }
        // COCO uncompressed RLE: column-major runs, first run counts zeros (may be 0).
        int run = 0; uint8_t cur = 0;
        for (int x = 0; x < pw; ++x) {
            for (int y = 0; y < ph; ++y) {
                const uint8_t v = bin[static_cast<size_t>(y) * pw + x];
                if (v == cur) { ++run; }
                else { mk.counts.push_back(run); run = 1; cur = v; }
            }
        }
        mk.counts.push_back(run);
        out.push_back(std::move(mk));
    }
    return out;
}

} // namespace vision
} // namespace eswin
