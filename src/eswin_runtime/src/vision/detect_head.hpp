/**
 * @file detect_head.hpp
 * @brief Host-side YOLO Detect head: the part EsAAC cannot compile (FINDINGS §53.2).
 *
 * The NPU runs the backbone/neck as three single-output loadables; this runs the head on the P550.
 * Dependency-free (no ONNX runtime on the board). Weights come from
 * `bakeoff/export_head_weights.py` as a flat float32 blob plus a text manifest.
 *
 * Verified target: `head(NPU feature maps)` matches the FP32 full model at cosine 0.99991858
 * (distance 8.1e-05) — FINDINGS §56.3.
 */

#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace eswin {
namespace vision {

struct Detection {
    float x1 = 0, y1 = 0, x2 = 0, y2 = 0;
    float score = 0;
    int cls = -1;
};

struct HeadTensor {
    std::vector<float> data;
    int d0 = 1, d1 = 1, d2 = 1, d3 = 1;
    size_t numel() const { return data.size(); }
};

class HeadWeights {
public:
    // dir must contain head_weights.bin and head_weights.txt
    bool load(const std::string &dir, std::string *err = nullptr);
    const HeadTensor *get(const std::string &key) const;
    bool empty() const { return tensors_.empty(); }

private:
    std::vector<float> blob_;
    std::vector<std::pair<std::string, HeadTensor>> tensors_;
};

struct HeadConfig {
    int img = 416;          // network input size (square)
    int reg_max = 16;       // DFL bins
    int num_classes = 80;
    float conf_thresh = 0.25f;
    float iou_thresh = 0.45f;
    bool cls_sigmoid = true;  // ONNX export may already apply it; validated numerically
};

// Feature maps are NCHW float32: P3 [1,64,S/8,S/8], P4 [1,128,S/16,S/16], P5 [1,256,S/32,S/32].
// Returns NMS-filtered detections in input-image pixel coordinates.
std::vector<Detection> detect_head(const HeadWeights &w, const HeadConfig &cfg,
                                   const float *p3, const float *p4, const float *p5,
                                   std::string *err = nullptr);

// NMS over an already-computed raw output. Prefer this when the raw pass is already available —
// calling detect_head() after detect_head_raw() recomputes the whole head.
std::vector<Detection> nms_from_raw(const std::vector<float> &raw, const HeadConfig &cfg);

// Raw [1, 4+num_classes, anchors] output, for numeric comparison against the ONNX head.
// Layout matches the ONNX graph: boxes first (x,y,w,h in pixels), then class scores.
std::vector<float> detect_head_raw(const HeadWeights &w, const HeadConfig &cfg,
                                   const float *p3, const float *p4, const float *p5,
                                   std::string *err = nullptr);

} // namespace vision
} // namespace eswin
