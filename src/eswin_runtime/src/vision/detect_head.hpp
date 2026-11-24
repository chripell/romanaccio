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
 *
 * Segmentation adds the cv4 mask-coefficient branches, the proto branch, and mask assembly. The
 * proto's learned ConvTranspose runs as the exact equivalent 1x1 conv + depth-to-space reorder.
 * Fed golden feature maps the proto matches the FP32 reference at distance 3.4e-08 and every mask
 * at IoU 1.0000; fed NPU maps the distance is 1.6e-03, i.e. inherited trunk error — FINDINGS §63.
 *
 * `cls_sigmoid` means "the C++ should apply sigmoid", NOT "the graph already did". cv3 emits
 * logits, so it must be true for these exports; setting it false yields scores above 1.0.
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
    size_t anchor = 0;      // index into the flattened anchor axis; needed to fetch mask coefficients
};

// Binary mask at proto resolution, COCO **uncompressed** RLE, column-major (Fortran) order,
// starting with a run of zeros. Kept at proto resolution on purpose: the letterbox undo happens
// once, in Python, for both the board and the reference, so neither side resamples twice.
struct Mask {
    int w = 0, h = 0;
    std::vector<int> counts;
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
    int num_masks = 0;        // >0 enables the cv4 mask-coefficient branches (seg)
    float mask_thresh = 0.5f;
};

// Feature maps are NCHW float32: P3 [1,64,S/8,S/8], P4 [1,128,S/16,S/16], P5 [1,256,S/32,S/32].
// Returns NMS-filtered detections in input-image pixel coordinates.
std::vector<Detection> detect_head(const HeadWeights &w, const HeadConfig &cfg,
                                   const float *p3, const float *p4, const float *p5,
                                   std::string *err = nullptr);

// NMS over an already-computed raw output. Prefer this when the raw pass is already available —
// calling detect_head() after detect_head_raw() recomputes the whole head.
std::vector<Detection> nms_from_raw(const std::vector<float> &raw, const HeadConfig &cfg);

// Precomputed head-branch conv outputs, one per scale, plain NCHW float32. When supplied, the
// host skips the convs entirely and only does DFL decode + sigmoid + NMS — the cheap part. This is
// what lets the branch convs run on the NPU (FINDINGS §65 removed the reason they could not).
//   box[i]: [4*reg_max, S/stride, S/stride]   cls[i]: [num_classes, ...]   msk[i]: [num_masks, ...]
struct BranchInputs {
    const float *box[3] = {nullptr, nullptr, nullptr};
    const float *cls[3] = {nullptr, nullptr, nullptr};
    const float *msk[3] = {nullptr, nullptr, nullptr};
};

// Raw [1, 4+num_classes, anchors] output, for numeric comparison against the ONNX head.
// Layout matches the ONNX graph: boxes first (x,y,w,h in pixels), then class scores.
// When cfg.num_masks > 0 and coeff != nullptr, also fills [num_masks, anchors] mask coefficients
// (linear, no sigmoid — the graph does not apply one to them).
std::vector<float> detect_head_raw(const HeadWeights &w, const HeadConfig &cfg,
                                   const float *p3, const float *p4, const float *p5,
                                   std::string *err = nullptr,
                                   std::vector<float> *coeff = nullptr,
                                   const BranchInputs *npu = nullptr);

// Seg proto branch on the CPU: cv1 3x3+SiLU -> upsample -> cv2 3x3+SiLU -> cv3 1x1+SiLU.
// The learned ConvTranspose(k2,s2,p0) is executed as the exact equivalent 1x1 conv to 4*Cout
// followed by a depth-to-space reorder (see bakeoff/export_seg_weights.py). Output is
// [num_masks, 2*(img/8), 2*(img/8)] NCHW float32.
bool proto_forward(const HeadWeights &w, const HeadConfig &cfg, const float *p3,
                   std::vector<float> &out, std::string *err = nullptr);

// coeff is [num_masks, anchors]; proto is [num_masks, ph, pw]. For each detection, forms
// sigmoid(sum_k coeff[k,a] * proto[k]) and zeroes everything outside its box (in proto coords),
// then thresholds and RLE-encodes. Detections must carry the anchor index from nms_from_raw().
std::vector<Mask> assemble_masks(const std::vector<float> &proto, int ph, int pw,
                                 const std::vector<float> &coeff, size_t anchors,
                                 const std::vector<Detection> &dets, const HeadConfig &cfg);

} // namespace vision
} // namespace eswin
