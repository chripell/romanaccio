#!/usr/bin/env bash
# Run the board pipeline (NPU trunk + CPU head) over a prepared COCO subset, one JSON per image.
#
# Inputs come from prep_coco_subset.py: bins/<image_id>.bin are FP16 NCHW letterboxed tensors.
# Output: det/<image_id>.json in COCO detection form, with 0-based class indices (the scorer maps
# them to real COCO category ids via subset.json's class_to_category).
#
# Usage: ./run_board_subset.sh <subset_dir> <manifest_template> <head_weights_dir> [size] [die]
# CONF/IOU env override the NMS thresholds. mAP needs a LOW conf (default 0.001) so the
# precision-recall curve is not truncated; the 0.25 default is for display, not scoring.
#   manifest_template must reference INPUT_BIN as the input path; it is substituted per image.
set -euo pipefail

SUB="${1:?subset dir}"
MANIFEST="${2:?manifest template}"
HEADW="${3:?head weights dir}"
SIZE="${4:-416}"
DIE="${5:-0}"
CONF="${CONF:-0.001}"
IOU="${IOU:-0.65}"
BIN="${BIN:-./vision_session}"

mkdir -p det
n=0
for f in "$SUB"/bins/*.bin; do
    id=$(basename "$f" .bin)
    sed "s|INPUT_BIN|$f|" "$MANIFEST" > /tmp/_vs_manifest.txt
    LD_LIBRARY_PATH=. "$BIN" /tmp/_vs_manifest.txt --out-dir /tmp/_vs_dumps \
        --head "$HEADW" --json "det/$id.json" --img "$SIZE" --die "$DIE" \
        --conf "$CONF" --iou "$IOU" > /tmp/_vs_run.log 2>&1 || {
            echo "FAIL on image $id:"; tail -5 /tmp/_vs_run.log; exit 1; }
    n=$((n+1))
done
echo "processed $n images -> det/"
