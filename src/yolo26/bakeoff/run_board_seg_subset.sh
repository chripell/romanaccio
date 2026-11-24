#!/usr/bin/env bash
# Run the seg pipeline (NPU trunk + CPU head/proto/masks) over a prepared COCO subset.
#
# Same bins as run_board_subset.sh, so box and mask gates share identical inputs.
# Output: segdet/<image_id>.json with detections AND per-instance RLE masks at proto resolution.
#
# --cls-sigmoid 1 is required: the flag says whether the C++ applies sigmoid, and cv3 emits logits.
# Setting it to 0 produces "scores" above 1.0, which is the tell.
#
# Usage: ./run_board_seg_subset.sh <subset_dir> <manifest_template> <seg_weights_dir> [size] [die]
set -euo pipefail

SUB="${1:?subset dir}"
MANIFEST="${2:?manifest template}"
SEGW="${3:?seg weights dir}"
SIZE="${4:-416}"
DIE="${5:-0}"
CONF="${CONF:-0.001}"
IOU="${IOU:-0.65}"
NM="${NM:-32}"
BIN="${BIN:-./vision_session}"

mkdir -p segdet /tmp/_vs_seg_dumps
n=0
for f in "$SUB"/bins/*.bin; do
    id=$(basename "$f" .bin)
    sed "s|INPUT_BIN|$f|" "$MANIFEST" > /tmp/_vs_seg_manifest.txt
    LD_LIBRARY_PATH=. "$BIN" /tmp/_vs_seg_manifest.txt --out-dir /tmp/_vs_seg_dumps \
        --head "$SEGW" --seg "$NM" --cls-sigmoid 1 --json "segdet/$id.json" \
        --img "$SIZE" --die "$DIE" --conf "$CONF" --iou "$IOU" > /tmp/_vs_seg_run.log 2>&1 || {
            echo "FAIL on image $id:"; tail -5 /tmp/_vs_seg_run.log; exit 1; }
    n=$((n+1))
done
echo "processed $n images -> segdet/"
