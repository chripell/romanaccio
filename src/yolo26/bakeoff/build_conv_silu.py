#!/usr/bin/env python3
"""Build Conv+SiLU probes at a given width, ablating real weights vs real input statistics.

FINDINGS §69 ruled out width: a bare 80-channel Conv is exact. §68 localised the failure to
`c31_s1` (Conv+SiLU, real weights, real post-SiLU input). Three differences remain, so this emits
the full 2x2 over (weights, input) with SiLU always present:

    rr  random weights, random input   -> isolates SiLU
    Rr  REAL weights,   random input   -> isolates weights
    rR  random weights, REAL input     -> isolates input statistics
    RR  REAL weights,   REAL input     -> control: must reproduce the c31_s1 failure

`make_chain.py --silu` cannot emit a *trailing* activation, hence this builder.

Usage (GPU box):
    python build_conv_silu.py --real c31_s1.onnx --real-in c31_s1_in.bin --C 80 --HW 26 --out-dir abl
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--real", type=Path, required=True, help="stage ONNX to take real weights from")
    p.add_argument("--real-in", type=Path, required=True)
    p.add_argument("--C", type=int, default=80)
    p.add_argument("--HW", type=int, default=26)
    p.add_argument("--out-dir", type=Path, default=Path("abl"))
    p.add_argument("--real-input", action="store_true",
                   help="feed the real stage input instead of N(0,1); with --conv-only and a "
                        "scale, the host-corrected output must match the ORIGINAL stage golden")
    p.add_argument("--conv-only", action="store_true",
                   help="emit Conv WITHOUT SiLU, so a host rescale can sit before the activation")
    p.add_argument("--scales", type=float, nargs="*", default=[],
                   help="also emit REAL-weight variants scaled by these factors (random input). "
                        "SiLU is nonlinear so each gets its OWN golden; we compare NPU-vs-ORT "
                        "error as a function of weight magnitude, not outputs across variants.")
    a = p.parse_args()
    import onnx
    from onnx import helper, numpy_helper, TensorProto
    import onnxruntime as ort

    m = onnx.load(str(a.real))
    conv = next(n for n in m.graph.node if n.op_type == "Conv")
    inits = {t.name: numpy_helper.to_array(t) for t in m.graph.initializer}
    rw = np.ascontiguousarray(inits[conv.input[1]], dtype=np.float32)
    rb = np.ascontiguousarray(inits[conv.input[2]], dtype=np.float32)
    assert rw.shape == (a.C, a.C, 3, 3), rw.shape

    rng = np.random.default_rng(11)
    qw = (rng.standard_normal(rw.shape) * 0.05).astype(np.float32)
    qb = (rng.standard_normal(a.C) * 0.05).astype(np.float32)
    real_x = np.fromfile(a.real_in, dtype=np.float16).reshape(1, a.C, a.HW, a.HW).astype(np.float32)
    rand_x = rng.standard_normal((1, a.C, a.HW, a.HW)).astype(np.float32)

    a.out_dir.mkdir(parents=True, exist_ok=True)
    so = ort.SessionOptions(); so.intra_op_num_threads = 4
    if a.conv_only:
        # Conv WITHOUT the activation, so a host rescale can sit between conv and SiLU (§71.1).
        variants = [(f"co{s:g}", (rw * s).astype(np.float32), (rb * s).astype(np.float32),
                     real_x if a.real_input else rand_x)
                    for s in (a.scales or [1.0])]
    else:
        variants = [("rr", qw, qb, rand_x), ("Rr", rw, rb, rand_x),
                    ("rR", qw, qb, real_x), ("RR", rw, rb, real_x)]
        for s in a.scales:
            # Bias scaled with the weights so the pre-activation shape is preserved, just smaller.
            variants.append((f"m{s:g}", (rw * s).astype(np.float32),
                             (rb * s).astype(np.float32), rand_x))
    for tag, w, b, x in variants:
        name = f"cs{a.C}_{tag}"
        nodes = [helper.make_node("Conv", ["x", "w", "b"], ["c"], kernel_shape=[3, 3],
                                  strides=[1, 1], pads=[1, 1, 1, 1])]
        if not a.conv_only:
            nodes += [helper.make_node("Sigmoid", ["c"], ["s"]),
                      helper.make_node("Mul", ["c", "s"], ["y"])]
        g = helper.make_graph(
            nodes,
            name,
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, a.C, a.HW, a.HW])],
            [helper.make_tensor_value_info("c" if a.conv_only else "y", TensorProto.FLOAT, [1, a.C, a.HW, a.HW])],
            initializer=[numpy_helper.from_array(w, name="w"),
                         numpy_helper.from_array(b, name="b")])
        mm = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
        mm.ir_version = 8
        onnx.checker.check_model(mm)
        onnx.save(mm, str(a.out_dir / f"{name}.onnx"))
        (a.out_dir / f"{name}_in.bin").write_bytes(x.astype(np.float16).tobytes())
        s = ort.InferenceSession(str(a.out_dir / f"{name}.onnx"), so,
                                 providers=["CPUExecutionProvider"])
        y = s.run(None, {"x": x})[0]
        (a.out_dir / f"{name}_gold.bin").write_bytes(y.astype(np.float16).tobytes())
        print(f"{name}: ops {'Conv' if a.conv_only else 'Conv+Sigmoid+Mul'}  out {y.shape}  "
              f"range [{y.min():.3f},{y.max():.3f}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
