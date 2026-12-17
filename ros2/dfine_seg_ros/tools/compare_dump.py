#!/usr/bin/env python3
"""Compare two tensor dumps of the same raw frame, bit for bit.

  python3 compare_dump.py DUMP REFERENCE

DUMP comes from the node (dump_dir) or dfine_seg_cam (--dump). REFERENCE is another such dump (every
file present in both is compared byte for byte), or a cam_trt --dump: rgb.u8 [3, H, W],
input.f32 [3, H, W], labels.u8 [H, W], probs.f32 [C, h, w], checked against the dump's
input.f32, labels.u8, probs.f32 and its message layouts rgb_hwc.u8 [H, W, 3] and
probs_hwc.f32 [h, w, C] (probs at 1/4 of the input size, as D-FINE-seg sem_seg exports them).
Exit code 1 if anything differs.
"""

import os
import sys

import numpy as np


def load(d, name, dtype):
    return np.fromfile(os.path.join(d, name), dtype)


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    dump, ref = sys.argv[1:3]
    ok = True

    def check(name, a, b):
        nonlocal ok
        same = a.shape == b.shape and np.array_equal(a, b)
        ok &= same
        if same:
            extra = ""
        elif a.shape != b.shape:
            extra = f" (sizes {a.shape} vs {b.shape})"
        else:
            extra = f" ({np.count_nonzero(a != b)} values, max abs diff {np.abs(a.astype(np.float64) - b).max():.3g})"
        print(f"{name:34s} {'bit-identical' if same else 'DIFFERENT'}{extra}")

    if os.path.exists(os.path.join(ref, "rgb.u8")):  # cam_trt's layouts
        inp = load(ref, "input.f32", np.float32)
        hw = inp.size // 3
        check("engine input [3, H, W] float", load(dump, "input.f32", np.float32), inp)
        check(
            "labels [H, W] uint8",
            load(dump, "labels.u8", np.uint8),
            load(ref, "labels.u8", np.uint8),
        )
        rgb = load(ref, "rgb.u8", np.uint8).reshape(3, hw).T.ravel()
        check("network image [H, W, 3] uint8", load(dump, "rgb_hwc.u8", np.uint8), rgb)
        if os.path.exists(os.path.join(ref, "probs.f32")):
            probs = load(dump, "probs.f32", np.float32)
            check("probs [C, h, w] (engine output)", probs, load(ref, "probs.f32", np.float32))
            if os.path.exists(os.path.join(dump, "probs_hwc.f32")):
                c = probs.size // (hw // 16)
                hwc = probs.reshape(c, -1).T.ravel()
                check(
                    "probs message [h, w, C] vs engine",
                    load(dump, "probs_hwc.f32", np.float32),
                    hwc,
                )
    else:  # two dumps of ours: every common file
        a, b = set(os.listdir(dump)), set(os.listdir(ref))
        if not a & b:
            sys.exit("no files in common")
        for f in sorted(a & b):
            check(f, load(dump, f, np.uint8), load(ref, f, np.uint8))
        if a ^ b:
            print("in one dump only:", " ".join(sorted(a ^ b)))
    print("ALL BIT-IDENTICAL" if ok else "DIFFERENCES FOUND")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
