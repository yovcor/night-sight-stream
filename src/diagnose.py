"""Measure problems in the low-light video against the reference."""
import argparse
import csv
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# x, y, width, height (pixels in the 1920x1080 frame)
NOISE_ROI = (1200, 740, 100, 60)          # plain paving with nothing moving
CROPS = {"vehicle": (340, 640, 320, 180),
         "parked cars": (60, 240, 320, 180),
         "people": (900, 440, 320, 180)}


def luma(frame):
    return cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)[:, :, 0]


def read_frame(path, seconds):
    cap = cv2.VideoCapture(path)
    for _ in range(int(seconds * 30) + 1):
        ok, frame = cap.read()
        if not ok:
            raise SystemExit(f"Cannot read {path} at {seconds} s")
    cap.release()
    return frame


def blockiness(y):
    """Edge strength on 8-pixel block borders / elsewhere. About 1.0 = no blocks."""
    d = np.abs(np.diff(y.astype(np.float32), axis=1))
    border = np.zeros(d.shape[1], dtype=bool)
    border[7::8] = True
    return float(d[:, border].mean() / (d[:, ~border].mean() + 1e-6))


def analyse(path, step, noise_frames):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open {path}")
    x, y0, w, h = NOISE_ROI
    hist = np.zeros(256)
    roi, blocks, index = [], [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if index < noise_frames or index % step == 0:
            y = luma(frame)
            if index < noise_frames:
                roi.append(y[y0:y0 + h, x:x + w].astype(np.float32))
            if index % step == 0:
                hist += np.bincount(y.ravel(), minlength=256)
                blocks.append(blockiness(y))
        index += 1
    cap.release()
    p = hist / hist.sum()
    cdf = np.cumsum(p)
    stats = {
        "mean_brightness": float((p * np.arange(256)).sum()),
        "near_black_percent": float(p[:32].sum() * 100),
        "contrast_p95_p5": int(np.searchsorted(cdf, 0.95) - np.searchsorted(cdf, 0.05)),
        "temporal_noise_std": float(np.stack(roi).std(axis=0).mean()),
        "blockiness": float(np.mean(blocks)),
    }
    return stats, p


def brighten(frame, gamma=0.45):
    lut = np.round(((np.arange(256) / 255.0) ** gamma) * 255).astype(np.uint8)
    return cv2.LUT(frame, lut)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reference", default="data/reference.mkv")
    ap.add_argument("--lowlight", default="data/lowlight.mkv")
    ap.add_argument("--out", default="results")
    ap.add_argument("--crop-time", type=float, default=45.0)
    ap.add_argument("--step", type=int, default=10, help="use every Nth frame")
    ap.add_argument("--noise-frames", type=int, default=60)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(exist_ok=True)

    ref, ref_hist = analyse(a.reference, a.step, a.noise_frames)
    low, low_hist = analyse(a.lowlight, a.step, a.noise_frames)

    with open(out / "diagnosis.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["metric", "reference", "lowlight"])
        print(f"{'metric':22}{'reference':>12}{'lowlight':>12}")
        for k in ref:
            wr.writerow([k, round(ref[k], 3), round(low[k], 3)])
            print(f"{k:22}{ref[k]:12.3f}{low[k]:12.3f}")

    plt.figure(figsize=(9, 4))
    plt.plot(ref_hist * 100, label="reference")
    plt.plot(low_hist * 100, label="lowlight")
    plt.xlabel("Brightness (0 = black, 255 = white)")
    plt.ylabel("Pixels (%)")
    plt.title("Brightness histogram")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / "histograms.png", dpi=120)

    # columns: reference | lowlight | lowlight brightened (to reveal hidden damage)
    r, l = read_frame(a.reference, a.crop_time), read_frame(a.lowlight, a.crop_time)
    rows = []
    for name, (x, y, w, h) in CROPS.items():
        parts = [r[y:y + h, x:x + w], l[y:y + h, x:x + w], brighten(l[y:y + h, x:x + w])]
        row = np.hstack([cv2.resize(p, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
                         for p in parts])
        cv2.putText(row, name, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        rows.append(row)
    cv2.imwrite(str(out / "crops.png"), np.vstack(rows))

    mark = read_frame(a.reference, 0)
    x, y, w, h = NOISE_ROI
    cv2.rectangle(mark, (x, y), (x + w, y + h), (0, 255, 255), 3)
    cv2.imwrite(str(out / "noise_region.png"), cv2.resize(mark, (960, 540)))


if __name__ == "__main__":
    main()
