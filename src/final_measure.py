"""Final quality, compression before and after enhancement, and the worst area."""
import argparse
import csv
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
from skimage.metrics import structural_similarity

from enhance import frames

CROP = 320


def quality_and_failure(reference, lowlight, enhanced, out, every):
    scores = {"lowlight": [], "enhanced": []}
    worst = (0.0, None)
    triples = zip(frames(reference), frames(lowlight), frames(enhanced))
    for n, (ref, low, enh) in enumerate(triples):
        if n % every:
            continue
        ref_gray = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
        for name, img in (("lowlight", low), ("enhanced", enh)):
            ssim = structural_similarity(ref_gray, cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
            scores[name].append((cv2.PSNR(ref, img), ssim))
        # failure case: the square where the enhanced frame is furthest from the reference
        error = cv2.absdiff(ref, enh).astype(np.float32).mean(axis=2)
        mean = cv2.boxFilter(error, -1, (CROP, CROP))[CROP // 2:-CROP // 2, CROP // 2:-CROP // 2]
        _, value, _, (x, y) = cv2.minMaxLoc(mean)
        if n >= 30 and value > worst[0]:          # skip the first second (start-up)
            tiles = [img[y:y + CROP, x:x + CROP].copy() for img in (ref, low, enh)]
            for tile, label in zip(tiles, ("reference", "lowlight", "enhanced")):
                cv2.putText(tile, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            worst = (value, (n, x, y, np.hstack(tiles)))
    n, x, y, picture = worst[1]
    cv2.imwrite(str(out / "failure_case.png"), picture)
    print(f"Worst area: frame {n}, x={x}, y={y}, mean error {worst[0]:.1f} grey levels")
    return {name: (np.mean([p for p, _ in v]), np.mean([s for _, s in v]), len(v))
            for name, v in scores.items()}


def bitrate(source, codec, crf, seconds, folder):
    target = Path(folder) / "out.mp4"
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", source, "-c:v", codec,
                    "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p",
                    *(["-x265-params", "log-level=error"] if codec == "libx265" else []),
                    str(target)], check=True)
    return target.stat().st_size * 8 / seconds / 1e6


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reference", default="data/reference.mkv")
    ap.add_argument("--lowlight", default="data/lowlight.mkv")
    ap.add_argument("--enhanced", default="data/enhanced.mkv")
    ap.add_argument("--out", default="results")
    ap.add_argument("--every", type=int, default=10, help="score every Nth frame")
    a = ap.parse_args()
    out = Path(a.out)

    result = quality_and_failure(a.reference, a.lowlight, a.enhanced, out, a.every)
    with open(out / "final_quality.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["video", "psnr_colour_db", "ssim", "frames_scored"])
        for name, (psnr, ssim, count) in result.items():
            writer.writerow([name, round(float(psnr), 2), round(float(ssim), 4), count])
            print(f"{name}: PSNR {psnr:.2f} dB, SSIM {ssim:.4f} ({count} frames)")

    cap = cv2.VideoCapture(a.lowlight)
    seconds = cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    with tempfile.TemporaryDirectory() as tmp, open(out / "compression.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["codec", "crf", "lowlight_mbps", "enhanced_mbps", "change_percent"])
        for codec, crf in (("libx264", 23), ("libx265", 28)):
            before = bitrate(a.lowlight, codec, crf, seconds, tmp)
            after = bitrate(a.enhanced, codec, crf, seconds, tmp)
            change = 100 * (after - before) / before
            writer.writerow([codec, crf, round(before, 2), round(after, 2), round(change, 1)])
            print(f"{codec} CRF {crf}: lowlight {before:.2f} Mbps, enhanced {after:.2f} Mbps "
                  f"({change:+.1f}%)", flush=True)


if __name__ == "__main__":
    main()
