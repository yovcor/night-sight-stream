"""An approximation of H.265+: long GOP plus extra denoising of the static background."""
import argparse
import csv
import os
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

SMALL = (480, 270)   # motion is detected on a small copy, which is faster
FPS = 30
VARIANTS = [  # name, keyframe interval, denoise the background
    ("standard", 60, False),
    ("long_gop", 240, False),
    ("bg_denoise", 60, True),
    ("smart (both)", 240, True),
]


def probe_size(path):
    cap = cv2.VideoCapture(str(path))
    size = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return size


def frames(path, w, h):
    """Yield raw yuv420p frames as (h * 3 / 2, w) arrays."""
    proc = subprocess.Popen(["ffmpeg", "-nostdin", "-nostdin", "-v", "fatal", "-i", str(path), "-f", "rawvideo",
                             "-pix_fmt", "yuv420p", "-"], stdout=subprocess.PIPE)
    size = w * h * 3 // 2
    try:
        while True:
            data = proc.stdout.read(size)
            if len(data) < size:
                break
            yield np.frombuffer(data, np.uint8).reshape(h * 3 // 2, w)
    finally:
        proc.stdout.close()
        proc.wait()


def motion_masks(path, w, h):
    """One small mask per frame: 255 where something moves."""
    mog = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=25, detectShadows=False)
    for i, frame in enumerate(frames(path, w, h)):   # first pass over 3 s: learn the background
        mog.apply(cv2.resize(frame[:h], SMALL, interpolation=cv2.INTER_AREA))
        if i == 89:
            break
    opening, grow = np.ones((3, 3), np.uint8), np.ones((11, 11), np.uint8)
    masks = []
    for frame in frames(path, w, h):
        mask = mog.apply(cv2.resize(frame[:h], SMALL, interpolation=cv2.INTER_AREA))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, opening)   # remove single noisy pixels
        masks.append(cv2.dilate(mask, grow))                     # keep a margin around objects
    return masks


def full_mask(mask, w, h):
    """Mask at full size, laid out like a yuv420p frame."""
    y = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    c = cv2.resize(mask, (w // 2, h // 2), interpolation=cv2.INTER_NEAREST).reshape(h // 4, w)
    return np.vstack([y, c, c])


def encode(path, w, h, masks, start, count, keyint, denoise, out):
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p",
           "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-", "-c:v", "libx265", "-preset", "medium",
           "-crf", os.environ.get('CRF', '26'), "-maxrate", "2M", "-bufsize", "4M", "-x265-params",
           f"keyint={keyint}:min-keyint={keyint}:scenecut=0:log-level=error", str(out)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    previous = None
    for i, frame in enumerate(frames(path, w, h)):
        if i < start:
            continue
        if i >= start + count:
            break
        if denoise and previous is not None:
            clean = cv2.addWeighted(previous, 0.8, frame, 0.2, 0)
            cv2.copyTo(frame, full_mask(masks[i], w, h), clean)   # moving areas stay untouched
            frame = clean
        previous = frame
        proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("encoding failed")


def quality(path, encoded, w, h, masks, start):
    """Luma PSNR over the whole picture, the moving areas and the background."""
    error = {"all": 0.0, "moving": 0.0, "background": 0.0}
    pixels = dict.fromkeys(error, 0)
    source = frames(path, w, h)
    for _ in range(start):
        next(source)
    for i, decoded in enumerate(frames(encoded, w, h)):
        diff = cv2.absdiff(next(source)[:h], decoded[:h]).astype(np.float32)
        squared = diff * diff
        moving = cv2.resize(masks[start + i], (w, h), interpolation=cv2.INTER_NEAREST) > 0
        for name, part in (("all", squared), ("moving", squared[moving]),
                           ("background", squared[~moving])):
            error[name] += float(part.sum(dtype=np.float64))
            pixels[name] += part.size
    source.close()
    return {name: round(float(10 * np.log10(255 ** 2 * pixels[name] / max(error[name], 1e-9))), 2)
            if pixels[name] else "" for name in error}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", default="data/enhanced.mkv")
    ap.add_argument("--out", default="results")
    ap.add_argument("--seconds", type=int, default=10)
    a = ap.parse_args()
    out = Path(a.out)
    w, h = probe_size(a.input)

    masks = motion_masks(a.input, w, h)
    count = min(a.seconds * FPS, len(masks))
    motion = np.array([np.count_nonzero(m) / m.size for m in masks])
    window = np.convolve(motion, np.ones(count) / count, mode="valid")
    scenes = {"quiet": int(window.argmin()), "busy": int(window.argmax())}

    example = max(range(len(masks)), key=lambda i: motion[i])
    y = next(f for i, f in enumerate(frames(a.input, w, h)) if i == example)[:h]
    shade = cv2.resize(masks[example], (w, h), interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(str(out / "motion_mask.png"), cv2.resize(np.hstack([y, shade]), None, fx=0.5, fy=0.5))

    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for scene, start in scenes.items():
            for name, keyint, denoise in VARIANTS:
                target = Path(tmp) / "out.mp4"
                encode(a.input, w, h, masks, start, count, keyint, denoise, target)
                q = quality(a.input, target, w, h, masks, start)
                row = {"scene": scene, "start_s": round(start / FPS, 1),
                       "moving_percent": round(float(100 * window[start]), 2), "variant": name,
                       "kbps": round(target.stat().st_size * 8 / (count / FPS) / 1000, 1),
                       "psnr_all": q["all"], "psnr_moving": q["moving"],
                       "psnr_background": q["background"]}
                base = row["kbps"] if name == "standard" else base
                row["saving_percent"] = round(100 * (1 - row["kbps"] / base), 1)
                rows.append(row)
                print(row, flush=True)

    with open(out / f"smart_encode_crf{os.environ.get('CRF', '26')}.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
