"""Low-light enhancement pipeline. Every step works on a YCrCb frame."""
import argparse
import copy
import csv
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

# allowed range for every numeric setting
LIMITS = {
    "deblock": {"strength": (1, 100)},
    "denoise": {"alpha": (0, 0.95), "motion_threshold": (1, 100), "chroma_blur": (1, 15),
                "spatial": (0, 100)},
    "color": {"strength": (0, 1.5)},
    "levels": {"low_percent": (0, 20), "high_percent": (80, 100)},
    "gamma": {"value": (0.1, 3.0), "saturation": (0.0, 3.0)},
    "clahe": {"clip_limit": (0.1, 10), "grid": (1, 32)},
    "sharpen": {"amount": (0, 2)},
}


def validate(cfg):
    if sorted(cfg.get("order", [])) != sorted(LIMITS):
        raise ValueError(f"order must list each of {list(LIMITS)} once")
    for step, limits in LIMITS.items():
        if not isinstance(cfg.get(step, {}).get("enabled"), bool):
            raise ValueError(f"{step}.enabled must be true or false")
        for key, (lo, hi) in limits.items():
            value = cfg[step].get(key)
            if not isinstance(value, (int, float)) or not lo <= value <= hi:
                raise ValueError(f"{step}.{key} must be between {lo} and {hi}")
    for step, key in (("denoise", "chroma_blur"), ("clahe", "grid")):
        if not isinstance(cfg[step][key], int):
            raise ValueError(f"{step}.{key} must be a whole number")
    if cfg["denoise"]["chroma_blur"] % 2 == 0:
        raise ValueError("denoise.chroma_blur must be odd")
    return cfg


class Pipeline:
    def __init__(self, cfg):
        self.cfg = validate(cfg)
        g, c = cfg["gamma"], cfg["clahe"]
        v = np.arange(256) / 255.0
        self.gamma_lut = np.round(v ** g["value"] * 255).astype(np.uint8)
        chroma = (np.arange(256) - 128) * g["saturation"] + 128
        self.chroma_lut = np.clip(np.round(chroma), 0, 255).astype(np.uint8)
        self.clahe_op = cv2.createCLAHE(clipLimit=c["clip_limit"], tileGridSize=(c["grid"], c["grid"]))
        d = cfg["denoise"]
        motion = np.arange(256, dtype=np.float32) / d["motion_threshold"]
        self.weight_lut = (d["alpha"] * np.clip(1.0 - motion, 0.0, 1.0)).astype(np.float32)
        self.previous = None            # memory of the temporal denoiser
        self.cast = None                # smoothed colour cast estimate
        self.range = None               # smoothed dark / bright points
        self.times = {s: 0.0 for s in cfg["order"] if cfg[s]["enabled"]}
        self.frames = 0

    def deblock(self, img):
        s = self.cfg["deblock"]["strength"]
        out = img.copy()
        out[:, :, 0] = cv2.bilateralFilter(img[:, :, 0], 5, s, 3)
        return out

    def denoise(self, img):
        """Average with the previous output where still, keep the new frame where moving."""
        p = self.cfg["denoise"]
        y, cr, cb = cv2.split(img)
        if p["spatial"] > 0:            # edge-preserving cleanup inside the frame
            y = cv2.bilateralFilter(y, 3, p["spatial"], 3)
        k = p["chroma_blur"]
        if k > 1:                       # spatial cleanup of colour blotches
            cr, cb = (cv2.medianBlur(c, k) if k <= 5 else cv2.blur(c, (k, k)) for c in (cr, cb))
        cur = cv2.merge([y, cr, cb])
        if self.previous is not None:
            prev_y = cv2.extractChannel(self.previous, 0)
            diff = cv2.blur(cv2.absdiff(y, prev_y), (5, 5))
            old = cv2.LUT(diff, self.weight_lut)    # share taken from the previous frame
            cur = cv2.blendLinear(cur, self.previous, 1.0 - old, old)
        self.previous = cur
        return cur

    def color(self, img):
        """Gray-world white balance: move the average colour towards neutral."""
        now = np.array(cv2.mean(img)[1:3]) - 128.0
        self.cast = now if self.cast is None else 0.95 * self.cast + 0.05 * now
        shift = -self.cfg["color"]["strength"] * self.cast
        return cv2.add(img, (0.0, float(shift[0]), float(shift[1]), 0.0))

    def levels(self, img):
        """Stretch the measured dark and bright points back to black and white."""
        p = self.cfg["levels"]
        now = np.percentile(img[::8, ::8, 0], [p["low_percent"], p["high_percent"]])
        self.range = now if self.range is None else 0.95 * self.range + 0.05 * now
        low, high = self.range
        gain = 255.0 / max(high - low, 32.0)
        lut = np.clip((np.arange(256) - low) * gain + 0.5, 0, 255).astype(np.uint8)
        out = img.copy()
        out[:, :, 0] = cv2.LUT(img[:, :, 0], lut)
        return out

    def gamma(self, img):
        y, cr, cb = cv2.split(img)
        return cv2.merge([cv2.LUT(y, self.gamma_lut),
                          cv2.LUT(cr, self.chroma_lut), cv2.LUT(cb, self.chroma_lut)])

    def clahe(self, img):
        out = img.copy()
        out[:, :, 0] = self.clahe_op.apply(img[:, :, 0])
        return out

    def sharpen(self, img):
        a = self.cfg["sharpen"]["amount"]
        out = img.copy()
        y = img[:, :, 0]
        out[:, :, 0] = cv2.addWeighted(y, 1 + a, cv2.GaussianBlur(y, (0, 0), 1.0), -a, 0)
        return out

    def process(self, bgr):
        if not any(self.cfg[s]["enabled"] for s in self.cfg["order"]):
            return bgr
        img = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
        for step in self.cfg["order"]:
            if self.cfg[step]["enabled"]:
                start = time.perf_counter()
                img = getattr(self, step)(img)
                self.times[step] += time.perf_counter() - start
        self.frames += 1
        return cv2.cvtColor(img, cv2.COLOR_YCrCb2BGR)

    def timings_ms(self):
        return {s: t * 1000 / max(self.frames, 1) for s, t in self.times.items()}


def frames(path):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        sys.exit(f"Cannot open {path}")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        yield frame
    cap.release()


def enhance_video(cfg, source, target):
    cap = cv2.VideoCapture(source)
    size = f"{int(cap.get(3))}x{int(cap.get(4))}"
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    pipe = Pipeline(cfg)
    enc = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", size,
         "-r", str(fps), "-i", "-", "-c:v", "ffv1", "-pix_fmt", "yuv420p", target],
        stdin=subprocess.PIPE)
    for frame in frames(source):
        enc.stdin.write(cv2.cvtColor(pipe.process(frame), cv2.COLOR_BGR2RGB).tobytes())
    enc.stdin.close()
    if enc.wait() != 0:
        sys.exit("FFmpeg failed")
    for step, ms in pipe.timings_ms().items():
        print(f"{step:10}{ms:8.1f} ms")
    total = sum(pipe.timings_ms().values())
    if total:
        print(f"Pipeline only: {total:.1f} ms per frame = {1000 / total:.1f} fps")
    print(f"Wrote {target}")


def score(cfg, source, reference, every=10):
    """Return colour PSNR (all channels), SSIM (brightness) and pipeline fps."""
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity
    pipe = Pipeline(cfg)
    psnr, ssim = [], []
    for i, (low, ref) in enumerate(zip(frames(source), frames(reference))):
        out = pipe.process(low)         # every frame, because denoise has memory
        if i % every == 0:
            psnr.append(peak_signal_noise_ratio(ref, out, data_range=255))
            a, b = (cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in (ref, out))
            ssim.append(structural_similarity(a, b, data_range=255))
    total = sum(pipe.timings_ms().values())
    return np.mean(psnr), np.mean(ssim), 1000 / total if total else float("nan")


def ablation(cfg, source, reference):
    variants = {"no enhancement": copy.deepcopy(cfg), "config as set": cfg}
    for step in cfg["order"]:
        variants["no enhancement"][step]["enabled"] = False
        changed = copy.deepcopy(cfg)
        changed[step]["enabled"] = not cfg[step]["enabled"]
        variants[("without " if cfg[step]["enabled"] else "with ") + step] = changed
    Path("results").mkdir(exist_ok=True)
    with open("results/ablation.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["variant", "psnr_colour_db", "ssim", "pipeline_fps"])
        for name, variant in variants.items():
            p, s, fps = score(variant, source, reference)
            writer.writerow([name, round(p, 3), round(s, 4), round(fps, 1)])
            print(f"{name:18} PSNR {p:6.2f}  SSIM {s:.4f}  fps {fps:6.1f}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--input", default="data/lowlight.mkv")
    ap.add_argument("--output", default="data/enhanced.mkv")
    ap.add_argument("--reference", default="data/reference.mkv")
    ap.add_argument("--enable", nargs="*", default=[], choices=list(LIMITS))
    ap.add_argument("--disable", nargs="*", default=[], choices=list(LIMITS))
    ap.add_argument("--ablation", action="store_true")
    a = ap.parse_args()
    with open(a.config) as f:
        cfg = yaml.safe_load(f)
    for names, state in ((a.enable, True), (a.disable, False)):
        for name in names:
            cfg[name]["enabled"] = state
    validate(cfg)
    if a.ablation:
        ablation(cfg, a.input, a.reference)
    else:
        enhance_video(cfg, a.input, a.output)


if __name__ == "__main__":
    main()
