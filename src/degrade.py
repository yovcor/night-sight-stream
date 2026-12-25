"""Make a synthetic low-light video from a clean reference.

Model: linear light -> darken -> add sensor noise -> sRGB -> weak H.264 encode.
"""
import argparse
import subprocess
import sys

import cv2
import numpy as np


def srgb_to_linear_lut():
    v = np.arange(256, dtype=np.float32) / 255.0
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4).astype(np.float32)


def linear_to_srgb_lut():
    v = np.linspace(0.0, 1.0, 65536)
    s = np.where(v <= 0.0031308, v * 12.92, 1.055 * v ** (1 / 2.4) - 0.055)
    return np.round(s * 255).astype(np.uint8)


def degrade(frame, rng, to_linear, to_srgb, gain, shot, read):
    x = to_linear[frame] * np.float32(gain)
    # shot noise variance grows with brightness; read noise is constant
    sigma = np.sqrt(np.float32(shot) * x + np.float32(read ** 2))
    x += sigma * rng.standard_normal(x.shape, dtype=np.float32)
    np.clip(x, 0.0, 1.0, out=x)
    return to_srgb[(x * 65535).astype(np.uint16)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", default="data/reference.mkv")
    p.add_argument("--output", default="data/lowlight.mkv")
    p.add_argument("--gain", type=float, default=0.15, help="fraction of light kept")
    p.add_argument("--shot", type=float, default=0.0004, help="shot noise strength")
    p.add_argument("--read", type=float, default=0.002, help="read noise std dev")
    p.add_argument("--crf", type=int, default=30, help="higher = weaker camera")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    cap = cv2.VideoCapture(a.input)
    if not cap.isOpened():
        sys.exit(f"Cannot open {a.input}")
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    cmd = ["ffmpeg", "-v", "error", "-y",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
           "-c:v", "libx264", "-preset", "medium", "-crf", str(a.crf),
           "-pix_fmt", "yuv420p", a.output]
    enc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    rng = np.random.default_rng(a.seed)
    to_linear, to_srgb = srgb_to_linear_lut(), linear_to_srgb_lut()
    count = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        enc.stdin.write(degrade(rgb, rng, to_linear, to_srgb, a.gain, a.shot, a.read).tobytes())
        count += 1
        if count % 300 == 0:
            print(f"{count} frames done")

    cap.release()
    enc.stdin.close()
    if enc.wait() != 0:
        sys.exit("FFmpeg failed")
    print(f"Wrote {count} frames to {a.output}")


if __name__ == "__main__":
    main()
