"""Drop one P-frame or one I-frame and measure the damage frame by frame."""
import argparse
import csv
from pathlib import Path

import av
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CAP = 60.0  # identical frames have infinite PSNR, so limit the value


def decode(path, drop_pts=None):
    """Yield (pts, luma), leaving out the packet with timestamp drop_pts."""
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 1       # same result on every run
        for packet in container.demux(stream):
            if drop_pts is not None and packet.pts == drop_pts:
                continue
            try:
                frames = packet.decode()
            except av.error.FFmpegError:
                continue
            for frame in frames:
                yield frame.pts, frame.to_ndarray(format="yuv420p")[:frame.height].copy()


def pick_frames(path, gop_number):
    """Return (display number, pts) of an I-frame and of a P-frame in that GOP."""
    frames = []
    with av.open(str(path)) as container:
        for frame in container.decode(video=0):
            kind = frame.pict_type
            kind = getattr(kind, "name", None) or {1: "I", 2: "P", 3: "B"}.get(kind)
            frames.append((kind, frame.pts))
    keys = [n for n, (kind, _) in enumerate(frames) if kind == "I"]
    start, end = keys[gop_number], keys[gop_number + 1]
    p = next(n for n in range(start + (end - start) // 4, end) if frames[n][0] == "P")
    return {"I": (start, frames[start][1]), "P": (p, frames[p][1])}


def measure(path, drop_pts, last_frame, wanted, prefix):
    """PSNR of every frame shown, compared with the undamaged decode."""
    damaged = decode(path, drop_pts)
    pending = next(damaged, None)
    shown, scores = None, []
    for number, (pts, good) in enumerate(decode(path)):
        while pending is not None and pending[0] <= pts:
            shown = pending[1]
            pending = next(damaged, None)
        # a missing frame means the player keeps showing the previous one
        scores.append(min(cv2.PSNR(good, shown), CAP))
        if number == wanted:
            pair = np.hstack([good, shown])
            cv2.imwrite(str(prefix) + ".png", cv2.resize(pair, None, fx=0.5, fy=0.5))
        if number >= last_frame:
            break
    return scores


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", default="data/encodes")
    ap.add_argument("--out", default="results")
    ap.add_argument("--gop", type=int, default=2, help="GOP to damage, counted from 0")
    a = ap.parse_args()
    out = Path(a.out)
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    rows = []

    for ax, codec in zip(axes, ("h264", "h265")):
        path = Path(a.work) / f"{codec}_2000k.mp4"
        targets = pick_frames(path, a.gop)
        first = targets["I"][0] - 30
        last = targets["I"][0] + 150
        for kind, colour in (("P", "tab:blue"), ("I", "tab:red")):
            number, pts = targets[kind]
            scores = measure(path, pts, last, number + 10, out / f"loss_{codec}_{kind}")
            bad = [n for n, s in enumerate(scores) if s < 40]
            rows.append({"codec": codec, "dropped": kind, "frame": number,
                         "damaged_frames": len(bad),
                         "first_damaged": bad[0] if bad else "",
                         "last_damaged": bad[-1] if bad else "",
                         "worst_psnr_db": round(min(scores), 2)})
            ax.plot(range(first, len(scores)), scores[first:], color=colour,
                    label=f"{kind}-frame {number} lost")
        ax.set_title(codec)
        ax.set_ylabel("PSNR (dB)")
        ax.legend()

    axes[1].set_xlabel("Frame number")
    fig.tight_layout()
    fig.savefig(out / "packet_loss.png", dpi=120)
    with open(out / "packet_loss.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
