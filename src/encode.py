"""Compare H.264 and H.265 on the enhanced video (two-pass, same settings)."""
import argparse
import csv
import re
import subprocess
import tempfile
import time
from pathlib import Path

import bjontegaard as bd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BITRATES = [500, 1000, 2000, 4000]       # kbit/s
CODECS = ["h264", "h265"]


def run(cmd):
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(f"Command failed: {' '.join(cmd)}\n{result.stderr[-2000:]}")
    return result.stdout + result.stderr


def probe(path, entry):
    return run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
                "-show_entries", f"stream={entry}", "-of", "csv=p=0", str(path)]).strip()


def encode(codec, kbps, source, target, gop, passlog):
    base = ["ffmpeg", "-v", "error", "-y", "-i", str(source), "-an",
            "-preset", "medium", "-b:v", f"{kbps}k"]
    for n in (1, 2):
        if codec == "h264":
            args = ["-c:v", "libx264", "-g", str(gop), "-keyint_min", str(gop),
                    "-sc_threshold", "0", "-pass", str(n), "-passlogfile", passlog]
        else:
            args = ["-c:v", "libx265", "-x265-params",
                    f"keyint={gop}:min-keyint={gop}:scenecut=0:open-gop=0:"
                    f"pass={n}:stats={passlog}.x265"]
        output = ["-f", "null", "-"] if n == 1 else [str(target)]
        run(base + args + output)


def quality(metric, encoded, source, fps):
    """Luma PSNR or SSIM; frames are matched by number, not by timestamp."""
    graph = (f"[0:v]setpts=N/({fps}*TB)[a];[1:v]setpts=N/({fps}*TB)[b];"
             f"[a][b]{metric}")
    log = run(["ffmpeg", "-hide_banner", "-i", str(encoded), "-i", str(source),
               "-lavfi", graph, "-f", "null", "-"])
    pattern = r"PSNR y:([\d.]+)" if metric == "psnr" else r"SSIM Y:([\d.]+)"
    return float(re.findall(pattern, log)[-1])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", default="data/enhanced.mkv")
    ap.add_argument("--work", default="data/encodes")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    work, out = Path(a.work), Path(a.out)
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(exist_ok=True)

    num, den = probe(a.input, "r_frame_rate").split("/")
    fps = float(num) / float(den)
    frames = int(probe(a.input, "nb_read_packets"))
    gop = round(2 * fps)                 # keyframe every 2 s

    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for codec in CODECS:
            for kbps in BITRATES:
                target = work / f"{codec}_{kbps}k.mp4"
                start = time.perf_counter()
                encode(codec, kbps, a.input, target, gop, f"{tmp}/{codec}_{kbps}")
                seconds = time.perf_counter() - start
                row = {"codec": codec, "target_kbps": kbps,
                       "actual_kbps": round(target.stat().st_size * 8 / (frames / fps) / 1000, 1),
                       "psnr_y": quality("psnr", target, a.input, fps),
                       "ssim_y": quality("ssim", target, a.input, fps),
                       "encode_seconds": round(seconds, 1),
                       "encode_fps": round(frames / seconds, 1)}   # includes both passes
                rows.append(row)
                print(row, flush=True)

    with open(out / "codecs.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    lines = []
    for ax, metric, label in zip(axes, ("psnr_y", "ssim_y"), ("PSNR (dB)", "SSIM")):
        series = {}
        for codec in CODECS:
            pts = [r for r in rows if r["codec"] == codec]
            series[codec] = ([r["actual_kbps"] for r in pts], [r[metric] for r in pts])
            ax.plot(*series[codec], marker="o", label=codec)
        ax.set_xlabel("Actual bitrate (kbit/s)")
        ax.set_ylabel(label)
        ax.legend()
        low = max(min(series[c][1]) for c in CODECS)
        high = min(max(series[c][1]) for c in CODECS)
        try:
            value = bd.bd_rate(*series["h264"], *series["h265"], method="akima", min_overlap=0)
            lines.append(f"BD-rate ({label}): {value:.1f}% over {low:.4g} to {high:.4g}")
        except Exception as error:       # e.g. curves do not overlap
            lines.append(f"BD-rate ({label}) not available: {error}")
    fig.tight_layout()
    fig.savefig(out / "rate_quality.png", dpi=120)
    text = "\n".join(lines) + "\nNegative = H.265 needs fewer bits than H.264.\n"
    (out / "bd_rate.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
