import argparse
import csv
import re
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

import av
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# Parameter-set NAL unit types
PARAMETER_SETS = {"h264": {7: "SPS", 8: "PPS"}, "h265": {32: "VPS", 33: "SPS", 34: "PPS"}}
RAW = {"h264": ("h264_mp4toannexb", "h264"), "h265": ("hevc_mp4toannexb", "hevc")}
COLOURS = {"I": "tab:red", "P": "tab:blue", "B": "tab:green"}


def read_frames(path):
    """My own decode loop: packet size and DTS, matched to frame type by PTS."""
    info, rows = {}, []
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        for packet in container.demux(stream):
            if packet.pts is not None:
                info[packet.pts] = (packet.size, packet.dts)
            for frame in packet.decode():      # the last, empty packet flushes the decoder
                size, dts = info[frame.pts]
                kind = frame.pict_type
                kind = getattr(kind, "name", None) or {1: "I", 2: "P", 3: "B"}.get(kind, str(kind))
                rows.append({"display": len(rows), "pts": frame.pts, "dts": dts,
                             "type": kind, "bytes": size})
    for order, row in enumerate(sorted(rows, key=lambda r: r["dts"])):
        row["decode"] = order
    return rows


def nal_units(data):
    """Split an Annex B stream at its start codes."""
    starts = [m.start() for m in re.finditer(b"\x00\x00\x01", data)]
    for i, s in enumerate(starts):
        end = starts[i + 1] if i + 1 < len(starts) else len(data)
        yield data[s + 3:end].rstrip(b"\x00")


def parameter_set_test(codec, path, tmp):
    bsf, fmt = RAW[codec]
    raw, stripped = Path(tmp) / f"{codec}.{fmt}", Path(tmp) / f"{codec}_stripped.{fmt}"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(path), "-c", "copy",
                    "-bsf:v", bsf, "-f", fmt, str(raw)], check=True)
    wanted = PARAMETER_SETS[codec]
    found = {name: 0 for name in wanted.values()}
    kept = []
    for nal in nal_units(raw.read_bytes()):
        kind = nal[0] & 0x1F if codec == "h264" else (nal[0] >> 1) & 0x3F
        if kind in wanted:
            found[wanted[kind]] += 1
        else:
            kept.append(b"\x00\x00\x00\x01" + nal)
    stripped.write_bytes(b"".join(kept))
    result = subprocess.run(["ffmpeg", "-hide_banner", "-f", fmt, "-i", str(stripped),
                             "-f", "null", "-"], capture_output=True, text=True, errors="replace")
    errors = result.stderr.strip().splitlines()
    return (f"{codec}: parameter sets found {found}\n"
            f"decode without them: exit code {result.returncode}\n"
            + "\n".join(errors[:4] + ["..."] + errors[-4:]) + "\n")


def decode_speed(path, threads, runs=5):
    fps, cpu = [], []
    for _ in range(runs):
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            stream.codec_context.thread_type = "AUTO"
            stream.codec_context.thread_count = threads
            wall, used = time.perf_counter(), time.process_time()
            count = sum(1 for _ in container.decode(stream))
            wall, used = time.perf_counter() - wall, time.process_time() - used
        fps.append(count / wall)
        cpu.append(100 * used / wall)
    return statistics.median(fps), statistics.median(cpu)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", default="data/encodes")
    ap.add_argument("--out", default="results")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    fig, axes = plt.subplots(2, 1, figsize=(11, 6))
    reorder, params, speed = [], [], []

    with tempfile.TemporaryDirectory() as tmp:
        for ax, codec in zip(axes, ("h264", "h265")):
            path = Path(a.work) / f"{codec}_2000k.mp4"
            rows = read_frames(path)
            with open(out / f"frames_{codec}.csv", "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)

            # second GOP: from the second I-frame up to the next one
            keys = [r["display"] for r in rows if r["type"] == "I"]
            first, last = (keys[1], keys[2]) if len(keys) > 2 else (0, min(60, len(rows)))
            gop = rows[first:last]
            ax.bar([r["display"] for r in gop], [r["bytes"] / 1000 for r in gop],
                   color=[COLOURS.get(r["type"], "gray") for r in gop])
            ax.set_title(f"{codec}: one GOP")
            ax.set_ylabel("Frame size (kB)")
            ax.legend(handles=[Patch(color=c, label=t) for t, c in COLOURS.items()])

            summary = []
            for kind in "IPB":
                sizes = [r["bytes"] for r in rows if r["type"] == kind]
                if sizes:
                    summary.append(f"{kind}: {len(sizes)} frames, mean {statistics.mean(sizes) / 1000:.1f} kB")
            reorder.append(f"{codec} ({'; '.join(summary)})\n"
                           f"{'':4}{'display order':22}decode order\n")
            by_dts = sorted(rows, key=lambda r: r["dts"])
            for i, (d, c) in enumerate(zip(rows[:12], by_dts[:12])):
                left = f"{d['type']} #{d['display']} pts={d['pts']}"
                reorder.append(f"{i:<4}{left:22}{c['type']} #{c['display']} dts={c['dts']}\n")
            reorder.append("\n")

            params.append(parameter_set_test(codec, path, tmp))
            fps, cpu = decode_speed(path, a.threads)
            speed.append([codec, a.threads, round(fps, 1), round(cpu)])

    axes[1].set_xlabel("Frame number (display order)")
    fig.tight_layout()
    fig.savefig(out / "gop.png", dpi=120)
    (out / "reorder.txt").write_text("".join(reorder))
    (out / "param_sets.txt").write_text("\n".join(params))
    with open(out / "decode_speed.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["codec", "threads", "median_fps", "median_cpu_percent"])
        writer.writerows(speed)
    print("".join(reorder))
    print("\n".join(params))
    for codec, threads, fps, cpu in speed:
        print(f"{codec}: {fps} fps, CPU {cpu}% with {threads} threads")


if __name__ == "__main__":
    main()
