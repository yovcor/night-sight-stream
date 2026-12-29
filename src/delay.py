"""End-to-end delay. Acts as the camera: stamps the send time into each frame as
black and white squares, then reads the squares back from the enhanced stream.
Run MediaMTX and `stream.py --input camera` first; stop the other fake camera."""
import argparse
import os
import statistics
import subprocess
import sys
import threading
import time

import numpy as np

from enhance import frames
from stream import read_env

W, H, BITS, BOX = 1920, 1080, 32, 48


def stamp(frame, value):
    for i in range(BITS):
        frame[:BOX, i * BOX:(i + 1) * BOX] = 255 if value >> i & 1 else 0


def read_stamp(gray):
    centre = BOX // 2
    return sum(1 << i for i in range(BITS) if gray[centre, i * BOX + centre] > 127)


def now_ms():
    return int(time.monotonic() * 1000) & 0xFFFFFFFF


def camera(source, url, stop):
    pictures = []
    for frame in frames(source):
        pictures.append(frame)
        if len(pictures) == 60:
            break
    proc = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
         "-r", "30", "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-tune", "zerolatency",
         "-g", "30", "-b:v", "8M", "-pix_fmt", "yuv420p", "-f", "rtsp",
         "-rtsp_transport", "tcp", url], stdin=subprocess.PIPE)
    due, i = time.monotonic(), 0
    while not stop.is_set() and proc.poll() is None:
        frame = pictures[i % len(pictures)].copy()
        stamp(frame, now_ms())
        proc.stdin.write(frame.tobytes())
        i += 1
        due += 1 / 30
        time.sleep(max(0, due - time.monotonic()))
    proc.stdin.close()
    proc.wait()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", default="data/lowlight_stream.mp4")
    ap.add_argument("--seconds", type=int, default=30)
    a = ap.parse_args()
    read_env()
    try:
        publish, view = os.environ["PUBLISH_PASS"], os.environ["VIEW_PASS"]
    except KeyError:
        sys.exit("Passwords are not set (see .env)")

    stop = threading.Event()
    sender = threading.Thread(target=camera, daemon=True,
                              args=(a.input, f"rtsp://publisher:{publish}@127.0.0.1:8554/source", stop))
    sender.start()
    time.sleep(10)          # let the camera and stream.py connect and settle

    reader = subprocess.Popen(
        ["ffmpeg", "-nostdin", "-v", "error", "-fflags", "nobuffer", "-flags", "low_delay",
         "-threads", "1", "-rtsp_transport", "tcp",
         "-i", f"rtsp://viewer:{view}@127.0.0.1:8554/cam",
         "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "gray", "-"],
        stdout=subprocess.PIPE)
    delays, start = [], time.monotonic()
    while time.monotonic() - start < a.seconds:
        data = reader.stdout.read(W * H)
        if len(data) < W * H:
            break
        delay = (now_ms() - read_stamp(np.frombuffer(data, np.uint8).reshape(H, W))) & 0xFFFFFFFF
        if time.monotonic() - start > 3 and delay < 60000:    # skip start-up frames
            delays.append(delay)
    reader.kill()
    stop.set()
    sender.join(timeout=5)

    if not delays:
        sys.exit("No frames measured. Is stream.py --input camera running?")
    delays.sort()
    print(f"frames measured: {len(delays)}")
    print(f"delay median {statistics.median(delays):.0f} ms, "
          f"95th percentile {delays[int(0.95 * (len(delays) - 1))]} ms, "
          f"range {delays[0]} to {delays[-1]} ms")


if __name__ == "__main__":
    main()
