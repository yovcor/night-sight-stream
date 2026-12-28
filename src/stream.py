"""Enhance the video live and publish it to MediaMTX over RTSP."""
import argparse
import os
import queue
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import cv2
import yaml

from enhance import Pipeline, frames

FPS = 30


def read_env(path=".env"):
    """Load KEY=value lines, without replacing variables that are already set."""
    if Path(path).exists():
        for line in Path(path).read_text().splitlines():
            key, found, value = line.partition("=")
            if found:
                os.environ.setdefault(key.strip(), value.strip())


def read_ahead(path):
    """Decode in a second thread, so decoding and enhancing run at the same time."""
    buffer = queue.Queue(maxsize=8)

    def worker():
        while True:                                       # loop the file like a camera
            for frame in frames(path):
                buffer.put(frame)

    threading.Thread(target=worker, daemon=True).start()
    while True:
        yield buffer.get()


def read_camera(url):
    """Read a live RTSP source: keep only fresh frames and reconnect if it drops."""
    os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
    safe = re.sub(r"//[^@/]*@", "//", url)                # never print the password
    buffer = queue.Queue(maxsize=2)

    def worker():
        delay = 1
        while True:
            cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG,
                                   [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000,
                                    cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000])
            ok, frame = cap.read()
            if ok:
                print(f"Camera connected: {safe}", flush=True)
                delay = 1
            while ok:
                if buffer.full():                         # drop the oldest, to limit delay
                    try:
                        buffer.get_nowait()
                    except queue.Empty:
                        pass
                buffer.put(frame)
                ok, frame = cap.read()
            cap.release()
            print(f"Camera unavailable, retrying in {delay} s", flush=True)
            time.sleep(delay)
            delay = min(delay * 2, 30)                    # 1, 2, 4, 8, 16, 30 s

    threading.Thread(target=worker, daemon=True).start()
    last = None
    while True:
        try:
            last = buffer.get(timeout=1)
        except queue.Empty:
            if last is None:
                continue                                  # nothing received yet
        yield last                                        # repeats the last frame during a drop


def write_behind(pipe_in):
    """Send frames to FFmpeg in a third thread, so enhancing never waits for the encoder."""
    buffer = queue.Queue(maxsize=8)

    def worker():
        while True:
            data = buffer.get()
            if data is None:
                break
            try:
                pipe_in.write(data)
            except (BrokenPipeError, ValueError):
                break

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    return buffer, thread


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", default="data/lowlight.mkv")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--codec", default="h264", choices=["h264", "h265"])
    ap.add_argument("--server", default="127.0.0.1:8554/cam")
    ap.add_argument("--seconds", type=float, default=0, help="stop after this time (0 = never)")
    a = ap.parse_args()

    read_env()
    password = os.environ.get("PUBLISH_PASS")
    if not password:
        sys.exit("PUBLISH_PASS is not set (see .env)")
    with open(a.config) as f:
        pipe = Pipeline(yaml.safe_load(f))

    if a.input == "camera":                               # the simulated camera on this PC
        view = os.environ.get("VIEW_PASS")
        if not view:
            sys.exit("VIEW_PASS is not set (see .env)")
        a.input = f"rtsp://viewer:{view}@127.0.0.1:8554/source"

    if a.input.startswith("rtsp://"):
        source = read_camera(a.input)
        height, width = next(source).shape[:2]            # waits for the first frame
    else:
        cap = cv2.VideoCapture(a.input)
        if not cap.isOpened():
            sys.exit(f"Cannot open {a.input}")
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        source = read_ahead(a.input)
    size = f"{width}x{height}"

    # both codecs: a keyframe every second and no B-frames
    codecs = {
        "h264": ["-c:v", "libx264", "-preset", "veryfast", "-tune", "zerolatency",
                 "-g", "30", "-bf", "0"],
        "h265": ["-c:v", "libx265", "-preset", "veryfast", "-tune", "zerolatency",
                 "-x265-params", "keyint=30:min-keyint=30:bframes=0:repeat-headers=1:log-level=error"],
    }
    # an argument list, never a shell string
    command = [
        "ffmpeg", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", size, "-r", str(FPS),
        "-use_wallclock_as_timestamps", "1", "-i", "-",
        *codecs[a.codec], "-pix_fmt", "yuv420p",
        "-b:v", "2M", "-maxrate", "2M", "-bufsize", "1M", "-fps_mode", "passthrough",
        "-f", "rtsp", "-rtsp_transport", "tcp", f"rtsp://publisher:{password}@{a.server}",
    ]
    encoder = subprocess.Popen(command, stdin=subprocess.PIPE)
    print(f"Publishing {a.codec} to rtsp://{a.server} (Ctrl+C to stop)")   # password not printed

    start = next_frame = report = mark = time.perf_counter()
    count = 0
    spent = {"decode wait": 0.0, "enhance": 0.0, "encode wait": 0.0}
    buffer, writer = write_behind(encoder.stdin)
    try:
        for frame in source:
            t0 = time.perf_counter()
            data = pipe.process(frame).tobytes()
            t1 = time.perf_counter()
            while True:                                   # wait for room, unless FFmpeg died
                try:
                    buffer.put(data, timeout=1)
                    break
                except queue.Full:
                    if encoder.poll() is not None:
                        break
            t2 = time.perf_counter()
            if encoder.poll() is not None:
                sys.exit("FFmpeg stopped. Is MediaMTX running and is the password correct?")
            spent["decode wait"] += t0 - mark
            spent["enhance"] += t1 - t0
            spent["encode wait"] += t2 - t1
            count += 1
            next_frame = max(next_frame + 1 / FPS, t2)
            time.sleep(next_frame - t2)                   # do not run faster than 30 fps
            mark = time.perf_counter()
            if mark - report >= 5:
                parts = ", ".join(f"{k} {v * 1000 / count:.0f} ms" for k, v in spent.items())
                print(f"{count / (mark - report):.1f} fps  ({parts})", flush=True)
                report, count, spent = mark, 0, dict.fromkeys(spent, 0.0)
            if a.seconds and mark - start >= a.seconds:
                break
    except KeyboardInterrupt:
        pass
    finally:
        if encoder.poll() is None:
            try:
                buffer.put(None, timeout=5)
            except queue.Full:
                encoder.kill()
            writer.join(timeout=5)
        try:
            encoder.stdin.close()
        except BrokenPipeError:
            pass
        try:
            encoder.wait(timeout=5)
        except subprocess.TimeoutExpired:
            encoder.kill()


if __name__ == "__main__":
    status = 0
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped")
    except SystemExit as error:
        print(error, file=sys.stderr)
        status = 1
    sys.stdout.flush()
    sys.stderr.flush()
    # The camera thread may be inside OpenCV. A normal exit can then crash, so leave directly.
    os._exit(status)
