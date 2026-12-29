"""Connect to a live stream with a PyAV decode loop and report codec, size,
keyframe interval and time to the first decoded frame."""
import argparse
import os
import sys
import time
from pathlib import Path

import av


def read_env(path=".env"):
    if Path(path).exists():
        for line in Path(path).read_text().splitlines():
            key, found, value = line.partition("=")
            if found:
                os.environ.setdefault(key.strip(), value.strip())


def probe(url, seconds):
    options = {"rtsp_transport": "tcp"} if url.startswith("rtsp") else {}
    start = time.perf_counter()
    first, size, keys, count = None, None, [], 0
    with av.open(url, options=options, timeout=10) as container:
        stream = container.streams.video[0]
        codec = stream.codec_context.name
        for packet in container.demux(stream):
            for frame in packet.decode():
                if first is None:
                    first = time.perf_counter() - start
                    size = f"{frame.width}x{frame.height}"
                if frame.key_frame:
                    keys.append(count)
                count += 1
            if time.perf_counter() - start > seconds:
                break
        rate = float(stream.average_rate or 0)
    if first is None:
        sys.exit("No frame decoded")
    gaps = [b - a for a, b in zip(keys, keys[1:])]
    print(f"codec: {codec}")
    print(f"resolution: {size}")
    print(f"frame rate: {rate:.1f} fps")
    print(f"keyframe interval: {max(set(gaps), key=gaps.count) if gaps else 'not seen'} frames")
    print(f"time to first decoded frame: {first:.2f} s")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--path", default="source", help="MediaMTX path: source or cam")
    ap.add_argument("--url", help="any other stream address (for example a public test stream)")
    ap.add_argument("--seconds", type=float, default=8)
    a = ap.parse_args()
    url = a.url
    if not url:
        read_env()
        password = os.environ.get("VIEW_PASS")
        if not password:
            sys.exit("VIEW_PASS is not set (see .env)")
        url = f"rtsp://viewer:{password}@127.0.0.1:8554/{a.path}"
    try:
        probe(url, a.seconds)
    except av.error.FFmpegError as error:          # do not print the address: it has a password
        sys.exit(f"Could not read the stream: {type(error).__name__}")


if __name__ == "__main__":
    main()
