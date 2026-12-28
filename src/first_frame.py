"""Time from connecting to the stream until the first decoded frame."""
import argparse
import os
import statistics
import subprocess
import sys
import time

from stream import read_env


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--server", default="127.0.0.1:8554/cam")
    ap.add_argument("--runs", type=int, default=5)
    a = ap.parse_args()

    read_env()
    password = os.environ.get("VIEW_PASS")
    if not password:
        sys.exit("VIEW_PASS is not set (see .env)")
    command = ["ffmpeg", "-nostdin", "-v", "fatal", "-rtsp_transport", "tcp",
               "-i", f"rtsp://viewer:{password}@{a.server}", "-frames:v", "1", "-f", "null", "-"]

    times = []
    for run in range(a.runs):
        start = time.perf_counter()
        if subprocess.run(command, timeout=30).returncode != 0:
            sys.exit("Could not read the stream. Are the server and stream.py running?")
        times.append(time.perf_counter() - start)
        print(f"run {run + 1}: {times[-1]:.2f} s")
        time.sleep(1.3)        # so that runs start at different points between keyframes
    print(f"median: {statistics.median(times):.2f} s  "
          f"(range {min(times):.2f} to {max(times):.2f} s)")


if __name__ == "__main__":
    main()
