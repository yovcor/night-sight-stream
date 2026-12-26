import argparse
import subprocess

NIGHT_STEP = ("eq=brightness=-0.15:contrast=0.6,colorbalance=rm=0.12:bm=-0.10,"
              "noise=alls=22:allf=t:all_seed=42,format=yuv420p")


def run(args):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args], check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--clip", default="data/2018-03-15.15-00-00.15-05-00.school.G336.r13.avi")
    ap.add_argument("--start", default="00:03:15")
    a = ap.parse_args()
    run(["-ss", a.start, "-i", a.clip, "-t", "40", "-an",
         "-c:v", "libx264", "-qp", "0", "-pix_fmt", "yuv420p", "data/reference.mkv"])
    run(["-i", "data/reference.mkv", "-vf", NIGHT_STEP,
         "-c:v", "libx264", "-qp", "0", "data/lowlight.mkv"])
    print("Wrote data/reference.mkv and data/lowlight.mkv")


if __name__ == "__main__":
    main()
