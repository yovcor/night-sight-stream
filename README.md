# Night Sight Stream

Takes a low-light version of a security camera clip, enhances it, compares H.264 with H.265,
and streams the result live. Tested on Ubuntu 24.04 (WSL2), Python 3.12, FFmpeg 6.1,
MediaMTX 1.23.0, on an Intel i7-1355U laptop.

## Quick start (about 10 minutes, depending on your connection)

All commands run from the repository folder.

### 1. Install

```bash
sudo apt update && sudo apt install -y git ffmpeg python3-venv libgl1 libglib2.0-0 openssl wget
git clone https://github.com/yovcor/night-sight-stream.git && cd night-sight-stream
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

mkdir -p ~/mediamtx
wget -qO- https://github.com/bluenviron/mediamtx/releases/download/v1.23.0/mediamtx_v1.23.0_linux_amd64.tar.gz | tar xz -C ~/mediamtx
```

### 2. Get the footage (262 MB)

```bash
mkdir -p data
KEY=$(aws s3 ls --no-sign-request --recursive s3://mevadata-public-01/drops-123-r13/2018-03-15/ \
      | grep '15-00-00.15-05-00.school.G336.r13.avi' | awk '{print $4}' | head -1)
aws s3 cp --no-sign-request "s3://mevadata-public-01/$KEY" data/
sha256sum data/*.avi
# expected: c4e1473845a2cb1445b2637d34e51fc1912dd2ca93521c738dd42e065329cacc
```

### 3. Make the test videos and enhance

```bash
python src/degrade.py        # data/reference.mkv and data/lowlight.mkv (lossless, large)
python src/enhance.py        # data/enhanced.mkv, prints time per step
ffmpeg -y -i data/lowlight.mkv -c:v libx264 -preset veryfast -crf 18 -pix_fmt yuv420p data/lowlight_stream.mp4
```

Switch steps on or off in `config.yaml`, or with `--enable` / `--disable`, for example
`python src/enhance.py --disable denoise --output data/no_denoise.mkv`.

### 4. Stream it

Create local passwords (kept out of Git):

```bash
P=$(openssl rand -hex 12); V=$(openssl rand -hex 12)
printf 'PUBLISH_PASS=%s\nVIEW_PASS=%s\n' "$P" "$V" > .env
sed "s/CHANGE_ME_PUBLISH/$P/; s/CHANGE_ME_VIEW/$V/" mediamtx.example.yml > mediamtx.yml
chmod 600 .env mediamtx.yml
```

Terminal 1, the server:

```bash
~/mediamtx/mediamtx mediamtx.yml
```

Terminal 2, the program:

```bash
source .venv/bin/activate
python src/stream.py --input data/lowlight_stream.mp4        # add --codec h265 for H.265
```

Watch it with user `viewer` and the `VIEW_PASS` value from `.env`:

- VLC: `rtsp://127.0.0.1:8554/cam`
- Browser (H.264): `http://127.0.0.1:8889/cam`

## Live camera input

Terminal 3 plays the part of the camera:

```bash
ffmpeg -y -i data/lowlight_stream.mp4 -c:v libx264 -b:v 8M -g 30 -bf 0 data/camera.mp4
set -a; source .env; set +a
ffmpeg -re -stream_loop -1 -i data/camera.mp4 -c copy -f rtsp -rtsp_transport tcp \
  "rtsp://publisher:$PUBLISH_PASS@127.0.0.1:8554/source"
```

Terminal 2: `python src/stream.py --input camera`. It reconnects by itself if the camera stops.

`python src/live_probe.py --path source` reports codec, resolution, keyframe interval and time to
first frame. Use `--url` for another stream.

## Reproduce the measurements

Run after step 3. Some take several minutes. Outputs go to `results/`.

| Command | What it measures |
|---|---|
| `python src/diagnose.py` | Problems in the low-light video |
| `python src/enhance.py --ablation` | Effect of each step |
| `python src/encode.py` | H.264 against H.265 |
| `python src/inspect_stream.py` | Frame types, parameter sets, decode speed |
| `python src/packet_loss.py` | Damage from a lost frame |
| `CRF=32 python src/smart_encode.py` | H.265+ approximation |
| `python src/final_measure.py` | Quality, compression, worst area |
| `python src/first_frame.py` | Time to first frame (server and stream running) |
| `python src/delay.py` | End-to-end delay (server and `stream.py --input camera` running; stop the terminal 3 camera) |
| `pytest -q` | Unit tests |

## Result clip

`results/clips/lowlight_vs_enhanced.mp4` shows low light (left) and enhanced (right). To rebuild it:

```bash
mkdir -p results/clips
ffmpeg -y -ss 5 -t 10 -i data/lowlight.mkv -ss 5 -t 10 -i data/enhanced.mkv \
  -filter_complex "[0:v]scale=640:-2[a];[1:v]scale=640:-2[b];[a][b]hstack" \
  -c:v libx264 -crf 23 -pix_fmt yuv420p results/clips/lowlight_vs_enhanced.mp4
```

## Security notes

The server listens only on 127.0.0.1. Do not forward its ports. RTSP here is not encrypted, and
FFmpeg takes the password in the URL, so other local users could see it in the process list.

## Credits

Video: [MEVA dataset](https://mevadata.org) by Kitware and IARPA, licensed CC BY 4.0. The clips were
cut, darkened, recoloured, noised and enhanced. Source video files are not included in this repository.

AI tools: Claude (Anthropic) was used for planning, code, debugging, interpreting results and drafting
the documents.
