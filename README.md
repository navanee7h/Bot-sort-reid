# Local person-tracking POC

This app uses lightweight YOLO11s for person detection and Ultralytics BoT-SORT
for tracking. BoT-SORT uses the dedicated `yolo26n-reid.onnx` appearance encoder
on CUDA, configured in `trackers/botsort_reid.yaml`.
`reid.py` stores averaged appearance embeddings in a local SQLite gallery. It
can store both body embeddings and InsightFace face embeddings under the same
durable `person_id`. Face matches win when a clear face is visible; body ReID is
the fallback when face is absent.

## Folder structure

```text
person_tracking_poc/
|-- main.py                 # CLI and pipeline orchestration
|-- detector.py             # YOLO model ownership and inference settings
|-- tracker.py              # persistent BoT-SORT adapter
|-- body_reid.py            # optional OSNet / OSNet-AIN body embeddings
|-- face_reid.py            # optional InsightFace face embeddings
|-- reid.py                 # future permanent-identity hook
|-- video_source.py         # video/webcam/RTSP ingestion and FPS limiting
|-- utils.py                # rendering, CSV, config, output video
|-- smoke_test.py           # short CUDA + tracking validation
|-- identity_smoke_test.py  # persistent-gallery validation
|-- config.yaml             # model/video defaults
|-- requirements.txt
|-- requirements-identity.txt # optional InsightFace + OSNet dependencies
|-- trackers/
|   `-- botsort_reid.yaml   # BoT-SORT and short-term ReID tuning
`-- outputs/                # generated automatically
```

## Windows + RTX 5060 environment

The RTX 5060 needs a modern CUDA build. The commands below use the verified
PyTorch 2.7.1 CUDA 12.8 wheels. A separate CUDA Toolkit is not required; the
NVIDIA display driver and PyTorch wheel provide what this POC needs.

If `botsort_env` already exists, do not remove it until you are sure it contains
nothing you need. The current repository setup also has a working GPU environment
named `botsort_gpu`, which can run this POC directly. To create the specifically
requested environment name from scratch:

```powershell
conda deactivate
conda env remove -n botsort_env       # destructive: only if the old env is disposable
conda create -n botsort_env python=3.10 -y
conda activate botsort_env

python -m pip install --upgrade pip
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
cd C:\Users\Midhun\Desktop\tracking\BoT-SORT\person_tracking_poc
python -m pip install -r requirements.txt
```

Optional stronger identity modules:

```powershell
cd C:\Users\Midhun\Desktop\tracking\BoT-SORT\person_tracking_poc
python -m pip install -r requirements-identity.txt
```

On Windows, install Torchreid/OSNet separately because its setup imports NumPy
during build:

```powershell
python -m pip install numpy setuptools wheel Cython
python -m pip install --no-build-isolation git+https://github.com/KaiyangZhou/deep-person-reid.git
```

If Windows shows an OpenMP duplicate-runtime warning when importing Torch,
OpenCV, or InsightFace, this app sets `KMP_DUPLICATE_LIB_OK=TRUE` at startup.
For one-off shell tests, use:

```powershell
$env:KMP_DUPLICATE_LIB_OK="TRUE"
```

Verify CUDA:

```powershell
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

Expected: `2.7.1+cu128`, `True`, and `NVIDIA GeForce RTX 5060`.

This checkout already contains MOT17 frames, so it can run an end-to-end check:

```powershell
python smoke_test.py
```

## Run a video

The first run downloads `yolo11s.pt` and `yolo26n-reid.onnx` automatically.

```powershell
conda activate botsort_gpu
cd C:\Users\Midhun\Desktop\tracking\BoT-SORT\person_tracking_poc
python main.py --source "C:\videos\input.mp4" --camera-id lobby
```

For a quick headless test:

```powershell
python main.py --source "C:\videos\input.mp4" --camera-id lobby --no-display --max-frames 100
```

## Run RTSP

```powershell
python main.py --source "rtsp://user:password@192.168.1.20:554/stream1" --camera-id entrance
```

Use `--no-display` when running unattended. Avoid putting real RTSP credentials
in source control or `config.yaml`.

## Output

By default the app writes:

```text
outputs/<camera-id>_tracked.mp4
outputs/<camera-id>_tracks.csv
```

CSV fields are frame number, source timestamp, camera ID, temporary track ID,
future permanent person ID, bounding-box coordinates, and confidence.

## Temporary tracks and persistent people

The overlay intentionally shows both values:

```text
Person P000001 | Track 47
```

`Track 47` may change after an exit or occlusion. `Person P000001` is recovered
from `data/identity_gallery.sqlite3` after five qualified observations and
survives exits and application restarts. The gallery is local and persistent.

The identity resolver now uses this priority:

```text
1. InsightFace face embedding, if a clear face is visible
2. OSNet-AIN body embedding, if body_reid.enabled is true
3. BoT-SORT's internal ReID embedding as fallback
```

When OSNet is enabled, the persistent gallery uses OSNet body embeddings only.
It does not mix OSNet vectors with BoT-SORT's internal ReID vectors, because
different ReID models can produce same-sized but incompatible embeddings.

The resolver also revalidates already-assigned tracks. If BoT-SORT temporarily
swaps `Track 5` from one person to another, repeated face/body disagreement
breaks the stale `Track 5 -> Person Pxxxxx` mapping and forces re-identification
instead of dragging the old permanent ID onto the new person.

SQLite tables:

```text
identities                  # durable person rows
identity_embeddings         # body embeddings
face_identity_embeddings    # face embeddings
```

To enable OSNet-AIN after installing Torchreid, edit `config.yaml`:

```yaml
body_reid:
  enabled: true
  model_name: osnet_ain_x1_0
```

InsightFace is controlled separately:

```yaml
face_reid:
  enabled: true
  model_pack: buffalo_s
```

To deliberately erase all learned identities and start over, stop the app and
remove these files if present:

```powershell
Remove-Item .\data\identity_gallery.sqlite3 -ErrorAction SilentlyContinue
Remove-Item .\data\identity_gallery.sqlite3-wal -ErrorAction SilentlyContinue
Remove-Item .\data\identity_gallery.sqlite3-shm -ErrorAction SilentlyContinue
```

Tune `identity.similarity_threshold` using your camera footage. It is currently
`0.60`, calibrated conservatively from observed seated/standing re-entry. Raising it
reduces false matches but creates more new people; lowering it recovers more
returning people but can merge similarly dressed individuals.

If review confirms two IDs are the same person, merge them while the app is
stopped (the utility creates a timestamped database backup automatically):

```powershell
python merge_identities.py --keep P000002 --merge P000003
```

## Tuning and limitations

- `track_buffer: 90` keeps a lost track alive for brief occlusions. Increasing it
  can preserve IDs longer but can also attach an old ID to the wrong person.
- `appearance_thresh` controls how strict appearance matching is. Start at 0.65;
  test with your actual camera angle and clothing.
- The tracker quality section requires three observations before displaying a new
  ID, rejects face/hand-shaped boxes, and suppresses nested duplicate detections.
  If it hides a crouching or heavily cropped person, reduce `min_aspect_ratio` in
  `config.yaml` gradually (for example, from `1.15` to `0.9`).
- `new_track_thresh: 0.60` prevents weak body-part detections from immediately
  creating identities while retaining low-confidence detections to recover an
  existing track.
- Body appearance is not a guaranteed biometric identity. Clothing changes,
  severe pose/view changes, low resolution, and similarly dressed people can
  defeat it. Future face evidence can make high-confidence matches stronger.
- For 2-4 cameras, create one independent detector/tracker pipeline per camera.
  Start with separate processes so each camera has isolated tracker state. At
  640px and 8 FPS, monitor VRAM with `nvidia-smi`; reduce `image_size`, FPS, or
  disable separate-model ReID if memory becomes tight.

## Windows troubleshooting

- `torch.cuda.is_available() == False`: confirm the active environment with
  `where python`, then reinstall Torch from the CUDA 12.8 index shown above.
- `no kernel image` / unsupported GPU architecture: an old CUDA 11 Torch build
  cannot run RTX 50-series GPUs. Use the CUDA 12.8 wheel.
- RTSP will not open: test the URL in VLC, confirm the camera transport and
  credentials, and allow Python through Windows Firewall.
- Delayed RTSP video: use the camera's substream, H.264, 640-960px resolution,
  and 5-10 FPS. OpenCV buffering varies by camera/FFmpeg build.
- Output MP4 is empty: let the app process at least one frame and exit normally;
  try codec `MJPG` with an `.avi` output if `mp4v` is unavailable.
- IDs still switch: improve lighting/detection confidence, avoid aggressive frame
  skipping, increase `track_buffer`, and test a dedicated person-ReID model. No
  tracker can guarantee permanent identity from geometry alone.
