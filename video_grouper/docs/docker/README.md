# Docker Setup for Soccer-Cam

This document explains how to run Soccer-Cam in Docker on Linux (or Windows via Docker Desktop's WSL2 backend). It covers:

- [Quick start](#quick-start) — get the pipeline running, no ball detection
- [Volume mounts](#volume-mounts) — where data goes in and out
- [Ball detection (homegrown ONNX, GPU-capable)](#ball-detection-homegrown-onnx-gpu-capable) — the licensed inference path
- [GPU acceleration](#gpu-acceleration) — when the container should use a CUDA GPU
- [Troubleshooting](#troubleshooting)

---

## Quick start

Two paths: configure via the in-container web UI, or edit `config.ini` by hand.

### Path A: configure from your browser (recommended)

```bash
# 1. Empty shared_data is fine -- the wizard creates config.ini for you.
mkdir -p shared_data

# 2. Build (or pull) and start.
docker compose build
docker compose up -d

# 3. Open the onboarding wizard. Map the UI port first if it's not already
#    in your compose file (see "Headless sign-in via the in-container web
#    server" below for the `ports: 8765:8765` snippet).
#    Then in your browser: http://localhost:8765/setup
#
#    The wizard walks through camera / storage / YouTube / NTFY / integration
#    settings and writes /app/shared_data/config.ini. After setup, the same
#    server hosts /config for ongoing edits and / (the dashboard) for
#    pipeline status.

# 4. Watch the logs
docker compose logs -f soccer-cam
```

### Path B: hand-edit `config.ini`

```bash
mkdir -p shared_data
cp video_grouper/config.ini.dist shared_data/config.ini
# edit shared_data/config.ini: set [CAMERA.default] device_ip / username / password,
# [YOUTUBE] credentials, etc. The default [STORAGE] path = ./shared_data
# is correct -- it resolves to /app/shared_data inside the container.
# Make sure [PIPELINE] enabled = false (default) for now.

docker compose build
docker compose up -d
docker compose logs -f soccer-cam
```

The container polls the camera, downloads new clips, combines/trims them, prompts for game start/end via NTFY, and uploads to YouTube. Standard pipeline.

To rebuild from a specific version tag:

```bash
docker build \
  --build-arg VERSION=1.0.0 \
  --build-arg BUILD_NUMBER=123 \
  -t soccer-cam -f video_grouper/Dockerfile .
```

---

## Volume mounts

The default `docker-compose.yaml` mounts one path:

```yaml
volumes:
  - ./shared_data:/app/shared_data
```

The container's working directory is `/app`, and the app's default
shared-data location resolves to `<cwd>/shared_data` = `/app/shared_data`,
so this single mount covers config, state, and tokens.

What lives where:

| Path inside container | Holds |
|---|---|
| `/app/shared_data/config.ini` | Application configuration |
| `/app/shared_data/<game>/` | Per-game video directory (downloaded clips, combined MP4, trimmed MP4, `state.json`, **and the ball-tracking outputs `detections.json` + `trajectory.json` if enabled**) |
| `/app/shared_data/*_queue_state.json` | Persisted async queues (download / video / upload / ball-tracking) |
| `/app/shared_data/ttt/tokens.json` | Cached TTT session (access + refresh tokens) (see ball detection below) |

**There is no separate "output" volume** — ball detection writes its `detections.json` and `trajectory.json` into the same per-game directory as the input video. Mount whatever directory tree holds your games; outputs land alongside inputs.

The files that hold passwords and sign-ins (`config.ini` and the token files) are readable only by their owner. They keep the owner they have, and new ones get the owner of the mounted folder, so you can still edit them on the host.

If your game videos live elsewhere (e.g., a NAS mount), change `STORAGE.path` in `config.ini` to wherever you mount it (e.g., `/mnt/games`) and add the matching volume to compose.

---

## Ball detection (homegrown ONNX, GPU-capable)

Soccer-cam ships a homegrown ball-detection pipeline that runs ONNX models via onnxruntime. Both `field_detect` (field boundary) and `ball_detect` (ball detection) work with no account required: each uses `model_path` if set, then a licensed model only when `model_key` is set, and otherwise its openly published public model — a soccer-cam GitHub release asset (GPL-3.0) pinned by sha256, downloaded once into `<STORAGE.path>/model_cache/` and verified. Set `public_model_url` empty to turn the public download off. Person observations use the bundled `person.onnx` model by default.

Optional licensed models can still be fetched via a Team Tech Tools account by setting `model_key` (decrypted in memory, cached encrypted in `<STORAGE.path>/model_cache/` by sha256).

### Prerequisites

1. A Team Tech Tools account (`https://teamtechtools.com`) with the ball-detection entitlement.
2. The encrypted model artifact accessible from where the container runs. Public release URLs:
   - `https://github.com/mblakley/soccer-cam/releases/download/model-vX.Y.Z/model-vX.Y.Z.enc`
   - The container fetches this URL automatically — you don't need to download it manually.
3. (Optional) An NVIDIA GPU exposed to the container. CPU works too, just slower; see [GPU acceleration](#gpu-acceleration).

### Configure `config.ini`

Two sections need to be set up. Replace the placeholder values with your TTT credentials.

```ini
[PIPELINE]
enabled = true
# Ordered step ids. Each needs a matching [PIPELINE.<id>] section below; a
# listed step with no section is skipped.
steps = stitch, detect, track, render

[PIPELINE.stitch]
type = stitch_correct

[PIPELINE.detect]
type = detect
# Triggers the licensed/encrypted path (vs. local plaintext model_path for testing)
model_key = premium.video.ball_detection
device = cuda:0           # cuda:0 prefers GPU; falls back to CPU automatically. Use 'cpu' to force CPU.

[PIPELINE.track]
type = track

[PIPELINE.render]
type = render

[TTT]
enabled = true
# api_base_url = https://...   # optional; defaults to the build's TTT address
# plugin_signing_public_keys = ["...hex..."]   # optional override; default ships in code
```

Soccer-cam knows only TTT's API address. You sign in once from the dashboard; the session (with a refresh token) is stored in `/app/shared_data/ttt/tokens.json` and refreshed automatically. There is no TTT password in `config.ini`.

### Signing in to TTT

The container serves a status dashboard at `/` with a **Sign in to Team Tech Tools** button. It opens TTT's own sign-in page (every method TTT offers: Google and other providers, email code or magic link), asks you to approve this camera, and returns to the container's `/ttt/callback` with a one-time code that soccer-cam redeems for its session (OAuth authorization code + PKCE).

TTT only sends that code back to a **loopback** address, so open the dashboard from the machine running the container, at `http://localhost:8765`. From another computer, tunnel the port first (`ssh -L 8765:localhost:8765 <host>`) and open `http://localhost:8765` locally. Opening it by LAN IP shows a message explaining this instead of a sign-in button that can't finish.

Set in `config.ini`:

```ini
[TTT]
enabled = true
auth_server_enabled = true
auth_server_bind = 127.0.0.1
auth_server_port = 8765
```

In `docker-compose.yaml`, uncomment the port mapping for the `soccer-cam` service:

```yaml
    ports:
      - "8765:8765"
```

Then:

```bash
docker compose up -d
```

Open `http://localhost:8765` and click **Sign in to Team Tech Tools**. On success `shared_data/ttt/tokens.json` appears; running parts of the pipeline pick it up on their next TTT call, no restart needed.

**Security model.** The auth server is unauthenticated — anyone who can reach the port becomes the signed-in TTT user. The defaults keep that local: `bind = 127.0.0.1` inside the container, exposed only via the explicit Docker port mapping above. Don't change `auth_server_bind` to `0.0.0.0` or expose `8765` on a non-trusted network.

### Run

CPU mode (works everywhere):

```bash
docker compose up -d
```

GPU mode (requires NVIDIA Container Toolkit on the host; Docker Desktop on Windows ships it):

```bash
docker run --rm --gpus all \
  -v $(pwd)/shared_data:/app/shared_data \
  soccer-cam
```

Or, to keep using `docker compose` with GPU, append a `deploy.resources.reservations.devices` block to your local `docker-compose.yaml` (it's intentionally not in the default — see [GPU acceleration](#gpu-acceleration)).

### What happens at runtime

When a game reaches the ball-tracking stage:

1. `TTTApiClient` loads tokens from `/app/shared_data/ttt/tokens.json` (or signs in with email/password if no tokens yet).
2. `SecureLoader.acquire("premium.video.ball_detection")` calls `POST {api_base_url}/api/models/premium.video.ball_detection/license` with the JWT.
3. TTT returns a signed license + the AES-GCM key.
4. `SecureLoader` downloads the `.enc` artifact from `artifact_url` (the GitHub release), verifies the SHA-256, and decrypts in memory.
5. The decrypted ONNX model is loaded into `onnxruntime.InferenceSession` with the available execution providers (`[CUDA, CPU]` if GPU exposed, `[CPU]` otherwise).
6. The detect stage runs `detect_balls()` per frame, writing `detections.json` to the game directory.
7. The track stage consumes `detections.json` and writes `trajectory.json`.
8. The render stage produces the broadcast-perspective output video.

Plaintext model bytes never touch the disk.

### Verify it actually loaded the model and picked the right execution provider

After a game runs through, check the logs:

```bash
docker compose logs soccer-cam | grep -E "ONNX session using|licensed.*tier"
# Expected on a GPU host:
#   detect: licensed premium.video.ball_detection v0.1.0 (premium, provider=CUDAExecutionProvider)
#   ONNX session using: ['CUDAExecutionProvider', 'CPUExecutionProvider']
# Expected on a CPU host:
#   detect: licensed premium.video.ball_detection v0.1.0 (premium, provider=CPUExecutionProvider)
#   ONNX session using: ['CPUExecutionProvider']
```

And confirm outputs landed in the per-game directory:

```bash
ls -la shared_data/<your-game>/
# detections.json    <- per-frame detections
# trajectory.json    <- smoothed ball track
```

### Local testing without TTT licensing

For development, skip TTT and point at a plain ONNX file:

```ini
[PIPELINE.detect]
type = detect
model_path = /models/ball_detector.onnx   # plain .onnx, no encryption
device = cuda:0
# leave model_key unset
```

Add a volume mount for the model directory:

```yaml
volumes:
  - ./models:/models:ro
```

This bypasses `SecureLoader` entirely — useful for inference tuning or running against a custom model.

---

## GPU acceleration

The image is GPU-capable. When CUDA is available inside the container, ball detection runs on the GPU. Otherwise it falls back to `CPUExecutionProvider`. **Same image either way** — no `:gpu`/`:cpu` tag split.

### Prerequisites for GPU

- **Linux host:** NVIDIA driver + [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html).
- **Windows host (Docker Desktop):** current NVIDIA Windows driver. Docker Desktop ships the WSL2 GPU passthrough preinstalled — nothing to install inside WSL.

Sanity-check the host can expose its GPU to a container:

```bash
docker run --rm --gpus all nvidia/cuda:12.6.3-base-ubuntu22.04 nvidia-smi
```

If the GPU table prints, the host is configured.

### Adding GPU to compose

The default `docker-compose.yaml` does **not** request a GPU because compose hard-fails on hosts without an NVIDIA runtime. To use GPU under compose, add this to your local override:

```yaml
services:
  soccer-cam:
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]
```

Or pass `--gpus all` to `docker run` directly (works on every host with the toolkit installed).

### Forcing CPU on a GPU host

Two ways:

- Drop `--gpus all` (or remove the `deploy.resources` block) — the container won't see the GPU.
- Set `device = cpu` in `[PIPELINE.detect]` — the inference session is built with CPU-only providers regardless of host.

---

## Troubleshooting

### `nvidia-container-cli: initialization error: WSL environment detected but no adapters were found`

The host doesn't have a usable NVIDIA driver. On Windows, install the latest NVIDIA Game Ready / Studio driver and restart Docker Desktop. Or just run without `--gpus all` — ORT will use CPU.

### `detect: model_key is set but TTT integration is disabled`

`[PIPELINE.detect] model_key` is set but `[TTT] enabled` is `false`. Either flip TTT on (and configure credentials) or use `model_path` instead for local testing.

### `License signature did not validate against any known key`

The container's `plugin_signing_public_keys` doesn't include the key the TTT backend signed the license with. Either:

- The default in code is stale — check for a soccer-cam release that ships the new key, or
- Your TTT instance is signing with a non-default key — set `[TTT] plugin_signing_public_keys = ["<hex>"]` to override.

### `Artifact SHA-256 does not match license manifest`

The `.enc` artifact at `artifact_url` was modified or replaced after the license was issued. Re-acquire (clear `/app/shared_data/ttt/tokens.json` and restart so a fresh license is requested).

### `Configuration file not found at /app/shared_data/config.ini`

The `./shared_data:/app/shared_data` volume isn't mounted, or `config.ini` isn't inside it. Make sure `./shared_data/config.ini` exists on the host before `docker compose up`.

### Container starts but `ONNX session using` never appears in logs

Ball-tracking only runs once a game reaches the `trimmed` state. If you don't have a fully-downloaded game yet, no inference will happen. Check the queue state files in `/app/shared_data/` to see what stage games are at.
