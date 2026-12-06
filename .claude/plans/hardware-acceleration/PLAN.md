# Hardware acceleration per device: plan (2026-12-05)

What runs where, per GPU vendor and device class, for the two heavy parts of processing a game:
**ball detection** (ONNX Runtime) and **video decode/encode** (PyAV). Processing stays on the
camera manager's own device; nothing here moves it to a server.

The budget throughout is DECISIONS 2026-12-04: a 90-minute game processed overnight, about 8 h.
A 90-minute game at 19.47 fps is 105,138 frames, 26,285 of them detected at stride 4.

Sections:
1. Phones and tablets (feasibility; no code)
2. Chromebooks (feasibility; no code)
3. Windows and Linux inference: what ships now, what comes next
4. Video decode and encode per vendor (plan; no code)

## 1. Phones and tablets: can a recent flagship process a whole game overnight?

**Short answer: on 2024-2025 Snapdragon phones, on paper yes, but only with tracked tiles
(EXP-BALL-75); full-frame detection does not fit. Nothing on a phone has been measured beyond
published per-tile times, so the first step is one experiment on one phone (below).** Processing
would stay on the camera manager's phone or tablet, as it does on their PC.

**Per stage, 90-minute 8K game (7680x2160 HEVC, 19.47 fps, about 20 Mbps), stride 4:**

| stage | how it would run on the phone | estimate | evidence |
|---|---|---|---|
| detection, full frame (60 tiles) | model B (512 tiles) on the NPU through ONNX Runtime's QNN provider | 8 Elite 8-11 h; 8 Gen 3 about 15 h | EXP-DEV-3: published 15-21 ms (8 Elite) and 29 ms (8 Gen 3) per tile, x60 x1.15 x26,285 |
| detection, tracked tiles (10-14) | same, on the tracked windows | 8 Elite 1.3-2.5 h; 8 Gen 3 2.4-3.4 h | same per-tile times; tile counts from EXP-DEV-5 / EXP-BALL-75 (in-frame share not yet confirmed) |
| decode, twice (detection, render) | MediaCodec hardware HEVC decode | about 0.3-0.6 h each if the decoder accepts 7680x2160 (see risks) | 8 Elite brief: "8K HDR video playback @ 60 FPS"; our stream is 323 Mpixel/s, a sixth of 8K60 and a third of 8K30. 8 Gen 3 brief gives no playback resolution |
| selection + camera plan | whole-game Viterbi + RTS smoother, learned selector | minutes | EXP-DEV-5: 107 s on the laptop CPU |
| render, 1080p H.264 | GPU warp (Vulkan/GLES), MediaCodec encode | under 1 h, decode-bound | EXP-DEV-5's adopted laptop path is 0.85 h; not measured on a phone |
| **total, tracked tiles** | | **8 Elite about 2.5-4.5 h; 8 Gen 3 about 3.5-5 h** | before thermal throttling |
| **total, full frame** | | **8 Elite about 9-12 h; 8 Gen 3 about 16 h** | does not meet 8 h |

**The bottleneck is detection on the NPU, then sustained heat.** At 60 tiles it is 8-15 h on its
own. With tracked tiles it is 1.3-3.4 h, and the open question becomes whether the phone keeps that
rate for hours. The only published sustained data is for phone GPUs running a language model,
and only for a few minutes: an iPhone 16 Pro lost 44% of its peak throughput within two
iterations, and a Galaxy S24 Ultra was stopped by the OS after six (arXiv 2603.23640, March 2026).
Nothing is published for an NPU over 30-60 minutes. Even a 2x slowdown keeps tracked tiles under
8 h on an 8 Elite. On an 8 Gen 3 it is borderline.

**Memory and storage** (a phone with 8-12 GB RAM):
- One decoded 8K NV12 frame is about 25 MB. A 12-frame ring for backfill is 0.3 GB (EXP-DEV-5).
  B is 121 MB fp32, 31 MB int8. The working set is well under 2 GB.
- Storage: the source is about 13.5 GB per game (20 Mbps x 5,400 s), and the 1080p render at
  8 Mbps another 5.4 GB. About 20 GB free per game.
- Getting the source onto the phone: the camera's recording has to be copied over Wi-Fi, which takes
  time of its own (not measured here).
- Android stops background work. Processing needs a foreground service, a wake lock, and the phone
  plugged in. On Android 15+, a `mediaProcessing` foreground service gets about 6 hours per 24 in
  the background (to be confirmed for the target API level). So the job checkpoints per stage
  (detection resumes from its last written frame) and finishes in the foreground or the next
  night, or it fits in 6 h. Tracked tiles do; full frame does not.

**Platform notes (checked against current docs, 2026-12-05):**
- **Android, Snapdragon:** ONNX Runtime's QNN provider runs on the Hexagon NPU on Android
  ("can be used on Android and Windows devices with Qualcomm Snapdragon SOC's"). Of B's operators,
  `GridSample`, `TopK` and `LayerNormalization` are listed; `GatherElements` and `Erf` are not, so
  they would run on the CPU between NPU partitions (EXP-DEV-3). NNAPI is deprecated since Android 15
  and was slower than the CPU on the Pixel 5a (EXP-DEV-1). It is not a route.
- **Android, MediaTek Dimensity and Google Tensor:** the NPU is reached through LiteRT's vendor
  delegates (MediaTek NeuroPilot), not ONNX Runtime. Tensor's NPU SDK is a gated beta (G5/G6).
  Either needs a LiteRT export of the model and its own operator check. Dimensity 9300 lists HEVC
  decode but no decode resolution.
- **iPad / iPhone:** M4 iPad Pro: "Hardware-accelerated 8K H.264, HEVC" (VideoToolbox). A17 Pro: not
  documented. ONNX Runtime's CoreML provider supports `GridSample` (4-D, linear, zeros), `Erf` and
  `LayerNormalization`. It does not list `TopK` or `GatherElements`, so the graph splits, and
  "does not guarantee the entire model to be executed using ANE only". Whether B runs on the Neural
  Engine or the GPU needs Xcode's performance report on the Mac (EXP-DEV-3).
- **How the pipeline would run there:** not the Python service. A native app module (Kotlin or
  Swift with C++) would run the same steps: hardware decode, tiles to ONNX Runtime (QNN or CoreML),
  the selector and camera plan (small; a port of `ball_select` / `plan_camera`), then GPU warp and
  hardware encode. The model, the tile geometry and the artifacts (`detections.json`, the camera
  path) stay the same, so results can be compared frame for frame with the PC.

**Risks, in order:** sustained NPU throughput over hours (thermal); whether the hardware decoder
accepts a 7680x2160 stream (product briefs cap displays at 8K30 and say nothing about this aspect
ratio); `GatherElements`/`Erf` on the CPU between NPU partitions costing more than the published
whole-model figures suggest; tracked tiles holding the ball in frame (EXP-BALL-75); the porting
effort.

**Cheapest decisive experiment (one phone, one evening):** a 2024-2025 Snapdragon phone (8 Gen 3
or 8 Elite), plugged in, for 60 minutes:
1. MediaCodec decodes a real 5-minute 7680x2160 HEVC segment in a loop to buffers: frames per
   second at minute 1 and minute 60, and whether it opens at all.
2. At the same time, B's 512-tile export runs in a loop on the QNN provider (HTP). Use the existing
   NDK bench (`training/tools/ort_bench_android/ort_bench.cpp` on the `experiment/clean-ball-labels`
   branch, not yet on main), built against an ONNX Runtime
   Android package with QNN). Record ms per tile at minute 1 and minute 60, the provider placement
   (how many nodes leave the NPU), and the battery/skin temperature from `dumpsys`.

Decision: if sustained ms per tile x 12 tiles x 1.15 x 26,285 plus 1.5 h for decode, render and
planning is under 8 h, build the app module, starting with detection only. If the decoder refuses
7680x2160, stop. If throughput halves within the hour, test the 8 Elite before going further.
Neither needs any app code. An iPad (M-series) follows the same plan with VideoToolbox and the
CoreML provider, after the Xcode placement check.

## 2. Chromebooks: not the same as Snapdragon

ChromeOS cannot run the Windows app. Most Chromebooks use Intel or AMD x86 chips or MediaTek
Kompanio Arm chips; few use Qualcomm. There are three possible routes:

| route | GPU / NPU for the model | hardware video | verdict for a 90-min 8K game overnight |
|---|---|---|---|
| **Linux environment** (Crostini; Baguette is the default from M147), running the Linux/Docker build | none. Google lists "Graphics acceleration" among Linux-environment features "no longer supported" that "won't be fixed if broken". Vulkan (Venus) shipped for Steam and Android apps, not Linux | VA-API inside the Linux environment: not documented | **No.** CPU only: hn4 alone took 26 s per frame on a laptop CPU (EXP-DEV-2), about 190 h per game |
| **Android app on ChromeOS** (ARCVM), the phone route | NNAPI deprecated; vendor NPU access under ARCVM not documented; GPU via Vulkan (Venus) on supported devices | yes: the Chromebook's codec hardware is shared with Android apps (virtio-video) | **Only if the phone route works and the chip decodes 8K.** MediaTek documents 4K60 decode on Kompanio Ultra, the top part ("4K60, 10-bit Video Decode (HEVC/AVC/VP9/AV1)"), so 7680x2160 is outside every documented Kompanio decoder. CPU decode instead costs hours |
| **Browser** (WebGPU + WebCodecs, ONNX Runtime Web) | WebGPU since Chrome 113 on ChromeOS devices with Vulkan; ONNX Runtime Web's WebGPU provider works in Chrome | WebCodecs HEVC decode depends on the platform's hardware decoder; same 4K limit on Kompanio; not documented for Intel/AMD Chromebooks | **No for now: the decode limit is the blocker.** Two constraints to measure, not yet blockers: ONNX Runtime Web's WebAssembly heap is limited to 4 GB (64-bit memory not supported yet), though decoded frames and GPU buffers can live outside it; and Chrome throttles chained timers in a tab hidden for 5 minutes and may discard background tabs, so an event-driven pipeline (decoder and GPU callbacks) in a visible tab is the safe design. Reading a 13.5 GB source file is possible |

**Chips and RAM:** Chromebook Plus requires an Intel Core i3 12th gen / AMD Ryzen 3 7000 or above,
8 GB RAM and 128 GB storage (2023 spec). Kompanio NPUs: Ultra 910 "NPU 890, up to 50 TOPS",
1380 "4.8 TOPS", 838 "NPU 650". ChromeOS apps reaching them is not documented (LiteRT's NPU page
covers Android only). 8 GB is enough for the working set (section 1). In a browser, the model and its
tensors must fit the 4 GB WebAssembly heap; the frames need not.

**Overall:** none of the three routes gets an overnight 8K game on today's Chromebooks. The Android
route on a Qualcomm Chromebook is the only one that could, and only after the phone experiment
passes and an 8K-capable decoder is confirmed. Not pursued until then.

## 3. Windows and Linux inference

**Now (this change, DECISIONS 2026-12-05):**

| platform | ONNX Runtime build | GPUs that run the model | measured |
|---|---|---|---|
| Windows x64 | onnxruntime-directml 1.24.4 | any DirectX 12 GPU: NVIDIA, AMD, Intel, Qualcomm (x64 emulation aside) | EXP-DEV-6 (this laptop), EXP-DEV-2 (GTX 1060) |
| Linux / Docker | onnxruntime-gpu 1.24.4 | NVIDIA through CUDA; everything else on the CPU | EXP-DEV-2 |

Every model path (ball, field outline, phase, licensed models) asks for the same list:
`video_grouper/inference/providers.py`, one GPU provider plus the CPU (ONNX Runtime refuses
DirectML combined with another GPU provider). For **ball detection**, when the requested GPU
provider does not run, the dashboard banner, the NTFY alert and `detections.json` say CPU
(DECISIONS 2026-12-04). The field outline and phase models are reported the same way (the
banner, one alert per cause, their own output and the recording's record), including a GPU
provider that stays registered while the first run's nodes go to the CPU (DECISIONS 2026-12-05). DirectML asks for the high-performance hardware GPU (`performance_preference`,
`device_filter`), so a laptop with an integrated and a discrete GPU uses the discrete one; that
choice is untested here (this laptop has one GPU), and the report does not yet name the adapter.

**Docker on Linux has a gap (found 2026-12-05, before this change):** the onnxruntime-gpu 1.24.4
Linux wheel contains no cuDNN (its zip listing: the CUDA provider, 350 MB, the core library and
the Python module), and the image installs only the CUDA runtime and cuBLAS. So on an NVIDIA host
the CUDA provider most likely cannot load and detection runs on the CPU, which the ball-detection
fallback report would show. Fix after a check on an NVIDIA Linux host: add cuDNN 9 (at most 9.5.x
for Pascal cards, DECISIONS 2026-12-04) and cuFFT to the image, then confirm the placement is on
CUDA.

**Next, in order:**

1. **CUDA on NVIDIA PCs, as an add-on to the DirectML build.** The CUDA provider in the 1.24.4
   wheel (`onnxruntime_providers_cuda.dll`) is a plugin execution-provider library: it exports
   `CreateEpFactories`. On this laptop the DirectML build registered it with
   `onnxruntime.register_execution_provider_library` once CUDA 12 / cuDNN 9 DLLs were on the DLL
   path (no NVIDIA GPU here, so no CUDA device appeared; that part is untested). On an NVIDIA PC the
   install would fetch the provider plus CUDA 12.9 runtime, cuBLAS, cuFFT and cuDNN 9.5.1 (about
   1.3 GB, DECISIONS 2026-12-04 option D), register it, and prefer CUDA over DirectML. To decide it:
   one GTX 1060 run (Pascal, the cuDNN ceiling in DECISIONS 2026-12-04) with the plugin registered,
   checking that placement shows the nodes on CUDA and comparing speed with DirectML on the same
   bench. The gain is inference only: about 1.6x on the 1060 (EXP-BALL-74: 1,755 against 2,860 ms
   per 60-tile frame), less end to end. When CUDA fails to start, the session must be retried on
   DirectML before the CPU: ONNX Runtime's own fallback after a failed session goes straight to the
   CPU, and only one GPU provider fits in a session.
2. **OpenVINO on Intel GPUs, as a second add-on** (EXP-DEV-6: 1.35x DirectML on Iris Xe, an 18 s
   first compile, more delay to other GPU work). Its provider DLL is a
   plugin library too. It needs a matching OpenVINO runtime: onnxruntime-openvino 1.24.1 loads only
   with openvino 2025.4.x (2026.0 does not load; 2026.5 fails on a missing entry point). That is about
   +236 MB, Intel only, and a version pair to keep in step.
3. **NPUs on Windows** (Intel Core Ultra, AMD Ryzen AI, Snapdragon X) go through OpenVINO, Vitis AI
   and QNN providers, not DirectML (EXP-DEV-3). Not before the model and tile count settle.
4. **Windows on Arm (Snapdragon X).** onnxruntime-directml publishes x64 wheels only (1.24.4:
   `win_amd64`), and the installer is x64, so on Arm it runs under emulation, with DirectML from the
   x64 build. A native Arm64 build would need the QNN provider (onnxruntime-qnn, Arm64 Python) for
   the NPU, which is where the published numbers for model B's architecture are (EXP-DEV-3: X Elite 32-39 ms per tile).
   Feasibility only.

## 4. Video decode and encode per vendor

**Today:** the product decodes in software (PyAV, slice threads in `ball_detect`) and encodes the
render with libx264 (`render.py`, codec `h264`). EXP-DEV-5 measured what hardware decode and encode
buy on the Iris Xe: the render drops from 175 to 28-30 ms per frame (5.1 h to 0.85 h per game) with
d3d11va decode, a warp on the YUV planes and h264_qsv encode. Detection is GPU-bound, so hardware
decode only frees CPU there.

**What the bundled PyAV (17.0) build offers on Windows** (checked 2026-12-05):
- Hardware devices: `d3d11va`, `d3d12va`, `dxva2`, `qsv`, `cuda`, `amf`.
- Encoders: `h264_qsv`/`hevc_qsv` (Intel), `h264_nvenc`/`hevc_nvenc` (NVIDIA), `h264_amf`/`hevc_amf`
  (AMD), `h264_mf`/`hevc_mf` (Media Foundation: whichever vendor's encoder Windows exposes), and
  `libx264`/`libx265`.
- Decode: the `d3d11va` hwaccel is vendor-neutral (any GPU with a DirectX 11 video decoder);
  `hevc_qsv` and `*_cuvid` decoders exist too. (`hevc_d3d12va` in this build is an encoder.)

**Plan:**
1. **One probe at service start, cached per run.** For decode: open a few frames of a bundled
   8K HEVC sample with d3d11va and check frames come back. For encode, in order: the vendor encoder
   for the GPU Windows reports (`h264_nvenc`, `h264_amf`, `h264_qsv`), then `h264_mf`, then
   `libx264`. Each candidate encodes a 1-second test clip at the render's size and bitrate, and the
   output is decoded and checked for frame count. Encoders that open but fail at the first frame
   (driver too old, session limit reached, no media engine) are caught here, not mid-game.
2. **Fail loudly, never silently.** The chosen path and every rejected one, with its error, go to
   the log and to the dashboard (the same place as the ball-detection execution record). A later
   failure mid-render stops the step with that error instead of switching encoders under the user.
   CLAUDE.md: in automated chains, warnings do not exist.
3. **libx264 stays the fallback**, chosen by the probe and shown as such ("software encode, about
   2x slower"), with the render's threaded decode/warp/encode from EXP-DEV-5 (71 ms per frame on
   the laptop) so a PC with no usable encoder still renders in about 2 h per game.
4. **Quality parity check** for each hardware encoder before it is the default on its vendor: the
   same bitrate, PSNR against a lossless render (EXP-DEV-5 method), and a vertical-stack comparison
   video. NVIDIA and AMD need one PC each; Intel is done (EXP-DEV-5).
5. **Linux / Docker:**
   - NVIDIA: NVENC and NVDEC through the NVIDIA container runtime with the `video` driver
     capability (`NVIDIA_DRIVER_CAPABILITIES=compute,utility,video`). The image's FFmpeg (PyAV
     wheel) must include `h264_nvenc` and `hevc_cuvid`; check the Linux wheel's codec list before
     relying on it.
   - Intel and AMD: VA-API (`/dev/dri/renderD128` passed into the container), `h264_vaapi` encode and
     `vaapi` decode. Needs a PyAV/FFmpeg build with VA-API, which the PyPI wheel may not have; the
     probe decides at run time either way.
   - Same probe and same loud failure as Windows; libx264 fallback.
6. **Windows on Arm (Snapdragon X), feasibility:** d3d11va decode and `h264_mf` (Media Foundation
   over the Qualcomm encoder) are the expected path. Under x64 emulation the PyAV build is x64; a
   native Arm64 PyAV wheel would be needed for full speed. Not measured.
7. **Apple Silicon (macOS), feasibility:** VideoToolbox (`h264_videotoolbox`, `hevc_videotoolbox`
   decode) is the only hardware path; ONNX Runtime would use the CoreML provider. The product has no
   macOS build today; Docker on macOS gets no GPU and no VideoToolbox.

**Order of work:** the probe and loud failure (1-3) with the render threading from EXP-DEV-5, then
d3d11va decode in `ball_detect`'s own decode thread (the decode-speedup work in flight), then
parity checks per vendor (4), then Linux (5).
