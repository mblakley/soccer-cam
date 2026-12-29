# Third-party licenses

soccer-cam is licensed under GPL-3.0 (see [`LICENSE`](./LICENSE)). It bundles the
following separately-licensed third-party components. Their licenses are
reproduced alongside the component and listed here.

## Bundled model weights

### Ultralytics YOLO26n — `video_grouper/models/person.onnx`

- **Component:** stock Ultralytics YOLO26n person detector, exported to ONNX,
  bundled so game-phase detection works without a separate model download.
- **License:** **AGPL-3.0** — full text at
  [`video_grouper/models/LICENSE-AGPL-3.0.txt`](./video_grouper/models/LICENSE-AGPL-3.0.txt).
- **Copyright:** © Ultralytics — https://github.com/ultralytics/ultralytics
- **Notes:** AGPL-3.0 is compatible with soccer-cam's GPL-3.0. The model is used
  for local inference on the camera manager's own machine (no remote/hosted
  service). Provenance, hash, and regeneration steps are in
  [`video_grouper/models/README.md`](./video_grouper/models/README.md). These
  weights must remain on the soccer-cam (open-source) side only.

### The small model of the fast ball search — `video_grouper/models/fast_search/`

- **Component:** a small network trained from scratch by the soccer-cam project
  and exported to ONNX (`hare.onnx`), with the numbers its finds are scored
  again with (`scorer.json`). No third-party weights are in it.
- **License:** **GPL-3.0**, the same as this repository.

### The public field model — release `field-outline-v3.0.0`

- **Component:** the soccer-cam field-outline network (code in
  `training/field_outline/`), trained by the soccer-cam project and exported to
  ONNX. It is not in this repository: the `field_detect` step downloads it on
  first use when no other model is configured, checks it against the sha256
  pinned in `video_grouper/pipeline/steps/field_detect.py`, and caches it.
- **License:** **GPL-3.0**, the same as this repository.
- **Third-party part:** the backbone was initialised from torchvision's
  ImageNet ResNet18 weights (`ResNet18_Weights.IMAGENET1K_V1`), © the PyTorch
  contributors, BSD-3-Clause (https://github.com/pytorch/vision).

### The public ball model — release `ball-detect-v1.0.0`

- **Component:** the soccer-cam box-query ball detector (`ball_detect_v1.onnx`),
  fine-tuned by the soccer-cam project on human-set labels and exported to ONNX.
  It is not in this repository: the `ball_detect` step downloads it on first use
  when no other model is configured, checks it against the sha256 pinned in
  `video_grouper/pipeline/steps/ball_detect.py`, and caches it.
- **License:** **GPL-3.0**, the same as this repository.
- **Third-party parts:** fine-tuned from pretrained RF-DETR Small weights
  (Roboflow, Apache-2.0, https://github.com/roboflow/rf-detr) using the DINOv2
  backbone (Meta Platforms, Inc., Apache-2.0,
  https://github.com/facebookresearch/dinov2).

## Bundled fonts

The dashboard serves these fonts itself (`video_grouper/web/static/fonts/`), so
opening a page makes no request to a font service. Each is licensed under the
**SIL Open Font License 1.1**; the license text is next to the font files.

| Font | Copyright | License text |
|---|---|---|
| Inter | © 2020 The Inter Project Authors (https://github.com/rsms/inter) | [`OFL-inter.txt`](./video_grouper/web/static/fonts/OFL-inter.txt) |
| Barlow Condensed | © 2017 The Barlow Project Authors (https://github.com/jpt/barlow) | [`OFL-barlowcondensed.txt`](./video_grouper/web/static/fonts/OFL-barlowcondensed.txt) |
| JetBrains Mono | © 2020 The JetBrains Mono Project Authors (https://github.com/JetBrains/JetBrainsMono) | [`OFL-jetbrainsmono.txt`](./video_grouper/web/static/fonts/OFL-jetbrainsmono.txt) |
