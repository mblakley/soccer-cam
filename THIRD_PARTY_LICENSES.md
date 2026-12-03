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

## Downloaded model weights

### The public model — release `public-model-v0.1.0`, asset `model.onnx`

- **Component:** an Ultralytics YOLO detector fine-tuned by the soccer-cam
  project, exported to ONNX. It is not in this repository: the `detect` step
  downloads it on first use when no other model is configured, checks it against
  the sha256 pinned in `video_grouper/pipeline/steps/ball_detect.py`, and caches
  it. The release carries the licence text, the training checkpoint and the
  provenance notes.
- **License:** **AGPL-3.0** — the same text as
  [`video_grouper/models/LICENSE-AGPL-3.0.txt`](./video_grouper/models/LICENSE-AGPL-3.0.txt),
  also attached to the release.
- **Copyright:** © Ultralytics (base model and training code,
  https://github.com/ultralytics/ultralytics); fine-tuning © the soccer-cam
  contributors.
- **Notes:** published unencrypted, with no account or key required, as AGPL-3.0
  requires. Like `person.onnx`, these weights stay on the soccer-cam
  (open-source) side only.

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
