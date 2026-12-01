# Bring your own ball detector

The `ball_detect` step opens a local ONNX file from `model_path`. It can choose
the built-in `heatmap` or `yolo` detector from the file's input and output
tensors. For those exports, use `detector_family = auto` or leave the setting
unset. The [sample config](../video_grouper/config.ini.dist) describes the
box format and ball class settings.

For another ONNX output format, write a Python package that converts your
model's predictions to ball candidates. Save its `__init__.py` at
`<storage>/plugins/community/example_detector/__init__.py` and edit the
existing sections in `config.ini`:

```ini
[PIPELINE]
enabled = true
community_plugins_enabled = true

[PIPELINE.ball_detect]
type = ball_detect
model_path = C:/SoccerCam/models/example-ball.onnx
detector_family = example_detector
detector_options = {"score_floor": 0.3}
```

Keep your existing ordered step list, including `field_detect` before
`ball_detect`. If you run without signing in, also configure a compatible
local field-outline model in `[PIPELINE.field_detect]`. Use an absolute
ONNX path the service can read. Restart soccer-cam after changing the package
or settings. Community Python code runs with the service account's privileges.
Enable it only for packages you trust. Signed packages use the same
registration function and go through the existing signature and licence checks.

## Example package

This example expects one float RGB input of shape `[1, 3, 320, 320]` and one
float output of shape `[1, 4]`. The four outputs are normalized center x,
center y, confidence, and diameter relative to the source's shorter side.
Adapt the preprocessing and output conversion to your export.

```python
import cv2
import numpy as np

from video_grouper.inference.detector_registry import register_detector


def matches(session):
    inputs, outputs = session.get_inputs(), session.get_outputs()
    return (
        len(inputs) == len(outputs) == 1
        and inputs[0].type == outputs[0].type == "tensor(float)"
        and tuple(inputs[0].shape) == (1, 3, 320, 320)
        and tuple(outputs[0].shape) == (1, 4)
    )


class ExampleDetector:
    def __init__(self, session, config):
        self.session = session
        self.config = config
        self.input_name = session.get_inputs()[0].name
        self.score_floor = float(
            config.detector_options.get("score_floor", config.threshold)
        )

    def detect(self, frame):
        if not self.config.sampled(frame.index):
            return []
        resized = cv2.resize(frame.bgr, (320, 320))
        rgb = resized[:, :, ::-1]
        tensor = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32)
        x, y, score, diameter = map(
            float, self.session.run(None, {self.input_name: tensor / 255.0})[0][0]
        )
        if not np.isfinite([x, y, score, diameter]).all() or score < self.score_floor:
            return []
        width, height = self.config.src_w, self.config.src_h
        return [(x * width, y * height, score, diameter * min(width, height))]

    def close(self):
        pass


register_detector("example_detector", ExampleDetector, matches)
```

Choose a unique lowercase family name. A duplicate family fails to load.
Plugin families require an explicit `detector_family`, even if their optional
signature check accepts the session. The factory receives one ONNX Runtime
session and a `DetectorConfig` for the recording. Its `detector_options`
contains the JSON object from the step config.

Soccer-cam feeds each decoded source BGR frame in order, with its source frame
index and timestamp in seconds. A detector can update history on every frame.
Return a list of `(x, y, score, size_px)` rows in source pixels at sampled
indices. Use `None` for unknown diameter and `[]` when there are no candidates.
The detector's `close()` runs after processing, including if decoding or
detection raises an error.
