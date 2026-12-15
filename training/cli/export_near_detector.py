"""Export a checksum-pinned Near checkpoint for the Homegrown ONNX runtime."""

import argparse
from hashlib import file_digest
from pathlib import Path

import numpy as np

from video_grouper.inference.near_detector import NEAR_MODEL_CONTRACT


def export_checkpoint(checkpoint: Path, output: Path, expected_sha256: str) -> None:
    import onnx  # noqa: PLC0415
    import onnxruntime as ort  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from yolox.exp import get_exp  # noqa: PLC0415

    with checkpoint.open("rb") as source:
        digest = file_digest(source, "sha256").hexdigest()
        if digest != expected_sha256.lower():
            raise ValueError("Near checkpoint SHA-256 differs from the supplied pin")
        source.seek(0)
        weights = torch.load(source, map_location="cpu", weights_only=False)
    exp = get_exp(None, "yolox-tiny")
    exp.num_classes = 1
    model = exp.get_model().eval()
    result = model.load_state_dict(weights["model"], strict=False)
    if result.missing_keys or any(
        not key.startswith("head.bcewithlog_loss") for key in result.unexpected_keys
    ):
        raise ValueError(f"Checkpoint does not match one-class YOLOX-Tiny: {result}")

    torch.set_num_threads(2)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".partial.onnx")
    try:
        torch.onnx.export(
            model,
            (torch.zeros(1, 3, 320, 640),),
            str(temporary),
            input_names=["image"],
            output_names=["rows"],
            dynamic_axes={"image": {2: "height", 3: "width"}, "rows": {1: "queries"}},
            opset_version=17,
            dynamo=False,
        )
        graph = onnx.load(temporary)
        for key, value in (
            ("soccer_cam_near_contract", NEAR_MODEL_CONTRACT),
            ("source_checkpoint_sha256", digest),
        ):
            entry = graph.metadata_props.add()
            entry.key, entry.value = key, value
        onnx.save(graph, temporary)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        session = ort.InferenceSession(
            str(temporary), options, providers=["CPUExecutionProvider"]
        )
        rng = np.random.default_rng(42)
        for height, width in ((320, 640), (352, 768)):
            image = rng.integers(0, 256, (1, 3, height, width)).astype(np.float32)
            with torch.inference_mode():
                reference = model(torch.from_numpy(image)).numpy()
            (rows,) = session.run(["rows"], {"image": image})
            np.testing.assert_allclose(rows, reference, rtol=2e-4, atol=2e-4)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export_checkpoint(args.checkpoint, args.output, args.checkpoint_sha256)
    print(f"Exported and verified {args.output}")


if __name__ == "__main__":
    main()
