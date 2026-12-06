"""Export a trained HeatmapNet checkpoint to ONNX for the product runtime.

The product's ``ball_detect`` step runs onnxruntime only (no torch in the
service bundle). The export wraps the net with its inference-time sigmoid (the
session output IS the heatmap), marks H/W dynamic (the band is tiled at
arbitrary widths), and parity-checks torch vs onnxruntime on a random band
tile before reporting success.

``--selector`` embeds an exported selector (``selector_net_npz/1``, from
``export_ball_selector``) in the model's metadata, so one model file carries
both and ``ball_select`` uses it when no ``select_model_path`` is set. The
embedded copy is read back through onnxruntime and must be byte-identical.

    # RESEARCH_DIR = your research scratch directory
    python -m training.cli.export_ball_detector \
      --ckpt $RESEARCH_DIR/runs/hm_reolink_hn2/best.pt \
      --out G:/ballresearch/selector/models/ball_detector_hn2.onnx
"""

from __future__ import annotations

import argparse


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--base",
        type=int,
        default=None,
        help="expected base width; inferred from the checkpoint, mismatch = error",
    )
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument(
        "--expect-ckpt-sha",
        default=None,
        help="the checkpoint's sha256: its bytes are read once, checked, and exported from "
        "memory, so a file replaced after the caller hashed it is refused, never exported",
    )
    ap.add_argument(
        "--selector",
        default=None,
        help="selector .npz to embed in the model (selector_net_npz/1)",
    )
    args = ap.parse_args()

    selector_bytes = None
    if args.selector:
        from pathlib import Path

        from video_grouper.inference.ball_selector import load_selector

        load_selector(args.selector)  # refuse a stale / wrong-schema file up front
        selector_bytes = Path(args.selector).read_bytes()

    import numpy as np
    import torch

    from training.models.heatmap_net import EncodingPrelude, load_detector_checkpoint

    # model = prelude + net (raw frames in, logits out). The prelude's encoding
    # math is traced INTO the graph, so the ONNX input contract stays raw gray
    # frames for every encoding and the runtime needs no encoding knowledge.
    # (gray3geo is the exception by design: its 4th channel is EXTERNAL per-game
    # geometry, so the contract widens to 4 planes — the runtime detects this
    # from the graph's input shape and supplies the band geo map.)
    if args.expect_ckpt_sha:
        from training.cli.eval_detector import load_checked_checkpoint

        model, meta = load_checked_checkpoint(
            args.ckpt, args.expect_ckpt_sha, base=args.base
        )
    else:
        model, meta = load_detector_checkpoint(args.ckpt, base=args.base)
    in_ch = EncodingPrelude.IN_CHANNELS[meta["encoding"]]

    class _WithSigmoid(torch.nn.Module):
        def __init__(self, net: torch.nn.Module):
            super().__init__()
            self.net = net

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.sigmoid(self.net(x))

    wrapped = _WithSigmoid(model).eval()
    dummy = torch.zeros(1, in_ch, 256, 512)
    # dynamo=False: the TorchScript exporter, which takes dynamic_axes. Since
    # torch 2.9 the default is the dynamo exporter, which needs onnxscript (not a
    # dependency) and expresses dynamic dims differently.
    torch.onnx.export(
        wrapped,
        (dummy,),
        args.out,
        input_names=["frames"],
        output_names=["heatmap"],
        dynamic_axes={"frames": {2: "h", 3: "w"}, "heatmap": {2: "h", 3: "w"}},
        opset_version=args.opset,
        dynamo=False,
    )

    # Parity: torch vs onnxruntime on a random band-shaped tile (H, W % 8 == 0).
    import onnxruntime as ort

    rng = np.random.default_rng(0)
    x = rng.random((1, in_ch, 384, 1024), dtype=np.float32)
    with torch.no_grad():
        ref = wrapped(torch.from_numpy(x)).numpy()
    sess = ort.InferenceSession(args.out, providers=["CPUExecutionProvider"])
    got = sess.run(None, {"frames": x})[0]
    err = float(np.abs(ref - got).max())
    if err > 1e-4:
        raise RuntimeError(f"ONNX export parity FAILED: max |dh| = {err:g}")

    # Stamp provenance into the graph so a model file is self-describing.
    import onnx

    m = onnx.load(args.out)
    for k, v in (
        ("encoding", meta["encoding"]),
        ("base", meta["base"]),
        (
            "out_ch",
            meta["out_ch"],
        ),
    ):
        p = m.metadata_props.add()
        p.key, p.value = k, str(v)
    if selector_bytes is not None:
        import base64

        from video_grouper.pipeline.steps.licensed_model import SELECTOR_META_KEY

        p = m.metadata_props.add()
        p.key, p.value = SELECTOR_META_KEY, base64.b64encode(selector_bytes).decode()
    onnx.save(m, args.out)

    if selector_bytes is not None:
        from video_grouper.pipeline.steps.licensed_model import embedded_selector

        back = embedded_selector(
            ort.InferenceSession(args.out, providers=["CPUExecutionProvider"])
        )
        if back != selector_bytes:
            raise RuntimeError("embedded selector did not read back identically")
    print(
        f"exported {args.out} (encoding={meta['encoding']}, parity max |dh| = "
        f"{err:.2e}, selector embedded: {selector_bytes is not None})"
    )


if __name__ == "__main__":
    main()
