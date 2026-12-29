"""Make the copy of the small ball-search model that a Mac's Neural Engine can run: 16-bit numbers and fixed sizes.

    make_neural_engine_copy.py FOLDER    reads FOLDER/hare.onnx, writes FOLDER/hare-neural-engine.onnx

Run by scripts/build_mac_app.sh. The app checks the copy against the original before it uses it
(video_grouper/inference/hare_mac.py).
"""

import json
import sys
from hashlib import sha256
from pathlib import Path

import onnx
from onnxconverter_common import float16

BATCH = 32  # COPY_BATCH in hare_mac.py
OUTPUTS = {"heat": 1, "offset": 2}  # channels; the search reads no other
STRIDE = 4


def fix_sizes(value: onnx.ValueInfoProto, sizes: tuple[int, ...]) -> None:
    for dim, size in zip(value.type.tensor_type.shape.dim, sizes, strict=True):
        dim.ClearField("dim_param")
        dim.dim_value = size


def main(folder: Path) -> None:
    source = (folder / "hare.onnx").read_bytes()
    crop = json.loads((folder / "manifest.json").read_bytes())["input"]["crop"]
    model = onnx.load_from_string(source)
    graph = model.graph

    outputs = [o for o in graph.output if o.name in OUTPUTS]
    needed, nodes = {o.name for o in outputs}, []
    for node in reversed(graph.node):
        if needed & set(node.output):
            nodes.insert(0, node)
            needed |= set(node.input)
    del graph.output[:], graph.node[:], graph.value_info[:]
    graph.output.extend(outputs)
    graph.node.extend(nodes)

    (crops,) = graph.input
    channels = crops.type.tensor_type.shape.dim[1].dim_value
    fix_sizes(crops, (BATCH, channels, crop, crop))
    for output in graph.output:
        cells = crop // STRIDE
        fix_sizes(output, (BATCH, OUTPUTS[output.name], cells, cells))

    # The app goes on giving and getting 32-bit numbers.
    model = float16.convert_float_to_float16(model, keep_io_types=True)
    onnx.helper.set_model_props(model, {"source_sha256": sha256(source).hexdigest()})
    onnx.checker.check_model(model)
    onnx.save(model, folder / "hare-neural-engine.onnx")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
