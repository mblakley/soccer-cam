"""Approval and artifact bindings for EXP-BALL-82 J2's game-level CPU work."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

from training.cli.selector_guard import TRAINING_ALLOWLIST
from training.cli.stage_half_clips import HALVES, fail, sha256_file

EXPERIMENT = "EXP-BALL-82 J2"
CHAIN_REVISION = "73173e03d5eff18690215ee30b5e0485c5981525"
DETECTOR_SHA = "0207b0c170c69efb44c5a5179f52cf92db1bb3f7cc86777b816c4f0dadf8ce30"
DETECT_OUTPUTS = ("field_polygon.json", "detections.json")
REPLAY_OUTPUTS = (*DETECT_OUTPUTS, "trajectory.json", "camera_path.json")
GPU_3060 = "NVIDIA GeForce RTX 3060 Ti"
GPU_4070 = "NVIDIA GeForce RTX 4070 Laptop GPU"
FAIRPORT_0530 = "heat__2026.05.30_vs_Fairport_away"
FAIRPORT_0528 = "heat__2026.05.28_vs_Fairport_away"
HILTON = "heat__2026.06.08_vs_Hilton_Heat_Flaitz_away"
SULLIVAN = "heat__2026.06.06_vs_Lakefront_SC_Sullivan_away"
DECIDING_GAMES = (FAIRPORT_0530, FAIRPORT_0528, HILTON, SULLIVAN)


def read_json(path: Path) -> dict:
    return json.loads(path.read_bytes())


def require_sha(path: Path, expected: str) -> str:
    digest = sha256_file(path)
    if digest != expected:
        fail(f"{path}: SHA256 {digest}, expected {expected}")
    return digest


def selector_filename(gid: str, recipe: str) -> str:
    if gid == FAIRPORT_0530:
        prefix = "selB_window_ko_fold" if recipe == "window_ko" else "selB_fold"
        return f"{prefix}_{gid}.npz"
    if gid == FAIRPORT_0528:
        prefix = "selB_window_ko_loo" if recipe == "window_ko" else "selB_loo"
        return f"{prefix}_{gid}.npz"
    return "selector_humanonly_B.npz"


@dataclass(frozen=True)
class GamePin:
    gid: str
    gpu: str
    selector: Path
    selector_sha: str
    manifest_sha: str

    def stems(self) -> tuple[str, ...]:
        return tuple(f"{self.gid}__{half}" for half in HALVES)

    def receipt(self, work: Path, stem: str, stage: str) -> tuple[dict, str]:
        path = work / "produced_on.json"
        if not path.is_file():
            fail(
                f"{stem}: the approved {self.gpu} placement has no completed {stage} receipt"
            )
        blob = path.read_bytes()
        record = json.loads(blob)
        if (
            record["experiment"], record["stage"], record["game_id"], record["half"],
            record["code_sha"], record["gpu"], record["inputs"]["onnx"],
        ) != (
            EXPERIMENT, stage, self.gid, stem, CHAIN_REVISION, self.gpu, DETECTOR_SHA,
        ):  # fmt: skip
            fail(f"{work}: receipt does not match {stem}'s approved J2 stage and GPU")
        return record, hashlib.sha256(blob).hexdigest()


def load_pins(manifest: Path, expected_sha: str) -> dict[str, GamePin]:
    """Load the separately recorded pin for all four games, before using any artifact."""
    blob = manifest.read_bytes()
    digest = hashlib.sha256(blob).hexdigest()
    if digest != expected_sha:
        fail(f"{manifest}: SHA256 {digest}, expected approved manifest {expected_sha}")
    approval = json.loads(blob)
    recipe, games = approval.get("recipe"), approval.get("games", {})
    if (
        approval.get("experiment") != EXPERIMENT
        or recipe not in ("current", "window_ko")
        or set(games) != set(DECIDING_GAMES)
    ):
        fail(
            "J2 manifest must name the chosen gate recipe and exactly four deciding games"
        )

    pins = {}
    for gid in DECIDING_GAMES:
        game = games[gid]
        gpu = game["gpu"]
        placement = (GPU_3060, GPU_4070) if gid == FAIRPORT_0530 else (GPU_4070,)
        selector = selector_filename(gid, recipe)
        training = set(TRAINING_ALLOWLIST) - {gid}
        if (
            gpu not in placement
            or game["selector"] != selector
            or sorted(game["training_games"]) != sorted(training)
            or not re.fullmatch(r"[0-9a-f]{64}", game["selector_sha256"])
        ):
            fail(
                f"{gid}: manifest does not match the pre-declared GPU and out-of-sample selector"
            )
        pins[gid] = GamePin(
            gid, gpu, manifest.parent / selector, game["selector_sha256"], digest
        )
    if pins[HILTON].selector_sha != pins[SULLIVAN].selector_sha:
        fail("Hilton and Sullivan must use the same published gate selector")
    if len({pin.selector_sha for pin in pins.values()}) != 3:
        fail("Both Fairport folds and the all-game gate selector must be distinct")
    return pins


def score_inputs(
    pin: GamePin, works: list[Path], game_sha: str, truth_record: dict
) -> dict:
    """Return the scoring fingerprint only when both approved halves are complete."""
    if [work.name for work in works] != list(pin.stems()):
        fail(f"{pin.gid}: scoring requires both replayed halves")
    require_sha(pin.selector, pin.selector_sha)
    halves = {}
    for work in works:
        rec, receipt_sha = pin.receipt(work, work.name, "plan_camera")
        inputs = rec["inputs"]
        if (inputs["approval_manifest"], inputs["selector"], inputs["game_json"]) != (
            pin.manifest_sha, pin.selector_sha, game_sha,
        ):  # fmt: skip
            fail(
                f"{work}: replay must use the approved manifest, selector and game.json"
            )
        for name in REPLAY_OUTPUTS:
            require_sha(work / name, rec["outputs"][name])
        halves[work.name] = {
            "gate_clip_sha256": require_sha(
                work / "gate_clip.json", inputs["gate_clip"]
            ),
            "detections_sha256": rec["outputs"]["detections.json"],
            "camera_path_sha256": rec["outputs"]["camera_path.json"],
            "produced_on_sha256": receipt_sha,
        }
    return {
        "experiment": EXPERIMENT,
        "approval_manifest_sha256": pin.manifest_sha,
        "gpu": pin.gpu,
        "selector_sha256": pin.selector_sha,
        "game_json_sha256": game_sha,
        "truth_manifest_sha256": truth_record["truth_manifest_sha256"],
        "labels_sha256": truth_record["truth_labels_sha256"],
        "halves": halves,
    }
