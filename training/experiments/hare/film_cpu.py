"""Create a CPU-only game film from one source decode with a bounded rolling camera.

This experimental command reads a fresh native panorama. It accepts model
weights, no previous observations, and no labels or marked event boundaries.
The manifest, source clock, camera and tracking diagnostics accompany render.mp4.
"""

import argparse
import hashlib
import json
import logging
import os
import platform
import shutil
from collections import Counter, deque
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import av
import cv2
import numpy as np
import onnxruntime as ort

from training.data_prep.segment_decode import _presentation_clock
from training.experiments.hare import (
    cpu_stream,
    exterior_hold,
    film_output,
    film_tracking,
    follow,
    pitch_table,
    play_guide,
    recovery_schedule,
    rolling_camera,
    run_version,
    single_decode,
)
from training.experiments.hare.film_output import ParallelOutput, StreamOutput
from training.experiments.hare.film_tracking import (
    FieldSearch,
    OnlineHare,
    RecoverySearch,
    Search,
    cpu_session,
    sample_ball,
    schedule_people,
)
from training.experiments.hare.rolling_camera import RollingCamera
from training.experiments.hare.single_decode import SingleDecode
from video_grouper.inference import experiment_framer
from video_grouper.inference.ball_detector import DetectorConfig
from video_grouper.inference.detr_detector import DetrBoxDetector
from video_grouper.inference.person_tiles import TiledPersonDetector
from video_grouper.inference.world_geometry import build_field_geometry
from video_grouper.pipeline.manifest import PipelineManifest
from video_grouper.pipeline.steps import motion_analysis
from video_grouper.pipeline.steps.field_detect import PUBLIC_MODEL_SHA256

CPU = "CPUExecutionProvider"
GRID = 4
VARIANT = follow.MOTION_AIM_LOSS_VARIANT
# Explicit experiment identity. Swapping a model also changes the experiment.
WEIGHTS = {
    "hare": "ac3bf5d197de554d95e3c6ad46bb57d49c833f6664744b400daf9af2aac551fb",
    "spec": "e3b68b67161b277ddf4f65a9f370e44cb9ef2abf587135d50c91554adc81e58d",
    "person": "c97bed9ce96ca34d43ae097c6c1594ff36f3b10da5d26b3a8a9b1df6372397df",
    "detector_b": "0207b0c170c69efb44c5a5179f52cf92db1bb3f7cc86777b816c4f0dadf8ce30",
    "field": PUBLIC_MODEL_SHA256,
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, data):
    part = path.with_suffix(path.suffix + ".tmp")
    part.write_text(json.dumps(data, allow_nan=False), encoding="utf-8")
    part.replace(path)


def verify_models(args):
    files = {}
    if not args.players_only:
        files.update(
            hare=args.hare_dir / "hare.onnx",
            spec=args.hare_dir / "manifest.json",
            detector_b=args.detector_b,
        )
    files.update(person=args.person_model, field=args.field_model)
    for name, file in files.items():
        require(digest(file) == WEIGHTS[name], f"Unexpected {name} model in {file}")
    return {name: WEIGHTS[name] for name in files}


def run_stream(
    source, packet_pts, clock, field, pictures, writer, args, receipt, checkpoint
):
    work = args.work
    path = work / "input.mp4"
    n = len(clock)
    fps = (n - 1) / clock[-1]
    width, height = receipt["source_width"], receipt["source_height"]
    poly = np.asarray(field["polygon"], np.float32)
    geom = build_field_geometry(poly, image_size=(width, height))
    require(geom.valid, "Invalid startup polygon geometry")
    guide = play_guide.PlayGuide(clock, args.person_step) if args.play_guide else None
    planner = RollingCamera(
        field,
        n,
        fps,
        commit=args.commit,
        lookahead=args.lookahead,
        limit_camera_holds=args.limit_camera_holds,
        play_guide=guide,
        pitch_bounds=pitch_table.PitchTable() if guide else None,
    )
    people = TiledPersonDetector(cpu_session(args.person_model), poly, width, height)
    providers = {"person": people.session.get_providers()}
    recovery, field_pass = RecoverySearch(), None
    hare = detector = search = None
    if not args.players_only:
        hare = OnlineHare(n, args.hare_dir)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = args.b_threads
        engine = ort.InferenceSession(
            str(args.detector_b), sess_options=opts, providers=[CPU]
        )
        providers.update(
            hare=hare.session.get_providers(), detector_b=engine.get_providers()
        )
        detector = DetrBoxDetector(
            engine, DetectorConfig(polygon=poly, src_w=width, src_h=height)
        )
        if args.field_search:
            field_pass = FieldSearch(hare, poly, (width, height), recovery)
        search = Search(detector, clock, hare, field_pass or recovery)
    require(all(p == [CPU] for p in providers.values()), "Non CPU provider")
    receipt.update(model_providers=providers, person_tiles=1 + len(people.origins))
    gj = {
        "segments": [
            {"seg": path.stem, "global_offset": 0, "frames": n, "w": width, "h": height}
        ],
        "video_rotation": 0,
    }
    # The nearest player sample schedule uses only source timestamps. A plan
    # cannot reference an unavailable measurement beyond its current horizon.
    grid = range(0, n, GRID)
    measurements = range(0, n, args.person_step)
    _, provenance = schedule_people({k: [] for k in measurements}, grid, clock)
    worker = cpu_stream.PersonWorker(people)
    queue = ParallelOutput(writer)
    capacity = args.commit + args.lookahead + 2
    sampled = {t: [] for t in grid} if args.players_only else {}
    held = deque()
    last_known = 0
    timers = {
        "decode_wait_s": 0.0,
        "solve_s": 0.0,
        "output_submit_s": 0.0,
        "observation_prep_s": 0.0,
    }
    peak = 0
    started = perf_counter()
    emitted = 0

    def diameter(p):
        return float(geom.expected_ball_diameter_px(np.asarray([p]))[0])

    def inside(x, y):
        return cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0

    withheld = {}
    hold = (
        exterior_hold.ExteriorHold(
            poly, diameter, lambda t, xy: (hare.inverse[t] @ [*xy, 1.0])[:2]
        )
        if args.hold_exterior and hare is not None
        else None
    )

    def decoded():
        nonlocal peak
        waiting = perf_counter()
        count = 0
        for i, picture in pictures:
            timers["decode_wait_s"] += perf_counter() - waiting
            require(i == count, "Native order changed")
            if picture.bgr is None:
                require(
                    args.players_only and i % args.person_step != 0,
                    "Missing BGR measurement",
                )
                require(
                    (picture.native.width, picture.native.height) == (width, height),
                    "Native size changed",
                )
            else:
                require(picture.bgr.shape[:2] == (height, width), "Native size changed")
            queue.limit(capacity - len(held) - 1)
            if hare is not None:
                hare.accept(i, picture.affine)
            held.append((i, picture.native, picture.affine, picture.audio))
            peak = max(peak, len(held) + queue.pending)
            require(peak <= capacity, "Unbounded render queue")
            if i % args.person_step == 0:
                worker.submit(i, picture.bgr)
            count += 1
            yield i, picture.bgr
            waiting = perf_counter()
        require(count == n, "Short decode")

    def advance(now, followers):
        nonlocal last_known, emitted
        # Only the tracker consumes two future pictures before its last callback.
        available = n if followers is not None and now == n - 3 else now + 1
        track = followers[VARIANT] if followers is not None else None
        if hold is not None:
            claim = track.forward.get(now)
            if hold.observe(now, clock[now], claim):
                withheld[now] = claim[:2]
        while planner.start < n and available >= planner.next_end:
            end = planner.next_end
            worker.flush()
            at = perf_counter()
            if hare is not None:
                lo = max(0, (last_known - hare.keep - 4) // GRID * GRID)
                sampled.update(
                    sample_ball(
                        track,
                        search.by_frame,
                        range(lo, end, GRID),
                        diameter,
                        withheld=withheld,
                    )
                )
            last_known = end
            boxes = {}
            last_observed = (end - 1) // args.person_step * args.person_step
            for t in range(planner.history_start, end, GRID):
                observed = min(provenance[t]["source_frame"], last_observed)
                boxes[t] = worker.rows[observed]
            art = {
                "src_w": width,
                "src_h": height,
                "n_frames": n,
                "fps": fps,
                "frames": sampled,
                "people": boxes,
                "observation_profile": "production",
            }
            timers["observation_prep_s"] += perf_counter() - at
            at = perf_counter()
            batch = planner.advance(art, available)
            timers["solve_s"] += perf_counter() - at
            at = perf_counter()
            for cmd in batch:
                i, frame, affine, audio = held.popleft()
                require(i == emitted, "Render sequence drift")
                queue.submit(i, frame, cmd, affine, packet_pts[i], audio)
                emitted += 1
            timers["output_submit_s"] += perf_counter() - at
            require(emitted == planner.start, "Camera count drift")
            if (
                emitted == n
                or emitted <= 2 * args.commit
                or emitted % (args.commit * (2 if n < 3000 else 12)) == 0
            ):
                info = dict(
                    emitted=emitted,
                    frames=n,
                    elapsed_s=round(perf_counter() - started, 2),
                    person_calls=len(worker.rows),
                    person_s=round(worker.call_seconds, 3),
                    person_stall_s=round(worker.stall_seconds, 3),
                    output_stall_s=round(queue.stall_seconds, 3),
                    output_backlog=queue.pending,
                    b_full_s=round(recovery.full_seconds, 3),
                    b_near_s=round(recovery.local_seconds, 3),
                    peak_native_pending=peak,
                    **{k: round(v, 2) for k, v in timers.items()},
                )
                checkpoint(info)
                print("Progress", info, flush=True)

    try:
        with worker, queue:
            if args.players_only:
                for i, _ in decoded():
                    advance(i, None)
            else:
                trials, _, _, missing = follow.run_clip(
                    work,
                    gj,
                    (2, n - 3),
                    {},
                    hare,
                    lambda _: search,
                    work,
                    trace=False,
                    diameter=diameter,
                    inside=inside,
                    geometry=geom,
                    variants=(VARIANT,),
                    clocks={0: clock},
                    frame_source=decoded(),
                    on_step=advance,
                )
                require(not missing, "Untracked inputs")
            queue.finish(source.audio_tail)
    finally:
        if hare is not None:
            hare.frames.clear()
        if detector is not None:
            detector.close()
    require(
        not held and emitted == len(planner.commands) == n, "Dropped or repeated output"
    )
    require(list(worker.rows) == list(measurements), "Incomplete player samples")
    f = None if args.players_only else trials[VARIANT]
    variant = "players_only" if args.players_only else VARIANT
    scans = [] if search is None else search.scans
    crops = 0 if f is None else f.crops
    cost = {} if f is None else f.recovery_cost
    raw_final = {} if f is None else f.out
    raw_forward = {} if f is None else f.forward
    exact = (
        sampled
        if f is None
        else sample_ball(f, search.by_frame, grid, diameter, withheld=withheld)
    )
    # Publish only eligible positions. Keep the original vetoed observations
    # separately so withholding a claim can never count as a recovered ball.
    published = {
        t: p for t, p in raw_final.items() if exterior_hold.eligible(p, withheld.get(t))
    }
    forward = {t: p for t, p in raw_forward.items() if t not in withheld}
    require(
        sampled == exact,
        "Ball repair changed an observation outside the retained history",
    )
    write(work / "camera_path.json", planner.camera())
    write(work / "rolling-diagnostics.json", planner.diagnostics)
    write(work / "clip-framer-track.json", planner.track)
    write(work / "player-provenance.json", provenance)
    write(
        work / "hare-person-framer-input.json",
        {
            "src_w": width,
            "src_h": height,
            "n_frames": n,
            "fps": fps,
            "frames": exact,
            "people": {t: worker.rows[provenance[t]["source_frame"]] for t in grid},
            "observation_profile": "production",
            "scope": "Final observations. Rolling plans use available past and lookahead only.",
        },
    )
    write(
        work / "hare-track-evidence.json",
        {
            "variant": variant,
            "crop_count": crops,
            "aligned_neighbor_crops": hare.aligned_crops if hare is not None else 0,
            "person_sample_frames": len(worker.rows),
            "people_elapsed_s": worker.call_seconds,
            "scans": scans,
            "track_seconds": perf_counter() - started,
            "final_counts": Counter(p[2] for p in published.values()),
            "final": published,
            # everything any look at a frame showed, with its score, before anything was chosen
            "sightings": {}
            if f is None
            else {
                t: [[float(v) for v in p[:3]] for p in rows]
                for t, rows in sorted(f.rows.items())
                if rows
            },
            "forward": forward,
            "exterior_hold": args.hold_exterior,
            "withheld_forward": {t: raw_forward[t] for t in withheld},
            "withheld_final": {
                t: p for t, p in raw_final.items() if t not in published
            },
            "scout_cost": cost,
        },
    )
    receipt.update(
        b_counts=dict(Counter(s["search_mode"] for s in scans)),
        b_local_seconds=recovery.local_seconds,
        b_full_seconds=recovery.full_seconds,
        field_passes=field_pass.passes if field_pass else 0,
        field_pass_seconds=field_pass.seconds if field_pass else 0.0,
        person_seconds=worker.call_seconds,
        person_stall_seconds=worker.stall_seconds,
        person_samples=len(worker.rows),
        observation_frames=len(grid),
        hare_crops=crops,
        hare_variant=variant,
        exterior_hold=args.hold_exterior,
        limit_camera_holds=args.limit_camera_holds,
        moving_ball_updates=sum(
            len(d.get("moving_ball_updates", ())) for d in planner.diagnostics
        ),
        expired_camera_hints=sum(
            len(d.get("expired_camera_hints", ())) for d in planner.diagnostics
        ),
        withheld_forward=len(withheld),
        withheld_final=len(raw_final) - len(published),
        hare_recovery_cost=cost,
        peak_unrendered_frames=peak,
        output_stall_seconds=queue.stall_seconds,
        peak_output_backlog=queue.peak_pending,
        main_timers=timers,
    )


def run(args):
    source = args.source.absolute()
    work = args.work = args.work.absolute()
    require(source.is_file(), "Source not found")
    require(
        args.person_step > 0 and args.person_step % GRID == 0, "Person step must align"
    )
    require(
        args.b_threads >= 0
        and min(args.commit, args.lookahead) >= GRID
        and args.commit % GRID == args.lookahead % GRID == 0,
        "Invalid settings",
    )
    version = run_version.capture(args)
    work.mkdir(parents=True, exist_ok=False)
    local, output = work / "input.mp4", work / "render.mp4"
    receipt = {
        "provenance": version,
        "source": str(source),
        "host": platform.node(),
        "processor": platform.processor(),
        "logical_processors": os.cpu_count(),
        "onnx_provider": CPU,
        "render_decoder": "software",
        "render_encoder": "software",
        "hare_frame_storage": None if args.players_only else "native_raw",
        "players_only": args.players_only,
        "source_decodes": 0,
        "person_step": args.person_step,
        "person_proxies": "nearest by source time, camera only",
        "global_player_check": False,
        "global_search_policy": "disabled"
        if args.players_only
        else "field_when_lost/1"
        if args.field_search
        else "source_time_calls/1",
        "recovery_policy": None
        if args.players_only
        else asdict(recovery_schedule.POLICY),
        "b_threads": args.b_threads,
        "native_luma": True,
        "stabilization_strength": args.strength,
        "stage_seconds": {},
        "rolling_commit": args.commit,
        "rolling_lookahead": args.lookahead,
        "play_guide": args.play_guide,
    }

    def record(stage, at):
        receipt["stage_seconds"][stage] = perf_counter() - at
        write(work / "cpu-receipt.json", receipt)
        print(stage, round(receipt["stage_seconds"][stage], 3), flush=True)

    def checkpoint(info):
        write(work / "rolling-progress.json", info)

    at = perf_counter()
    shutil.copyfile(source, local)
    record("source_transfer", at)
    processing = perf_counter()
    receipt["model_hashes"] = verify_models(args)
    code = [Path(__file__)] + [
        Path(m.__file__)
        for m in [
            cpu_stream,
            exterior_hold,
            film_output,
            film_tracking,
            follow,
            pitch_table,
            play_guide,
            recovery_schedule,
            run_version,
            single_decode,
            rolling_camera,
            motion_analysis,
            experiment_framer,
        ]
    ]
    receipt["runner_hashes"] = {p.name: digest(p) for p in code}
    packet_pts, tick = _presentation_clock(av, str(local))
    require(
        len(packet_pts) >= 6
        and all(a < b for a, b in zip(packet_pts, packet_pts[1:], strict=False)),
        "Bad source PTS",
    )
    clock = [(p - packet_pts[0]) * float(tick) for p in packet_pts]
    n = len(clock)
    sha = digest(local)
    if args.source_sha256:
        require(sha == args.source_sha256.lower(), "Unexpected video")
    manifest = PipelineManifest.load_or_init(work, str(local), str(output))
    with av.open(str(local)) as container:
        stream = container.streams.video[0]
        receipt.update(
            source_sha256=sha,
            source_seconds=clock[-1] * n / (n - 1),
            frame_count=n,
            source_width=stream.width,
            source_height=stream.height,
            source_time_base=[tick.numerator, tick.denominator],
            source_start_pts=packet_pts[0],
            largest_pts_gap_s=max(
                b - a for a, b in zip(clock, clock[1:], strict=False)
            ),
            framer_max_clock_offset_s=max(
                abs(t - i * clock[-1] / (n - 1)) for i, t in enumerate(clock)
            ),
        )
        record("source_identity_and_clock", processing)
        at = perf_counter()
        shared = SingleDecode(
            container,
            local,
            packet_pts,
            tick,
            sha,
            args.field_model,
            strength=args.strength,
            bgr_step=args.person_step if args.players_only else 1,
        )
        with cpu_stream.prefetch_frames(shared, max_lead=2) as pictures:
            key, field = next(pictures)
            require(key == -1, "Expected calibration")
            write(work / "field_polygon.json", field)
            record("startup_with_calibration", at)
            poly = np.asarray(field["polygon"], np.float32)
            at = perf_counter()
            with StreamOutput(
                container, output, poly, (0, 0), expected_frames=n
            ) as writer:
                run_stream(
                    shared,
                    packet_pts,
                    clock,
                    field,
                    pictures,
                    writer,
                    args,
                    receipt,
                    checkpoint,
                )
            require(
                shared.motion is not None and shared.motion.safe_inset == (0, 0),
                "Motion did not finish",
            )
            require(
                shared.stats["released_frames"]
                == shared.stats["decoded_video_frames"]
                == n
                == writer.report["frames"],
                "Picture count mismatch",
            )
            require(
                shared.stats["audio_packets"] == writer.report["audio_packets"],
                "Audio packet loss",
            )
            receipt.update(
                source_decodes=1,
                shared_decode=shared.stats,
                output_report=writer.report,
            )
        record("shared_motion_tracking_planning_render", at)
    at = perf_counter()
    (work / "render-motion.json").write_text(
        shared.motion.model_dump_json(), encoding="utf-8"
    )
    write(
        work / "render-stitch-receipt.json",
        {
            "status": "abstained",
            "reason": "no_verified_stitch_profile",
            "applied_frames": 0,
        },
    )
    for key, name in [
        ("field_polygon_path", "field_polygon.json"),
        ("camera_path_path", "camera_path.json"),
        ("render_motion_path", "render-motion.json"),
        ("render_stitch_receipt_path", "render-stitch-receipt.json"),
    ]:
        manifest.put(key, str(work / name))
    manifest.save()
    record("artifacts", at)
    at = perf_counter()
    receipt["output_sha256"] = digest(output)
    receipt["stage_seconds"]["output_identity"] = perf_counter() - at
    if args.require_clean:
        run_version.check_unchanged(version)
    receipt.update(processing_seconds=perf_counter() - processing, output=str(output))
    write(work / "cpu-receipt.json", receipt)
    print(
        "Finished, hours per 90 minutes",
        round(1.5 * receipt["processing_seconds"] / receipt["source_seconds"], 3),
        flush=True,
    )


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument(
        "--require-clean",
        action="store_true",
        help="Require an unchanged clean Git revision for a recorded run",
    )
    parser.add_argument("--field-model", type=Path, required=True)
    parser.add_argument("--source-sha256", help="Require a specific input SHA-256")
    parser.add_argument(
        "--hare-dir",
        type=Path,
        help="Directory containing manifest.json and hare.onnx",
    )
    parser.add_argument("--detector-b", type=Path)
    parser.add_argument(
        "--players-only",
        action="store_true",
        help="Guide the film with measured players alone, skipping Hare and Detector B",
    )
    parser.add_argument(
        "--person-model", type=Path, default=Path("video_grouper/models/person.onnx")
    )
    parser.add_argument("--person-step", type=int, default=40)
    parser.add_argument(
        "--hold-exterior",
        action="store_true",
        help="Withhold persistent stationary exterior claims from published track and camera",
    )
    parser.add_argument(
        "--limit-camera-holds",
        action="store_true",
        help="Stop aiming at a recovery anchor after four interpolation horizons",
    )
    parser.add_argument(
        "--play-guide",
        action="store_true",
        help="Use a wide player-led camera with limited steering from moving detections",
    )
    parser.add_argument(
        "--strength",
        choices=("standard", "light"),
        default="standard",
        help="Use light to estimate wind from half-resolution luma on every frame",
    )
    parser.add_argument(
        "--field-search",
        action="store_true",
        help="Search the field with the hare when the ball is lost; Detector B only if that fails",
    )
    parser.add_argument("--b-threads", type=int, default=4)
    parser.add_argument("--commit", type=int, default=80)
    parser.add_argument("--lookahead", type=int, default=100)
    args = parser.parse_args(argv)
    if args.players_only:
        if args.hold_exterior or args.field_search:
            parser.error("--hold-exterior and --field-search require a ball tracker")
        args.play_guide = True
    elif args.hare_dir is None or args.detector_b is None:
        parser.error("Supply --hare-dir and --detector-b or use --players-only")
    return args


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s"
    )
    run(arguments())
