"""I/O benchmark gate for the v4 warped-frame ball detector. REFUSED (round 13).

The gate the v4 rollout must clear BEFORE any long training run: prove the GPU
stays fed (>80% util) by a persistent-worker DataLoader streaming pre-decoded
warped-frame shards (training/data_prep/warped_pack.py) — instead of the old
tile path that sat at 0% util (JPEG decode + workers=0).

What it measures (all at the REAL warped frame size, swept over target_width):
  1. data-only   — DataLoader throughput with no GPU work (CPU/disk ceiling,
                   hardware-independent -> predicts whether the faster 4070 stays fed).
  2. compute-only — yolo26l forward+backward on synthetic in-VRAM batches
                   (images/s, ms/iter). Adaptive batch: descends until it fits 6 GB.
  3. end-to-end   — real loader + forward+backward, with live nvidia-smi util sampling.

Then a bottleneck verdict (data- vs compute-bound), per-iteration timing, a
projected time/epoch, and a 4070 extrapolation. The dummy loss (sum of output
means) is a throughput/util proxy, NOT real detection training — we are gating
the data pipeline, not learning.

Run on the GPU server (CUDA local). Example:
    uv run python -m training.experiments.io_benchmark \
        --reolink-video "F:/Heat_2012s/2026.05.27 - vs Chili Vortex (away)/RecM09_...mp4" \
        --dahua-video   "F:/Flash_2013s/05.01.2024 - vs RNYFC (away)/flash-rnyfc-away-...mp4" \
        --out-dir G:/pipeline_work/test/v4_bench \
        --target-widths 3264 5120 7680 --max-frames 600 --steps 200
"""

# Round 13 (Orchestrator): this benchmark ran real optimizer steps on game frames, so it
# counts as training. It refuses; only train_v4_heatmap, detr_arms and kill_test_selector
# train. Its body is in git history (before round 13).
REFUSAL = (
    "training.experiments.io_benchmark is refused: it runs optimizer steps on game frames, "
    "which is training outside the guarded trainers (train_v4_heatmap, detr_arms, "
    "kill_test_selector)"
)


def main():
    raise SystemExit(REFUSAL)


if __name__ == "__main__":
    main()
