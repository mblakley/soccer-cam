# fieldroi — find the field on the camera

Runs the project's field-outline model on one frame and prints the encoder ROI
window (`roi.conf`) that covers the pitch. One C file, no runtime dependencies,
built static for the camera. Why it exists and how well the model does:
`docs/FAR_FIELD_BITS.md`, "Finding the field on the camera".

**Status (2026-11-28): runs on the camera; not yet used on a live game.** It
matches the PC model on real frames, the aarch64 build under qemu gives the same
numbers as the host build, and it reads the camera's own snapshot format
(baseline JPEG). It accepts all 72 frames tried from 24 recorded games and
refuses blank frames, sky, a room and a television across a room (EXP-ENC-13).
On the camera a frame refused by the first two checks takes about 80 s at
`nice 19`; one that reaches the third check, accepted or not, takes about 160 s,
because that check runs the network a second time. It uses about 23 MB
(EXP-ENC-07/08/13). Its output has been applied there by
`S37_RoiQp` (EXP-ENC-08, EXP-ENC-10). Builds from 4925 carry `S38_FieldRoi`, a
hook that runs it when recording starts and keeps checking while the recording
runs; the hook is off by default. The tool has never been shown the camera's
own snapshot of a real pitch.

**Use `--bands -10,-6,-3` on firmware whose daemon takes `winN=` lines (build
4924 or later; 4923 has the ten-window kernel module but its daemon rejects
the file).** That writes three full-width windows — far band on window 0, then
mid, then near — instead of one rectangle. The grading was chosen on game
footage (EXP-ENC-10): far band +4.7 dB, mid field +2.2 dB, near field
unchanged, foreground -2.6 dB. Read those as a guide to the grading, not as
what this tool delivers: they come from an x265 stand-in for the camera's
encoder on one 2 s clip, with bands at the field's own rows. This tool pads
200 rows above and below, so its far band is wider (464 rows against 320 on
that game) and takes in rows the experiment left outside. Without `--bands`
the output is the original one rectangle, which every ROI build accepts.

The output is two numbers: the field's top row and bottom row, padded, as a
full-width rectangle. The field spans nearly the whole width at every ground, so
rows are all a single ROI window needs.

| file | what |
|---|---|
| `fieldroi.c` | the network (ResNet18 trunk, two linear heads), image resize, the row logic and the refusals |
| `export_weights.py` | ONNX model → the flat `.frw` weights file; optionally a reference output for the test |
| `../verify/test_fieldroi.sh` | builds both targets, compares them with the real model, checks the refusals |

The model is not in the repo. It is `field_outline_v2.onnx` (F:
`training_checkpoints/field_outline/`, also published as the
`field-outline-v2.0.0` release asset).

```bash
# 1. weights, a reference from the real model, and the frame as ref.jpg
#    (any machine with the project env)
uv run --with onnx python reolink-firmware-patching/fieldroi/export_weights.py \
    field_outline_v2.onnx field_outline_v2.frw --reference frame.ppm ref.txt

# 2. build, compare, check refusals (WSL / Linux; the qemu step takes minutes)
bash reolink-firmware-patching/verify/test_fieldroi.sh \
    field_outline_v2.frw frame.ppm ref.txt ref.jpg

# 3. use: a camera snapshot in, a roi.conf out
./fieldroi field_outline_v2.frw snapshot.jpg > roi.conf.new
./fieldroi field_outline_v2.frw snapshot.jpg --bands -10,-6,-3 > roi.conf.new   # build 4924 or later
```

Write to a new file and move it over `roi.conf` only when the exit status is
0. A refusal prints nothing, so redirecting straight into `roi.conf` would
empty it (the daemon then rejects the empty file and leaves the encoder at
stock, but the config that was there is gone).

It exits non-zero and prints no config when the result does not look like a
field. The network always answers, even for a black frame, with a tidy outline
and ordinary scores, so its answer is checked against the picture three ways.
None of them has an off switch.

1. **Enough of an outline:** at least three far and three near keypoints, and a
   field over a quarter of the frame tall.
2. **One surface:** the field's colour is the per-channel median of a patch in
   the middle of the claimed field (not one pixel: the halfway line, a logo or
   a player may be there), and at least 60 % of the claimed rows must match it,
   compared by channel share so sun and shadow count as one surface. Whatever
   the colour is: green grass, the blue indoor dome and grey sun-bleached turf
   all pass. Only a middle too dark to judge is refused.
3. **The outline follows the picture:** the frame is run again moved down by
   180 rows, and the far line must move at least 0.45 of the way with it. An
   outline read off the scene does (0.53 to 1.59 on game frames); the outline
   the network returns out of habit for a blank frame does not move at all,
   and for a room or a television across a room it moves 0.00 to 0.39
   (EXP-ENC-13). This is the check that says "this is a pitch".

Until EXP-ENC-13 there was no third check and the middle had to be "a colour".
That let through any still scene of one colour and refused real pitches whose
turf is grey in the sun.

**What it does not do:** it cannot tell that an outline is in the wrong place
on a real pitch (the model's own error; see the padding below), and it would
accept a picture of a pitch that fills the frame. The margins around 0.45 are
narrow, and no outdoor scene that is neither blank nor a pitch has been tried.

A snapshot that was cut short, or whose picture data is damaged, is refused
before any of this.

A JPEG is read at one-eighth scale from its DC coefficients, which is what
keeps a 7680x2160 snapshot inside the camera's memory. `--dump-input FILE`
writes the 768x384 picture the network was shown.

The window is full-width and padded 200 rows above and below by default. The
padding above is deliberate: the model's known error is a far line placed too
low, and that band is cheap to include.
