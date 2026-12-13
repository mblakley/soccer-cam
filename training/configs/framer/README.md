# Framer configs

`clip_framer.py --config <file>` overrides `TrackConfig` / `PathConfig` fields. Every field not
named keeps its default, and an unknown name is an error.

| File | What it is | Recorded result (EXPERIMENTS.md) |
|---|---|---|
| `play_zone_anchor_pz2.json` | `hybrid-ang-pz2`: angular linking, play zone (4th-nearest in-field player, cost 2.5), restart cost per impossible degree 0.25. Lens from the default table. | EXP-PLAYZONE-02, code `89546200`: 241/246 (97.97%) pooled ball-in-frame on p01-p03, 42.5° median view |
| `play_zone_anchor_optics.json` | `pz2` plus the distance zoom: 30 m of field around the ball, lens floor 24°, caps relaxed on a failed solve. | EXP-OPTICS-01, code `d68c8d6d`: 237/246 (96.34%), about 26.5° median view |

Both are the settings written in those entries; the runs themselves were made from settings
outside the commits, so re-running these files is the check that they reproduce. p02 is not a
clean held-out clip for either (EXP-PLAYZONE-02 was designed after watching p01 and p02).

Arm: both runs use the hybrid arm (`--arm hybrid`, which is the CLI default).
