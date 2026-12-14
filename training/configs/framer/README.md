# Framer configs

`clip_framer.py --config <file>` overrides `TrackConfig` / `PathConfig` fields. Every field not
named keeps its default, and an unknown name is an error.

| File | What it is | Recorded result (EXPERIMENTS.md) |
|---|---|---|
| `play_zone_anchor_pz2.json` | `hybrid-ang-pz2`: angular linking, play zone (4th-nearest in-field player, cost 2.5), restart cost per impossible degree 0.25. Lens from the default table. | EXP-PLAYZONE-02, code `89546200`: 241/246 (97.97%) pooled ball-in-frame on p01-p03, 42.5° median view |
| `play_zone_anchor_optics.json` | `pz2` plus the distance zoom: 30 m of field around the ball, lens floor 24°, caps relaxed on a failed solve. | EXP-OPTICS-01, code `d68c8d6d`: 237/246 (96.34%), about 26.5° median view |
| `play_zone_anchor_w45_gc.json` | Great-circle links, field-scaled play zone, tight static-response filtering and 45 m width with a 36° minimum HFOV. | EXP-FRAM-04: 499/525 visible ball labels in frame on five clips. |
| `play_zone_anchor_w45_gc_recovery.json` | Same baseline with play-zone relief when both detectors agree on a strong near detection. | EXP-FRAM-05: 509/525 visible ball labels in frame, longest loss 11 s → 4 s. |
| `play_zone_anchor_w45_gc_gap_recovery.json` | Agreement preset with tight-only static filtering, apparent-size angular gap limits and protection for observed continuations. | EXP-FRAM-06: 516/525 visible labels in frame, both long02 swings removed. |

The first two presets record settings originally run outside the commits. Re-running the files
checks that they reproduce those scores. p02 is not a
clean held-out clip for either (EXP-PLAYZONE-02 was designed after watching p01 and p02).

The presets use the hybrid arm (`--arm hybrid`, which is the CLI default).
