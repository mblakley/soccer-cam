"""Wind rating of a game from its audio (non-generative DSP only), stored beside the video.

Method ``audio_lf`` v1. ``wind_audio.py`` samples short windows per segment and writes per-second
band energies; this module turns them into a score, a class and a versioned record, and
``game_sidecars.append_wind_rating`` stores it in ``<game dir>/wind_ratings.jsonl``
(``training/docs/LABELS.md``). Read it back with ``game_sidecars.read_wind_rating``.

Score: the median over sampled active-play seconds of the 20 to 200 Hz level, in dB relative to
full scale (``lf_db_p50``). The level, not the share of low-frequency energy, because the share
is high in quiet recordings with a hum (see EXP-WIND-AUDIO in ``training/docs/EXPERIMENTS.md``).
The level depends on the microphone and the encoder, so the class thresholds hold for the camera
family they were validated on (``THRESHOLDS``; ``dahua`` is provisional, fitted on the same 12 games it
was checked on); an unknown family gets ``class: unvalidated`` with the score kept.
"""

import json

import numpy as np

METHOD = "audio_lf"
VERSION = 1
#: lf_db_p50 cut-offs per camera family, from the validation against measured shake
#: (EXP-WIND-AUDIO). calm: score < calm_below; windy: score >= windy_from; breezy in between.
THRESHOLDS = {
    "reolink": {
        "calm_below": -48.0,
        "windy_from": -40.0,
        "status": "validated on 21 games",
    },
    "dahua": {
        "calm_below": -45.0,
        "windy_from": -37.0,
        "status": "provisional, fitted on 12 games",
    },
}
#: Measured-shake classes (share of 2-frame steps over 3 px in the sampled windows).
SHAKE_THRESHOLDS = {"breezy_from": 0.05, "windy_from": 0.20, "step_px": 3.0}


def second_features(windows: list[dict]) -> np.ndarray:
    """``[n_seconds, 3]``: low-frequency energy share, low-frequency dB, total dB."""
    rows = [f for w in windows for f in w["feats"]]
    return np.array(rows, dtype=float).reshape(-1, 3)


def components(windows: list[dict]) -> dict:
    a = second_features(windows)
    if not len(a):
        raise ValueError("no audio seconds")
    lf, tot, frac = a[:, 1], a[:, 2], a[:, 0]
    return {
        "lf_db_p50": round(float(np.median(lf)), 2),
        "lf_db_p90": round(float(np.percentile(lf, 90)), 2),
        "lf_minus_total_db_p50": round(float(np.median(lf - tot)), 2),
        "lf_share_p75": round(float(np.percentile(frac, 75)), 3),
        "seconds_over_median_plus_6db": round(
            float(np.mean(lf > np.median(lf) + 6)), 3
        ),
    }


def classify(score: float, family: str) -> str:
    t = THRESHOLDS.get(family)
    if t is None:
        return "unvalidated"
    if score < t["calm_below"]:
        return "calm"
    return "windy" if score >= t["windy_from"] else "breezy"


def shake_class(frac_over_step: float) -> str:
    t = SHAKE_THRESHOLDS
    if frac_over_step >= t["windy_from"]:
        return "windy"
    return "breezy" if frac_over_step >= t["breezy_from"] else "calm"


def rating_record(
    audio: dict, family: str, code_sha: str, date: str, shake: dict | None = None
) -> dict:
    """One ``wind_ratings.jsonl`` record from a ``wind_audio.py`` result (``audio``).

    ``class_source`` is always ``estimated_from_audio``; ``shake`` (measured by ``wind_shake.py``)
    is stored under ``measured_shake`` with its own ``measured`` class and never replaces it."""
    base = {
        "method": METHOD,
        "version": VERSION,
        "date": date,
        "code_sha": code_sha,
        "family": family,
        "thresholds": THRESHOLDS.get(family),
        "sampling": {
            "k_per_segment": audio.get("k_per_seg"),
            "window_s": audio.get("win_s"),
            "bands_hz": {"lf": audio.get("lf_band"), "total": audio.get("tot_band")},
            "phases": audio.get("phases"),
            "active_play_only": audio.get("phases") in ("human", "detected"),
            "segments_read": audio.get("segments_read"),
            "segments_total": audio.get("segments_total"),
            "windows": len(audio.get("windows") or []),
        },
    }
    if audio.get("status") != "ok" or not audio.get("windows"):
        return {
            **base,
            "class": "no_audio",
            "score": None,
            "class_source": "no_audio_stream",
        }
    comp = components(audio["windows"])
    base["sampling"]["seconds"] = int(len(second_features(audio["windows"])))
    base["sampling"]["audio_sample_rate"] = (audio.get("audio") or {}).get("sr")
    rec = {
        **base,
        "score_name": "lf_db_p50",
        "score": comp["lf_db_p50"],
        "components": comp,
        "class": classify(comp["lf_db_p50"], family),
        "class_source": "estimated_from_audio",
    }
    if shake:
        rec["measured_shake"] = {
            **shake,
            "measured_class": shake_class(shake["frac_step_over_3px"]),
        }
    return rec


def dumps(record: dict) -> str:
    return json.dumps(record, sort_keys=True)
