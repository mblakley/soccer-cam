"""CLI parsing for ``training.world_model.clip_eval``."""

from __future__ import annotations

from training.world_model.clip_eval import build_parser


def test_reference_option_sets_reference() -> None:
    a = build_parser().parse_args(
        ["--peaks", "p.json", "--labels", "l.json", "--reference", "v.json"]
    )
    assert a.reference == "v.json"


def test_legacy_alias_sets_reference() -> None:
    a = build_parser().parse_args(
        ["--peaks", "p.json", "--labels", "l.json", "--autocam", "v.json"]
    )
    assert a.reference == "v.json"


def test_legacy_alias_hidden_from_help() -> None:
    assert "--autocam" not in build_parser().format_help()


def test_reference_defaults_empty() -> None:
    a = build_parser().parse_args(["--peaks", "p.json", "--labels", "l.json"])
    assert a.reference == ""
