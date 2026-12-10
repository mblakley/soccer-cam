"""Provenance for measured results: which code, models, configs, labels and input rows produced a
number, so two runs can be compared and "what changed" can be answered.

Every result file (scores, comparisons, attributions, diagnostics, figures) carries one block from
:func:`build`. Each finding also gets one line in an append-only JSONL index
(:func:`append_index`). Figures carry the block's short form as a footer (:func:`png_footer`).
"""

import datetime
import hashlib
import json
import subprocess
from pathlib import Path

CHUNK = 1 << 20


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def manifest_sha256(path) -> dict:
    """Content hash of a file, or of a directory as the sorted ``relative path  sha256`` lines of
    every file under it."""
    path = Path(path)
    if path.is_file():
        return {"path": str(path), "files": 1, "sha256": file_sha256(path)}
    lines = sorted(
        f"{p.relative_to(path).as_posix()}  {file_sha256(p)}"
        for p in path.rglob("*")
        if p.is_file()
    )
    return {
        "path": str(path),
        "files": len(lines),
        "sha256": hashlib.sha256("\n".join(lines).encode()).hexdigest(),
    }


def config_sha256(config) -> str:
    """Hash of a json-able config, independent of key order."""
    text = json.dumps(config, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode()).hexdigest()


def git_state(repo) -> dict:
    """Commit of ``repo``, and whether tracked files differ from it (with the diff's hash)."""

    def git(*args):
        return subprocess.run(
            ["git", "-C", str(repo), *args], capture_output=True, check=True
        ).stdout

    commit = git("rev-parse", "HEAD").decode().strip()
    diff = git("diff", "HEAD", "--binary")
    return {
        "commit": commit,
        "dirty": bool(diff),
        "diff_sha256": hashlib.sha256(diff).hexdigest() if diff else None,
    }


def label_set(set_id, path, rows: int) -> dict:
    return {"set": set_id, "path": str(path), "sha256": file_sha256(path), "rows": rows}


def build(
    *,
    repo,
    scripts=(),
    models=None,
    configs=None,
    labels=(),
    inputs=(),
    games=(),
    unknown=(),
) -> dict:
    """One provenance block.

    ``scripts``: paths of scripts outside the repo that ran (hashed).
    ``models``: ``{"B": sha, "near": sha, "person": sha}`` (as recorded by the inputs).
    ``configs``: ``{name: json-able config}``; each is stored with its hash.
    ``labels``: :func:`label_set` dicts. ``inputs``: paths of input row files or dirs (hashed).
    ``unknown``: names of fields that could not be recovered (back-filled results)."""
    configs = configs or {}
    return {
        "utc": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "code": git_state(repo),
        "scripts": [{"path": str(p), "sha256": file_sha256(p)} for p in scripts],
        "models": dict(models or {}),
        "configs": {
            k: {"sha256": config_sha256(v), "value": v} for k, v in configs.items()
        },
        "labels": list(labels),
        "inputs": [manifest_sha256(p) for p in inputs],
        "games": list(games),
        "unknown": list(unknown),
    }


def short(block) -> str:
    """One or two lines for a figure footer."""
    code = block["code"]
    dirty = f" dirty:{code['diff_sha256'][:8]}" if code["dirty"] else ""
    models = " ".join(f"{k}:{str(v)[:8]}" for k, v in block["models"].items())
    configs = " ".join(f"{k}:{v['sha256'][:8]}" for k, v in block["configs"].items())
    labels = " ".join(
        f"{x['set'][-24:]}:{x['sha256'][:8]}({x['rows']})" for x in block["labels"]
    )
    scripts = " ".join(
        f"{Path(x['path']).name}:{x['sha256'][:8]}" for x in block["scripts"]
    )
    inputs = " ".join(
        f"{Path(x['path']).name}:{x['sha256'][:8]}" for x in block["inputs"]
    )
    return (
        f"{block['utc']}  soccer-cam {code['commit'][:8]}{dirty}  {scripts}  models {models}  config {configs}\n"
        f"labels {labels}  inputs {inputs}"
        + (f"  unknown: {', '.join(block['unknown'])}" if block["unknown"] else "")
    )


def png_footer(image, block):
    """``image`` (PIL) with a footer band holding :func:`short`'s lines."""
    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.load_default(size=12)
    text = short(block)
    band = 8 + 16 * (text.count("\n") + 1)
    out = Image.new("RGB", (image.width, image.height + band), "white")
    out.paste(image.convert("RGB"), (0, 0))
    ImageDraw.Draw(out).multiline_text(
        (6, image.height + 4), text, fill=(70, 70, 70), font=font, spacing=4
    )
    return out


def append_index(index_path, measured: str, headline, block) -> dict:
    """Append one finding to the JSONL results index (never rewrites earlier lines)."""
    line = {"measured": measured, "headline": headline, "provenance": block}
    with open(index_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(line, sort_keys=True) + "\n")
    return line
